"""Service facade for M2 generation_compat_map with SQLite WAL optimistic locking."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Mapping

from user_profile_fallback.core.profile_db import (
    ProfileFallbackError,
    ProfileSQLiteStore,
    StaleGenerationConflictError,
    read_json_file,
)
from user_profile_fallback.generation_compat_map.compat_projector import (
    compute_edge_checksum,
    compute_generation_checksum,
    project_feature_payload,
    validate_projection_matrix,
)
from user_profile_fallback.generation_compat_map.contracts import (
    ActiveGenerationState,
    CompatProjectionResult,
    GenerationPublishRequest,
    GenerationPublishResult,
    GenerationSpec,
    ProjectionEdge,
)


class GenerationCompatMapService:
    """Manages feature generation specs, projection edges, and optimistic active switching."""

    def __init__(self, store: ProfileSQLiteStore) -> None:
        self._store = store

    def bootstrap_from_fixture(self, fixture_path: str | Path, now_ts: int | None = None) -> ActiveGenerationState:
        """Load initial generations and projection edges from a fixture file if not initialized."""
        payload = read_json_file(fixture_path)
        ts = int(time.time()) if now_ts is None else int(now_ts)
        raw_gens = payload.get("generations", [])
        raw_edges = payload.get("projection_edges", [])
        edges: list[ProjectionEdge] = []
        for item in raw_edges:
            matrix = tuple(tuple(float(v) for v in row) for row in item["matrix"])
            edge = ProjectionEdge(
                source_gen=str(item["source_gen"]),
                target_gen=str(item["target_gen"]),
                matrix=matrix,
                tag_aliases={str(k): str(v) for k, v in (item.get("tag_aliases") or {}).items()},
            )
            edges.append(
                ProjectionEdge(
                    source_gen=edge.source_gen,
                    target_gen=edge.target_gen,
                    matrix=edge.matrix,
                    tag_aliases=edge.tag_aliases,
                    edge_checksum=compute_edge_checksum(edge),
                )
            )

        specs: list[GenerationSpec] = []
        active_spec: GenerationSpec | None = None
        for item in raw_gens:
            base = GenerationSpec(
                generation_id=str(item["generation_id"]),
                version_rank=int(item["version_rank"]),
                vector_dim=int(item["vector_dim"]),
                status=str(item.get("status", "compat")),
                schema_fingerprint=str(item["schema_fingerprint"]),
                description=str(item.get("description", "")),
            )
            relevant_edges = [e for e in edges if e.target_gen == base.generation_id]
            checksum = compute_generation_checksum(base, relevant_edges)
            enriched = GenerationSpec(
                generation_id=base.generation_id,
                version_rank=base.version_rank,
                vector_dim=base.vector_dim,
                status=base.status,
                schema_fingerprint=base.schema_fingerprint,
                description=base.description,
                config_checksum=checksum,
            )
            specs.append(enriched)
            if enriched.status == "active":
                active_spec = enriched

        if active_spec is None and specs:
            active_spec = max(specs, key=lambda s: s.version_rank)

        spec_by_id = {s.generation_id: s for s in specs}
        for edge in edges:
            src_spec = spec_by_id.get(edge.source_gen)
            dst_spec = spec_by_id.get(edge.target_gen)
            if src_spec is not None and dst_spec is not None:
                validate_projection_matrix(
                    edge.matrix,
                    expected_in_dim=src_spec.vector_dim,
                    expected_out_dim=dst_spec.vector_dim,
                    edge_label=f"{edge.source_gen}->{edge.target_gen}",
                )

        with self._store.immediate_transaction() as conn:
            for spec in specs:
                conn.execute(
                    """
                    INSERT INTO feature_generations (
                        generation_id, version_rank, vector_dim, status,
                        schema_fingerprint, description, config_checksum, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(generation_id) DO UPDATE SET
                        version_rank = excluded.version_rank,
                        vector_dim = excluded.vector_dim,
                        status = excluded.status,
                        schema_fingerprint = excluded.schema_fingerprint,
                        description = excluded.description,
                        config_checksum = excluded.config_checksum,
                        updated_at = excluded.updated_at
                    """,
                    (
                        spec.generation_id,
                        spec.version_rank,
                        spec.vector_dim,
                        spec.status,
                        spec.schema_fingerprint,
                        spec.description,
                        spec.config_checksum,
                        ts,
                    ),
                )
            for edge in edges:
                conn.execute(
                    """
                    INSERT INTO generation_edges (
                        source_gen, target_gen, matrix_json, tag_aliases_json, edge_checksum, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_gen, target_gen) DO UPDATE SET
                        matrix_json = excluded.matrix_json,
                        tag_aliases_json = excluded.tag_aliases_json,
                        edge_checksum = excluded.edge_checksum,
                        updated_at = excluded.updated_at
                    """,
                    (
                        edge.source_gen,
                        edge.target_gen,
                        json.dumps([list(r) for r in edge.matrix], separators=(",", ":")),
                        json.dumps(edge.tag_aliases, sort_keys=True, separators=(",", ":")),
                        edge.edge_checksum,
                        ts,
                    ),
                )
            existing = conn.execute(
                "SELECT active_generation, lock_version, active_checksum, updated_at "
                "FROM generation_lock_state WHERE singleton_id = 1"
            ).fetchone()
            if existing is None and active_spec is not None:
                conn.execute(
                    """
                    INSERT INTO generation_lock_state (
                        singleton_id, active_generation, lock_version, active_checksum, updated_at
                    ) VALUES (1, ?, 1, ?, ?)
                    """,
                    (active_spec.generation_id, active_spec.config_checksum, ts),
                )
        return self.get_active_state()

    def get_active_state(self) -> ActiveGenerationState:
        """Read current active generation and optimistic lock version."""
        row = self._store.query_one(
            "SELECT active_generation, lock_version, active_checksum, updated_at "
            "FROM generation_lock_state WHERE singleton_id = 1"
        )
        if row is None:
            raise ProfileFallbackError("Generation lock state is not initialized")
        return ActiveGenerationState(
            active_generation=str(row["active_generation"]),
            lock_version=int(row["lock_version"]),
            active_checksum=str(row["active_checksum"]),
            updated_at=int(row["updated_at"]),
        )

    def get_generation_spec(self, generation_id: str) -> GenerationSpec | None:
        """Fetch one feature generation specification by ID."""
        row = self._store.query_one(
            """
            SELECT generation_id, version_rank, vector_dim, status,
                   schema_fingerprint, description, config_checksum
            FROM feature_generations
            WHERE generation_id = ?
            """,
            (generation_id,),
        )
        if row is None:
            return None
        return GenerationSpec(
            generation_id=str(row["generation_id"]),
            version_rank=int(row["version_rank"]),
            vector_dim=int(row["vector_dim"]),
            status=str(row["status"]),
            schema_fingerprint=str(row["schema_fingerprint"]),
            description=str(row["description"]),
            config_checksum=str(row["config_checksum"]),
        )

    def list_edges(self) -> list[ProjectionEdge]:
        """List all persisted compatibility projection edges."""
        rows = self._store.query_all(
            "SELECT source_gen, target_gen, matrix_json, tag_aliases_json, edge_checksum "
            "FROM generation_edges ORDER BY source_gen ASC, target_gen ASC"
        )
        edges: list[ProjectionEdge] = []
        for row in rows:
            raw_mat = json.loads(row["matrix_json"])
            edges.append(
                ProjectionEdge(
                    source_gen=str(row["source_gen"]),
                    target_gen=str(row["target_gen"]),
                    matrix=tuple(tuple(float(v) for v in r) for r in raw_mat),
                    tag_aliases={str(k): str(v) for k, v in json.loads(row["tag_aliases_json"]).items()},
                    edge_checksum=str(row["edge_checksum"]),
                )
            )
        return edges

    def publish_generation(self, request: GenerationPublishRequest) -> GenerationPublishResult:
        """Publish and activate a new generation under TRAP-26 optimistic concurrency lock."""
        ts = int(time.time()) if request.published_at is None else int(request.published_at)
        with self._store.immediate_transaction() as conn:
            lock_row = conn.execute(
                "SELECT active_generation, lock_version, active_checksum "
                "FROM generation_lock_state WHERE singleton_id = 1"
            ).fetchone()
            if lock_row is None:
                raise ProfileFallbackError("Cannot publish generation before registry bootstrap")
            current_version = int(lock_row["lock_version"])
            previous_gen = str(lock_row["active_generation"])

            if request.expected_lock_version != current_version:
                raise StaleGenerationConflictError(
                    f"Optimistic lock mismatch: expected_lock_version={request.expected_lock_version}, "
                    f"current_lock_version={current_version} (active={previous_gen})"
                )

            prev_spec_row = conn.execute(
                "SELECT version_rank, vector_dim FROM feature_generations WHERE generation_id = ?",
                (previous_gen,),
            ).fetchone()
            prev_rank = int(prev_spec_row["version_rank"]) if prev_spec_row is not None else 0
            if request.version_rank <= prev_rank:
                raise StaleGenerationConflictError(
                    f"Stale generation rank {request.version_rank} <= active rank {prev_rank}"
                )

            edge_registered = False
            new_edges: list[ProjectionEdge] = []
            if request.source_gen and request.matrix:
                src_row = conn.execute(
                    "SELECT vector_dim FROM feature_generations WHERE generation_id = ?",
                    (request.source_gen,),
                ).fetchone()
                if src_row is None:
                    raise ProfileFallbackError(f"Unknown source generation '{request.source_gen}'")
                validate_projection_matrix(
                    request.matrix,
                    expected_in_dim=int(src_row["vector_dim"]),
                    expected_out_dim=request.vector_dim,
                    edge_label=f"{request.source_gen}->{request.generation_id}",
                )
                raw_edge = ProjectionEdge(
                    source_gen=request.source_gen,
                    target_gen=request.generation_id,
                    matrix=request.matrix,
                    tag_aliases=dict(request.tag_aliases),
                )
                edge_with_sum = ProjectionEdge(
                    source_gen=raw_edge.source_gen,
                    target_gen=raw_edge.target_gen,
                    matrix=raw_edge.matrix,
                    tag_aliases=raw_edge.tag_aliases,
                    edge_checksum=compute_edge_checksum(raw_edge),
                )
                conn.execute(
                    """
                    INSERT INTO generation_edges (
                        source_gen, target_gen, matrix_json, tag_aliases_json, edge_checksum, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(source_gen, target_gen) DO UPDATE SET
                        matrix_json = excluded.matrix_json,
                        tag_aliases_json = excluded.tag_aliases_json,
                        edge_checksum = excluded.edge_checksum,
                        updated_at = excluded.updated_at
                    """,
                    (
                        edge_with_sum.source_gen,
                        edge_with_sum.target_gen,
                        json.dumps([list(r) for r in edge_with_sum.matrix], separators=(",", ":")),
                        json.dumps(edge_with_sum.tag_aliases, sort_keys=True, separators=(",", ":")),
                        edge_with_sum.edge_checksum,
                        ts,
                    ),
                )
                new_edges.append(edge_with_sum)
                edge_registered = True

            draft_spec = GenerationSpec(
                generation_id=request.generation_id,
                version_rank=request.version_rank,
                vector_dim=request.vector_dim,
                status="active",
                schema_fingerprint=request.schema_fingerprint,
                description=request.description,
            )
            checksum = compute_generation_checksum(draft_spec, new_edges)

            conn.execute(
                "UPDATE feature_generations SET status = 'compat', updated_at = ? WHERE status = 'active'",
                (ts,),
            )
            conn.execute(
                """
                INSERT INTO feature_generations (
                    generation_id, version_rank, vector_dim, status,
                    schema_fingerprint, description, config_checksum, updated_at
                ) VALUES (?, ?, ?, 'active', ?, ?, ?, ?)
                ON CONFLICT(generation_id) DO UPDATE SET
                    version_rank = excluded.version_rank,
                    vector_dim = excluded.vector_dim,
                    status = 'active',
                    schema_fingerprint = excluded.schema_fingerprint,
                    description = excluded.description,
                    config_checksum = excluded.config_checksum,
                    updated_at = excluded.updated_at
                """,
                (
                    request.generation_id,
                    request.version_rank,
                    request.vector_dim,
                    request.schema_fingerprint,
                    request.description,
                    checksum,
                    ts,
                ),
            )
            next_version = current_version + 1
            cursor = conn.execute(
                """
                UPDATE generation_lock_state
                SET active_generation = ?, lock_version = ?, active_checksum = ?, updated_at = ?
                WHERE singleton_id = 1 AND lock_version = ?
                """,
                (request.generation_id, next_version, checksum, ts, request.expected_lock_version),
            )
            if cursor.rowcount != 1:
                raise StaleGenerationConflictError(
                    f"Concurrent generation update lost optimistic lock at version {request.expected_lock_version}"
                )

        return GenerationPublishResult(
            active_generation=request.generation_id,
            previous_generation=previous_gen,
            lock_version=next_version,
            active_checksum=checksum,
            edge_registered=edge_registered,
        )

    def project_to_active(
        self,
        source_gen: str,
        embedding: tuple[float, ...],
        tags: Mapping[str, float],
        target_gen: str | None = None,
    ) -> CompatProjectionResult:
        """Project a shard's embedding and tag weights into the active or specified target generation."""
        active_state = self.get_active_state()
        resolved_target = target_gen or active_state.active_generation
        target_spec = self.get_generation_spec(resolved_target)
        if target_spec is None:
            raise ProfileFallbackError(f"Unknown target generation '{resolved_target}'")
        edges = self.list_edges()
        return project_feature_payload(
            source_gen=source_gen,
            target_gen=resolved_target,
            embedding=embedding,
            tags=tags,
            edges=edges,
            target_checksum=target_spec.config_checksum,
        )
