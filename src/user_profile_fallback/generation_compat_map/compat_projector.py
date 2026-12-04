"""Multi-generation BFS projection pathfinder, matrix mapper, and tag normalizer."""

from __future__ import annotations

import collections
import math
from typing import Iterable, Mapping

from user_profile_fallback.core.profile_db import ProfileFallbackError, compute_stable_digest
from user_profile_fallback.generation_compat_map.contracts import (
    CompatProjectionResult,
    GenerationSpec,
    ProjectionEdge,
)


def validate_projection_matrix(
    matrix: tuple[tuple[float, ...], ...],
    expected_in_dim: int,
    expected_out_dim: int,
    edge_label: str,
) -> None:
    """Verify projection matrix dimensions and finite numeric entries."""
    if len(matrix) != expected_out_dim:
        raise ProfileFallbackError(
            f"Projection edge '{edge_label}' output rows {len(matrix)} != expected {expected_out_dim}"
        )
    for row_idx, row in enumerate(matrix):
        if len(row) != expected_in_dim:
            raise ProfileFallbackError(
                f"Projection edge '{edge_label}' row {row_idx} cols {len(row)} != expected {expected_in_dim}"
            )
        for val in row:
            if not math.isfinite(val):
                raise ProfileFallbackError(
                    f"Projection edge '{edge_label}' contains non-finite weight at row {row_idx}"
                )


def compute_generation_checksum(
    spec: GenerationSpec,
    incoming_edges: Iterable[ProjectionEdge],
) -> str:
    """Compute a deterministic checksum covering schema metadata and incoming compatibility edges."""
    edge_signatures = sorted(
        (
            edge.source_gen,
            edge.target_gen,
            edge.edge_checksum or compute_edge_checksum(edge),
        )
        for edge in incoming_edges
    )
    payload = {
        "generation_id": spec.generation_id,
        "version_rank": spec.version_rank,
        "vector_dim": spec.vector_dim,
        "schema_fingerprint": spec.schema_fingerprint,
        "edges": edge_signatures,
    }
    return compute_stable_digest(payload)


def compute_edge_checksum(edge: ProjectionEdge) -> str:
    """Compute a deterministic digest for one projection edge matrix and tag alias table."""
    rounded_matrix = [[round(float(v), 6) for v in row] for row in edge.matrix]
    return compute_stable_digest(
        {
            "source_gen": edge.source_gen,
            "target_gen": edge.target_gen,
            "matrix": rounded_matrix,
            "tag_aliases": dict(sorted(edge.tag_aliases.items())),
        }
    )


def find_projection_chain(
    source_gen: str,
    target_gen: str,
    edges: Iterable[ProjectionEdge],
) -> list[ProjectionEdge]:
    """Find the shortest deterministic directed edge chain from source_gen to target_gen via BFS."""
    if source_gen == target_gen:
        return []
    adjacency: dict[str, list[ProjectionEdge]] = {}
    for edge in sorted(edges, key=lambda e: (e.source_gen, e.target_gen)):
        adjacency.setdefault(edge.source_gen, []).append(edge)

    queue: collections.deque[tuple[str, list[ProjectionEdge]]] = collections.deque([(source_gen, [])])
    visited: set[str] = {source_gen}
    while queue:
        current, path = queue.popleft()
        for edge in adjacency.get(current, ()):
            if edge.target_gen in visited:
                continue
            next_path = path + [edge]
            if edge.target_gen == target_gen:
                return next_path
            visited.add(edge.target_gen)
            queue.append((edge.target_gen, next_path))
    raise ProfileFallbackError(
        f"No compatibility projection chain exists from '{source_gen}' to '{target_gen}'"
    )


def apply_linear_projection(
    vector: tuple[float, ...],
    matrix: tuple[tuple[float, ...], ...],
) -> tuple[float, ...]:
    """Multiply projection matrix (out_dim x in_dim) by input vector (in_dim)."""
    if not matrix:
        raise ProfileFallbackError("Projection matrix cannot be empty")
    expected_in = len(matrix[0])
    if len(vector) != expected_in:
        raise ProfileFallbackError(
            f"Vector dimension {len(vector)} does not match projection input dimension {expected_in}"
        )
    projected: list[float] = []
    for row in matrix:
        acc = 0.0
        for weight, val in zip(row, vector):
            acc += weight * val
        projected.append(acc)
    return tuple(projected)


def remap_and_normalize_tags(
    tags: Mapping[str, float],
    aliases: Mapping[str, str],
) -> tuple[dict[str, float], dict[str, str]]:
    """Apply tag alias remapping, merge colliding weights, and L1-normalize positive weights."""
    merged: dict[str, float] = {}
    applied: dict[str, str] = {}
    for raw_tag, raw_weight in tags.items():
        if not math.isfinite(raw_weight) or raw_weight <= 0.0:
            continue
        mapped_tag = aliases.get(raw_tag, raw_tag)
        if mapped_tag != raw_tag:
            applied[raw_tag] = mapped_tag
        merged[mapped_tag] = merged.get(mapped_tag, 0.0) + float(raw_weight)
    total = sum(merged.values())
    if total <= 0.0:
        return {}, applied
    normalized = {tag: weight / total for tag, weight in sorted(merged.items())}
    return normalized, applied


def project_feature_payload(
    source_gen: str,
    target_gen: str,
    embedding: tuple[float, ...],
    tags: Mapping[str, float],
    edges: Iterable[ProjectionEdge],
    target_checksum: str,
) -> CompatProjectionResult:
    """Project an embedding and tag map across multi-hop compatibility edges to target_gen."""
    if source_gen == target_gen:
        norm_tags, _ = remap_and_normalize_tags(tags, {})
        return CompatProjectionResult(
            source_gen=source_gen,
            target_gen=target_gen,
            hop_path=(source_gen,),
            embedding=tuple(float(v) for v in embedding),
            tags=norm_tags,
            applied_aliases={},
            generation_checksum=target_checksum,
            projected=False,
        )

    chain = find_projection_chain(source_gen, target_gen, edges)
    current_vec = tuple(float(v) for v in embedding)
    current_tags = dict(tags)
    applied_all: dict[str, str] = {}
    hops: list[str] = [source_gen]

    for edge in chain:
        current_vec = apply_linear_projection(current_vec, edge.matrix)
        current_tags, step_aliases = remap_and_normalize_tags(current_tags, edge.tag_aliases)
        for old_tag, new_tag in step_aliases.items():
            applied_all[old_tag] = new_tag
        hops.append(edge.target_gen)

    return CompatProjectionResult(
        source_gen=source_gen,
        target_gen=target_gen,
        hop_path=tuple(hops),
        embedding=current_vec,
        tags=current_tags,
        applied_aliases=applied_all,
        generation_checksum=target_checksum,
        projected=True,
    )
