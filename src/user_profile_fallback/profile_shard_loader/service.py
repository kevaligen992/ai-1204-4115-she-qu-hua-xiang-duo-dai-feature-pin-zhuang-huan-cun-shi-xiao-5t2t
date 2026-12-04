"""Service facade for M1 profile_shard_loader."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

from user_profile_fallback.core.profile_db import ProfileSQLiteStore, read_json_file
from user_profile_fallback.profile_shard_loader.contracts import (
    ProfileShardRecord,
    ShardBatchRequest,
    ShardKind,
    ShardLoadOutcome,
    ShardQuerySpec,
)
from user_profile_fallback.profile_shard_loader.ttl_window_scanner import (
    compute_staleness_seconds,
    select_active_shards,
    validate_half_open_window,
)


class ProfileShardLoaderService:
    """Persists and queries long-term and short-term user profile shards in SQLite WAL."""

    def __init__(self, store: ProfileSQLiteStore) -> None:
        self._store = store

    def upsert_shards(
        self,
        shards: Iterable[ProfileShardRecord],
        ingested_at: int | None = None,
    ) -> int:
        """Validate half-open TTL intervals and upsert profile shards atomically."""
        now_mark = int(time.time()) if ingested_at is None else int(ingested_at)
        materialized = list(shards)
        for shard in materialized:
            validate_half_open_window(shard.issued_at, shard.expires_at, shard.shard_id)
        with self._store.immediate_transaction() as conn:
            for shard in materialized:
                conn.execute(
                    """
                    INSERT INTO profile_shards (
                        shard_id, user_id, cohort_id, shard_kind, generation_id,
                        issued_at, expires_at, embedding_json, tags_json, ingested_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(shard_id) DO UPDATE SET
                        user_id = excluded.user_id,
                        cohort_id = excluded.cohort_id,
                        shard_kind = excluded.shard_kind,
                        generation_id = excluded.generation_id,
                        issued_at = excluded.issued_at,
                        expires_at = excluded.expires_at,
                        embedding_json = excluded.embedding_json,
                        tags_json = excluded.tags_json,
                        ingested_at = excluded.ingested_at
                    """,
                    (
                        shard.shard_id,
                        shard.user_id,
                        shard.cohort_id,
                        shard.shard_kind.value,
                        shard.generation_id,
                        shard.issued_at,
                        shard.expires_at,
                        json.dumps(list(shard.embedding), separators=(",", ":")),
                        json.dumps(shard.tags, sort_keys=True, separators=(",", ":")),
                        now_mark,
                    ),
                )
        return len(materialized)

    def ingest_fixture_file(self, fixture_path: str | Path, key: str = "shards") -> int:
        """Load shards from a JSON fixture file into SQLite WAL."""
        payload = read_json_file(fixture_path)
        raw_items = payload.get(key, [])
        records = [ProfileShardRecord.from_dict(item) for item in raw_items]
        return self.upsert_shards(records, ingested_at=payload.get("reference_now_ts"))

    def list_raw_shards(self, user_id: str) -> list[ProfileShardRecord]:
        """Return all stored shards for a given user without TTL filtering."""
        rows = self._store.query_all(
            """
            SELECT shard_id, user_id, cohort_id, shard_kind, generation_id,
                   issued_at, expires_at, embedding_json, tags_json
            FROM profile_shards
            WHERE user_id = ?
            ORDER BY issued_at DESC, shard_id ASC
            """,
            (user_id,),
        )
        return [self._row_to_record(row) for row in rows]

    def load_user_shards(self, query: ShardQuerySpec) -> ShardLoadOutcome:
        """Resolve active long-term and short-term shards under half-open [issued_at, expires_at)."""
        candidates = self.list_raw_shards(query.user_id)
        outcome = select_active_shards(
            user_id=query.user_id,
            candidates=candidates,
            now_ts=query.now_ts,
            allowed_generations=query.allowed_generations,
        )
        if query.include_expired_audit:
            return outcome
        return ShardLoadOutcome(
            user_id=outcome.user_id,
            now_ts=outcome.now_ts,
            long_term=outcome.long_term,
            short_term=outcome.short_term,
            long_term_freshness=outcome.long_term_freshness,
            short_term_freshness=outcome.short_term_freshness,
            expired_count=outcome.expired_count,
            not_yet_active_count=outcome.not_yet_active_count,
            audits=(),
        )

    def load_batch_shards(self, request: ShardBatchRequest) -> dict[str, ShardLoadOutcome]:
        """Resolve active shards for multiple users in deterministic order."""
        results: dict[str, ShardLoadOutcome] = {}
        for user_id in request.user_ids:
            results[user_id] = self.load_user_shards(
                ShardQuerySpec(
                    user_id=user_id,
                    now_ts=request.now_ts,
                    allowed_generations=request.allowed_generations,
                )
            )
        return results

    def shard_staleness_sec(self, outcome: ShardLoadOutcome) -> int:
        """Expose staleness age calculation for downstream telemetry."""
        return compute_staleness_seconds(outcome)

    def list_known_user_ids(self) -> list[str]:
        """Return sorted distinct user IDs currently persisted in SQLite."""
        rows = self._store.query_all("SELECT DISTINCT user_id FROM profile_shards ORDER BY user_id ASC")
        return [str(row["user_id"]) for row in rows]

    @staticmethod
    def _row_to_record(row: object) -> ProfileShardRecord:
        embedding_list = json.loads(row["embedding_json"])
        tags_dict = json.loads(row["tags_json"])
        return ProfileShardRecord(
            shard_id=str(row["shard_id"]),
            user_id=str(row["user_id"]),
            cohort_id=str(row["cohort_id"]),
            shard_kind=ShardKind(str(row["shard_kind"])),
            generation_id=str(row["generation_id"]),
            issued_at=int(row["issued_at"]),
            expires_at=int(row["expires_at"]),
            embedding=tuple(float(v) for v in embedding_list),
            tags={str(k): float(v) for k, v in tags_dict.items()},
        )
