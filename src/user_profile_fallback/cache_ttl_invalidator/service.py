"""Service facade for M3 cache_ttl_invalidator backed by SQLite WAL."""

from __future__ import annotations

import json
import time
from typing import Any

from user_profile_fallback.cache_ttl_invalidator.contracts import (
    CacheEntryMeta,
    CacheEpochState,
    CacheLookupDecision,
    EvictionBatchReport,
    InvalidationRule,
)
from user_profile_fallback.cache_ttl_invalidator.epoch_evictor import (
    build_versioned_cache_key,
    compute_upstream_config_fingerprint,
    evaluate_cache_entry_validity,
    plan_stale_evictions,
    should_rotate_epoch,
    summarize_cache_health,
)
from user_profile_fallback.core.profile_db import CacheEpochMismatchError, ProfileSQLiteStore
from user_profile_fallback.generation_compat_map.service import GenerationCompatMapService


class CacheTTLInvalidatorService:
    """Manages profile cache entries, epoch rotation, and upstream config-hash invalidation."""

    def __init__(
        self,
        store: ProfileSQLiteStore,
        generation_service: GenerationCompatMapService,
        tier_policy_digest: str = "default_tier_policy",
        default_ttl_sec: int = 900,
    ) -> None:
        self._store = store
        self._generation_service = generation_service
        self._tier_policy_digest = tier_policy_digest
        self._default_ttl_sec = max(1, int(default_ttl_sec))

    def _effective_upstream_state(self) -> tuple[str, str]:
        active = self._generation_service.get_active_state()
        combined = compute_upstream_config_fingerprint(active.active_checksum, self._tier_policy_digest)
        return active.active_generation, combined

    def sync_epoch_with_upstream(self, now_ts: int | None = None, reason: str = "upstream_sync") -> CacheEpochState:
        """Ensure cache_epoch_meta matches the active generation and config checksum; evict on drift."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        live_gen, live_checksum = self._effective_upstream_state()
        row = self._store.query_one(
            "SELECT cache_epoch, active_generation, config_checksum, updated_at "
            "FROM cache_epoch_meta WHERE singleton_id = 1"
        )
        if row is None:
            with self._store.immediate_transaction() as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO cache_epoch_meta (
                        singleton_id, cache_epoch, active_generation, config_checksum, updated_at
                    ) VALUES (1, 1, ?, ?, ?)
                    """,
                    (live_gen, live_checksum, ts),
                )
            return self.get_epoch_state()

        current = CacheEpochState(
            cache_epoch=int(row["cache_epoch"]),
            active_generation=str(row["active_generation"]),
            config_checksum=str(row["config_checksum"]),
            updated_at=int(row["updated_at"]),
        )
        if should_rotate_epoch(current, live_gen, live_checksum):
            self.evict_entries(
                InvalidationRule(
                    reason=reason,
                    target_generation=live_gen,
                    expected_config_checksum=live_checksum,
                    bump_epoch=True,
                ),
                now_ts=ts,
            )
        return self.get_epoch_state()

    def update_tier_policy_digest(self, new_digest: str, now_ts: int | None = None) -> EvictionBatchReport:
        """Rotate cache epoch when tier fallback policy digest changes (TRAP-54)."""
        self._tier_policy_digest = new_digest
        ts = int(time.time()) if now_ts is None else int(now_ts)
        live_gen, live_checksum = self._effective_upstream_state()
        return self.evict_entries(
            InvalidationRule(
                reason="tier_policy_config_change",
                target_generation=live_gen,
                expected_config_checksum=live_checksum,
                bump_epoch=True,
            ),
            now_ts=ts,
        )

    def get_epoch_state(self) -> CacheEpochState:
        """Fetch current cache epoch metadata from SQLite WAL."""
        row = self._store.query_one(
            "SELECT cache_epoch, active_generation, config_checksum, updated_at "
            "FROM cache_epoch_meta WHERE singleton_id = 1"
        )
        if row is None:
            return self.sync_epoch_with_upstream()
        return CacheEpochState(
            cache_epoch=int(row["cache_epoch"]),
            active_generation=str(row["active_generation"]),
            config_checksum=str(row["config_checksum"]),
            updated_at=int(row["updated_at"]),
        )

    def put_cached_bundle(
        self,
        user_id: str,
        bundle_payload: dict[str, Any],
        now_ts: int,
        ttl_sec: int | None = None,
    ) -> CacheEntryMeta:
        """Write an assembled profile bundle stamped with current generation, checksum, and epoch."""
        epoch_state = self.sync_epoch_with_upstream(now_ts=now_ts)
        return self._put_cached_bundle_locked(
            user_id=user_id,
            bundle_payload=bundle_payload,
            now_ts=now_ts,
            ttl_sec=ttl_sec,
            epoch_state=epoch_state,
        )

    def commit_bundle_if_epoch_current(
        self,
        user_id: str,
        bundle_payload: dict[str, Any],
        now_ts: int,
        ttl_sec: int | None = None,
    ) -> CacheEntryMeta:
        """Guard the cache commit boundary for in-flight batch disposition.

        A bundle whose own ``target_generation`` stamp differs from the live
        cache epoch's active generation is refused with
        :class:`CacheEpochMismatchError` *before* any write, so an old-generation
        batch result can never be written into or overwrite the new-generation
        cache pool (the hard invariant behind batch return-and-isolate).
        """
        epoch_state = self.sync_epoch_with_upstream(now_ts=now_ts)
        stamped_generation = str(bundle_payload.get("target_generation") or "").strip()
        if stamped_generation and stamped_generation != epoch_state.active_generation:
            raise CacheEpochMismatchError(
                f"Refuse cache commit for user={user_id}: bundle target_generation="
                f"{stamped_generation!r} does not match active cache algebra "
                f"generation={epoch_state.active_generation!r} epoch={epoch_state.cache_epoch} "
                f"checksum={epoch_state.config_checksum}"
            )
        stamped_checksum = str(bundle_payload.get("generation_checksum") or "").strip()
        active_gen_state = self._generation_service.get_active_state()
        if stamped_checksum and stamped_checksum != active_gen_state.active_checksum:
            raise CacheEpochMismatchError(
                f"Refuse cache commit for user={user_id}: bundle generation_checksum="
                f"{stamped_checksum!r} does not match active generation checksum "
                f"{active_gen_state.active_checksum!r} (generation={active_gen_state.active_generation}, "
                f"epoch={epoch_state.cache_epoch})"
            )
        return self._put_cached_bundle_locked(
            user_id=user_id,
            bundle_payload=bundle_payload,
            now_ts=now_ts,
            ttl_sec=ttl_sec,
            epoch_state=epoch_state,
        )

    def _put_cached_bundle_locked(
        self,
        user_id: str,
        bundle_payload: dict[str, Any],
        now_ts: int,
        ttl_sec: int | None,
        epoch_state: CacheEpochState,
    ) -> CacheEntryMeta:
        """Internal upsert using an already-resolved epoch state."""
        ttl = self._default_ttl_sec if ttl_sec is None else max(1, int(ttl_sec))
        expires_at = int(now_ts) + ttl
        cache_key = build_versioned_cache_key(
            user_id=user_id,
            generation_id=epoch_state.active_generation,
            config_checksum=epoch_state.config_checksum,
            cache_epoch=epoch_state.cache_epoch,
        )
        with self._store.immediate_transaction() as conn:
            conn.execute(
                """
                UPDATE profile_cache_entries
                SET status = 'superseded'
                WHERE user_id = ? AND status = 'active' AND cache_key != ?
                """,
                (user_id, cache_key),
            )
            conn.execute(
                """
                INSERT INTO profile_cache_entries (
                    cache_key, user_id, generation_id, config_checksum, cache_epoch,
                    issued_at, expires_at, bundle_json, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active')
                ON CONFLICT(cache_key) DO UPDATE SET
                    issued_at = excluded.issued_at,
                    expires_at = excluded.expires_at,
                    bundle_json = excluded.bundle_json,
                    status = 'active'
                """,
                (
                    cache_key,
                    user_id,
                    epoch_state.active_generation,
                    epoch_state.config_checksum,
                    epoch_state.cache_epoch,
                    int(now_ts),
                    expires_at,
                    json.dumps(bundle_payload, sort_keys=True, separators=(",", ":")),
                ),
            )
        return CacheEntryMeta(
            cache_key=cache_key,
            user_id=user_id,
            generation_id=epoch_state.active_generation,
            config_checksum=epoch_state.config_checksum,
            cache_epoch=epoch_state.cache_epoch,
            issued_at=int(now_ts),
            expires_at=expires_at,
            status="active",
        )

    def lookup_cached_bundle(self, user_id: str, now_ts: int) -> CacheLookupDecision:
        """Look up a user's active cache entry and reject immediately on config/generation drift."""
        epoch_state = self.sync_epoch_with_upstream(now_ts=now_ts)
        expected_key = build_versioned_cache_key(
            user_id=user_id,
            generation_id=epoch_state.active_generation,
            config_checksum=epoch_state.config_checksum,
            cache_epoch=epoch_state.cache_epoch,
        )
        row = self._store.query_one(
            """
            SELECT cache_key, user_id, generation_id, config_checksum, cache_epoch,
                   issued_at, expires_at, bundle_json, status
            FROM profile_cache_entries
            WHERE user_id = ? AND status = 'active'
            ORDER BY cache_epoch DESC, issued_at DESC
            LIMIT 1
            """,
            (user_id,),
        )
        if row is None:
            return CacheLookupDecision(hit=False, reason="cache_miss", cache_key=expected_key)

        entry = self._row_to_meta(row)
        is_valid, reason = evaluate_cache_entry_validity(entry, epoch_state, now_ts)
        if not is_valid:
            return CacheLookupDecision(
                hit=False,
                reason=reason,
                cache_key=entry.cache_key,
                entry_meta=entry,
            )
        payload = json.loads(row["bundle_json"])
        return CacheLookupDecision(
            hit=True,
            reason=reason,
            cache_key=entry.cache_key,
            entry_meta=entry,
            payload=payload,
        )

    def evict_entries(self, rule: InvalidationRule, now_ts: int | None = None) -> EvictionBatchReport:
        """Evict stale or targeted cache entries and log the epoch transition in SQLite WAL."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        live_gen, live_checksum = self._effective_upstream_state()
        target_gen = rule.target_generation or live_gen
        target_checksum = rule.expected_config_checksum or live_checksum

        with self._store.immediate_transaction() as conn:
            meta_row = conn.execute(
                "SELECT cache_epoch, active_generation, config_checksum, updated_at "
                "FROM cache_epoch_meta WHERE singleton_id = 1"
            ).fetchone()
            if meta_row is None:
                prev_epoch = 1
                current_state = CacheEpochState(1, target_gen, target_checksum, ts)
                conn.execute(
                    """
                    INSERT INTO cache_epoch_meta (
                        singleton_id, cache_epoch, active_generation, config_checksum, updated_at
                    ) VALUES (1, 1, ?, ?, ?)
                    """,
                    (target_gen, target_checksum, ts),
                )
            else:
                prev_epoch = int(meta_row["cache_epoch"])
                current_state = CacheEpochState(
                    cache_epoch=prev_epoch,
                    active_generation=str(meta_row["active_generation"]),
                    config_checksum=str(meta_row["config_checksum"]),
                    updated_at=int(meta_row["updated_at"]),
                )

            rows = conn.execute(
                """
                SELECT cache_key, user_id, generation_id, config_checksum, cache_epoch,
                       issued_at, expires_at, status
                FROM profile_cache_entries
                WHERE status = 'active'
                """
            ).fetchall()
            metas = [self._row_to_meta(r) for r in rows]
            to_evict, _ = plan_stale_evictions(metas, current_state, rule, ts)

            new_epoch = prev_epoch + 1 if rule.bump_epoch else prev_epoch
            if rule.bump_epoch or should_rotate_epoch(current_state, target_gen, target_checksum):
                conn.execute(
                    """
                    UPDATE cache_epoch_meta
                    SET cache_epoch = ?, active_generation = ?, config_checksum = ?, updated_at = ?
                    WHERE singleton_id = 1
                    """,
                    (new_epoch, target_gen, target_checksum, ts),
                )

            evicted_keys: list[str] = []
            for entry in to_evict:
                conn.execute(
                    "UPDATE profile_cache_entries SET status = 'evicted' WHERE cache_key = ?",
                    (entry.cache_key,),
                )
                evicted_keys.append(entry.cache_key)

            conn.execute(
                """
                INSERT INTO cache_eviction_log (
                    evicted_at, previous_epoch, new_epoch, reason,
                    evicted_count, generation_id, config_checksum
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, prev_epoch, new_epoch, rule.reason, len(evicted_keys), target_gen, target_checksum),
            )

        return EvictionBatchReport(
            evicted_at=ts,
            previous_epoch=prev_epoch,
            new_epoch=new_epoch,
            reason=rule.reason,
            evicted_count=len(evicted_keys),
            generation_id=target_gen,
            config_checksum=target_checksum,
            evicted_keys=tuple(evicted_keys),
        )

    def evict_on_generation_switch(self, now_ts: int | None = None) -> EvictionBatchReport:
        """Convenience hook triggered right after publishing a new feature generation."""
        live_gen, live_checksum = self._effective_upstream_state()
        return self.evict_entries(
            InvalidationRule(
                reason="generation_switch",
                target_generation=live_gen,
                expected_config_checksum=live_checksum,
                bump_epoch=True,
            ),
            now_ts=now_ts,
        )

    def inspect_cache_health(self, now_ts: int) -> dict[str, int]:
        """Return cache validity breakdown across all persisted entries."""
        epoch_state = self.get_epoch_state()
        rows = self._store.query_all(
            """
            SELECT cache_key, user_id, generation_id, config_checksum, cache_epoch,
                   issued_at, expires_at, status
            FROM profile_cache_entries
            """
        )
        metas = [self._row_to_meta(r) for r in rows]
        return summarize_cache_health(metas, epoch_state, now_ts)

    def assert_entry_epoch(self, entry: CacheEntryMeta) -> None:
        """Raise CacheEpochMismatchError if a caller attempts to reuse an outdated entry."""
        live = self.get_epoch_state()
        if entry.cache_epoch != live.cache_epoch or entry.config_checksum != live.config_checksum:
            raise CacheEpochMismatchError(
                f"Entry epoch {entry.cache_epoch}/{entry.config_checksum} "
                f"does not match active {live.cache_epoch}/{live.config_checksum}"
            )

    @staticmethod
    def _row_to_meta(row: Any) -> CacheEntryMeta:
        return CacheEntryMeta(
            cache_key=str(row["cache_key"]),
            user_id=str(row["user_id"]),
            generation_id=str(row["generation_id"]),
            config_checksum=str(row["config_checksum"]),
            cache_epoch=int(row["cache_epoch"]),
            issued_at=int(row["issued_at"]),
            expires_at=int(row["expires_at"]),
            status=str(row["status"]),
        )
