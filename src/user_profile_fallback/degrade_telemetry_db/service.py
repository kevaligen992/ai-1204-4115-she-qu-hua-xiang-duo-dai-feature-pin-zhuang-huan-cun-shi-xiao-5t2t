"""Service facade for M7 degrade_telemetry_db persisted in SQLite WAL."""

from __future__ import annotations

import time
from typing import Iterable

from user_profile_fallback.cache_ttl_invalidator.contracts import EvictionBatchReport
from user_profile_fallback.core.profile_db import ProfileSQLiteStore
from user_profile_fallback.degrade_telemetry_db.contracts import (
    AlertThresholdConfig,
    DegradeEventRecord,
    GenerationChecksumAudit,
    TelemetryRollup,
)
from user_profile_fallback.degrade_telemetry_db.telemetry_aggregator import aggregate_telemetry_rollup
from user_profile_fallback.generation_compat_map.contracts import (
    ActiveGenerationState,
    GenerationPublishResult,
)
from user_profile_fallback.persona_bundle_merger.contracts import AssembledPersonaBundle


class DegradeTelemetryDBService:
    """Persists and aggregates fallback tiers, eviction logs, and generation checksum audits."""

    def __init__(
        self,
        store: ProfileSQLiteStore,
        thresholds: AlertThresholdConfig | None = None,
    ) -> None:
        self._store = store
        self._thresholds = thresholds or AlertThresholdConfig()

    def record_bundle_assembly(
        self,
        bundle: AssembledPersonaBundle,
        recorded_at: int | None = None,
    ) -> DegradeEventRecord:
        """Persist telemetry for one assembled persona bundle."""
        ts = int(time.time()) if recorded_at is None else int(recorded_at)
        record = DegradeEventRecord(
            recorded_at=ts,
            user_id=bundle.user_id,
            cohort_id=bundle.cohort_id,
            degrade_tier=bundle.degrade_tier.value,
            source_generation=bundle.source_generation,
            target_generation=bundle.target_generation,
            generation_checksum=bundle.generation_checksum,
            cache_hit=bundle.diagnostics.cache_hit,
            ood_rejected=bundle.diagnostics.ood_rejected_shards > 0,
            staleness_sec=bundle.diagnostics.staleness_sec,
            reason_code=bundle.reason_code,
        )
        return self.record_degrade_event_record(record)

    def record_degrade_event_record(self, record: DegradeEventRecord) -> DegradeEventRecord:
        """Persist one pre-built degradation telemetry row (M8 batch ledger guards dedup)."""
        with self._store.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO degrade_events (
                    recorded_at, user_id, cohort_id, degrade_tier,
                    source_generation, target_generation, generation_checksum,
                    cache_hit, ood_rejected, staleness_sec, reason_code
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.recorded_at,
                    record.user_id,
                    record.cohort_id,
                    record.degrade_tier,
                    record.source_generation,
                    record.target_generation,
                    record.generation_checksum,
                    int(record.cache_hit),
                    int(record.ood_rejected),
                    record.staleness_sec,
                    record.reason_code,
                ),
            )
        return record

    def record_batch_assemblies(
        self,
        bundles: Iterable[AssembledPersonaBundle],
        recorded_at: int | None = None,
    ) -> int:
        """Persist telemetry records for a batch of assembled persona bundles."""
        ts = int(time.time()) if recorded_at is None else int(recorded_at)
        count = 0
        for bundle in bundles:
            self.record_bundle_assembly(bundle, recorded_at=ts)
            count += 1
        return count

    def record_generation_state(
        self,
        state: ActiveGenerationState | GenerationPublishResult,
        event_source: str,
        notes: str = "",
        recorded_at: int | None = None,
    ) -> GenerationChecksumAudit:
        """Record an active generation checksum checkpoint in SQLite WAL."""
        ts = int(time.time()) if recorded_at is None else int(recorded_at)
        audit = GenerationChecksumAudit(
            recorded_at=ts,
            active_generation=state.active_generation,
            lock_version=state.lock_version,
            config_checksum=state.active_checksum,
            event_source=event_source,
            notes=notes,
        )
        with self._store.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO generation_audit_log (
                    recorded_at, active_generation, lock_version,
                    config_checksum, event_source, notes
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    audit.recorded_at,
                    audit.active_generation,
                    audit.lock_version,
                    audit.config_checksum,
                    audit.event_source,
                    audit.notes,
                ),
            )
        return audit

    def record_eviction_audit(
        self,
        report: EvictionBatchReport,
        lock_version: int = 0,
    ) -> GenerationChecksumAudit:
        """Record a cache eviction event linked to the active generation checksum."""
        audit = GenerationChecksumAudit(
            recorded_at=report.evicted_at,
            active_generation=report.generation_id,
            lock_version=lock_version,
            config_checksum=report.config_checksum,
            event_source="cache_ttl_invalidator",
            notes=f"evicted={report.evicted_count};reason={report.reason};epoch={report.previous_epoch}->{report.new_epoch}",
        )
        with self._store.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO generation_audit_log (
                    recorded_at, active_generation, lock_version,
                    config_checksum, event_source, notes
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    audit.recorded_at,
                    audit.active_generation,
                    audit.lock_version,
                    audit.config_checksum,
                    audit.event_source,
                    audit.notes,
                ),
            )
        return audit

    def list_degrade_events(self, limit: int = 500) -> list[DegradeEventRecord]:
        """Fetch recent degradation events from SQLite WAL."""
        rows = self._store.query_all(
            """
            SELECT recorded_at, user_id, cohort_id, degrade_tier,
                   source_generation, target_generation, generation_checksum,
                   cache_hit, ood_rejected, staleness_sec, reason_code
            FROM degrade_events
            ORDER BY event_id DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        )
        return [
            DegradeEventRecord(
                recorded_at=int(r["recorded_at"]),
                user_id=str(r["user_id"]),
                cohort_id=str(r["cohort_id"]),
                degrade_tier=str(r["degrade_tier"]),
                source_generation=str(r["source_generation"]),
                target_generation=str(r["target_generation"]),
                generation_checksum=str(r["generation_checksum"]),
                cache_hit=bool(r["cache_hit"]),
                ood_rejected=bool(r["ood_rejected"]),
                staleness_sec=int(r["staleness_sec"]),
                reason_code=str(r["reason_code"]),
            )
            for r in rows
        ]

    def list_generation_audits(self, limit: int = 100) -> list[GenerationChecksumAudit]:
        """Fetch recent generation checksum audit records."""
        rows = self._store.query_all(
            """
            SELECT recorded_at, active_generation, lock_version,
                   config_checksum, event_source, notes
            FROM generation_audit_log
            ORDER BY audit_id DESC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        )
        return [
            GenerationChecksumAudit(
                recorded_at=int(r["recorded_at"]),
                active_generation=str(r["active_generation"]),
                lock_version=int(r["lock_version"]),
                config_checksum=str(r["config_checksum"]),
                event_source=str(r["event_source"]),
                notes=str(r["notes"]),
            )
            for r in rows
        ]

    def build_rollup(self) -> TelemetryRollup:
        """Compute full telemetry rollup across degrade_events, cache_eviction_log, and audits."""
        events = self.list_degrade_events(limit=5000)
        evict_rows = self._store.query_all("SELECT evicted_count FROM cache_eviction_log ORDER BY eviction_id ASC")
        eviction_counts = [int(row["evicted_count"]) for row in evict_rows]
        audits = self.list_generation_audits(limit=500)
        return aggregate_telemetry_rollup(
            events=events,
            eviction_counts=eviction_counts,
            generation_audits=audits,
            thresholds=self._thresholds,
        )
