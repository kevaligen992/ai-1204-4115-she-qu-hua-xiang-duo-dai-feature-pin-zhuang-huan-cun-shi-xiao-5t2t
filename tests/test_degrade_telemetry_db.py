"""Unit tests for M7 degrade_telemetry_db SQLite WAL persistence and SLA alerts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from user_profile_fallback.cache_ttl_invalidator.contracts import EvictionBatchReport
from user_profile_fallback.core.profile_db import ProfileSQLiteStore
from user_profile_fallback.degrade_telemetry_db.contracts import AlertThresholdConfig
from user_profile_fallback.degrade_telemetry_db.service import DegradeTelemetryDBService
from user_profile_fallback.generation_compat_map.contracts import ActiveGenerationState
from user_profile_fallback.hotlist_fallback_tier.contracts import DegradeTier
from user_profile_fallback.persona_bundle_merger.contracts import (
    AssembledPersonaBundle,
    MergeDiagnostics,
    TagWeightEntry,
)


def _sample_bundle(
    user_id: str,
    tier: DegradeTier,
    checksum: str = "chk_gen_v3_00001",
    cache_hit: bool = False,
    ood_rejected: int = 0,
    staleness_sec: int = 120,
) -> AssembledPersonaBundle:
    return AssembledPersonaBundle(
        user_id=user_id,
        cohort_id="tech_creators",
        source_generation="gen_v3",
        target_generation="gen_v3",
        generation_checksum=checksum,
        degrade_tier=tier,
        confidence=1.0 if tier == DegradeTier.LIVE_PERSONA else 0.3,
        reason_code="unit_test_bundle",
        embedding=(0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0),
        tags=(TagWeightEntry(tag="systems_engineering", weight=1.0),),
        bundle_digest="digest_001",
        diagnostics=MergeDiagnostics(
            cache_hit=cache_hit,
            cache_reason="cache_hit" if cache_hit else "cache_miss",
            cache_epoch=1,
            expired_shards=0,
            ood_rejected_shards=ood_rejected,
            staleness_sec=staleness_sec,
        ),
    )


class TestDegradeTelemetryDB(unittest.TestCase):
    """Tests for M7 SQLite WAL event logging, eviction tracking, and SLA rollups."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "m7.sqlite3"
        self.store = ProfileSQLiteStore(self.db_path)
        self.service = DegradeTelemetryDBService(
            store=self.store,
            thresholds=AlertThresholdConfig(
                max_hotlist_fallback_ratio=0.25,
                max_ood_reject_ratio=0.20,
                max_cache_eviction_burst=10,
            ),
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_records_and_aggregates_tier_counts_and_cache_hit_ratio(self) -> None:
        """Persisted bundle events produce accurate tier distribution and cache hit ratio."""
        self.service.record_batch_assemblies(
            [
                _sample_bundle("u1", DegradeTier.LIVE_PERSONA, cache_hit=False, staleness_sec=100),
                _sample_bundle("u2", DegradeTier.LIVE_PERSONA, cache_hit=True, staleness_sec=200),
                _sample_bundle("u3", DegradeTier.COHORT_PRIOR, cache_hit=False, staleness_sec=300),
                _sample_bundle("u4", DegradeTier.PARTIAL_LIVE, cache_hit=True, staleness_sec=900),
            ],
            recorded_at=1733300000,
        )
        rollup = self.service.build_rollup()
        self.assertEqual(rollup.total_events, 4)
        self.assertEqual(rollup.tier_counts["LIVE_PERSONA"], 2)
        self.assertEqual(rollup.tier_counts["COHORT_PRIOR"], 1)
        self.assertAlmostEqual(rollup.cache_hit_ratio, 0.5, places=4)
        self.assertEqual(rollup.p95_staleness_sec, 900)
        self.assertEqual(rollup.alerts, ())

    def test_triggers_alerts_on_high_hotlist_and_ood_ratios(self) -> None:
        """Exceeding hotlist fallback and OOD reject thresholds emits structured alerts."""
        self.service.record_batch_assemblies(
            [
                _sample_bundle("u1", DegradeTier.STATIC_HOTLIST, ood_rejected=1, staleness_sec=-1),
                _sample_bundle("u2", DegradeTier.STATIC_HOTLIST, ood_rejected=1, staleness_sec=-1),
                _sample_bundle("u3", DegradeTier.LIVE_PERSONA, ood_rejected=0, staleness_sec=50),
            ],
            recorded_at=1733300010,
        )
        rollup = self.service.build_rollup()
        codes = {alert.code for alert in rollup.alerts}
        self.assertIn("HIGH_STATIC_HOTLIST_FALLBACK", codes)
        self.assertIn("ELEVATED_OOD_EMBEDDING_REJECTIONS", codes)

    def test_records_generation_checksum_audits_across_switches(self) -> None:
        """Generation checksum checkpoints persist in generation_audit_log and track latest active."""
        self.service.record_generation_state(
            ActiveGenerationState("gen_v3", 1, "chk_v3_aaa111111", 1733300000),
            event_source="generation_compat_map",
            notes="init",
            recorded_at=1733300000,
        )
        self.service.record_generation_state(
            ActiveGenerationState("gen_v4", 2, "chk_v4_bbb222222", 1733300100),
            event_source="generation_compat_map",
            notes="upgrade",
            recorded_at=1733300100,
        )
        rollup = self.service.build_rollup()
        self.assertEqual(rollup.latest_generation, "gen_v4")
        self.assertEqual(rollup.latest_checksum, "chk_v4_bbb222222")
        self.assertEqual(len(rollup.distinct_checksums_seen), 2)

    def test_records_eviction_audits_and_burst_alert(self) -> None:
        """Eviction logs in SQLite WAL aggregate into total_evicted_entries and trigger burst alert."""
        report = EvictionBatchReport(
            evicted_at=1733300050,
            previous_epoch=1,
            new_epoch=2,
            reason="generation_switch",
            evicted_count=15,
            generation_id="gen_v4",
            config_checksum="chk_v4_ccc333333",
        )
        with self.store.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO cache_eviction_log (
                    evicted_at, previous_epoch, new_epoch, reason,
                    evicted_count, generation_id, config_checksum
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.evicted_at,
                    report.previous_epoch,
                    report.new_epoch,
                    report.reason,
                    report.evicted_count,
                    report.generation_id,
                    report.config_checksum,
                ),
            )
        self.service.record_eviction_audit(report, lock_version=2)
        rollup = self.service.build_rollup()
        self.assertEqual(rollup.total_eviction_sweeps, 1)
        self.assertEqual(rollup.total_evicted_entries, 15)
        self.assertIn("CACHE_EVICTION_BURST", {a.code for a in rollup.alerts})

    def test_empty_database_builds_zeroed_rollup_safely(self) -> None:
        """Empty telemetry tables return clean zeroed metrics and -1 staleness."""
        rollup = self.service.build_rollup()
        self.assertEqual(rollup.total_events, 0)
        self.assertEqual(rollup.p95_staleness_sec, -1)
        self.assertEqual(rollup.total_eviction_sweeps, 0)
        self.assertEqual(rollup.alerts, ())

    def test_list_degrade_events_and_audits_respect_limit(self) -> None:
        """Query limits return bounded most-recent event slices."""
        for idx in range(5):
            self.service.record_bundle_assembly(
                _sample_bundle(f"u_{idx}", DegradeTier.LIVE_PERSONA),
                recorded_at=1733300000 + idx,
            )
        events = self.service.list_degrade_events(limit=3)
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0].user_id, "u_4")


if __name__ == "__main__":
    unittest.main()
