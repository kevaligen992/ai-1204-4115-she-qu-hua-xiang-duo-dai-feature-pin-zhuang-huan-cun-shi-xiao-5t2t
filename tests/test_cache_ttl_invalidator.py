"""Unit tests for M3 cache_ttl_invalidator covering upstream config-hash invalidation (TRAP-54)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from user_profile_fallback.cache_ttl_invalidator.contracts import InvalidationRule
from user_profile_fallback.cache_ttl_invalidator.service import CacheTTLInvalidatorService
from user_profile_fallback.core.profile_db import CacheEpochMismatchError, ProfileSQLiteStore
from user_profile_fallback.generation_compat_map.contracts import GenerationPublishRequest
from user_profile_fallback.generation_compat_map.service import GenerationCompatMapService


def _identity_matrix(dim: int) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(1.0 if r == c else 0.0 for c in range(dim)) for r in range(dim))


class TestCacheTTLInvalidator(unittest.TestCase):
    """Tests for M3 SQLite WAL cache epoch rotation, TTL checks, and config-hash eviction."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "m3.sqlite3"
        self.store = ProfileSQLiteStore(self.db_path)
        self.gen_service = GenerationCompatMapService(self.store)
        fixture = Path(__file__).resolve().parents[1] / "sample_data" / "generation_upgrade_fixture.json"
        self.gen_service.bootstrap_from_fixture(fixture, now_ts=1733300000)
        self.cache_service = CacheTTLInvalidatorService(
            store=self.store,
            generation_service=self.gen_service,
            tier_policy_digest="tier_policy_v1",
            default_ttl_sec=600,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_put_and_lookup_hit_within_ttl_and_epoch(self) -> None:
        """Cached bundle hits when within TTL, active generation, and matching config hash."""
        meta = self.cache_service.put_cached_bundle(
            user_id="u_1001",
            bundle_payload={"user_id": "u_1001", "tier": "LIVE_PERSONA"},
            now_ts=1733300000,
            ttl_sec=300,
        )
        self.assertEqual(meta.generation_id, "gen_v3")
        hit = self.cache_service.lookup_cached_bundle("u_1001", now_ts=1733300299)
        self.assertTrue(hit.hit)
        self.assertEqual(hit.reason, "cache_hit")
        self.assertEqual(hit.payload["tier"], "LIVE_PERSONA")

    def test_cache_ttl_expires_at_half_open_boundary(self) -> None:
        """Cached bundle misses at exact expires_at timestamp."""
        self.cache_service.put_cached_bundle(
            user_id="u_1002",
            bundle_payload={"user_id": "u_1002"},
            now_ts=1733300000,
            ttl_sec=120,
        )
        miss = self.cache_service.lookup_cached_bundle("u_1002", now_ts=1733300120)
        self.assertFalse(miss.hit)
        self.assertEqual(miss.reason, "ttl_expired")

    def test_trap54_generation_switch_evicts_warm_cache_before_ttl_expiry(self) -> None:
        """TRAP-54: Publishing gen_v4 invalidates unexpired gen_v3 cache entries immediately."""
        entry = self.cache_service.put_cached_bundle(
            user_id="u_1001",
            bundle_payload={"user_id": "u_1001", "target_generation": "gen_v3"},
            now_ts=1733300000,
            ttl_sec=3600,
        )
        self.assertTrue(self.cache_service.lookup_cached_bundle("u_1001", now_ts=1733300010).hit)

        self.gen_service.publish_generation(
            GenerationPublishRequest(
                generation_id="gen_v4",
                version_rank=4,
                vector_dim=8,
                schema_fingerprint="v4_new_schema",
                expected_lock_version=1,
                source_gen="gen_v3",
                matrix=_identity_matrix(8),
                published_at=1733300020,
            )
        )
        evict_report = self.cache_service.evict_on_generation_switch(now_ts=1733300020)
        self.assertEqual(evict_report.evicted_count, 1)
        self.assertGreater(evict_report.new_epoch, evict_report.previous_epoch)
        self.assertEqual(evict_report.generation_id, "gen_v4")

        post_lookup = self.cache_service.lookup_cached_bundle("u_1001", now_ts=1733300025)
        self.assertFalse(post_lookup.hit)
        with self.assertRaises(CacheEpochMismatchError):
            self.cache_service.assert_entry_epoch(entry)

    def test_trap54_upstream_config_hash_drift_auto_invalidates_on_read(self) -> None:
        """TRAP-54: Changing tier policy config digest rotates epoch and evicts warm entries."""
        self.cache_service.put_cached_bundle(
            user_id="u_1003",
            bundle_payload={"user_id": "u_1003"},
            now_ts=1733300000,
            ttl_sec=3600,
        )
        report = self.cache_service.update_tier_policy_digest("tier_policy_v2", now_ts=1733300050)
        self.assertEqual(report.evicted_count, 1)
        self.assertEqual(report.reason, "tier_policy_config_change")
        lookup = self.cache_service.lookup_cached_bundle("u_1003", now_ts=1733300055)
        self.assertFalse(lookup.hit)

    def test_targeted_user_eviction_preserves_other_users(self) -> None:
        """Evicting specific user_ids with bump_epoch=False keeps other active entries intact."""
        self.cache_service.put_cached_bundle("u_a", {"u": "a"}, now_ts=1733300000, ttl_sec=600)
        self.cache_service.put_cached_bundle("u_b", {"u": "b"}, now_ts=1733300000, ttl_sec=600)
        report = self.cache_service.evict_entries(
            InvalidationRule(reason="user_logout", user_ids=("u_a",), bump_epoch=False),
            now_ts=1733300010,
        )
        self.assertEqual(report.evicted_count, 1)
        self.assertFalse(self.cache_service.lookup_cached_bundle("u_a", now_ts=1733300020).hit)
        self.assertTrue(self.cache_service.lookup_cached_bundle("u_b", now_ts=1733300020).hit)

    def test_cache_health_summary_counts_valid_expired_and_evicted(self) -> None:
        """inspect_cache_health classifies active, expired, and evicted entries accurately."""
        self.cache_service.put_cached_bundle("u_valid", {"ok": True}, now_ts=1733300000, ttl_sec=500)
        self.cache_service.put_cached_bundle("u_exp", {"ok": True}, now_ts=1733300000, ttl_sec=50)
        self.cache_service.put_cached_bundle("u_evict", {"ok": True}, now_ts=1733300000, ttl_sec=500)
        self.cache_service.evict_entries(
            InvalidationRule(reason="single_purge", user_ids=("u_evict",), bump_epoch=False),
            now_ts=1733300010,
        )
        health = self.cache_service.inspect_cache_health(now_ts=1733300100)
        self.assertEqual(health["total"], 3)
        self.assertEqual(health["valid"], 1)
        self.assertEqual(health["expired_ttl"], 1)
        self.assertEqual(health["evicted"], 1)


if __name__ == "__main__":
    unittest.main()
