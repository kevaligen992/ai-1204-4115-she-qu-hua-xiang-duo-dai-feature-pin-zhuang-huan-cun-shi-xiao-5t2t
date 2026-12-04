"""Unit tests for M6 persona_bundle_merger covering dynamic padding invariance (TRAP-53)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from user_profile_fallback.cache_ttl_invalidator.service import CacheTTLInvalidatorService
from user_profile_fallback.core.profile_db import ProfileSQLiteStore
from user_profile_fallback.generation_compat_map.service import GenerationCompatMapService
from user_profile_fallback.hotlist_fallback_tier.contracts import DegradeTier
from user_profile_fallback.hotlist_fallback_tier.service import HotlistFallbackTierService
from user_profile_fallback.persona_bundle_merger.contracts import UserBundleRequest
from user_profile_fallback.persona_bundle_merger.service import PersonaBundleMergerService
from user_profile_fallback.profile_shard_loader.service import ProfileShardLoaderService
from user_profile_fallback.stale_vector_detector.service import StaleVectorDetectorService


class TestPersonaBundleMerger(unittest.TestCase):
    """Tests for M6 multi-shard assembly, caching, multi-gen projection, and TRAP-53 parity."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "m6.sqlite3"
        root = Path(__file__).resolve().parents[1]
        self.store = ProfileSQLiteStore(self.db_path)
        self.shard_loader = ProfileShardLoaderService(self.store)
        self.gen_map = GenerationCompatMapService(self.store)
        self.fallback = HotlistFallbackTierService.from_config_file(root / "configs" / "profile_tiers.json")
        self.cache = CacheTTLInvalidatorService(
            store=self.store,
            generation_service=self.gen_map,
            tier_policy_digest=self.fallback.policy_digest(),
            default_ttl_sec=600,
        )
        self.detector = StaleVectorDetectorService(self.store, expected_dim=8)
        self.merger = PersonaBundleMergerService(
            shard_loader=self.shard_loader,
            generation_map=self.gen_map,
            cache_invalidator=self.cache,
            vector_detector=self.detector,
            fallback_tier=self.fallback,
        )

        self.gen_map.bootstrap_from_fixture(root / "sample_data" / "generation_upgrade_fixture.json", now_ts=1733300000)
        self.detector.fit_baselines_from_fixture(root / "sample_data" / "community_profile_shards.json")
        self.shard_loader.ingest_fixture_file(root / "sample_data" / "community_profile_shards.json", key="shards")
        self.shard_loader.ingest_fixture_file(root / "sample_data" / "degraded_edge_shards.json", key="degraded_shards")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_trap53_padded_batch_equals_single_user_assembly_exactly(self) -> None:
        """TRAP-53: Short-tag user assembled alongside wide-tag user matches single-user output."""
        single_short = self.merger.assemble_single(
            UserBundleRequest(user_id="u_pad_short", now_ts=1733300000, cohort_hint="tech_creators", bypass_cache=True)
        )
        batch_res = self.merger.assemble_batch(
            [
                UserBundleRequest(user_id="u_pad_short", now_ts=1733300000, cohort_hint="tech_creators", bypass_cache=True),
                UserBundleRequest(user_id="u_pad_long", now_ts=1733300000, cohort_hint="film_critics", bypass_cache=True),
            ]
        )
        self.assertGreater(batch_res.batch_padded_width, single_short.diagnostics.valid_tag_slots)
        batch_short = batch_res.bundles[0]
        self.assertEqual(batch_short.bundle_digest, single_short.bundle_digest)
        self.assertEqual(len(batch_short.tags), len(single_short.tags))
        for t1, t2 in zip(single_short.tags, batch_short.tags):
            self.assertEqual(t1.tag, t2.tag)
            self.assertAlmostEqual(t1.weight, t2.weight, places=12)
        for v1, v2 in zip(single_short.embedding, batch_short.embedding):
            self.assertAlmostEqual(v1, v2, places=12)

    def test_assembles_multi_generation_user_with_unit_l2_norm(self) -> None:
        """User u_1002 (gen_v1 LT + gen_v2 ST) projects to gen_v3 LIVE_PERSONA with unit L2 norm."""
        bundle = self.merger.assemble_single(
            UserBundleRequest(user_id="u_1002", now_ts=1733300000, cohort_hint="indie_gaming")
        )
        self.assertEqual(bundle.degrade_tier, DegradeTier.LIVE_PERSONA)
        self.assertEqual(bundle.target_generation, "gen_v3")
        self.assertEqual(bundle.diagnostics.long_term_hop_path, ("gen_v1", "gen_v2", "gen_v3"))
        self.assertEqual(bundle.diagnostics.short_term_hop_path, ("gen_v2", "gen_v3"))
        norm = math.sqrt(sum(v * v for v in bundle.embedding))
        self.assertAlmostEqual(norm, 1.0, places=6)

    def test_second_request_hits_warm_cache(self) -> None:
        """Second assembly within cache TTL hits SQLite WAL cache with identical digest."""
        first = self.merger.assemble_single(UserBundleRequest(user_id="u_1001", now_ts=1733300000))
        second = self.merger.assemble_single(UserBundleRequest(user_id="u_1001", now_ts=1733300010))
        self.assertFalse(first.diagnostics.cache_hit)
        self.assertTrue(second.diagnostics.cache_hit)
        self.assertEqual(first.bundle_digest, second.bundle_digest)

    def test_expired_short_term_shard_degrades_to_partial_live(self) -> None:
        """User u_1003 has active LT and expired ST shard, resolving cleanly to PARTIAL_LIVE."""
        bundle = self.merger.assemble_single(
            UserBundleRequest(user_id="u_1003", now_ts=1733300000, cohort_hint="film_critics")
        )
        self.assertEqual(bundle.degrade_tier, DegradeTier.PARTIAL_LIVE)
        self.assertEqual(bundle.diagnostics.expired_shards, 1)

    def test_ood_shard_quarantines_and_falls_back_to_cohort_prior(self) -> None:
        """User u_edge_ood with corrupted extreme-norm embedding degrades to COHORT_PRIOR."""
        bundle = self.merger.assemble_single(
            UserBundleRequest(user_id="u_edge_ood", now_ts=1733300000, cohort_hint="indie_gaming")
        )
        self.assertEqual(bundle.degrade_tier, DegradeTier.COHORT_PRIOR)
        self.assertEqual(bundle.diagnostics.ood_rejected_shards, 1)
        self.assertEqual(bundle.cohort_id, "indie_gaming")

    def test_collapsed_zero_var_unknown_cohort_falls_back_to_static_hotlist(self) -> None:
        """User u_edge_collapsed with zero-variance embedding and unknown cohort reaches STATIC_HOTLIST."""
        bundle = self.merger.assemble_single(
            UserBundleRequest(user_id="u_edge_collapsed", now_ts=1733300000, cohort_hint="unknown_cohort")
        )
        self.assertEqual(bundle.degrade_tier, DegradeTier.STATIC_HOTLIST)
        self.assertGreaterEqual(len(bundle.hotlist_item_ids), 4)
        self.assertEqual(bundle.diagnostics.ood_rejected_shards, 1)


if __name__ == "__main__":
    unittest.main()
