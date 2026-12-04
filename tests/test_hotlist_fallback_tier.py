"""Unit tests for M5 hotlist_fallback_tier three-tier graceful degradation engine."""

from __future__ import annotations

import unittest
from pathlib import Path

from user_profile_fallback.hotlist_fallback_tier.contracts import (
    CohortPriorProfile,
    DegradeTier,
)
from user_profile_fallback.hotlist_fallback_tier.service import HotlistFallbackTierService
from user_profile_fallback.stale_vector_detector.contracts import (
    EmbeddingAnomalyFlag,
    VectorHealthReport,
)


def _healthy_report() -> VectorHealthReport:
    return VectorHealthReport(
        healthy=True,
        quarantined=False,
        l2_norm=0.82,
        within_vector_variance=0.015,
        norm_zscore=0.3,
        max_dim_zscore=0.6,
        flags=(),
        reason="healthy",
    )


def _ood_report() -> VectorHealthReport:
    return VectorHealthReport(
        healthy=False,
        quarantined=True,
        l2_norm=35.0,
        within_vector_variance=42.0,
        norm_zscore=12.0,
        max_dim_zscore=18.0,
        flags=(EmbeddingAnomalyFlag.NORM_OOD,),
        reason="l2_norm_out_of_distribution",
    )


class TestHotlistFallbackTier(unittest.TestCase):
    """Tests for M5 live -> partial -> cohort prior -> static hotlist cascade."""

    def setUp(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "profile_tiers.json"
        self.service = HotlistFallbackTierService.from_config_file(cfg_path)

    def test_routes_healthy_dual_shards_to_live_persona(self) -> None:
        """Both healthy long-term and short-term shards resolve to LIVE_PERSONA tier."""
        decision = self.service.evaluate_fallback(
            user_id="u_live",
            cohort_id="tech_creators",
            long_term_embedding=(0.45, 0.37, 0.30, 0.24, 0.19, 0.14, 0.09, 0.05),
            long_term_tags={"systems_engineering": 0.6, "ml_infra": 0.4},
            long_term_health=_healthy_report(),
            short_term_embedding=(0.43, 0.39, 0.31, 0.25, 0.18, 0.15, 0.08, 0.06),
            short_term_tags={"ml_infra": 0.7, "open_source": 0.3},
            short_term_health=_healthy_report(),
        )
        self.assertEqual(decision.tier, DegradeTier.LIVE_PERSONA)
        self.assertAlmostEqual(decision.confidence, 1.0, places=4)
        self.assertEqual(decision.ood_rejected_shards, 0)

    def test_routes_single_surviving_shard_to_partial_live_with_prior_blend(self) -> None:
        """When short-term shard is expired, surviving long-term shard routes to PARTIAL_LIVE."""
        decision = self.service.evaluate_fallback(
            user_id="u_partial",
            cohort_id="film_critics",
            long_term_embedding=(0.16, 0.19, 0.47, 0.42, 0.33, 0.21, 0.14, 0.09),
            long_term_tags={"cinematography": 0.6, "world_cinema": 0.4},
            long_term_health=_healthy_report(),
            short_term_embedding=None,
            expired_shard_count=1,
        )
        self.assertEqual(decision.tier, DegradeTier.PARTIAL_LIVE)
        self.assertTrue(decision.used_cohort_prior)
        self.assertIn("after_ttl_expiry", decision.reason_code)
        self.assertAlmostEqual(sum(decision.tags.values()), 1.0, places=5)

    def test_routes_ood_quarantined_known_cohort_to_cohort_prior(self) -> None:
        """When all live shards fail OOD check but cohort is known, falls back to COHORT_PRIOR."""
        decision = self.service.evaluate_fallback(
            user_id="u_ood_cohort",
            cohort_id="indie_gaming",
            long_term_embedding=(20.0,) * 8,
            long_term_tags={"roguelike_design": 1.0},
            long_term_health=_ood_report(),
        )
        self.assertEqual(decision.tier, DegradeTier.COHORT_PRIOR)
        self.assertTrue(decision.used_cohort_prior)
        self.assertEqual(decision.ood_rejected_shards, 1)
        self.assertEqual(decision.reason_code, "cohort_prior_after_ood_quarantine")
        self.assertIn("roguelike_design", decision.tags)

    def test_routes_unknown_cohort_without_live_shards_to_static_hotlist(self) -> None:
        """Unknown cohort with no valid shards falls back to STATIC_HOTLIST."""
        decision = self.service.evaluate_fallback(
            user_id="u_guest",
            cohort_id="unmapped_cohort",
            expired_shard_count=2,
        )
        self.assertEqual(decision.tier, DegradeTier.STATIC_HOTLIST)
        self.assertFalse(decision.used_cohort_prior)
        self.assertEqual(decision.reason_code, "static_hotlist_after_ttl_expiry")
        self.assertGreaterEqual(len(decision.hotlist_item_ids), 4)
        self.assertEqual(len(decision.embedding), 8)

    def test_static_hotlist_enforces_category_diversity_cap(self) -> None:
        """Selected static hotlist entries never exceed hotlist_category_cap per category."""
        chosen = self.service.list_diverse_hotlist(limit=6)
        counts: dict[str, int] = {}
        for item in chosen:
            counts[item.category] = counts.get(item.category, 0) + 1
        for cat, cnt in counts.items():
            self.assertLessEqual(cnt, self.service.policy.hotlist_category_cap, msg=f"category {cat}")

    def test_policy_digest_changes_when_cohort_prior_added(self) -> None:
        """Registering a new cohort prior mutates policy_digest for upstream cache invalidation."""
        before = self.service.policy_digest()
        self.service.register_cohort_prior(
            CohortPriorProfile(
                cohort_id="podcast_fans",
                generation_id="gen_v3",
                embedding=(0.2, 0.2, 0.3, 0.3, 0.25, 0.25, 0.15, 0.15),
                tags={"audio_stories": 0.6, "interviews": 0.4},
            )
        )
        after = self.service.policy_digest()
        self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main()
