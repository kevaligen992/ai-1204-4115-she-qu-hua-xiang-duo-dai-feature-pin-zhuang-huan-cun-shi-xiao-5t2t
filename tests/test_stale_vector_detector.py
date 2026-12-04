"""Unit tests for M4 stale_vector_detector covering TRAP-32, TRAP-42, and TRAP-44."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from user_profile_fallback.core.profile_db import ProfileSQLiteStore
from user_profile_fallback.stale_vector_detector.contracts import (
    BaselineFitRequest,
    BaselineSampleRecord,
    EmbeddingAnomalyFlag,
)
from user_profile_fallback.stale_vector_detector.service import StaleVectorDetectorService


class TestStaleVectorDetector(unittest.TestCase):
    """Tests for M4 Welford variance stability, causal baseline split, and OOD rejection."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "m4.sqlite3"
        self.store = ProfileSQLiteStore(self.db_path)
        self.service = StaleVectorDetectorService(self.store, expected_dim=8)
        self.normal_fixture = Path(__file__).resolve().parents[1] / "sample_data" / "community_profile_shards.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_trap32_welford_variance_remains_accurate_under_large_offset(self) -> None:
        """TRAP-32: Welford algorithm avoids catastrophic cancellation for 1e7 + small perturbation."""
        base_offsets = [0.01, 0.02, 0.015, 0.025, 0.018, 0.022, 0.012, 0.028]
        shifted = [1e7 + x for x in base_offsets]
        _, var_base = self.service.compute_offset_safe_dispersion(base_offsets)
        mean_shifted, var_shifted = self.service.compute_offset_safe_dispersion(shifted)
        self.assertGreater(var_shifted, 0.0)
        self.assertAlmostEqual(var_shifted, var_base, places=8)
        self.assertAlmostEqual(mean_shifted - 1e7, sum(base_offsets) / len(base_offsets), places=5)

    def test_trap42_causal_baseline_excludes_future_user_updates(self) -> None:
        """TRAP-42: Future samples with issued_at >= eval_cutoff_ts never leak into cohort baseline."""
        cutoff = 1733298000
        historical = [
            BaselineSampleRecord("u1", "tech_creators", "gen_v3", 1733291000, (0.45, 0.39, 0.30, 0.25, 0.20, 0.14, 0.09, 0.06)),
            BaselineSampleRecord("u2", "tech_creators", "gen_v3", 1733292000, (0.49, 0.36, 0.33, 0.22, 0.17, 0.15, 0.10, 0.04)),
            BaselineSampleRecord("u3", "tech_creators", "gen_v3", 1733293000, (0.43, 0.41, 0.29, 0.26, 0.18, 0.12, 0.08, 0.07)),
        ]
        future_poison = [
            BaselineSampleRecord("u_fut1", "tech_creators", "gen_v3", 1733298000, (50.0,) * 8),
            BaselineSampleRecord("u_fut2", "tech_creators", "gen_v3", 1733305000, (80.0,) * 8),
        ]
        stats, audit = self.service.fit_and_persist_baseline(
            BaselineFitRequest(
                cohort_id="tech_creators",
                generation_id="gen_v3",
                eval_cutoff_ts=cutoff,
                samples=tuple(historical + future_poison),
            )
        )
        self.assertEqual(audit.included_historical, 3)
        self.assertEqual(audit.excluded_future, 2)
        self.assertLess(audit.max_included_ts, cutoff)
        self.assertLess(stats.norm_mean, 1.5)
        self.assertEqual(stats.sample_count, 3)

    def test_trap44_rejects_ood_norm_and_zscore_corrupted_embedding(self) -> None:
        """TRAP-44: Extreme OOD vector spike is quarantined against causal cohort baseline."""
        self.service.fit_baselines_from_fixture(self.normal_fixture)
        report = self.service.inspect_vector(
            embedding=(18.5, -14.2, 22.0, 9.8, -11.3, 15.4, -8.9, 12.1),
            cohort_id="indie_gaming",
            generation_id="gen_v3",
        )
        self.assertFalse(report.healthy)
        self.assertTrue(report.quarantined)
        self.assertIn(EmbeddingAnomalyFlag.NORM_OOD, report.flags)
        self.assertIn(EmbeddingAnomalyFlag.DIM_ZSCORE_OOD, report.flags)

    def test_trap44_rejects_nan_and_inf_embeddings(self) -> None:
        """TRAP-44: Embeddings containing NaN or Inf are immediately quarantined."""
        nan_report = self.service.inspect_vector(
            embedding=(0.4, math.nan, 0.3, 0.2, 0.1, 0.1, 0.1, 0.1),
            cohort_id="tech_creators",
            generation_id="gen_v3",
        )
        self.assertFalse(nan_report.healthy)
        self.assertIn(EmbeddingAnomalyFlag.NON_FINITE, nan_report.flags)

        inf_report = self.service.inspect_vector(
            embedding=(0.4, 0.3, math.inf, 0.2, 0.1, 0.1, 0.1, 0.1),
            cohort_id="tech_creators",
            generation_id="gen_v3",
        )
        self.assertFalse(inf_report.healthy)
        self.assertIn(EmbeddingAnomalyFlag.NON_FINITE, inf_report.flags)

    def test_rejects_collapsed_constant_zero_variance_embedding(self) -> None:
        """Constant-fill vector with zero within-vector variance triggers COLLAPSED_VARIANCE."""
        report = self.service.inspect_vector(
            embedding=(0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25),
            cohort_id="unknown_cohort",
            generation_id="gen_v3",
        )
        self.assertFalse(report.healthy)
        self.assertIn(EmbeddingAnomalyFlag.COLLAPSED_VARIANCE, report.flags)

    def test_rejects_dimension_mismatch_embedding(self) -> None:
        """Vector whose length differs from expected_dim triggers DIM_MISMATCH."""
        report = self.service.inspect_vector(
            embedding=(0.4, 0.3, 0.2, 0.1),
            cohort_id="tech_creators",
            generation_id="gen_v3",
            expected_dim=8,
        )
        self.assertFalse(report.healthy)
        self.assertIn(EmbeddingAnomalyFlag.DIM_MISMATCH, report.flags)

    def test_healthy_in_distribution_vector_passes_inspection(self) -> None:
        """Normal community embedding within cohort baseline passes without flags."""
        self.service.fit_baselines_from_fixture(self.normal_fixture)
        report = self.service.inspect_vector(
            embedding=(0.46, 0.38, 0.31, 0.24, 0.19, 0.14, 0.09, 0.05),
            cohort_id="tech_creators",
            generation_id="gen_v3",
        )
        self.assertTrue(report.healthy)
        self.assertFalse(report.quarantined)
        self.assertEqual(report.flags, ())


if __name__ == "__main__":
    unittest.main()
