"""Service facade for M4 stale_vector_detector backed by SQLite WAL."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable, Sequence

from user_profile_fallback.core.profile_db import ProfileSQLiteStore, read_json_file
from user_profile_fallback.profile_shard_loader.contracts import ProfileShardRecord
from user_profile_fallback.stale_vector_detector.contracts import (
    BaselineFitRequest,
    BaselineSampleRecord,
    CohortBaselineStats,
    TemporalSplitAudit,
    VectorHealthReport,
)
from user_profile_fallback.stale_vector_detector.welford_ood_guard import (
    evaluate_embedding_health,
    fit_causal_cohort_baseline,
    welford_scalar_stats,
)


class StaleVectorDetectorService:
    """Fits causal cohort baselines and quarantines corrupted or OOD profile embeddings."""

    def __init__(
        self,
        store: ProfileSQLiteStore,
        expected_dim: int = 8,
        ood_norm_sigma: float = 3.5,
        ood_dim_z_limit: float = 4.5,
        min_variance_floor: float = 1e-6,
    ) -> None:
        self._store = store
        self._expected_dim = int(expected_dim)
        self._ood_norm_sigma = float(ood_norm_sigma)
        self._ood_dim_z_limit = float(ood_dim_z_limit)
        self._min_variance_floor = float(min_variance_floor)

    def fit_and_persist_baseline(
        self,
        request: BaselineFitRequest,
        now_ts: int | None = None,
    ) -> tuple[CohortBaselineStats, TemporalSplitAudit]:
        """Calibrate causal cohort baseline strictly before eval_cutoff_ts and persist in SQLite."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        stats, audit = fit_causal_cohort_baseline(
            samples=request.samples,
            cohort_id=request.cohort_id,
            generation_id=request.generation_id,
            eval_cutoff_ts=request.eval_cutoff_ts,
        )
        with self._store.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO vector_cohort_baselines (
                    cohort_id, generation_id, cutoff_ts, sample_count,
                    mean_json, variance_json, norm_mean, norm_std, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cohort_id, generation_id) DO UPDATE SET
                    cutoff_ts = excluded.cutoff_ts,
                    sample_count = excluded.sample_count,
                    mean_json = excluded.mean_json,
                    variance_json = excluded.variance_json,
                    norm_mean = excluded.norm_mean,
                    norm_std = excluded.norm_std,
                    updated_at = excluded.updated_at
                """,
                (
                    stats.cohort_id,
                    stats.generation_id,
                    stats.cutoff_ts,
                    stats.sample_count,
                    json.dumps(list(stats.dim_means), separators=(",", ":")),
                    json.dumps(list(stats.dim_variances), separators=(",", ":")),
                    stats.norm_mean,
                    stats.norm_std,
                    ts,
                ),
            )
        return stats, audit

    def fit_baselines_from_fixture(
        self,
        fixture_path: str | Path,
        eval_cutoff_ts: int | None = None,
        extra_samples: Iterable[BaselineSampleRecord] = (),
    ) -> dict[str, TemporalSplitAudit]:
        """Load baseline samples from a JSON fixture and fit all cohorts causally."""
        payload = read_json_file(fixture_path)
        cutoff = int(payload["baseline_cutoff_ts"]) if eval_cutoff_ts is None else int(eval_cutoff_ts)
        samples = [BaselineSampleRecord.from_dict(item) for item in payload.get("baseline_vectors", [])]
        samples.extend(extra_samples)

        cohort_gen_pairs = sorted({(s.cohort_id, s.generation_id) for s in samples})
        audits: dict[str, TemporalSplitAudit] = {}
        for cohort_id, gen_id in cohort_gen_pairs:
            matching_hist = [
                s for s in samples
                if s.cohort_id == cohort_id and s.generation_id == gen_id and s.issued_at < cutoff
            ]
            if not matching_hist:
                continue
            _, audit = self.fit_and_persist_baseline(
                BaselineFitRequest(
                    cohort_id=cohort_id,
                    generation_id=gen_id,
                    eval_cutoff_ts=cutoff,
                    samples=tuple(samples),
                ),
                now_ts=payload.get("reference_now_ts"),
            )
            audits[f"{cohort_id}:{gen_id}"] = audit
        return audits

    def get_baseline(self, cohort_id: str, generation_id: str) -> CohortBaselineStats | None:
        """Load persisted cohort baseline statistics from SQLite WAL."""
        row = self._store.query_one(
            """
            SELECT cohort_id, generation_id, cutoff_ts, sample_count,
                   mean_json, variance_json, norm_mean, norm_std
            FROM vector_cohort_baselines
            WHERE cohort_id = ? AND generation_id = ?
            """,
            (cohort_id, generation_id),
        )
        if row is None:
            return None
        return CohortBaselineStats(
            cohort_id=str(row["cohort_id"]),
            generation_id=str(row["generation_id"]),
            cutoff_ts=int(row["cutoff_ts"]),
            sample_count=int(row["sample_count"]),
            dim_means=tuple(float(v) for v in json.loads(row["mean_json"])),
            dim_variances=tuple(float(v) for v in json.loads(row["variance_json"])),
            norm_mean=float(row["norm_mean"]),
            norm_std=float(row["norm_std"]),
        )

    def inspect_vector(
        self,
        embedding: Sequence[float],
        cohort_id: str,
        generation_id: str,
        expected_dim: int | None = None,
    ) -> VectorHealthReport:
        """Evaluate an embedding against its causal cohort baseline and variance floor."""
        dim = self._expected_dim if expected_dim is None else int(expected_dim)
        baseline = self.get_baseline(cohort_id, generation_id)
        return evaluate_embedding_health(
            embedding=embedding,
            expected_dim=dim,
            baseline=baseline,
            ood_norm_sigma=self._ood_norm_sigma,
            ood_dim_z_limit=self._ood_dim_z_limit,
            min_variance_floor=self._min_variance_floor,
        )

    def inspect_shard(self, shard: ProfileShardRecord, expected_dim: int | None = None) -> VectorHealthReport:
        """Inspect a ProfileShardRecord embedding directly."""
        return self.inspect_vector(
            embedding=shard.embedding,
            cohort_id=shard.cohort_id,
            generation_id=shard.generation_id,
            expected_dim=expected_dim,
        )

    def compute_offset_safe_dispersion(self, values: Sequence[float]) -> tuple[float, float]:
        """Expose Welford scalar mean/variance for diagnostics and numerical stability tests."""
        return welford_scalar_stats(values)
