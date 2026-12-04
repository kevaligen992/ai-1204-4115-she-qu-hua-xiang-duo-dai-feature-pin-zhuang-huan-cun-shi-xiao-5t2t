"""Welford numerically stable variance engine, causal baseline filter, and OOD guard."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

from user_profile_fallback.core.profile_db import CorruptedEmbeddingError
from user_profile_fallback.stale_vector_detector.contracts import (
    BaselineSampleRecord,
    CohortBaselineStats,
    EmbeddingAnomalyFlag,
    TemporalSplitAudit,
    VectorHealthReport,
)


def welford_scalar_stats(values: Sequence[float]) -> tuple[float, float]:
    """Compute (mean, population_variance) using Welford's one-pass algorithm (TRAP-32).

    Resistant to catastrophic cancellation on large-offset sequences such as [1e7 + eps].
    """
    count = 0
    mean = 0.0
    m2 = 0.0
    for val in values:
        if not math.isfinite(val):
            raise CorruptedEmbeddingError("Non-finite value encountered during Welford update")
        count += 1
        delta = val - mean
        mean += delta / count
        delta2 = val - mean
        m2 += delta * delta2
    if count == 0:
        return 0.0, 0.0
    variance = max(0.0, m2 / count)
    return mean, variance


def welford_vector_stats(
    vectors: Sequence[Sequence[float]],
) -> tuple[tuple[float, ...], tuple[float, ...], float, float]:
    """Compute per-dimension Welford (mean, variance) and L2-norm (mean, std) across vectors."""
    if not vectors:
        raise CorruptedEmbeddingError("Cannot compute Welford statistics on an empty sample set")
    dim = len(vectors[0])
    if dim == 0:
        raise CorruptedEmbeddingError("Embedding vectors must be non-empty")

    means = [0.0] * dim
    m2_acc = [0.0] * dim
    norm_mean = 0.0
    norm_m2 = 0.0
    count = 0

    for vec in vectors:
        if len(vec) != dim:
            raise CorruptedEmbeddingError(f"Inconsistent vector dimension {len(vec)} != {dim}")
        sq_sum = 0.0
        for val in vec:
            if not math.isfinite(val):
                raise CorruptedEmbeddingError("Non-finite value in baseline vector")
            sq_sum += val * val
        count += 1
        for idx, val in enumerate(vec):
            delta = val - means[idx]
            means[idx] += delta / count
            delta2 = val - means[idx]
            m2_acc[idx] += delta * delta2

        norm = math.sqrt(sq_sum)
        norm_delta = norm - norm_mean
        norm_mean += norm_delta / count
        norm_delta2 = norm - norm_mean
        norm_m2 += norm_delta * norm_delta2

    denom = float(count - 1) if count > 1 else 1.0
    variances = tuple(max(0.0, acc / denom) for acc in m2_acc)
    norm_std = math.sqrt(max(0.0, norm_m2 / denom))
    return tuple(means), variances, norm_mean, norm_std


def filter_causal_baseline_samples(
    samples: Iterable[BaselineSampleRecord],
    cohort_id: str,
    generation_id: str,
    eval_cutoff_ts: int,
) -> tuple[list[BaselineSampleRecord], TemporalSplitAudit]:
    """Filter calibration vectors strictly to issued_at < eval_cutoff_ts (TRAP-42)."""
    accepted: list[BaselineSampleRecord] = []
    excluded_future = 0
    total_matching = 0
    max_ts: int | None = None

    for sample in samples:
        if sample.cohort_id != cohort_id or sample.generation_id != generation_id:
            continue
        total_matching += 1
        if sample.issued_at >= eval_cutoff_ts:
            excluded_future += 1
            continue
        accepted.append(sample)
        if max_ts is None or sample.issued_at > max_ts:
            max_ts = sample.issued_at

    audit = TemporalSplitAudit(
        cutoff_ts=eval_cutoff_ts,
        total_candidates=total_matching,
        included_historical=len(accepted),
        excluded_future=excluded_future,
        max_included_ts=max_ts,
    )
    return accepted, audit


def fit_causal_cohort_baseline(
    samples: Iterable[BaselineSampleRecord],
    cohort_id: str,
    generation_id: str,
    eval_cutoff_ts: int,
) -> tuple[CohortBaselineStats, TemporalSplitAudit]:
    """Fit Welford cohort baseline strictly using pre-cutoff historical embeddings."""
    historical, audit = filter_causal_baseline_samples(
        samples=samples,
        cohort_id=cohort_id,
        generation_id=generation_id,
        eval_cutoff_ts=eval_cutoff_ts,
    )
    if not historical:
        raise CorruptedEmbeddingError(
            f"No causal historical samples before cutoff {eval_cutoff_ts} "
            f"for cohort='{cohort_id}' generation='{generation_id}'"
        )
    means, variances, norm_mean, norm_std = welford_vector_stats([s.embedding for s in historical])
    stats = CohortBaselineStats(
        cohort_id=cohort_id,
        generation_id=generation_id,
        cutoff_ts=eval_cutoff_ts,
        sample_count=len(historical),
        dim_means=means,
        dim_variances=variances,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )
    return stats, audit


def evaluate_embedding_health(
    embedding: Sequence[float],
    expected_dim: int,
    baseline: CohortBaselineStats | None = None,
    ood_norm_sigma: float = 3.5,
    ood_dim_z_limit: float = 4.5,
    min_variance_floor: float = 1e-6,
) -> VectorHealthReport:
    """Detect corrupted, collapsed, and out-of-distribution embeddings (TRAP-32 & TRAP-44)."""
    flags: list[EmbeddingAnomalyFlag] = []
    if len(embedding) != expected_dim:
        return VectorHealthReport(
            healthy=False,
            quarantined=True,
            l2_norm=0.0,
            within_vector_variance=0.0,
            norm_zscore=0.0,
            max_dim_zscore=0.0,
            flags=(EmbeddingAnomalyFlag.DIM_MISMATCH,),
            reason=f"dimension_mismatch:{len(embedding)}!={expected_dim}",
        )

    if any(not math.isfinite(val) for val in embedding):
        return VectorHealthReport(
            healthy=False,
            quarantined=True,
            l2_norm=0.0,
            within_vector_variance=0.0,
            norm_zscore=0.0,
            max_dim_zscore=0.0,
            flags=(EmbeddingAnomalyFlag.NON_FINITE,),
            reason="non_finite_embedding_value",
        )

    l2_norm = math.sqrt(sum(val * val for val in embedding))
    _, within_var = welford_scalar_stats(embedding)

    if l2_norm <= 1e-9:
        flags.append(EmbeddingAnomalyFlag.ZERO_NORM)
    if within_var < min_variance_floor:
        flags.append(EmbeddingAnomalyFlag.COLLAPSED_VARIANCE)

    norm_z = 0.0
    max_dim_z = 0.0
    if baseline is not None and baseline.vector_dim == expected_dim:
        norm_scale = max(baseline.norm_std, 0.08 * max(baseline.norm_mean, 1.0), 1e-4)
        norm_z = abs(l2_norm - baseline.norm_mean) / norm_scale
        if norm_z > ood_norm_sigma:
            flags.append(EmbeddingAnomalyFlag.NORM_OOD)

        for idx, val in enumerate(embedding):
            dim_std = math.sqrt(max(baseline.dim_variances[idx], 1e-4))
            z_val = abs(val - baseline.dim_means[idx]) / dim_std
            if z_val > max_dim_z:
                max_dim_z = z_val
        if max_dim_z > ood_dim_z_limit:
            flags.append(EmbeddingAnomalyFlag.DIM_ZSCORE_OOD)
    else:
        if l2_norm > 8.0 * math.sqrt(expected_dim):
            flags.append(EmbeddingAnomalyFlag.NORM_OOD)

    if flags:
        return VectorHealthReport(
            healthy=False,
            quarantined=True,
            l2_norm=l2_norm,
            within_vector_variance=within_var,
            norm_zscore=norm_z,
            max_dim_zscore=max_dim_z,
            flags=tuple(flags),
            reason=",".join(flag.value for flag in flags),
        )
    return VectorHealthReport(
        healthy=True,
        quarantined=False,
        l2_norm=l2_norm,
        within_vector_variance=within_var,
        norm_zscore=norm_z,
        max_dim_zscore=max_dim_z,
        flags=(),
        reason="healthy",
    )
