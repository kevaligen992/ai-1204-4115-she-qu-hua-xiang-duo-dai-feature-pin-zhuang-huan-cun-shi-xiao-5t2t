"""Data contracts for M4 stale_vector_detector."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class EmbeddingAnomalyFlag(str, Enum):
    """Enumerated embedding corruption and out-of-distribution flags."""

    NON_FINITE = "non_finite_value"
    DIM_MISMATCH = "dimension_mismatch"
    ZERO_NORM = "zero_norm_vector"
    COLLAPSED_VARIANCE = "collapsed_zero_variance"
    NORM_OOD = "l2_norm_out_of_distribution"
    DIM_ZSCORE_OOD = "dimension_zscore_out_of_distribution"


@dataclass(frozen=True)
class BaselineSampleRecord:
    """Timestamped historical vector used to fit causal cohort baselines."""

    user_id: str
    cohort_id: str
    generation_id: str
    issued_at: int
    embedding: tuple[float, ...]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BaselineSampleRecord":
        return cls(
            user_id=str(raw["user_id"]),
            cohort_id=str(raw["cohort_id"]),
            generation_id=str(raw["generation_id"]),
            issued_at=int(raw["issued_at"]),
            embedding=tuple(float(v) for v in raw["embedding"]),
        )


@dataclass(frozen=True)
class TemporalSplitAudit:
    """Audit summary proving no future samples leaked past eval_cutoff_ts (TRAP-42)."""

    cutoff_ts: int
    total_candidates: int
    included_historical: int
    excluded_future: int
    max_included_ts: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cutoff_ts": self.cutoff_ts,
            "total_candidates": self.total_candidates,
            "included_historical": self.included_historical,
            "excluded_future": self.excluded_future,
            "max_included_ts": self.max_included_ts,
        }


@dataclass(frozen=True)
class CohortBaselineStats:
    """Welford-stabilized cohort baseline distribution for one generation."""

    cohort_id: str
    generation_id: str
    cutoff_ts: int
    sample_count: int
    dim_means: tuple[float, ...]
    dim_variances: tuple[float, ...]
    norm_mean: float
    norm_std: float

    @property
    def vector_dim(self) -> int:
        return len(self.dim_means)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "generation_id": self.generation_id,
            "cutoff_ts": self.cutoff_ts,
            "sample_count": self.sample_count,
            "dim_means": [round(v, 6) for v in self.dim_means],
            "dim_variances": [round(v, 8) for v in self.dim_variances],
            "norm_mean": round(self.norm_mean, 6),
            "norm_std": round(self.norm_std, 6),
        }


@dataclass(frozen=True)
class BaselineFitRequest:
    """Request to calibrate cohort baselines strictly before eval_cutoff_ts."""

    cohort_id: str
    generation_id: str
    eval_cutoff_ts: int
    samples: tuple[BaselineSampleRecord, ...]


@dataclass(frozen=True)
class VectorHealthReport:
    """Inspection verdict for a single user profile embedding."""

    healthy: bool
    quarantined: bool
    l2_norm: float
    within_vector_variance: float
    norm_zscore: float
    max_dim_zscore: float
    flags: tuple[EmbeddingAnomalyFlag, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "healthy": self.healthy,
            "quarantined": self.quarantined,
            "l2_norm": round(self.l2_norm, 6),
            "within_vector_variance": round(self.within_vector_variance, 8),
            "norm_zscore": round(self.norm_zscore, 4),
            "max_dim_zscore": round(self.max_dim_zscore, 4),
            "flags": [flag.value for flag in self.flags],
            "reason": self.reason,
        }
