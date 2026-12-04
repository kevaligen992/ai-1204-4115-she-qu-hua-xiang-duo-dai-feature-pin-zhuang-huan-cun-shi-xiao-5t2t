"""M4: Welford variance-stabilized vector dispersion and causal OOD embedding guard."""

from user_profile_fallback.stale_vector_detector.contracts import (
    BaselineFitRequest,
    BaselineSampleRecord,
    CohortBaselineStats,
    EmbeddingAnomalyFlag,
    TemporalSplitAudit,
    VectorHealthReport,
)
from user_profile_fallback.stale_vector_detector.service import StaleVectorDetectorService

__all__ = [
    "BaselineFitRequest",
    "BaselineSampleRecord",
    "CohortBaselineStats",
    "EmbeddingAnomalyFlag",
    "StaleVectorDetectorService",
    "TemporalSplitAudit",
    "VectorHealthReport",
]
