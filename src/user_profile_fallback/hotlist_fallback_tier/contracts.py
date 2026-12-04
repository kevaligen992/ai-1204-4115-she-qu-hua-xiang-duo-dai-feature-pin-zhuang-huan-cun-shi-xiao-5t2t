"""Data contracts for M5 hotlist_fallback_tier."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DegradeTier(str, Enum):
    """Graceful degradation tier for assembled community user profiles."""

    LIVE_PERSONA = "LIVE_PERSONA"
    PARTIAL_LIVE = "PARTIAL_LIVE"
    COHORT_PRIOR = "COHORT_PRIOR"
    STATIC_HOTLIST = "STATIC_HOTLIST"


@dataclass(frozen=True)
class CohortPriorProfile:
    """Interest prior representing an active community cohort."""

    cohort_id: str
    generation_id: str
    embedding: tuple[float, ...]
    tags: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CohortPriorProfile":
        return cls(
            cohort_id=str(raw["cohort_id"]),
            generation_id=str(raw.get("generation_id", "gen_v3")),
            embedding=tuple(float(v) for v in raw["embedding"]),
            tags={str(k): float(v) for k, v in (raw.get("tags") or {}).items()},
        )


@dataclass(frozen=True)
class StaticHotlistEntry:
    """One ranked item in the static community hotlist snapshot."""

    item_id: str
    category: str
    tag: str
    score: float
    embedding: tuple[float, ...]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "StaticHotlistEntry":
        return cls(
            item_id=str(raw["item_id"]),
            category=str(raw["category"]),
            tag=str(raw["tag"]),
            score=float(raw["score"]),
            embedding=tuple(float(v) for v in raw["embedding"]),
        )


@dataclass(frozen=True)
class TierPolicyConfig:
    """Configurable degradation weights, confidence levels, and diversity caps."""

    vector_dim: int = 8
    max_tags: int = 6
    hotlist_category_cap: int = 2
    partial_prior_blend: float = 0.22
    tier_confidence: dict[str, float] = field(
        default_factory=lambda: {
            "LIVE_PERSONA": 1.0,
            "PARTIAL_LIVE": 0.78,
            "COHORT_PRIOR": 0.55,
            "STATIC_HOTLIST": 0.30,
        }
    )


@dataclass(frozen=True)
class FallbackDecision:
    """Selected tier, fallback vector/tags, confidence score, and explainable reason codes."""

    user_id: str
    cohort_id: str
    tier: DegradeTier
    confidence: float
    reason_code: str
    embedding: tuple[float, ...]
    tags: dict[str, float]
    hotlist_item_ids: tuple[str, ...] = ()
    used_cohort_prior: bool = False
    ood_rejected_shards: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "cohort_id": self.cohort_id,
            "tier": self.tier.value,
            "confidence": round(self.confidence, 4),
            "reason_code": self.reason_code,
            "embedding": [round(v, 6) for v in self.embedding],
            "tags": {k: round(v, 6) for k, v in self.tags.items()},
            "hotlist_item_ids": list(self.hotlist_item_ids),
            "used_cohort_prior": self.used_cohort_prior,
            "ood_rejected_shards": self.ood_rejected_shards,
        }
