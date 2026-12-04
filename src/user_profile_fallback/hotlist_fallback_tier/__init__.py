"""M5: Three-tier graceful degradation engine (live persona -> cohort prior -> static hotlist)."""

from user_profile_fallback.hotlist_fallback_tier.contracts import (
    CohortPriorProfile,
    DegradeTier,
    FallbackDecision,
    StaticHotlistEntry,
    TierPolicyConfig,
)
from user_profile_fallback.hotlist_fallback_tier.service import HotlistFallbackTierService

__all__ = [
    "CohortPriorProfile",
    "DegradeTier",
    "FallbackDecision",
    "HotlistFallbackTierService",
    "StaticHotlistEntry",
    "TierPolicyConfig",
]
