"""Service facade for M5 hotlist_fallback_tier."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

from user_profile_fallback.core.profile_db import compute_stable_digest, read_json_file
from user_profile_fallback.hotlist_fallback_tier.contracts import (
    CohortPriorProfile,
    FallbackDecision,
    StaticHotlistEntry,
    TierPolicyConfig,
)
from user_profile_fallback.hotlist_fallback_tier.tier_cascade_router import (
    route_degradation_tier,
    select_diverse_hotlist_entries,
)
from user_profile_fallback.stale_vector_detector.contracts import VectorHealthReport


class HotlistFallbackTierService:
    """Loads cohort priors and static hotlist snapshots and routes degraded user profiles."""

    def __init__(
        self,
        policy: TierPolicyConfig | None = None,
        cohort_priors: Mapping[str, CohortPriorProfile] | None = None,
        static_hotlist: Sequence[StaticHotlistEntry] | None = None,
    ) -> None:
        self._policy = policy or TierPolicyConfig()
        self._cohort_priors: dict[str, CohortPriorProfile] = dict(cohort_priors or {})
        self._static_hotlist: list[StaticHotlistEntry] = list(static_hotlist or ())

    @classmethod
    def from_config_file(cls, config_path: str | Path) -> "HotlistFallbackTierService":
        """Construct service from configs/profile_tiers.json."""
        raw = read_json_file(config_path)
        policy = TierPolicyConfig(
            vector_dim=int(raw.get("vector_dim", 8)),
            max_tags=int(raw.get("max_tags_per_bundle", 6)),
            hotlist_category_cap=int(raw.get("hotlist_category_cap", 2)),
            tier_confidence={
                str(k): float(v) for k, v in (raw.get("tier_confidence") or {}).items()
            },
        )
        priors: dict[str, CohortPriorProfile] = {}
        for cohort_id, item in (raw.get("cohort_priors") or {}).items():
            priors[str(cohort_id)] = CohortPriorProfile.from_dict(item)
        hotlist = [StaticHotlistEntry.from_dict(item) for item in (raw.get("static_hotlist") or [])]
        return cls(policy=policy, cohort_priors=priors, static_hotlist=hotlist)

    @property
    def policy(self) -> TierPolicyConfig:
        return self._policy

    def policy_digest(self) -> str:
        """Return deterministic digest of current fallback policy, priors, and hotlist snapshot."""
        payload = {
            "vector_dim": self._policy.vector_dim,
            "max_tags": self._policy.max_tags,
            "hotlist_category_cap": self._policy.hotlist_category_cap,
            "tier_confidence": dict(sorted(self._policy.tier_confidence.items())),
            "cohorts": sorted(self._cohort_priors.keys()),
            "hotlist_ids": [entry.item_id for entry in self._static_hotlist],
        }
        return compute_stable_digest(payload)

    def register_cohort_prior(self, prior: CohortPriorProfile) -> None:
        """Register or replace a cohort interest prior."""
        self._cohort_priors[prior.cohort_id] = prior

    def get_cohort_prior(self, cohort_id: str) -> CohortPriorProfile | None:
        """Retrieve a configured cohort prior if available."""
        return self._cohort_priors.get(cohort_id)

    def replace_static_hotlist(self, entries: Sequence[StaticHotlistEntry]) -> None:
        """Replace the active static hotlist fallback snapshot."""
        self._static_hotlist = list(entries)

    def list_diverse_hotlist(self, limit: int | None = None) -> list[StaticHotlistEntry]:
        """Return diversity-capped static hotlist entries."""
        max_items = self._policy.max_tags if limit is None else int(limit)
        return select_diverse_hotlist_entries(
            self._static_hotlist,
            category_cap=self._policy.hotlist_category_cap,
            max_items=max_items,
        )

    def evaluate_fallback(
        self,
        user_id: str,
        cohort_id: str,
        long_term_embedding: Sequence[float] | None = None,
        long_term_tags: Mapping[str, float] | None = None,
        long_term_health: VectorHealthReport | None = None,
        short_term_embedding: Sequence[float] | None = None,
        short_term_tags: Mapping[str, float] | None = None,
        short_term_health: VectorHealthReport | None = None,
        expired_shard_count: int = 0,
    ) -> FallbackDecision:
        """Route user state to the appropriate degradation tier."""
        prior = self._cohort_priors.get(cohort_id)
        return route_degradation_tier(
            user_id=user_id,
            cohort_id=cohort_id,
            long_term_embedding=long_term_embedding,
            long_term_tags=long_term_tags or {},
            long_term_health=long_term_health,
            short_term_embedding=short_term_embedding,
            short_term_tags=short_term_tags or {},
            short_term_health=short_term_health,
            cohort_prior=prior,
            hotlist_entries=self._static_hotlist,
            policy=self._policy,
            expired_shard_count=expired_shard_count,
        )
