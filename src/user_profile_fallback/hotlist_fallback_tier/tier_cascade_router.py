"""Three-tier graceful degradation state machine and diversity-capped hotlist synthesizer."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from user_profile_fallback.hotlist_fallback_tier.contracts import (
    CohortPriorProfile,
    DegradeTier,
    FallbackDecision,
    StaticHotlistEntry,
    TierPolicyConfig,
)
from user_profile_fallback.stale_vector_detector.contracts import VectorHealthReport


def select_diverse_hotlist_entries(
    entries: Sequence[StaticHotlistEntry],
    category_cap: int = 2,
    max_items: int = 6,
) -> list[StaticHotlistEntry]:
    """Select highest-scoring static hotlist entries with per-category diversity cap."""
    ordered = sorted(entries, key=lambda item: (-item.score, item.item_id))
    picked: list[StaticHotlistEntry] = []
    category_counts: dict[str, int] = {}
    cap = max(1, int(category_cap))
    limit = max(1, int(max_items))

    for item in ordered:
        if len(picked) >= limit:
            break
        used = category_counts.get(item.category, 0)
        if used >= cap:
            continue
        picked.append(item)
        category_counts[item.category] = used + 1
    return picked


def synthesize_hotlist_profile(
    entries: Sequence[StaticHotlistEntry],
    vector_dim: int,
    category_cap: int = 2,
    max_items: int = 6,
) -> tuple[tuple[float, ...], dict[str, float], tuple[str, ...]]:
    """Aggregate score-weighted embedding and normalized tag distribution from static hotlist."""
    chosen = select_diverse_hotlist_entries(entries, category_cap=category_cap, max_items=max_items)
    if not chosen:
        uniform = tuple(round(1.0 / math.sqrt(max(1, vector_dim)), 6) for _ in range(vector_dim))
        return uniform, {"community_hot": 1.0}, ()

    acc = [0.0] * vector_dim
    total_score = 0.0
    tag_weights: dict[str, float] = {}
    item_ids: list[str] = []

    for item in chosen:
        weight = max(0.01, float(item.score))
        total_score += weight
        item_ids.append(item.item_id)
        tag_weights[item.tag] = tag_weights.get(item.tag, 0.0) + weight
        for idx in range(min(vector_dim, len(item.embedding))):
            acc[idx] += weight * item.embedding[idx]

    embedding = tuple(val / total_score for val in acc)
    tag_total = sum(tag_weights.values())
    norm_tags = {tag: w / tag_total for tag, w in sorted(tag_weights.items())} if tag_total > 0 else {}
    return embedding, norm_tags, tuple(item_ids)


def blend_embeddings(
    primary: Sequence[float],
    secondary: Sequence[float],
    primary_weight: float,
) -> tuple[float, ...]:
    """Linearly interpolate two equal-length embeddings with clamped weight."""
    alpha = min(max(float(primary_weight), 0.0), 1.0)
    beta = 1.0 - alpha
    dim = min(len(primary), len(secondary))
    return tuple(alpha * primary[i] + beta * secondary[i] for i in range(dim))


def blend_tag_maps(
    primary: Mapping[str, float],
    secondary: Mapping[str, float],
    primary_weight: float,
    max_tags: int = 6,
) -> dict[str, float]:
    """Merge and L1-normalize two tag weight maps with bounded top-K retention."""
    alpha = min(max(float(primary_weight), 0.0), 1.0)
    beta = 1.0 - alpha
    merged: dict[str, float] = {}
    for tag, val in primary.items():
        if val > 0.0:
            merged[tag] = merged.get(tag, 0.0) + alpha * float(val)
    for tag, val in secondary.items():
        if val > 0.0:
            merged[tag] = merged.get(tag, 0.0) + beta * float(val)
    ranked = sorted(merged.items(), key=lambda pair: (-pair[1], pair[0]))[: max(1, max_tags)]
    total = sum(weight for _, weight in ranked)
    if total <= 0.0:
        return {}
    return {tag: weight / total for tag, weight in ranked}


def route_degradation_tier(
    user_id: str,
    cohort_id: str,
    long_term_embedding: Sequence[float] | None,
    long_term_tags: Mapping[str, float],
    long_term_health: VectorHealthReport | None,
    short_term_embedding: Sequence[float] | None,
    short_term_tags: Mapping[str, float],
    short_term_health: VectorHealthReport | None,
    cohort_prior: CohortPriorProfile | None,
    hotlist_entries: Sequence[StaticHotlistEntry],
    policy: TierPolicyConfig,
    expired_shard_count: int = 0,
) -> FallbackDecision:
    """Route a user profile request through LIVE_PERSONA -> PARTIAL_LIVE -> COHORT_PRIOR -> STATIC_HOTLIST."""
    lt_ok = long_term_embedding is not None and (long_term_health is None or long_term_health.healthy)
    st_ok = short_term_embedding is not None and (short_term_health is None or short_term_health.healthy)
    ood_rejected = int(long_term_health is not None and not long_term_health.healthy) + int(
        short_term_health is not None and not short_term_health.healthy
    )

    if lt_ok and st_ok:
        return FallbackDecision(
            user_id=user_id,
            cohort_id=cohort_id,
            tier=DegradeTier.LIVE_PERSONA,
            confidence=policy.tier_confidence.get(DegradeTier.LIVE_PERSONA.value, 1.0),
            reason_code="live_dual_shard_healthy",
            embedding=tuple(float(v) for v in long_term_embedding),  # caller fuses LT+ST
            tags=dict(long_term_tags),
            hotlist_item_ids=(),
            used_cohort_prior=False,
            ood_rejected_shards=ood_rejected,
        )

    if lt_ok or st_ok:
        surviving_vec = tuple(float(v) for v in (long_term_embedding if lt_ok else short_term_embedding or ()))
        surviving_tags = dict(long_term_tags if lt_ok else short_term_tags)
        used_prior = False
        if cohort_prior is not None and len(cohort_prior.embedding) == len(surviving_vec):
            surviving_vec = blend_embeddings(
                surviving_vec,
                cohort_prior.embedding,
                primary_weight=1.0 - policy.partial_prior_blend,
            )
            surviving_tags = blend_tag_maps(
                surviving_tags,
                cohort_prior.tags,
                primary_weight=1.0 - policy.partial_prior_blend,
                max_tags=policy.max_tags,
            )
            used_prior = True
        reason = "partial_long_term_only" if lt_ok else "partial_short_term_only"
        if ood_rejected > 0:
            reason = f"{reason}_after_ood_quarantine"
        elif expired_shard_count > 0:
            reason = f"{reason}_after_ttl_expiry"
        return FallbackDecision(
            user_id=user_id,
            cohort_id=cohort_id,
            tier=DegradeTier.PARTIAL_LIVE,
            confidence=policy.tier_confidence.get(DegradeTier.PARTIAL_LIVE.value, 0.78),
            reason_code=reason,
            embedding=surviving_vec,
            tags=surviving_tags,
            hotlist_item_ids=(),
            used_cohort_prior=used_prior,
            ood_rejected_shards=ood_rejected,
        )

    if cohort_prior is not None:
        if ood_rejected > 0:
            reason = "cohort_prior_after_ood_quarantine"
        elif expired_shard_count > 0:
            reason = "cohort_prior_after_ttl_expiry"
        else:
            reason = "cohort_prior_cold_start"
        return FallbackDecision(
            user_id=user_id,
            cohort_id=cohort_prior.cohort_id,
            tier=DegradeTier.COHORT_PRIOR,
            confidence=policy.tier_confidence.get(DegradeTier.COHORT_PRIOR.value, 0.55),
            reason_code=reason,
            embedding=cohort_prior.embedding,
            tags=dict(cohort_prior.tags),
            hotlist_item_ids=(),
            used_cohort_prior=True,
            ood_rejected_shards=ood_rejected,
        )

    hot_vec, hot_tags, hot_ids = synthesize_hotlist_profile(
        entries=hotlist_entries,
        vector_dim=policy.vector_dim,
        category_cap=policy.hotlist_category_cap,
        max_items=policy.max_tags,
    )
    if ood_rejected > 0:
        reason = "static_hotlist_after_ood_quarantine"
    elif expired_shard_count > 0:
        reason = "static_hotlist_after_ttl_expiry"
    else:
        reason = "static_hotlist_unknown_cohort"
    return FallbackDecision(
        user_id=user_id,
        cohort_id=cohort_id,
        tier=DegradeTier.STATIC_HOTLIST,
        confidence=policy.tier_confidence.get(DegradeTier.STATIC_HOTLIST.value, 0.30),
        reason_code=reason,
        embedding=hot_vec,
        tags=hot_tags,
        hotlist_item_ids=hot_ids,
        used_cohort_prior=False,
        ood_rejected_shards=ood_rejected,
    )
