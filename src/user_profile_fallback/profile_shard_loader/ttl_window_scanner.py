"""Half-open TTL validity window scanner and multi-version shard selector."""

from __future__ import annotations

import math
from typing import Iterable

from user_profile_fallback.core.profile_db import ShardWindowError
from user_profile_fallback.profile_shard_loader.contracts import (
    ProfileShardRecord,
    ShardKind,
    ShardLoadOutcome,
    WindowAuditEntry,
)


def validate_half_open_window(issued_at: int, expires_at: int, shard_id: str) -> None:
    """Validate that a shard defines a strictly non-empty half-open interval [issued_at, expires_at)."""
    if issued_at < 0 or expires_at <= 0:
        raise ShardWindowError(
            f"Shard '{shard_id}' has negative or non-positive timestamps: [{issued_at}, {expires_at})"
        )
    if expires_at <= issued_at:
        raise ShardWindowError(
            f"Shard '{shard_id}' has inverted or empty half-open TTL window [{issued_at}, {expires_at})"
        )


def is_timestamp_in_half_open_window(now_ts: int, issued_at: int, expires_at: int) -> bool:
    """Enforce TRAP-23 half-open validity interval [issued_at, expires_at): expires_at is excluded."""
    return issued_at <= now_ts < expires_at


def compute_freshness_weight(
    now_ts: int,
    issued_at: int,
    expires_at: int,
    half_life_ratio: float = 0.65,
) -> float:
    """Compute bounded exponential freshness weight in (0, 1] inside [issued_at, expires_at)."""
    if not is_timestamp_in_half_open_window(now_ts, issued_at, expires_at):
        return 0.0
    span = float(expires_at - issued_at)
    elapsed = float(now_ts - issued_at)
    progress = min(max(elapsed / span, 0.0), 1.0)
    decay_rate = math.log(2.0) / max(half_life_ratio, 0.05)
    weight = math.exp(-decay_rate * progress)
    return max(0.05, min(1.0, weight))


def _generation_sort_rank(generation_id: str) -> tuple[int, str]:
    digits = "".join(ch for ch in generation_id if ch.isdigit())
    numeric = int(digits) if digits else 0
    return (numeric, generation_id)


def evaluate_shard_window(
    shard: ProfileShardRecord,
    now_ts: int,
    allowed_generations: tuple[str, ...] = (),
) -> WindowAuditEntry:
    """Evaluate a single shard against half-open TTL [issued_at, expires_at) and generation filters."""
    validate_half_open_window(shard.issued_at, shard.expires_at, shard.shard_id)
    if allowed_generations and shard.generation_id not in allowed_generations:
        return WindowAuditEntry(
            shard_id=shard.shard_id,
            shard_kind=shard.shard_kind,
            generation_id=shard.generation_id,
            issued_at=shard.issued_at,
            expires_at=shard.expires_at,
            accepted=False,
            reason="generation_filtered",
            remaining_ttl_sec=max(0, shard.expires_at - now_ts),
            freshness_weight=0.0,
        )
    if now_ts < shard.issued_at:
        return WindowAuditEntry(
            shard_id=shard.shard_id,
            shard_kind=shard.shard_kind,
            generation_id=shard.generation_id,
            issued_at=shard.issued_at,
            expires_at=shard.expires_at,
            accepted=False,
            reason="not_yet_active",
            remaining_ttl_sec=shard.expires_at - shard.issued_at,
            freshness_weight=0.0,
        )
    if now_ts >= shard.expires_at:
        return WindowAuditEntry(
            shard_id=shard.shard_id,
            shard_kind=shard.shard_kind,
            generation_id=shard.generation_id,
            issued_at=shard.issued_at,
            expires_at=shard.expires_at,
            accepted=False,
            reason="expired_half_open_boundary" if now_ts == shard.expires_at else "expired_ttl",
            remaining_ttl_sec=0,
            freshness_weight=0.0,
        )
    remaining = shard.expires_at - now_ts
    freshness = compute_freshness_weight(now_ts, shard.issued_at, shard.expires_at)
    return WindowAuditEntry(
        shard_id=shard.shard_id,
        shard_kind=shard.shard_kind,
        generation_id=shard.generation_id,
        issued_at=shard.issued_at,
        expires_at=shard.expires_at,
        accepted=True,
        reason="active",
        remaining_ttl_sec=remaining,
        freshness_weight=freshness,
    )


def select_active_shards(
    user_id: str,
    candidates: Iterable[ProfileShardRecord],
    now_ts: int,
    allowed_generations: tuple[str, ...] = (),
) -> ShardLoadOutcome:
    """Filter candidate shards by half-open TTL and pick best long-term and short-term shards."""
    audits: list[WindowAuditEntry] = []
    valid_by_kind: dict[ShardKind, list[tuple[ProfileShardRecord, WindowAuditEntry]]] = {
        ShardKind.LONG_TERM: [],
        ShardKind.SHORT_TERM: [],
    }
    expired_count = 0
    not_yet_active_count = 0

    for shard in candidates:
        if shard.user_id != user_id:
            continue
        audit = evaluate_shard_window(shard, now_ts, allowed_generations=allowed_generations)
        audits.append(audit)
        if audit.accepted:
            valid_by_kind[shard.shard_kind].append((shard, audit))
        elif audit.reason in ("expired_ttl", "expired_half_open_boundary"):
            expired_count += 1
        elif audit.reason == "not_yet_active":
            not_yet_active_count += 1

    def pick_best(
        bucket: list[tuple[ProfileShardRecord, WindowAuditEntry]],
    ) -> tuple[ProfileShardRecord | None, float]:
        if not bucket:
            return None, 0.0
        bucket.sort(
            key=lambda pair: (
                _generation_sort_rank(pair[0].generation_id),
                pair[0].issued_at,
                pair[0].expires_at,
                pair[0].shard_id,
            ),
            reverse=True,
        )
        chosen_shard, chosen_audit = bucket[0]
        return chosen_shard, chosen_audit.freshness_weight

    lt_shard, lt_freshness = pick_best(valid_by_kind[ShardKind.LONG_TERM])
    st_shard, st_freshness = pick_best(valid_by_kind[ShardKind.SHORT_TERM])
    return ShardLoadOutcome(
        user_id=user_id,
        now_ts=now_ts,
        long_term=lt_shard,
        short_term=st_shard,
        long_term_freshness=lt_freshness,
        short_term_freshness=st_freshness,
        expired_count=expired_count,
        not_yet_active_count=not_yet_active_count,
        audits=tuple(audits),
    )


def compute_staleness_seconds(outcome: ShardLoadOutcome) -> int:
    """Return age in seconds of the newest active shard, or -1 if no active shard exists."""
    ages: list[int] = []
    if outcome.long_term is not None:
        ages.append(max(0, outcome.now_ts - outcome.long_term.issued_at))
    if outcome.short_term is not None:
        ages.append(max(0, outcome.now_ts - outcome.short_term.issued_at))
    if not ages:
        return -1
    return min(ages)
