"""Cache key derivation, upstream config-hash verification, and stale entry planner."""

from __future__ import annotations

import hashlib
from typing import Iterable

from user_profile_fallback.cache_ttl_invalidator.contracts import (
    CacheEntryMeta,
    CacheEpochState,
    InvalidationRule,
)


def build_versioned_cache_key(
    user_id: str,
    generation_id: str,
    config_checksum: str,
    cache_epoch: int,
) -> str:
    """Derive a collision-resistant cache key binding user, generation, config hash, and epoch."""
    raw = f"{user_id}|{generation_id}|{config_checksum}|ep{cache_epoch}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"prof:{user_id}:{generation_id}:ep{cache_epoch}:{digest}"


def compute_upstream_config_fingerprint(
    generation_checksum: str,
    tier_policy_digest: str,
) -> str:
    """Bind generation schema checksum and tier policy digest into one cache invalidation hash."""
    joined = f"{generation_checksum}:{tier_policy_digest}"
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def evaluate_cache_entry_validity(
    entry: CacheEntryMeta,
    epoch_state: CacheEpochState,
    now_ts: int,
) -> tuple[bool, str]:
    """Validate a cache entry against status, epoch, generation, config checksum, and half-open TTL.

    Enforces TRAP-54: if upstream generation or config_checksum has drifted from the live
    CacheEpochState, the entry is immediately rejected as stale even when wall-clock TTL
    still has remaining lifetime.
    """
    if entry.status != "active":
        return False, "entry_evicted"
    if entry.generation_id != epoch_state.active_generation:
        return False, "generation_mismatch"
    if entry.config_checksum != epoch_state.config_checksum:
        return False, "config_checksum_drift"
    if entry.cache_epoch != epoch_state.cache_epoch:
        return False, "cache_epoch_stale"
    if now_ts < entry.issued_at:
        return False, "clock_before_issued"
    if now_ts >= entry.expires_at:
        return False, "ttl_expired"
    return True, "cache_hit"


def plan_stale_evictions(
    entries: Iterable[CacheEntryMeta],
    epoch_state: CacheEpochState,
    rule: InvalidationRule,
    now_ts: int,
) -> tuple[list[CacheEntryMeta], dict[str, int]]:
    """Select active cache entries that must be evicted under an InvalidationRule."""
    selected: list[CacheEntryMeta] = []
    reason_counts: dict[str, int] = {}
    user_filter = set(rule.user_ids)
    expected_gen = rule.target_generation or epoch_state.active_generation
    expected_checksum = rule.expected_config_checksum or epoch_state.config_checksum
    cutoff_ts = now_ts if rule.evict_expired_before_ts is None else rule.evict_expired_before_ts

    for entry in entries:
        if entry.status != "active":
            continue
        if user_filter and entry.user_id not in user_filter:
            continue

        evict_reason: str | None = None
        if entry.generation_id != expected_gen:
            evict_reason = "generation_mismatch"
        elif entry.config_checksum != expected_checksum:
            evict_reason = "config_checksum_drift"
        elif rule.bump_epoch and entry.cache_epoch <= epoch_state.cache_epoch:
            evict_reason = "epoch_bump"
        elif cutoff_ts >= entry.expires_at:
            evict_reason = "ttl_expired"
        elif user_filter and entry.user_id in user_filter:
            evict_reason = "targeted_user_purge"

        if evict_reason is not None:
            selected.append(entry)
            reason_counts[evict_reason] = reason_counts.get(evict_reason, 0) + 1

    selected.sort(key=lambda item: (item.user_id, item.cache_key))
    return selected, reason_counts


def should_rotate_epoch(
    current_state: CacheEpochState,
    next_generation: str,
    next_checksum: str,
) -> bool:
    """Return True when upstream generation or config checksum diverged from cached epoch state."""
    return (
        current_state.active_generation != next_generation
        or current_state.config_checksum != next_checksum
    )


def summarize_cache_health(
    entries: Iterable[CacheEntryMeta],
    epoch_state: CacheEpochState,
    now_ts: int,
) -> dict[str, int]:
    """Classify all stored cache entries into valid, drifted, expired, and evicted buckets."""
    counters = {
        "total": 0,
        "valid": 0,
        "drifted_config_or_gen": 0,
        "expired_ttl": 0,
        "evicted": 0,
    }
    for entry in entries:
        counters["total"] += 1
        ok, reason = evaluate_cache_entry_validity(entry, epoch_state, now_ts)
        if ok:
            counters["valid"] += 1
        elif reason == "entry_evicted":
            counters["evicted"] += 1
        elif reason in ("generation_mismatch", "config_checksum_drift", "cache_epoch_stale"):
            counters["drifted_config_or_gen"] += 1
        else:
            counters["expired_ttl"] += 1
    return counters
