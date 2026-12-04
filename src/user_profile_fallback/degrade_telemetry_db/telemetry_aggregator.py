"""Telemetry rollup computation, percentile staleness, and degradation alert evaluator."""

from __future__ import annotations

import math
from typing import Sequence

from user_profile_fallback.degrade_telemetry_db.contracts import (
    AlertThresholdConfig,
    DegradeEventRecord,
    GenerationChecksumAudit,
    TelemetryAlert,
    TelemetryRollup,
)
from user_profile_fallback.hotlist_fallback_tier.contracts import DegradeTier


def compute_nearest_rank_percentile(values: Sequence[int], percentile: float) -> int:
    """Compute nearest-rank percentile over non-negative integer latency/staleness values."""
    valid = sorted(int(v) for v in values if int(v) >= 0)
    if not valid:
        return -1
    clamped = min(max(float(percentile), 0.0), 100.0)
    rank = max(1, math.ceil((clamped / 100.0) * len(valid)))
    return valid[min(rank - 1, len(valid) - 1)]


def evaluate_telemetry_alerts(
    hotlist_ratio: float,
    ood_ratio: float,
    max_single_eviction: int,
    thresholds: AlertThresholdConfig,
) -> tuple[TelemetryAlert, ...]:
    """Evaluate degradation SLA thresholds and return deterministic alerts."""
    alerts: list[TelemetryAlert] = []
    if hotlist_ratio > thresholds.max_hotlist_fallback_ratio:
        alerts.append(
            TelemetryAlert(
                code="HIGH_STATIC_HOTLIST_FALLBACK",
                severity="warning",
                observed=hotlist_ratio,
                threshold=thresholds.max_hotlist_fallback_ratio,
                message=(
                    f"Static hotlist fallback ratio {hotlist_ratio:.2%} exceeded "
                    f"limit {thresholds.max_hotlist_fallback_ratio:.2%}"
                ),
            )
        )
    if ood_ratio > thresholds.max_ood_reject_ratio:
        alerts.append(
            TelemetryAlert(
                code="ELEVATED_OOD_EMBEDDING_REJECTIONS",
                severity="critical",
                observed=ood_ratio,
                threshold=thresholds.max_ood_reject_ratio,
                message=(
                    f"OOD embedding rejection ratio {ood_ratio:.2%} exceeded "
                    f"limit {thresholds.max_ood_reject_ratio:.2%}"
                ),
            )
        )
    if max_single_eviction > thresholds.max_cache_eviction_burst:
        alerts.append(
            TelemetryAlert(
                code="CACHE_EVICTION_BURST",
                severity="warning",
                observed=float(max_single_eviction),
                threshold=float(thresholds.max_cache_eviction_burst),
                message=(
                    f"Single eviction sweep cleared {max_single_eviction} entries "
                    f"(limit {thresholds.max_cache_eviction_burst})"
                ),
            )
        )
    return tuple(alerts)


def aggregate_telemetry_rollup(
    events: Sequence[DegradeEventRecord],
    eviction_counts: Sequence[int],
    generation_audits: Sequence[GenerationChecksumAudit],
    thresholds: AlertThresholdConfig,
) -> TelemetryRollup:
    """Aggregate degradation events, eviction sweeps, and checksum audits into a TelemetryRollup."""
    tier_counts: dict[str, int] = {tier.value: 0 for tier in DegradeTier}
    cache_hits = 0
    ood_rejects = 0
    staleness_samples: list[int] = []
    checksums_seen: set[str] = set()

    for event in events:
        tier_counts[event.degrade_tier] = tier_counts.get(event.degrade_tier, 0) + 1
        if event.cache_hit:
            cache_hits += 1
        if event.ood_rejected:
            ood_rejects += 1
        if event.staleness_sec >= 0:
            staleness_samples.append(event.staleness_sec)
        if event.generation_checksum:
            checksums_seen.add(event.generation_checksum)

    for audit in generation_audits:
        if audit.config_checksum:
            checksums_seen.add(audit.config_checksum)

    total = len(events)
    if total > 0:
        tier_ratios = {tier: count / total for tier, count in tier_counts.items()}
        cache_hit_ratio = cache_hits / total
        ood_reject_ratio = ood_rejects / total
    else:
        tier_ratios = {tier: 0.0 for tier in tier_counts}
        cache_hit_ratio = 0.0
        ood_reject_ratio = 0.0

    p95_staleness = compute_nearest_rank_percentile(staleness_samples, 95.0)
    total_sweeps = len(eviction_counts)
    total_evicted = sum(int(c) for c in eviction_counts)
    max_single_eviction = max((int(c) for c in eviction_counts), default=0)

    latest_gen = ""
    latest_checksum = ""
    if generation_audits:
        latest_audit = max(generation_audits, key=lambda a: (a.recorded_at, a.lock_version))
        latest_gen = latest_audit.active_generation
        latest_checksum = latest_audit.config_checksum
    elif events:
        latest_event = max(events, key=lambda e: e.recorded_at)
        latest_gen = latest_event.target_generation
        latest_checksum = latest_event.generation_checksum

    hotlist_ratio = tier_ratios.get(DegradeTier.STATIC_HOTLIST.value, 0.0)
    alerts = evaluate_telemetry_alerts(
        hotlist_ratio=hotlist_ratio,
        ood_ratio=ood_reject_ratio,
        max_single_eviction=max_single_eviction,
        thresholds=thresholds,
    )
    return TelemetryRollup(
        total_events=total,
        tier_counts=tier_counts,
        tier_ratios=tier_ratios,
        cache_hit_ratio=cache_hit_ratio,
        ood_reject_ratio=ood_reject_ratio,
        p95_staleness_sec=p95_staleness,
        total_eviction_sweeps=total_sweeps,
        total_evicted_entries=total_evicted,
        latest_generation=latest_gen,
        latest_checksum=latest_checksum,
        distinct_checksums_seen=tuple(sorted(checksums_seen)),
        alerts=alerts,
    )
