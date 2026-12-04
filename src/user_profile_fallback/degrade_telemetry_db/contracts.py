"""Data contracts for M7 degrade_telemetry_db."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class AlertThresholdConfig:
    """Thresholds governing degradation SLA alerts."""

    max_hotlist_fallback_ratio: float = 0.25
    max_ood_reject_ratio: float = 0.15
    max_cache_eviction_burst: int = 50


@dataclass(frozen=True)
class DegradeEventRecord:
    """Persisted per-request profile assembly and degradation telemetry event."""

    recorded_at: int
    user_id: str
    cohort_id: str
    degrade_tier: str
    source_generation: str
    target_generation: str
    generation_checksum: str
    cache_hit: bool
    ood_rejected: bool
    staleness_sec: int
    reason_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "recorded_at": self.recorded_at,
            "user_id": self.user_id,
            "cohort_id": self.cohort_id,
            "degrade_tier": self.degrade_tier,
            "source_generation": self.source_generation,
            "target_generation": self.target_generation,
            "generation_checksum": self.generation_checksum,
            "cache_hit": self.cache_hit,
            "ood_rejected": self.ood_rejected,
            "staleness_sec": self.staleness_sec,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class GenerationChecksumAudit:
    """Audit trail entry recording an active generation and checksum transition."""

    recorded_at: int
    active_generation: str
    lock_version: int
    config_checksum: str
    event_source: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "recorded_at": self.recorded_at,
            "active_generation": self.active_generation,
            "lock_version": self.lock_version,
            "config_checksum": self.config_checksum,
            "event_source": self.event_source,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class TelemetryAlert:
    """Triggered degradation or cache churn alert."""

    code: str
    severity: str
    observed: float
    threshold: float
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "observed": round(self.observed, 4),
            "threshold": round(self.threshold, 4),
            "message": self.message,
        }


@dataclass(frozen=True)
class TelemetryRollup:
    """Aggregated telemetry report spanning assembly tiers, cache evictions, and checksums."""

    total_events: int
    tier_counts: dict[str, int]
    tier_ratios: dict[str, float]
    cache_hit_ratio: float
    ood_reject_ratio: float
    p95_staleness_sec: int
    total_eviction_sweeps: int
    total_evicted_entries: int
    latest_generation: str
    latest_checksum: str
    distinct_checksums_seen: tuple[str, ...]
    alerts: tuple[TelemetryAlert, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_events": self.total_events,
            "tier_counts": dict(self.tier_counts),
            "tier_ratios": {k: round(v, 4) for k, v in self.tier_ratios.items()},
            "cache_hit_ratio": round(self.cache_hit_ratio, 4),
            "ood_reject_ratio": round(self.ood_reject_ratio, 4),
            "p95_staleness_sec": self.p95_staleness_sec,
            "total_eviction_sweeps": self.total_eviction_sweeps,
            "total_evicted_entries": self.total_evicted_entries,
            "latest_generation": self.latest_generation,
            "latest_checksum": self.latest_checksum,
            "distinct_checksums_seen": list(self.distinct_checksums_seen),
            "alerts": [alert.to_dict() for alert in self.alerts],
        }
