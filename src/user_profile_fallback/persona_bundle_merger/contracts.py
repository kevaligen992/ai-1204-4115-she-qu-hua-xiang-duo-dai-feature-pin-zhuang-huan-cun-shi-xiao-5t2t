"""Data contracts for M6 persona_bundle_merger."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from user_profile_fallback.hotlist_fallback_tier.contracts import DegradeTier


@dataclass(frozen=True)
class TagWeightEntry:
    """One ranked interest tag and its normalized attention weight."""

    tag: str
    weight: float

    def to_dict(self) -> dict[str, Any]:
        return {"tag": self.tag, "weight": round(self.weight, 8)}


@dataclass(frozen=True)
class UserBundleRequest:
    """Request to assemble one user's feature bundle at a given timestamp."""

    user_id: str
    now_ts: int
    cohort_hint: str = "unknown_cohort"
    bypass_cache: bool = False


@dataclass(frozen=True)
class MergeDiagnostics:
    """Explainable provenance and safety diagnostics for an assembled persona bundle."""

    cache_hit: bool
    cache_reason: str
    cache_epoch: int
    expired_shards: int
    ood_rejected_shards: int
    staleness_sec: int
    long_term_hop_path: tuple[str, ...] = ()
    short_term_hop_path: tuple[str, ...] = ()
    padded_width: int = 0
    valid_tag_slots: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_hit": self.cache_hit,
            "cache_reason": self.cache_reason,
            "cache_epoch": self.cache_epoch,
            "expired_shards": self.expired_shards,
            "ood_rejected_shards": self.ood_rejected_shards,
            "staleness_sec": self.staleness_sec,
            "long_term_hop_path": list(self.long_term_hop_path),
            "short_term_hop_path": list(self.short_term_hop_path),
            "padded_width": self.padded_width,
            "valid_tag_slots": self.valid_tag_slots,
        }


@dataclass(frozen=True)
class AssembledPersonaBundle:
    """Final user profile feature package with generation metadata and fallback tier."""

    user_id: str
    cohort_id: str
    source_generation: str
    target_generation: str
    generation_checksum: str
    degrade_tier: DegradeTier
    confidence: float
    reason_code: str
    embedding: tuple[float, ...]
    tags: tuple[TagWeightEntry, ...]
    hotlist_item_ids: tuple[str, ...] = ()
    bundle_digest: str = ""
    diagnostics: MergeDiagnostics = field(
        default_factory=lambda: MergeDiagnostics(
            cache_hit=False,
            cache_reason="fresh_assembly",
            cache_epoch=1,
            expired_shards=0,
            ood_rejected_shards=0,
            staleness_sec=-1,
        )
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "cohort_id": self.cohort_id,
            "source_generation": self.source_generation,
            "target_generation": self.target_generation,
            "generation_checksum": self.generation_checksum,
            "degrade_tier": self.degrade_tier.value,
            "confidence": round(self.confidence, 4),
            "reason_code": self.reason_code,
            "embedding": [round(v, 8) for v in self.embedding],
            "tags": [entry.to_dict() for entry in self.tags],
            "hotlist_item_ids": list(self.hotlist_item_ids),
            "bundle_digest": self.bundle_digest,
            "diagnostics": self.diagnostics.to_dict(),
        }


@dataclass(frozen=True)
class BatchAssemblyResponse:
    """Batch response containing assembled bundles and padded batch width telemetry."""

    active_generation: str
    active_checksum: str
    cache_epoch: int
    batch_padded_width: int
    bundles: tuple[AssembledPersonaBundle, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_generation": self.active_generation,
            "active_checksum": self.active_checksum,
            "cache_epoch": self.cache_epoch,
            "batch_padded_width": self.batch_padded_width,
            "bundles": [bundle.to_dict() for bundle in self.bundles],
        }
