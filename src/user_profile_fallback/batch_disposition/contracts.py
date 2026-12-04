"""Data contracts for M8 batch_disposition.

The batch disposition subsystem owns the concurrency boundary where a batch that
was computed under one feature generation meets a generation upgrade that went
live while the batch was still in flight.  It adjudicates, as one batch-level
decision shared by every household in the batch, between:

* ``RETURN_AND_ISOLATE`` — hand the old-generation results back to the batch
  caller (the batch stays on the old profile) and park the bundles in a
  separate quarantine zone so they can never write into or overwrite the new
  generation cache pool;
* ``DISCARD_AND_RECOMPUTE`` — void the old results for audit and reassemble
  the whole batch against the now-active generation so the release serves the
  latest profiles immediately.

Every disposition order (``BatchDispositionOrder``, 批次处置单) records the
batch-shared generation/cache-algebra snapshot and one
``HouseholdDispositionItem`` per household with its destination (去向),
delivered result (结果), and adjudication basis (依据).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Sequence

from user_profile_fallback.persona_bundle_merger.contracts import BatchAssemblyResponse


class BatchDispositionDecision(str, Enum):
    """System-adjudicated disposition for one in-flight batch."""

    COMMIT_CURRENT = "commit_current"
    """No generation drift at commit: deliver and commit under the active algebra."""

    RETURN_AND_ISOLATE = "return_and_isolate"
    """Return the old-generation batch results and isolate them from the new cache pool."""

    DISCARD_AND_RECOMPUTE = "discard_and_recompute"
    """Void the old batch and recompute every household under the active generation."""


class HouseholdDestination(str, Enum):
    """Final destination of one household's result inside a disposition order."""

    ACTIVE_CACHE_DELIVERED = "active_cache_delivered"
    """Current-generation bundle committed to the active cache pool and delivered."""

    LEGACY_RETURNED_QUARANTINED = "legacy_returned_quarantined"
    """Old-generation bundle returned to the caller and copied into the quarantine zone."""

    RECOMPUTED_ACTIVE_DELIVERED = "recomputed_active_delivered"
    """Recomputed new-generation bundle committed to the active cache pool and delivered."""


class HouseholdOutcome(str, Enum):
    """Result status carried by one household line."""

    DELIVERED_CURRENT = "delivered_current"
    DELIVERED_STALE_LEGACY = "delivered_stale_legacy"
    VOIDED_AND_REPLACED = "voided_and_replaced"


class DispositionTelemetryKind(str, Enum):
    """Exactly-once degradation telemetry ledger kind for a batch number."""

    BATCH_DEGRADE_EVENT = "batch_degrade_event"


# Decision values accepted as explicit per-call adjudication hints.
DECISION_HINT_VALUES: frozenset[str] = frozenset(
    {"auto", BatchDispositionDecision.COMMIT_CURRENT.value,
     BatchDispositionDecision.RETURN_AND_ISOLATE.value,
     BatchDispositionDecision.DISCARD_AND_RECOMPUTE.value}
)


@dataclass(frozen=True)
class BatchAdjudicationPolicy:
    """Deterministic adjudication policy turning race signals into one batch verdict.

    The default policy encodes the trade-off described by the business: a single
    settled upgrade with no release churn favors whole-batch recompute so the
    release reads the latest generation immediately; a burst of consecutive
    releases (连发) flips to return-and-isolate because recomputing would double
    (and repeatedly multiply) assembly cost while risking another stale batch.
    """

    mode: str = "auto"
    policy_version: str = "m8_batch_adjudicator_v1"
    burst_switch_threshold: int = 1
    """A switch count strictly greater than this threshold is a release burst."""

    recompute_on_clean_switch: bool = True
    """Default verdict for one clean generation switch without burst/freshness demand."""

    require_latest_by_default: bool = False
    """When True, a clean switch always recomputes even without a per-call flag."""

    estimated_recompute_factor: float = 2.0
    """Documented cost amplification of a whole-batch recompute (narrative: 耗时翻倍)."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "policy_version": self.policy_version,
            "burst_switch_threshold": self.burst_switch_threshold,
            "recompute_on_clean_switch": self.recompute_on_clean_switch,
            "require_latest_by_default": self.require_latest_by_default,
            "estimated_recompute_factor": self.estimated_recompute_factor,
        }


@dataclass(frozen=True)
class BatchAdjudicationSignals:
    """Observable race signals fed to the pure adjudicator."""

    batch_id: str
    batch_generation: str
    active_generation: str
    batch_cache_epoch: int
    current_cache_epoch: int
    generation_switched: bool
    switches_during_batch: int = 0
    release_burst: bool | None = None
    require_latest: bool = False
    decision_hint: str | None = None
    batch_size: int = 0
    batch_age_sec: int = 0
    estimated_recompute_factor: float = 2.0

    def resolved_release_burst(self, policy: BatchAdjudicationPolicy) -> bool:
        """Resolve the explicit burst flag or derive it from the switch count."""
        if self.release_burst is not None:
            return bool(self.release_burst)
        return int(self.switches_during_batch) > int(policy.burst_switch_threshold)

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "batch_generation": self.batch_generation,
            "active_generation": self.active_generation,
            "batch_cache_epoch": self.batch_cache_epoch,
            "current_cache_epoch": self.current_cache_epoch,
            "generation_switched": self.generation_switched,
            "switches_during_batch": self.switches_during_batch,
            "release_burst": self.release_burst,
            "require_latest": self.require_latest,
            "decision_hint": self.decision_hint,
            "batch_size": self.batch_size,
            "batch_age_sec": self.batch_age_sec,
            "estimated_recompute_factor": self.estimated_recompute_factor,
        }


@dataclass(frozen=True)
class AdjudicationVerdict:
    """The system's batch-level ruling with machine-readable codes and a human basis."""

    decision: BatchDispositionDecision
    rule_code: str
    basis: str
    basis_codes: tuple[str, ...]
    recompute_required: bool
    isolate_required: bool
    signals: dict[str, Any] = field(default_factory=dict)
    policy_version: str = "m8_batch_adjudicator_v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision.value,
            "rule_code": self.rule_code,
            "basis": self.basis,
            "basis_codes": list(self.basis_codes),
            "recompute_required": self.recompute_required,
            "isolate_required": self.isolate_required,
            "policy_version": self.policy_version,
            "signals": dict(self.signals),
        }


@dataclass(frozen=True)
class BatchDispositionRequest:
    """Entry request for the batch disposition boundary.

    ``computed_batch`` is the batch result that finished computing under the
    old generation (the deterministic stand-in for "三代刚算完而四代已上线").
    When omitted the service assembles the batch itself under the live
    generation with cache writes managed by the disposition guard.
    """

    batch_id: str
    user_ids: tuple[str, ...] = ()
    now_ts: int = 1733300000
    cohort_hints: dict[str, str] = field(default_factory=dict)
    computed_batch: BatchAssemblyResponse | None = None
    batch_started_at: int | None = None
    decision_hint: str | None = None
    require_latest: bool | None = None
    release_burst: bool | None = None
    switches_during_batch: int | None = None
    record_telemetry: bool = True
    source: str = "service"

    def __post_init__(self) -> None:
        if not str(self.batch_id or "").strip():
            raise ValueError("BatchDispositionRequest.batch_id must be a non-empty batch number")
        hint = self.decision_hint
        if hint is not None and str(hint).strip() not in DECISION_HINT_VALUES:
            raise ValueError(
                f"Invalid decision_hint={hint!r}; expected one of {sorted(DECISION_HINT_VALUES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "user_ids": list(self.user_ids),
            "now_ts": self.now_ts,
            "cohort_hints": dict(self.cohort_hints),
            "batch_started_at": self.batch_started_at,
            "decision_hint": self.decision_hint,
            "require_latest": self.require_latest,
            "release_burst": self.release_burst,
            "switches_during_batch": self.switches_during_batch,
            "record_telemetry": self.record_telemetry,
            "source": self.source,
            "computed_batch": self.computed_batch.to_dict() if self.computed_batch else None,
        }


@dataclass(frozen=True)
class HouseholdDispositionItem:
    """One household line of the batch disposition order: 去向 / 结果 / 依据."""

    user_id: str
    destination: HouseholdDestination
    outcome: HouseholdOutcome
    served_generation: str
    served_checksum: str
    served_cache_epoch: int
    bundle_digest: str
    degrade_tier: str
    reason_code: str
    basis_code: str
    basis_detail: str
    bundle: dict[str, Any] = field(default_factory=dict)
    quarantined: bool = False
    quarantine_ref: str = ""
    cache_key: str = ""
    voided_generation: str = ""
    voided_checksum: str = ""
    voided_digest: str = ""
    telemetry_recorded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "destination": self.destination.value,
            "outcome": self.outcome.value,
            "served_generation": self.served_generation,
            "served_checksum": self.served_checksum,
            "served_cache_epoch": self.served_cache_epoch,
            "bundle_digest": self.bundle_digest,
            "degrade_tier": self.degrade_tier,
            "reason_code": self.reason_code,
            "basis_code": self.basis_code,
            "basis_detail": self.basis_detail,
            "quarantined": self.quarantined,
            "quarantine_ref": self.quarantine_ref,
            "cache_key": self.cache_key,
            "voided_generation": self.voided_generation,
            "voided_checksum": self.voided_checksum,
            "voided_digest": self.voided_digest,
            "telemetry_recorded": self.telemetry_recorded,
            "bundle": dict(self.bundle),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "HouseholdDispositionItem":
        return cls(
            user_id=str(raw["user_id"]),
            destination=HouseholdDestination(str(raw["destination"])),
            outcome=HouseholdOutcome(str(raw["outcome"])),
            served_generation=str(raw["served_generation"]),
            served_checksum=str(raw.get("served_checksum", "")),
            served_cache_epoch=int(raw.get("served_cache_epoch", 0)),
            bundle_digest=str(raw.get("bundle_digest", "")),
            degrade_tier=str(raw.get("degrade_tier", "")),
            reason_code=str(raw.get("reason_code", "")),
            basis_code=str(raw.get("basis_code", "")),
            basis_detail=str(raw.get("basis_detail", "")),
            bundle=dict(raw.get("bundle") or {}),
            quarantined=bool(raw.get("quarantined", False)),
            quarantine_ref=str(raw.get("quarantine_ref", "")),
            cache_key=str(raw.get("cache_key", "")),
            voided_generation=str(raw.get("voided_generation", "")),
            voided_checksum=str(raw.get("voided_checksum", "")),
            voided_digest=str(raw.get("voided_digest", "")),
            telemetry_recorded=bool(raw.get("telemetry_recorded", False)),
        )


@dataclass(frozen=True)
class BatchDispositionOrder:
    """The delivered 批次处置单: one batch-level ruling plus per-household lines."""

    batch_id: str
    order_no: str
    issued_at: int
    batch_generation: str
    batch_checksum: str
    batch_cache_epoch: int
    active_generation: str
    active_checksum: str
    current_cache_epoch: int
    generation_switched: bool
    decision: BatchDispositionDecision
    rule_code: str
    basis: str
    basis_codes: tuple[str, ...]
    policy_version: str
    signals: dict[str, Any]
    items: tuple[HouseholdDispositionItem, ...]
    idempotent_replay: bool = False
    recompute_performed: bool = False
    recompute_attempts: int = 0
    estimated_extra_compute_factor: float = 2.0
    telemetry_events_recorded: int = 0
    source: str = "service"

    @property
    def household_count(self) -> int:
        return len(self.items)

    def summary(self) -> dict[str, int]:
        counts = {
            "households": len(self.items),
            "committed_current": 0,
            "returned_legacy_quarantined": 0,
            "recomputed_committed": 0,
            "quarantined_bundles": 0,
            "voided_old_results": 0,
            "telemetry_events_recorded": int(self.telemetry_events_recorded),
            "idempotent_replay": int(self.idempotent_replay),
        }
        for item in self.items:
            if item.destination == HouseholdDestination.ACTIVE_CACHE_DELIVERED:
                counts["committed_current"] += 1
            elif item.destination == HouseholdDestination.LEGACY_RETURNED_QUARANTINED:
                counts["returned_legacy_quarantined"] += 1
            elif item.destination == HouseholdDestination.RECOMPUTED_ACTIVE_DELIVERED:
                counts["recomputed_committed"] += 1
            if item.quarantined:
                counts["quarantined_bundles"] += 1
            if item.voided_digest:
                counts["voided_old_results"] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "order_type": "batch_disposition_order",
            "batch_id": self.batch_id,
            "order_no": self.order_no,
            "issued_at": self.issued_at,
            "source": self.source,
            "batch_generation": self.batch_generation,
            "batch_checksum": self.batch_checksum,
            "batch_cache_epoch": self.batch_cache_epoch,
            "active_generation": self.active_generation,
            "active_checksum": self.active_checksum,
            "current_cache_epoch": self.current_cache_epoch,
            "generation_switched": self.generation_switched,
            "decision": self.decision.value,
            "rule_code": self.rule_code,
            "basis": self.basis,
            "basis_codes": list(self.basis_codes),
            "policy_version": self.policy_version,
            "signals": dict(self.signals),
            "idempotent_replay": self.idempotent_replay,
            "recompute_performed": self.recompute_performed,
            "recompute_attempts": self.recompute_attempts,
            "estimated_extra_compute_factor": self.estimated_extra_compute_factor,
            "telemetry_events_recorded": self.telemetry_events_recorded,
            "summary": self.summary(),
            "households": [item.to_dict() for item in self.items],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BatchDispositionOrder":
        items = tuple(HouseholdDispositionItem.from_dict(line) for line in raw.get("households", []))
        return cls(
            batch_id=str(raw["batch_id"]),
            order_no=str(raw.get("order_no", "")),
            issued_at=int(raw.get("issued_at", 0)),
            batch_generation=str(raw.get("batch_generation", "")),
            batch_checksum=str(raw.get("batch_checksum", "")),
            batch_cache_epoch=int(raw.get("batch_cache_epoch", 0)),
            active_generation=str(raw.get("active_generation", "")),
            active_checksum=str(raw.get("active_checksum", "")),
            current_cache_epoch=int(raw.get("current_cache_epoch", 0)),
            generation_switched=bool(raw.get("generation_switched", False)),
            decision=BatchDispositionDecision(str(raw["decision"])),
            rule_code=str(raw.get("rule_code", "")),
            basis=str(raw.get("basis", "")),
            basis_codes=tuple(str(code) for code in raw.get("basis_codes", [])),
            policy_version=str(raw.get("policy_version", "")),
            signals=dict(raw.get("signals") or {}),
            items=items,
            idempotent_replay=bool(raw.get("idempotent_replay", False)),
            recompute_performed=bool(raw.get("recompute_performed", False)),
            recompute_attempts=int(raw.get("recompute_attempts", 0)),
            estimated_extra_compute_factor=float(raw.get("estimated_extra_compute_factor", 2.0)),
            telemetry_events_recorded=int(raw.get("telemetry_events_recorded", 0)),
            source=str(raw.get("source", "service")),
        )


def build_order_no(batch_id: str) -> str:
    """Deterministic human-readable order number bound to the batch number."""
    from user_profile_fallback.core.profile_db import compute_stable_digest

    return f"BD-{compute_stable_digest({'batch_id': batch_id})}"


def iter_household_users(requested: Sequence[str], computed: BatchAssemblyResponse | None) -> tuple[str, ...]:
    """Canonicalize the household set: explicit user ids win, else the computed batch users."""
    users = tuple(str(uid) for uid in requested if str(uid).strip())
    if users:
        return users
    if computed is not None:
        return tuple(bundle.user_id for bundle in computed.bundles)
    return ()
