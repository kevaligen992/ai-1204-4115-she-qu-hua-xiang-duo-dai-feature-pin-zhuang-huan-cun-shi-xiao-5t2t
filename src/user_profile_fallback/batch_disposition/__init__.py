"""M8: Concurrent generation-upgrade batch disposition adjudication and order delivery.

At the community profile assembly / cache-invalidation boundary, a batch that
finished computing under the old generation while the new generation has gone
live is adjudicated as one batch-level ruling shared by every household:

* ``return_and_isolate`` — return old-generation profiles and quarantine them
  away from the new cache pool;
* ``discard_and_recompute`` — void the old batch and recompute on the active
  generation.

Each issued :class:`BatchDispositionOrder` (批次处置单) records the shared
generation/cache algebra and per-household destination, result, and basis.
Retries with the same ``batch_id`` replay the order and never duplicate
degradation telemetry.
"""

from user_profile_fallback.batch_disposition.adjudicator import (
    RULE_CLEAN_SWITCH_RECOMPUTE,
    RULE_EXPLICIT_DISCARD_RECOMPUTE,
    RULE_EXPLICIT_RETURN_ISOLATE,
    RULE_FRESHNESS_RECOMPUTE,
    RULE_NO_DRIFT_COMMIT,
    RULE_POLICY_DEFAULT_ISOLATE,
    RULE_RELEASE_BURST_ISOLATE,
    BatchAdjudicator,
    adjudicate,
    effective_policy,
)
from user_profile_fallback.batch_disposition.contracts import (
    BatchAdjudicationPolicy,
    BatchAdjudicationSignals,
    BatchDispositionDecision,
    BatchDispositionOrder,
    BatchDispositionRequest,
    DispositionTelemetryKind,
    HouseholdDestination,
    HouseholdDispositionItem,
    HouseholdOutcome,
    AdjudicationVerdict,
    build_order_no,
)
from user_profile_fallback.batch_disposition.service import (
    BatchDispositionError,
    BatchDispositionManager,
    BatchDispositionOrchestrator,
    BatchDispositionService,
    BatchRaceDispositionService,
    batch_response_from_dict,
)

__all__ = [
    "AdjudicationVerdict",
    "BatchAdjudicationPolicy",
    "BatchAdjudicationSignals",
    "BatchAdjudicator",
    "BatchDispositionDecision",
    "BatchDispositionError",
    "BatchDispositionManager",
    "BatchDispositionOrchestrator",
    "BatchDispositionOrder",
    "BatchDispositionRequest",
    "BatchDispositionService",
    "BatchRaceDispositionService",
    "DispositionTelemetryKind",
    "HouseholdDestination",
    "HouseholdDispositionItem",
    "HouseholdOutcome",
    "RULE_CLEAN_SWITCH_RECOMPUTE",
    "RULE_EXPLICIT_DISCARD_RECOMPUTE",
    "RULE_EXPLICIT_RETURN_ISOLATE",
    "RULE_FRESHNESS_RECOMPUTE",
    "RULE_NO_DRIFT_COMMIT",
    "RULE_POLICY_DEFAULT_ISOLATE",
    "RULE_RELEASE_BURST_ISOLATE",
    "adjudicate",
    "batch_response_from_dict",
    "build_order_no",
    "effective_policy",
]
