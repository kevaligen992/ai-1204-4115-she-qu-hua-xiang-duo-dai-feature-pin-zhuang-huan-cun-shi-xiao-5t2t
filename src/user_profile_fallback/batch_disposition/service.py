"""Service facade for M8 batch_disposition: in-flight upgrade adjudication and disposition orders."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from typing import Any, Callable

from user_profile_fallback.batch_disposition.adjudicator import adjudicate, effective_policy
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
    build_order_no,
    iter_household_users,
)
from user_profile_fallback.cache_ttl_invalidator.service import CacheTTLInvalidatorService
from user_profile_fallback.core.profile_db import ProfileFallbackError, ProfileSQLiteStore
from user_profile_fallback.degrade_telemetry_db.contracts import DegradeEventRecord
from user_profile_fallback.degrade_telemetry_db.service import DegradeTelemetryDBService
from user_profile_fallback.generation_compat_map.service import GenerationCompatMapService
from user_profile_fallback.persona_bundle_merger.contracts import (
    AssembledPersonaBundle,
    BatchAssemblyResponse,
    MergeDiagnostics,
    TagWeightEntry,
    UserBundleRequest,
)
from user_profile_fallback.persona_bundle_merger.service import PersonaBundleMergerService
from user_profile_fallback.hotlist_fallback_tier.contracts import DegradeTier


class BatchDispositionError(ProfileFallbackError):
    """Raised when a batch disposition request cannot be adjudicated or persisted."""


def batch_response_from_dict(raw: dict[str, Any]) -> BatchAssemblyResponse:
    """Reconstruct a BatchAssemblyResponse from its JSON dict (e.g. an HTTP assemble payload)."""
    bundles: list[AssembledPersonaBundle] = []
    for item in raw.get("bundles", []):
        diag_raw = item.get("diagnostics") or {}
        tags = tuple(
            TagWeightEntry(tag=str(tag_item["tag"]), weight=float(tag_item["weight"]))
            for tag_item in item.get("tags", [])
        )
        bundles.append(
            AssembledPersonaBundle(
                user_id=str(item["user_id"]),
                cohort_id=str(item.get("cohort_id", "")),
                source_generation=str(item.get("source_generation", "")),
                target_generation=str(item["target_generation"]),
                generation_checksum=str(item.get("generation_checksum", "")),
                degrade_tier=DegradeTier(str(item["degrade_tier"])),
                confidence=float(item.get("confidence", 0.0)),
                reason_code=str(item.get("reason_code", "")),
                embedding=tuple(float(v) for v in item.get("embedding", [])),
                tags=tags,
                hotlist_item_ids=tuple(str(v) for v in item.get("hotlist_item_ids", ())),
                bundle_digest=str(item.get("bundle_digest", "")),
                diagnostics=MergeDiagnostics(
                    cache_hit=bool(diag_raw.get("cache_hit", False)),
                    cache_reason=str(diag_raw.get("cache_reason", "")),
                    cache_epoch=int(diag_raw.get("cache_epoch", 0) or 0),
                    expired_shards=int(diag_raw.get("expired_shards", 0) or 0),
                    ood_rejected_shards=int(diag_raw.get("ood_rejected_shards", 0) or 0),
                    staleness_sec=int(diag_raw.get("staleness_sec", -1) if diag_raw.get("staleness_sec") is not None else -1),
                    long_term_hop_path=tuple(str(v) for v in diag_raw.get("long_term_hop_path", ())),
                    short_term_hop_path=tuple(str(v) for v in diag_raw.get("short_term_hop_path", ())),
                    padded_width=int(diag_raw.get("padded_width", 0) or 0),
                    valid_tag_slots=int(diag_raw.get("valid_tag_slots", len(tags)) or len(tags)),
                ),
            )
        )
    return BatchAssemblyResponse(
        active_generation=str(raw.get("active_generation", "")),
        active_checksum=str(raw.get("active_checksum", "")),
        cache_epoch=int(raw.get("cache_epoch", 0) or 0),
        batch_padded_width=int(raw.get("batch_padded_width", 0) or 0),
        bundles=tuple(bundles),
    )


class BatchDispositionService:
    """Adjudicates race batches at the assembly/cache-invalidation boundary and issues orders."""

    def __init__(
        self,
        store: ProfileSQLiteStore,
        bundle_merger: PersonaBundleMergerService,
        cache_invalidator: CacheTTLInvalidatorService,
        generation_map: GenerationCompatMapService,
        telemetry_db: DegradeTelemetryDBService | None = None,
        policy: BatchAdjudicationPolicy | None = None,
        clock: Callable[[], int] | None = None,
    ) -> None:
        self._store = store
        self._merger = bundle_merger
        self._cache = cache_invalidator
        self._generation_map = generation_map
        self._telemetry_db = telemetry_db
        self._policy = policy or BatchAdjudicationPolicy()
        self._clock = clock

    # ------------------------------------------------------------------ public API

    @property
    def policy(self) -> BatchAdjudicationPolicy:
        return self._policy

    def dispose_batch(self, request: BatchDispositionRequest) -> BatchDispositionOrder:
        """Adjudicate one batch number and return (and persist) its 批次处置单.

        Calling this repeatedly with the same ``batch_id`` replays the issued
        order: no recomputation, no cache writes, and no duplicate degradation
        telemetry are performed.
        """
        stored = self.get_order(request.batch_id)
        if stored is not None:
            return replace(stored, idempotent_replay=True)

        ts = int(request.now_ts)
        users = iter_household_users(request.user_ids, request.computed_batch)
        if not users:
            raise BatchDispositionError(
                f"Batch {request.batch_id!r} must list user_ids or supply a computed batch"
            )

        computed = request.computed_batch
        if computed is None:
            managed_requests = self._build_managed_requests(users, request.cohort_hints, ts)
            computed = self._merger.assemble_batch(managed_requests)

        computed_by_user = {bundle.user_id: bundle for bundle in computed.bundles}
        missing = [user_id for user_id in users if user_id not in computed_by_user]
        if missing:
            raise BatchDispositionError(
                f"Batch {request.batch_id!r} computed results missing households: {missing}"
            )
        # Canonical household order follows the explicit request order when given,
        # otherwise the computed batch order; every household shares one ruling.
        canonical_users = users if request.user_ids else tuple(computed_by_user.keys())

        active = self._generation_map.get_active_state()
        epoch_state = self._cache.get_epoch_state()
        batch_generation = str(computed.active_generation)
        batch_checksum = str(computed.active_checksum)
        batch_epoch = int(computed.cache_epoch)
        current_epoch = int(epoch_state.cache_epoch)
        switched = (
            batch_generation != active.active_generation
            or batch_checksum != active.active_checksum
            or batch_epoch != current_epoch
        )

        switches = request.switches_during_batch
        if switches is None:
            switches = self._count_generation_switches(request.batch_started_at, ts)
            if switches == 0:
                # Epoch advances exactly once per generation switch (and also on
                # policy drift); the delta is the conservative algebra-advance count.
                switches = max(0, current_epoch - batch_epoch)

        require_latest = (
            bool(request.require_latest)
            if request.require_latest is not None
            else bool(self._policy.require_latest_by_default)
        )
        signals = BatchAdjudicationSignals(
            batch_id=request.batch_id,
            batch_generation=batch_generation,
            active_generation=active.active_generation,
            batch_cache_epoch=batch_epoch,
            current_cache_epoch=current_epoch,
            generation_switched=switched,
            switches_during_batch=int(switches),
            release_burst=request.release_burst,
            require_latest=require_latest,
            decision_hint=request.decision_hint,
            batch_size=len(canonical_users),
            batch_age_sec=max(0, ts - int(request.batch_started_at or ts)),
            estimated_recompute_factor=float(self._policy.estimated_recompute_factor),
        )
        effective = effective_policy(
            self._policy,
            decision_hint=request.decision_hint,
            require_latest=request.require_latest,
        )
        verdict = adjudicate(signals, effective)

        recompute_performed = False
        recompute_attempts = 0
        items: list[HouseholdDispositionItem] = []

        if verdict.decision == BatchDispositionDecision.COMMIT_CURRENT:
            for user_id in canonical_users:
                bundle = computed_by_user[user_id]
                payload = bundle.to_dict()
                meta = self._cache.commit_bundle_if_epoch_current(user_id, payload, now_ts=ts)
                items.append(
                    self._build_item(
                        user_id=user_id,
                        bundle=bundle,
                        payload=payload,
                        destination=HouseholdDestination.ACTIVE_CACHE_DELIVERED,
                        outcome=HouseholdOutcome.DELIVERED_CURRENT,
                        served_generation=bundle.target_generation,
                        served_checksum=bundle.generation_checksum,
                        served_epoch=int(meta.cache_epoch),
                        verdict_rule=verdict.rule_code,
                        verdict_basis=verdict.basis,
                        cache_key=meta.cache_key,
                    )
                )

        elif verdict.decision == BatchDispositionDecision.RETURN_AND_ISOLATE:
            for user_id in canonical_users:
                bundle = computed_by_user[user_id]
                payload = bundle.to_dict()
                quarantine_ref = self._quarantine_bundle(
                    batch_id=request.batch_id,
                    user_id=user_id,
                    bundle=bundle,
                    payload=payload,
                    reason_code=verdict.rule_code,
                    now_ts=ts,
                )
                items.append(
                    self._build_item(
                        user_id=user_id,
                        bundle=bundle,
                        payload=payload,
                        destination=HouseholdDestination.LEGACY_RETURNED_QUARANTINED,
                        outcome=HouseholdOutcome.DELIVERED_STALE_LEGACY,
                        served_generation=bundle.target_generation,
                        served_checksum=bundle.generation_checksum,
                        served_epoch=batch_epoch,
                        verdict_rule=verdict.rule_code,
                        verdict_basis=verdict.basis,
                        quarantined=True,
                        quarantine_ref=quarantine_ref,
                    )
                )

        else:  # DISCARD_AND_RECOMPUTE — whole batch voided and reassembled on the live gen
            hints = dict(request.cohort_hints)
            for user_id in canonical_users:
                old_bundle = computed_by_user[user_id]
                hints.setdefault(user_id, old_bundle.cohort_id)
            recompute_requests = self._build_managed_requests(canonical_users, hints, ts)
            recomputed = self._merger.assemble_batch(recompute_requests)
            recomputed_by_user = {bundle.user_id: bundle for bundle in recomputed.bundles}
            recompute_performed = True
            recompute_attempts = 1
            if recomputed.active_generation != active.active_generation:
                raise BatchDispositionError(
                    f"Recompute for batch {request.batch_id!r} targeted "
                    f"{recomputed.active_generation} but active is {active.active_generation}"
                )
            for user_id in canonical_users:
                old_bundle = computed_by_user[user_id]
                new_bundle = recomputed_by_user.get(user_id)
                if new_bundle is None:
                    raise BatchDispositionError(
                        f"Recomputed batch {request.batch_id!r} missing household {user_id}"
                    )
                payload = new_bundle.to_dict()
                meta = self._cache.commit_bundle_if_epoch_current(user_id, payload, now_ts=ts)
                item = self._build_item(
                    user_id=user_id,
                    bundle=new_bundle,
                    payload=payload,
                    destination=HouseholdDestination.RECOMPUTED_ACTIVE_DELIVERED,
                    outcome=HouseholdOutcome.VOIDED_AND_REPLACED,
                    served_generation=new_bundle.target_generation,
                    served_checksum=new_bundle.generation_checksum,
                    served_epoch=int(meta.cache_epoch),
                    verdict_rule=verdict.rule_code,
                    verdict_basis=verdict.basis,
                    cache_key=meta.cache_key,
                    voided_generation=old_bundle.target_generation,
                    voided_checksum=old_bundle.generation_checksum,
                    voided_digest=old_bundle.bundle_digest,
                )
                items.append(item)

        recorded_users = self._record_disposition_telemetry(
            batch_id=request.batch_id,
            items=tuple(items),
            decision=verdict.decision,
            rule_code=verdict.rule_code,
            now_ts=ts,
            enabled=bool(request.record_telemetry),
        )
        items = [
            replace(item, telemetry_recorded=(item.user_id in recorded_users)) for item in items
        ]

        order = BatchDispositionOrder(
            batch_id=request.batch_id,
            order_no=build_order_no(request.batch_id),
            issued_at=ts,
            batch_generation=batch_generation,
            batch_checksum=batch_checksum,
            batch_cache_epoch=batch_epoch,
            active_generation=active.active_generation,
            active_checksum=active.active_checksum,
            current_cache_epoch=current_epoch,
            generation_switched=switched,
            decision=verdict.decision,
            rule_code=verdict.rule_code,
            basis=verdict.basis,
            basis_codes=verdict.basis_codes,
            policy_version=verdict.policy_version,
            signals=verdict.signals,
            items=tuple(items),
            idempotent_replay=False,
            recompute_performed=recompute_performed,
            recompute_attempts=recompute_attempts,
            estimated_extra_compute_factor=float(
                signals.estimated_recompute_factor
            ),
            telemetry_events_recorded=len(recorded_users),
            source=request.source,
        )
        self._persist_order(order)
        return order

    def get_order(self, batch_id: str) -> BatchDispositionOrder | None:
        """Load a previously issued disposition order by batch number (retry-safe read)."""
        row = self._store.query_one(
            "SELECT order_json FROM batch_disposition_orders WHERE batch_id = ?",
            (str(batch_id),),
        )
        if row is None:
            return None
        return BatchDispositionOrder.from_dict(json.loads(row["order_json"]))

    def list_orders(self, limit: int = 100) -> list[BatchDispositionOrder]:
        """List recent disposition orders newest-first."""
        rows = self._store.query_all(
            "SELECT order_json FROM batch_disposition_orders ORDER BY issued_at DESC, batch_id DESC LIMIT ?",
            (max(1, int(limit)),),
        )
        return [BatchDispositionOrder.from_dict(json.loads(row["order_json"])) for row in rows]

    def count_quarantined(self, batch_id: str) -> int:
        """Count isolated old-generation bundles for a batch."""
        row = self._store.query_one(
            "SELECT COUNT(*) AS c FROM batch_quarantined_bundles WHERE batch_id = ?",
            (str(batch_id),),
        )
        return int(row["c"]) if row else 0

    def count_telemetry_ledger(self, batch_id: str) -> int:
        """Count exactly-once degradation telemetry markers for a batch."""
        row = self._store.query_one(
            "SELECT COUNT(*) AS c FROM batch_telemetry_ledger WHERE batch_id = ?",
            (str(batch_id),),
        )
        return int(row["c"]) if row else 0

    def record_batch_telemetry(self, order: BatchDispositionOrder) -> int:
        """Idempotently record degradation telemetry for an already-issued order.

        Returns the number of newly recorded household events; repeated calls
        with the same batch number record nothing new thanks to the ledger
        unique key ``(batch_id, telemetry_kind, user_id)``.
        """
        recorded = self._record_disposition_telemetry(
            batch_id=order.batch_id,
            items=order.items,
            decision=order.decision,
            rule_code=order.rule_code,
            now_ts=order.issued_at,
            enabled=True,
        )
        return len(recorded)

    # ------------------------------------------------------------------ internals

    def _build_managed_requests(
        self,
        users: tuple[str, ...] | list[str],
        cohort_hints: dict[str, str],
        now_ts: int,
    ) -> list[UserBundleRequest]:
        return [
            UserBundleRequest(
                user_id=str(user_id),
                now_ts=int(now_ts),
                cohort_hint=str(cohort_hints.get(str(user_id), "unknown_cohort")),
                bypass_cache=True,
            )
            for user_id in users
        ]

    def _count_generation_switches(self, batch_started_at: int | None, now_ts: int) -> int:
        if batch_started_at is None:
            return 0
        row = self._store.query_one(
            """
            SELECT COUNT(*) AS c FROM cache_eviction_log
            WHERE reason = 'generation_switch'
              AND evicted_at >= ? AND evicted_at <= ?
            """,
            (int(batch_started_at), int(now_ts)),
        )
        return int(row["c"]) if row else 0

    @staticmethod
    def _household_basis_detail(
        verdict_rule: str,
        bundle: AssembledPersonaBundle,
        *,
        destination: HouseholdDestination,
        extra: str = "",
    ) -> str:
        """Compose the per-household 依据 line from the batch rule and household facts."""
        parts = [
            f"batch_rule={verdict_rule}",
            f"shared_generation={bundle.target_generation}",
            f"tier={bundle.degrade_tier.value}",
            f"digest={bundle.bundle_digest or 'n/a'}",
            f"destination={destination.value}",
        ]
        if bundle.reason_code:
            parts.append(f"assembly_reason={bundle.reason_code}")
        if extra:
            parts.append(extra)
        return "; ".join(parts)

    def _build_item(
        self,
        *,
        user_id: str,
        bundle: AssembledPersonaBundle,
        payload: dict[str, Any],
        destination: HouseholdDestination,
        outcome: HouseholdOutcome,
        served_generation: str,
        served_checksum: str,
        served_epoch: int,
        verdict_rule: str,
        verdict_basis: str,
        quarantined: bool = False,
        quarantine_ref: str = "",
        cache_key: str = "",
        voided_generation: str = "",
        voided_checksum: str = "",
        voided_digest: str = "",
    ) -> HouseholdDispositionItem:
        basis_detail = self._household_basis_detail(
            verdict_rule,
            bundle,
            destination=destination,
            extra=(
                f"quarantine_ref={quarantine_ref}" if quarantine_ref
                else f"cache_key={cache_key}" if cache_key
                else ""
            ),
        )
        return HouseholdDispositionItem(
            user_id=user_id,
            destination=destination,
            outcome=outcome,
            served_generation=served_generation,
            served_checksum=served_checksum,
            served_cache_epoch=int(served_epoch),
            bundle_digest=bundle.bundle_digest,
            degrade_tier=bundle.degrade_tier.value,
            reason_code=bundle.reason_code,
            basis_code=verdict_rule,
            basis_detail=basis_detail,
            bundle=payload,
            quarantined=quarantined,
            quarantine_ref=quarantine_ref,
            cache_key=cache_key,
            voided_generation=voided_generation,
            voided_checksum=voided_checksum,
            voided_digest=voided_digest,
        )

    def _quarantine_bundle(
        self,
        *,
        batch_id: str,
        user_id: str,
        bundle: AssembledPersonaBundle,
        payload: dict[str, Any],
        reason_code: str,
        now_ts: int,
    ) -> str:
        """Copy an old-generation result into the isolated quarantine table (never the active pool)."""
        ref = f"quarantine:{batch_id}:{user_id}:{bundle.bundle_digest or 'nodigest'}"
        with self._store.immediate_transaction() as conn:
            conn.execute(
                """
                INSERT INTO batch_quarantined_bundles (
                    batch_id, user_id, generation_id, config_checksum, cache_epoch,
                    bundle_digest, bundle_json, quarantine_reason, quarantined_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(batch_id, user_id) DO UPDATE SET
                    generation_id = excluded.generation_id,
                    config_checksum = excluded.config_checksum,
                    cache_epoch = excluded.cache_epoch,
                    bundle_digest = excluded.bundle_digest,
                    bundle_json = excluded.bundle_json,
                    quarantine_reason = excluded.quarantine_reason,
                    quarantined_at = excluded.quarantined_at
                """,
                (
                    batch_id,
                    user_id,
                    bundle.target_generation,
                    bundle.generation_checksum,
                    int(bundle.diagnostics.cache_epoch or 0),
                    bundle.bundle_digest,
                    json.dumps(payload, sort_keys=True, separators=(",", ":")),
                    reason_code,
                    int(now_ts),
                ),
            )
        return ref

    def _record_disposition_telemetry(
        self,
        *,
        batch_id: str,
        items: tuple[HouseholdDispositionItem, ...],
        decision: BatchDispositionDecision,
        rule_code: str,
        now_ts: int,
        enabled: bool,
    ) -> tuple[str, ...]:
        """Record one degradation telemetry event per household, deduped by batch number."""
        if not enabled:
            return ()
        kind = DispositionTelemetryKind.BATCH_DEGRADE_EVENT.value
        recorded: list[str] = []
        for item in items:
            existing = self._store.query_one(
                """
                SELECT 1 FROM batch_telemetry_ledger
                WHERE batch_id = ? AND telemetry_kind = ? AND user_id = ?
                """,
                (batch_id, kind, item.user_id),
            )
            if existing is not None:
                continue
            with self._store.immediate_transaction() as conn:
                cursor = conn.execute(
                    """
                    INSERT OR IGNORE INTO batch_telemetry_ledger (
                        batch_id, telemetry_kind, user_id, decision, rule_code,
                        degrade_tier, target_generation, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        batch_id,
                        kind,
                        item.user_id,
                        decision.value,
                        rule_code,
                        item.degrade_tier,
                        item.served_generation,
                        int(now_ts),
                    ),
                )
                marker_inserted = cursor.rowcount == 1
            if not marker_inserted:
                continue

            if self._telemetry_db is not None:
                bundle_payload = item.bundle or {}
                diag = bundle_payload.get("diagnostics") or {}
                staleness_raw = diag.get("staleness_sec", -1)
                record = DegradeEventRecord(
                    recorded_at=int(now_ts),
                    user_id=item.user_id,
                    cohort_id=str(bundle_payload.get("cohort_id", "")),
                    degrade_tier=item.degrade_tier,
                    source_generation=str(
                        bundle_payload.get("source_generation") or item.served_generation
                    ),
                    target_generation=item.served_generation,
                    generation_checksum=item.served_checksum,
                    cache_hit=bool(diag.get("cache_hit", False)),
                    ood_rejected=bool(int(diag.get("ood_rejected_shards", 0) or 0) > 0),
                    staleness_sec=int(staleness_raw if staleness_raw is not None else -1),
                    reason_code=(
                        f"batch_disposition:{batch_id}:{decision.value}:{rule_code}"
                    ),
                )
                self._telemetry_db.record_degrade_event_record(record)
            recorded.append(item.user_id)
        return tuple(recorded)

    def _persist_order(self, order: BatchDispositionOrder) -> None:
        order_payload = order.to_dict()
        try:
            with self._store.immediate_transaction() as conn:
                conn.execute(
                    """
                    INSERT INTO batch_disposition_orders (
                        batch_id, order_no, issued_at, decision, rule_code,
                        batch_generation, batch_checksum, batch_cache_epoch,
                        active_generation, active_checksum, current_cache_epoch,
                        generation_switched, idempotent_replay, recompute_performed,
                        telemetry_events_recorded, order_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order.batch_id,
                        order.order_no,
                        order.issued_at,
                        order.decision.value,
                        order.rule_code,
                        order.batch_generation,
                        order.batch_checksum,
                        order.batch_cache_epoch,
                        order.active_generation,
                        order.active_checksum,
                        order.current_cache_epoch,
                        int(order.generation_switched),
                        int(order.idempotent_replay),
                        int(order.recompute_performed),
                        order.telemetry_events_recorded,
                        json.dumps(order_payload, ensure_ascii=False, sort_keys=True),
                    ),
                )
                for item in order.items:
                    conn.execute(
                        """
                        INSERT INTO batch_disposition_items (
                            batch_id, user_id, destination, outcome, served_generation,
                            served_cache_epoch, bundle_digest, basis_code, created_at, item_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            order.batch_id,
                            item.user_id,
                            item.destination.value,
                            item.outcome.value,
                            item.served_generation,
                            item.served_cache_epoch,
                            item.bundle_digest,
                            item.basis_code,
                            order.issued_at,
                            json.dumps(item.to_dict(), ensure_ascii=False, sort_keys=True),
                        ),
                    )
        except sqlite3.IntegrityError as exc:
            # Concurrent first-disposition for the same batch number: the winner
            # owns the order; replay the persisted one for the loser.
            if "batch_disposition_orders" in str(exc) or "UNIQUE" in str(exc).upper():
                stored = self.get_order(order.batch_id)
                if stored is not None:
                    return
            raise BatchDispositionError(
                f"Failed to persist disposition order for batch {order.batch_id!r}: {exc}"
            ) from exc


# Convenience aliases for callers that prefer an orchestrator/manager name.
BatchDispositionOrchestrator = BatchDispositionService
BatchDispositionManager = BatchDispositionService
BatchRaceDispositionService = BatchDispositionService
