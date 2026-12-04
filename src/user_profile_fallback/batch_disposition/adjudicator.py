"""Pure deterministic adjudication policy for concurrent generation-upgrade batches.

The adjudicator has no SQLite or clock dependencies so the ruling matrix can be
unit-tested directly and replayed from a persisted disposition order.
"""

from __future__ import annotations

from dataclasses import replace

from user_profile_fallback.batch_disposition.contracts import (
    BatchAdjudicationPolicy,
    BatchAdjudicationSignals,
    BatchDispositionDecision,
    AdjudicationVerdict,
)

RULE_NO_DRIFT_COMMIT = "R0_NO_GENERATION_DRIFT_COMMIT"
RULE_EXPLICIT_RETURN_ISOLATE = "R1_EXPLICIT_RETURN_AND_ISOLATE"
RULE_EXPLICIT_DISCARD_RECOMPUTE = "R2_EXPLICIT_DISCARD_AND_RECOMPUTE"
RULE_RELEASE_BURST_ISOLATE = "R3_RELEASE_BURST_RECOMPUTE_AMPLIFICATION_GUARD"
RULE_FRESHNESS_RECOMPUTE = "R4_FRESHNESS_LATEST_REQUIRED_RECOMPUTE"
RULE_CLEAN_SWITCH_RECOMPUTE = "R5_CLEAN_SINGLE_SWITCH_RECOMPUTE"
RULE_POLICY_DEFAULT_ISOLATE = "R6_POLICY_DEFAULT_RETURN_ISOLATE"

CODE_GENERATION_MATCHES = "BATCH_GENERATION_MATCHES_ACTIVE"
CODE_EPOCH_ALIGNED = "CACHE_ALGEBRA_EPOCH_ALIGNED"
CODE_SWITCH_DURING_BATCH = "GENERATION_SWITCH_DURING_BATCH"
CODE_OLD_GEN_FORBIDDEN = "OLD_GENERATION_RESULT_WRITE_FORBIDDEN_TO_NEW_CACHE"
CODE_BURST_GUARD = "RELEASE_BURST_RECOMPUTE_AMPLIFICATION_GUARD"
CODE_BURST_DETECTED = "CONSECUTIVE_RELEASE_BURST_DETECTED"
CODE_FRESHNESS = "FRESHNESS_REQUIRES_LATEST_GENERATION"
CODE_CLEAN_SETTLED = "SINGLE_SETTLED_UPGRADE_NO_BURST"
CODE_RECOMPUTE_LATEST = "WHOLE_BATCH_RECOMPUTE_FOR_RELEASE_LATEST"
CODE_ISOLATE_PROTECTS_POOL = "OLD_RESULTS_QUARANTINED_NEW_POOL_PROTECTED"
CODE_POLICY_ISOLATE = "POLICY_DEFAULT_PREFER_ISOLATION"
CODE_EXPLICIT_OVERRIDE = "EXPLICIT_ADJUDICATION_OVERRIDE"


def effective_policy(
    policy: BatchAdjudicationPolicy | None,
    *,
    decision_hint: str | None,
    require_latest: bool | None,
) -> BatchAdjudicationPolicy:
    """Apply per-call signal overrides on top of the configured policy."""
    base = policy or BatchAdjudicationPolicy()
    updates: dict[str, object] = {}
    if decision_hint and decision_hint != "auto":
        updates["mode"] = decision_hint
    if require_latest is not None:
        updates["require_latest_by_default"] = bool(require_latest)
    if updates:
        return replace(base, **updates)  # type: ignore[arg-type]
    return base


def _drift_facts(signals: BatchAdjudicationSignals) -> str:
    return (
        f"批次 {signals.batch_id} 按 {signals.batch_generation}"
        f"（缓存代数 ep{signals.batch_cache_epoch}）刚算完，"
        f"而当前活跃世代已上线 {signals.active_generation}"
        f"（缓存代数 ep{signals.current_cache_epoch}）"
    )


def adjudicate(
    signals: BatchAdjudicationSignals,
    policy: BatchAdjudicationPolicy | None = None,
) -> AdjudicationVerdict:
    """Return the batch-level ruling for the supplied race signals.

    Decision matrix (all rules are deterministic and explainable):

    * no generation/epoch drift                         -> COMMIT_CURRENT (R0)
    * explicit hint return_and_isolate                  -> RETURN_AND_ISOLATE (R1)
    * explicit hint discard_and_recompute               -> DISCARD_AND_RECOMPUTE (R2)
    * drift + release burst (连发)                      -> RETURN_AND_ISOLATE (R3)
    * drift + caller requires latest (no burst)         -> DISCARD_AND_RECOMPUTE (R4)
    * drift + one clean switch + policy recompute       -> DISCARD_AND_RECOMPUTE (R5)
    * drift + policy prefers isolation                  -> RETURN_AND_ISOLATE (R6)
    """
    pol = policy or BatchAdjudicationPolicy()
    signal_dump = signals.to_dict()
    factor = float(signals.estimated_recompute_factor or pol.estimated_recompute_factor)

    if not signals.generation_switched:
        return AdjudicationVerdict(
            decision=BatchDispositionDecision.COMMIT_CURRENT,
            rule_code=RULE_NO_DRIFT_COMMIT,
            basis=(
                f"批次 {signals.batch_id} 的计算世代 {signals.batch_generation} 与当前活跃世代一致，"
                f"缓存代数同为 ep{signals.current_cache_epoch}，升代竞态未发生；"
                "本批所有人共用同一世代与缓存代数，结果按当前代数校验后写入活跃缓存池并直接交付。"
            ),
            basis_codes=(CODE_GENERATION_MATCHES, CODE_EPOCH_ALIGNED),
            recompute_required=False,
            isolate_required=False,
            signals=signal_dump,
            policy_version=pol.policy_version,
        )

    hint = (signals.decision_hint or pol.mode or "auto").strip()
    if hint == BatchDispositionDecision.RETURN_AND_ISOLATE.value:
        return AdjudicationVerdict(
            decision=BatchDispositionDecision.RETURN_AND_ISOLATE,
            rule_code=RULE_EXPLICIT_RETURN_ISOLATE,
            basis=(
                f"{_drift_facts(signals)}；系统按显式裁定策略选择「退回旧代并隔离」："
                "旧代结果一律不得写入或覆盖四代（新代）缓存，整批复用三代画像交付，"
                "副本转入批次隔离区并登记处置单，新代缓存池保持干净可用。"
            ),
            basis_codes=(CODE_EXPLICIT_OVERRIDE, CODE_SWITCH_DURING_BATCH, CODE_OLD_GEN_FORBIDDEN,
                         CODE_ISOLATE_PROTECTS_POOL),
            recompute_required=False,
            isolate_required=True,
            signals=signal_dump,
            policy_version=pol.policy_version,
        )

    if hint == BatchDispositionDecision.DISCARD_AND_RECOMPUTE.value:
        return AdjudicationVerdict(
            decision=BatchDispositionDecision.DISCARD_AND_RECOMPUTE,
            rule_code=RULE_EXPLICIT_DISCARD_RECOMPUTE,
            basis=(
                f"{_drift_facts(signals)}；系统按显式裁定策略选择「整批作废按新代重算」："
                "三代结果仅保留作废审计（摘要入单，不进新池），同批所有户按 "
                f"{signals.active_generation} 统一重算并回填 ep{signals.current_cache_epoch}，"
                "发版后即读最新画像；预计额外拼装成本约为单次的 %.1fx。" % factor
            ),
            basis_codes=(CODE_EXPLICIT_OVERRIDE, CODE_SWITCH_DURING_BATCH, CODE_RECOMPUTE_LATEST),
            recompute_required=True,
            isolate_required=False,
            signals=signal_dump,
            policy_version=pol.policy_version,
        )

    burst = signals.resolved_release_burst(pol)
    if burst:
        return AdjudicationVerdict(
            decision=BatchDispositionDecision.RETURN_AND_ISOLATE,
            rule_code=RULE_RELEASE_BURST_ISOLATE,
            basis=(
                f"{_drift_facts(signals)}，且批次窗口内观测到 {signals.switches_during_batch} 次升代"
                f"（超过连发阈值 {pol.burst_switch_threshold}），属于连发场景；"
                f"若整批按新代重算，拼装耗时将按约 {factor:.1f}x 放大且重算结果仍可能被下一次升代越过，"
                "故系统裁定「退回旧代并隔离」：三代结果退回本批、逐户登记去向与摘要，"
                "副本入隔离区，绝不写入/覆盖新代缓存，护住新池并避免重算风暴。"
            ),
            basis_codes=(CODE_SWITCH_DURING_BATCH, CODE_BURST_DETECTED, CODE_BURST_GUARD,
                         CODE_OLD_GEN_FORBIDDEN, CODE_ISOLATE_PROTECTS_POOL),
            recompute_required=False,
            isolate_required=True,
            signals=signal_dump,
            policy_version=pol.policy_version,
        )

    if signals.require_latest or pol.require_latest_by_default:
        return AdjudicationVerdict(
            decision=BatchDispositionDecision.DISCARD_AND_RECOMPUTE,
            rule_code=RULE_FRESHNESS_RECOMPUTE,
            basis=(
                f"{_drift_facts(signals)}；本批带最新世代时效要求且窗口内仅单次干净升代、无连发放大，"
                "系统裁定「整批作废按新代重算」：旧代结果作废留痕，全批按 "
                f"{signals.active_generation}/ep{signals.current_cache_epoch} 重算并写入新池，"
                "发版即读最新；预计额外成本约 %.1fx，在单次升代下可控。" % factor
            ),
            basis_codes=(CODE_SWITCH_DURING_BATCH, CODE_FRESHNESS, CODE_CLEAN_SETTLED,
                         CODE_RECOMPUTE_LATEST),
            recompute_required=True,
            isolate_required=False,
            signals=signal_dump,
            policy_version=pol.policy_version,
        )

    if pol.recompute_on_clean_switch:
        return AdjudicationVerdict(
            decision=BatchDispositionDecision.DISCARD_AND_RECOMPUTE,
            rule_code=RULE_CLEAN_SWITCH_RECOMPUTE,
            basis=(
                f"{_drift_facts(signals)}；批次按三代刚算完、四代已上线，窗口内仅一次干净升代、"
                "未触发连发成本放大。权衡「停在旧画像」与「耗时翻倍」后，系统裁定「整批作废按四代重算」："
                "三代结果不写入新池、仅以摘要作废留痕；同批所有人共用 "
                f"{signals.active_generation} 与 ep{signals.current_cache_epoch} 统一重算交付，"
                "发版即读最新画像，额外拼装成本约 %.1fx。" % factor
            ),
            basis_codes=(CODE_SWITCH_DURING_BATCH, CODE_CLEAN_SETTLED, CODE_RECOMPUTE_LATEST,
                         CODE_OLD_GEN_FORBIDDEN),
            recompute_required=True,
            isolate_required=False,
            signals=signal_dump,
            policy_version=pol.policy_version,
        )

    return AdjudicationVerdict(
        decision=BatchDispositionDecision.RETURN_AND_ISOLATE,
        rule_code=RULE_POLICY_DEFAULT_ISOLATE,
        basis=(
            f"{_drift_facts(signals)}；当前策略在干净升代下也优先保护新缓存池与成本稳定，"
            "系统裁定「退回旧代并隔离」：本批交付三代旧画像，结果副本隔离留存，"
            "不写入或覆盖新代缓存；如需最新画像可凭同一批次号发起重算重试（幂等登记）。"
        ),
        basis_codes=(CODE_SWITCH_DURING_BATCH, CODE_POLICY_ISOLATE, CODE_OLD_GEN_FORBIDDEN,
                     CODE_ISOLATE_PROTECTS_POOL),
        recompute_required=False,
        isolate_required=True,
        signals=signal_dump,
        policy_version=pol.policy_version,
    )


class BatchAdjudicator:
    """Object-oriented facade over the pure :func:`adjudicate` rule engine."""

    def __init__(self, policy: BatchAdjudicationPolicy | None = None) -> None:
        self.policy = policy or BatchAdjudicationPolicy()

    def adjudicate(
        self,
        signals: BatchAdjudicationSignals,
        policy: BatchAdjudicationPolicy | None = None,
    ) -> AdjudicationVerdict:
        """Rule the supplied signals using the given policy or the adjudicator default."""
        return adjudicate(signals, policy or self.policy)

