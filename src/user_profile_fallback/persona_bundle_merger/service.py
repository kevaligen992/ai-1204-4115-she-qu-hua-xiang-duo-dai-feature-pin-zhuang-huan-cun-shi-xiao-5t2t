"""Service facade for M6 persona_bundle_merger orchestrating M1..M5."""

from __future__ import annotations

from typing import Any, Sequence

from user_profile_fallback.cache_ttl_invalidator.service import CacheTTLInvalidatorService
from user_profile_fallback.generation_compat_map.service import GenerationCompatMapService
from user_profile_fallback.hotlist_fallback_tier.contracts import DegradeTier
from user_profile_fallback.hotlist_fallback_tier.service import HotlistFallbackTierService
from user_profile_fallback.persona_bundle_merger.contracts import (
    AssembledPersonaBundle,
    BatchAssemblyResponse,
    MergeDiagnostics,
    TagWeightEntry,
    UserBundleRequest,
)
from user_profile_fallback.persona_bundle_merger.masked_bundle_composer import (
    compute_bundle_digest,
    fuse_dual_horizon_vectors,
    l2_normalize_vector,
    masked_normalize_tag_batch,
    masked_tag_context_adjustment,
    merge_dual_horizon_tags,
    pad_tag_batch,
)
from user_profile_fallback.profile_shard_loader.contracts import ShardQuerySpec
from user_profile_fallback.profile_shard_loader.service import ProfileShardLoaderService
from user_profile_fallback.stale_vector_detector.service import StaleVectorDetectorService


class PersonaBundleMergerService:
    """Assembles multi-generation user profile bundles with cache validation and fallback."""

    def __init__(
        self,
        shard_loader: ProfileShardLoaderService,
        generation_map: GenerationCompatMapService,
        cache_invalidator: CacheTTLInvalidatorService,
        vector_detector: StaleVectorDetectorService,
        fallback_tier: HotlistFallbackTierService,
        long_term_weight: float = 0.62,
        short_term_weight: float = 0.38,
        max_tags: int = 6,
    ) -> None:
        self._shard_loader = shard_loader
        self._generation_map = generation_map
        self._cache_invalidator = cache_invalidator
        self._vector_detector = vector_detector
        self._fallback_tier = fallback_tier
        self._long_term_weight = float(long_term_weight)
        self._short_term_weight = float(short_term_weight)
        self._max_tags = max(1, int(max_tags))

    def assemble_single(self, request: UserBundleRequest) -> AssembledPersonaBundle:
        """Assemble a single user's profile bundle."""
        batch_response = self.assemble_batch([request])
        return batch_response.bundles[0]

    def assemble_batch(self, requests: Sequence[UserBundleRequest]) -> BatchAssemblyResponse:
        """Assemble a batch of user profiles guaranteeing padding-invariant outputs (TRAP-53)."""
        active_state = self._generation_map.get_active_state()
        target_spec = self._generation_map.get_generation_spec(active_state.active_generation)
        expected_dim = target_spec.vector_dim if target_spec is not None else self._fallback_tier.policy.vector_dim
        epoch_state = self._cache_invalidator.sync_epoch_with_upstream(
            now_ts=requests[0].now_ts if requests else None
        )

        prepared_items: list[dict[str, Any]] = []
        raw_tag_sequences: list[list[tuple[str, float]]] = []

        for req in requests:
            cached = None
            cache_reason = "cache_bypassed"
            if not req.bypass_cache:
                decision = self._cache_invalidator.lookup_cached_bundle(req.user_id, req.now_ts)
                cache_reason = decision.reason
                if decision.hit and decision.payload:
                    cached = self._deserialize_cached_bundle(
                        decision.payload,
                        cache_epoch=epoch_state.cache_epoch,
                    )

            if cached is not None:
                prepared_items.append({"cached": cached, "request": req})
                raw_tag_sequences.append([(entry.tag, entry.weight) for entry in cached.tags])
                continue

            outcome = self._shard_loader.load_user_shards(
                ShardQuerySpec(user_id=req.user_id, now_ts=req.now_ts, include_expired_audit=True)
            )
            cohort_id = outcome.inferred_cohort(default_cohort=req.cohort_hint)
            staleness_sec = self._shard_loader.shard_staleness_sec(outcome)

            lt_vec, lt_tags, lt_hops, lt_gen, lt_health = self._project_and_validate_shard(
                outcome.long_term,
                cohort_id=cohort_id,
                target_gen=active_state.active_generation,
                expected_dim=expected_dim,
            )
            st_vec, st_tags, st_hops, st_gen, st_health = self._project_and_validate_shard(
                outcome.short_term,
                cohort_id=cohort_id,
                target_gen=active_state.active_generation,
                expected_dim=expected_dim,
            )

            fallback_decision = self._fallback_tier.evaluate_fallback(
                user_id=req.user_id,
                cohort_id=cohort_id,
                long_term_embedding=lt_vec,
                long_term_tags=lt_tags,
                long_term_health=lt_health,
                short_term_embedding=st_vec,
                short_term_tags=st_tags,
                short_term_health=st_health,
                expired_shard_count=outcome.expired_count,
            )

            if fallback_decision.tier == DegradeTier.LIVE_PERSONA and lt_vec is not None and st_vec is not None:
                base_vec = fuse_dual_horizon_vectors(
                    long_term_vec=lt_vec,
                    short_term_vec=st_vec,
                    long_term_weight=self._long_term_weight,
                    short_term_weight=self._short_term_weight,
                    long_term_freshness=outcome.long_term_freshness,
                    short_term_freshness=outcome.short_term_freshness,
                )
                tag_seq = merge_dual_horizon_tags(
                    long_term_tags=lt_tags,
                    short_term_tags=st_tags,
                    long_term_weight=self._long_term_weight,
                    short_term_weight=self._short_term_weight,
                    long_term_freshness=outcome.long_term_freshness,
                    short_term_freshness=outcome.short_term_freshness,
                )
                source_gen = lt_gen or st_gen or active_state.active_generation
            else:
                base_vec = l2_normalize_vector(fallback_decision.embedding)
                tag_seq = sorted(
                    ((k, float(v)) for k, v in fallback_decision.tags.items() if float(v) > 0.0),
                    key=lambda pair: (-pair[1], pair[0]),
                )
                source_gen = lt_gen or st_gen or "fallback_prior"

            prepared_items.append(
                {
                    "cached": None,
                    "request": req,
                    "cohort_id": fallback_decision.cohort_id,
                    "source_generation": source_gen,
                    "fallback": fallback_decision,
                    "base_vec": base_vec,
                    "cache_reason": cache_reason,
                    "expired_shards": outcome.expired_count,
                    "staleness_sec": staleness_sec,
                    "lt_hops": lt_hops,
                    "st_hops": st_hops,
                }
            )
            raw_tag_sequences.append(tag_seq)

        _, padded_scores, masks, padded_width = pad_tag_batch(raw_tag_sequences)
        normalized_tags_batch, _, valid_counts = masked_normalize_tag_batch(
            raw_tag_sequences,
            max_tags=self._max_tags,
        )

        assembled_bundles: list[AssembledPersonaBundle] = []
        for idx, item in enumerate(prepared_items):
            if item["cached"] is not None:
                assembled_bundles.append(item["cached"])
                continue

            req: UserBundleRequest = item["request"]
            fallback_decision = item["fallback"]
            norm_tags = normalized_tags_batch[idx]
            final_vec = masked_tag_context_adjustment(
                base_embedding=item["base_vec"],
                tag_entries=norm_tags,
                padded_scores=padded_scores[idx],
                mask_row=masks[idx],
            )
            digest = compute_bundle_digest(
                user_id=req.user_id,
                target_generation=active_state.active_generation,
                generation_checksum=active_state.active_checksum,
                tier_value=fallback_decision.tier.value,
                embedding=final_vec,
                tags=norm_tags,
            )
            diagnostics = MergeDiagnostics(
                cache_hit=False,
                cache_reason=item["cache_reason"],
                cache_epoch=epoch_state.cache_epoch,
                expired_shards=item["expired_shards"],
                ood_rejected_shards=fallback_decision.ood_rejected_shards,
                staleness_sec=item["staleness_sec"],
                long_term_hop_path=item["lt_hops"],
                short_term_hop_path=item["st_hops"],
                padded_width=padded_width,
                valid_tag_slots=valid_counts[idx],
            )
            bundle = AssembledPersonaBundle(
                user_id=req.user_id,
                cohort_id=item["cohort_id"],
                source_generation=item["source_generation"],
                target_generation=active_state.active_generation,
                generation_checksum=active_state.active_checksum,
                degrade_tier=fallback_decision.tier,
                confidence=fallback_decision.confidence,
                reason_code=fallback_decision.reason_code,
                embedding=final_vec,
                tags=norm_tags,
                hotlist_item_ids=fallback_decision.hotlist_item_ids,
                bundle_digest=digest,
                diagnostics=diagnostics,
            )
            if not req.bypass_cache:
                # Guarded commit at the assembly/cache boundary: if a generation
                # switch landed while this batch was computing, a stale-target
                # bundle is refused instead of being re-stamped into the new pool
                # (M8 batch disposition owns the return-isolate/recompute ruling).
                self._cache_invalidator.commit_bundle_if_epoch_current(
                    user_id=req.user_id,
                    bundle_payload=bundle.to_dict(),
                    now_ts=req.now_ts,
                )
            assembled_bundles.append(bundle)

        return BatchAssemblyResponse(
            active_generation=active_state.active_generation,
            active_checksum=active_state.active_checksum,
            cache_epoch=epoch_state.cache_epoch,
            batch_padded_width=padded_width,
            bundles=tuple(assembled_bundles),
        )

    def _project_and_validate_shard(
        self,
        shard: Any,
        cohort_id: str,
        target_gen: str,
        expected_dim: int,
    ) -> tuple[tuple[float, ...] | None, dict[str, float], tuple[str, ...], str | None, Any]:
        if shard is None:
            return None, {}, (), None, None
        projected = self._generation_map.project_to_active(
            source_gen=shard.generation_id,
            embedding=shard.embedding,
            tags=shard.tags,
            target_gen=target_gen,
        )
        health = self._vector_detector.inspect_vector(
            embedding=projected.embedding,
            cohort_id=cohort_id,
            generation_id=target_gen,
            expected_dim=expected_dim,
        )
        return projected.embedding, projected.tags, projected.hop_path, shard.generation_id, health

    @staticmethod
    def _deserialize_cached_bundle(payload: dict[str, Any], cache_epoch: int) -> AssembledPersonaBundle:
        diag_raw = payload.get("diagnostics") or {}
        tags = tuple(
            TagWeightEntry(tag=str(item["tag"]), weight=float(item["weight"]))
            for item in payload.get("tags", [])
        )
        return AssembledPersonaBundle(
            user_id=str(payload["user_id"]),
            cohort_id=str(payload["cohort_id"]),
            source_generation=str(payload["source_generation"]),
            target_generation=str(payload["target_generation"]),
            generation_checksum=str(payload["generation_checksum"]),
            degrade_tier=DegradeTier(str(payload["degrade_tier"])),
            confidence=float(payload["confidence"]),
            reason_code=str(payload["reason_code"]),
            embedding=tuple(float(v) for v in payload["embedding"]),
            tags=tags,
            hotlist_item_ids=tuple(str(i) for i in payload.get("hotlist_item_ids", [])),
            bundle_digest=str(payload.get("bundle_digest", "")),
            diagnostics=MergeDiagnostics(
                cache_hit=True,
                cache_reason="cache_hit",
                cache_epoch=cache_epoch,
                expired_shards=int(diag_raw.get("expired_shards", 0)),
                ood_rejected_shards=int(diag_raw.get("ood_rejected_shards", 0)),
                staleness_sec=int(diag_raw.get("staleness_sec", -1)),
                long_term_hop_path=tuple(str(x) for x in diag_raw.get("long_term_hop_path", [])),
                short_term_hop_path=tuple(str(x) for x in diag_raw.get("short_term_hop_path", [])),
                padded_width=int(diag_raw.get("padded_width", 0)),
                valid_tag_slots=int(diag_raw.get("valid_tag_slots", len(tags))),
            ),
        )
