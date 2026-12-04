"""Command-line interface and runtime assembly for user_profile_fallback."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

from user_profile_fallback.batch_disposition.contracts import (
    BatchAdjudicationPolicy,
    BatchDispositionRequest,
)
from user_profile_fallback.batch_disposition.service import BatchDispositionService
from user_profile_fallback.cache_ttl_invalidator.contracts import InvalidationRule
from user_profile_fallback.cache_ttl_invalidator.service import CacheTTLInvalidatorService
from user_profile_fallback.core.profile_db import (
    ProfileSQLiteStore,
    StaleGenerationConflictError,
    read_json_file,
)
from user_profile_fallback.degrade_telemetry_db.contracts import AlertThresholdConfig
from user_profile_fallback.degrade_telemetry_db.service import DegradeTelemetryDBService
from user_profile_fallback.generation_compat_map.contracts import GenerationPublishRequest
from user_profile_fallback.generation_compat_map.service import GenerationCompatMapService
from user_profile_fallback.hotlist_fallback_tier.service import HotlistFallbackTierService
from user_profile_fallback.persona_bundle_merger.contracts import UserBundleRequest
from user_profile_fallback.persona_bundle_merger.service import PersonaBundleMergerService
from user_profile_fallback.profile_shard_loader.service import ProfileShardLoaderService
from user_profile_fallback.stale_vector_detector.contracts import BaselineSampleRecord
from user_profile_fallback.stale_vector_detector.service import StaleVectorDetectorService


def resolve_project_root() -> Path:
    """Resolve the repository root containing configs/ and sample_data/."""
    env_cfg = os.environ.get("PROFILE_CONFIG_PATH")
    if env_cfg and Path(env_cfg).is_file():
        return Path(env_cfg).resolve().parent.parent
    cwd = Path.cwd()
    if (cwd / "configs" / "profile_tiers.json").is_file():
        return cwd
    return Path(__file__).resolve().parents[2]


class ProfileEngineRuntime:
    """Wires all seven profile fallback services onto a shared SQLite WAL database."""

    def __init__(
        self,
        db_path: str | Path,
        config_path: str | Path | None = None,
        sample_dir: str | Path | None = None,
    ) -> None:
        root = resolve_project_root()
        self.config_path = Path(config_path) if config_path else root / "configs" / "profile_tiers.json"
        self.sample_dir = Path(sample_dir) if sample_dir else root / "sample_data"
        self.config_data = read_json_file(self.config_path)
        self.store = ProfileSQLiteStore(db_path)

        self.shard_loader = ProfileShardLoaderService(self.store)
        self.generation_map = GenerationCompatMapService(self.store)
        self.fallback_tier = HotlistFallbackTierService.from_config_file(self.config_path)
        self.cache_invalidator = CacheTTLInvalidatorService(
            store=self.store,
            generation_service=self.generation_map,
            tier_policy_digest=self.fallback_tier.policy_digest(),
            default_ttl_sec=int(self.config_data.get("default_cache_ttl_sec", 900)),
        )
        self.vector_detector = StaleVectorDetectorService(
            store=self.store,
            expected_dim=int(self.config_data.get("vector_dim", 8)),
            ood_norm_sigma=float(self.config_data.get("ood_norm_sigma", 3.5)),
            ood_dim_z_limit=float(self.config_data.get("ood_dim_z_limit", 4.5)),
            min_variance_floor=float(self.config_data.get("min_variance_floor", 1e-6)),
        )
        self.bundle_merger = PersonaBundleMergerService(
            shard_loader=self.shard_loader,
            generation_map=self.generation_map,
            cache_invalidator=self.cache_invalidator,
            vector_detector=self.vector_detector,
            fallback_tier=self.fallback_tier,
            long_term_weight=float(self.config_data.get("long_term_blend_weight", 0.62)),
            short_term_weight=float(self.config_data.get("short_term_blend_weight", 0.38)),
            max_tags=int(self.config_data.get("max_tags_per_bundle", 6)),
        )
        alert_cfg = self.config_data.get("alert_thresholds") or {}
        self.telemetry_db = DegradeTelemetryDBService(
            store=self.store,
            thresholds=AlertThresholdConfig(
                max_hotlist_fallback_ratio=float(alert_cfg.get("max_hotlist_fallback_ratio", 0.25)),
                max_ood_reject_ratio=float(alert_cfg.get("max_ood_reject_ratio", 0.15)),
                max_cache_eviction_burst=int(alert_cfg.get("max_cache_eviction_burst", 50)),
            ),
        )
        disposition_cfg = self.config_data.get("batch_disposition") or {}
        self.batch_disposition = BatchDispositionService(
            store=self.store,
            bundle_merger=self.bundle_merger,
            cache_invalidator=self.cache_invalidator,
            generation_map=self.generation_map,
            telemetry_db=self.telemetry_db,
            policy=BatchAdjudicationPolicy(
                mode=str(disposition_cfg.get("policy_mode", "auto")),
                burst_switch_threshold=int(disposition_cfg.get("burst_switch_threshold", 1)),
                recompute_on_clean_switch=bool(
                    disposition_cfg.get("recompute_on_clean_switch", True)
                ),
                require_latest_by_default=bool(
                    disposition_cfg.get("require_latest_by_default", False)
                ),
                estimated_recompute_factor=float(
                    disposition_cfg.get("estimated_recompute_factor", 2.0)
                ),
            ),
        )

    def bootstrap_defaults(self, include_degraded_fixture: bool = False) -> dict[str, Any]:
        """Seed generations, causal baselines, and sample shards into SQLite WAL."""
        gen_fixture = self.sample_dir / "generation_upgrade_fixture.json"
        shards_fixture = self.sample_dir / "community_profile_shards.json"
        degraded_fixture = self.sample_dir / "degraded_edge_shards.json"

        shard_payload = read_json_file(shards_fixture)
        ref_now = int(shard_payload.get("reference_now_ts", int(time.time())))
        active_state = self.generation_map.bootstrap_from_fixture(gen_fixture, now_ts=ref_now)
        self.cache_invalidator.sync_epoch_with_upstream(now_ts=ref_now, reason="bootstrap_sync")
        self.telemetry_db.record_generation_state(
            active_state,
            event_source="generation_compat_map",
            notes="bootstrap_generations",
            recorded_at=ref_now,
        )

        extra_samples: list[BaselineSampleRecord] = []
        if include_degraded_fixture and degraded_fixture.is_file():
            deg_payload = read_json_file(degraded_fixture)
            extra_samples = [
                BaselineSampleRecord.from_dict(item)
                for item in deg_payload.get("future_leak_vectors", [])
            ]

        baseline_audits = self.vector_detector.fit_baselines_from_fixture(
            shards_fixture,
            extra_samples=extra_samples,
        )
        loaded_normal = self.shard_loader.ingest_fixture_file(shards_fixture, key="shards")
        loaded_degraded = 0
        if include_degraded_fixture and degraded_fixture.is_file():
            loaded_degraded = self.shard_loader.ingest_fixture_file(degraded_fixture, key="degraded_shards")

        return {
            "reference_now_ts": ref_now,
            "active_generation": active_state.active_generation,
            "lock_version": active_state.lock_version,
            "loaded_normal_shards": loaded_normal,
            "loaded_degraded_shards": loaded_degraded,
            "baseline_audits": {k: v.to_dict() for k, v in baseline_audits.items()},
        }

    def publish_and_evict(
        self,
        request: GenerationPublishRequest,
        now_ts: int | None = None,
    ) -> dict[str, Any]:
        """Publish a new feature generation under optimistic lock and evict stale cache entries."""
        ts = int(time.time()) if now_ts is None else int(now_ts)
        pub_result = self.generation_map.publish_generation(request)
        evict_report = self.cache_invalidator.evict_on_generation_switch(now_ts=ts)
        self.telemetry_db.record_generation_state(
            pub_result,
            event_source="generation_compat_map",
            notes=f"switched_from={pub_result.previous_generation}",
            recorded_at=ts,
        )
        self.telemetry_db.record_eviction_audit(evict_report, lock_version=pub_result.lock_version)
        return {
            "publish": pub_result.to_dict(),
            "eviction": evict_report.to_dict(),
        }


def run_demo_scenario(db_path: str | Path, config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute end-to-end healthy + generation-upgrade + cache-invalidation demo scenario."""
    runtime = ProfileEngineRuntime(db_path=db_path, config_path=config_path)
    boot = runtime.bootstrap_defaults(include_degraded_fixture=False)
    ref_now = int(boot["reference_now_ts"])

    requests = [
        UserBundleRequest(user_id="u_1001", now_ts=ref_now, cohort_hint="tech_creators"),
        UserBundleRequest(user_id="u_1002", now_ts=ref_now, cohort_hint="indie_gaming"),
        UserBundleRequest(user_id="u_1003", now_ts=ref_now, cohort_hint="film_critics"),
        UserBundleRequest(user_id="u_1004", now_ts=ref_now, cohort_hint="culinary_notes"),
        UserBundleRequest(user_id="u_cold_tech", now_ts=ref_now, cohort_hint="tech_creators"),
        UserBundleRequest(user_id="u_unknown_guest", now_ts=ref_now, cohort_hint="unmapped_group"),
    ]
    first_pass = runtime.bundle_merger.assemble_batch(requests)
    runtime.telemetry_db.record_batch_assemblies(first_pass.bundles, recorded_at=ref_now)

    warm_hit = runtime.bundle_merger.assemble_single(
        UserBundleRequest(user_id="u_1001", now_ts=ref_now + 10, cohort_hint="tech_creators")
    )
    runtime.telemetry_db.record_bundle_assembly(warm_hit, recorded_at=ref_now + 10)

    upgrade_fixture = read_json_file(runtime.sample_dir / "generation_upgrade_fixture.json")
    up = upgrade_fixture["upgrade_publish_example"]
    active_before = runtime.generation_map.get_active_state()
    upgrade_res = runtime.publish_and_evict(
        GenerationPublishRequest(
            generation_id=str(up["generation_id"]),
            version_rank=int(up["version_rank"]),
            vector_dim=int(up["vector_dim"]),
            schema_fingerprint=str(up["schema_fingerprint"]),
            expected_lock_version=active_before.lock_version,
            description=str(up.get("description", "")),
            source_gen=str(up["source_gen"]),
            matrix=tuple(tuple(float(v) for v in row) for row in up["matrix"]),
            tag_aliases={str(k): str(v) for k, v in (up.get("tag_aliases") or {}).items()},
            published_at=ref_now + 20,
        ),
        now_ts=ref_now + 20,
    )

    post_upgrade = runtime.bundle_merger.assemble_single(
        UserBundleRequest(user_id="u_1002", now_ts=ref_now + 25, cohort_hint="indie_gaming")
    )
    runtime.telemetry_db.record_bundle_assembly(post_upgrade, recorded_at=ref_now + 25)
    rollup = runtime.telemetry_db.build_rollup()

    return {
        "scenario": "demo",
        "bootstrap": boot,
        "initial_batch": first_pass.to_dict(),
        "warm_cache_hit": {
            "user_id": warm_hit.user_id,
            "cache_hit": warm_hit.diagnostics.cache_hit,
            "cache_epoch": warm_hit.diagnostics.cache_epoch,
            "tier": warm_hit.degrade_tier.value,
        },
        "generation_upgrade": upgrade_res,
        "post_upgrade_assembly": {
            "user_id": post_upgrade.user_id,
            "target_generation": post_upgrade.target_generation,
            "cache_hit": post_upgrade.diagnostics.cache_hit,
            "long_term_hop_path": list(post_upgrade.diagnostics.long_term_hop_path),
            "tier": post_upgrade.degrade_tier.value,
        },
        "telemetry": rollup.to_dict(),
    }


def run_degraded_scenario(db_path: str | Path, config_path: str | Path | None = None) -> dict[str, Any]:
    """Execute degraded edge-case scenario exercising all seven TRAP defenses."""
    runtime = ProfileEngineRuntime(db_path=db_path, config_path=config_path)
    boot = runtime.bootstrap_defaults(include_degraded_fixture=True)
    deg_payload = read_json_file(runtime.sample_dir / "degraded_edge_shards.json")
    ref_now = int(deg_payload["reference_now_ts"])

    # TRAP-32: Welford offset-safe dispersion check
    offset_sample = deg_payload["high_offset_vectors"][0]
    welford_mean, welford_var = runtime.vector_detector.compute_offset_safe_dispersion(offset_sample)

    # TRAP-26: Stale generation write rejection via optimistic lock
    stale_spec = deg_payload["stale_write_payload"]
    stale_rejected = False
    stale_error = ""
    try:
        runtime.generation_map.publish_generation(
            GenerationPublishRequest(
                generation_id=str(stale_spec["generation_id"]),
                version_rank=int(stale_spec["version_rank"]),
                vector_dim=int(stale_spec["vector_dim"]),
                schema_fingerprint=str(stale_spec["schema_fingerprint"]),
                expected_lock_version=int(stale_spec["expected_lock_version"]),
                published_at=ref_now,
            )
        )
    except StaleGenerationConflictError as exc:
        stale_rejected = True
        stale_error = str(exc)

    # TRAP-23, TRAP-44: Expired boundary, OOD spike, collapsed zero-variance shards
    edge_requests = [
        UserBundleRequest(user_id="u_edge_expiry", now_ts=ref_now, cohort_hint="tech_creators"),
        UserBundleRequest(user_id="u_edge_ood", now_ts=ref_now, cohort_hint="indie_gaming"),
        UserBundleRequest(user_id="u_edge_collapsed", now_ts=ref_now, cohort_hint="unknown_cohort"),
        UserBundleRequest(user_id="u_pad_short", now_ts=ref_now, cohort_hint="tech_creators"),
        UserBundleRequest(user_id="u_pad_long", now_ts=ref_now, cohort_hint="film_critics"),
    ]
    edge_batch = runtime.bundle_merger.assemble_batch(edge_requests)
    runtime.telemetry_db.record_batch_assemblies(edge_batch.bundles, recorded_at=ref_now)

    # TRAP-53: Verify batch-vs-single padding invariance on u_pad_short
    single_short = runtime.bundle_merger.assemble_single(
        UserBundleRequest(user_id="u_pad_short", now_ts=ref_now, cohort_hint="tech_creators", bypass_cache=True)
    )
    batch_short = next(b for b in edge_batch.bundles if b.user_id == "u_pad_short")
    max_vec_diff = max(abs(a - b) for a, b in zip(single_short.embedding, batch_short.embedding))

    # TRAP-54: Upstream tier policy config digest drift invalidates warm cache immediately
    policy_evict = runtime.cache_invalidator.update_tier_policy_digest(
        "degraded_policy_rev_2",
        now_ts=ref_now + 5,
    )
    runtime.telemetry_db.record_eviction_audit(policy_evict)
    lookup_after_drift = runtime.cache_invalidator.lookup_cached_bundle("u_pad_short", now_ts=ref_now + 6)

    rollup = runtime.telemetry_db.build_rollup()
    return {
        "scenario": "degraded",
        "bootstrap": boot,
        "trap_checks": {
            "trap_23_boundary_expiry_tier": next(
                b.degrade_tier.value for b in edge_batch.bundles if b.user_id == "u_edge_expiry"
            ),
            "trap_26_stale_write_rejected": stale_rejected,
            "trap_26_error": stale_error,
            "trap_32_welford_offset_mean": round(welford_mean, 6),
            "trap_32_welford_offset_variance": round(welford_var, 10),
            "trap_42_future_samples_excluded": boot["baseline_audits"]["tech_creators:gen_v3"]["excluded_future"],
            "trap_44_ood_quarantined_tier": next(
                b.degrade_tier.value for b in edge_batch.bundles if b.user_id == "u_edge_ood"
            ),
            "trap_44_collapsed_hotlist_tier": next(
                b.degrade_tier.value for b in edge_batch.bundles if b.user_id == "u_edge_collapsed"
            ),
            "trap_53_batch_single_max_diff": round(max_vec_diff, 12),
            "trap_53_digest_equal": single_short.bundle_digest == batch_short.bundle_digest,
            "trap_54_policy_drift_evicted": policy_evict.evicted_count,
            "trap_54_post_drift_cache_hit": lookup_after_drift.hit,
        },
        "degraded_bundles": edge_batch.to_dict(),
        "telemetry": rollup.to_dict(),
    }


def _identity_matrix(dim: int) -> tuple[tuple[float, ...], ...]:
    """Build an identity projection matrix of the given dimension."""
    return tuple(tuple(1.0 if row == col else 0.0 for col in range(dim)) for row in range(dim))


def run_batch_disposition_scenario(db_path: str | Path, config_path: str | Path | None = None) -> dict[str, Any]:
    """Exercise the M8 concurrent-upgrade batch disposition boundary end to end.

    Timeline (deterministic fixture clock ref_now=1733300000):

    * Batches B1/B2 both finish computing on gen_v3 while gen_v3 is active.
    * gen_v4 goes live (single clean switch) -> B1 is adjudicated
      ``discard_and_recompute`` and repopulates the gen_v4 pool; a same-batch
      retry replays the order without duplicate telemetry.
    * gen_v5 immediately follows (连发, two switches across B2's window) -> B2
      is adjudicated ``return_and_isolate``: its gen_v3 results are returned and
      quarantined, never written into the gen_v5 cache pool.
    """
    runtime = ProfileEngineRuntime(db_path=db_path, config_path=config_path)
    boot = runtime.bootstrap_defaults(include_degraded_fixture=False)
    ref_now = int(boot["reference_now_ts"])
    sample_dir = runtime.sample_dir
    up = read_json_file(sample_dir / "generation_upgrade_fixture.json")["upgrade_publish_example"]

    cohort_hints = {
        "u_1001": "tech_creators",
        "u_1002": "indie_gaming",
        "u_1003": "film_critics",
        "u_1004": "culinary_notes",
    }
    b1_users = ["u_1001", "u_1002", "u_1003", "u_1004"]
    b2_users = ["u_1001", "u_1003"]
    batch_b1 = "BATCH-RACE-0001"
    batch_b2 = "BATCH-RACE-0002"

    # Both batches are fully computed under gen_v3 BEFORE the upgrade instant.
    gen3_b1 = runtime.bundle_merger.assemble_batch(
        [UserBundleRequest(user_id=uid, now_ts=ref_now, cohort_hint=cohort_hints[uid]) for uid in b1_users]
    )
    gen3_b2 = runtime.bundle_merger.assemble_batch(
        [UserBundleRequest(user_id=uid, now_ts=ref_now, cohort_hint=cohort_hints[uid]) for uid in b2_users]
    )
    assert gen3_b1.active_generation == "gen_v3" and gen3_b1.cache_epoch == 1
    assert gen3_b2.active_generation == "gen_v3" and gen3_b2.cache_epoch == 1

    # gen_v4 published: optimistic lock 1 -> 2, cache epoch 1 -> 2, gen3 warm entries evicted.
    runtime.publish_and_evict(
        GenerationPublishRequest(
            generation_id=str(up["generation_id"]),
            version_rank=int(up["version_rank"]),
            vector_dim=int(up["vector_dim"]),
            schema_fingerprint=str(up["schema_fingerprint"]),
            expected_lock_version=1,
            description=str(up.get("description", "")),
            source_gen=str(up["source_gen"]),
            matrix=tuple(tuple(float(v) for v in row) for row in up["matrix"]),
            tag_aliases={str(k): str(v) for k, v in (up.get("tag_aliases") or {}).items()},
            published_at=ref_now + 20,
        ),
        now_ts=ref_now + 20,
    )

    # B1 caught at one clean switch -> system rules discard-and-recompute on gen_v4.
    request_b1 = BatchDispositionRequest(
        batch_id=batch_b1,
        user_ids=tuple(b1_users),
        now_ts=ref_now + 25,
        cohort_hints=cohort_hints,
        computed_batch=gen3_b1,
        batch_started_at=ref_now,
        source="cli_batch_disposition_demo",
    )
    order_b1 = runtime.batch_disposition.dispose_batch(request_b1)
    # Same batch number retry must replay the issued order with no new telemetry.
    retry_b1 = runtime.batch_disposition.dispose_batch(request_b1)

    # gen_v5 published immediately afterwards (consecutive release / 连发): lock 2 -> 3, epoch 2 -> 3.
    runtime.publish_and_evict(
        GenerationPublishRequest(
            generation_id="gen_v5",
            version_rank=5,
            vector_dim=8,
            schema_fingerprint="v5_8d_batch_disposition_demo",
            expected_lock_version=2,
            description="Consecutive release for batch disposition burst demonstration",
            source_gen="gen_v4",
            matrix=_identity_matrix(8),
            tag_aliases={},
            published_at=ref_now + 30,
        ),
        now_ts=ref_now + 30,
    )

    # B2 stayed in flight across BOTH switches -> burst rule -> return gen_v3 and isolate.
    request_b2 = BatchDispositionRequest(
        batch_id=batch_b2,
        user_ids=tuple(b2_users),
        now_ts=ref_now + 40,
        cohort_hints=cohort_hints,
        computed_batch=gen3_b2,
        batch_started_at=ref_now,
        source="cli_batch_disposition_demo",
    )
    order_b2 = runtime.batch_disposition.dispose_batch(request_b2)

    # Post-disposition read through the normal assembly entry: active pool is gen_v5 algebra.
    post_assembly = runtime.bundle_merger.assemble_single(
        UserBundleRequest(user_id="u_1001", now_ts=ref_now + 45, cohort_hint="tech_creators")
    )

    pool_rows = runtime.store.query_all(
        """
        SELECT generation_id, cache_epoch, status, COUNT(*) AS entry_count
        FROM profile_cache_entries
        GROUP BY generation_id, cache_epoch, status
        ORDER BY generation_id, cache_epoch, status
        """
    )
    active_old_gen_rows = runtime.store.query_all(
        "SELECT COUNT(*) AS c FROM profile_cache_entries WHERE status = 'active' AND generation_id != ?",
        ("gen_v5",),
    )
    ledger_b1 = runtime.batch_disposition.count_telemetry_ledger(batch_b1)
    ledger_b2 = runtime.batch_disposition.count_telemetry_ledger(batch_b2)
    degrade_like_b1 = runtime.store.query_one(
        "SELECT COUNT(*) AS c FROM degrade_events WHERE reason_code LIKE ?",
        (f"%{batch_b1}%",),
    )
    degrade_like_b2 = runtime.store.query_one(
        "SELECT COUNT(*) AS c FROM degrade_events WHERE reason_code LIKE ?",
        (f"%{batch_b2}%",),
    )

    return {
        "scenario": "batch_disposition_race",
        "bootstrap": boot,
        "timeline": {
            "ref_now_ts": ref_now,
            "gen3_batch_computed_at": ref_now,
            "gen4_published_at": ref_now + 20,
            "b1_disposed_at": ref_now + 25,
            "gen5_published_at": ref_now + 30,
            "b2_disposed_at": ref_now + 40,
            "post_check_at": ref_now + 45,
        },
        "disposition_orders": [order_b1.to_dict(), order_b2.to_dict()],
        "retry_same_batch_id": {
            "batch_id": batch_b1,
            "idempotent_replay": retry_b1.idempotent_replay,
            "decision": retry_b1.decision.value,
            "telemetry_events_recorded": retry_b1.telemetry_events_recorded,
            "summary": retry_b1.summary(),
        },
        "cache_pool_after": [
            {
                "generation_id": row["generation_id"],
                "cache_epoch": int(row["cache_epoch"]),
                "status": row["status"],
                "entry_count": int(row["entry_count"]),
            }
            for row in pool_rows
        ],
        "active_non_gen5_entries": int(active_old_gen_rows[0]["c"]) if active_old_gen_rows else 0,
        "quarantine": {
            batch_b2: runtime.batch_disposition.count_quarantined(batch_b2),
            batch_b1: runtime.batch_disposition.count_quarantined(batch_b1),
        },
        "telemetry_dedup": {
            batch_b1: {"ledger_markers": ledger_b1, "degrade_events_with_batch_id": int(degrade_like_b1["c"])},
            batch_b2: {"ledger_markers": ledger_b2, "degrade_events_with_batch_id": int(degrade_like_b2["c"])},
        },
        "post_burst_normal_assembly": {
            "user_id": post_assembly.user_id,
            "target_generation": post_assembly.target_generation,
            "cache_epoch": post_assembly.diagnostics.cache_epoch,
            "cache_hit": post_assembly.diagnostics.cache_hit,
            "degrade_tier": post_assembly.degrade_tier.value,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser with all operational subcommands."""
    parser = argparse.ArgumentParser(
        prog="user-profile-fallback",
        description="Community user profile multi-generation compatibility and fallback CLI",
    )
    parser.add_argument("--db", default="", help="Path to SQLite WAL database file")
    parser.add_argument("--config", default="", help="Path to profile_tiers.json config")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("demo", help="Run normal multi-generation assembly and upgrade demo")
    subparsers.add_parser("degraded", help="Run degraded edge-case and fallback verification")
    subparsers.add_parser(
        "batch-disposition",
        help="Run the concurrent generation-upgrade batch disposition race scenario",
    )

    disp = subparsers.add_parser(
        "dispose-batch",
        help="Adjudicate one batch number at the generation-switch boundary and emit a disposition order",
    )
    disp.add_argument("--batch-id", required=True, help="Idempotent batch number")
    disp.add_argument("--users", nargs="+", required=True)
    disp.add_argument("--now-ts", type=int, default=1733300000)
    disp.add_argument("--cohort-hint", default="unknown_cohort")
    disp.add_argument(
        "--decision",
        choices=["auto", "commit_current", "return_and_isolate", "discard_and_recompute"],
        default="auto",
        help="Explicit adjudication hint (default: system policy adjudicates)",
    )
    disp.add_argument("--require-latest", action="store_true", help="Signal a latest-generation freshness requirement")
    disp.add_argument("--release-burst", action="store_true", help="Signal consecutive release (连发) churn")
    disp.add_argument("--switches-during-batch", type=int, default=None, help="Observed generation switches in the batch window")

    order_get = subparsers.add_parser("batch-order", help="Fetch a persisted batch disposition order by batch id")
    order_get.add_argument("--batch-id", required=True)

    pub = subparsers.add_parser("publish-gen", help="Publish a new active feature generation")
    pub.add_argument("--generation-id", required=True)
    pub.add_argument("--version-rank", type=int, required=True)
    pub.add_argument("--vector-dim", type=int, default=8)
    pub.add_argument("--schema-fingerprint", required=True)
    pub.add_argument("--expected-lock-version", type=int, required=True)
    pub.add_argument("--description", default="")

    evict = subparsers.add_parser("evict-cache", help="Evict cached profile bundles")
    evict.add_argument("--reason", default="manual_cli_eviction")
    evict.add_argument("--users", nargs="*", default=[])
    evict.add_argument("--no-bump-epoch", action="store_true")

    asm = subparsers.add_parser("assemble", help="Assemble profile bundles for specified user IDs")
    asm.add_argument("--users", nargs="+", required=True)
    asm.add_argument("--now-ts", type=int, default=1733300000)
    asm.add_argument("--cohort-hint", default="unknown_cohort")
    asm.add_argument("--bypass-cache", action="store_true")

    subparsers.add_parser("telemetry", help="Print aggregated degradation and cache telemetry")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint printing structured JSON output."""
    parser = build_parser()
    args = parser.parse_args(argv)
    config_path = args.config or None

    temp_ctx = None
    if args.db:
        db_path = Path(args.db)
    elif args.command in ("demo", "degraded", "batch-disposition"):
        temp_ctx = tempfile.TemporaryDirectory(prefix="upf_cli_")
        db_path = Path(temp_ctx.name) / "profile_fallback.sqlite3"
    else:
        db_path = Path(os.environ.get("PROFILE_DB_PATH", "/tmp/user_profile_fallback.sqlite3"))

    try:
        if args.command == "demo":
            output = run_demo_scenario(db_path=db_path, config_path=config_path)
        elif args.command == "degraded":
            output = run_degraded_scenario(db_path=db_path, config_path=config_path)
        elif args.command == "batch-disposition":
            output = run_batch_disposition_scenario(db_path=db_path, config_path=config_path)
        else:
            runtime = ProfileEngineRuntime(db_path=db_path, config_path=config_path)
            try:
                runtime.generation_map.get_active_state()
            except Exception:
                runtime.bootstrap_defaults(include_degraded_fixture=False)

            if args.command == "publish-gen":
                output = runtime.publish_and_evict(
                    GenerationPublishRequest(
                        generation_id=args.generation_id,
                        version_rank=args.version_rank,
                        vector_dim=args.vector_dim,
                        schema_fingerprint=args.schema_fingerprint,
                        expected_lock_version=args.expected_lock_version,
                        description=args.description,
                    )
                )
            elif args.command == "evict-cache":
                report = runtime.cache_invalidator.evict_entries(
                    InvalidationRule(
                        reason=args.reason,
                        user_ids=tuple(args.users),
                        bump_epoch=not args.no_bump_epoch,
                    )
                )
                runtime.telemetry_db.record_eviction_audit(report)
                output = report.to_dict()
            elif args.command == "assemble":
                reqs = [
                    UserBundleRequest(
                        user_id=uid,
                        now_ts=args.now_ts,
                        cohort_hint=args.cohort_hint,
                        bypass_cache=args.bypass_cache,
                    )
                    for uid in args.users
                ]
                batch = runtime.bundle_merger.assemble_batch(reqs)
                runtime.telemetry_db.record_batch_assemblies(batch.bundles, recorded_at=args.now_ts)
                output = batch.to_dict()
            elif args.command == "dispose-batch":
                decision_hint = None if args.decision == "auto" else args.decision
                disposition_request = BatchDispositionRequest(
                    batch_id=args.batch_id,
                    user_ids=tuple(args.users),
                    now_ts=args.now_ts,
                    cohort_hints={uid: args.cohort_hint for uid in args.users},
                    decision_hint=decision_hint,
                    require_latest=args.require_latest or None,
                    release_burst=args.release_burst or None,
                    switches_during_batch=args.switches_during_batch,
                    source="cli_dispose_batch",
                )
                output = runtime.batch_disposition.dispose_batch(disposition_request).to_dict()
            elif args.command == "batch-order":
                order = runtime.batch_disposition.get_order(args.batch_id)
                output = (
                    order.to_dict()
                    if order is not None
                    else {"found": False, "batch_id": args.batch_id}
                )
            elif args.command == "telemetry":
                output = {
                    "rollup": runtime.telemetry_db.build_rollup().to_dict(),
                    "active_generation": runtime.generation_map.get_active_state().to_dict(),
                    "cache_epoch": runtime.cache_invalidator.get_epoch_state().to_dict(),
                }
            else:
                parser.error(f"Unknown command: {args.command}")
                return 2

        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()


if __name__ == "__main__":
    sys.exit(main())
