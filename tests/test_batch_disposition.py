"""Unit and integration tests for M8 batch_disposition (TRAP-61).

Covers the concurrent generation-upgrade batch disposition contract:

* a gen_v3 batch that finishes just as gen_v4 goes live is adjudicated by the
  system between ``return_and_isolate`` and ``discard_and_recompute``;
* old-generation results never write into or overwrite the new-generation cache;
* the whole batch shares one generation and one cache algebra;
* the delivered 批次处置单 records per-household destination, result, and basis;
* retrying the same batch number replays the order and never duplicates
  degradation telemetry.
"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

from user_profile_fallback.api import create_profile_server
from user_profile_fallback.batch_disposition import (
    BatchAdjudicationPolicy,
    BatchAdjudicationSignals,
    BatchDispositionDecision,
    BatchDispositionRequest,
    BatchAdjudicator,
    HouseholdDestination,
    RULE_CLEAN_SWITCH_RECOMPUTE,
    RULE_EXPLICIT_DISCARD_RECOMPUTE,
    RULE_EXPLICIT_RETURN_ISOLATE,
    RULE_NO_DRIFT_COMMIT,
    RULE_RELEASE_BURST_ISOLATE,
    adjudicate,
)
from user_profile_fallback.cli import ProfileEngineRuntime, main as cli_main
from user_profile_fallback.core.profile_db import CacheEpochMismatchError
from user_profile_fallback.generation_compat_map.contracts import GenerationPublishRequest
from user_profile_fallback.persona_bundle_merger.contracts import UserBundleRequest

ROOT = Path(__file__).resolve().parents[1]
REF_NOW = 1733300000
COHORT_HINTS = {
    "u_1001": "tech_creators",
    "u_1002": "indie_gaming",
    "u_1003": "film_critics",
    "u_1004": "culinary_notes",
}


def identity_matrix(dim: int = 8) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(1.0 if row == col else 0.0 for col in range(dim)) for row in range(dim))


def build_runtime(tmp_dir: str) -> ProfileEngineRuntime:
    db_path = Path(tmp_dir) / "m8_batch_disposition.sqlite3"
    runtime = ProfileEngineRuntime(
        db_path=db_path,
        config_path=ROOT / "configs" / "profile_tiers.json",
        sample_dir=ROOT / "sample_data",
    )
    runtime.bootstrap_defaults(include_degraded_fixture=False)
    return runtime


def publish_gen4(runtime: ProfileEngineRuntime, ts: int = REF_NOW + 20, expected_lock: int = 1) -> dict:
    fixture = json.loads((ROOT / "sample_data" / "generation_upgrade_fixture.json").read_text(encoding="utf-8"))
    up = fixture["upgrade_publish_example"]
    return runtime.publish_and_evict(
        GenerationPublishRequest(
            generation_id=str(up["generation_id"]),
            version_rank=int(up["version_rank"]),
            vector_dim=int(up["vector_dim"]),
            schema_fingerprint=str(up["schema_fingerprint"]),
            expected_lock_version=expected_lock,
            description=str(up.get("description", "")),
            source_gen=str(up["source_gen"]),
            matrix=tuple(tuple(float(v) for v in row) for row in up["matrix"]),
            tag_aliases={str(k): str(v) for k, v in (up.get("tag_aliases") or {}).items()},
            published_at=ts,
        ),
        now_ts=ts,
    )


def publish_gen5(runtime: ProfileEngineRuntime, ts: int = REF_NOW + 30, expected_lock: int = 2) -> dict:
    return runtime.publish_and_evict(
        GenerationPublishRequest(
            generation_id="gen_v5",
            version_rank=5,
            vector_dim=8,
            schema_fingerprint="v5_8d_m8_test",
            expected_lock_version=expected_lock,
            description="Consecutive release for burst adjudication",
            source_gen="gen_v4",
            matrix=identity_matrix(8),
            published_at=ts,
        ),
        now_ts=ts,
    )


def gen3_batch(runtime: ProfileEngineRuntime, users: tuple[str, ...], now_ts: int = REF_NOW):
    return runtime.bundle_merger.assemble_batch(
        [UserBundleRequest(user_id=uid, now_ts=now_ts, cohort_hint=COHORT_HINTS[uid]) for uid in users]
    )


def http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestBatchAdjudicatorRules(unittest.TestCase):
    """Pure deterministic ruling matrix for the system adjudicator."""

    def signals(self, **overrides) -> BatchAdjudicationSignals:
        base = dict(
            batch_id="b",
            batch_generation="gen_v3",
            active_generation="gen_v4",
            batch_cache_epoch=1,
            current_cache_epoch=2,
            generation_switched=True,
            switches_during_batch=1,
            batch_size=3,
        )
        base.update(overrides)
        return BatchAdjudicationSignals(**base)

    def test_r0_no_drift_commits_current(self) -> None:
        verdict = adjudicate(
            self.signals(
                batch_generation="gen_v4",
                active_generation="gen_v4",
                batch_cache_epoch=2,
                current_cache_epoch=2,
                generation_switched=False,
            )
        )
        self.assertEqual(verdict.decision, BatchDispositionDecision.COMMIT_CURRENT)
        self.assertEqual(verdict.rule_code, RULE_NO_DRIFT_COMMIT)
        self.assertFalse(verdict.recompute_required)
        self.assertFalse(verdict.isolate_required)
        self.assertIn("同一世代与缓存代数", verdict.basis)

    def test_r5_clean_single_switch_defaults_to_whole_batch_recompute(self) -> None:
        verdict = adjudicate(self.signals())
        self.assertEqual(verdict.decision, BatchDispositionDecision.DISCARD_AND_RECOMPUTE)
        self.assertEqual(verdict.rule_code, RULE_CLEAN_SWITCH_RECOMPUTE)
        self.assertTrue(verdict.recompute_required)
        self.assertIn("gen_v4", verdict.basis)
        self.assertTrue(any("OLD_GENERATION" in code for code in verdict.basis_codes))

    def test_r3_consecutive_release_burst_returns_and_isolates(self) -> None:
        verdict = adjudicate(self.signals(switches_during_batch=2))
        self.assertEqual(verdict.decision, BatchDispositionDecision.RETURN_AND_ISOLATE)
        self.assertEqual(verdict.rule_code, RULE_RELEASE_BURST_ISOLATE)
        self.assertTrue(verdict.isolate_required)
        self.assertIn("连发", verdict.basis)

    def test_release_burst_explicit_flag_overrides_switch_count(self) -> None:
        verdict = adjudicate(self.signals(switches_during_batch=1, release_burst=True))
        self.assertEqual(verdict.decision, BatchDispositionDecision.RETURN_AND_ISOLATE)

    def test_r4_require_latest_recomputes_on_clean_switch(self) -> None:
        verdict = adjudicate(self.signals(require_latest=True))
        self.assertEqual(verdict.decision, BatchDispositionDecision.DISCARD_AND_RECOMPUTE)
        self.assertEqual(verdict.rule_code, "R4_FRESHNESS_LATEST_REQUIRED_RECOMPUTE")

    def test_explicit_hints_override_signal_defaults(self) -> None:
        isolate = adjudicate(self.signals(decision_hint="return_and_isolate"))
        self.assertEqual(isolate.decision, BatchDispositionDecision.RETURN_AND_ISOLATE)
        self.assertEqual(isolate.rule_code, RULE_EXPLICIT_RETURN_ISOLATE)

        recompute = adjudicate(
            self.signals(switches_during_batch=3, decision_hint="discard_and_recompute")
        )
        self.assertEqual(recompute.decision, BatchDispositionDecision.DISCARD_AND_RECOMPUTE)
        self.assertEqual(recompute.rule_code, RULE_EXPLICIT_DISCARD_RECOMPUTE)

    def test_policy_can_default_clean_switch_to_isolation(self) -> None:
        policy = BatchAdjudicationPolicy(recompute_on_clean_switch=False)
        verdict = adjudicate(self.signals(), policy)
        self.assertEqual(verdict.decision, BatchDispositionDecision.RETURN_AND_ISOLATE)
        self.assertEqual(verdict.rule_code, "R6_POLICY_DEFAULT_RETURN_ISOLATE")

    def test_batch_adjudicator_facade_matches_function(self) -> None:
        adjudicator = BatchAdjudicator()
        verdict = adjudicator.adjudicate(self.signals(switches_during_batch=2))
        self.assertEqual(verdict.decision, BatchDispositionDecision.RETURN_AND_ISOLATE)

    def test_invalid_decision_hint_rejected(self) -> None:
        with self.assertRaises(ValueError):
            BatchDispositionRequest(batch_id="b", decision_hint="burn_everything")


class TestBatchDispositionServiceRace(unittest.TestCase):
    """End-to-end service behavior for the gen_v3-finished / gen_v4-live race."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.runtime = build_runtime(self._tmp.name)
        self.ref = REF_NOW

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _active_cache_generations(self) -> list[dict]:
        rows = self.runtime.store.query_all(
            "SELECT generation_id, cache_epoch, COUNT(*) AS c FROM profile_cache_entries "
            "WHERE status = 'active' GROUP BY generation_id, cache_epoch ORDER BY generation_id"
        )
        return [{"generation_id": r["generation_id"], "cache_epoch": int(r["cache_epoch"]), "count": int(r["c"])} for r in rows]

    def test_trap61_clean_switch_adjudicates_discard_and_recompute_order(self) -> None:
        """TRAP-61a: gen3 batch completed, gen4 online -> system voids and recomputes on gen4."""
        users = ("u_1001", "u_1002", "u_1003", "u_1004")
        gen3 = gen3_batch(self.runtime, users)
        self.assertEqual(gen3.active_generation, "gen_v3")
        self.assertEqual(gen3.cache_epoch, 1)
        gen3_digests = {b.user_id: b.bundle_digest for b in gen3.bundles}

        publish_gen4(self.runtime)
        active = self.runtime.generation_map.get_active_state()
        self.assertEqual(active.active_generation, "gen_v4")
        self.assertEqual(self.runtime.cache_invalidator.get_epoch_state().cache_epoch, 2)

        order = self.runtime.batch_disposition.dispose_batch(
            BatchDispositionRequest(
                batch_id="m8-clean-recompute-1",
                user_ids=users,
                now_ts=self.ref + 25,
                cohort_hints=COHORT_HINTS,
                computed_batch=gen3,
                batch_started_at=self.ref,
            )
        )

        # Batch-level ruling shared by every household.
        self.assertEqual(order.decision, BatchDispositionDecision.DISCARD_AND_RECOMPUTE)
        self.assertEqual(order.rule_code, RULE_CLEAN_SWITCH_RECOMPUTE)
        self.assertTrue(order.generation_switched)
        self.assertTrue(order.recompute_performed)
        self.assertEqual(order.recompute_attempts, 1)
        self.assertEqual(order.batch_generation, "gen_v3")
        self.assertEqual(order.batch_cache_epoch, 1)
        self.assertEqual(order.active_generation, "gen_v4")
        self.assertEqual(order.current_cache_epoch, 2)
        self.assertEqual(order.household_count, 4)
        self.assertFalse(order.idempotent_replay)
        self.assertEqual(order.telemetry_events_recorded, 4)
        # The order carries the system's written adjudication basis (依据).
        self.assertIn("系统裁定", order.basis)
        self.assertIn("整批作废按四代重算", order.basis)

        # Per-household 去向 / 结果 / 依据.
        by_user = {item.user_id: item for item in order.items}
        self.assertEqual(set(by_user), set(users))
        for uid in users:
            item = by_user[uid]
            self.assertEqual(item.destination, HouseholdDestination.RECOMPUTED_ACTIVE_DELIVERED)
            self.assertEqual(item.outcome.value, "voided_and_replaced")
            self.assertEqual(item.served_generation, "gen_v4")
            self.assertEqual(item.served_cache_epoch, 2)
            self.assertEqual(item.voided_generation, "gen_v3")
            self.assertEqual(item.voided_digest, gen3_digests[uid])
            self.assertTrue(item.bundle_digest)
            self.assertEqual(item.bundle["target_generation"], "gen_v4")
            self.assertEqual(item.bundle["bundle_digest"], item.bundle_digest)
            self.assertEqual(item.basis_code, RULE_CLEAN_SWITCH_RECOMPUTE)
            self.assertIn("batch_rule=", item.basis_detail)
            self.assertTrue(item.basis_detail)
            self.assertTrue(item.telemetry_recorded)
            self.assertTrue(item.cache_key.startswith("prof:"))

        # Hard invariant: no old-generation result remains active in the new cache pool;
        # the recomputed gen4 bundles were committed under epoch 2 and are warm.
        active_pool = self._active_cache_generations()
        self.assertEqual(active_pool, [{"generation_id": "gen_v4", "cache_epoch": 2, "count": 4}])
        for uid in users[:2]:
            hit = self.runtime.cache_invalidator.lookup_cached_bundle(uid, self.ref + 26)
            self.assertTrue(hit.hit)
            self.assertEqual(hit.payload["target_generation"], "gen_v4")

        # Order persisted and reconstructable.
        stored = self.runtime.batch_disposition.get_order("m8-clean-recompute-1")
        self.assertIsNotNone(stored)
        self.assertEqual([i.user_id for i in stored.items], list(users))
        self.assertEqual(stored.decision, order.decision)

    def test_trap61_release_burst_adjudicates_return_and_isolate(self) -> None:
        """TRAP-61b: batch spans two consecutive releases (连发) -> return gen3 + quarantine."""
        users = ("u_1001", "u_1003")
        gen3 = gen3_batch(self.runtime, users)
        gen3_digests = {b.user_id: b.bundle_digest for b in gen3.bundles}

        publish_gen4(self.runtime, ts=self.ref + 20, expected_lock=1)
        publish_gen5(self.runtime, ts=self.ref + 30, expected_lock=2)
        self.assertEqual(self.runtime.cache_invalidator.get_epoch_state().cache_epoch, 3)

        order = self.runtime.batch_disposition.dispose_batch(
            BatchDispositionRequest(
                batch_id="m8-burst-isolate-1",
                user_ids=users,
                now_ts=self.ref + 40,
                cohort_hints=COHORT_HINTS,
                computed_batch=gen3,
                batch_started_at=self.ref,  # service counts both generation_switch logs
            )
        )

        self.assertEqual(order.decision, BatchDispositionDecision.RETURN_AND_ISOLATE)
        self.assertEqual(order.rule_code, RULE_RELEASE_BURST_ISOLATE)
        self.assertFalse(order.recompute_performed)
        self.assertEqual(order.signals["switches_during_batch"], 2)
        self.assertTrue(order.signals["release_burst"] is False or order.signals["release_burst"] is None)
        self.assertIn("连发", order.basis)

        for item in order.items:
            self.assertEqual(item.destination, HouseholdDestination.LEGACY_RETURNED_QUARANTINED)
            self.assertEqual(item.outcome.value, "delivered_stale_legacy")
            self.assertEqual(item.served_generation, "gen_v3")
            self.assertEqual(item.served_cache_epoch, 1)
            self.assertTrue(item.quarantined)
            self.assertTrue(item.quarantine_ref.startswith("quarantine:m8-burst-isolate-1:"))
            self.assertEqual(item.bundle["target_generation"], "gen_v3")
            self.assertEqual(item.bundle_digest, gen3_digests[item.user_id])
            self.assertEqual(item.basis_code, RULE_RELEASE_BURST_ISOLATE)
            self.assertFalse(item.cache_key)  # old result never committed to active cache

        # Quarantine zone holds exactly the two old bundles, separate from profile_cache_entries.
        self.assertEqual(self.runtime.batch_disposition.count_quarantined("m8-burst-isolate-1"), 2)
        quar_rows = self.runtime.store.query_all(
            "SELECT user_id, generation_id, cache_epoch, bundle_digest FROM batch_quarantined_bundles "
            "WHERE batch_id = ? ORDER BY user_id",
            ("m8-burst-isolate-1",),
        )
        self.assertEqual([r["user_id"] for r in quar_rows], ["u_1001", "u_1003"])
        self.assertTrue(all(r["generation_id"] == "gen_v3" and int(r["cache_epoch"]) == 1 for r in quar_rows))

        # New gen_v5 pool is unpolluted: no active non-gen_v5 entries, and a normal
        # post-burst assembly reads/produces gen_v5 (the isolated batch never wrote cache).
        active_pool = self._active_cache_generations()
        self.assertEqual(active_pool, [])  # nothing committed by the isolate branch yet
        fresh = self.runtime.bundle_merger.assemble_single(
            UserBundleRequest(user_id="u_1001", now_ts=self.ref + 45, cohort_hint="tech_creators")
        )
        self.assertEqual(fresh.target_generation, "gen_v5")
        self.assertFalse(fresh.diagnostics.cache_hit)
        active_pool_after = self._active_cache_generations()
        self.assertEqual(active_pool_after, [{"generation_id": "gen_v5", "cache_epoch": 3, "count": 1}])

    def test_trap61_same_batch_id_retry_replays_without_duplicate_telemetry(self) -> None:
        """TRAP-61c: retry with the same batch number returns the order and records telemetry once."""
        users = ("u_1001", "u_1002")
        gen3 = gen3_batch(self.runtime, users)
        publish_gen4(self.runtime)
        request = BatchDispositionRequest(
            batch_id="m8-idempotent-retry-1",
            user_ids=users,
            now_ts=self.ref + 25,
            cohort_hints=COHORT_HINTS,
            computed_batch=gen3,
            batch_started_at=self.ref,
        )

        first = self.runtime.batch_disposition.dispose_batch(request)
        self.assertFalse(first.idempotent_replay)
        self.assertEqual(first.telemetry_events_recorded, 2)
        ledger_after_first = self.runtime.batch_disposition.count_telemetry_ledger("m8-idempotent-retry-1")
        degrade_after_first = self.runtime.store.query_one(
            "SELECT COUNT(*) AS c FROM degrade_events WHERE reason_code LIKE ?",
            ("%m8-idempotent-retry-1%",),
        )["c"]
        self.assertEqual(ledger_after_first, 2)
        self.assertEqual(int(degrade_after_first), 2)

        second = self.runtime.batch_disposition.dispose_batch(request)
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(second.decision, first.decision)
        self.assertEqual([i.user_id for i in second.items], [i.user_id for i in first.items])
        self.assertEqual(
            [i.bundle_digest for i in second.items], [i.bundle_digest for i in first.items]
        )

        third = self.runtime.batch_disposition.dispose_batch(
            BatchDispositionRequest(
                batch_id="m8-idempotent-retry-1",
                user_ids=("u_1001",),  # even a different requested household set replays the batch
                now_ts=self.ref + 99,
            )
        )
        self.assertTrue(third.idempotent_replay)
        self.assertEqual(third.household_count, 2)

        # Telemetry counters unchanged after all retries; the standalone ledger guard is idempotent too.
        self.assertEqual(self.runtime.batch_disposition.count_telemetry_ledger("m8-idempotent-retry-1"), 2)
        degrade_after_retry = self.runtime.store.query_one(
            "SELECT COUNT(*) AS c FROM degrade_events WHERE reason_code LIKE ?",
            ("%m8-idempotent-retry-1%",),
        )["c"]
        self.assertEqual(int(degrade_after_retry), 2)
        self.assertEqual(self.runtime.batch_disposition.record_batch_telemetry(first), 0)

    def test_no_drift_managed_batch_commits_current_with_shared_algebra(self) -> None:
        """A batch disposed without a precomputed response is assembled and committed on the live gen."""
        order = self.runtime.batch_disposition.dispose_batch(
            BatchDispositionRequest(
                batch_id="m8-current-commit-1",
                user_ids=("u_1001", "u_1002", "u_1004"),
                now_ts=self.ref,
                cohort_hints=COHORT_HINTS,
                source="unit_test",
            )
        )
        self.assertEqual(order.decision, BatchDispositionDecision.COMMIT_CURRENT)
        self.assertEqual(order.rule_code, RULE_NO_DRIFT_COMMIT)
        self.assertFalse(order.generation_switched)
        self.assertEqual(order.batch_generation, "gen_v3")
        self.assertEqual(order.batch_cache_epoch, 1)
        self.assertEqual(order.active_generation, "gen_v3")
        self.assertEqual(order.current_cache_epoch, 1)
        # All households share the exact same generation and cache algebra.
        self.assertTrue(all(i.served_generation == "gen_v3" for i in order.items))
        self.assertTrue(all(i.served_cache_epoch == 1 for i in order.items))
        self.assertTrue(
            all(i.destination == HouseholdDestination.ACTIVE_CACHE_DELIVERED for i in order.items)
        )
        self.assertEqual(self._active_cache_generations(), [{"generation_id": "gen_v3", "cache_epoch": 1, "count": 3}])
        hit = self.runtime.cache_invalidator.lookup_cached_bundle("u_1004", self.ref + 10)
        self.assertTrue(hit.hit)

    def test_explicit_isolate_hint_routes_clean_switch_to_quarantine(self) -> None:
        users = ("u_1002",)
        gen3 = gen3_batch(self.runtime, users)
        publish_gen4(self.runtime)
        order = self.runtime.batch_disposition.dispose_batch(
            BatchDispositionRequest(
                batch_id="m8-hint-isolate-1",
                user_ids=users,
                now_ts=self.ref + 25,
                cohort_hints=COHORT_HINTS,
                computed_batch=gen3,
                batch_started_at=self.ref,
                decision_hint="return_and_isolate",
            )
        )
        self.assertEqual(order.decision, BatchDispositionDecision.RETURN_AND_ISOLATE)
        self.assertEqual(order.rule_code, RULE_EXPLICIT_RETURN_ISOLATE)
        self.assertEqual(order.items[0].destination, HouseholdDestination.LEGACY_RETURNED_QUARANTINED)
        self.assertEqual(self.runtime.batch_disposition.count_quarantined("m8-hint-isolate-1"), 1)

    def test_guarded_cache_commit_refuses_stale_generation_payload(self) -> None:
        """The M3 commit guard itself rejects an old-gen payload targeting the new pool."""
        publish_gen4(self.runtime)
        with self.assertRaises(CacheEpochMismatchError):
            self.runtime.cache_invalidator.commit_bundle_if_epoch_current(
                user_id="u_1001",
                bundle_payload={"user_id": "u_1001", "target_generation": "gen_v3",
                                 "generation_checksum": "stale-checksum"},
                now_ts=self.ref + 25,
            )
        self.assertEqual(self._active_cache_generations(), [])

    def test_concurrent_distinct_batches_all_issue_orders_and_dedup_telemetry(self) -> None:
        """Threaded first-dispositions for distinct batch numbers persist every order safely."""
        results: list[BatchDispositionOrder] = []
        errors: list[BaseException] = []
        barrier = threading.Barrier(6)

        def worker(index: int) -> None:
            try:
                barrier.wait(timeout=10)
                order = self.runtime.batch_disposition.dispose_batch(
                    BatchDispositionRequest(
                        batch_id=f"m8-thread-{index}",
                        user_ids=("u_1001", "u_1002"),
                        now_ts=self.ref + index,
                        cohort_hints=COHORT_HINTS,
                    )
                )
                results.append(order)
            except BaseException as exc:  # pragma: no cover - reported via assertion below
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 6)
        orders = self.runtime.batch_disposition.list_orders(limit=50)
        self.assertEqual(len(orders), 6)
        ledger_total = self.runtime.store.query_one(
            "SELECT COUNT(*) AS c FROM batch_telemetry_ledger"
        )["c"]
        self.assertEqual(int(ledger_total), 12)  # 6 batches * 2 households


class TestBatchDispositionHTTP(unittest.TestCase):
    """HTTP JSON entry point for batch disposition and order fetch."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "m8_http.sqlite3"
        self.root = ROOT
        self.server = create_profile_server(
            host="127.0.0.1",
            port=0,
            db_path=self.db_path,
            config_path=self.root / "configs" / "profile_tiers.json",
            sample_dir=self.root / "sample_data",
            bootstrap_degraded=False,
        )
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)
        self._tmp.cleanup()

    def test_routes_catalog_lists_batch_disposition(self) -> None:
        code, routes = http_json(f"{self.base}/routes")
        self.assertEqual(code, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/batches/dispose", paths)
        self.assertIn("/api/batches/{batch_id}", paths)

    def test_http_managed_dispose_and_order_fetch(self) -> None:
        code, order = http_json(
            f"{self.base}/api/batches/dispose",
            method="POST",
            payload={
                "batch_id": "http-bd-current-1",
                "user_ids": ["u_1001", "u_1002"],
                "now_ts": REF_NOW,
                "cohort_hints": {"u_1001": "tech_creators", "u_1002": "indie_gaming"},
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(order["decision"], "commit_current")
        self.assertEqual(order["batch_generation"], "gen_v3")
        self.assertEqual(len(order["households"]), 2)
        for line in order["households"]:
            self.assertIn("destination", line)
            self.assertIn("bundle", line)
            self.assertIn("basis_code", line)
            self.assertEqual(line["destination"], "active_cache_delivered")
            self.assertEqual(line["served_generation"], "gen_v3")

        fetch_code, fetched = http_json(f"{self.base}/api/batches/http-bd-current-1")
        self.assertEqual(fetch_code, 200)
        self.assertEqual(fetched["order_no"], order["order_no"])

        missing_code, missing = http_json(f"{self.base}/api/batches/does-not-exist")
        self.assertEqual(missing_code, 404)
        self.assertEqual(missing["code"], "batch_disposition_not_found")

    def test_http_race_computed_batch_passthrough_recompute_and_retry(self) -> None:
        # First assemble a genuine gen_v3 batch through the existing assembly entry.
        code, gen3_batch = http_json(
            f"{self.base}/api/profile/assemble",
            method="POST",
            payload={
                "user_ids": ["u_1001", "u_1002"],
                "now_ts": REF_NOW,
                "cohort_hints": {"u_1001": "tech_creators", "u_1002": "indie_gaming"},
            },
        )
        self.assertEqual(code, 200)
        self.assertEqual(gen3_batch["active_generation"], "gen_v3")
        old_digests = {b["user_id"]: b["bundle_digest"] for b in gen3_batch["bundles"]}

        # Publish gen_v4 through the API (optimistic lock 1 -> 2, epoch 1 -> 2).
        code, pub = http_json(
            f"{self.base}/api/generations/publish",
            method="POST",
            payload={
                "generation_id": "gen_v4",
                "version_rank": 4,
                "vector_dim": 8,
                "schema_fingerprint": "v4_m8_http_test",
                "expected_lock_version": 1,
                "source_gen": "gen_v3",
                "matrix": identity_matrix(8),
                "published_at": REF_NOW + 20,
            },
        )
        self.assertEqual(code, 200, pub)
        self.assertEqual(pub["publish"]["active_generation"], "gen_v4")

        # Hand the finished gen3 batch to the disposition entry: system recomputes on gen4.
        payload = {
            "batch_id": "http-race-recompute-1",
            "now_ts": REF_NOW + 25,
            "batch_started_at": REF_NOW,
            "cohort_hints": {"u_1001": "tech_creators", "u_1002": "indie_gaming"},
            "computed_batch": gen3_batch,
        }
        code, order = http_json(f"{self.base}/api/batches/dispose", method="POST", payload=payload)
        self.assertEqual(code, 200, order)
        self.assertEqual(order["decision"], "discard_and_recompute")
        self.assertTrue(order["recompute_performed"])
        for line in order["households"]:
            self.assertEqual(line["served_generation"], "gen_v4")
            self.assertEqual(line["voided_generation"], "gen_v3")
            self.assertEqual(line["voided_digest"], old_digests[line["user_id"]])
            self.assertEqual(line["bundle"]["target_generation"], "gen_v4")

        # Same batch number retry replays the order.
        code, replay = http_json(f"{self.base}/api/batches/dispose", method="POST", payload=payload)
        self.assertEqual(code, 200)
        self.assertTrue(replay["idempotent_replay"])
        self.assertEqual(replay["telemetry_events_recorded"], 2)
        self.assertEqual(
            [h["bundle_digest"] for h in replay["households"]],
            [h["bundle_digest"] for h in order["households"]],
        )


class TestBatchDispositionCLI(unittest.TestCase):
    """CLI scenario command delivers the full two-branch disposition report as JSON."""

    def test_cli_batch_disposition_scenario(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["batch-disposition"])
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["scenario"], "batch_disposition_race")
        decisions = {o["batch_id"]: o["decision"] for o in report["disposition_orders"]}
        self.assertEqual(
            decisions["BATCH-RACE-0001"], "discard_and_recompute"
        )
        self.assertEqual(
            decisions["BATCH-RACE-0002"], "return_and_isolate"
        )
        self.assertTrue(report["retry_same_batch_id"]["idempotent_replay"])
        self.assertEqual(report["quarantine"]["BATCH-RACE-0002"], 2)
        self.assertEqual(report["active_non_gen5_entries"], 0)
        self.assertEqual(report["telemetry_dedup"]["BATCH-RACE-0001"]["ledger_markers"], 4)


if __name__ == "__main__":
    unittest.main()
