"""End-to-end integration tests for CLI subcommands and ThreadingHTTPServer JSON API."""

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
from user_profile_fallback.cli import main as cli_main


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, dict]:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestEndToEndProfileFallback(unittest.TestCase):
    """End-to-end verification across CLI workflows, HTTP API, and SQLite WAL state propagation."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "e2e.sqlite3"
        self.root = Path(__file__).resolve().parents[1]
        self.server = create_profile_server(
            host="127.0.0.1",
            port=0,
            db_path=self.db_path,
            config_path=self.root / "configs" / "profile_tiers.json",
            sample_dir=self.root / "sample_data",
            bootstrap_degraded=True,
        )
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(timeout=3.0)
        self._tmp.cleanup()

    def test_api_healthz_and_routes_catalog(self) -> None:
        """GET /healthz and /routes return 200 JSON with active generation metadata."""
        code, health = _http_json(f"{self.base_url}/healthz")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_generation"], "gen_v3")

        r_code, routes = _http_json(f"{self.base_url}/routes")
        self.assertEqual(r_code, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/profile/assemble", paths)
        self.assertIn("/api/generations/publish", paths)
        self.assertIn("/api/cache/evict", paths)
        self.assertIn("/api/telemetry", paths)

    def test_api_assemble_publish_evict_and_telemetry_propagation(self) -> None:
        """Publishing gen_v4 via API triggers cache eviction, re-projection, and telemetry updates."""
        code, batch1 = _http_json(
            f"{self.base_url}/api/profile/assemble",
            method="POST",
            payload={
                "user_ids": ["u_1001", "u_1002", "u_edge_ood", "u_edge_collapsed"],
                "now_ts": 1733300000,
                "cohort_hints": {"u_edge_ood": "indie_gaming"},
            },
        )
        self.assertEqual(code, 200)
        tiers = {b["user_id"]: b["degrade_tier"] for b in batch1["bundles"]}
        self.assertEqual(tiers["u_1001"], "LIVE_PERSONA")
        self.assertEqual(tiers["u_1002"], "LIVE_PERSONA")
        self.assertEqual(tiers["u_edge_ood"], "COHORT_PRIOR")
        self.assertEqual(tiers["u_edge_collapsed"], "STATIC_HOTLIST")

        # Warm cache hit before generation switch
        _, warm = _http_json(
            f"{self.base_url}/api/profile/assemble",
            method="POST",
            payload={"user_id": "u_1001", "now_ts": 1733300010},
        )
        self.assertTrue(warm["bundles"][0]["diagnostics"]["cache_hit"])

        # Publish gen_v4 using optimistic lock_version=1 -> evicts warm cache entries
        identity_8 = [[1.0 if r == c else 0.0 for c in range(8)] for r in range(8)]
        p_code, pub = _http_json(
            f"{self.base_url}/api/generations/publish",
            method="POST",
            payload={
                "generation_id": "gen_v4",
                "version_rank": 4,
                "vector_dim": 8,
                "schema_fingerprint": "v4_e2e_test",
                "expected_lock_version": 1,
                "source_gen": "gen_v3",
                "matrix": identity_8,
                "published_at": 1733300020,
            },
        )
        self.assertEqual(p_code, 200)
        self.assertEqual(pub["publish"]["active_generation"], "gen_v4")
        self.assertGreaterEqual(pub["eviction"]["evicted_count"], 4)

        # Stale write with outdated expected_lock_version=1 returns HTTP 409 Conflict
        c_code, conflict = _http_json(
            f"{self.base_url}/api/generations/publish",
            method="POST",
            payload={
                "generation_id": "gen_v5_stale",
                "version_rank": 5,
                "vector_dim": 8,
                "schema_fingerprint": "v5_stale",
                "expected_lock_version": 1,
                "published_at": 1733300025,
            },
        )
        self.assertEqual(c_code, 409)
        self.assertEqual(conflict["code"], "stale_generation_conflict")

        # Post-switch assembly misses old cache and emits gen_v4 bundle
        _, post_asm = _http_json(
            f"{self.base_url}/api/profile/assemble",
            method="POST",
            payload={"user_id": "u_1001", "now_ts": 1733300030},
        )
        self.assertFalse(post_asm["bundles"][0]["diagnostics"]["cache_hit"])
        self.assertEqual(post_asm["bundles"][0]["target_generation"], "gen_v4")

        # Telemetry reflects assemblies, eviction sweeps, and latest gen_v4 checksum
        t_code, telemetry = _http_json(f"{self.base_url}/api/telemetry")
        self.assertEqual(t_code, 200)
        self.assertEqual(telemetry["rollup"]["latest_generation"], "gen_v4")
        self.assertGreaterEqual(telemetry["rollup"]["total_eviction_sweeps"], 1)
        self.assertGreaterEqual(telemetry["rollup"]["total_events"], 6)

    def test_api_manual_cache_evict_endpoint(self) -> None:
        """POST /api/cache/evict clears cached bundles and logs eviction sweep."""
        _http_json(
            f"{self.base_url}/api/profile/assemble",
            method="POST",
            payload={"user_id": "u_1004", "now_ts": 1733300000},
        )
        e_code, evict = _http_json(
            f"{self.base_url}/api/cache/evict",
            method="POST",
            payload={"reason": "ops_flush", "user_ids": ["u_1004"], "bump_epoch": False, "now_ts": 1733300015},
        )
        self.assertEqual(e_code, 200)
        self.assertEqual(evict["evicted_count"], 1)

    def test_cli_demo_subcommand_outputs_valid_json(self) -> None:
        """CLI demo subcommand exits 0 and emits complete upgrade + telemetry JSON."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["scenario"], "demo")
        self.assertTrue(data["warm_cache_hit"]["cache_hit"])
        self.assertEqual(data["post_upgrade_assembly"]["target_generation"], "gen_v4")
        self.assertFalse(data["post_upgrade_assembly"]["cache_hit"])

    def test_cli_degraded_subcommand_verifies_all_traps(self) -> None:
        """CLI degraded subcommand exits 0 and confirms all seven TRAP checks pass."""
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["degraded"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        checks = data["trap_checks"]
        self.assertEqual(checks["trap_23_boundary_expiry_tier"], "COHORT_PRIOR")
        self.assertTrue(checks["trap_26_stale_write_rejected"])
        self.assertGreater(checks["trap_32_welford_offset_variance"], 0.0)
        self.assertEqual(checks["trap_42_future_samples_excluded"], 2)
        self.assertEqual(checks["trap_44_ood_quarantined_tier"], "COHORT_PRIOR")
        self.assertEqual(checks["trap_44_collapsed_hotlist_tier"], "STATIC_HOTLIST")
        self.assertTrue(checks["trap_53_digest_equal"])
        self.assertGreaterEqual(checks["trap_54_policy_drift_evicted"], 1)
        self.assertFalse(checks["trap_54_post_drift_cache_hit"])

    def test_cli_stateful_assemble_evict_and_telemetry_subcommands(self) -> None:
        """CLI stateful subcommands share one SQLite WAL database cleanly."""
        cli_db = str(Path(self._tmp.name) / "cli_stateful.sqlite3")
        buf1 = io.StringIO()
        with redirect_stdout(buf1):
            rc1 = cli_main(["--db", cli_db, "assemble", "--users", "u_1001", "u_1002", "--now-ts", "1733300000"])
        self.assertEqual(rc1, 0)
        self.assertEqual(len(json.loads(buf1.getvalue())["bundles"]), 2)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(["--db", cli_db, "evict-cache", "--reason", "cli_test_evict"])
        self.assertEqual(rc2, 0)
        self.assertEqual(json.loads(buf2.getvalue())["evicted_count"], 2)

        buf3 = io.StringIO()
        with redirect_stdout(buf3):
            rc3 = cli_main(["--db", cli_db, "telemetry"])
        self.assertEqual(rc3, 0)
        telem = json.loads(buf3.getvalue())
        self.assertEqual(telem["rollup"]["total_events"], 2)
        self.assertGreaterEqual(telem["rollup"]["total_eviction_sweeps"], 1)


if __name__ == "__main__":
    unittest.main()
