"""Unit tests for M1 profile_shard_loader covering half-open TTL windows (TRAP-23)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from user_profile_fallback.core.profile_db import ProfileSQLiteStore, ShardWindowError
from user_profile_fallback.profile_shard_loader.contracts import (
    ProfileShardRecord,
    ShardBatchRequest,
    ShardKind,
    ShardQuerySpec,
)
from user_profile_fallback.profile_shard_loader.service import ProfileShardLoaderService


def _make_shard(
    shard_id: str,
    user_id: str = "u_1001",
    kind: ShardKind = ShardKind.LONG_TERM,
    generation_id: str = "gen_v3",
    issued_at: int = 1000,
    expires_at: int = 2000,
    cohort_id: str = "tech_creators",
) -> ProfileShardRecord:
    return ProfileShardRecord(
        shard_id=shard_id,
        user_id=user_id,
        cohort_id=cohort_id,
        shard_kind=kind,
        generation_id=generation_id,
        issued_at=issued_at,
        expires_at=expires_at,
        embedding=(0.45, 0.35, 0.28, 0.21, 0.16, 0.11, 0.08, 0.05),
        tags={"systems_engineering": 0.6, "ml_infra": 0.4},
    )


class TestProfileShardLoader(unittest.TestCase):
    """Tests for M1 half-open TTL scanning, version precedence, and SQLite persistence."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "m1.sqlite3"
        self.store = ProfileSQLiteStore(self.db_path)
        self.service = ProfileShardLoaderService(self.store)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_trap23_half_open_boundary_excludes_exact_expiry(self) -> None:
        """TRAP-23: [issued_at, expires_at) includes issued_at but rejects now_ts == expires_at."""
        self.service.upsert_shards([_make_shard("sh_bound", issued_at=1000, expires_at=2000)])

        at_start = self.service.load_user_shards(ShardQuerySpec(user_id="u_1001", now_ts=1000))
        self.assertIsNotNone(at_start.long_term)
        self.assertEqual(at_start.expired_count, 0)
        self.assertAlmostEqual(at_start.long_term_freshness, 1.0, places=6)

        at_last_valid = self.service.load_user_shards(ShardQuerySpec(user_id="u_1001", now_ts=1999))
        self.assertIsNotNone(at_last_valid.long_term)
        self.assertGreater(at_last_valid.long_term_freshness, 0.0)

        at_exact_expiry = self.service.load_user_shards(ShardQuerySpec(user_id="u_1001", now_ts=2000))
        self.assertIsNone(at_exact_expiry.long_term)
        self.assertEqual(at_exact_expiry.expired_count, 1)
        self.assertEqual(at_exact_expiry.audits[0].reason, "expired_half_open_boundary")

    def test_rejects_inverted_or_empty_ttl_window(self) -> None:
        """Upserting a shard with expires_at <= issued_at raises ShardWindowError."""
        with self.assertRaises(ShardWindowError):
            self.service.upsert_shards([_make_shard("sh_zero_len", issued_at=2000, expires_at=2000)])
        with self.assertRaises(ShardWindowError):
            self.service.upsert_shards([_make_shard("sh_inverted", issued_at=2500, expires_at=2000)])

    def test_not_yet_active_shard_is_excluded_before_issued_at(self) -> None:
        """Shards issued in the future relative to now_ts are marked not_yet_active."""
        self.service.upsert_shards([_make_shard("sh_future", issued_at=5000, expires_at=6000)])
        outcome = self.service.load_user_shards(ShardQuerySpec(user_id="u_1001", now_ts=4999))
        self.assertIsNone(outcome.long_term)
        self.assertEqual(outcome.not_yet_active_count, 1)
        self.assertEqual(outcome.audits[0].reason, "not_yet_active")

    def test_multi_version_selection_prefers_higher_generation_and_newer_issue(self) -> None:
        """Among active shards of the same kind, highest generation_id and latest issued_at win."""
        self.service.upsert_shards(
            [
                _make_shard("sh_v1", generation_id="gen_v1", issued_at=1100, expires_at=3000),
                _make_shard("sh_v3_old", generation_id="gen_v3", issued_at=1200, expires_at=3000),
                _make_shard("sh_v3_new", generation_id="gen_v3", issued_at=1500, expires_at=3000),
                _make_shard(
                    "sh_st_v2",
                    kind=ShardKind.SHORT_TERM,
                    generation_id="gen_v2",
                    issued_at=1800,
                    expires_at=2400,
                ),
            ]
        )
        outcome = self.service.load_user_shards(ShardQuerySpec(user_id="u_1001", now_ts=1900))
        self.assertIsNotNone(outcome.long_term)
        self.assertIsNotNone(outcome.short_term)
        self.assertEqual(outcome.long_term.shard_id, "sh_v3_new")
        self.assertEqual(outcome.short_term.shard_id, "sh_st_v2")
        self.assertEqual(self.service.shard_staleness_sec(outcome), 100)

    def test_allowed_generations_filter_masks_disallowed_versions(self) -> None:
        """Specifying allowed_generations restricts selection to permitted generations only."""
        self.service.upsert_shards(
            [
                _make_shard("sh_v1", generation_id="gen_v1", issued_at=1000, expires_at=3000),
                _make_shard("sh_v3", generation_id="gen_v3", issued_at=1200, expires_at=3000),
            ]
        )
        outcome = self.service.load_user_shards(
            ShardQuerySpec(user_id="u_1001", now_ts=1500, allowed_generations=("gen_v1",))
        )
        self.assertIsNotNone(outcome.long_term)
        self.assertEqual(outcome.long_term.shard_id, "sh_v1")

    def test_batch_loader_and_fixture_ingestion(self) -> None:
        """Fixture ingestion loads normal multi-user shards and resolves batch queries."""
        fixture = Path(__file__).resolve().parents[1] / "sample_data" / "community_profile_shards.json"
        loaded = self.service.ingest_fixture_file(fixture)
        self.assertGreaterEqual(loaded, 5)
        batch = self.service.load_batch_shards(
            ShardBatchRequest(user_ids=("u_1001", "u_1002", "u_1003", "u_missing"), now_ts=1733300000)
        )
        self.assertEqual(batch["u_1001"].active_shard_count, 2)
        self.assertEqual(batch["u_1002"].active_shard_count, 2)
        self.assertEqual(batch["u_1003"].active_shard_count, 1)
        self.assertEqual(batch["u_1003"].expired_count, 1)
        self.assertEqual(batch["u_missing"].active_shard_count, 0)


if __name__ == "__main__":
    unittest.main()
