"""Unit tests for M2 generation_compat_map covering optimistic lock concurrency (TRAP-26)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from user_profile_fallback.core.profile_db import (
    ProfileFallbackError,
    ProfileSQLiteStore,
    StaleGenerationConflictError,
)
from user_profile_fallback.generation_compat_map.contracts import GenerationPublishRequest
from user_profile_fallback.generation_compat_map.service import GenerationCompatMapService


def _identity_matrix(dim: int) -> tuple[tuple[float, ...], ...]:
    return tuple(tuple(1.0 if r == c else 0.0 for c in range(dim)) for r in range(dim))


class TestGenerationCompatMap(unittest.TestCase):
    """Tests for M2 multi-hop feature projection, tag aliasing, and optimistic locking."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "m2.sqlite3"
        self.store = ProfileSQLiteStore(self.db_path)
        self.service = GenerationCompatMapService(self.store)
        self.fixture = Path(__file__).resolve().parents[1] / "sample_data" / "generation_upgrade_fixture.json"
        self.service.bootstrap_from_fixture(self.fixture, now_ts=1733300000)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_bootstrap_initializes_active_generation_and_edges(self) -> None:
        """Bootstrap persists gen_v1..gen_v3, sets gen_v3 active at lock_version=1."""
        active = self.service.get_active_state()
        self.assertEqual(active.active_generation, "gen_v3")
        self.assertEqual(active.lock_version, 1)
        self.assertTrue(len(active.active_checksum) == 16)
        self.assertEqual(len(self.service.list_edges()), 2)

    def test_multi_hop_projection_from_gen_v1_to_gen_v3(self) -> None:
        """Legacy 6D gen_v1 shard projects across gen_v1->gen_v2->gen_v3 into 8D space with remapped tags."""
        res = self.service.project_to_active(
            source_gen="gen_v1",
            embedding=(0.13, 0.44, 0.41, 0.35, 0.22, 0.15),
            tags={"legacy_roguelike": 0.5, "pixel_gfx": 0.3, "chiptune": 0.2},
        )
        self.assertTrue(res.projected)
        self.assertEqual(res.hop_path, ("gen_v1", "gen_v2", "gen_v3"))
        self.assertEqual(len(res.embedding), 8)
        self.assertIn("roguelike_design", res.tags)
        self.assertIn("pixel_art", res.tags)
        self.assertIn("game_audio", res.tags)
        self.assertAlmostEqual(sum(res.tags.values()), 1.0, places=6)

    def test_same_generation_passthrough_skips_matrix_projection(self) -> None:
        """A shard already on active gen_v3 keeps identical vector coordinates and normalizes tags."""
        vec = (0.45, 0.38, 0.31, 0.24, 0.19, 0.15, 0.10, 0.06)
        res = self.service.project_to_active(
            source_gen="gen_v3",
            embedding=vec,
            tags={"systems_engineering": 2.0, "ml_infra": 2.0},
        )
        self.assertFalse(res.projected)
        self.assertEqual(res.hop_path, ("gen_v3",))
        self.assertEqual(res.embedding, vec)
        self.assertAlmostEqual(res.tags["systems_engineering"], 0.5, places=6)

    def test_trap26_optimistic_lock_rejects_stale_generation_write(self) -> None:
        """TRAP-26: Publishing with an outdated expected_lock_version raises StaleGenerationConflictError."""
        initial = self.service.get_active_state()
        self.assertEqual(initial.lock_version, 1)

        # First writer succeeds and advances lock_version from 1 -> 2
        pub1 = self.service.publish_generation(
            GenerationPublishRequest(
                generation_id="gen_v4",
                version_rank=4,
                vector_dim=8,
                schema_fingerprint="v4_8d_prod",
                expected_lock_version=1,
                source_gen="gen_v3",
                matrix=_identity_matrix(8),
                tag_aliases={"dev_tooling": "developer_platforms"},
                published_at=1733300100,
            )
        )
        self.assertEqual(pub1.lock_version, 2)
        self.assertEqual(pub1.active_generation, "gen_v4")

        # Second concurrent writer holding stale expected_lock_version=1 MUST be rejected
        with self.assertRaises(StaleGenerationConflictError):
            self.service.publish_generation(
                GenerationPublishRequest(
                    generation_id="gen_v5_stale_race",
                    version_rank=5,
                    vector_dim=8,
                    schema_fingerprint="v5_stale",
                    expected_lock_version=1,
                    published_at=1733300105,
                )
            )
        self.assertEqual(self.service.get_active_state().active_generation, "gen_v4")

    def test_rejects_non_monotonic_version_rank(self) -> None:
        """Publishing a generation whose version_rank <= active rank is rejected as stale."""
        with self.assertRaises(StaleGenerationConflictError):
            self.service.publish_generation(
                GenerationPublishRequest(
                    generation_id="gen_v2_rollback",
                    version_rank=2,
                    vector_dim=8,
                    schema_fingerprint="v2_old",
                    expected_lock_version=1,
                )
            )

    def test_rejects_mismatched_projection_matrix_dimensions(self) -> None:
        """Publishing an edge with wrong matrix dimensions fails cleanly without mutating active state."""
        bad_matrix = ((1.0, 0.0), (0.0, 1.0))
        with self.assertRaises(ProfileFallbackError):
            self.service.publish_generation(
                GenerationPublishRequest(
                    generation_id="gen_v4_bad_mat",
                    version_rank=4,
                    vector_dim=8,
                    schema_fingerprint="v4_bad",
                    expected_lock_version=1,
                    source_gen="gen_v3",
                    matrix=bad_matrix,
                )
            )
        self.assertEqual(self.service.get_active_state().active_generation, "gen_v3")


if __name__ == "__main__":
    unittest.main()
