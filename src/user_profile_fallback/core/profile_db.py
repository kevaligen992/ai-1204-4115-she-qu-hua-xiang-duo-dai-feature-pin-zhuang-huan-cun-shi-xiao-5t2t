"""SQLite WAL storage engine, atomic JSON manifest helpers, and domain exceptions."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Iterator


class ProfileFallbackError(Exception):
    """Base domain exception for user profile fallback operations."""


class ShardWindowError(ProfileFallbackError):
    """Raised when a profile shard has an invalid half-open TTL window."""


class StaleGenerationConflictError(ProfileFallbackError):
    """Raised when optimistic lock rejects a stale generation publish."""


class CacheEpochMismatchError(ProfileFallbackError):
    """Raised when a cache read or write violates current generation epoch rules."""


class CorruptedEmbeddingError(ProfileFallbackError):
    """Raised when an embedding contains NaN, Inf, wrong dimension, or OOD values."""


def compute_stable_digest(payload: Any) -> str:
    """Compute a deterministic SHA-256 hex digest for JSON-serializable objects."""
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def read_json_file(path: str | Path) -> Any:
    """Read a UTF-8 JSON file and return parsed Python objects."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Atomically write JSON data via temporary file and os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_manifest_", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS profile_shards (
    shard_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    cohort_id TEXT NOT NULL,
    shard_kind TEXT NOT NULL,
    generation_id TEXT NOT NULL,
    issued_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    embedding_json TEXT NOT NULL,
    tags_json TEXT NOT NULL,
    ingested_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_profile_shards_user_kind
    ON profile_shards (user_id, shard_kind, issued_at DESC);

CREATE TABLE IF NOT EXISTS feature_generations (
    generation_id TEXT PRIMARY KEY,
    version_rank INTEGER NOT NULL UNIQUE,
    vector_dim INTEGER NOT NULL,
    status TEXT NOT NULL,
    schema_fingerprint TEXT NOT NULL,
    description TEXT NOT NULL,
    config_checksum TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS generation_edges (
    source_gen TEXT NOT NULL,
    target_gen TEXT NOT NULL,
    matrix_json TEXT NOT NULL,
    tag_aliases_json TEXT NOT NULL,
    edge_checksum TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (source_gen, target_gen)
);

CREATE TABLE IF NOT EXISTS generation_lock_state (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    active_generation TEXT NOT NULL,
    lock_version INTEGER NOT NULL,
    active_checksum TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS cache_epoch_meta (
    singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    cache_epoch INTEGER NOT NULL,
    active_generation TEXT NOT NULL,
    config_checksum TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS profile_cache_entries (
    cache_key TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    generation_id TEXT NOT NULL,
    config_checksum TEXT NOT NULL,
    cache_epoch INTEGER NOT NULL,
    issued_at INTEGER NOT NULL,
    expires_at INTEGER NOT NULL,
    bundle_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active'
);
CREATE INDEX IF NOT EXISTS idx_cache_entries_user_status
    ON profile_cache_entries (user_id, status, cache_epoch);

CREATE TABLE IF NOT EXISTS cache_eviction_log (
    eviction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    evicted_at INTEGER NOT NULL,
    previous_epoch INTEGER NOT NULL,
    new_epoch INTEGER NOT NULL,
    reason TEXT NOT NULL,
    evicted_count INTEGER NOT NULL,
    generation_id TEXT NOT NULL,
    config_checksum TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vector_cohort_baselines (
    cohort_id TEXT NOT NULL,
    generation_id TEXT NOT NULL,
    cutoff_ts INTEGER NOT NULL,
    sample_count INTEGER NOT NULL,
    mean_json TEXT NOT NULL,
    variance_json TEXT NOT NULL,
    norm_mean REAL NOT NULL,
    norm_std REAL NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (cohort_id, generation_id)
);

CREATE TABLE IF NOT EXISTS degrade_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at INTEGER NOT NULL,
    user_id TEXT NOT NULL,
    cohort_id TEXT NOT NULL,
    degrade_tier TEXT NOT NULL,
    source_generation TEXT NOT NULL,
    target_generation TEXT NOT NULL,
    generation_checksum TEXT NOT NULL,
    cache_hit INTEGER NOT NULL,
    ood_rejected INTEGER NOT NULL,
    staleness_sec INTEGER NOT NULL,
    reason_code TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS generation_audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at INTEGER NOT NULL,
    active_generation TEXT NOT NULL,
    lock_version INTEGER NOT NULL,
    config_checksum TEXT NOT NULL,
    event_source TEXT NOT NULL,
    notes TEXT NOT NULL
);
"""


class ProfileSQLiteStore:
    """Thread-safe SQLite WAL store shared across profile fallback modules."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection configured with WAL mode and Row factory."""
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    @contextlib.contextmanager
    def immediate_transaction(self) -> Iterator[sqlite3.Connection]:
        """Run a BEGIN IMMEDIATE transaction to serialize concurrent SQLite writers."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        """Execute a read-only SQL query and return all fetched rows."""
        conn = self.connect()
        try:
            cursor = conn.execute(sql, params)
            return list(cursor.fetchall())
        finally:
            conn.close()

    def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Row | None:
        """Execute a read-only SQL query and return the first row or None."""
        conn = self.connect()
        try:
            cursor = conn.execute(sql, params)
            return cursor.fetchone()
        finally:
            conn.close()
