"""Core storage and exception primitives for user_profile_fallback."""

from user_profile_fallback.core.profile_db import (
    CacheEpochMismatchError,
    CorruptedEmbeddingError,
    ProfileFallbackError,
    ProfileSQLiteStore,
    ShardWindowError,
    StaleGenerationConflictError,
    atomic_write_json,
    compute_stable_digest,
    read_json_file,
)

__all__ = [
    "CacheEpochMismatchError",
    "CorruptedEmbeddingError",
    "ProfileFallbackError",
    "ProfileSQLiteStore",
    "ShardWindowError",
    "StaleGenerationConflictError",
    "atomic_write_json",
    "compute_stable_digest",
    "read_json_file",
]
