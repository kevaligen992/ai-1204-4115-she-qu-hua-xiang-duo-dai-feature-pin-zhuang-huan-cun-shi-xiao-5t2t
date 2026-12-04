"""Data contracts for M3 cache_ttl_invalidator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class CacheEpochState:
    """Global cache epoch bound to the active generation and upstream config checksum."""

    cache_epoch: int
    active_generation: str
    config_checksum: str
    updated_at: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_epoch": self.cache_epoch,
            "active_generation": self.active_generation,
            "config_checksum": self.config_checksum,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class CacheEntryMeta:
    """Metadata header attached to a cached assembled persona bundle."""

    cache_key: str
    user_id: str
    generation_id: str
    config_checksum: str
    cache_epoch: int
    issued_at: int
    expires_at: int
    status: str = "active"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cache_key": self.cache_key,
            "user_id": self.user_id,
            "generation_id": self.generation_id,
            "config_checksum": self.config_checksum,
            "cache_epoch": self.cache_epoch,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "status": self.status,
        }


@dataclass(frozen=True)
class InvalidationRule:
    """Criteria governing an explicit or generation-triggered cache eviction sweep."""

    reason: str
    target_generation: str | None = None
    expected_config_checksum: str | None = None
    user_ids: tuple[str, ...] = ()
    bump_epoch: bool = True
    evict_expired_before_ts: int | None = None


@dataclass(frozen=True)
class CacheLookupDecision:
    """Result of validating a cached profile bundle against TTL, epoch, and config hash."""

    hit: bool
    reason: str
    cache_key: str
    entry_meta: CacheEntryMeta | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hit": self.hit,
            "reason": self.reason,
            "cache_key": self.cache_key,
            "entry_meta": self.entry_meta.to_dict() if self.entry_meta else None,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True)
class EvictionBatchReport:
    """Summary of one SQLite WAL cache eviction sweep."""

    evicted_at: int
    previous_epoch: int
    new_epoch: int
    reason: str
    evicted_count: int
    generation_id: str
    config_checksum: str
    evicted_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "evicted_at": self.evicted_at,
            "previous_epoch": self.previous_epoch,
            "new_epoch": self.new_epoch,
            "reason": self.reason,
            "evicted_count": self.evicted_count,
            "generation_id": self.generation_id,
            "config_checksum": self.config_checksum,
            "evicted_keys": list(self.evicted_keys),
        }
