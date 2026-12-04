"""Data contracts for M1 profile_shard_loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ShardKind(str, Enum):
    """Profile shard temporal horizon."""

    LONG_TERM = "long_term"
    SHORT_TERM = "short_term"


@dataclass(frozen=True)
class ProfileShardRecord:
    """Single user profile shard carrying an embedding, tag weights, and TTL window."""

    shard_id: str
    user_id: str
    cohort_id: str
    shard_kind: ShardKind
    generation_id: str
    issued_at: int
    expires_at: int
    embedding: tuple[float, ...]
    tags: dict[str, float] = field(default_factory=dict)

    @property
    def ttl_duration_sec(self) -> int:
        return self.expires_at - self.issued_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "user_id": self.user_id,
            "cohort_id": self.cohort_id,
            "shard_kind": self.shard_kind.value,
            "generation_id": self.generation_id,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "embedding": list(self.embedding),
            "tags": dict(self.tags),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ProfileShardRecord":
        kind_raw = raw["shard_kind"]
        kind = kind_raw if isinstance(kind_raw, ShardKind) else ShardKind(str(kind_raw))
        embedding = tuple(float(v) for v in raw.get("embedding", ()))
        tags = {str(k): float(v) for k, v in (raw.get("tags") or {}).items()}
        return cls(
            shard_id=str(raw["shard_id"]),
            user_id=str(raw["user_id"]),
            cohort_id=str(raw.get("cohort_id", "unknown_cohort")),
            shard_kind=kind,
            generation_id=str(raw["generation_id"]),
            issued_at=int(raw["issued_at"]),
            expires_at=int(raw["expires_at"]),
            embedding=embedding,
            tags=tags,
        )


@dataclass(frozen=True)
class ShardQuerySpec:
    """Point-in-time shard lookup parameters."""

    user_id: str
    now_ts: int
    allowed_generations: tuple[str, ...] = ()
    include_expired_audit: bool = True


@dataclass(frozen=True)
class WindowAuditEntry:
    """Validity inspection trace for one candidate shard."""

    shard_id: str
    shard_kind: ShardKind
    generation_id: str
    issued_at: int
    expires_at: int
    accepted: bool
    reason: str
    remaining_ttl_sec: int
    freshness_weight: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "shard_kind": self.shard_kind.value,
            "generation_id": self.generation_id,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "accepted": self.accepted,
            "reason": self.reason,
            "remaining_ttl_sec": self.remaining_ttl_sec,
            "freshness_weight": round(self.freshness_weight, 6),
        }


@dataclass(frozen=True)
class ShardLoadOutcome:
    """Resolved long-term and short-term shards for a user at query time."""

    user_id: str
    now_ts: int
    long_term: ProfileShardRecord | None
    short_term: ProfileShardRecord | None
    long_term_freshness: float
    short_term_freshness: float
    expired_count: int
    not_yet_active_count: int
    audits: tuple[WindowAuditEntry, ...] = ()

    @property
    def active_shard_count(self) -> int:
        return int(self.long_term is not None) + int(self.short_term is not None)

    def inferred_cohort(self, default_cohort: str = "unknown_cohort") -> str:
        if self.long_term is not None:
            return self.long_term.cohort_id
        if self.short_term is not None:
            return self.short_term.cohort_id
        return default_cohort


@dataclass(frozen=True)
class ShardBatchRequest:
    """Batch request to resolve active shards for multiple users at a unified timestamp."""

    user_ids: tuple[str, ...]
    now_ts: int
    allowed_generations: tuple[str, ...] = ()
