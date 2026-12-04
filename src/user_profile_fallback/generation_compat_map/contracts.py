"""Data contracts for M2 generation_compat_map."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GenerationSpec:
    """Feature generation schema definition."""

    generation_id: str
    version_rank: int
    vector_dim: int
    status: str
    schema_fingerprint: str
    description: str = ""
    config_checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "version_rank": self.version_rank,
            "vector_dim": self.vector_dim,
            "status": self.status,
            "schema_fingerprint": self.schema_fingerprint,
            "description": self.description,
            "config_checksum": self.config_checksum,
        }


@dataclass(frozen=True)
class ProjectionEdge:
    """Linear embedding projection and tag alias remap edge between two generations."""

    source_gen: str
    target_gen: str
    matrix: tuple[tuple[float, ...], ...]
    tag_aliases: dict[str, str] = field(default_factory=dict)
    edge_checksum: str = ""

    @property
    def input_dim(self) -> int:
        return len(self.matrix[0]) if self.matrix else 0

    @property
    def output_dim(self) -> int:
        return len(self.matrix)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_gen": self.source_gen,
            "target_gen": self.target_gen,
            "matrix": [list(row) for row in self.matrix],
            "tag_aliases": dict(self.tag_aliases),
            "edge_checksum": self.edge_checksum,
        }


@dataclass(frozen=True)
class ActiveGenerationState:
    """Current active generation pointer and optimistic lock version."""

    active_generation: str
    lock_version: int
    active_checksum: str
    updated_at: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_generation": self.active_generation,
            "lock_version": self.lock_version,
            "active_checksum": self.active_checksum,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class GenerationPublishRequest:
    """Optimistically locked request to publish and activate a new feature generation."""

    generation_id: str
    version_rank: int
    vector_dim: int
    schema_fingerprint: str
    expected_lock_version: int
    description: str = ""
    source_gen: str | None = None
    matrix: tuple[tuple[float, ...], ...] = ()
    tag_aliases: dict[str, str] = field(default_factory=dict)
    published_at: int | None = None


@dataclass(frozen=True)
class GenerationPublishResult:
    """Outcome of an optimistic generation publish operation."""

    active_generation: str
    previous_generation: str
    lock_version: int
    active_checksum: str
    edge_registered: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_generation": self.active_generation,
            "previous_generation": self.previous_generation,
            "lock_version": self.lock_version,
            "active_checksum": self.active_checksum,
            "edge_registered": self.edge_registered,
        }


@dataclass(frozen=True)
class CompatProjectionResult:
    """Projected embedding and remapped tags in the target generation space."""

    source_gen: str
    target_gen: str
    hop_path: tuple[str, ...]
    embedding: tuple[float, ...]
    tags: dict[str, float]
    applied_aliases: dict[str, str]
    generation_checksum: str
    projected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_gen": self.source_gen,
            "target_gen": self.target_gen,
            "hop_path": list(self.hop_path),
            "embedding": [round(v, 6) for v in self.embedding],
            "tags": {k: round(v, 6) for k, v in self.tags.items()},
            "applied_aliases": dict(self.applied_aliases),
            "generation_checksum": self.generation_checksum,
            "projected": self.projected,
        }
