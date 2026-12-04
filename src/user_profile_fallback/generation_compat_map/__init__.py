"""M2: Multi-generation embedding/tag mapping table with optimistic concurrency lock."""

from user_profile_fallback.generation_compat_map.contracts import (
    ActiveGenerationState,
    CompatProjectionResult,
    GenerationPublishRequest,
    GenerationPublishResult,
    GenerationSpec,
    ProjectionEdge,
)
from user_profile_fallback.generation_compat_map.service import GenerationCompatMapService

__all__ = [
    "ActiveGenerationState",
    "CompatProjectionResult",
    "GenerationCompatMapService",
    "GenerationPublishRequest",
    "GenerationPublishResult",
    "GenerationSpec",
    "ProjectionEdge",
]
