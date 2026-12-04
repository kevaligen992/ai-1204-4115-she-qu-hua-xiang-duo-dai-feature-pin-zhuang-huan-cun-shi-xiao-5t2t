"""M6: Multi-shard persona bundle assembler with masked padding invariance."""

from user_profile_fallback.persona_bundle_merger.contracts import (
    AssembledPersonaBundle,
    BatchAssemblyResponse,
    MergeDiagnostics,
    TagWeightEntry,
    UserBundleRequest,
)
from user_profile_fallback.persona_bundle_merger.service import PersonaBundleMergerService

__all__ = [
    "AssembledPersonaBundle",
    "BatchAssemblyResponse",
    "MergeDiagnostics",
    "PersonaBundleMergerService",
    "TagWeightEntry",
    "UserBundleRequest",
]
