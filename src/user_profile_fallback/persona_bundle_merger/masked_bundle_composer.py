"""Masked dynamic-padding tag composer and L2-normalized dual-horizon vector fusion."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from user_profile_fallback.core.profile_db import compute_stable_digest
from user_profile_fallback.persona_bundle_merger.contracts import TagWeightEntry

PAD_TAG_TOKEN = "<PAD>"


def l2_normalize_vector(vector: Sequence[float]) -> tuple[float, ...]:
    """Return unit-L2 normalized vector, guarding against zero norm."""
    sq_sum = sum(float(v) * float(v) for v in vector)
    norm = math.sqrt(sq_sum)
    if norm <= 1e-12:
        return tuple(0.0 for _ in vector)
    return tuple(float(v) / norm for v in vector)


def fuse_dual_horizon_vectors(
    long_term_vec: Sequence[float],
    short_term_vec: Sequence[float],
    long_term_weight: float = 0.62,
    short_term_weight: float = 0.38,
    long_term_freshness: float = 1.0,
    short_term_freshness: float = 1.0,
) -> tuple[float, ...]:
    """Blend long-term and short-term embeddings weighted by horizon prior and freshness."""
    eff_lt = max(0.0, float(long_term_weight)) * max(0.05, float(long_term_freshness))
    eff_st = max(0.0, float(short_term_weight)) * max(0.05, float(short_term_freshness))
    denom = eff_lt + eff_st
    if denom <= 1e-12:
        w_lt, w_st = 0.5, 0.5
    else:
        w_lt, w_st = eff_lt / denom, eff_st / denom
    dim = min(len(long_term_vec), len(short_term_vec))
    blended = [w_lt * float(long_term_vec[i]) + w_st * float(short_term_vec[i]) for i in range(dim)]
    return l2_normalize_vector(blended)


def merge_dual_horizon_tags(
    long_term_tags: Mapping[str, float],
    short_term_tags: Mapping[str, float],
    long_term_weight: float = 0.62,
    short_term_weight: float = 0.38,
    long_term_freshness: float = 1.0,
    short_term_freshness: float = 1.0,
) -> list[tuple[str, float]]:
    """Combine long-term and short-term tag maps into a deterministic sorted (tag, raw_score) list."""
    eff_lt = max(0.0, float(long_term_weight)) * max(0.05, float(long_term_freshness))
    eff_st = max(0.0, float(short_term_weight)) * max(0.05, float(short_term_freshness))
    merged: dict[str, float] = {}
    for tag, score in long_term_tags.items():
        if math.isfinite(score) and score > 0.0:
            merged[tag] = merged.get(tag, 0.0) + eff_lt * float(score)
    for tag, score in short_term_tags.items():
        if math.isfinite(score) and score > 0.0:
            merged[tag] = merged.get(tag, 0.0) + eff_st * float(score)
    return sorted(merged.items(), key=lambda pair: (-pair[1], pair[0]))


def pad_tag_batch(
    batch_tag_lists: Sequence[Sequence[tuple[str, float]]],
) -> tuple[list[list[str]], list[list[float]], list[list[bool]], int]:
    """Pad variable-length user tag lists to max batch width with explicit boolean attention masks."""
    if not batch_tag_lists:
        return [], [], [], 0
    max_len = max((len(seq) for seq in batch_tag_lists), default=0)
    padded_tags: list[list[str]] = []
    padded_scores: list[list[float]] = []
    masks: list[list[bool]] = []
    for seq in batch_tag_lists:
        tags_row = [tag for tag, _ in seq]
        scores_row = [float(score) for _, score in seq]
        mask_row = [True] * len(seq)
        pad_needed = max_len - len(seq)
        if pad_needed > 0:
            tags_row.extend([PAD_TAG_TOKEN] * pad_needed)
            scores_row.extend([0.0] * pad_needed)
            mask_row.extend([False] * pad_needed)
        padded_tags.append(tags_row)
        padded_scores.append(scores_row)
        masks.append(mask_row)
    return padded_tags, padded_scores, masks, max_len


def masked_normalize_tag_batch(
    batch_tag_lists: Sequence[Sequence[tuple[str, float]]],
    max_tags: int = 6,
) -> tuple[list[tuple[TagWeightEntry, ...]], int, list[int]]:
    """Normalize variable-length tag batches with strict PAD masking (TRAP-53).

    Guarantees batch-vs-single invariance: PAD positions have mask=False and contribute strictly
    zero to softmax/L1 denominators, tag weights, and top-K selection regardless of how wide
    other users in the same batch are.
    """
    padded_tags, padded_scores, masks, padded_width = pad_tag_batch(batch_tag_lists)
    normalized_batch: list[tuple[TagWeightEntry, ...]] = []
    valid_counts: list[int] = []

    for tags_row, scores_row, mask_row in zip(padded_tags, padded_scores, masks):
        valid_pairs: list[tuple[str, float]] = []
        for tag, score, is_valid in zip(tags_row, scores_row, mask_row):
            if not is_valid or tag == PAD_TAG_TOKEN:
                continue
            if math.isfinite(score) and score > 0.0:
                valid_pairs.append((tag, float(score)))
        valid_counts.append(len(valid_pairs))
        valid_pairs.sort(key=lambda pair: (-pair[1], pair[0]))
        capped = valid_pairs[: max(1, int(max_tags))]
        denom = sum(score for _, score in capped)
        if denom <= 0.0:
            normalized_batch.append(())
            continue
        entries = tuple(TagWeightEntry(tag=tag, weight=score / denom) for tag, score in capped)
        normalized_batch.append(entries)

    return normalized_batch, padded_width, valid_counts


def masked_tag_context_adjustment(
    base_embedding: Sequence[float],
    tag_entries: Sequence[TagWeightEntry],
    padded_scores: Sequence[float],
    mask_row: Sequence[bool],
    modulation_strength: float = 0.04,
) -> tuple[float, ...]:
    """Compute a strictly masked tag-entropy modulation over the base embedding (TRAP-53).

    Uses ONLY masked valid slots so batch padding width cannot alter entropy or vector scaling.
    """
    valid_scores = [
        float(score)
        for score, is_valid in zip(padded_scores, mask_row)
        if is_valid and math.isfinite(score) and score > 0.0
    ]
    if not valid_scores or not tag_entries:
        return l2_normalize_vector(base_embedding)
    total = sum(valid_scores)
    if total <= 0.0:
        return l2_normalize_vector(base_embedding)
    probs = [val / total for val in valid_scores]
    entropy = -sum(p * math.log(p) for p in probs if p > 0.0)
    concentration = 1.0 / (1.0 + entropy)
    scale = 1.0 + modulation_strength * (concentration - 0.5)
    adjusted = [float(v) * scale for v in base_embedding]
    return l2_normalize_vector(adjusted)


def compute_bundle_digest(
    user_id: str,
    target_generation: str,
    generation_checksum: str,
    tier_value: str,
    embedding: Sequence[float],
    tags: Sequence[TagWeightEntry],
) -> str:
    """Compute a deterministic digest of the assembled user feature payload."""
    payload = {
        "user_id": user_id,
        "target_generation": target_generation,
        "generation_checksum": generation_checksum,
        "tier": tier_value,
        "embedding": [round(float(v), 7) for v in embedding],
        "tags": [(entry.tag, round(float(entry.weight), 7)) for entry in tags],
    }
    return compute_stable_digest(payload)
