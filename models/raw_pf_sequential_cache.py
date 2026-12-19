"""Native-resolution PF cache helpers for causal stratigraphic decoding.

The earlier global curve banks resampled a complete well to a fixed number of
points.  That is appropriate for a whole-curve ranker, but not for an
observer whose evidence is evaluated at the native MD sampling.  This module
keeps each PF segment at its original sample positions.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor


RAW_PF_SEQUENTIAL_CACHE_FORMAT = "raw_pf_sequential_cache_v1"


def select_segment_particle_indices(
    paths: Tensor,
    scores: Tensor,
    retain_count: int,
) -> Tensor:
    """Keep strong PF hypotheses plus endpoint-diverse alternatives.

    ``retain_count <= 0`` preserves the complete particle cloud.  Selection
    is local to a segment and uses no ground-truth TVT.
    """
    if paths.ndim != 2 or scores.shape != (paths.shape[0],):
        raise ValueError("paths and scores must have shapes [particles, length] and [particles]")
    available = paths.shape[0]
    if retain_count <= 0 or retain_count >= available:
        return torch.arange(available, dtype=torch.long)
    wanted = max(1, int(retain_count))
    quality_count = min(max(wanted // 2, 1), available)
    quality = torch.topk(scores, k=quality_count, largest=True).indices
    endpoint_order = torch.argsort(paths[:, -1])
    positions = torch.linspace(0, available - 1, wanted, dtype=torch.float32).round().long()
    endpoint = torch.unique_consecutive(endpoint_order[positions])
    # Keep the high-quality set first. ``torch.unique`` reorders values and
    # could otherwise truncate the best PF particle during the final slice.
    endpoint = endpoint[~torch.isin(endpoint, quality)]
    merged = torch.cat([quality, endpoint])
    if merged.numel() < wanted:
        score_order = torch.argsort(scores, descending=True)
        unseen = score_order[~torch.isin(score_order, merged)]
        merged = torch.cat([merged, unseen[: wanted - merged.numel()]])
    return merged[:wanted]


def build_raw_pf_sequential_payload(
    *,
    well_id: str,
    md: Tensor,
    horizontal_gr: Tensor,
    input_tvt: Tensor,
    visible_mask: Tensor,
    true_tvt: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    segment_starts: Tensor,
    segment_context_starts: Tensor,
    segment_ends: Tensor,
    segment_paths: tuple[Tensor, ...],
    segment_scores: tuple[Tensor, ...],
    segment_parents: tuple[Tensor, ...],
    retain_particles: int = 0,
) -> dict[str, Any]:
    """Create a CPU payload without changing any MD or TVT sampling grid."""
    n = md.numel()
    if any(value.ndim != 1 or value.numel() != n for value in (horizontal_gr, input_tvt, visible_mask, true_tvt)):
        raise ValueError("raw well arrays must be one-dimensional and share the MD length")
    count = len(segment_paths)
    if not (count == len(segment_scores) == len(segment_parents) == segment_starts.numel() == segment_ends.numel()):
        raise ValueError("PF segment histories and bounds are inconsistent")

    segments: list[dict[str, Tensor]] = []
    for index, (paths, scores, parents) in enumerate(zip(segment_paths, segment_scores, segment_parents)):
        start = int(segment_starts[index])
        end = int(segment_ends[index])
        expected_length = end - start
        if paths.ndim != 2 or paths.shape[1] != expected_length:
            raise ValueError(f"segment {index} does not align with native MD indices")
        selected = select_segment_particle_indices(paths, scores, retain_particles)
        segments.append(
            {
                "start_index": torch.tensor(start, dtype=torch.int64),
                "context_start_index": torch.tensor(int(segment_context_starts[index]), dtype=torch.int64),
                "end_index": torch.tensor(end, dtype=torch.int64),
                "particle_tvt": paths[selected].to(dtype=torch.float16).contiguous(),
                "particle_score": scores[selected].float().contiguous(),
                "source_particle_index": selected.to(dtype=torch.int32).contiguous(),
                "parent_index": parents[selected].to(dtype=torch.int32).contiguous(),
            }
        )
    step = torch.diff(md.float())
    return {
        "format": RAW_PF_SEQUENTIAL_CACHE_FORMAT,
        "well_id": str(well_id),
        "raw": {
            "md": md.float().contiguous(),
            "horizontal_gr": horizontal_gr.float().contiguous(),
            "input_tvt": input_tvt.float().contiguous(),
            "visible_mask": visible_mask.bool().contiguous(),
            "true_tvt": true_tvt.float().contiguous(),
            "typewell_tvt": typewell_tvt.float().contiguous(),
            "typewell_gr": typewell_gr.float().contiguous(),
        },
        "segments": segments,
        "metadata": {
            "native_points": int(n),
            "median_md_step_ft": float(torch.median(step)),
            "minimum_md_step_ft": float(step.min()),
            "maximum_md_step_ft": float(step.max()),
            "retained_particles_per_segment": int(retain_particles),
        },
    }


__all__ = [
    "RAW_PF_SEQUENTIAL_CACHE_FORMAT",
    "build_raw_pf_sequential_payload",
    "select_segment_particle_indices",
]
