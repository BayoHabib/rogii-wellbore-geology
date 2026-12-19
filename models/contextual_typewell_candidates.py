"""Vectorized physical candidate and patch construction for Typewell matching."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ContextualCandidateConfig:
    coarse_top_k: int = 128
    md_offsets_ft: tuple[float, ...] = (
        -200.0, -100.0, -50.0, -25.0, 0.0, 25.0, 50.0, 100.0, 200.0
    )
    rate_bank: tuple[float, ...] = (
        -0.10, -0.075, -0.05, -0.035, -0.025, -0.015,
        0.0,
        0.015, 0.025, 0.035, 0.05, 0.075, 0.10,
    )


def _check_signal_grid(values: Tensor, grid: Tensor, name: str) -> None:
    if values.ndim != 2 or grid.ndim != 2 or values.shape != grid.shape:
        raise ValueError(f"{name} values and grid must share shape [B,N]")
    if values.shape[1] < 2:
        raise ValueError(f"{name} grid requires at least two samples")


def sample_uniform_grid(values: Tensor, grid: Tensor, query: Tensor) -> tuple[Tensor, Tensor]:
    """Linearly sample batched uniformly spaced grids at arbitrary query shapes."""
    _check_signal_grid(values, grid, "sample")
    if query.shape[0] != values.shape[0]:
        raise ValueError("query batch dimension must match values")
    minimum = grid[:, :1]
    maximum = grid[:, -1:]
    scale = (values.shape[1] - 1) / (maximum - minimum).clamp_min(1.0e-8)
    view_shape = (values.shape[0],) + (1,) * (query.ndim - 1)
    position = (query - minimum.reshape(view_shape)) * scale.reshape(view_shape)
    valid = (position >= 0.0) & (position <= float(values.shape[1] - 1))
    clipped = position.clamp(0.0, float(values.shape[1] - 1))
    lower = clipped.floor().long()
    upper = (lower + 1).clamp_max(values.shape[1] - 1)
    fraction = clipped - lower.to(clipped.dtype)
    flat_lower = lower.reshape(values.shape[0], -1)
    flat_upper = upper.reshape(values.shape[0], -1)
    low = torch.gather(values, 1, flat_lower).reshape_as(query)
    high = torch.gather(values, 1, flat_upper).reshape_as(query)
    sampled = low + fraction.to(values.dtype) * (high - low)
    return sampled, valid


def scalar_topk_candidates(
    signal: Tensor,
    typewell_gr: Tensor,
    tvt_grid: Tensor,
    top_k: int,
) -> dict[str, Tensor]:
    """Rank TVT candidates using scalar canonical-GR mismatch."""
    _check_signal_grid(typewell_gr, tvt_grid, "typewell")
    if signal.ndim != 2 or signal.shape[0] != typewell_gr.shape[0]:
        raise ValueError("signal must have shape [B,N_MD]")
    count = min(max(1, int(top_k)), typewell_gr.shape[1])
    cost = (signal[:, :, None].float() - typewell_gr[:, None, :].float()).abs()
    mismatch, indices = torch.topk(cost, k=count, dim=-1, largest=False, sorted=True)
    expanded_tvt = tvt_grid[:, None, :].expand(-1, signal.shape[1], -1)
    expanded_gr = typewell_gr[:, None, :].expand(-1, signal.shape[1], -1)
    return {
        "candidate_index": indices,
        "candidate_tvt": torch.gather(expanded_tvt, 2, indices),
        "candidate_gr": torch.gather(expanded_gr, 2, indices),
        "scalar_mismatch": mismatch,
    }


def horizontal_physical_patches(
    channels: Tensor,
    md_grid: Tensor,
    offsets_ft: Tensor,
) -> tuple[Tensor, Tensor]:
    """Sample horizontal channels at fixed physical offsets around every MD."""
    if channels.ndim != 3:
        raise ValueError("channels must have shape [B,C,N_MD]")
    if md_grid.ndim != 2 or md_grid.shape != (channels.shape[0], channels.shape[2]):
        raise ValueError("md_grid must have shape [B,N_MD]")
    offsets = offsets_ft.to(device=channels.device, dtype=md_grid.dtype)
    query = md_grid[:, :, None] + offsets[None, None, :]
    sampled_channels = []
    valid = None
    for channel in range(channels.shape[1]):
        sampled, channel_valid = sample_uniform_grid(channels[:, channel], md_grid, query)
        sampled_channels.append(sampled)
        valid = channel_valid if valid is None else (valid & channel_valid)
    return torch.stack(sampled_channels, dim=2), valid


def warped_typewell_patches(
    typewell_gr: Tensor,
    tvt_grid: Tensor,
    candidate_tvt: Tensor,
    rate_bank: Tensor,
    offsets_ft: Tensor,
) -> tuple[Tensor, Tensor]:
    """Sample Typewell patches for every `(candidate TVT, local rate)` pair."""
    _check_signal_grid(typewell_gr, tvt_grid, "typewell")
    if candidate_tvt.ndim != 3 or candidate_tvt.shape[0] != typewell_gr.shape[0]:
        raise ValueError("candidate_tvt must have shape [B,N_MD,K]")
    rates = rate_bank.to(device=typewell_gr.device, dtype=candidate_tvt.dtype)
    offsets = offsets_ft.to(device=typewell_gr.device, dtype=candidate_tvt.dtype)
    query = (
        candidate_tvt[:, :, :, None, None]
        + rates[None, None, None, :, None] * offsets[None, None, None, None, :]
    )
    return sample_uniform_grid(typewell_gr, tvt_grid, query)


def selected_rate_typewell_patches(
    typewell_gr: Tensor,
    tvt_grid: Tensor,
    candidate_tvt: Tensor,
    candidate_rate: Tensor,
    offsets_ft: Tensor,
) -> tuple[Tensor, Tensor]:
    """Sample one physically warped patch for each selected candidate."""
    if candidate_rate.shape != candidate_tvt.shape:
        raise ValueError("candidate_rate and candidate_tvt must have identical shapes")
    offsets = offsets_ft.to(device=typewell_gr.device, dtype=candidate_tvt.dtype)
    query = candidate_tvt[..., None] + candidate_rate[..., None] * offsets
    return sample_uniform_grid(typewell_gr, tvt_grid, query)


def selected_multi_rate_typewell_patches(
    typewell_gr: Tensor,
    tvt_grid: Tensor,
    candidate_tvt: Tensor,
    candidate_rates: Tensor,
    offsets_ft: Tensor,
) -> tuple[Tensor, Tensor]:
    """Sample several retained physical rates for each TVT candidate."""
    if candidate_rates.ndim != 4 or candidate_rates.shape[:3] != candidate_tvt.shape:
        raise ValueError("candidate_rates must have shape [B,N,K,R]")
    offsets = offsets_ft.to(device=typewell_gr.device, dtype=candidate_tvt.dtype)
    query = (
        candidate_tvt[..., None, None]
        + candidate_rates[..., None] * offsets[None, None, None, None, :]
    )
    return sample_uniform_grid(typewell_gr, tvt_grid, query)


def physical_positive_mask(
    candidate_tvt: Tensor,
    target_tvt: Tensor,
    tolerance_ft: float,
) -> Tensor:
    if candidate_tvt.ndim != 3 or target_tvt.shape != candidate_tvt.shape[:2]:
        raise ValueError("candidate_tvt [B,N,K] and target_tvt [B,N] are required")
    return (candidate_tvt - target_tvt[:, :, None]).abs() <= float(tolerance_ft)


def alias_negative_mask(
    candidate_tvt: Tensor,
    candidate_gr: Tensor,
    target_tvt: Tensor,
    target_gr: Tensor,
    gr_tolerance: float,
    tvt_exclusion_ft: float,
) -> Tensor:
    if candidate_gr.shape != candidate_tvt.shape:
        raise ValueError("candidate_gr and candidate_tvt must have identical shapes")
    similar_gr = (candidate_gr - target_gr[:, :, None]).abs() <= float(gr_tolerance)
    wrong_branch = (candidate_tvt - target_tvt[:, :, None]).abs() > float(tvt_exclusion_ft)
    return similar_gr & wrong_branch


def chunked_patch_rerank(
    signal: Tensor,
    md_grid: Tensor,
    typewell_gr: Tensor,
    tvt_grid: Tensor,
    candidates: dict[str, Tensor],
    rate_bank: Tensor,
    offsets_ft: Tensor,
    keep_k: int,
    candidate_chunk_size: int = 16,
    derivative_weight: float = 0.25,
    rates_per_candidate: int = 1,
) -> dict[str, Tensor]:
    """Cheap physical-patch reranking without materializing the full volume."""
    horizontal, horizontal_valid = horizontal_physical_patches(
        signal[:, None, :], md_grid, offsets_ft
    )
    horizontal = horizontal[:, :, 0]
    candidate_tvt = candidates["candidate_tvt"]
    score_parts = []
    rate_index_parts = []
    rate_cost_parts = []
    for start in range(0, candidate_tvt.shape[2], max(1, int(candidate_chunk_size))):
        stop = min(start + max(1, int(candidate_chunk_size)), candidate_tvt.shape[2])
        warped, warped_valid = warped_typewell_patches(
            typewell_gr,
            tvt_grid,
            candidate_tvt[:, :, start:stop],
            rate_bank,
            offsets_ft,
        )
        valid = warped_valid & horizontal_valid[:, :, None, None, :]
        weights = valid.to(warped.dtype)
        count = weights.sum(dim=-1)
        value_cost = (
            (warped - horizontal[:, :, None, None, :]).abs() * weights
        ).sum(dim=-1) / count.clamp_min(1.0)

        warped_delta = warped[..., 1:] - warped[..., :-1]
        horizontal_delta = horizontal[..., 1:] - horizontal[..., :-1]
        delta_valid = valid[..., 1:] & valid[..., :-1]
        delta_weights = delta_valid.to(warped.dtype)
        delta_count = delta_weights.sum(dim=-1)
        derivative_cost = (
            (warped_delta - horizontal_delta[:, :, None, None, :]).abs()
            * delta_weights
        ).sum(dim=-1) / delta_count.clamp_min(1.0)
        cost = value_cost + float(derivative_weight) * derivative_cost
        cost = cost.masked_fill((count < 3) | (delta_count < 2), float("inf"))
        retained = min(max(1, int(rates_per_candidate)), cost.shape[-1])
        rate_cost, rate_index = torch.topk(
            cost, k=retained, dim=-1, largest=False, sorted=True
        )
        score_parts.append(rate_cost[..., 0])
        rate_index_parts.append(rate_index)
        rate_cost_parts.append(rate_cost)

    scores = torch.cat(score_parts, dim=-1)
    retained_rate_index = torch.cat(rate_index_parts, dim=2)
    retained_rate_cost = torch.cat(rate_cost_parts, dim=2)
    selected_score, selected_position = torch.topk(
        scores,
        k=min(max(1, int(keep_k)), scores.shape[-1]),
        dim=-1,
        largest=False,
        sorted=True,
    )
    result = {
        "patch_cost": selected_score,
        "coarse_rank": selected_position,
    }
    for name, values in candidates.items():
        if values.ndim == 3 and values.shape == candidate_tvt.shape:
            result[name] = torch.gather(values, 2, selected_position)
    gather_index = selected_position[..., None].expand(
        -1, -1, -1, retained_rate_index.shape[-1]
    )
    selected_rate_index = torch.gather(retained_rate_index, 2, gather_index)
    selected_rate_cost = torch.gather(retained_rate_cost, 2, gather_index)
    rates = rate_bank.to(device=signal.device)
    result["candidate_rate_indices"] = selected_rate_index
    result["candidate_rate_costs"] = selected_rate_cost
    result["candidate_rates"] = rates[selected_rate_index]
    result["candidate_rate"] = result["candidate_rates"][..., 0]
    return result


__all__ = [
    "ContextualCandidateConfig",
    "alias_negative_mask",
    "chunked_patch_rerank",
    "horizontal_physical_patches",
    "physical_positive_mask",
    "sample_uniform_grid",
    "scalar_topk_candidates",
    "selected_rate_typewell_patches",
    "selected_multi_rate_typewell_patches",
    "warped_typewell_patches",
]
