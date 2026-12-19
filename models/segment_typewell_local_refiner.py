"""Constrained local PF-like refinement of difficult TVT segments."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LocalSegmentRefinementConfig:
    n_candidates: int = 2048
    n_knots: int = 8
    proposal_sigma_ft: float = 4.0
    max_delta_ft: float = 12.0
    affine_fraction: float = 0.60
    affine_scale_sigma: float = 0.08
    affine_translation_sigma_ft: float = 4.0
    max_scale_deviation: float = 0.20
    rmse_threshold: float = 25.0
    screen_top_k: int = 128
    ncc_tolerance: float = 0.05
    derivative_ncc_tolerance: float = 0.05
    l1_tolerance: float = 0.10
    ncc_weight: float = 0.60
    derivative_ncc_weight: float = 0.25
    l1_weight: float = 0.15
    slope_penalty: float = 0.02


@dataclass
class LocalSegmentRefinementResult:
    tvt_refined: Tensor
    delta: Tensor
    accepted: bool
    base_rmse: Tensor
    refined_rmse: Tensor
    base_ncc: Tensor
    refined_ncc: Tensor
    base_derivative_ncc: Tensor
    refined_derivative_ncc: Tensor
    base_l1: Tensor
    refined_l1: Tensor
    screened_count: int
    feasible_count: int
    device: str


def _ncc_rows(query: Tensor, candidates: Tensor) -> Tensor:
    q = query - query.mean()
    c = candidates - candidates.mean(dim=-1, keepdim=True)
    denominator = torch.sqrt(q.square().sum() * c.square().sum(dim=-1) + 1.0e-8)
    return (c.mul(q[None]).sum(dim=-1) / denominator).clamp(-1.0, 1.0)


def _zscore_rows(values: Tensor) -> Tensor:
    median = values.median(dim=-1, keepdim=True).values
    mad = (values - median).abs().median(dim=-1, keepdim=True).values
    return (values - median) / (1.4826 * mad).clamp_min(1.0)


def _interpolate_typewell(query: Tensor, tvt: Tensor, gr: Tensor) -> Tensor:
    clipped = query.clamp(tvt[0], tvt[-1])
    right = torch.searchsorted(tvt, clipped).clamp(1, tvt.numel() - 1)
    left = right - 1
    fraction = (clipped - tvt[left]) / (tvt[right] - tvt[left]).clamp_min(1.0e-6)
    return gr[left] + fraction * (gr[right] - gr[left])


def _metrics(query: Tensor, candidates: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    qz = _zscore_rows(query[None])[0]
    cz = _zscore_rows(candidates)
    ncc = _ncc_rows(qz, cz)
    qd = torch.diff(query)
    cd = torch.diff(candidates, dim=-1)
    derivative_ncc = _ncc_rows(qd, cd)
    l1 = (cz - qz[None]).abs().mean(dim=-1)
    rmse = torch.sqrt((candidates - query[None]).square().mean(dim=-1) + 1.0e-8)
    return rmse, ncc, derivative_ncc, l1


def _smooth_random_deltas(length: int, config: LocalSegmentRefinementConfig, device: torch.device, generator: torch.Generator | None) -> Tensor:
    knots = max(3, min(int(config.n_knots), length))
    values = float(config.proposal_sigma_ft) * torch.randn(
        int(config.n_candidates), knots, device=device, generator=generator
    )
    values[:, 0] = 0.0
    values[:, -1] = 0.0
    delta = torch.nn.functional.interpolate(
        values[:, None], size=length, mode="linear", align_corners=True
    )[:, 0]
    return delta.clamp(-float(config.max_delta_ft), float(config.max_delta_ft))


def _affine_deltas(base_path: Tensor, config: LocalSegmentRefinementConfig, device: torch.device, generator: torch.Generator | None) -> Tensor:
    """Generate local stretch/compression plus a continuous translation.

    The first sample is fixed. Translation is introduced with a smoothstep so
    the corrected segment leaves the previous segment continuously.
    """
    count = int(config.n_candidates)
    length = int(base_path.numel())
    scale_delta = (
        float(config.affine_scale_sigma)
        * torch.randn(count, device=device, generator=generator)
    ).clamp(-float(config.max_scale_deviation), float(config.max_scale_deviation))
    translation = float(config.affine_translation_sigma_ft) * torch.randn(
        count, device=device, generator=generator
    )
    phase = torch.linspace(0.0, 1.0, length, device=device)
    ramp = phase * phase * (3.0 - 2.0 * phase)
    relative = base_path - base_path[0]
    delta = scale_delta[:, None] * relative[None, :] + translation[:, None] * ramp[None, :]
    delta[:, 0] = 0.0
    return delta.clamp(-float(config.max_delta_ft), float(config.max_delta_ft))


@torch.inference_mode()
def refine_local_segment(
    md: Tensor | object,
    horizontal_gr: Tensor | object,
    typewell_tvt: Tensor | object,
    typewell_gr: Tensor | object,
    tvt_path: Tensor | object,
    start_index: int,
    end_index: int,
    *,
    config: LocalSegmentRefinementConfig | None = None,
    device: str | torch.device = "auto",
    generator: torch.Generator | None = None,
) -> LocalSegmentRefinementResult:
    """Refine one difficult segment while preserving secondary scores."""
    config = config or LocalSegmentRefinementConfig()
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device)
    md_t = torch.as_tensor(md, device=dev, dtype=torch.float32)
    gr_t = torch.as_tensor(horizontal_gr, device=dev, dtype=torch.float32)
    tw_tvt = torch.as_tensor(typewell_tvt, device=dev, dtype=torch.float32)
    tw_gr = torch.as_tensor(typewell_gr, device=dev, dtype=torch.float32)
    path_t = torch.as_tensor(tvt_path, device=dev, dtype=torch.float32)
    if not 0 <= start_index < end_index < path_t.numel():
        raise ValueError("invalid segment bounds")
    md_segment = md_t[start_index : end_index + 1]
    query = gr_t[start_index : end_index + 1]
    base_path = path_t[start_index : end_index + 1]
    base_projected = _interpolate_typewell(base_path, tw_tvt, tw_gr)
    base_rmse, base_ncc, base_derivative_ncc, base_l1 = _metrics(query, base_projected[None])
    base_rmse = base_rmse[0]
    base_ncc = base_ncc[0]
    base_derivative_ncc = base_derivative_ncc[0]
    base_l1 = base_l1[0]
    if float(base_rmse) <= float(config.rmse_threshold):
        return LocalSegmentRefinementResult(
            tvt_refined=path_t.detach().cpu(), delta=torch.zeros_like(path_t).cpu(), accepted=False,
            base_rmse=base_rmse.cpu(), refined_rmse=base_rmse.cpu(), base_ncc=base_ncc.cpu(), refined_ncc=base_ncc.cpu(),
            base_derivative_ncc=base_derivative_ncc.cpu(), refined_derivative_ncc=base_derivative_ncc.cpu(),
            base_l1=base_l1.cpu(), refined_l1=base_l1.cpu(), screened_count=0, feasible_count=0, device=str(dev),
        )
    affine_count = int(round(float(config.n_candidates) * float(config.affine_fraction)))
    affine_count = max(0, min(int(config.n_candidates), affine_count))
    random_count = int(config.n_candidates) - affine_count
    delta_parts = []
    if affine_count:
        original_count = config.n_candidates
        affine_config = LocalSegmentRefinementConfig(**{
            **config.__dict__, "n_candidates": affine_count
        })
        delta_parts.append(_affine_deltas(base_path, affine_config, dev, generator))
    if random_count:
        original_count = config.n_candidates
        random_config = LocalSegmentRefinementConfig(**{
            **config.__dict__, "n_candidates": random_count
        })
        delta_parts.append(_smooth_random_deltas(len(base_path), random_config, dev, generator))
    deltas = torch.cat(delta_parts, dim=0)
    candidates = base_path[None, :] + deltas
    projected = _interpolate_typewell(candidates, tw_tvt, tw_gr)
    rmse, ncc, derivative_ncc, l1 = _metrics(query, projected)
    screen_score = (
        float(config.ncc_weight) * ncc
        + float(config.derivative_ncc_weight) * derivative_ncc
        - float(config.l1_weight) * l1
        - float(config.slope_penalty) * torch.diff(deltas, dim=-1).square().mean(dim=-1)
    )
    screen_k = min(max(1, int(config.screen_top_k)), len(screen_score))
    screen_indices = torch.topk(screen_score, screen_k).indices
    feasible = (
        (ncc[screen_indices] >= base_ncc - float(config.ncc_tolerance))
        & (derivative_ncc[screen_indices] >= base_derivative_ncc - float(config.derivative_ncc_tolerance))
        & (l1[screen_indices] <= base_l1 + float(config.l1_tolerance))
    )
    feasible_indices = screen_indices[feasible]
    if feasible_indices.numel() == 0:
        return LocalSegmentRefinementResult(
            tvt_refined=path_t.detach().cpu(), delta=torch.zeros_like(path_t).cpu(), accepted=False,
            base_rmse=base_rmse.cpu(), refined_rmse=base_rmse.cpu(), base_ncc=base_ncc.cpu(), refined_ncc=base_ncc.cpu(),
            base_derivative_ncc=base_derivative_ncc.cpu(), refined_derivative_ncc=base_derivative_ncc.cpu(),
            base_l1=base_l1.cpu(), refined_l1=base_l1.cpu(), screened_count=int(screen_indices.numel()), feasible_count=0, device=str(dev),
        )
    best = feasible_indices[torch.argmin(rmse[feasible_indices])]
    if rmse[best] >= base_rmse:
        return LocalSegmentRefinementResult(
            tvt_refined=path_t.detach().cpu(), delta=torch.zeros_like(path_t).cpu(), accepted=False,
            base_rmse=base_rmse.cpu(), refined_rmse=base_rmse.cpu(), base_ncc=base_ncc.cpu(), refined_ncc=base_ncc.cpu(),
            base_derivative_ncc=base_derivative_ncc.cpu(), refined_derivative_ncc=base_derivative_ncc.cpu(),
            base_l1=base_l1.cpu(), refined_l1=base_l1.cpu(), screened_count=int(screen_indices.numel()), feasible_count=int(feasible_indices.numel()), device=str(dev),
        )
    refined_path = path_t.clone()
    refined_path[start_index : end_index + 1] = candidates[best]
    delta_full = refined_path - path_t
    return LocalSegmentRefinementResult(
        tvt_refined=refined_path.cpu(), delta=delta_full.cpu(), accepted=True,
        base_rmse=base_rmse.cpu(), refined_rmse=rmse[best].cpu(), base_ncc=base_ncc.cpu(), refined_ncc=ncc[best].cpu(),
        base_derivative_ncc=base_derivative_ncc.cpu(), refined_derivative_ncc=derivative_ncc[best].cpu(),
        base_l1=base_l1.cpu(), refined_l1=l1[best].cpu(), screened_count=int(screen_indices.numel()), feasible_count=int(feasible_indices.numel()), device=str(dev),
    )


__all__ = ["LocalSegmentRefinementConfig", "LocalSegmentRefinementResult", "refine_local_segment"]
