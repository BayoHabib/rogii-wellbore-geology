"""Continuous GR-guided refinement around a spatial-kriging trajectory."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from models.typewell_matching_loss_search import (
    FixedVisibleNormalization,
    score_multiscale_transition_paths_differentiable,
)


@dataclass(frozen=True)
class SpatialGRRefinementConfig:
    knot_spacing_ft: float = 512.0
    max_delta_ft: float = 8.0
    spatial_weight: float = 0.3
    slope_weight: float = 0.05
    curvature_weight: float = 0.02
    sigma_floor_ft: float = 1.0
    steps: int = 160
    learning_rate: float = 0.05
    lag_ft: tuple[float, ...] = (8.0, 24.0, 64.0)
    transition_softness: float = 0.35


@dataclass
class SpatialGRRefinementResult:
    tvt: Tensor
    delta: Tensor
    initial_score: float
    final_score: float
    objective_history: list[float]
    knot_md: Tensor
    knot_delta: Tensor


def _linear_knot_basis(md: Tensor, anchor_md: float, spacing_ft: float) -> tuple[Tensor, Tensor]:
    if md.ndim != 1 or md.numel() < 2:
        raise ValueError("md must be a vector with at least two points")
    if spacing_ft <= 0.0:
        raise ValueError("knot_spacing_ft must be positive")
    end_md = float(md[-1].item())
    count = max(2, int(torch.ceil(torch.tensor((end_md - anchor_md) / spacing_ft)).item()) + 1)
    knot_md = anchor_md + torch.arange(count, device=md.device, dtype=md.dtype) * spacing_ft
    if float(knot_md[-1].item()) < end_md:
        knot_md = torch.cat([knot_md, md.new_tensor([end_md])])
    else:
        knot_md[-1] = max(end_md, anchor_md + 1.0e-3)
    right = torch.searchsorted(knot_md, md).clamp(1, knot_md.numel() - 1)
    left = right - 1
    fraction = (md - knot_md[left]) / (knot_md[right] - knot_md[left]).clamp_min(1.0e-6)
    basis = md.new_zeros((md.numel(), knot_md.numel()))
    rows = torch.arange(md.numel(), device=md.device)
    basis[rows, left] = 1.0 - fraction
    basis[rows, right] += fraction
    return knot_md, basis


def refine_spatial_kriging_path(
    md: Tensor,
    observed_gr: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    initial_tvt: Tensor,
    sigma_tvt: Tensor,
    normalization: FixedVisibleNormalization,
    *,
    anchor_md: float,
    config: SpatialGRRefinementConfig = SpatialGRRefinementConfig(),
) -> SpatialGRRefinementResult:
    """Optimize a bounded, smooth additive deformation of the initial path."""
    vectors = (md, observed_gr, initial_tvt, sigma_tvt)
    if any(value.ndim != 1 or value.numel() != md.numel() for value in vectors):
        raise ValueError("md, observed_gr, initial_tvt and sigma_tvt must share shape [N]")
    if config.max_delta_ft <= 0.0 or config.steps < 1 or config.learning_rate <= 0.0:
        raise ValueError("max_delta_ft, steps and learning_rate must be positive")

    knot_md, basis = _linear_knot_basis(md, anchor_md, config.knot_spacing_ft)
    # Knot zero is fixed at the visible anchor; only future deformation is learned.
    raw_free = torch.nn.Parameter(md.new_zeros(knot_md.numel() - 1))
    optimizer = torch.optim.Adam([raw_free], lr=config.learning_rate)
    sigma = sigma_tvt.abs().clamp_min(config.sigma_floor_ft)

    with torch.no_grad():
        initial_score = float(score_multiscale_transition_paths_differentiable(
            initial_tvt[None, :], md, observed_gr, typewell_tvt, typewell_gr,
            normalization, lag_ft=config.lag_ft,
            transition_softness=config.transition_softness,
        )[0].item())

    history: list[float] = []
    best_objective = -float("inf")
    best_delta = torch.zeros_like(initial_tvt)
    best_knot_delta = md.new_zeros(knot_md.numel())
    for _ in range(config.steps):
        optimizer.zero_grad(set_to_none=True)
        knot_delta = torch.cat([raw_free.new_zeros(1), config.max_delta_ft * torch.tanh(raw_free)])
        delta = basis @ knot_delta
        candidate = initial_tvt + delta
        transition = score_multiscale_transition_paths_differentiable(
            candidate[None, :], md, observed_gr, typewell_tvt, typewell_gr,
            normalization, lag_ft=config.lag_ft,
            transition_softness=config.transition_softness,
        )[0]
        spatial_cost = torch.mean((delta / sigma).square())
        knot_slopes = torch.diff(knot_delta) / torch.diff(knot_md).clamp_min(1.0e-6)
        slope_scale = config.knot_spacing_ft / config.max_delta_ft
        slope_cost = (
            torch.mean((knot_slopes * slope_scale).square())
            if knot_slopes.numel() else delta.new_zeros(())
        )
        curvature_cost = (
            torch.mean((torch.diff(knot_slopes) * config.knot_spacing_ft * slope_scale).square())
            if knot_slopes.numel() > 1 else delta.new_zeros(())
        )
        objective = (
            transition
            - config.spatial_weight * spatial_cost
            - config.slope_weight * slope_cost
            - config.curvature_weight * curvature_cost
        )
        (-objective).backward()
        optimizer.step()
        value = float(objective.detach().item())
        history.append(value)
        if value > best_objective:
            best_objective = value
            best_delta = delta.detach().clone()
            best_knot_delta = knot_delta.detach().clone()

    refined = initial_tvt + best_delta
    with torch.no_grad():
        final_score = float(score_multiscale_transition_paths_differentiable(
            refined[None, :], md, observed_gr, typewell_tvt, typewell_gr,
            normalization, lag_ft=config.lag_ft,
            transition_softness=config.transition_softness,
        )[0].item())
    return SpatialGRRefinementResult(
        tvt=refined.detach(),
        delta=best_delta,
        initial_score=initial_score,
        final_score=final_score,
        objective_history=history,
        knot_md=knot_md.detach(),
        knot_delta=best_knot_delta,
    )


__all__ = [
    "SpatialGRRefinementConfig",
    "SpatialGRRefinementResult",
    "refine_spatial_kriging_path",
]
