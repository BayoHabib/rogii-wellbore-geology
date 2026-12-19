"""Pointwise TVT-grid particle filter selected by anchored GR history."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from models.gr_typewell_particle_filter import resolve_pf_device, systematic_resample
from models.segment_typewell_particle_filter import (
    _as_float_tensor,
    _region_sufficient_statistics,
    _two_region_ncc,
    estimate_visible_structural_rate,
    interpolate_typewell_path,
)


@dataclass(frozen=True)
class HistoryGuidedTVTPFConfig:
    n_particles: int = 4096
    tvt_grid_step_ft: float = 1.0
    initial_rate_sigma: float = 0.025
    rate_persistence: float = 0.92
    rate_noise: float = 0.020
    jump_probability: float = 0.03
    jump_rate_sigma: float = 0.05
    max_abs_structural_rate: float = 0.16
    roughening_rate: float = 0.008
    ess_threshold: float = 0.55
    likelihood_scale: float = 8.0
    history_before_anchor_ft: float = 128.0
    anchor_history_mass: float = 0.30
    minimum_valid_fraction: float = 0.90
    include_anchor_candidate: bool = True
    estimate: Literal["map", "mean"] = "map"
    store_lineages: bool = True


@dataclass
class HistoryGuidedTVTPFResult:
    tvt_estimate: Tensor
    tvt_map: Tensor
    tvt_mean: Tensor
    tvt_std: Tensor
    history_best_ncc: Tensor
    history_mean_ncc: Tensor
    ess: Tensor
    resampled: Tensor
    final_weights: Tensor
    device: str


@torch.no_grad()
def run_history_guided_tvt_particle_filter(
    md: Tensor | object,
    z: Tensor | object,
    horizontal_gr: Tensor | object,
    typewell_tvt: Tensor | object,
    typewell_gr: Tensor | object,
    visible_tvt: Tensor | object,
    visible_mask: Tensor | object,
    *,
    cfg: HistoryGuidedTVTPFConfig | None = None,
    device: str | torch.device = "auto",
    generator: torch.Generator | None = None,
) -> HistoryGuidedTVTPFResult:
    """Infer TVT on a 1-ft grid, using the complete anchored GR history.

    The native MD sampling is preserved.  ``tvt_grid_step_ft`` controls the
    spacing between admissible TVT states, not the MD window length.
    """
    cfg = cfg or HistoryGuidedTVTPFConfig()
    dev = resolve_pf_device(device)
    md_t = _as_float_tensor(md, dev)
    z_t = _as_float_tensor(z, dev)
    gr_t = _as_float_tensor(horizontal_gr, dev)
    tw_tvt = _as_float_tensor(typewell_tvt, dev)
    tw_gr = _as_float_tensor(typewell_gr, dev)
    visible = _as_float_tensor(visible_tvt, dev)
    mask = torch.as_tensor(visible_mask, device=dev, dtype=torch.bool)
    n = md_t.numel()
    if any(value.ndim != 1 or value.numel() != n for value in (z_t, gr_t, visible, mask)):
        raise ValueError("MD, Z, GR, visible TVT and mask must share shape [N]")
    if not torch.all(torch.isfinite(md_t)) or not torch.all(md_t[1:] > md_t[:-1]):
        raise ValueError("MD must be finite and strictly increasing")
    grid_step = float(cfg.tvt_grid_step_ft)
    if grid_step <= 0.0:
        raise ValueError("tvt_grid_step_ft must be positive")
    visible_index = torch.nonzero(mask & torch.isfinite(visible), as_tuple=False).flatten()
    if visible_index.numel() < 3:
        raise ValueError("at least three visible TVT samples are required")
    anchor_index = int(visible_index[-1].item())
    if anchor_index >= n - 1:
        raise ValueError("the visible anchor must precede an inference interval")

    history_target = md_t[anchor_index] - float(cfg.history_before_anchor_ft)
    history_start = int(torch.searchsorted(md_t, history_target, right=False).item())
    anchor_history_index = torch.arange(history_start, anchor_index + 1, device=dev)
    anchor_history_index = anchor_history_index[
        mask[anchor_history_index]
        & torch.isfinite(visible[anchor_history_index])
        & torch.isfinite(gr_t[anchor_history_index])
    ]
    if anchor_history_index.numel() < 3:
        raise ValueError("the pre-anchor history must contain at least three valid points")
    anchor_projected, anchor_valid = interpolate_typewell_path(
        visible[anchor_history_index], tw_tvt, tw_gr
    )
    anchor_stats = _region_sufficient_statistics(
        gr_t[anchor_history_index],
        anchor_projected[None, :],
        anchor_valid[None, :],
    )

    count = int(cfg.n_particles)
    if count < 2:
        raise ValueError("n_particles must be at least two")
    anchor_tvt = visible[anchor_index]
    anchor_u = anchor_tvt + z_t[anchor_index]
    initial_rate = estimate_visible_structural_rate(md_t, z_t, visible, mask)
    particle_tvt = anchor_tvt.expand(count).clone()
    particle_u = anchor_u.expand(count).clone()
    particle_rate = initial_rate + float(cfg.initial_rate_sigma) * torch.randn(
        count, device=dev, generator=generator
    )
    particle_rate.clamp_(-float(cfg.max_abs_structural_rate), float(cfg.max_abs_structural_rate))
    log_weights = torch.full((count,), -torch.log(torch.tensor(float(count), device=dev)), device=dev)
    cumulative_score = torch.zeros(count, device=dev)
    previous_history_ncc = torch.full((count,), -1.0, device=dev)
    prediction_stats = tuple(torch.zeros(count, device=dev) for _ in range(6))

    tvt_mean = torch.full((n,), torch.nan, device=dev)
    tvt_std = torch.full((n,), torch.nan, device=dev)
    tvt_map_online = torch.full((n,), torch.nan, device=dev)
    tvt_mean[mask] = visible[mask]
    tvt_std[mask] = 0.0
    tvt_map_online[mask] = visible[mask]
    history_best, history_mean, ess_history, resampled_history = [], [], [], []
    path_history: list[Tensor] = []
    parent_history: list[Tensor] = []

    for i in range(anchor_index + 1, n):
        weights = torch.exp(log_weights)
        current_ess = 1.0 / weights.square().sum().clamp_min(1.0e-12)
        resample = bool(current_ess < float(cfg.ess_threshold) * count)
        if resample:
            parent = systematic_resample(weights, generator=generator)
            if cfg.include_anchor_candidate:
                parent[0] = 0
            particle_tvt = particle_tvt[parent]
            particle_u = particle_u[parent]
            particle_rate = particle_rate[parent]
            cumulative_score = cumulative_score[parent]
            previous_history_ncc = previous_history_ncc[parent]
            prediction_stats = tuple(value[parent] for value in prediction_stats)
            particle_rate += float(cfg.roughening_rate) * torch.randn(
                count, device=dev, generator=generator
            )
            log_weights.fill_(-torch.log(torch.tensor(float(count), device=dev)))
        else:
            parent = torch.arange(count, device=dev)

        md_step = (md_t[i] - md_t[i - 1]).clamp_min(1.0e-6)
        target_rate = float(cfg.rate_persistence) * particle_rate + float(cfg.rate_noise) * torch.randn(
            count, device=dev, generator=generator
        )
        if float(cfg.jump_probability) > 0.0:
            jump = torch.rand(count, device=dev, generator=generator) < float(cfg.jump_probability)
            target_rate += jump * float(cfg.jump_rate_sigma) * torch.randn(
                count, device=dev, generator=generator
            )
        target_rate.clamp_(-float(cfg.max_abs_structural_rate), float(cfg.max_abs_structural_rate))
        continuous_u = particle_u + 0.5 * (particle_rate + target_rate) * md_step
        continuous_tvt = continuous_u - z_t[i]
        next_tvt = anchor_tvt + grid_step * torch.round((continuous_tvt - anchor_tvt) / grid_step)
        if cfg.include_anchor_candidate:
            next_tvt[0] = anchor_tvt
        next_u = next_tvt + z_t[i]
        next_rate = ((next_u - particle_u) / md_step).clamp(
            -float(cfg.max_abs_structural_rate), float(cfg.max_abs_structural_rate)
        )

        projected, valid = interpolate_typewell_path(next_tvt, tw_tvt, tw_gr)
        point_stats = _region_sufficient_statistics(
            gr_t[i : i + 1], projected[:, None], valid[:, None]
        )
        candidate_stats = tuple(
            previous + current for previous, current in zip(prediction_stats, point_stats)
        )
        predicted_points = i - anchor_index
        history_ncc = _two_region_ncc(
            anchor_stats,
            candidate_stats,
            cfg.anchor_history_mass,
            float(cfg.minimum_valid_fraction) * predicted_points,
        )
        history_delta = history_ncc - previous_history_ncc
        log_weights += float(cfg.likelihood_scale) * history_delta
        log_weights -= torch.logsumexp(log_weights, dim=0)
        cumulative_score += float(cfg.likelihood_scale) * history_delta
        weights = torch.exp(log_weights)
        map_index = torch.argmax(cumulative_score)
        mean = (weights * next_tvt).sum()
        variance = (weights * (next_tvt - mean).square()).sum()
        tvt_mean[i] = mean
        tvt_std[i] = torch.sqrt(variance.clamp_min(0.0))
        tvt_map_online[i] = next_tvt[map_index]
        history_best.append(history_ncc[map_index])
        history_mean.append((weights * history_ncc).sum())
        ess_history.append(1.0 / weights.square().sum().clamp_min(1.0e-12))
        resampled_history.append(resample)
        if cfg.store_lineages:
            path_history.append(next_tvt.detach().cpu())
            parent_history.append(parent.detach().cpu())

        particle_tvt = next_tvt
        particle_u = next_u
        particle_rate = next_rate
        prediction_stats = candidate_stats
        previous_history_ncc = history_ncc

    if cfg.store_lineages:
        lineage_index = int(torch.argmax(cumulative_score).item())
        reversed_path = []
        for values, parents in zip(reversed(path_history), reversed(parent_history)):
            reversed_path.append(values[lineage_index])
            lineage_index = int(parents[lineage_index].item())
        reversed_path.reverse()
        tvt_map = tvt_map_online.clone()
        tvt_map[anchor_index + 1 :] = torch.stack(reversed_path).to(dev)
    else:
        tvt_map = tvt_map_online
    estimate = tvt_map if cfg.estimate == "map" else tvt_mean
    return HistoryGuidedTVTPFResult(
        tvt_estimate=estimate.detach().cpu(),
        tvt_map=tvt_map.detach().cpu(),
        tvt_mean=tvt_mean.detach().cpu(),
        tvt_std=tvt_std.detach().cpu(),
        history_best_ncc=torch.stack(history_best).detach().cpu(),
        history_mean_ncc=torch.stack(history_mean).detach().cpu(),
        ess=torch.stack(ess_history).detach().cpu(),
        resampled=torch.tensor(resampled_history, dtype=torch.bool),
        final_weights=torch.exp(log_weights).detach().cpu(),
        device=str(dev),
    )


__all__ = [
    "HistoryGuidedTVTPFConfig",
    "HistoryGuidedTVTPFResult",
    "run_history_guided_tvt_particle_filter",
]
