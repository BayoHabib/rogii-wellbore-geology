"""Local affine reparameterization of the Typewell TVT axis."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TypewellAffineRefinementConfig:
    rmse_threshold: float = 25.0
    scale_min: float = 0.85
    scale_max: float = 1.15
    scale_steps: int = 13
    translation_min_ft: float = -8.0
    translation_max_ft: float = 8.0
    translation_steps: int = 17
    ncc_tolerance: float = 0.05
    derivative_ncc_tolerance: float = 0.05
    l1_tolerance: float = 0.10
    ncc_weight: float = 0.60
    derivative_ncc_weight: float = 0.25
    l1_weight: float = 0.15
    refinement_levels: int = 1
    refinement_zoom: float = 0.35


@dataclass
class TypewellAffineRefinementResult:
    scale: Tensor
    translation_ft: Tensor
    accepted: bool
    base_rmse: Tensor
    refined_rmse: Tensor
    base_ncc: Tensor
    refined_ncc: Tensor
    base_derivative_ncc: Tensor
    refined_derivative_ncc: Tensor
    base_l1: Tensor
    refined_l1: Tensor
    projected_initial: Tensor
    projected_refined: Tensor
    device: str


def _interp(query: Tensor, tvt: Tensor, gr: Tensor) -> Tensor:
    clipped = query.clamp(tvt[0], tvt[-1])
    right = torch.searchsorted(tvt, clipped).clamp(1, tvt.numel() - 1)
    left = right - 1
    fraction = (clipped - tvt[left]) / (tvt[right] - tvt[left]).clamp_min(1.0e-6)
    return gr[left] + fraction * (gr[right] - gr[left])


def _ncc_rows(query: Tensor, candidates: Tensor) -> Tensor:
    q = query - query.mean()
    c = candidates - candidates.mean(dim=-1, keepdim=True)
    denominator = torch.sqrt(q.square().sum() * c.square().sum(dim=-1) + 1.0e-8)
    return (c.mul(q[None]).sum(dim=-1) / denominator).clamp(-1.0, 1.0)


def _zscore_rows(values: Tensor) -> Tensor:
    median = values.median(dim=-1, keepdim=True).values
    mad = (values - median).abs().median(dim=-1, keepdim=True).values
    return (values - median) / (1.4826 * mad).clamp_min(1.0)


def _metrics(query: Tensor, candidates: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    qz = _zscore_rows(query[None])[0]
    cz = _zscore_rows(candidates)
    ncc = _ncc_rows(qz, cz)
    derivative_ncc = _ncc_rows(torch.diff(query), torch.diff(candidates, dim=-1))
    l1 = (cz - qz[None]).abs().mean(dim=-1)
    rmse = torch.sqrt((candidates - query[None]).square().mean(dim=-1) + 1.0e-8)
    return rmse, ncc, derivative_ncc, l1


@torch.inference_mode()
def refine_typewell_affine_segment(
    horizontal_gr: Tensor | object,
    typewell_tvt: Tensor | object,
    typewell_gr: Tensor | object,
    tvt_segment: Tensor | object,
    *,
    config: TypewellAffineRefinementConfig | None = None,
    device: str | torch.device = "auto",
) -> TypewellAffineRefinementResult:
    """Search local TVT-axis scale/translation while keeping TVT fixed."""
    config = config or TypewellAffineRefinementConfig()
    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device)
    query = torch.as_tensor(horizontal_gr, device=dev, dtype=torch.float32)
    tw_tvt = torch.as_tensor(typewell_tvt, device=dev, dtype=torch.float32)
    tw_gr = torch.as_tensor(typewell_gr, device=dev, dtype=torch.float32)
    tvt = torch.as_tensor(tvt_segment, device=dev, dtype=torch.float32)
    center = tvt[0]
    base_projected = _interp(tvt, tw_tvt, tw_gr)
    base_rmse, base_ncc, base_derivative_ncc, base_l1 = _metrics(query, base_projected[None])
    if float(base_rmse[0]) <= float(config.rmse_threshold):
        return TypewellAffineRefinementResult(
            scale=torch.ones((), device=dev).cpu(), translation_ft=torch.zeros((), device=dev).cpu(), accepted=False,
            base_rmse=base_rmse[0].cpu(), refined_rmse=base_rmse[0].cpu(), base_ncc=base_ncc[0].cpu(), refined_ncc=base_ncc[0].cpu(),
            base_derivative_ncc=base_derivative_ncc[0].cpu(), refined_derivative_ncc=base_derivative_ncc[0].cpu(),
            base_l1=base_l1[0].cpu(), refined_l1=base_l1[0].cpu(), projected_initial=base_projected.cpu(),
            projected_refined=base_projected.cpu(), device=str(dev),
        )
    scale_center = 0.5 * (float(config.scale_min) + float(config.scale_max))
    scale_half_width = 0.5 * (float(config.scale_max) - float(config.scale_min))
    translation_center = 0.5 * (float(config.translation_min_ft) + float(config.translation_max_ft))
    translation_half_width = 0.5 * (float(config.translation_max_ft) - float(config.translation_min_ft))
    best_scale = torch.ones((), device=dev)
    best_translation = torch.zeros((), device=dev)
    best_rmse = base_rmse[0]
    best_ncc = base_ncc[0]
    best_derivative_ncc = base_derivative_ncc[0]
    best_l1 = base_l1[0]
    best_projected = base_projected
    accepted = False
    levels = max(1, int(config.refinement_levels))
    for _ in range(levels):
        scales = torch.linspace(scale_center - scale_half_width, scale_center + scale_half_width, config.scale_steps, device=dev)
        translations = torch.linspace(translation_center - translation_half_width, translation_center + translation_half_width, config.translation_steps, device=dev)
        scale_grid, translation_grid = torch.meshgrid(scales, translations, indexing="ij")
        warped_tvt = center + scale_grid.reshape(-1, 1) * (tvt[None, :] - center) + translation_grid.reshape(-1, 1)
        projected = _interp(warped_tvt, tw_tvt, tw_gr)
        rmse, ncc, derivative_ncc, l1 = _metrics(query, projected)
        screen = float(config.ncc_weight) * ncc + float(config.derivative_ncc_weight) * derivative_ncc - float(config.l1_weight) * l1
        screen_indices = torch.topk(screen, min(64, screen.numel())).indices
        feasible = (
            (ncc[screen_indices] >= base_ncc[0] - float(config.ncc_tolerance))
            & (derivative_ncc[screen_indices] >= base_derivative_ncc[0] - float(config.derivative_ncc_tolerance))
            & (l1[screen_indices] <= base_l1[0] + float(config.l1_tolerance))
        )
        feasible_indices = screen_indices[feasible]
        if feasible_indices.numel():
            candidate = feasible_indices[torch.argmin(rmse[feasible_indices])]
            if rmse[candidate] < best_rmse:
                accepted = True
                best_scale = scale_grid.reshape(-1)[candidate]
                best_translation = translation_grid.reshape(-1)[candidate]
                best_rmse = rmse[candidate]
                best_ncc = ncc[candidate]
                best_derivative_ncc = derivative_ncc[candidate]
                best_l1 = l1[candidate]
                best_projected = projected[candidate]
                scale_center = float(best_scale)
                translation_center = float(best_translation)
        scale_half_width *= float(config.refinement_zoom)
        translation_half_width *= float(config.refinement_zoom)
    return TypewellAffineRefinementResult(
        scale=best_scale.cpu(), translation_ft=best_translation.cpu(), accepted=accepted,
        base_rmse=base_rmse[0].cpu(), refined_rmse=best_rmse.cpu(), base_ncc=base_ncc[0].cpu(), refined_ncc=best_ncc.cpu(),
        base_derivative_ncc=base_derivative_ncc[0].cpu(), refined_derivative_ncc=best_derivative_ncc.cpu(),
        base_l1=base_l1[0].cpu(), refined_l1=best_l1.cpu(),
        projected_initial=base_projected.cpu(), projected_refined=best_projected.cpu(), device=str(dev),
    )


__all__ = ["TypewellAffineRefinementConfig", "TypewellAffineRefinementResult", "refine_typewell_affine_segment"]
