"""Decoupled local refinement of an already generated TVT path."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class PathRefinementConfig:
    knot_spacing_ft: float = 64.0
    max_delta_ft: float = 12.0
    steps: int = 80
    learning_rate: float = 0.08
    ncc_weight: float = 0.70
    derivative_ncc_weight: float = 0.20
    l1_weight: float = 0.10
    slope_penalty: float = 0.02
    curvature_penalty: float = 0.01
    eval_visible: bool = False


@dataclass
class PathRefinementResult:
    tvt_initial: Tensor
    tvt_refined: Tensor
    delta: Tensor
    initial_score: Tensor
    refined_score: Tensor
    history: Tensor
    device: str


def _ncc(query: Tensor, candidate: Tensor) -> Tensor:
    query = query - query.mean()
    candidate = candidate - candidate.mean()
    denominator = torch.sqrt(query.square().sum() * candidate.square().sum() + 1.0e-8)
    return (query.mul(candidate).sum() / denominator).clamp(-1.0, 1.0)


def _robust_standardize(values: Tensor) -> Tensor:
    median = values.median()
    mad = (values - median).abs().median()
    return (values - median) / (1.4826 * mad).clamp_min(1.0)


def _interpolate_typewell(query_tvt: Tensor, typewell_tvt: Tensor, typewell_gr: Tensor) -> Tensor:
    clipped = query_tvt.clamp(typewell_tvt[0], typewell_tvt[-1])
    right = torch.searchsorted(typewell_tvt, clipped).clamp(1, typewell_tvt.numel() - 1)
    left = right - 1
    fraction = (clipped - typewell_tvt[left]) / (typewell_tvt[right] - typewell_tvt[left]).clamp_min(1.0e-6)
    return typewell_gr[left] + fraction * (typewell_gr[right] - typewell_gr[left])


def _smooth(values: Tensor, kernel: int) -> Tensor:
    if kernel <= 1:
        return values
    kernel = min(kernel | 1, values.numel() if values.numel() % 2 else values.numel() - 1)
    if kernel <= 1:
        return values
    pad = kernel // 2
    return F.avg_pool1d(F.pad(values[None, None], (pad, pad), mode="replicate"), kernel, stride=1)[0, 0]


def _matching_score(
    md: Tensor,
    observed_gr: Tensor,
    projected_gr: Tensor,
    eval_mask: Tensor,
    cfg: PathRefinementConfig,
) -> Tensor:
    valid = eval_mask & torch.isfinite(observed_gr) & torch.isfinite(projected_gr)
    if int(valid.sum()) < 4:
        return torch.full((), -1.0e4, device=md.device, dtype=md.dtype)
    q = observed_gr[valid]
    c = projected_gr[valid]
    sample_step = float(torch.median(md[1:] - md[:-1]).item())
    scale = max(sample_step, 1.0e-6)
    components = []
    for physical_scale, weight in ((8.0, 0.20), (24.0, 0.50), (64.0, 0.30)):
        kernel = max(1, int(round(physical_scale / scale)))
        qs = _smooth(q, kernel)
        cs = _smooth(c, kernel)
        qz = _robust_standardize(qs)
        cz = _robust_standardize(cs)
        derivative = _ncc(torch.diff(qs), torch.diff(cs)) if len(qs) > 4 else torch.zeros_like(qs[0])
        l1 = (qz - cz).abs().mean()
        components.append(float(weight) * (
            float(cfg.ncc_weight) * _ncc(qz, cz)
            + float(cfg.derivative_ncc_weight) * derivative
            - float(cfg.l1_weight) * l1
        ))
    return torch.stack(components).sum()


def _path_from_knots(md: Tensor, anchor_index: int, knot_md: Tensor, knot_delta: Tensor) -> Tensor:
    future_md = md[anchor_index:]
    right = torch.searchsorted(knot_md, future_md).clamp(1, knot_md.numel() - 1)
    left = right - 1
    fraction = (future_md - knot_md[left]) / (knot_md[right] - knot_md[left]).clamp_min(1.0e-6)
    delta = knot_delta[left] + fraction * (knot_delta[right] - knot_delta[left])
    return delta


@torch.inference_mode(False)
def refine_tvt_path(
    md: Tensor | object,
    observed_gr: Tensor | object,
    typewell_tvt: Tensor | object,
    typewell_gr: Tensor | object,
    initial_tvt: Tensor | object,
    visible_mask: Tensor | object,
    *,
    cfg: PathRefinementConfig | None = None,
    device: str | torch.device = "cpu",
) -> PathRefinementResult:
    """Optimize a continuous local deformation around ``initial_tvt``.

    The particle filter is not called and its path is never regenerated. The
    first knot is fixed at zero, so the visible anchor remains unchanged.
    """
    cfg = cfg or PathRefinementConfig()
    dev = torch.device(device)
    md_t = torch.as_tensor(md, device=dev, dtype=torch.float32)
    gr_t = torch.as_tensor(observed_gr, device=dev, dtype=torch.float32)
    tw_tvt = torch.as_tensor(typewell_tvt, device=dev, dtype=torch.float32)
    tw_gr = torch.as_tensor(typewell_gr, device=dev, dtype=torch.float32)
    path = torch.as_tensor(initial_tvt, device=dev, dtype=torch.float32)
    visible = torch.as_tensor(visible_mask, device=dev, dtype=torch.bool)
    anchor_index = int(torch.nonzero(visible & torch.isfinite(path), as_tuple=False)[-1].item())
    knot_md = torch.arange(
        md_t[anchor_index], md_t[-1] + float(cfg.knot_spacing_ft),
        float(cfg.knot_spacing_ft), device=dev,
    )
    if knot_md[-1] < md_t[-1]:
        knot_md = torch.cat([knot_md, md_t[-1:]])
    raw_delta = torch.zeros(knot_md.numel(), device=dev, requires_grad=True)
    optimizer = torch.optim.Adam([raw_delta], lr=float(cfg.learning_rate))
    eval_mask = ~visible if not cfg.eval_visible else torch.ones_like(visible)

    def evaluate() -> tuple[Tensor, Tensor, Tensor]:
        knot_delta = float(cfg.max_delta_ft) * torch.tanh(raw_delta)
        knot_delta = torch.cat([torch.zeros(1, device=dev), knot_delta[1:]])
        delta_future = _path_from_knots(md_t, anchor_index, knot_md, knot_delta)
        delta = torch.zeros_like(path)
        delta[anchor_index:] = delta_future
        candidate = path + delta
        projected = _interpolate_typewell(candidate, tw_tvt, tw_gr)
        score = _matching_score(md_t, gr_t, projected, eval_mask, cfg)
        slope = torch.diff(delta_future)
        curvature = torch.diff(delta_future, n=2)
        objective = score - float(cfg.slope_penalty) * slope.square().mean()
        if curvature.numel():
            objective = objective - float(cfg.curvature_penalty) * curvature.square().mean()
        return objective, candidate, delta

    with torch.no_grad():
        initial_objective, initial_candidate, _ = evaluate()
    history = []
    best_objective = initial_objective.detach().clone()
    best_candidate = initial_candidate.detach().clone()
    best_delta = (best_candidate - path).detach().clone()
    for _ in range(int(cfg.steps)):
        optimizer.zero_grad(set_to_none=True)
        objective, candidate, delta = evaluate()
        (-objective).backward()
        optimizer.step()
        with torch.no_grad():
            objective, candidate, delta = evaluate()
            history.append(objective.detach())
            if objective > best_objective:
                best_objective = objective.detach().clone()
                best_candidate = candidate.detach().clone()
                best_delta = delta.detach().clone()
    with torch.no_grad():
        refined_score = _matching_score(
            md_t, gr_t, _interpolate_typewell(best_candidate, tw_tvt, tw_gr), eval_mask, cfg
        )
    return PathRefinementResult(
        tvt_initial=path.detach().cpu(),
        tvt_refined=best_candidate.cpu(),
        delta=best_delta.cpu(),
        initial_score=initial_objective.detach().cpu(),
        refined_score=refined_score.detach().cpu(),
        history=torch.stack(history).cpu() if history else torch.empty(0),
        device=str(dev),
    )


__all__ = ["PathRefinementConfig", "PathRefinementResult", "refine_tvt_path"]
