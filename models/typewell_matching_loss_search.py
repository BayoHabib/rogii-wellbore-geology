"""Atomic, auditable scores for Typewell trajectory matching-loss search."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from models.segment_typewell_particle_filter import interpolate_typewell_path


@dataclass(frozen=True)
class FixedVisibleNormalization:
    observed_center: float
    observed_scale: float
    projected_center: float
    projected_scale: float
    smoothing_ft: float = 4.0


@dataclass(frozen=True)
class DualObservationFusion:
    score: Tensor
    raw_percentile: Tensor
    reconstructed_percentile: Tensor
    agreement: Tensor
    confidence_proxy: Tensor
    raw_weight: float
    reconstructed_weight: float


@dataclass(frozen=True)
class AnchorConstrainedSelection:
    selected_index: int
    admissible_mask: Tensor
    anchor_easy_score: float
    selected_easy_score: float
    selected_hard_score: float


def _physical_boxcar(values: Tensor, md: Tensor, smoothing_ft: float) -> Tensor:
    if values.shape[-1] != md.numel():
        raise ValueError("values and md must share their last dimension")
    if md.numel() < 2 or smoothing_ft <= 0.0:
        return values
    step = torch.median(torch.diff(md)).clamp_min(1.0e-6)
    kernel = max(1, int(round(float(smoothing_ft) / float(step.item()))) | 1)
    maximum = values.shape[-1] if values.shape[-1] % 2 else values.shape[-1] - 1
    kernel = min(kernel, max(maximum, 1))
    if kernel <= 1:
        return values
    rows = values.reshape(-1, 1, values.shape[-1])
    pad = kernel // 2
    filtered = F.avg_pool1d(
        F.pad(rows, (pad, pad), mode="replicate"), kernel, stride=1
    )
    return filtered.reshape(values.shape)


def smooth_signal_physical(values: Tensor, md: Tensor, smoothing_ft: float) -> Tensor:
    """Apply the matching prefilter using a width expressed in MD feet."""
    return _physical_boxcar(values, md, smoothing_ft)


def _robust_center_scale(values: Tensor, minimum_scale: float) -> tuple[float, float]:
    finite = values[torch.isfinite(values)]
    if finite.numel() < 8:
        raise ValueError("at least eight finite visible points are required")
    center = torch.median(finite)
    mad = torch.median((finite - center).abs())
    scale = (1.4826 * mad).clamp_min(float(minimum_scale))
    return float(center.item()), float(scale.item())


def fit_fixed_visible_normalization(
    observed_visible: Tensor,
    projected_visible: Tensor,
    md_visible: Tensor,
    *,
    smoothing_ft: float = 4.0,
    minimum_scale: float = 0.10,
) -> FixedVisibleNormalization:
    """Fit domain-specific statistics once on known TVT, never per candidate."""
    observed = _physical_boxcar(observed_visible.float(), md_visible.float(), smoothing_ft)
    projected = _physical_boxcar(projected_visible.float(), md_visible.float(), smoothing_ft)
    observed_center, observed_scale = _robust_center_scale(observed, minimum_scale)
    projected_center, projected_scale = _robust_center_scale(projected, minimum_scale)
    return FixedVisibleNormalization(
        observed_center=observed_center,
        observed_scale=observed_scale,
        projected_center=projected_center,
        projected_scale=projected_scale,
        smoothing_ft=float(smoothing_ft),
    )


def fit_fixed_domain_normalization(
    observed: Tensor,
    observed_axis: Tensor,
    projected: Tensor,
    projected_axis: Tensor,
    *,
    smoothing_ft: float = 4.0,
    minimum_scale: float = 0.10,
) -> FixedVisibleNormalization:
    """Fit candidate-independent statistics over each complete known domain."""
    observed_smooth = _physical_boxcar(observed.float(), observed_axis.float(), smoothing_ft)
    projected_smooth = _physical_boxcar(projected.float(), projected_axis.float(), smoothing_ft)
    observed_center, observed_scale = _robust_center_scale(observed_smooth, minimum_scale)
    projected_center, projected_scale = _robust_center_scale(projected_smooth, minimum_scale)
    return FixedVisibleNormalization(
        observed_center=observed_center,
        observed_scale=observed_scale,
        projected_center=projected_center,
        projected_scale=projected_scale,
        smoothing_ft=float(smoothing_ft),
    )


@torch.inference_mode()
def score_fixed_visible_huber_paths(
    paths: Tensor,
    md: Tensor,
    observed: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    normalization: FixedVisibleNormalization,
    *,
    huber_delta: float = 0.50,
    batch_size: int = 256,
) -> Tensor:
    """Score complete paths with the atomic S1 loss; larger is better."""
    if paths.ndim != 2 or paths.shape[1] != md.numel():
        raise ValueError("paths must have shape [candidates, md_points]")
    observed_smooth = _physical_boxcar(
        observed.float(), md.float(), normalization.smoothing_ft
    )
    observed_normalized = (
        observed_smooth - float(normalization.observed_center)
    ) / float(normalization.observed_scale)
    outputs = []
    delta = max(float(huber_delta), 1.0e-6)
    for first in range(0, paths.shape[0], max(1, int(batch_size))):
        current = paths[first : first + max(1, int(batch_size))]
        projected, valid = interpolate_typewell_path(current, typewell_tvt, typewell_gr)
        projected = _physical_boxcar(projected, md, normalization.smoothing_ft)
        projected = (
            projected - float(normalization.projected_center)
        ) / float(normalization.projected_scale)
        valid &= torch.isfinite(observed_normalized)[None, :]
        residual = (projected - observed_normalized[None, :]).abs()
        point_loss = torch.where(
            residual <= delta,
            0.5 * residual.square() / delta,
            residual - 0.5 * delta,
        )
        weight = valid.to(point_loss.dtype)
        loss = (point_loss * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
        score = -loss
        score = score.masked_fill(weight.mean(dim=1) < 0.95, -1.0e4)
        outputs.append(score)
    return torch.cat(outputs)


@torch.inference_mode()
def score_fixed_visible_huber_paths_by_segment(
    paths: Tensor,
    md: Tensor,
    observed: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    normalization: FixedVisibleNormalization,
    *,
    segment_ft: float = 100.0,
    huber_delta: float = 0.50,
    batch_size: int = 256,
) -> Tensor:
    """Return non-overlapping physical-segment S1 scores for uncertainty audits."""
    if paths.ndim != 2 or paths.shape[1] != md.numel():
        raise ValueError("paths must have shape [candidates, md_points]")
    if md.numel() < 2 or segment_ft <= 0.0:
        raise ValueError("a positive segment_ft and at least two MD points are required")
    step = torch.median(torch.diff(md)).abs().clamp_min(1.0e-6)
    segment_rows = max(8, int(round(float(segment_ft) / float(step.item()))))
    boundaries = list(range(0, md.numel(), segment_rows))
    if boundaries[-1] != md.numel():
        boundaries.append(md.numel())
    observed_smooth = _physical_boxcar(
        observed.float(), md.float(), normalization.smoothing_ft
    )
    observed_normalized = (
        observed_smooth - float(normalization.observed_center)
    ) / float(normalization.observed_scale)
    delta = max(float(huber_delta), 1.0e-6)
    outputs = []
    chunk = max(1, int(batch_size))
    for first in range(0, paths.shape[0], chunk):
        current = paths[first : first + chunk]
        projected, valid = interpolate_typewell_path(current, typewell_tvt, typewell_gr)
        projected = _physical_boxcar(projected, md, normalization.smoothing_ft)
        projected = (
            projected - float(normalization.projected_center)
        ) / float(normalization.projected_scale)
        valid &= torch.isfinite(observed_normalized)[None, :]
        residual = (projected - observed_normalized[None, :]).abs()
        point_loss = torch.where(
            residual <= delta,
            0.5 * residual.square() / delta,
            residual - 0.5 * delta,
        )
        segments = []
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            weight = valid[:, start:stop].to(point_loss.dtype)
            loss = (point_loss[:, start:stop] * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
            score = -loss
            score = score.masked_fill(weight.mean(dim=1) < 0.90, torch.nan)
            segments.append(score)
        outputs.append(torch.stack(segments, dim=1))
    return torch.cat(outputs, dim=0)


def _physical_lag_samples(md: Tensor, lag_ft: float) -> int:
    if md.numel() < 2:
        return 1
    step = torch.median(torch.diff(md)).abs().clamp_min(1.0e-6)
    return max(1, int(round(float(lag_ft) / float(step.item()))))


def _rank_percentile(score: Tensor) -> Tensor:
    if score.ndim != 1 or score.numel() < 2:
        raise ValueError("score must be a vector containing at least two candidates")
    order = torch.argsort(score, stable=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(score.numel(), device=score.device)
    return ranks.to(score.dtype) / float(score.numel() - 1)


def fuse_dual_observation_scores(
    raw_score: Tensor,
    reconstructed_score: Tensor,
    *,
    raw_visible_error: float,
    reconstructed_visible_error: float,
    minimum_error: float = 0.05,
) -> DualObservationFusion:
    """Fuse candidate ranks while preserving source disagreement explicitly."""
    if raw_score.shape != reconstructed_score.shape:
        raise ValueError("raw and reconstructed scores must have the same shape")
    raw_precision = 1.0 / max(float(raw_visible_error), float(minimum_error))
    reconstructed_precision = 1.0 / max(
        float(reconstructed_visible_error), float(minimum_error)
    )
    total_precision = raw_precision + reconstructed_precision
    raw_weight = raw_precision / total_precision
    reconstructed_weight = reconstructed_precision / total_precision
    raw_percentile = _rank_percentile(raw_score)
    reconstructed_percentile = _rank_percentile(reconstructed_score)
    score = raw_weight * raw_percentile + reconstructed_weight * reconstructed_percentile
    agreement = 1.0 - (raw_percentile - reconstructed_percentile).abs()
    confidence_proxy = score * agreement
    return DualObservationFusion(
        score=score,
        raw_percentile=raw_percentile,
        reconstructed_percentile=reconstructed_percentile,
        agreement=agreement,
        confidence_proxy=confidence_proxy,
        raw_weight=raw_weight,
        reconstructed_weight=reconstructed_weight,
    )


def select_anchor_constrained_candidate(
    easy_score: Tensor,
    hard_score: Tensor,
    *,
    anchor_index: int,
    candidate_indices: Tensor | None = None,
    minimum_easy_improvement: float = 0.0,
) -> AnchorConstrainedSelection:
    """Maximize the hard score without regressing below anchor easy evidence."""
    if easy_score.ndim != 1 or easy_score.shape != hard_score.shape:
        raise ValueError("easy_score and hard_score must be vectors with equal shape")
    if not 0 <= int(anchor_index) < easy_score.numel():
        raise IndexError("anchor_index is outside the candidate vector")
    if candidate_indices is None:
        candidate_indices = torch.arange(easy_score.numel(), device=easy_score.device)
    else:
        candidate_indices = candidate_indices.to(device=easy_score.device, dtype=torch.long)
    if not bool((candidate_indices == int(anchor_index)).any()):
        raise ValueError("candidate_indices must include the anchor")
    anchor_easy = easy_score[int(anchor_index)]
    threshold = anchor_easy + float(minimum_easy_improvement)
    local_admissible = easy_score[candidate_indices] >= threshold
    # The anchor defines the non-regression reference and is always feasible.
    local_admissible |= candidate_indices == int(anchor_index)
    admissible_indices = candidate_indices[local_admissible]
    selected = int(admissible_indices[torch.argmax(hard_score[admissible_indices])].item())
    admissible_mask = torch.zeros_like(easy_score, dtype=torch.bool)
    admissible_mask[admissible_indices] = True
    return AnchorConstrainedSelection(
        selected_index=selected,
        admissible_mask=admissible_mask,
        anchor_easy_score=float(anchor_easy.item()),
        selected_easy_score=float(easy_score[selected].item()),
        selected_hard_score=float(hard_score[selected].item()),
    )


def _score_multiscale_transition_paths_impl(
    paths: Tensor,
    md: Tensor,
    observed: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    normalization: FixedVisibleNormalization,
    *,
    lag_ft: tuple[float, ...] = (8.0, 24.0, 64.0),
    transition_softness: float = 0.35,
    event_weight: float = 1.0,
    batch_size: int = 256,
) -> Tensor:
    """Score agreement of signed GR transitions at fixed physical scales.

    The score is amplitude/offset robust through visible-domain normalization.
    Candidate-dependent normalization and candidate-dependent event weights are
    deliberately excluded so a path cannot improve its score by becoming flat.
    """
    if paths.ndim != 2 or paths.shape[1] != md.numel():
        raise ValueError("paths must have shape [candidates, md_points]")
    if not lag_ft or any(float(value) <= 0.0 for value in lag_ft):
        raise ValueError("lag_ft must contain positive physical distances")
    softness = max(float(transition_softness), 1.0e-6)
    observed_smooth = _physical_boxcar(
        observed.float(), md.float(), normalization.smoothing_ft
    )
    observed_normalized = (
        observed_smooth - float(normalization.observed_center)
    ) / float(normalization.observed_scale)
    lag_samples = tuple(_physical_lag_samples(md, value) for value in lag_ft)
    outputs = []
    chunk = max(1, int(batch_size))
    for first in range(0, paths.shape[0], chunk):
        current = paths[first : first + chunk]
        projected, valid = interpolate_typewell_path(current, typewell_tvt, typewell_gr)
        projected = _physical_boxcar(projected, md, normalization.smoothing_ft)
        projected = (
            projected - float(normalization.projected_center)
        ) / float(normalization.projected_scale)
        candidate_scores = []
        candidate_weights = []
        for lag in lag_samples:
            if 2 * lag >= md.numel():
                continue
            observed_delta = observed_normalized[2 * lag :] - observed_normalized[: -2 * lag]
            projected_delta = projected[:, 2 * lag :] - projected[:, : -2 * lag]
            observed_event = torch.tanh(observed_delta / softness)
            projected_event = torch.tanh(projected_delta / softness)
            # Only the observed signal defines event importance. This prevents a
            # candidate from increasing its own weight by inventing transitions.
            weights = 1.0 + float(event_weight) * observed_event.abs()
            pair_valid = valid[:, 2 * lag :] & valid[:, : -2 * lag]
            pair_valid &= torch.isfinite(observed_event)[None, :]
            weighted_valid = pair_valid.to(projected.dtype) * weights[None, :]
            agreement = 1.0 - 0.5 * (projected_event - observed_event[None, :]).abs()
            candidate_scores.append((agreement * weighted_valid).sum(dim=1))
            candidate_weights.append(weighted_valid.sum(dim=1))
        if not candidate_scores:
            raise ValueError("all physical lags exceed the signal support")
        numerator = torch.stack(candidate_scores).sum(dim=0)
        denominator = torch.stack(candidate_weights).sum(dim=0).clamp_min(1.0)
        score = numerator / denominator
        valid_fraction = valid.to(projected.dtype).mean(dim=1)
        outputs.append(score.masked_fill(valid_fraction < 0.95, -1.0e4))
    return torch.cat(outputs)


@torch.inference_mode()
def score_multiscale_transition_paths(
    paths: Tensor,
    md: Tensor,
    observed: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    normalization: FixedVisibleNormalization,
    *,
    lag_ft: tuple[float, ...] = (8.0, 24.0, 64.0),
    transition_softness: float = 0.35,
    event_weight: float = 1.0,
    batch_size: int = 256,
) -> Tensor:
    """Inference-only wrapper for the multiscale transition score."""
    return _score_multiscale_transition_paths_impl(
        paths,
        md,
        observed,
        typewell_tvt,
        typewell_gr,
        normalization,
        lag_ft=lag_ft,
        transition_softness=transition_softness,
        event_weight=event_weight,
        batch_size=batch_size,
    )


def score_multiscale_transition_paths_differentiable(
    paths: Tensor,
    md: Tensor,
    observed: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    normalization: FixedVisibleNormalization,
    *,
    lag_ft: tuple[float, ...] = (8.0, 24.0, 64.0),
    transition_softness: float = 0.35,
    event_weight: float = 1.0,
    batch_size: int = 256,
) -> Tensor:
    """Differentiable transition score for continuous trajectory refinement."""
    return _score_multiscale_transition_paths_impl(
        paths,
        md,
        observed,
        typewell_tvt,
        typewell_gr,
        normalization,
        lag_ft=lag_ft,
        transition_softness=transition_softness,
        event_weight=event_weight,
        batch_size=batch_size,
    )


__all__ = [
    "FixedVisibleNormalization",
    "DualObservationFusion",
    "AnchorConstrainedSelection",
    "fit_fixed_visible_normalization",
    "fit_fixed_domain_normalization",
    "smooth_signal_physical",
    "score_fixed_visible_huber_paths",
    "score_fixed_visible_huber_paths_by_segment",
    "score_multiscale_transition_paths",
    "score_multiscale_transition_paths_differentiable",
    "fuse_dual_observation_scores",
    "select_anchor_constrained_candidate",
]
