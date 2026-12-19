"""Segment-wise particle filtering for Typewell-constrained TVT inversion.

Particles evolve the structural coordinate ``U = TVT + Z`` over physical MD
segments.  A complete nonlinear path is proposed for each particle, projected
through the Typewell, and scored against the observed horizontal GR segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from models.gr_typewell_particle_filter import resolve_pf_device, systematic_resample


@dataclass(frozen=True)
class SegmentParticleFilterConfig:
    n_particles: int = 4096
    segment_length_ft: float = 128.0
    segment_overlap_ft: float = 0.0
    adaptive_segment_lengths_ft: tuple[float, ...] = ()
    adaptive_information_threshold: float = 0.20
    include_anchor_candidate: bool = True
    initial_u_sigma_ft: float = 0.5
    initial_rate_sigma: float = 0.025
    rate_persistence: float = 0.85
    rate_noise: float = 0.018
    curvature_noise: float = 0.012
    jump_probability: float = 0.08
    jump_rate_sigma: float = 0.04
    max_abs_structural_rate: float = 0.14
    roughening_u_ft: float = 0.15
    roughening_rate: float = 0.006
    ess_threshold: float = 0.55
    likelihood_scale: float = 8.0
    local_matching_weight: float = 1.0
    global_ncc_weight: float = 0.0
    global_context_before_anchor_ft: float = 128.0
    global_anchor_mass: float = 0.30
    global_minimum_valid_fraction: float = 0.90
    ncc_weight: float = 0.60
    derivative_ncc_weight: float = 0.25
    robust_l1_weight: float = 0.15
    standardized_rmse_weight: float = 0.0
    raw_gr_rmse_weight: float = 0.0
    affine_huber_weight: float = 0.0
    affine_huber_delta: float = 0.50
    affine_gain_min: float = 0.25
    affine_gain_max: float = 4.0
    matching_prefilter_ft: float = 0.0
    event_weight: float = 1.5
    matching_scales_ft: tuple[float, ...] = (8.0, 24.0, 64.0)
    matching_scale_weights: tuple[float, ...] = (0.20, 0.50, 0.30)
    self_correlation_weight: float = 0.0
    self_correlation_minimum: float = 0.45
    self_correlation_minimum_margin: float = 0.05
    self_correlation_minimum_peak_margin: float = 0.05
    self_correlation_tvt_sigma_ft: float = 5.0
    self_correlation_minimum_tvt_span_ft: float = 10.0
    self_correlation_history_ft: float = 4000.0
    self_correlation_minimum_gap_ft: float = 64.0
    self_correlation_stride_ft: float = 8.0
    self_correlation_minimum_z_excursion_ft: float = 0.5
    gr_autocorrelation_lag_ft: float = 8.0
    self_correlation_autocorrelation_weight: float = 0.0
    anchor_autocorrelation_prior_weight: float = 0.0
    anchor_autocorrelation_threshold: float = 0.70
    anchor_autocorrelation_full: float = 0.90
    anchor_autocorrelation_memory_segments: float = 0.0
    anchor_deviation_scale_ft: float = 5.0
    anchor_matching_floor: float = 0.25
    external_prior_weight: float = 0.0
    external_prior_sigma_ft: float = 5.0
    external_prior_max_residual_ft: float = 30.0
    include_external_prior_candidate: bool = True
    neural_comparator_mode: Literal["none", "additive", "screen", "pf_residual"] = "none"
    neural_comparator_weight: float = 0.0
    neural_comparator_topk: int = 256
    neural_comparator_batch_size: int = 1024
    neural_comparator_resample_points: int = 256
    neural_comparator_base_margin: float = 0.05
    neural_comparator_residual_clip: float = 0.05
    denoiser_latent_mode: Literal["additive", "pf_residual"] = "additive"
    denoiser_latent_weight: float = 0.0
    denoiser_latent_topk: int = 256
    denoiser_latent_base_margin: float = 0.05
    denoiser_latent_residual_clip: float = 0.05
    minimum_valid_fraction: float = 0.95
    estimate: Literal["map", "mean"] = "map"
    store_segment_particles: bool = True


@dataclass
class SegmentParticleFilterResult:
    tvt_estimate: Tensor
    tvt_map: Tensor
    tvt_mean: Tensor
    tvt_neural_screen: Tensor | None
    tvt_std: Tensor
    segment_start_index: Tensor
    segment_context_start_index: Tensor
    segment_end_index: Tensor
    segment_ess: Tensor
    segment_resampled: Tensor
    segment_best_score: Tensor
    segment_mean_score: Tensor
    segment_local_best_score: Tensor
    segment_local_mean_score: Tensor
    segment_global_best_ncc: Tensor
    segment_global_mean_ncc: Tensor
    segment_denoiser_best_score: Tensor
    segment_denoiser_mean_score: Tensor
    segment_self_correlation: Tensor
    segment_self_forward_correlation: Tensor
    segment_self_confidence: Tensor
    segment_self_reference_start_index: Tensor
    segment_self_direction: Tensor
    segment_self_orientation: Tensor
    segment_gr_autocorrelation: Tensor
    final_weights: Tensor
    final_u: Tensor
    final_structural_rate: Tensor
    segment_particle_paths: tuple[Tensor, ...] | None
    segment_particle_scores: tuple[Tensor, ...] | None
    segment_parent_indices: tuple[Tensor, ...] | None
    device: str


def _as_float_tensor(value: Tensor | object, device: torch.device) -> Tensor:
    if isinstance(value, Tensor):
        return value.to(device=device, dtype=torch.float32)
    return torch.as_tensor(value, device=device, dtype=torch.float32)


def _robust_standardize_rows(values: Tensor, valid: Tensor, eps: float = 1.0e-5) -> Tensor:
    masked = values.masked_fill(~valid, torch.nan)
    median = torch.nanmedian(masked, dim=-1, keepdim=True).values
    deviation = (masked - median).abs()
    mad = torch.nanmedian(deviation, dim=-1, keepdim=True).values
    scale = (1.4826 * mad).clamp_min(eps)
    return torch.nan_to_num((values - median) / scale)


def _weighted_ncc(query: Tensor, candidates: Tensor, valid: Tensor, point_weight: Tensor) -> Tensor:
    weight = valid.to(candidates.dtype) * point_weight[None, :]
    total = weight.sum(dim=-1).clamp_min(1.0e-6)
    q = query[None, :].expand_as(candidates)
    q_mean = (weight * q).sum(dim=-1) / total
    c_mean = (weight * candidates).sum(dim=-1) / total
    q0 = q - q_mean[:, None]
    c0 = candidates - c_mean[:, None]
    numerator = (weight * q0 * c0).sum(dim=-1)
    denominator = torch.sqrt(
        ((weight * q0.square()).sum(dim=-1) * (weight * c0.square()).sum(dim=-1)).clamp_min(1.0e-8)
    )
    return (numerator / denominator).clamp(-1.0, 1.0)


def _region_sufficient_statistics(
    observed: Tensor,
    projected: Tensor,
    valid: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return unweighted sufficient statistics for row-wise Pearson NCC."""
    if observed.ndim != 1 or projected.ndim != 2 or projected.shape[1] != observed.numel():
        raise ValueError("observed [L] and projected [P,L] must align")
    valid = valid & torch.isfinite(observed)[None, :] & torch.isfinite(projected)
    weight = valid.to(projected.dtype)
    x = torch.nan_to_num(observed)[None, :]
    y = torch.nan_to_num(projected)
    return (
        weight.sum(dim=-1),
        (weight * x).sum(dim=-1),
        (weight * x.square()).sum(dim=-1),
        (weight * y).sum(dim=-1),
        (weight * y.square()).sum(dim=-1),
        (weight * x * y).sum(dim=-1),
    )


def _two_region_ncc(
    anchor_stats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    prediction_stats: tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor],
    anchor_mass: float,
    minimum_prediction_fraction: Tensor | float = 0.0,
) -> Tensor:
    """NCC with fixed probability mass before and after the visible anchor.

    Each region is normalized by its own valid count.  Consequently, extending
    the prediction does not progressively erase the exact visible reference.
    """
    gamma = min(max(float(anchor_mass), 0.0), 1.0)
    a_count, a_x, a_x2, a_y, a_y2, a_xy = anchor_stats
    p_count, p_x, p_x2, p_y, p_y2, p_xy = prediction_stats
    a_scale = gamma / a_count.clamp_min(1.0)
    p_scale = (1.0 - gamma) / p_count.clamp_min(1.0)
    total_mass = (
        gamma * (a_count > 0).to(p_count.dtype)
        + (1.0 - gamma) * (p_count > 0).to(p_count.dtype)
    ).clamp_min(1.0e-6)
    sx = a_scale * a_x + p_scale * p_x
    sy = a_scale * a_y + p_scale * p_y
    sx2 = a_scale * a_x2 + p_scale * p_x2
    sy2 = a_scale * a_y2 + p_scale * p_y2
    sxy = a_scale * a_xy + p_scale * p_xy
    covariance = sxy - sx * sy / total_mass
    variance_x = (sx2 - sx.square() / total_mass).clamp_min(0.0)
    variance_y = (sy2 - sy.square() / total_mass).clamp_min(0.0)
    ncc = covariance / torch.sqrt((variance_x * variance_y).clamp_min(1.0e-8))
    valid = (a_count >= 3) & (p_count >= 3) & (
        p_count >= torch.as_tensor(minimum_prediction_fraction, device=p_count.device) - 1.0e-6
    )
    return ncc.clamp(-1.0, 1.0).masked_fill(~valid, -1.0)


def _row_ncc(query: Tensor, candidates: Tensor) -> Tensor:
    query_centered = query - query.mean()
    candidate_centered = candidates - candidates.mean(dim=-1, keepdim=True)
    numerator = (candidate_centered * query_centered[None, :]).sum(dim=-1)
    denominator = torch.sqrt(
        (candidate_centered.square().sum(dim=-1) * query_centered.square().sum()).clamp_min(1.0e-8)
    )
    return (numerator / denominator).clamp(-1.0, 1.0)


def signed_autocorrelation(signal: Tensor, lag_samples: int) -> Tensor:
    """Return the signed Pearson autocorrelation at one lag.

    The sign is intentional: an inverted motif is not treated as a valid
    repetition of the GR sequence.  Constant or too-short signals return NaN.
    """
    lag = int(lag_samples)
    if signal.ndim != 1 or lag <= 0 or signal.numel() <= lag + 2:
        return torch.full((), torch.nan, device=signal.device, dtype=signal.dtype)
    left = signal[:-lag]
    right = signal[lag:]
    valid = torch.isfinite(left) & torch.isfinite(right)
    if int(valid.sum()) < 3:
        return torch.full((), torch.nan, device=signal.device, dtype=signal.dtype)
    left = left[valid]
    right = right[valid]
    left = left - left.mean()
    right = right - right.mean()
    denominator = torch.sqrt(left.square().sum() * right.square().sum())
    return (left.mul(right).sum() / denominator.clamp_min(1.0e-8)).clamp(-1.0, 1.0)


def _apply_anchor_autocorrelation_prior(
    score: Tensor,
    tvt_path: Tensor,
    anchor_tvt: Tensor,
    autocorrelation: Tensor,
    cfg: SegmentParticleFilterConfig,
) -> tuple[Tensor, Tensor]:
    """Favor no correction when local GR repetition makes matching ambiguous."""
    lower = float(cfg.anchor_autocorrelation_threshold)
    upper = max(float(cfg.anchor_autocorrelation_full), lower + 1.0e-6)
    confidence = ((torch.nan_to_num(autocorrelation, nan=-1.0) - lower) / (upper - lower)).clamp(0.0, 1.0)
    if float(cfg.anchor_autocorrelation_prior_weight) <= 0.0:
        return score, confidence
    deviation = (tvt_path - anchor_tvt).abs().mean(dim=-1)
    bounded_deviation = 1.0 - torch.exp(
        -deviation / max(float(cfg.anchor_deviation_scale_ft), 1.0e-6)
    )
    matching_fraction = 1.0 - confidence * (
        1.0 - min(max(float(cfg.anchor_matching_floor), 0.0), 1.0)
    )
    adjusted = matching_fraction * score - (
        float(cfg.anchor_autocorrelation_prior_weight)
        * confidence
        * bounded_deviation
    )
    return adjusted, confidence


def _smooth_signal_rows(values: Tensor, kernel: int) -> Tensor:
    if kernel <= 1:
        return values
    pad = kernel // 2
    if values.ndim == 1:
        return F.avg_pool1d(
            F.pad(values[None, None], (pad, pad), mode="replicate"), kernel, stride=1
        )[0, 0]
    return F.avg_pool1d(
        F.pad(values[:, None], (pad, pad), mode="replicate"), kernel, stride=1
    )[:, 0]


def directional_gr_self_reference(
    md: Tensor,
    z: Tensor,
    horizontal_gr: Tensor,
    accepted_tvt: Tensor,
    start: int,
    end: int,
    cfg: SegmentParticleFilterConfig,
) -> dict[str, Tensor | int] | None:
    """Find an earlier opposite-polarity GR segment read in reverse order."""
    length = int(end - start)
    if length < 4:
        return None
    current_index = torch.arange(start + 1, end + 1, device=md.device)
    current_excursion = z[end] - z[start]
    if abs(float(current_excursion)) < float(cfg.self_correlation_minimum_z_excursion_ft):
        return None
    current_direction = 1 if float(current_excursion) > 0.0 else -1
    sample_step = float(torch.median(md[1:] - md[:-1]).item())
    minimum_start_md = md[start] - float(cfg.self_correlation_history_ft)
    first = int(torch.searchsorted(md, minimum_start_md).item())
    maximum_end_md = md[start] - float(cfg.self_correlation_minimum_gap_ft)
    maximum_end = int(torch.searchsorted(md, maximum_end_md, right=True).item()) - 1
    maximum_start = maximum_end - length + 1
    if maximum_start < first:
        return None
    stride = max(1, int(round(float(cfg.self_correlation_stride_ft) / max(sample_step, 1.0e-6))))
    starts = torch.arange(first, maximum_start + 1, stride, device=md.device)
    offsets = torch.arange(length, device=md.device)
    indices = starts[:, None] + offsets[None, :]
    reference_excursion = z[indices[:, -1]] - z[indices[:, 0]]
    reference_direction = torch.sign(reference_excursion)
    opposite = reference_direction * current_direction < 0
    finite_tvt = torch.isfinite(accepted_tvt[indices]).all(dim=-1)
    enough_excursion = reference_excursion.abs() >= float(cfg.self_correlation_minimum_z_excursion_ft)
    keep = opposite & finite_tvt & enough_excursion
    if not bool(keep.any()):
        return None
    starts = starts[keep]
    indices = indices[keep]
    forward_gr = horizontal_gr[indices]
    reverse_gr = torch.flip(forward_gr, dims=[1])
    current_gr = horizontal_gr[current_index]
    reverse_score = torch.zeros(len(starts), device=md.device)
    forward_score = torch.zeros(len(starts), device=md.device)
    total_weight = max(float(sum(cfg.matching_scale_weights)), 1.0e-6)
    for scale_ft, weight in zip(cfg.matching_scales_ft, cfg.matching_scale_weights):
        kernel = max(1, int(round(float(scale_ft) / max(sample_step, 1.0e-6))) | 1)
        maximum = length if length % 2 else length - 1
        kernel = min(kernel, max(maximum, 1))
        query = _smooth_signal_rows(current_gr, kernel)
        reverse_score += float(weight) * _row_ncc(query, _smooth_signal_rows(reverse_gr, kernel)) / total_weight
        forward_score += float(weight) * _row_ncc(query, _smooth_signal_rows(forward_gr, kernel)) / total_weight
    best = int(torch.argmax(reverse_score).item())
    best_reverse = reverse_score[best]
    best_forward = forward_score[best]
    margin = best_reverse - best_forward
    separated = (md[starts] - md[starts[best]]).abs() >= 0.5 * float(md[end] - md[start])
    if bool(separated.any()):
        competing_reverse = reverse_score[separated].max()
        peak_margin = best_reverse - competing_reverse
    else:
        peak_margin = torch.ones((), device=md.device, dtype=md.dtype)
    if (
        float(best_reverse) < float(cfg.self_correlation_minimum)
        or float(margin) < float(cfg.self_correlation_minimum_margin)
        or float(peak_margin) < float(cfg.self_correlation_minimum_peak_margin)
    ):
        return None
    correlation_confidence = (
        (best_reverse - float(cfg.self_correlation_minimum))
        / max(1.0 - float(cfg.self_correlation_minimum), 1.0e-6)
    ).clamp(0.0, 1.0)
    margin_confidence = (
        margin / max(4.0 * float(cfg.self_correlation_minimum_margin), 1.0e-6)
    ).clamp(0.0, 1.0)
    peak_confidence = (
        peak_margin / max(4.0 * float(cfg.self_correlation_minimum_peak_margin), 1.0e-6)
    ).clamp(0.0, 1.0)
    return {
        "reference_tvt": torch.flip(accepted_tvt[indices[best]], dims=[0]),
        "reference_indices": torch.flip(indices[best], dims=[0]),
        "reverse_correlation": best_reverse,
        "forward_correlation": best_forward,
        "confidence": correlation_confidence * margin_confidence * peak_confidence,
        "reference_start_index": int(starts[best].item()),
        "direction": -1,
        # This is the orientation selected by the signed GR correlation,
        # distinct from ``direction`` which describes the structural motion.
        "orientation": -1 if float(best_reverse) >= float(best_forward) else 1,
    }


def interpolate_typewell_path(
    query_tvt: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
) -> tuple[Tensor, Tensor]:
    """Vectorized linear Typewell interpolation for an arbitrary query tensor."""
    if typewell_tvt.ndim != 1 or typewell_gr.ndim != 1 or typewell_tvt.shape != typewell_gr.shape:
        raise ValueError("typewell_tvt and typewell_gr must share shape [M]")
    if typewell_tvt.numel() < 2:
        raise ValueError("Typewell must contain at least two samples")
    valid = (query_tvt >= typewell_tvt[0]) & (query_tvt <= typewell_tvt[-1])
    clipped = query_tvt.clamp(float(typewell_tvt[0]), float(typewell_tvt[-1]))
    right = torch.searchsorted(typewell_tvt, clipped).clamp(1, typewell_tvt.numel() - 1)
    left = right - 1
    x0, x1 = typewell_tvt[left], typewell_tvt[right]
    y0, y1 = typewell_gr[left], typewell_gr[right]
    fraction = (clipped - x0) / (x1 - x0).clamp_min(1.0e-6)
    return y0 + fraction * (y1 - y0), valid


def sample_typewell_supported(
    query_tvt: Tensor,
    half_width: Tensor,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
) -> tuple[Tensor, Tensor]:
    """Support-aware Typewell read: area-average over [tvt-hw, tvt+hw].

    Point interpolation aliases when the path sweeps a wide TVT interval per MD
    step (fast traversals) and ignores the GR_h vertical support. Averaging the
    Typewell over the swept interval anti-aliases and matches resolution. Uses
    the Typewell cumulative integral so the average is exact and O(1) per point;
    degrades to point interpolation as ``half_width -> 0``.
    """
    dt = (typewell_tvt[1:] - typewell_tvt[:-1])
    seg = 0.5 * (typewell_gr[1:] + typewell_gr[:-1]) * dt
    cum = torch.cat([seg.new_zeros(1), torch.cumsum(seg, dim=0)])
    t0, t1 = float(typewell_tvt[0]), float(typewell_tvt[-1])
    lo = (query_tvt - half_width).clamp(t0, t1)
    hi = (query_tvt + half_width).clamp(t0, t1)
    cum_lo, _ = interpolate_typewell_path(lo, typewell_tvt, cum)
    cum_hi, _ = interpolate_typewell_path(hi, typewell_tvt, cum)
    width = (hi - lo)
    point, valid = interpolate_typewell_path(query_tvt, typewell_tvt, typewell_gr)
    averaged = (cum_hi - cum_lo) / width.clamp_min(1.0e-6)
    return torch.where(width < 1.0e-6, point, averaged), valid


def estimate_visible_structural_rate(
    md: Tensor,
    z: Tensor,
    visible_tvt: Tensor,
    visible_mask: Tensor,
    tail_length_ft: float = 256.0,
) -> Tensor:
    """Estimate d(TVT+Z)/dMD on the final visible physical interval."""
    index = torch.nonzero(
        visible_mask & torch.isfinite(visible_tvt), as_tuple=False
    ).flatten()
    if index.numel() < 2:
        return torch.zeros((), device=md.device, dtype=md.dtype)
    last = index[-1]
    keep = index[md[index] >= md[last] - float(tail_length_ft)]
    if keep.numel() < 2:
        keep = index[-min(32, index.numel()) :]
    x = md[keep]
    y = visible_tvt[keep] + z[keep]
    x0 = x - x.mean()
    denominator = x0.square().sum().clamp_min(1.0e-6)
    return (x0 * (y - y.mean())).sum() / denominator


def _segment_end_indices(
    md: Tensor,
    anchor_index: int,
    length_ft: float,
    overlap_ft: float = 0.0,
) -> list[tuple[int, int]]:
    if length_ft <= 0.0:
        raise ValueError("segment length must be positive")
    if overlap_ft < 0.0 or overlap_ft >= length_ft:
        raise ValueError("segment overlap must satisfy 0 <= overlap < segment length")
    segments: list[tuple[int, int]] = []
    cursor = int(anchor_index)
    while cursor < md.numel() - 1:
        advance = float(length_ft) if not segments else float(length_ft - overlap_ft)
        target = md[cursor] + advance
        end = int(torch.searchsorted(md, target, right=True).item()) - 1
        end = max(cursor + 1, min(end, md.numel() - 1))
        segments.append((cursor, end))
        cursor = end
    return segments


def _adaptive_segment_end_indices(
    md: Tensor,
    observed_gr: Tensor,
    anchor_index: int,
    lengths_ft: tuple[float, ...],
    information_threshold: float,
) -> list[tuple[int, int]]:
    """Choose the shortest locally informative physical window at each step."""
    lengths = tuple(sorted({float(value) for value in lengths_ft if float(value) > 0.0}))
    if not lengths:
        raise ValueError("adaptive segment lengths must contain a positive value")
    finite = observed_gr[torch.isfinite(observed_gr)]
    if finite.numel() < 4:
        return _segment_end_indices(md, anchor_index, lengths[-1])
    global_scale = (1.4826 * torch.median((finite - torch.median(finite)).abs())).clamp_min(1.0e-4)
    segments: list[tuple[int, int]] = []
    cursor = int(anchor_index)
    while cursor < md.numel() - 1:
        selected_end = cursor + 1
        for length in lengths:
            target = md[cursor] + length
            end = int(torch.searchsorted(md, target, right=True).item()) - 1
            end = max(cursor + 1, min(end, md.numel() - 1))
            selected_end = end
            values = observed_gr[cursor : end + 1]
            values = values[torch.isfinite(values)]
            if values.numel() < 4:
                continue
            centered_energy = torch.sqrt(torch.mean((values - values.mean()).square())) / global_scale
            derivative_energy = torch.median(torch.diff(values).abs()) / global_scale
            information = torch.maximum(centered_energy, 2.0 * derivative_energy)
            if float(information) >= float(information_threshold) or end == md.numel() - 1:
                break
        segments.append((cursor, selected_end))
        cursor = selected_end
    return segments


def score_projected_segment_components(
    observed_previous: Tensor,
    observed: Tensor,
    projected_previous: Tensor,
    projected: Tensor,
    valid: Tensor,
    sample_step_ft: float,
    cfg: SegmentParticleFilterConfig,
) -> dict[str, Tensor]:
    """Return every exact component used by the PF segment matcher.

    Component tensors have shape ``[particles, scales]``.  This function is
    diagnostic as well as computational: ``_score_projected_segments`` below
    is defined solely by recombining its outputs.
    """
    if len(cfg.matching_scales_ft) != len(cfg.matching_scale_weights):
        raise ValueError("matching scales and weights must have the same length")
    query_valid = torch.isfinite(observed)
    valid = valid & query_valid[None, :]
    valid_fraction = valid.float().mean(dim=-1)
    observed_full = torch.cat([observed_previous[None], torch.nan_to_num(observed)])
    projected_full = torch.cat([projected_previous[:, None], projected], dim=1)
    total_weight = max(float(sum(cfg.matching_scale_weights)), 1.0e-6)
    total_score_weight = max(
        float(cfg.ncc_weight)
        + float(cfg.derivative_ncc_weight)
        + float(cfg.robust_l1_weight)
        + float(cfg.standardized_rmse_weight)
        + float(cfg.raw_gr_rmse_weight)
        + float(cfg.affine_huber_weight),
        1.0e-6,
    )
    prefilter_kernel = max(
        1,
        int(round(float(cfg.matching_prefilter_ft) / max(float(sample_step_ft), 1.0e-6))) | 1,
    )
    prefilter_maximum = (
        projected_full.shape[1]
        if projected_full.shape[1] % 2
        else projected_full.shape[1] - 1
    )
    prefilter_kernel = min(prefilter_kernel, max(prefilter_maximum, 1))
    if prefilter_kernel > 1:
        prefilter_pad = prefilter_kernel // 2
        observed_full = F.avg_pool1d(
            F.pad(
                observed_full[None, None, :],
                (prefilter_pad, prefilter_pad),
                mode="replicate",
            ),
            prefilter_kernel,
            stride=1,
        )[0, 0]
        projected_full = F.avg_pool1d(
            F.pad(
                projected_full[:, None, :],
                (prefilter_pad, prefilter_pad),
                mode="replicate",
            ),
            prefilter_kernel,
            stride=1,
        )[:, 0]
    ncc_values, derivative_values, l1_values = [], [], []
    affine_huber_values = []
    standardized_rmse_values, raw_rmse_values, combined_values = [], [], []
    for scale_ft, scale_weight in zip(cfg.matching_scales_ft, cfg.matching_scale_weights):
        kernel = max(1, int(round(float(scale_ft) / max(float(sample_step_ft), 1.0e-6))) | 1)
        maximum = projected_full.shape[1] if projected_full.shape[1] % 2 else projected_full.shape[1] - 1
        kernel = min(kernel, max(maximum, 1))
        if kernel > 1:
            pad = kernel // 2
            observed_smooth = F.avg_pool1d(
                F.pad(observed_full[None, None, :], (pad, pad), mode="replicate"), kernel, stride=1
            )[0, 0]
            projected_smooth = F.avg_pool1d(
                F.pad(projected_full[:, None, :], (pad, pad), mode="replicate"), kernel, stride=1
            )[:, 0]
        else:
            observed_smooth = observed_full
            projected_smooth = projected_full
        query = observed_smooth[1:]
        candidates = projected_smooth[:, 1:]
        query_rows = query[None, :].expand_as(candidates)
        query_standard = _robust_standardize_rows(query_rows, valid)
        candidate_standard = _robust_standardize_rows(candidates, valid)
        observed_delta = torch.diff(observed_smooth)
        projected_delta = torch.diff(projected_smooth, dim=1)
        delta_valid = valid.clone()
        if delta_valid.shape[1] > 1:
            delta_valid[:, 1:] &= valid[:, :-1]
        event_scale = torch.nanmedian(observed_delta.abs()).clamp_min(0.02)
        event_strength = (observed_delta.abs() / event_scale).clamp(0.0, 4.0)
        point_weight = 1.0 + float(cfg.event_weight) * event_strength
        ncc = _weighted_ncc(query_standard[0], candidate_standard, valid, point_weight)
        derivative_ncc = _weighted_ncc(
            observed_delta, projected_delta, delta_valid, point_weight
        )
        l1 = (
            valid.float() * point_weight[None, :] * (candidate_standard - query_standard).abs()
        ).sum(dim=-1) / (valid.float() * point_weight[None, :]).sum(dim=-1).clamp_min(1.0)
        rmse = torch.sqrt(
            (
                valid.float()
                * point_weight[None, :]
                * (candidate_standard - query_standard).square()
            ).sum(dim=-1)
            / (valid.float() * point_weight[None, :]).sum(dim=-1).clamp_min(1.0)
        )
        raw_gr_rmse = torch.sqrt(
            (
                valid.float()
                * point_weight[None, :]
                * (candidates - query[None, :]).square()
            ).sum(dim=-1)
            / (valid.float() * point_weight[None, :]).sum(dim=-1).clamp_min(1.0)
        )
        affine_weight = valid.float() * point_weight[None, :]
        affine_total = affine_weight.sum(dim=-1).clamp_min(1.0)
        query_mean = (affine_weight * query[None, :]).sum(dim=-1) / affine_total
        candidate_mean = (affine_weight * candidates).sum(dim=-1) / affine_total
        query_centered = query[None, :] - query_mean[:, None]
        candidate_centered = candidates - candidate_mean[:, None]
        affine_gain = (
            (affine_weight * candidate_centered * query_centered).sum(dim=-1)
            / (affine_weight * candidate_centered.square()).sum(dim=-1).clamp_min(1.0e-6)
        ).clamp(float(cfg.affine_gain_min), float(cfg.affine_gain_max))
        affine_offset = query_mean - affine_gain * candidate_mean
        affine_residual = (
            affine_gain[:, None] * candidates + affine_offset[:, None] - query[None, :]
        ).abs()
        huber_delta = max(float(cfg.affine_huber_delta), 1.0e-6)
        affine_huber_point = torch.where(
            affine_residual <= huber_delta,
            0.5 * affine_residual.square() / huber_delta,
            affine_residual - 0.5 * huber_delta,
        )
        affine_huber = (affine_weight * affine_huber_point).sum(dim=-1) / affine_total
        scale_score = (
            float(cfg.ncc_weight) * ncc
            + float(cfg.derivative_ncc_weight) * derivative_ncc
            - float(cfg.robust_l1_weight) * l1
            - float(cfg.standardized_rmse_weight) * rmse
            - float(cfg.raw_gr_rmse_weight) * raw_gr_rmse
            - float(cfg.affine_huber_weight) * affine_huber
        ) / total_score_weight
        ncc_values.append(ncc)
        derivative_values.append(derivative_ncc)
        l1_values.append(l1)
        standardized_rmse_values.append(rmse)
        raw_rmse_values.append(raw_gr_rmse)
        affine_huber_values.append(affine_huber)
        combined_values.append(scale_score)
    return {
        "ncc": torch.stack(ncc_values, dim=1),
        "derivative_ncc": torch.stack(derivative_values, dim=1),
        "robust_l1": torch.stack(l1_values, dim=1),
        "standardized_rmse": torch.stack(standardized_rmse_values, dim=1),
        "raw_gr_rmse": torch.stack(raw_rmse_values, dim=1),
        "affine_huber": torch.stack(affine_huber_values, dim=1),
        "combined": torch.stack(combined_values, dim=1),
        "scale_weights": torch.as_tensor(
            cfg.matching_scale_weights, device=projected.device, dtype=projected.dtype
        ) / total_weight,
        "valid_fraction": valid_fraction,
    }


def _score_projected_segments(
    observed_previous: Tensor,
    observed: Tensor,
    projected_previous: Tensor,
    projected: Tensor,
    valid: Tensor,
    sample_step_ft: float,
    cfg: SegmentParticleFilterConfig,
) -> Tensor:
    components = score_projected_segment_components(
        observed_previous,
        observed,
        projected_previous,
        projected,
        valid,
        sample_step_ft,
        cfg,
    )
    score = (components["combined"] * components["scale_weights"][None, :]).sum(dim=1)
    return score.masked_fill(
        components["valid_fraction"] < float(cfg.minimum_valid_fraction), -1.0e4
    )


def _score_denoiser_latent_paths(
    tvt_paths: Tensor,
    row_log_probabilities: Tensor,
    tvt_axis: Tensor,
) -> Tensor:
    """Interpolate a denoiser TVT posterior along complete particle paths."""
    if tvt_paths.ndim != 2:
        raise ValueError("tvt_paths must have shape [particles, segment_points]")
    if row_log_probabilities.ndim != 2:
        raise ValueError("row_log_probabilities must have shape [segment_points, tvt_bins]")
    if row_log_probabilities.shape != (tvt_paths.shape[1], tvt_axis.numel()):
        raise ValueError("denoiser rows and TVT axis must align with particle paths")
    if tvt_axis.ndim != 1 or tvt_axis.numel() < 2:
        raise ValueError("tvt_axis must contain at least two points")
    if not torch.isfinite(tvt_axis).all() or not torch.all(tvt_axis[1:] > tvt_axis[:-1]):
        raise ValueError("tvt_axis must be finite and strictly increasing")

    bounded = tvt_paths.clamp(tvt_axis[0], tvt_axis[-1])
    right = torch.searchsorted(tvt_axis, bounded, right=False).clamp(1, tvt_axis.numel() - 1)
    left = right - 1
    denominator = (tvt_axis[right] - tvt_axis[left]).clamp_min(1.0e-8)
    alpha = (bounded - tvt_axis[left]) / denominator
    rows = torch.arange(tvt_paths.shape[1], device=tvt_paths.device)[None, :]
    left_score = row_log_probabilities[rows, left]
    right_score = row_log_probabilities[rows, right]
    sampled = left_score + alpha * (right_score - left_score)
    in_support = (tvt_paths >= tvt_axis[0]) & (tvt_paths <= tvt_axis[-1])
    floor = torch.amin(row_log_probabilities, dim=-1)[None, :]
    sampled = torch.where(in_support, sampled, floor)

    # A uniform posterior contributes zero. The shift is constant across
    # particles and therefore leaves their ranking unchanged.
    uniform_log_probability = -torch.log(
        torch.tensor(float(tvt_axis.numel()), device=tvt_paths.device, dtype=tvt_paths.dtype)
    )
    return (sampled - uniform_log_probability).mean(dim=-1)


def _score_neural_comparator_segments(
    observed: Tensor,
    projected: Tensor,
    valid: Tensor,
    comparator: object,
    cfg: SegmentParticleFilterConfig,
) -> Tensor:
    """Score all particle projections with a learned signal comparator."""
    count, length = projected.shape
    query_valid = torch.isfinite(observed)
    valid = valid & query_valid[None, :]
    valid_fraction = valid.float().mean(dim=-1)
    query = torch.nan_to_num(observed)
    query_rows = query[None, :].expand(count, -1)
    query_standard = _robust_standardize_rows(query_rows, valid)
    candidate_standard = _robust_standardize_rows(torch.nan_to_num(projected), valid)
    mask_channel = valid.to(candidate_standard.dtype)
    x_all = torch.stack([query_standard, mask_channel], dim=1)
    y_all = torch.stack([candidate_standard, mask_channel], dim=1)
    target_length = int(cfg.neural_comparator_resample_points)
    if target_length > 0 and length != target_length:
        x_all = F.interpolate(x_all, size=target_length, mode="linear", align_corners=False)
        y_all = F.interpolate(y_all, size=target_length, mode="linear", align_corners=False)
    scores: list[Tensor] = []
    chunk = max(1, int(cfg.neural_comparator_batch_size))
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        output = comparator(x_all[start:end], y_all[start:end])
        scores.append(output["score"].to(dtype=projected.dtype))
    score = torch.cat(scores, dim=0)
    finite = valid_fraction >= float(cfg.minimum_valid_fraction)
    if bool(finite.any()):
        centered = score[finite] - torch.median(score[finite])
        mad = torch.median(centered.abs()).clamp_min(1.0e-4)
        score = (score - torch.median(score[finite])) / (1.4826 * mad)
    return score.masked_fill(~finite, -1.0e4)


def _screen_projected_segments_with_neural_comparator(
    base_score: Tensor,
    observed: Tensor,
    projected: Tensor,
    valid: Tensor,
    comparator: object,
    cfg: SegmentParticleFilterConfig,
) -> Tensor:
    """Use the PF score as a candidate gate, then rerank that gate neurally."""
    count = projected.shape[0]
    keep = max(1, min(int(cfg.neural_comparator_topk), count))
    _, candidate_index = torch.topk(base_score, k=keep, largest=True, sorted=False)
    neural = _score_neural_comparator_segments(
        observed,
        projected[candidate_index],
        valid[candidate_index],
        comparator,
        cfg,
    )
    screened = torch.full_like(base_score, -1.0e4)
    screened[candidate_index] = neural
    return screened


def _combine_pf_score_with_bounded_neural_residual(
    base_score: Tensor,
    neural_score: Tensor,
    candidate_index: Tensor,
    *,
    weight: float,
    base_margin: float,
    residual_clip: float,
) -> Tensor:
    """Apply a bounded neural tie-break without replacing the PF likelihood.

    Only candidates already within ``base_margin`` of the best physical PF
    score are eligible.  The learned correction is robustly centered, passed
    through tanh, and bounded by ``residual_clip`` in PF-score units.
    """
    if candidate_index.ndim != 1 or neural_score.shape != candidate_index.shape:
        raise ValueError("candidate_index and neural_score must share shape [K]")
    combined = base_score.clone()
    if candidate_index.numel() == 0 or float(weight) == 0.0 or float(residual_clip) <= 0.0:
        return combined
    candidate_base = base_score[candidate_index]
    eligible = candidate_base >= base_score.max() - max(float(base_margin), 0.0)
    if not bool(eligible.any()):
        return combined
    selected = neural_score[eligible]
    center = selected.median()
    mad = (selected - center).abs().median().clamp_min(1.0e-4)
    standardized = (selected - center) / (1.4826 * mad)
    correction = (
        float(weight)
        * float(residual_clip)
        * torch.tanh(standardized)
    )
    selected_index = candidate_index[eligible]
    combined[selected_index] = combined[selected_index] + correction
    return combined


def _score_pf_residual_with_neural_comparator(
    base_score: Tensor,
    observed: Tensor,
    projected: Tensor,
    valid: Tensor,
    comparator: object,
    cfg: SegmentParticleFilterConfig,
) -> Tensor:
    """Use the neural comparator only as a bounded PF-local residual."""
    keep = max(1, min(int(cfg.neural_comparator_topk), projected.shape[0]))
    _, candidate_index = torch.topk(base_score, k=keep, largest=True, sorted=False)
    neural_score = _score_neural_comparator_segments(
        observed,
        projected[candidate_index],
        valid[candidate_index],
        comparator,
        cfg,
    )
    return _combine_pf_score_with_bounded_neural_residual(
        base_score,
        neural_score,
        candidate_index,
        weight=float(cfg.neural_comparator_weight),
        base_margin=float(cfg.neural_comparator_base_margin),
        residual_clip=float(cfg.neural_comparator_residual_clip),
    )


@torch.inference_mode()
def run_segment_typewell_particle_filter(
    md: Tensor | object,
    z: Tensor | object,
    horizontal_gr: Tensor | object,
    typewell_tvt: Tensor | object,
    typewell_gr: Tensor | object,
    visible_tvt: Tensor | object,
    visible_mask: Tensor | object,
    *,
    cfg: SegmentParticleFilterConfig | None = None,
    device: str | torch.device = "auto",
    generator: torch.Generator | None = None,
    neural_comparator: object | None = None,
    denoiser_log_probabilities: Tensor | object | None = None,
    denoiser_tvt_axis: Tensor | object | None = None,
    external_prior_tvt: Tensor | object | None = None,
    external_prior_sigma_tvt: Tensor | object | None = None,
) -> SegmentParticleFilterResult:
    """Infer a TVT path from a visible anchor using block SMC on real GR."""
    cfg = cfg or SegmentParticleFilterConfig()
    dev = resolve_pf_device(device)
    md_t = _as_float_tensor(md, dev)
    z_t = _as_float_tensor(z, dev)
    h_gr = _as_float_tensor(horizontal_gr, dev)
    tw_tvt = _as_float_tensor(typewell_tvt, dev)
    tw_gr = _as_float_tensor(typewell_gr, dev)
    visible = _as_float_tensor(visible_tvt, dev)
    mask = torch.as_tensor(visible_mask, device=dev, dtype=torch.bool)
    n = md_t.numel()
    if any(value.ndim != 1 or value.numel() != n for value in (z_t, h_gr, visible, mask)):
        raise ValueError("md, z, horizontal_gr, visible_tvt and visible_mask must share shape [N]")
    if not torch.all(md_t[1:] > md_t[:-1]):
        raise ValueError("md must be finite and strictly increasing")
    if (denoiser_log_probabilities is None) != (denoiser_tvt_axis is None):
        raise ValueError(
            "denoiser_log_probabilities and denoiser_tvt_axis must be provided together"
        )
    prior_tvt = None
    prior_sigma = None
    prior_u = None
    if external_prior_tvt is not None:
        prior_tvt = _as_float_tensor(external_prior_tvt, dev)
        if prior_tvt.ndim != 1 or prior_tvt.numel() != n or not torch.isfinite(prior_tvt).all():
            raise ValueError("external_prior_tvt must be a finite vector with shape [N]")
        if external_prior_sigma_tvt is None:
            prior_sigma = torch.full_like(
                prior_tvt, max(float(cfg.external_prior_sigma_ft), 1.0e-6)
            )
        else:
            prior_sigma = _as_float_tensor(external_prior_sigma_tvt, dev)
            if prior_sigma.ndim != 1 or prior_sigma.numel() != n:
                raise ValueError("external_prior_sigma_tvt must have shape [N]")
            if not torch.isfinite(prior_sigma).all() or bool((prior_sigma <= 0.0).any()):
                raise ValueError("external_prior_sigma_tvt must be finite and strictly positive")
        prior_u = prior_tvt + z_t
    elif external_prior_sigma_tvt is not None:
        raise ValueError("external_prior_tvt is required with external_prior_sigma_tvt")
    if float(cfg.external_prior_weight) < 0.0:
        raise ValueError("external_prior_weight must be non-negative")
    if float(cfg.external_prior_max_residual_ft) <= 0.0:
        raise ValueError("external_prior_max_residual_ft must be positive")
    latent_log_probabilities = None
    latent_tvt_axis = None
    if denoiser_log_probabilities is not None:
        latent_log_probabilities = _as_float_tensor(denoiser_log_probabilities, dev)
        latent_tvt_axis = _as_float_tensor(denoiser_tvt_axis, dev)
        if latent_log_probabilities.ndim != 2 or latent_log_probabilities.shape[0] != n:
            raise ValueError("denoiser_log_probabilities must have shape [N, tvt_bins]")
        if latent_tvt_axis.ndim != 1 or latent_log_probabilities.shape[1] != latent_tvt_axis.numel():
            raise ValueError("denoiser_tvt_axis must align with the latent TVT dimension")
        if not torch.isfinite(latent_log_probabilities).all():
            raise ValueError("denoiser_log_probabilities must be finite")
    anchor_candidates = torch.nonzero(
        mask & torch.isfinite(visible), as_tuple=False
    ).flatten()
    if anchor_candidates.numel() == 0:
        raise ValueError("at least one finite visible TVT sample is required")
    anchor_index = int(anchor_candidates[-1].item())
    if anchor_index >= n - 1:
        raise ValueError("the visible anchor must precede an inference interval")

    count = int(cfg.n_particles)
    reserved = int(cfg.include_anchor_candidate) + int(
        prior_tvt is not None and cfg.include_external_prior_candidate
    )
    if count <= reserved:
        raise ValueError("n_particles must exceed the number of reserved candidates")
    anchor_u = visible[anchor_index] + z_t[anchor_index]
    if prior_u is None:
        initial_rate = estimate_visible_structural_rate(md_t, z_t, visible, mask)
        prior_previous_rate = None
    else:
        first_step = (md_t[anchor_index + 1] - md_t[anchor_index]).clamp_min(1.0e-6)
        initial_rate = (prior_u[anchor_index + 1] - prior_u[anchor_index]) / first_step
        prior_previous_rate = initial_rate.clone()
    particle_u = anchor_u + float(cfg.initial_u_sigma_ft) * torch.randn(count, device=dev, generator=generator)
    particle_rate = initial_rate + float(cfg.initial_rate_sigma) * torch.randn(
        count, device=dev, generator=generator
    )
    particle_rate.clamp_(-float(cfg.max_abs_structural_rate), float(cfg.max_abs_structural_rate))
    if cfg.include_anchor_candidate:
        particle_u[0] = anchor_u
        particle_rate[0] = initial_rate
    prior_candidate_index = 1 if cfg.include_anchor_candidate else 0
    if prior_tvt is not None and cfg.include_external_prior_candidate:
        particle_u[prior_candidate_index] = prior_u[anchor_index]
        particle_rate[prior_candidate_index] = initial_rate
    log_weights = torch.full((count,), -torch.log(torch.tensor(float(count), device=dev)), device=dev)
    cumulative_log_score = torch.zeros(count, device=dev)
    cumulative_local_score = torch.zeros(count, device=dev)
    cumulative_local_span = torch.zeros(count, device=dev)
    previous_local_average = torch.zeros(count, device=dev)

    tvt_mean = torch.full((n,), torch.nan, device=dev)
    tvt_std = torch.full((n,), torch.nan, device=dev)
    tvt_map_online = torch.full((n,), torch.nan, device=dev)
    tvt_neural_screen = torch.full((n,), torch.nan, device=dev)
    tvt_mean[mask] = visible[mask]
    tvt_std[mask] = 0.0
    tvt_map_online[mask] = visible[mask]
    tvt_neural_screen[mask] = visible[mask]

    segment_paths: list[Tensor] = []
    segment_particle_scores: list[Tensor] = []
    parent_history: list[Tensor] = []
    if cfg.adaptive_segment_lengths_ft:
        if float(cfg.segment_overlap_ft) > 0.0:
            raise ValueError("adaptive segments do not support explicit overlap")
        segment_bounds = _adaptive_segment_end_indices(
            md_t,
            h_gr,
            anchor_index,
            cfg.adaptive_segment_lengths_ft,
            cfg.adaptive_information_threshold,
        )
    else:
        segment_bounds = _segment_end_indices(
            md_t, anchor_index, cfg.segment_length_ft, cfg.segment_overlap_ft
        )
    starts, context_starts, ends = [], [], []
    ess_values, did_resample, best_scores, mean_scores = [], [], [], []
    local_best_scores, local_mean_scores = [], []
    global_best_scores, global_mean_scores = [], []
    denoiser_best_scores, denoiser_mean_scores = [], []
    self_correlations, self_forward_correlations = [], []
    self_confidences, self_reference_starts, self_directions = [], [], []
    self_orientations, gr_autocorrelations = [], []
    anchor_autocorrelation_state = torch.zeros((), device=dev)
    previous_projected, _ = interpolate_typewell_path(
        particle_u - z_t[anchor_index], tw_tvt, tw_gr
    )
    global_enabled = float(cfg.global_ncc_weight) > 0.0
    if float(cfg.local_matching_weight) < 0.0 or float(cfg.global_ncc_weight) < 0.0:
        raise ValueError("local and global matching weights must be non-negative")
    global_anchor_stats = None
    global_prediction_stats = None
    previous_global_ncc = torch.zeros(count, device=dev)
    if global_enabled:
        context_target = md_t[anchor_index] - float(cfg.global_context_before_anchor_ft)
        global_anchor_start = int(torch.searchsorted(md_t, context_target, right=False).item())
        global_anchor_index = torch.arange(global_anchor_start, anchor_index + 1, device=dev)
        global_anchor_index = global_anchor_index[
            mask[global_anchor_index]
            & torch.isfinite(visible[global_anchor_index])
            & torch.isfinite(h_gr[global_anchor_index])
        ]
        if global_anchor_index.numel() < 3:
            raise ValueError("global NCC requires at least three visible samples before the anchor")
        anchor_projection, anchor_valid = interpolate_typewell_path(
            visible[global_anchor_index], tw_tvt, tw_gr
        )
        global_anchor_stats = _region_sufficient_statistics(
            h_gr[global_anchor_index],
            anchor_projection[None, :],
            anchor_valid[None, :],
        )
        global_prediction_stats = tuple(
            torch.zeros(count, device=dev) for _ in range(6)
        )
    projected_history = None
    projected_valid_history = None
    if float(cfg.segment_overlap_ft) > 0.0:
        projected_history = torch.full((count, n), torch.nan, device=dev)
        projected_valid_history = torch.zeros((count, n), dtype=torch.bool, device=dev)
        projected_history[:, anchor_index] = previous_projected
        projected_valid_history[:, anchor_index] = True
    particle_tvt_history = None
    if float(cfg.self_correlation_weight) > 0.0:
        particle_tvt_history = torch.full((count, n), torch.nan, device=dev)
        particle_tvt_history[:, mask] = visible[mask][None, :]

    for segment_number, (start, end) in enumerate(segment_bounds):
        weights = torch.exp(log_weights)
        current_ess = 1.0 / weights.square().sum().clamp_min(1.0e-12)
        resample = bool(segment_number > 0 and current_ess < float(cfg.ess_threshold) * count)
        if resample:
            parent = systematic_resample(weights, generator=generator)
            if cfg.include_anchor_candidate:
                # Particle zero is the complete no-correction hypothesis. Keep
                # its own ancestry instead of allowing resampling to erase it.
                parent[0] = 0
            if prior_tvt is not None and cfg.include_external_prior_candidate:
                parent[prior_candidate_index] = prior_candidate_index
            particle_u = particle_u[parent]
            particle_rate = particle_rate[parent]
            previous_projected = previous_projected[parent]
            cumulative_log_score = cumulative_log_score[parent]
            cumulative_local_score = cumulative_local_score[parent]
            cumulative_local_span = cumulative_local_span[parent]
            previous_local_average = previous_local_average[parent]
            if global_prediction_stats is not None:
                global_prediction_stats = tuple(value[parent] for value in global_prediction_stats)
                previous_global_ncc = previous_global_ncc[parent]
            if projected_history is not None:
                projected_history = projected_history[parent]
                projected_valid_history = projected_valid_history[parent]
            if particle_tvt_history is not None:
                particle_tvt_history = particle_tvt_history[parent]
            particle_u += float(cfg.roughening_u_ft) * torch.randn(count, device=dev, generator=generator)
            particle_rate += float(cfg.roughening_rate) * torch.randn(count, device=dev, generator=generator)
            log_weights.fill_(-torch.log(torch.tensor(float(count), device=dev)))
        else:
            parent = torch.arange(count, device=dev)

        index = torch.arange(start + 1, end + 1, device=dev)
        step = md_t[index] - md_t[index - 1]
        phase = torch.cumsum(step, dim=0) / step.sum().clamp_min(1.0e-6)
        if prior_u is None:
            proposal_rate = particle_rate
            prior_rate_path = None
        else:
            prior_rate_path = (prior_u[index] - prior_u[index - 1]) / step
            proposal_rate = particle_rate - prior_previous_rate
        target_rate = float(cfg.rate_persistence) * proposal_rate + float(cfg.rate_noise) * torch.randn(
            count, device=dev, generator=generator
        )
        if cfg.jump_probability > 0.0:
            jump = torch.rand(count, device=dev, generator=generator) < float(cfg.jump_probability)
            target_rate += jump * float(cfg.jump_rate_sigma) * torch.randn(count, device=dev, generator=generator)
        curvature = float(cfg.curvature_noise) * torch.randn(count, device=dev, generator=generator)
        residual_rate_path = (
            proposal_rate[:, None]
            + (target_rate - proposal_rate)[:, None] * phase[None, :]
            + curvature[:, None] * torch.sin(torch.pi * phase)[None, :]
        )
        if prior_rate_path is None:
            rate_path = residual_rate_path.clamp(
                -float(cfg.max_abs_structural_rate), float(cfg.max_abs_structural_rate)
            )
        else:
            # In prior-centered mode the stochastic state is a correction to
            # the spatial structural rate. Bound that correction, not the
            # physically meaningful rate already carried by the prior.
            rate_path = prior_rate_path[None, :] + residual_rate_path.clamp(
                -float(cfg.max_abs_structural_rate), float(cfg.max_abs_structural_rate)
            )
        previous_rate = torch.cat([particle_rate[:, None], rate_path[:, :-1]], dim=1)
        u_path = particle_u[:, None] + torch.cumsum(
            0.5 * (previous_rate + rate_path) * step[None, :], dim=1
        )
        tvt_path = u_path - z_t[index][None, :]
        if cfg.include_anchor_candidate:
            anchor_tvt = visible[anchor_index]
            tvt_path[0].fill_(anchor_tvt)
            u_path[0] = anchor_tvt + z_t[index]
            local_u_rate = (u_path[0] - particle_u[0]) / torch.cumsum(step, dim=0)
            rate_path[0] = local_u_rate.clamp(
                -float(cfg.max_abs_structural_rate),
                float(cfg.max_abs_structural_rate),
            )
        if prior_tvt is not None and cfg.include_external_prior_candidate:
            tvt_path[prior_candidate_index] = prior_tvt[index]
            u_path[prior_candidate_index] = prior_u[index]
            rate_path[prior_candidate_index] = prior_rate_path
        projected, valid = interpolate_typewell_path(tvt_path, tw_tvt, tw_gr)
        context_start = start
        context_index = index
        context_projected = projected
        context_valid = valid
        context_previous_projected = previous_projected
        if projected_history is not None and segment_number > 0:
            context_target = md_t[start] - float(cfg.segment_overlap_ft)
            context_start = int(torch.searchsorted(md_t, context_target, right=False).item())
            context_start = max(anchor_index, min(context_start, start))
            past_index = torch.arange(context_start + 1, start + 1, device=dev)
            if past_index.numel() > 0:
                context_index = torch.cat([past_index, index])
                context_projected = torch.cat(
                    [projected_history[:, past_index], projected], dim=1
                )
                context_valid = torch.cat(
                    [projected_valid_history[:, past_index], valid], dim=1
                )
                context_previous_projected = projected_history[:, context_start]
        local_score = _score_projected_segments(
            h_gr[context_start], h_gr[context_index],
            context_previous_projected, context_projected, context_valid,
            float(torch.median(step).item()), cfg,
        )
        global_ncc = torch.zeros_like(local_score)
        global_ncc_delta = torch.zeros_like(local_score)
        if global_prediction_stats is not None and global_anchor_stats is not None:
            current_stats = _region_sufficient_statistics(h_gr[index], projected, valid)
            candidate_prediction_stats = tuple(
                previous + current
                for previous, current in zip(global_prediction_stats, current_stats)
            )
            required_prediction_count = (
                float(cfg.global_minimum_valid_fraction) * float(end - anchor_index)
            )
            global_ncc = _two_region_ncc(
                global_anchor_stats,
                candidate_prediction_stats,
                cfg.global_anchor_mass,
                required_prediction_count,
            )
            global_ncc_delta = global_ncc - previous_global_ncc
        local_span = (md_t[end] - md_t[start]).clamp_min(1.0e-6)
        candidate_local_score = cumulative_local_score + local_span * local_score
        candidate_local_span = cumulative_local_span + local_span
        local_average = candidate_local_score / candidate_local_span.clamp_min(1.0e-6)
        local_average_delta = local_average - previous_local_average
        if global_enabled:
            base_score = (
                float(cfg.local_matching_weight) * local_average_delta
                + float(cfg.global_ncc_weight) * global_ncc_delta
            )
        else:
            # Preserve the historical segment likelihood exactly when the
            # global objective is disabled.
            base_score = float(cfg.local_matching_weight) * local_score
        denoiser_score = torch.zeros_like(base_score)
        if latent_log_probabilities is not None and float(cfg.denoiser_latent_weight) != 0.0:
            denoiser_score = _score_denoiser_latent_paths(
                tvt_path,
                latent_log_probabilities[index],
                latent_tvt_axis,
            )
        if cfg.denoiser_latent_mode == "additive":
            score = base_score + float(cfg.denoiser_latent_weight) * denoiser_score
        elif cfg.denoiser_latent_mode == "pf_residual":
            keep = max(1, min(int(cfg.denoiser_latent_topk), count))
            _, candidate_index = torch.topk(base_score, k=keep, largest=True, sorted=False)
            score = _combine_pf_score_with_bounded_neural_residual(
                base_score,
                denoiser_score[candidate_index],
                candidate_index,
                weight=float(cfg.denoiser_latent_weight),
                base_margin=float(cfg.denoiser_latent_base_margin),
                residual_clip=float(cfg.denoiser_latent_residual_clip),
            )
        else:
            raise ValueError(f"unknown denoiser latent mode: {cfg.denoiser_latent_mode}")
        if neural_comparator is not None and cfg.neural_comparator_mode != "none":
            if cfg.neural_comparator_mode == "additive":
                score = base_score + float(cfg.neural_comparator_weight) * _score_neural_comparator_segments(
                    h_gr[index], projected, valid, neural_comparator, cfg
                )
            elif cfg.neural_comparator_mode == "screen":
                screened_score = _screen_projected_segments_with_neural_comparator(
                    base_score, h_gr[index], projected, valid, neural_comparator, cfg
                )
                screen_index = torch.argmax(screened_score)
                tvt_neural_screen[index] = tvt_path[screen_index]
            elif cfg.neural_comparator_mode == "pf_residual":
                score = _score_pf_residual_with_neural_comparator(
                    base_score,
                    h_gr[index],
                    projected,
                    valid,
                    neural_comparator,
                    cfg,
                )
            else:
                raise ValueError(f"unknown neural comparator mode: {cfg.neural_comparator_mode}")
        self_reference = directional_gr_self_reference(
            md_t, z_t, h_gr, tvt_map_online, start, end, cfg
        )
        segment_sample_step = float(torch.median(step).item())
        autocorrelation_lag = max(
            1, int(round(float(cfg.gr_autocorrelation_lag_ft) / max(segment_sample_step, 1.0e-6)))
        )
        gr_autocorrelations.append(
            signed_autocorrelation(h_gr[start : end + 1], autocorrelation_lag)
        )
        lower = float(cfg.anchor_autocorrelation_threshold)
        upper = max(float(cfg.anchor_autocorrelation_full), lower + 1.0e-6)
        local_anchor_confidence = (
            (torch.nan_to_num(gr_autocorrelations[-1], nan=-1.0) - lower)
            / (upper - lower)
        ).clamp(0.0, 1.0)
        memory = float(cfg.anchor_autocorrelation_memory_segments)
        if memory > 0.0:
            persistence = torch.exp(torch.tensor(-1.0 / memory, device=dev))
            anchor_autocorrelation_state = torch.maximum(
                local_anchor_confidence,
                persistence * anchor_autocorrelation_state,
            )
        else:
            anchor_autocorrelation_state = local_anchor_confidence
        if self_reference is not None and float(cfg.self_correlation_weight) > 0.0:
            if particle_tvt_history is None:
                raise RuntimeError("particle TVT history is required for self correlation")
            reference_indices = self_reference["reference_indices"]
            reference_tvt = particle_tvt_history[:, reference_indices]
            residual = (tvt_path - reference_tvt) / max(
                float(cfg.self_correlation_tvt_sigma_ft), 1.0e-6
            )
            reference_span = reference_tvt.amax(dim=-1) - reference_tvt.amin(dim=-1)
            current_span = tvt_path.amax(dim=-1) - tvt_path.amin(dim=-1)
            eligible = (
                (reference_span >= float(cfg.self_correlation_minimum_tvt_span_ft))
                & (current_span >= float(cfg.self_correlation_minimum_tvt_span_ft))
            )
            self_score = torch.exp(-0.5 * residual.square()).mean(dim=-1) * eligible
            # A self-match is informative only when the local GR has a
            # repeatable signed structure. Negative autocorrelation must not
            # be treated as equally reliable as positive autocorrelation.
            autocorrelation_gate = torch.nan_to_num(
                0.5 * (gr_autocorrelations[-1] + 1.0), nan=1.0
            ).clamp(0.0, 1.0)
            autocorrelation_weight = float(cfg.self_correlation_autocorrelation_weight)
            self_score *= (
                (1.0 - autocorrelation_weight)
                + autocorrelation_weight * autocorrelation_gate
            )
            score += (
                float(cfg.self_correlation_weight)
                * self_reference["confidence"]
                * self_score
            )
            self_correlations.append(self_reference["reverse_correlation"])
            self_forward_correlations.append(self_reference["forward_correlation"])
            self_confidences.append(self_reference["confidence"])
            self_reference_starts.append(int(self_reference["reference_start_index"]))
            self_directions.append(int(self_reference["direction"]))
            self_orientations.append(int(self_reference["orientation"]))
        else:
            self_correlations.append(torch.tensor(float("nan"), device=dev))
            self_forward_correlations.append(torch.tensor(float("nan"), device=dev))
            self_confidences.append(torch.zeros((), device=dev))
            self_reference_starts.append(-1)
            self_directions.append(0)
            self_orientations.append(0)
        if prior_tvt is not None and prior_sigma is not None:
            standardized_prior_residual = (
                tvt_path - prior_tvt[index][None, :]
            ) / prior_sigma[index][None, :]
            prior_cost = 1.0 - torch.exp(
                -0.5 * standardized_prior_residual.square().mean(dim=-1)
            )
            score -= float(cfg.external_prior_weight) * prior_cost
            outside_prior_support = (
                tvt_path - prior_tvt[index][None, :]
            ).abs().amax(dim=-1) > float(cfg.external_prior_max_residual_ft)
            score = score.masked_fill(outside_prior_support, -1.0e4)
        score, _ = _apply_anchor_autocorrelation_prior(
            score,
            tvt_path,
            visible[anchor_index],
            torch.as_tensor(lower, device=dev)
            + anchor_autocorrelation_state * (upper - lower),
            cfg,
        )
        context_span = (md_t[end] - md_t[context_start]).clamp_min(1.0e-6)
        new_span = (md_t[end] - md_t[start]).clamp_min(1.0e-6)
        evidence_fraction = (new_span / context_span).clamp(0.0, 1.0)
        likelihood = float(cfg.likelihood_scale) * evidence_fraction
        log_weights = log_weights + likelihood * score
        log_weights -= torch.logsumexp(log_weights, dim=0)
        cumulative_log_score += likelihood * score
        weights = torch.exp(log_weights)
        endpoint_ess = 1.0 / weights.square().sum().clamp_min(1.0e-12)
        map_index = torch.argmax(cumulative_log_score)
        mean_path = (weights[:, None] * tvt_path).sum(dim=0)
        variance = (weights[:, None] * (tvt_path - mean_path[None, :]).square()).sum(dim=0)
        tvt_mean[index] = mean_path
        tvt_std[index] = torch.sqrt(variance.clamp_min(0.0))
        tvt_map_online[index] = tvt_path[map_index]

        starts.append(start)
        context_starts.append(context_start)
        ends.append(end)
        ess_values.append(endpoint_ess)
        did_resample.append(resample)
        best_scores.append(score[map_index])
        mean_scores.append((weights * score).sum())
        local_best_scores.append(local_score[map_index])
        local_mean_scores.append((weights * local_score).sum())
        global_best_scores.append(global_ncc[map_index])
        global_mean_scores.append((weights * global_ncc).sum())
        denoiser_best_scores.append(denoiser_score[map_index])
        denoiser_mean_scores.append((weights * denoiser_score).sum())
        if cfg.store_segment_particles:
            segment_paths.append(tvt_path.detach().cpu())
            segment_particle_scores.append(score.detach().cpu())
            parent_history.append(parent.detach().cpu())
        particle_u = u_path[:, -1]
        particle_rate = rate_path[:, -1]
        if prior_rate_path is not None:
            prior_previous_rate = prior_rate_path[-1]
        previous_projected = projected[:, -1]
        cumulative_local_score = candidate_local_score
        cumulative_local_span = candidate_local_span
        previous_local_average = local_average
        if global_prediction_stats is not None:
            global_prediction_stats = candidate_prediction_stats
            previous_global_ncc = global_ncc
        if projected_history is not None:
            projected_history[:, index] = projected
            projected_valid_history[:, index] = valid
        if particle_tvt_history is not None:
            particle_tvt_history[:, index] = tvt_path

    if cfg.store_segment_particles:
        final_index = int(torch.argmax(cumulative_log_score).item())
        map_segments: list[Tensor] = []
        for path, parent in zip(reversed(segment_paths), reversed(parent_history)):
            map_segments.append(path[final_index])
            final_index = int(parent[final_index].item())
        map_segments.reverse()
        tvt_map = tvt_map_online.clone()
        tvt_map[anchor_index + 1 :] = torch.cat(map_segments).to(dev)
    else:
        tvt_map = tvt_map_online
    estimate = tvt_map if cfg.estimate == "map" else tvt_mean
    return SegmentParticleFilterResult(
        tvt_estimate=estimate.detach().cpu(),
        tvt_map=tvt_map.detach().cpu(),
        tvt_mean=tvt_mean.detach().cpu(),
        tvt_neural_screen=(
            tvt_neural_screen.detach().cpu()
            if neural_comparator is not None and cfg.neural_comparator_mode == "screen"
            else None
        ),
        tvt_std=tvt_std.detach().cpu(),
        segment_start_index=torch.tensor(starts, dtype=torch.int64),
        segment_context_start_index=torch.tensor(context_starts, dtype=torch.int64),
        segment_end_index=torch.tensor(ends, dtype=torch.int64),
        segment_ess=torch.stack(ess_values).detach().cpu(),
        segment_resampled=torch.tensor(did_resample, dtype=torch.bool),
        segment_best_score=torch.stack(best_scores).detach().cpu(),
        segment_mean_score=torch.stack(mean_scores).detach().cpu(),
        segment_local_best_score=torch.stack(local_best_scores).detach().cpu(),
        segment_local_mean_score=torch.stack(local_mean_scores).detach().cpu(),
        segment_global_best_ncc=torch.stack(global_best_scores).detach().cpu(),
        segment_global_mean_ncc=torch.stack(global_mean_scores).detach().cpu(),
        segment_denoiser_best_score=torch.stack(denoiser_best_scores).detach().cpu(),
        segment_denoiser_mean_score=torch.stack(denoiser_mean_scores).detach().cpu(),
        segment_self_correlation=torch.stack(self_correlations).detach().cpu(),
        segment_self_forward_correlation=torch.stack(self_forward_correlations).detach().cpu(),
        segment_self_confidence=torch.stack(self_confidences).detach().cpu(),
        segment_self_reference_start_index=torch.tensor(self_reference_starts, dtype=torch.int64),
        segment_self_direction=torch.tensor(self_directions, dtype=torch.int8),
        segment_self_orientation=torch.tensor(self_orientations, dtype=torch.int8),
        segment_gr_autocorrelation=torch.stack(gr_autocorrelations).detach().cpu(),
        final_weights=torch.exp(log_weights).detach().cpu(),
        final_u=particle_u.detach().cpu(),
        final_structural_rate=particle_rate.detach().cpu(),
        segment_particle_paths=(tuple(segment_paths) if cfg.store_segment_particles else None),
        segment_particle_scores=(
            tuple(segment_particle_scores) if cfg.store_segment_particles else None
        ),
        segment_parent_indices=(tuple(parent_history) if cfg.store_segment_particles else None),
        device=str(dev),
    )


__all__ = [
    "SegmentParticleFilterConfig",
    "SegmentParticleFilterResult",
    "estimate_visible_structural_rate",
    "interpolate_typewell_path",
    "score_projected_segment_components",
    "signed_autocorrelation",
    "run_segment_typewell_particle_filter",
]
