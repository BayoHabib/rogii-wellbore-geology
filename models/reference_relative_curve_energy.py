"""Inference-safe curve energies measured relative to a reference trajectory."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class ReferenceRelativeEnergyConfig:
    scales_ft: tuple[float, ...] = (4.0, 16.0, 64.0)
    scale_weights: tuple[float, ...] = (0.25, 0.45, 0.30)
    huber_delta: float = 1.0
    structural_rate_scale: float = 0.025
    block_ft: float = 128.0
    confidence_z: float = 1.0


def _smooth_rows(values: Tensor, kernel: int) -> Tensor:
    if kernel <= 1:
        return values
    maximum = values.shape[-1] if values.shape[-1] % 2 else values.shape[-1] - 1
    kernel = min(kernel | 1, max(maximum, 1))
    pad = kernel // 2
    return F.avg_pool1d(
        F.pad(values[:, None], (pad, pad), mode="replicate"), kernel, stride=1
    )[:, 0]


def _huber_mean(residual: Tensor, delta: float) -> Tensor:
    absolute = residual.abs()
    point = torch.where(
        absolute <= delta,
        0.5 * residual.square(),
        delta * (absolute - 0.5 * delta),
    )
    return point.mean(dim=-1)


def _row_ncc(reference: Tensor, rows: Tensor) -> Tensor:
    reference = reference - reference.mean()
    rows = rows - rows.mean(dim=-1, keepdim=True)
    denominator = torch.sqrt(
        reference.square().sum() * rows.square().sum(dim=-1)
    ).clamp_min(1.0e-8)
    return (rows @ reference / denominator).clamp(-1.0, 1.0)


def _robust_bank_standardize(values: Tensor) -> Tensor:
    median = values.median()
    mad = (values - median).abs().median().clamp_min(1.0e-6)
    return (values - median) / (1.4826 * mad)


def _block_lcb(improvement: Tensor, block_points: int, confidence_z: float) -> Tensor:
    blocks = []
    for start in range(0, improvement.shape[-1], block_points):
        stop = min(start + block_points, improvement.shape[-1])
        if stop > start:
            blocks.append(improvement[:, start:stop].mean(dim=-1))
    values = torch.stack(blocks, dim=-1)
    if values.shape[-1] == 1:
        return values[:, 0]
    standard_error = values.std(dim=-1, unbiased=True) / values.shape[-1] ** 0.5
    return values.mean(dim=-1) - float(confidence_z) * standard_error


@torch.inference_mode()
def reference_relative_curve_energy(
    observed: Tensor,
    candidate_projected: Tensor,
    reference_projected: Tensor,
    candidate_tvt: Tensor,
    reference_tvt: Tensor,
    prior_sigma_tvt: Tensor,
    sample_step_ft: float,
    signal_scale: float,
    cfg: ReferenceRelativeEnergyConfig = ReferenceRelativeEnergyConfig(),
) -> dict[str, Tensor]:
    """Score candidate curves by improvement over an inference-safe reference.

    All signal projections must already share the affine calibration fitted on
    visible data. Positive signal gains mean that a candidate explains the
    observed GR better than the reference. The reference scores exactly zero.
    """
    if candidate_projected.ndim != 2:
        raise ValueError("candidate_projected must have shape [curves, points]")
    count, points = candidate_projected.shape
    expected = (points,)
    for name, value in {
        "observed": observed,
        "reference_projected": reference_projected,
        "reference_tvt": reference_tvt,
        "prior_sigma_tvt": prior_sigma_tvt,
    }.items():
        if value.shape != expected:
            raise ValueError(f"{name} must have shape {expected}")
    if candidate_tvt.shape != candidate_projected.shape:
        raise ValueError("candidate_tvt and candidate_projected must share shape")
    if len(cfg.scales_ft) != len(cfg.scale_weights):
        raise ValueError("scales_ft and scale_weights must have equal length")

    scale = max(float(signal_scale), 1.0e-6)
    total_weight = max(float(sum(cfg.scale_weights)), 1.0e-6)
    residual_gain = torch.zeros(count, device=observed.device)
    derivative_gain = torch.zeros_like(residual_gain)
    ncc_gain = torch.zeros_like(residual_gain)
    point_improvement = torch.zeros_like(candidate_projected)
    for scale_ft, weight in zip(cfg.scales_ft, cfg.scale_weights):
        kernel = max(1, int(round(float(scale_ft) / max(sample_step_ft, 1.0e-6))))
        observed_s = _smooth_rows(observed[None], kernel)[0]
        candidate_s = _smooth_rows(candidate_projected, kernel)
        reference_s = _smooth_rows(reference_projected[None], kernel)[0]
        candidate_residual = (candidate_s - observed_s[None]) / scale
        reference_residual = (reference_s - observed_s) / scale
        ref_point = torch.where(
            reference_residual.abs() <= cfg.huber_delta,
            0.5 * reference_residual.square(),
            cfg.huber_delta * (reference_residual.abs() - 0.5 * cfg.huber_delta),
        )
        cand_point = torch.where(
            candidate_residual.abs() <= cfg.huber_delta,
            0.5 * candidate_residual.square(),
            cfg.huber_delta * (candidate_residual.abs() - 0.5 * cfg.huber_delta),
        )
        current_improvement = ref_point[None] - cand_point
        residual_gain += float(weight) * current_improvement.mean(dim=-1) / total_weight
        point_improvement += float(weight) * current_improvement / total_weight

        observed_d = torch.diff(observed_s) / scale
        candidate_d = torch.diff(candidate_s, dim=-1) / scale
        reference_d = torch.diff(reference_s) / scale
        derivative_gain += float(weight) * (
            _huber_mean(reference_d[None] - observed_d[None], cfg.huber_delta)[0]
            - _huber_mean(candidate_d - observed_d[None], cfg.huber_delta)
        ) / total_weight
        ncc_gain += float(weight) * (
            _row_ncc(observed_s, candidate_s)
            - _row_ncc(observed_s, reference_s[None])[0]
        ) / total_weight

    correction = candidate_tvt - reference_tvt[None]
    standardized = correction / prior_sigma_tvt.clamp_min(1.0e-3)[None]
    displacement_cost = 1.0 - torch.exp(-0.5 * standardized.square().mean(dim=-1))
    rate = torch.diff(correction, dim=-1) / max(float(sample_step_ft), 1.0e-6)
    rate_cost = 1.0 - torch.exp(
        -0.5 * (rate / max(float(cfg.structural_rate_scale), 1.0e-6)).square().mean(dim=-1)
    )
    structural_cost = 0.75 * displacement_cost + 0.25 * rate_cost
    block_points = max(1, int(round(float(cfg.block_ft) / max(sample_step_ft, 1.0e-6))))
    residual_lcb = _block_lcb(point_improvement, block_points, cfg.confidence_z)

    signal_score = (
        _robust_bank_standardize(residual_gain)
        + 0.5 * _robust_bank_standardize(derivative_gain)
        + 0.25 * _robust_bank_standardize(ncc_gain)
    )
    # Preserve the defining identity exactly despite bank standardization.
    reference_index = torch.argmin(correction.abs().mean(dim=-1))
    signal_score = signal_score - signal_score[reference_index]
    residual_lcb = residual_lcb - residual_lcb[reference_index]
    return {
        "residual_gain": residual_gain,
        "derivative_gain": derivative_gain,
        "ncc_gain": ncc_gain,
        "residual_lcb": residual_lcb,
        "structural_cost": structural_cost,
        "signal_score": signal_score,
        "reference_index": reference_index,
    }


__all__ = ["ReferenceRelativeEnergyConfig", "reference_relative_curve_energy"]
