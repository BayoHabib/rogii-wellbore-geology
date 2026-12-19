"""Inference-safe GR likelihood calibrated only on the visible trajectory."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class VisibleGRTransferConfig:
    kernel_width_ft: float = 16.0
    ridge: float = 0.03
    huber_delta: float = 1.0
    scales_ft: tuple[float, ...] = (4.0, 16.0, 64.0)
    scale_weights: tuple[float, ...] = (0.25, 0.45, 0.30)
    derivative_weight: float = 0.5
    spatial_rate_scale: float = 0.025


@dataclass(frozen=True)
class VisibleGRTransferModel:
    kernel: np.ndarray
    offset: float
    residual_ar1: float
    residual_scale: float
    sample_step_ft: float
    operator_name: str = "fir_ridge"
    blur_ft: float = 0.0


def _odd_kernel_points(width_ft: float, sample_step_ft: float, available: int) -> int:
    points = max(1, int(round(width_ft / max(sample_step_ft, 1.0e-6))) | 1)
    maximum = max(1, min(available // 4, 65))
    if maximum % 2 == 0:
        maximum -= 1
    return max(1, min(points, maximum))


def _windows(values: np.ndarray, kernel_points: int) -> np.ndarray:
    pad = kernel_points // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.lib.stride_tricks.sliding_window_view(padded, kernel_points)


def _robust_scale(values: np.ndarray, floor: float = 1.0e-3) -> float:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return floor
    median = float(np.median(finite))
    return max(1.4826 * float(np.median(np.abs(finite - median))), floor)


def fit_visible_gr_transfer(
    projected_typewell: np.ndarray,
    observed_gr: np.ndarray,
    visible: np.ndarray,
    sample_step_ft: float,
    cfg: VisibleGRTransferConfig = VisibleGRTransferConfig(),
) -> VisibleGRTransferModel:
    """Fit a candidate-independent FIR observation operator on visible data."""
    projected = np.asarray(projected_typewell, dtype=np.float64)
    observed = np.asarray(observed_gr, dtype=np.float64)
    mask = np.asarray(visible, dtype=bool) & np.isfinite(projected) & np.isfinite(observed)
    if projected.shape != observed.shape or projected.shape != mask.shape:
        raise ValueError("projected_typewell, observed_gr and visible must share shape")
    if mask.sum() < 16:
        raise ValueError("at least 16 finite visible points are required")
    kernel_points = _odd_kernel_points(cfg.kernel_width_ft, sample_step_ft, int(mask.sum()))
    design_signal = _windows(projected, kernel_points)[mask]
    design = np.column_stack([design_signal, np.ones(mask.sum())])
    target = observed[mask]
    gram = design.T @ design
    penalty = np.eye(design.shape[1], dtype=np.float64)
    penalty[-1, -1] = 0.0
    ridge_scale = float(cfg.ridge) * max(float(np.trace(gram[:-1, :-1])) / kernel_points, 1.0)
    coefficients = np.linalg.solve(
        gram + ridge_scale * penalty + 1.0e-8 * np.eye(design.shape[1]),
        design.T @ target,
    )
    kernel = coefficients[:-1]
    offset = float(coefficients[-1])
    fitted = _windows(projected, kernel_points) @ kernel + offset
    residual = observed[mask] - fitted[mask]
    if len(residual) >= 3:
        centered = residual - np.median(residual)
        denominator = float(centered[:-1] @ centered[:-1])
        ar1 = float(centered[1:] @ centered[:-1] / denominator) if denominator > 1.0e-8 else 0.0
    else:
        ar1 = 0.0
    ar1 = float(np.clip(ar1, -0.95, 0.95))
    innovation = residual[1:] - ar1 * residual[:-1] if len(residual) > 1 else residual
    return VisibleGRTransferModel(
        kernel=kernel.astype(np.float32),
        offset=offset,
        residual_ar1=ar1,
        residual_scale=_robust_scale(innovation, floor=0.25),
        sample_step_ft=float(sample_step_ft),
        operator_name="fir_ridge",
        blur_ft=0.0,
    )


def _gaussian_kernel(sigma_ft: float, sample_step_ft: float) -> np.ndarray:
    if sigma_ft <= 0.0:
        return np.ones(1, dtype=np.float64)
    sigma_points = sigma_ft / max(sample_step_ft, 1.0e-6)
    radius = max(1, int(np.ceil(3.0 * sigma_points)))
    axis = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * np.square(axis / sigma_points))
    return kernel / kernel.sum()


def _fit_affine(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 4 or np.std(x) < 1.0e-6:
        return 1.0, float(np.median(y - x))
    design = np.column_stack([x, np.ones(len(x))])
    gain, offset = np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.clip(gain, 0.25, 4.0)), float(offset)


def fit_visible_gr_transfer_gaussian_cv(
    projected_typewell: np.ndarray,
    observed_gr: np.ndarray,
    visible: np.ndarray,
    sample_step_ft: float,
    blur_candidates_ft: tuple[float, ...] = (0.0, 2.0, 4.0, 8.0, 16.0),
    folds: int = 4,
) -> VisibleGRTransferModel:
    """Select a positive Gaussian bandwidth by blocked visible-data CV."""
    projected = np.asarray(projected_typewell, dtype=np.float64)
    observed = np.asarray(observed_gr, dtype=np.float64)
    mask = np.asarray(visible, dtype=bool) & np.isfinite(projected) & np.isfinite(observed)
    indices = np.flatnonzero(mask)
    if projected.shape != observed.shape or projected.shape != mask.shape:
        raise ValueError("projected_typewell, observed_gr and visible must share shape")
    if len(indices) < max(16, 2 * folds):
        raise ValueError("insufficient visible points for blocked CV")
    blocks = [block for block in np.array_split(indices, folds) if len(block)]
    candidates: list[tuple[float, float, np.ndarray]] = []
    for blur_ft in blur_candidates_ft:
        base_kernel = _gaussian_kernel(float(blur_ft), sample_step_ft)
        smoothed = _windows(projected, len(base_kernel)) @ base_kernel
        fold_errors = []
        for validation in blocks:
            training = np.setdiff1d(indices, validation, assume_unique=True)
            gain, offset = _fit_affine(smoothed[training], observed[training])
            residual = gain * smoothed[validation] + offset - observed[validation]
            fold_errors.append(np.median(np.abs(residual)))
        candidates.append((float(np.mean(fold_errors)), float(blur_ft), base_kernel))
    _, blur_ft, base_kernel = min(candidates, key=lambda item: (item[0], item[1]))
    smoothed = _windows(projected, len(base_kernel)) @ base_kernel
    gain, offset = _fit_affine(smoothed[indices], observed[indices])
    kernel = gain * base_kernel
    fitted = _windows(projected, len(kernel)) @ kernel + offset
    residual = observed[indices] - fitted[indices]
    centered = residual - np.median(residual)
    denominator = float(centered[:-1] @ centered[:-1]) if len(centered) > 1 else 0.0
    ar1 = float(centered[1:] @ centered[:-1] / denominator) if denominator > 1.0e-8 else 0.0
    ar1 = float(np.clip(ar1, -0.95, 0.95))
    innovation = residual[1:] - ar1 * residual[:-1] if len(residual) > 1 else residual
    return VisibleGRTransferModel(
        kernel=kernel.astype(np.float32),
        offset=offset,
        residual_ar1=ar1,
        residual_scale=_robust_scale(innovation, floor=0.25),
        sample_step_ft=float(sample_step_ft),
        operator_name="gaussian_cv",
        blur_ft=blur_ft,
    )


def apply_visible_gr_transfer(projected: Tensor, model: VisibleGRTransferModel) -> Tensor:
    if projected.ndim == 1:
        projected = projected[None]
    if projected.ndim != 2:
        raise ValueError("projected must have shape [curves, points]")
    kernel = torch.as_tensor(model.kernel, device=projected.device, dtype=projected.dtype)
    pad = kernel.numel() // 2
    filtered = F.conv1d(
        F.pad(projected[:, None], (pad, pad), mode="replicate"),
        kernel[None, None],
    )[:, 0]
    return filtered + float(model.offset)


def _smooth(values: Tensor, points: int) -> Tensor:
    points = max(1, int(points) | 1)
    maximum = values.shape[-1] if values.shape[-1] % 2 else values.shape[-1] - 1
    points = min(points, max(maximum, 1))
    if points <= 1:
        return values
    pad = points // 2
    return F.avg_pool1d(
        F.pad(values[:, None], (pad, pad), mode="replicate"), points, stride=1
    )[:, 0]


def _huber_point(residual: Tensor, delta: float) -> Tensor:
    absolute = residual.abs()
    return torch.where(
        absolute <= delta,
        0.5 * residual.square(),
        delta * (absolute - 0.5 * delta),
    )


@torch.inference_mode()
def visible_transfer_log_likelihood_ratio(
    observed_gr: Tensor,
    candidate_projected: Tensor,
    reference_projected: Tensor,
    prediction_start: int,
    model: VisibleGRTransferModel,
    candidate_tvt: Tensor,
    reference_tvt: Tensor,
    prior_sigma_tvt: Tensor,
    cfg: VisibleGRTransferConfig = VisibleGRTransferConfig(),
) -> dict[str, Tensor]:
    """Return data likelihood gains and soft spatial posterior scores."""
    if candidate_projected.ndim != 2 or candidate_tvt.shape != candidate_projected.shape:
        raise ValueError("candidate signals and TVT must share shape [curves, points]")
    if reference_projected.shape != observed_gr.shape or reference_tvt.shape != observed_gr.shape:
        raise ValueError("reference and observed arrays must share shape [points]")
    if prior_sigma_tvt.shape != observed_gr.shape:
        raise ValueError("prior_sigma_tvt must have shape [points]")
    if not 1 <= prediction_start < observed_gr.numel() - 2:
        raise ValueError("prediction_start must leave visible and predicted samples")

    candidate_prediction = apply_visible_gr_transfer(candidate_projected, model)
    reference_prediction = apply_visible_gr_transfer(reference_projected, model)[0]
    observed = observed_gr[None]
    total_weight = max(float(sum(cfg.scale_weights)), 1.0e-6)
    residual_gain = torch.zeros(candidate_projected.shape[0], device=observed_gr.device)
    derivative_gain = torch.zeros_like(residual_gain)
    for scale_ft, weight in zip(cfg.scales_ft, cfg.scale_weights):
        points = max(1, int(round(float(scale_ft) / max(model.sample_step_ft, 1.0e-6))))
        observed_s = _smooth(observed, points)[0]
        candidate_s = _smooth(candidate_prediction, points)
        reference_s = _smooth(reference_prediction[None], points)[0]
        visible_residual = observed_s[:prediction_start] - reference_s[:prediction_start]
        scale = max(_robust_scale(visible_residual.detach().cpu().numpy(), floor=0.25), 0.25)

        candidate_residual = (observed_s[None, prediction_start:] - candidate_s[:, prediction_start:]) / scale
        reference_residual = (observed_s[prediction_start:] - reference_s[prediction_start:]) / scale
        if points == 1:
            phi = float(model.residual_ar1)
            candidate_residual[:, 1:] -= phi * candidate_residual[:, :-1].clone()
            reference_residual[1:] -= phi * reference_residual[:-1].clone()
            innovation_scale = max(float(model.residual_scale) / scale, 0.25)
            candidate_residual /= innovation_scale
            reference_residual /= innovation_scale
        residual_gain += float(weight) * (
            _huber_point(reference_residual, cfg.huber_delta).mean()
            - _huber_point(candidate_residual, cfg.huber_delta).mean(dim=-1)
        ) / total_weight

        observed_d = torch.diff(observed_s[prediction_start:]) / scale
        candidate_d = torch.diff(candidate_s[:, prediction_start:], dim=-1) / scale
        reference_d = torch.diff(reference_s[prediction_start:]) / scale
        derivative_gain += float(weight) * (
            _huber_point(observed_d - reference_d, cfg.huber_delta).mean()
            - _huber_point(observed_d[None] - candidate_d, cfg.huber_delta).mean(dim=-1)
        ) / total_weight

    correction = candidate_tvt[:, prediction_start:] - reference_tvt[None, prediction_start:]
    sigma = prior_sigma_tvt[prediction_start:].clamp_min(1.0e-3)
    displacement = 0.5 * (correction / sigma[None]).square().mean(dim=-1)
    rate = torch.diff(correction, dim=-1) / max(model.sample_step_ft, 1.0e-6)
    rate_cost = 0.5 * (
        rate / max(float(cfg.spatial_rate_scale), 1.0e-6)
    ).square().mean(dim=-1)
    spatial_cost = 0.75 * displacement + 0.25 * rate_cost
    data_gain = residual_gain + float(cfg.derivative_weight) * derivative_gain
    return {
        "transfer_residual_gain": residual_gain,
        "transfer_derivative_gain": derivative_gain,
        "transfer_data_gain": data_gain,
        "transfer_spatial_cost": spatial_cost,
        "transfer_posterior_025": data_gain - 0.25 * spatial_cost,
        "transfer_posterior_050": data_gain - 0.50 * spatial_cost,
        "transfer_posterior_100": data_gain - spatial_cost,
        "predicted_gr": candidate_prediction,
        "reference_predicted_gr": reference_prediction,
    }


__all__ = [
    "VisibleGRTransferConfig",
    "VisibleGRTransferModel",
    "apply_visible_gr_transfer",
    "fit_visible_gr_transfer",
    "fit_visible_gr_transfer_gaussian_cv",
    "visible_transfer_log_likelihood_ratio",
]
