"""Canonical 1D GR denoising conditioned only by the visible Typewell prefix."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.reference_calibrated_typewell_model import (
    DegradationEncoder1d,
    ReferenceCalibratedDenoiser1d,
    sample_typewell,
)
from models.reference_calibrated_typewell_training import (
    derivative_loss,
    heteroscedastic_denoising_loss,
    multiscale_reconstruction_loss,
)


@dataclass(frozen=True)
class CanonicalSignalDenoiserConfig:
    channels: tuple[int, ...] = (32, 64, 128, 256)
    degradation_dim: int = 64
    degradation_local_channels: int = 16


@dataclass(frozen=True)
class CanonicalSignalLossConfig:
    signal_weight: float = 1.0
    uncertainty_weight: float = 0.05
    derivative_weight: float = 0.25
    multiscale_weight: float = 0.25
    identity_weight: float = 0.10
    shape_weight: float = 0.0
    amplitude_weight: float = 0.0
    huber_beta: float = 0.25
    multiscale_windows: tuple[int, ...] = (1, 2, 4, 8, 16)


def _masked_shape_losses(
    prediction: Tensor, target: Tensor, mask: Tensor | None
) -> tuple[Tensor, Tensor]:
    """Measure centered waveform correlation and standard-deviation fidelity."""
    weights = torch.ones_like(target) if mask is None else mask.to(target.dtype)
    count = weights.sum(dim=-1).clamp_min(1.0)
    prediction_mean = (prediction * weights).sum(dim=-1) / count
    target_mean = (target * weights).sum(dim=-1) / count
    prediction_centered = (prediction - prediction_mean.unsqueeze(-1)) * weights
    target_centered = (target - target_mean.unsqueeze(-1)) * weights
    prediction_var = prediction_centered.square().sum(dim=-1) / count
    target_var = target_centered.square().sum(dim=-1) / count
    covariance = (prediction_centered * target_centered).sum(dim=-1) / count
    correlation = covariance / (prediction_var * target_var).clamp_min(1.0e-8).sqrt()
    valid_shape = target_var > 1.0e-6
    valid_weights = valid_shape.to(correlation.dtype)
    shape = ((1.0 - correlation) * valid_weights).sum() / valid_weights.sum().clamp_min(1.0)
    amplitude = F.smooth_l1_loss(
        prediction_var.clamp_min(1.0e-8).sqrt(),
        target_var.clamp_min(1.0e-8).sqrt(),
        beta=0.10,
    )
    return shape, amplitude


def _as_channel(signal: Tensor, name: str) -> Tensor:
    if signal.ndim == 2:
        signal = signal.unsqueeze(1)
    if signal.ndim != 3 or signal.shape[1] != 1:
        raise ValueError(f"{name} must have shape [B,N] or [B,1,N]")
    return signal


class CanonicalSignalDenoiser(nn.Module):
    """Map observed horizontal GR to the clear Typewell reading along MD.

    Hidden TVT positions are never consumed. The Typewell is sampled only at
    positions marked visible, yielding a degradation-calibration prefix.
    """

    def __init__(self, config: CanonicalSignalDenoiserConfig | None = None) -> None:
        super().__init__()
        self.config = config or CanonicalSignalDenoiserConfig()
        cfg = self.config
        self.degradation_encoder = DegradationEncoder1d(
            global_dim=cfg.degradation_dim,
            local_channels=cfg.degradation_local_channels,
        )
        self.signal_denoiser = ReferenceCalibratedDenoiser1d(
            channels=cfg.channels,
            condition_dim=cfg.degradation_dim,
            local_channels=cfg.degradation_local_channels,
        )

    def forward(
        self,
        horizontal_gr: Tensor,
        typewell_gr: Tensor,
        visible_position: Tensor,
        visible_mask: Tensor,
    ) -> dict[str, Tensor]:
        observed = _as_channel(horizontal_gr, "horizontal_gr")
        typewell = _as_channel(typewell_gr, "typewell_gr")
        if visible_position.ndim != 2 or visible_position.shape != observed.shape[:1] + observed.shape[2:]:
            raise ValueError("visible_position must have shape [B,N_MD]")
        mask = _as_channel(visible_mask, "visible_mask").to(observed.dtype).clamp(0.0, 1.0)
        if mask.shape != observed.shape:
            raise ValueError("visible_mask must follow the MD shape of horizontal_gr")

        visible_canonical = sample_typewell(typewell, visible_position) * mask
        global_code, local_code = self.degradation_encoder(
            observed, visible_canonical, mask
        )
        prediction, log_variance = self.signal_denoiser(
            observed, global_code, local_code
        )
        return {
            "predicted_gr": prediction[:, 0],
            "log_variance": log_variance[:, 0],
            "visible_canonical_gr": visible_canonical[:, 0],
            "degradation_global": global_code,
            "degradation_local": local_code,
        }


def canonical_signal_objective(
    output: dict[str, Tensor],
    target_gr: Tensor,
    config: CanonicalSignalLossConfig | None = None,
    identity_output: dict[str, Tensor] | None = None,
    supervision_mask: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Supervise only the predicted canonical GR signal."""
    cfg = config or CanonicalSignalLossConfig()
    prediction = _as_channel(output["predicted_gr"], "predicted_gr").float()
    target = _as_channel(target_gr, "target_gr").float()
    log_variance = _as_channel(output["log_variance"], "log_variance").float()
    if prediction.shape != target.shape:
        raise ValueError("predicted_gr and target_gr must have identical shapes")
    mask = None if supervision_mask is None else _as_channel(supervision_mask, "supervision_mask")

    pointwise = F.smooth_l1_loss(
        prediction, target, beta=float(cfg.huber_beta), reduction="none"
    )
    if mask is None:
        signal = pointwise.mean()
    else:
        weights = mask.to(pointwise.dtype)
        signal = (pointwise * weights).sum() / weights.sum().clamp_min(1.0)
    uncertainty = heteroscedastic_denoising_loss(
        prediction, log_variance, target, mask
    )
    derivative = derivative_loss(prediction, target, mask)
    multiscale = multiscale_reconstruction_loss(
        prediction,
        target,
        mask,
        scales=cfg.multiscale_windows,
    )
    shape, amplitude = _masked_shape_losses(prediction, target, mask)
    identity = prediction.new_zeros(())
    if identity_output is not None:
        identity_prediction = _as_channel(
            identity_output["predicted_gr"], "identity_predicted_gr"
        ).float()
        identity = F.smooth_l1_loss(
            identity_prediction,
            target[: identity_prediction.shape[0]],
            beta=float(cfg.huber_beta),
        )

    total = (
        float(cfg.signal_weight) * signal
        + float(cfg.uncertainty_weight) * uncertainty
        + float(cfg.derivative_weight) * derivative
        + float(cfg.multiscale_weight) * multiscale
        + float(cfg.identity_weight) * identity
        + float(cfg.shape_weight) * shape
        + float(cfg.amplitude_weight) * amplitude
    )
    squared = (prediction - target).square()
    if mask is None:
        rmse = squared.mean().sqrt()
    else:
        weights = mask.to(squared.dtype)
        rmse = ((squared * weights).sum() / weights.sum().clamp_min(1.0)).sqrt()
    return total, {
        "signal_loss": signal,
        "uncertainty_loss": uncertainty,
        "derivative_loss": derivative,
        "multiscale_loss": multiscale,
        "identity_loss": identity,
        "shape_loss": shape,
        "amplitude_loss": amplitude,
        "signal_rmse": rmse,
    }


__all__ = [
    "CanonicalSignalDenoiser",
    "CanonicalSignalDenoiserConfig",
    "CanonicalSignalLossConfig",
    "canonical_signal_objective",
]
