"""Losses and staged optimization for the reference-calibrated matcher."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.reference_calibrated_typewell_model import (
    ReferenceCalibratedTypewellModel,
    sample_typewell,
)


class TrainingPhase(str, Enum):
    CALIBRATION = "calibration"
    DENOISER = "denoiser"
    MATCHER = "matcher"
    JOINT = "joint"


@dataclass(frozen=True)
class ReferenceCalibratedLossConfig:
    denoising: float = 1.0
    derivative: float = 0.25
    multiscale: float = 0.25
    identity: float = 0.10
    position: float = 1.0
    coherence: float = 0.50
    transition: float = 0.10
    forward: float = 0.50
    transition_radius: int = 8
    transition_sigma: float = 1.5
    transition_tail_sigma: float = 4.0
    transition_tail_weight: float = 0.15
    epsilon: float = 1.0e-8


def _as_rows(mask: Tensor | None, reference: Tensor) -> Tensor:
    if mask is None:
        return torch.ones(reference.shape[:2], dtype=reference.dtype, device=reference.device)
    if mask.ndim == 3:
        mask = mask[:, 0]
    return mask.to(dtype=reference.dtype)


def _masked_mean(values: Tensor, mask: Tensor | None, epsilon: float = 1.0e-8) -> Tensor:
    if mask is None:
        return values.mean()
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(1)
    mask = mask.to(dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(epsilon)


def continuous_position_cross_entropy(
    logits: Tensor,
    target_position: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    """Cross-entropy for a continuous target using its two adjacent bins."""
    if logits.ndim != 3 or target_position.shape != logits.shape[:2]:
        raise ValueError("expected logits [B,N,M] and target_position [B,N]")
    maximum = logits.shape[-1] - 1
    target = target_position.clamp(0.0, float(maximum))
    lower = torch.floor(target).long()
    upper = torch.clamp(lower + 1, max=maximum)
    fraction = target - lower.to(target.dtype)
    fraction = torch.where(lower == upper, torch.zeros_like(fraction), fraction)
    log_probabilities = F.log_softmax(logits, dim=-1)
    lower_logp = torch.gather(log_probabilities, -1, lower.unsqueeze(-1)).squeeze(-1)
    upper_logp = torch.gather(log_probabilities, -1, upper.unsqueeze(-1)).squeeze(-1)
    loss = -(1.0 - fraction) * lower_logp - fraction * upper_logp
    return _masked_mean(loss, _as_rows(mask, loss))


def heteroscedastic_denoising_loss(
    prediction: Tensor,
    log_variance: Tensor,
    target: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    log_variance = log_variance.clamp(-8.0, 4.0)
    nll = 0.5 * ((prediction - target).square() * torch.exp(-log_variance) + log_variance)
    return _masked_mean(nll, mask)


def derivative_loss(prediction: Tensor, target: Tensor, mask: Tensor | None = None) -> Tensor:
    error = (torch.diff(prediction, dim=-1) - torch.diff(target, dim=-1)).abs()
    derivative_mask = None
    if mask is not None:
        if mask.ndim == 2:
            mask = mask.unsqueeze(1)
        derivative_mask = mask[..., 1:] * mask[..., :-1]
    return _masked_mean(error, derivative_mask)


def multiscale_reconstruction_loss(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor | None = None,
    scales: tuple[int, ...] = (1, 2, 4, 8),
) -> Tensor:
    losses: list[Tensor] = []
    for scale in scales:
        if scale == 1:
            pred_scale, target_scale = prediction, target
            mask_scale = mask
        else:
            pred_scale = F.avg_pool1d(prediction, scale, stride=scale, ceil_mode=True)
            target_scale = F.avg_pool1d(target, scale, stride=scale, ceil_mode=True)
            mask_scale = None
            if mask is not None:
                mask_3d = mask.unsqueeze(1) if mask.ndim == 2 else mask
                mask_scale = F.avg_pool1d(mask_3d.float(), scale, stride=scale, ceil_mode=True)
        losses.append(_masked_mean((pred_scale - target_scale).abs(), mask_scale))
    return torch.stack(losses).mean()


def forward_observation_nll(
    reconstruction: Tensor,
    observation: Tensor,
    noise_scale: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    scale = noise_scale.clamp_min(1.0e-4)[:, None, None]
    nll = 0.5 * ((reconstruction - observation).square() / scale.square()) + torch.log(scale)
    return _masked_mean(nll, mask)


def symmetric_transition_loss(
    probabilities: Tensor,
    mask: Tensor | None,
    radius: int,
    sigma: float,
    tail_sigma: float,
    tail_weight: float,
    epsilon: float = 1.0e-8,
) -> Tensor:
    """Banded symmetric path likelihood; reversals and plateaus remain valid."""
    if probabilities.ndim != 3:
        raise ValueError("probabilities must have shape [B,N_MD,N_TVT]")
    radius = int(radius)
    offsets = torch.arange(-radius, radius + 1, device=probabilities.device, dtype=probabilities.dtype)
    core = torch.exp(-0.5 * (offsets / max(float(sigma), 1.0e-3)).square())
    tail = torch.exp(-0.5 * (offsets / max(float(tail_sigma), 1.0e-3)).square())
    kernel = ((1.0 - tail_weight) * core + tail_weight * tail)
    kernel = (kernel / kernel.sum()).view(1, 1, -1)

    previous = probabilities[:, :-1].reshape(-1, 1, probabilities.shape[-1])
    predicted_next = F.conv1d(previous, kernel, padding=radius)
    predicted_next = predicted_next / predicted_next.sum(dim=-1, keepdim=True).clamp_min(epsilon)
    following = probabilities[:, 1:].reshape_as(predicted_next)
    overlap = (predicted_next * following).sum(dim=-1).reshape(probabilities.shape[0], -1)
    transition_mask = None
    if mask is not None:
        rows = _as_rows(mask, overlap)
        transition_mask = rows[:, :-1] * rows[:, 1:]
    return _masked_mean(-torch.log(overlap.clamp_min(epsilon)), transition_mask)


def configure_training_phase(model: ReferenceCalibratedTypewellModel, phase: TrainingPhase | str) -> None:
    phase = TrainingPhase(phase)
    enabled = {
        TrainingPhase.CALIBRATION: {"degradation_encoder", "appearance_model"},
        TrainingPhase.DENOISER: {"denoiser"},
        TrainingPhase.MATCHER: {"horizontal_encoder", "typewell_encoder", "log_temperature"},
        TrainingPhase.JOINT: {
            "degradation_encoder",
            "denoiser",
            "horizontal_encoder",
            "typewell_encoder",
            "appearance_model",
            "log_temperature",
        },
    }[phase]
    for name, parameter in model.named_parameters():
        root = name.split(".", 1)[0]
        parameter.requires_grad_(root in enabled)


def build_phase_optimizer(
    model: ReferenceCalibratedTypewellModel,
    phase: TrainingPhase | str,
    learning_rate: float,
    weight_decay: float = 1.0e-4,
) -> torch.optim.Optimizer:
    phase = TrainingPhase(phase)
    configure_training_phase(model, phase)
    physical_names = {"degradation_encoder", "appearance_model"}
    primary: list[nn.Parameter] = []
    physical: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (physical if name.split(".", 1)[0] in physical_names else primary).append(parameter)
    groups = []
    if primary:
        groups.append({"params": primary, "lr": learning_rate, "name": "primary"})
    if physical:
        multiplier = 0.1 if phase is TrainingPhase.JOINT else 1.0
        groups.append({"params": physical, "lr": multiplier * learning_rate, "name": "physical"})
    if not groups:
        raise RuntimeError(f"phase {phase.value} has no trainable parameters")
    return torch.optim.AdamW(groups, lr=learning_rate, weight_decay=weight_decay)


def forward_training_phase(
    model: ReferenceCalibratedTypewellModel,
    batch: Mapping[str, Tensor],
    phase: TrainingPhase | str,
) -> dict[str, Tensor]:
    """Run only the branches required by a phase where possible."""
    phase = TrainingPhase(phase)
    horizontal = batch["h_gr"].unsqueeze(1)
    typewell = batch["t_gr"].unsqueeze(1)
    path = batch["path"]
    visible_mask = batch["visible_mask"].unsqueeze(1)
    visible_position = batch.get("visible_position", path * batch["visible_mask"])
    global_code, local_code = model.encode_degradation(
        horizontal, typewell, visible_position, visible_mask
    )

    if phase is TrainingPhase.CALIBRATION:
        clean = batch["clean_gr"].unsqueeze(1)
        reconstruction, appearance = model.appearance_model(clean, global_code, local_code)
        return {
            "calibration_reconstruction": reconstruction,
            "degradation_global": global_code,
            "degradation_local": local_code,
            **appearance,
        }

    denoised, log_variance = model.denoiser(horizontal, global_code, local_code)
    identity_prediction = None
    if phase in (TrainingPhase.DENOISER, TrainingPhase.JOINT):
        zero_global = torch.zeros_like(global_code)
        zero_local = torch.zeros_like(local_code)
        identity_prediction, _ = model.denoiser(batch["clean_gr"].unsqueeze(1), zero_global, zero_local)
    if phase is TrainingPhase.DENOISER:
        return {
            "denoised_gr": denoised,
            "denoising_log_variance": log_variance,
            "identity_prediction": identity_prediction,
        }
    matching = model.match_denoised(denoised, typewell, visible_position, visible_mask)
    result = {
        "denoised_gr": denoised,
        "denoising_log_variance": log_variance,
        "degradation_global": global_code,
        "degradation_local": local_code,
        **matching,
    }
    if phase is TrainingPhase.JOINT:
        result["identity_prediction"] = identity_prediction
        reconstruction, appearance = model.appearance_model(
            matching["canonical_readout"], global_code, local_code
        )
        result["reconstructed_observation"] = reconstruction
        result.update(appearance)
    return result


def compute_phase_losses(
    output: Mapping[str, Tensor],
    batch: Mapping[str, Tensor],
    phase: TrainingPhase | str,
    config: ReferenceCalibratedLossConfig | None = None,
) -> dict[str, Tensor]:
    phase = TrainingPhase(phase)
    cfg = config or ReferenceCalibratedLossConfig()
    horizontal = batch["h_gr"].unsqueeze(1)
    clean = batch["clean_gr"].unsqueeze(1)
    visible = batch["visible_mask"]
    future = 1.0 - visible
    losses: dict[str, Tensor] = {}

    if phase is TrainingPhase.CALIBRATION:
        losses["forward"] = forward_observation_nll(
            output["calibration_reconstruction"], horizontal, output["appearance_noise_scale"]
        )
        losses["total"] = losses["forward"]
        return losses

    if phase in (TrainingPhase.DENOISER, TrainingPhase.JOINT):
        losses["denoising"] = heteroscedastic_denoising_loss(
            output["denoised_gr"], output["denoising_log_variance"], clean
        )
        losses["derivative"] = derivative_loss(output["denoised_gr"], clean)
        losses["multiscale"] = multiscale_reconstruction_loss(output["denoised_gr"], clean)
        if "identity_prediction" in output:
            losses["identity"] = (output["identity_prediction"] - clean).abs().mean()

    if phase in (TrainingPhase.MATCHER, TrainingPhase.JOINT):
        losses["position"] = continuous_position_cross_entropy(
            output["position_logits"], batch["path"], future
        )
        losses["coherence"] = _masked_mean(
            (output["canonical_readout"] - clean).abs(), future
        )
        losses["transition"] = symmetric_transition_loss(
            output["position_probabilities"],
            future,
            cfg.transition_radius,
            cfg.transition_sigma,
            cfg.transition_tail_sigma,
            cfg.transition_tail_weight,
            cfg.epsilon,
        )
    if phase is TrainingPhase.JOINT:
        losses["forward"] = forward_observation_nll(
            output["reconstructed_observation"], horizontal, output["appearance_noise_scale"]
        )

    weights = {
        "denoising": cfg.denoising,
        "derivative": cfg.derivative,
        "multiscale": cfg.multiscale,
        "identity": cfg.identity,
        "position": cfg.position,
        "coherence": cfg.coherence,
        "transition": cfg.transition,
        "forward": cfg.forward,
    }
    losses["total"] = sum(weights[name] * value for name, value in losses.items())
    return losses


__all__ = [
    "ReferenceCalibratedLossConfig",
    "TrainingPhase",
    "build_phase_optimizer",
    "compute_phase_losses",
    "configure_training_phase",
    "continuous_position_cross_entropy",
    "derivative_loss",
    "forward_observation_nll",
    "forward_training_phase",
    "heteroscedastic_denoising_loss",
    "multiscale_reconstruction_loss",
    "symmetric_transition_loss",
]
