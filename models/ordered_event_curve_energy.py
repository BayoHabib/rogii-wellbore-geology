"""Inference-safe ordered motif energy for projected Typewell curves."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class OrderedEventEnergyConfig:
    scales_ft: tuple[float, ...] = (8.0, 32.0, 128.0)
    scale_weights: tuple[float, ...] = (0.25, 0.45, 0.30)
    block_ft: float = 128.0
    direction_weight: float = 0.45
    event_weight: float = 0.35
    block_weight: float = 0.20
    direction_temperature: float = 0.5


def _smooth_rows(values: Tensor, kernel: int) -> Tensor:
    if kernel <= 1:
        return values
    maximum = values.shape[-1] if values.shape[-1] % 2 else values.shape[-1] - 1
    kernel = min(kernel | 1, max(maximum, 1))
    pad = kernel // 2
    return F.avg_pool1d(
        F.pad(values[:, None], (pad, pad), mode="replicate"), kernel, stride=1
    )[:, 0]


def _robust_scale(values: Tensor) -> Tensor:
    median = values.median()
    return (1.4826 * (values - median).abs().median()).clamp_min(1.0e-4)


def _block_means(values: Tensor, block_points: int) -> Tensor:
    blocks = []
    for start in range(0, values.shape[-1], block_points):
        stop = min(start + block_points, values.shape[-1])
        if stop - start >= 2:
            blocks.append(values[..., start:stop].mean(dim=-1))
    if not blocks:
        return values.mean(dim=-1, keepdim=True)
    return torch.stack(blocks, dim=-1)


@torch.inference_mode()
def ordered_event_curve_energy(
    observed: Tensor,
    candidate_projected: Tensor,
    reference_projected: Tensor,
    sample_step_ft: float,
    cfg: OrderedEventEnergyConfig = OrderedEventEnergyConfig(),
) -> dict[str, Tensor]:
    """Compare ordered trends/events relative to an inference-safe reference."""
    if observed.ndim != 1 or candidate_projected.ndim != 2:
        raise ValueError("observed must be [points] and candidates [curves, points]")
    count, points = candidate_projected.shape
    if reference_projected.shape != observed.shape or points != observed.numel():
        raise ValueError("reference and candidate signals must share the observed length")
    if len(cfg.scales_ft) != len(cfg.scale_weights):
        raise ValueError("scales_ft and scale_weights must have equal length")

    direction_gain = torch.zeros(count, device=observed.device)
    magnitude_gain = torch.zeros_like(direction_gain)
    block_gain = torch.zeros_like(direction_gain)
    total_weight = max(float(sum(cfg.scale_weights)), 1.0e-6)
    block_points = max(2, int(round(float(cfg.block_ft) / max(sample_step_ft, 1.0e-6))))

    for scale_ft, weight in zip(cfg.scales_ft, cfg.scale_weights):
        kernel = max(1, int(round(float(scale_ft) / max(sample_step_ft, 1.0e-6))))
        obs_s = _smooth_rows(observed[None], kernel)[0]
        cand_s = _smooth_rows(candidate_projected, kernel)
        ref_s = _smooth_rows(reference_projected[None], kernel)[0]
        obs_d = torch.diff(obs_s)
        cand_d = torch.diff(cand_s, dim=-1)
        ref_d = torch.diff(ref_s)
        derivative_scale = _robust_scale(obs_d)

        obs_direction = torch.tanh(obs_d / (derivative_scale * cfg.direction_temperature))
        cand_direction = torch.tanh(cand_d / (derivative_scale * cfg.direction_temperature))
        ref_direction = torch.tanh(ref_d / (derivative_scale * cfg.direction_temperature))
        direction_gain += float(weight) * (
            (ref_direction - obs_direction).square().mean()
            - (cand_direction - obs_direction[None]).square().mean(dim=-1)
        ) / total_weight

        obs_event = obs_d.abs() / derivative_scale
        cand_event = cand_d.abs() / derivative_scale
        ref_event = ref_d.abs() / derivative_scale
        magnitude_gain += float(weight) * (
            (ref_event - obs_event).square().mean()
            - (cand_event - obs_event[None]).square().mean(dim=-1)
        ) / total_weight

        obs_blocks = _block_means(obs_s, block_points)
        cand_blocks = _block_means(cand_s, block_points)
        ref_blocks = _block_means(ref_s, block_points)
        block_scale = _robust_scale(obs_blocks)
        block_gain += float(weight) * (
            (ref_blocks - obs_blocks).square().mean()
            - (cand_blocks - obs_blocks[None]).square().mean(dim=-1)
        ) / (total_weight * block_scale.square())

    score = (
        float(cfg.direction_weight) * direction_gain
        + float(cfg.event_weight) * magnitude_gain
        + float(cfg.block_weight) * block_gain
    )
    reference_index = torch.argmin(
        torch.mean(torch.abs(candidate_projected - reference_projected[None]), dim=-1)
    )
    score = score - score[reference_index]
    return {
        "event_direction_gain": direction_gain,
        "event_magnitude_gain": magnitude_gain,
        "event_block_gain": block_gain,
        "event_score": score,
        "reference_index": reference_index,
    }


__all__ = ["OrderedEventEnergyConfig", "ordered_event_curve_energy"]
