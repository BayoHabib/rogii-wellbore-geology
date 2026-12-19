from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor

from .data import WellBatch
from .losses import (
    kinematic_consistency_loss,
    local_state_cross_entropy,
    masked_huber_loss,
)
from .model import ContextualTVTModel


@dataclass
class TrainingOutput:
    total_loss: Tensor
    losses: Mapping[str, Tensor]
    expected_tvt: Tensor
    expected_speed: Tensor


def nearest_grid_indices(values: Tensor, grid: Tensor) -> Tensor:
    """values [B,N], grid [B,M] -> indices [B,N]."""
    return (
        values[:, :, None] - grid[:, None, :]
    ).abs().argmin(dim=-1)


def target_speed(tvt_true: Tensor, md: Tensor) -> Tensor:
    delta_tvt = tvt_true[:, 1:] - tvt_true[:, :-1]
    delta_md = (md[:, 1:] - md[:, :-1]).clamp_min(1e-6)
    velocity = delta_tvt / delta_md
    return torch.cat([velocity, velocity[:, -1:]], dim=1)


def compute_supervised_losses(
    model: ContextualTVTModel,
    batch: WellBatch,
    tvt_true: Tensor,
    speed_grid: Tensor,
    weights: Mapping[str, float] | None = None,
) -> TrainingOutput:
    """La cible entre ici, hors du modèle, uniquement pour la loss."""
    if weights is None:
        weights = {
            "state_ce": 1.0,
            "tvt": 1.0,
            "speed": 0.4,
            "kinematic": 0.2,
        }
    if tvt_true.shape != batch.md.shape:
        raise ValueError("tvt_true doit avoir la forme [B,N].")

    local = model.local_potentials(batch, speed_grid)
    b, n, m, k = local.scores.shape
    future_mask = ~batch.observed_mask.bool()

    true_speed = target_speed(tvt_true, batch.md)
    true_j = nearest_grid_indices(tvt_true, batch.tvt_type)
    true_k = (
        true_speed[:, :, None]
        - speed_grid[None, None, :].to(true_speed)
    ).abs().argmin(dim=-1)

    state_ce = local_state_cross_entropy(
        local.scores,
        true_j,
        true_k,
        future_mask,
    )

    probabilities = torch.softmax(
        local.scores.reshape(b, n, m * k), dim=-1
    ).reshape(b, n, m, k)
    p_tvt = probabilities.sum(dim=-1)
    p_speed = probabilities.sum(dim=-2)
    expected_tvt = (
        p_tvt * batch.tvt_type[:, None, :]
    ).sum(dim=-1)
    expected_speed = (
        p_speed * speed_grid[None, None, :].to(p_speed)
    ).sum(dim=-1)

    tvt_loss = masked_huber_loss(
        expected_tvt, tvt_true, future_mask, delta=1.0
    )
    speed_loss = masked_huber_loss(
        expected_speed, true_speed, future_mask, delta=0.1
    )
    kinematic = kinematic_consistency_loss(
        expected_tvt,
        expected_speed,
        batch.md,
        future_mask,
    )

    losses = {
        "state_ce": state_ce,
        "tvt": tvt_loss,
        "speed": speed_loss,
        "kinematic": kinematic,
    }
    total = sum(float(weights[name]) * value for name, value in losses.items())
    return TrainingOutput(total, losses, expected_tvt, expected_speed)
