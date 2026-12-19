from __future__ import annotations

import torch
from torch import Tensor
import torch.nn.functional as F


def masked_huber_loss(
    prediction: Tensor,
    target: Tensor,
    mask: Tensor,
    delta: float = 1.0,
) -> Tensor:
    if prediction.shape != target.shape or mask.shape != target.shape:
        raise ValueError("prediction, target et mask doivent avoir la même forme.")
    values = F.huber_loss(
        prediction,
        target,
        reduction="none",
        delta=delta,
    )
    weights = mask.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def local_state_cross_entropy(
    scores: Tensor,
    true_tvt_indices: Tensor,
    true_speed_indices: Tensor,
    mask: Tensor,
) -> Tensor:
    """Supervision du matcher sur l'état vrai (j,k)."""
    b, n, m, k = scores.shape
    flat_scores = scores.reshape(b * n, m * k)
    target = (
        true_tvt_indices * k + true_speed_indices
    ).reshape(-1)
    valid = mask.reshape(-1).bool()
    if not torch.any(valid):
        return scores.sum() * 0.0
    return F.cross_entropy(flat_scores[valid], target[valid])


def kinematic_consistency_loss(
    tvt: Tensor,
    speed: Tensor,
    md: Tensor,
    mask: Tensor,
) -> Tensor:
    """TVT_{i+1}-TVT_i ≈ v_i ΔMD_i."""
    delta_tvt = tvt[:, 1:] - tvt[:, :-1]
    delta_md = md[:, 1:] - md[:, :-1]
    residual = delta_tvt - speed[:, :-1] * delta_md
    valid = mask[:, 1:] & mask[:, :-1]
    weights = valid.to(residual.dtype)
    return (residual.square() * weights).sum() / weights.sum().clamp_min(1.0)
