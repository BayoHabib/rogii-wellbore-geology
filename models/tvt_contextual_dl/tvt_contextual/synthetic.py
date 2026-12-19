from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor

from .data import WellBatch
from .matching import sample_uniform_sequence


def make_synthetic_batch(
    batch_size: int = 2,
    n_horizontal: int = 64,
    n_type: int = 121,
    anchor_index: int = 15,
    device: str | torch.device = "cpu",
) -> tuple[WellBatch, Tensor, Tensor]:
    """Données contrôlées avec un retournement après l'ancre.

    Returns
    -------
    batch : entrées sans TVT_true
    tvt_true : cible séparée [B,N]
    speed_true : vitesse vraie [B,N]
    """
    dtype = torch.float32
    md = torch.arange(n_horizontal, dtype=dtype, device=device)
    md = md[None, :].repeat(batch_size, 1)

    tvt_type = torch.linspace(-15.0, 15.0, n_type, device=device)
    tvt_type = tvt_type[None, :].repeat(batch_size, 1)
    base_gr = (
        70.0
        + 18.0 * torch.sin(0.85 * tvt_type)
        + 9.0 * torch.sin(2.3 * tvt_type + 0.4)
        + 6.0 * torch.cos(4.1 * tvt_type - 0.2)
    )

    speed_true = torch.zeros(batch_size, n_horizontal, device=device)
    speed_true[:, :30] = 0.25
    speed_true[:, 30:48] = -0.25
    speed_true[:, 48:] = 0.0

    tvt_true = torch.empty(batch_size, n_horizontal, device=device)
    tvt_true[:, 0] = -8.0
    for i in range(1, n_horizontal):
        tvt_true[:, i] = (
            tvt_true[:, i - 1]
            + speed_true[:, i - 1] * (md[:, i] - md[:, i - 1])
        )

    sampled, valid = sample_uniform_sequence(
        base_gr[:, None, :],
        tvt_type,
        tvt_true,
    )
    if not torch.all(valid):
        raise RuntimeError("Le chemin synthétique sort du typewell.")
    gr_h = sampled[:, 0, :]
    offsets = torch.linspace(-2.0, 2.0, batch_size, device=device)[:, None]
    gains = torch.linspace(0.95, 1.05, batch_size, device=device)[:, None]
    gr_h = gains * gr_h + offsets

    angle = 0.3 + 0.01 * md
    x = torch.cumsum(torch.sin(angle), dim=1)
    y = torch.cumsum(torch.cos(angle), dim=1)
    z = 1800.0 + 0.02 * md + 0.1 * torch.sin(md / 12.0)
    xyz = torch.stack([x, y, z], dim=-1)

    mask = torch.arange(n_horizontal, device=device)[None, :] <= anchor_index
    mask = mask.repeat(batch_size, 1)
    tvt_visible = torch.where(
        mask,
        tvt_true,
        torch.full_like(tvt_true, float("nan")),
    )

    batch = WellBatch(
        md=md,
        xyz=xyz,
        gr_h=gr_h,
        tvt_visible=tvt_visible,
        observed_mask=mask,
        tvt_type=tvt_type,
        gr_type=base_gr,
    )
    return batch, tvt_true, speed_true


def make_reversal_score_volume(
    n: int = 18,
    m: int = 31,
    speed_grid: Sequence[float] = (-1.0, 0.0, 1.0),
    anchor_index: int = 2,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int, float, Tensor]:
    """Potentiels jouets dont le chemin vrai avance puis recule."""
    speeds = torch.tensor(speed_grid, dtype=torch.float32)
    tvt_grid = torch.arange(m, dtype=torch.float32)
    md = torch.arange(n, dtype=torch.float32)

    path_j = torch.full((n,), 10, dtype=torch.long)
    path_k = torch.full((n,), 1, dtype=torch.long)
    current = 10
    for i in range(anchor_index + 1, n):
        velocity = 1 if i < 10 else -1
        current += velocity
        path_j[i] = current
        path_k[i] = 2 if velocity > 0 else 0

    scores = torch.full((n, m, len(speed_grid)), -8.0)
    for i in range(anchor_index + 1, n):
        scores[i, path_j[i], path_k[i]] = 8.0

    return (
        scores,
        tvt_grid,
        speeds,
        md,
        anchor_index,
        float(tvt_grid[path_j[anchor_index]]),
        path_j,
    )
