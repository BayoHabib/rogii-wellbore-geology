from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _check_uniform_grid(tvt_grid: Tensor, tolerance: float = 1e-4) -> Tensor:
    if tvt_grid.ndim != 2:
        raise ValueError("tvt_grid doit être [B,M].")
    dt = tvt_grid[:, 1:] - tvt_grid[:, :-1]
    mean_dt = dt.mean(dim=1)
    max_error = (dt - mean_dt[:, None]).abs().amax(dim=1)
    if torch.any(max_error > tolerance * mean_dt.abs().clamp_min(1e-6)):
        raise ValueError(
            "Le sampler rapide requiert une grille TVT uniforme par puits."
        )
    return mean_dt


def sample_uniform_sequence(
    features: Tensor,
    tvt_grid: Tensor,
    query_tvt: Tensor,
) -> tuple[Tensor, Tensor]:
    """Interpolation linéaire différentiable sur une grille TVT uniforme.

    Parameters
    ----------
    features : [B,D,M]
    tvt_grid : [B,M]
    query_tvt : [B,...]

    Returns
    -------
    sampled : [B,D,...]
    valid : [B,...]
    """
    if features.ndim != 3:
        raise ValueError("features doit être [B,D,M].")
    b, d, m = features.shape
    if tvt_grid.shape != (b, m) or query_tvt.shape[0] != b:
        raise ValueError("Shapes incompatibles pour l'interpolation.")

    dt = _check_uniform_grid(tvt_grid)
    start = tvt_grid[:, 0]
    query_shape = query_tvt.shape[1:]
    flat_query = query_tvt.reshape(b, -1)

    fractional = (
        flat_query - start[:, None]
    ) / dt[:, None].clamp_min(1e-8)
    valid = (fractional >= 0.0) & (fractional <= float(m - 1))

    lower = torch.floor(fractional).long().clamp(0, m - 1)
    upper = (lower + 1).clamp(0, m - 1)
    weight = (fractional - lower.to(fractional.dtype)).clamp(0.0, 1.0)

    lower_values = features.gather(
        2, lower[:, None, :].expand(-1, d, -1)
    )
    upper_values = features.gather(
        2, upper[:, None, :].expand(-1, d, -1)
    )
    sampled = lower_values * (1.0 - weight[:, None, :])
    sampled = sampled + upper_values * weight[:, None, :]
    sampled = sampled * valid[:, None, :].to(sampled.dtype)

    return (
        sampled.reshape(b, d, *query_shape),
        valid.reshape(b, *query_shape),
    )


def _local_windows(features: Tensor, window: int) -> Tensor:
    if window < 3 or window % 2 == 0:
        raise ValueError("window doit être impair et >=3.")
    radius = window // 2
    padded = F.pad(features, (radius, radius), mode="reflect")
    return padded.unfold(dimension=2, size=window, step=1)


class SpeedConditionedMatcher(nn.Module):
    """Construit S_GR(i,j,k) en resamplant le typewell selon v_k."""

    def __init__(
        self,
        window: int = 9,
        temperature: float = 0.2,
        learnable_affine: bool = True,
    ) -> None:
        super().__init__()
        self.window = int(window)
        self.log_temperature = nn.Parameter(
            torch.tensor(float(temperature)).log(),
            requires_grad=True,
        )
        if learnable_affine:
            self.score_scale = nn.Parameter(torch.tensor(1.0))
            self.score_bias = nn.Parameter(torch.tensor(0.0))
        else:
            self.register_buffer("score_scale", torch.tensor(1.0))
            self.register_buffer("score_bias", torch.tensor(0.0))

    def forward(
        self,
        horizontal_features: Tensor,
        type_features: Tensor,
        md: Tensor,
        tvt_type: Tensor,
        speed_grid: Tensor,
        candidate_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Retourne scores [B,N,M,K] et validité de sampling [B,M,K,W]."""
        if horizontal_features.ndim != 3 or type_features.ndim != 3:
            raise ValueError("Les features doivent être [B,D,L].")
        b, d, n = horizontal_features.shape
        bt, dt, m = type_features.shape
        if (bt, dt) != (b, d):
            raise ValueError("Features horizontal/typewell incompatibles.")
        if md.shape != (b, n) or tvt_type.shape != (b, m):
            raise ValueError("Axes MD/TVT incompatibles.")
        if speed_grid.ndim != 1:
            raise ValueError("speed_grid doit être [K].")

        k_count = speed_grid.numel()
        h_windows = _local_windows(horizontal_features, self.window)
        # [B,D,N,W] -> [B,N,DW]
        h_flat = h_windows.permute(0, 2, 1, 3).reshape(b, n, -1)
        h_flat = F.normalize(h_flat, dim=-1, eps=1e-6)

        dmd = torch.median(md[:, 1:] - md[:, :-1], dim=1).values
        radius = self.window // 2
        offsets = (
            torch.arange(
                -radius,
                radius + 1,
                device=md.device,
                dtype=md.dtype,
            )[None, :]
            * dmd[:, None]
        )

        query = (
            tvt_type[:, :, None, None]
            + speed_grid[None, None, :, None].to(tvt_type)
            * offsets[:, None, None, :]
        )
        sampled, valid = sample_uniform_sequence(
            type_features, tvt_type, query
        )
        # [B,D,M,K,W] -> [B,M,K,DW]
        t_flat = sampled.permute(0, 2, 3, 1, 4).reshape(
            b, m, k_count, -1
        )
        t_flat = F.normalize(t_flat, dim=-1, eps=1e-6)

        similarity = torch.einsum("bnf,bmkf->bnmk", h_flat, t_flat)
        temperature = self.log_temperature.exp().clamp_min(1e-3)
        scores = self.score_scale * similarity / temperature + self.score_bias

        validity_fraction = valid.to(scores.dtype).mean(dim=-1)
        scores = scores + torch.log(
            validity_fraction[:, None, :, :].clamp_min(1e-6)
        )

        if candidate_mask is not None:
            if candidate_mask.shape != (b, n, m):
                raise ValueError("candidate_mask doit être [B,N,M].")
            scores = scores.masked_fill(
                ~candidate_mask[:, :, :, None],
                torch.finfo(scores.dtype).min / 4,
            )
        return scores, valid
