"""Vectorized construction of MD-by-TVT matching images."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def robust_z_torch(x: Tensor, eps: float = 1.0e-6) -> Tensor:
    median = x.median(dim=-1, keepdim=True).values
    mad = (x - median).abs().median(dim=-1, keepdim=True).values
    robust_scale = 1.4826 * mad
    std = x.std(dim=-1, keepdim=True, unbiased=False)
    scale = torch.where(robust_scale >= eps, robust_scale, std).clamp_min(eps)
    return (x - median) / scale


def gradient_torch(x: Tensor) -> Tensor:
    out = torch.empty_like(x)
    if x.shape[-1] <= 1:
        return torch.zeros_like(x)
    out[..., 0] = x[..., 1] - x[..., 0]
    out[..., -1] = x[..., -1] - x[..., -2]
    if x.shape[-1] > 2:
        out[..., 1:-1] = 0.5 * (x[..., 2:] - x[..., :-2])
    return out


def smooth1d_torch(x: Tensor, sigma: float) -> Tensor:
    sigma = max(float(sigma), 0.5)
    radius = max(2, int(math.ceil(3.0 * sigma)))
    coordinate = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5 * (coordinate / sigma).square())
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    padded = F.pad(x[:, None], (radius, radius), mode="replicate")
    return F.conv1d(padded, kernel)[:, 0]


def signal_features_torch(x: Tensor) -> dict[str, Tensor]:
    z = robust_z_torch(x.float())
    d1 = robust_z_torch(gradient_torch(z))
    d2 = robust_z_torch(gradient_torch(d1))
    low = smooth1d_torch(z, sigma=max(2.0, x.shape[-1] / 80.0))
    high = robust_z_torch(z - low)
    return {"z": z, "d1": d1, "d2": d2, "low": robust_z_torch(low), "high": high}


def build_matching_image_torch(
    horizontal_gr: Tensor,
    typewell_gr: Tensor,
    visible_position: Tensor,
    visible_mask: Tensor,
) -> Tensor:
    """Build ``[B,16,N_md,N_tvt]`` without accessing hidden TVT positions."""
    h_gr = horizontal_gr.float()
    t_gr = typewell_gr.float()
    visible = visible_mask.float().clamp(0.0, 1.0)
    if h_gr.ndim != 2 or t_gr.ndim != 2 or visible.ndim != 2 or visible_position.ndim != 2:
        raise ValueError("all matching-image inputs must have shape [B,L]")
    h_features = signal_features_torch(h_gr)
    t_features = signal_features_torch(t_gr)
    channels: list[Tensor] = []
    for name in ("z", "d1", "d2", "low", "high"):
        difference = h_features[name][..., None] - t_features[name][:, None, :]
        channels.append(torch.exp(-0.5 * difference.square()))
        channels.append(difference.abs())
    channels.append(h_features["z"][..., None] * t_features["z"][:, None, :])
    channels.append(h_features["d1"][..., None] * t_features["d1"][:, None, :])

    batch_size, n_md = h_gr.shape
    n_tvt = t_gr.shape[-1]
    md_coord = torch.linspace(-1.0, 1.0, n_md, device=h_gr.device)[None, :, None]
    tvt_coord = torch.linspace(-1.0, 1.0, n_tvt, device=h_gr.device)[None, None, :]
    channels.append(md_coord.expand(batch_size, -1, n_tvt))
    channels.append(tvt_coord.expand(batch_size, n_md, -1))

    known_position = torch.where(visible > 0, visible_position.float(), torch.zeros_like(visible_position).float())
    tvt_grid = torch.arange(n_tvt, device=h_gr.device, dtype=torch.float32)[None, None, :]
    anchor = torch.exp(-0.5 * ((tvt_grid - known_position[..., None]) / 1.5).square())
    channels.append(anchor * visible[..., None])
    channels.append(visible[..., None].expand(-1, -1, n_tvt))
    return torch.stack(channels, dim=1)


__all__ = [
    "build_matching_image_torch",
    "gradient_torch",
    "robust_z_torch",
    "signal_features_torch",
    "smooth1d_torch",
]
