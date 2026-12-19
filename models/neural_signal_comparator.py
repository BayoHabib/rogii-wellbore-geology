"""General neural comparison of two physical signal windows.

The module is deliberately independent of PF/TVT semantics.  It accepts two
signals sampled on the same physical grid and returns a compatibility score.
The synthetic dataset uses the existing Typewell scenario renderer to create
positive and hard-negative pairs without materializing a candidate bank.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from models.synthetic_typewell_scenarios import (
    FAMILY_NAMES,
    ScenarioBank,
    render_scenario_window,
)


@dataclass(frozen=True)
class SignalComparatorConfig:
    input_channels: int = 2
    hidden_channels: int = 64
    blocks: int = 4
    max_shift: int = 12
    dropout: float = 0.05


class _ResidualTCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation)
        self.norm1 = nn.GroupNorm(8, channels)
        self.norm2 = nn.GroupNorm(8, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = F.gelu(self.norm1(self.conv1(x)))
        x = self.dropout(x)
        x = self.norm2(self.conv2(x))
        return F.gelu(x + residual)


class _SignalEncoder(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, blocks: int, dropout: float) -> None:
        super().__init__()
        self.input = nn.Conv1d(input_channels, hidden_channels, 5, padding=2)
        self.blocks = nn.ModuleList(
            _ResidualTCNBlock(hidden_channels, 2 ** index, dropout)
            for index in range(blocks)
        )
        self.output = nn.Conv1d(hidden_channels, hidden_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = F.gelu(self.input(x))
        for block in self.blocks:
            x = block(x)
        return self.output(x)


class NeuralSignalComparator(nn.Module):
    """Siamese multi-scale encoder with local cross-correlation."""

    def __init__(self, config: SignalComparatorConfig | None = None) -> None:
        super().__init__()
        self.config = config or SignalComparatorConfig()
        c = self.config.hidden_channels
        self.encoder = _SignalEncoder(
            self.config.input_channels, c, self.config.blocks, self.config.dropout
        )
        feature_channels = 4 * c + 2 * self.config.max_shift + 1
        self.head = nn.Sequential(
            nn.Linear(feature_channels, 2 * c),
            nn.LayerNorm(2 * c),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(2 * c, c),
            nn.GELU(),
        )
        self.score = nn.Linear(c, 1)
        self.transform = nn.Linear(c, 3)

    def forward(
        self,
        x: Tensor,
        y: Tensor,
        x_mask: Tensor | None = None,
        y_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if x.ndim != 3 or y.ndim != 3 or x.shape != y.shape:
            raise ValueError("x and y must both have shape [B, C, L]")
        hx, hy = self.encoder(x), self.encoder(y)
        if x_mask is not None:
            hx = hx * x_mask[:, None].to(hx.dtype)
        if y_mask is not None:
            hy = hy * y_mask[:, None].to(hy.dtype)
        normalized_x = F.normalize(hx, dim=1)
        normalized_y = F.normalize(hy, dim=1)
        correlations = []
        for shift in range(-self.config.max_shift, self.config.max_shift + 1):
            if shift < 0:
                a, b = normalized_x[:, :, -shift:], normalized_y[:, :, :shift]
            elif shift > 0:
                a, b = normalized_x[:, :, :-shift], normalized_y[:, :, shift:]
            else:
                a, b = normalized_x, normalized_y
            correlations.append((a * b).sum(dim=1).mean(dim=-1))
        correlation_features = torch.stack(correlations, dim=-1)
        pooled_x = hx.mean(dim=-1)
        pooled_y = hy.mean(dim=-1)
        pooled = torch.cat(
            [pooled_x, pooled_y, (pooled_x - pooled_y).abs(), pooled_x * pooled_y, correlation_features],
            dim=-1,
        )
        latent = self.head(pooled)
        return {
            "score": self.score(latent).squeeze(-1),
            "transform": self.transform(latent),
            "correlation": correlation_features,
            "latent": latent,
        }


def _robust_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median)) * 1.4826
    return ((values - median) / max(float(mad), float(np.nanstd(values)), 1.0)).astype(np.float32)


def _perturb_path(path: np.ndarray, rng: np.random.Generator, n_tvt: int) -> np.ndarray:
    coordinate = np.linspace(0.0, 1.0, len(path), dtype=np.float32)
    knots = np.linspace(0.0, 1.0, 8, dtype=np.float32)
    smooth = np.interp(coordinate, knots, rng.normal(0.0, 1.0, len(knots))).astype(np.float32)
    smooth = np.cumsum(smooth)
    smooth -= smooth[0]
    smooth /= max(float(np.max(np.abs(smooth))), 1.0e-6)
    delta = rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 12.0) * smooth
    delta += rng.uniform(-8.0, 8.0)
    return np.clip(path + delta, 0.0, float(n_tvt - 1)).astype(np.float32)


def _robust_normalize_torch(values: Tensor) -> Tensor:
    median = values.median(dim=-1, keepdim=True).values
    mad = (values - median).abs().median(dim=-1, keepdim=True).values * 1.4826
    std = values.std(dim=-1, keepdim=True, unbiased=False)
    scale = torch.maximum(torch.maximum(mad, std), torch.ones_like(std))
    return (values - median) / scale


def _linear_interpolate_rows(values: Tensor, lengths: Tensor, query: Tensor) -> Tensor:
    """Interpolate padded row-wise Typewell arrays at fractional bin positions."""
    max_index = (lengths.to(query.dtype) - 1.0).clamp_min(1.0)
    clipped = query.clamp_min(0.0).minimum(max_index[:, None])
    left = torch.floor(clipped).to(torch.long)
    right = (left + 1).minimum((lengths - 1)[:, None])
    alpha = (clipped - left.to(clipped.dtype)).clamp(0.0, 1.0)
    y0 = torch.gather(values, 1, left)
    y1 = torch.gather(values, 1, right)
    return y0 + alpha * (y1 - y0)


def _smooth_noise(noise: Tensor, sigma_samples: Tensor) -> Tensor:
    """Apply one Gaussian kernel per row using grouped conv1d."""
    batch, length = noise.shape
    radius = max(2, int(torch.ceil(3.0 * sigma_samples.max()).item()))
    coordinate = torch.arange(-radius, radius + 1, device=noise.device, dtype=noise.dtype)
    kernel = torch.exp(-0.5 * (coordinate[None, :] / sigma_samples[:, None].clamp_min(0.5)).square())
    kernel = kernel / kernel.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
    padded = F.pad(noise[:, None], (radius, radius), mode="reflect")
    return F.conv1d(padded.transpose(0, 1), kernel[:, None, :], groups=batch).transpose(0, 1)[:, 0]


def _colored_noise_torch(
    batch: int,
    length: int,
    rho: Tensor,
    sigma: Tensor,
    generator: torch.Generator,
) -> Tensor:
    innovation_scale = sigma * torch.sqrt((1.0 - rho.square()).clamp_min(1.0e-8))
    innovation = torch.randn(
        batch,
        length,
        device=rho.device,
        dtype=rho.dtype,
        generator=generator,
    ) * innovation_scale[:, None]
    # Evaluate the AR(1) recurrence by short parallel scans.  Chunking avoids
    # both the 256 sequential CUDA launches of the scalar recurrence and the
    # numerical underflow of one full-length power expansion when rho is low.
    result = torch.empty_like(innovation)
    previous = torch.zeros(batch, device=rho.device, dtype=rho.dtype)
    chunk_size = 32
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        exponent = torch.arange(
            1,
            stop - start + 1,
            device=rho.device,
            dtype=rho.dtype,
        )
        powers = rho[:, None].pow(exponent[None, :])
        scaled = innovation[:, start:stop] / powers.clamp_min(1.0e-20)
        chunk = powers * (previous[:, None] + torch.cumsum(scaled, dim=-1))
        result[:, start:stop] = chunk
        previous = chunk[:, -1]
    return result


class GpuSyntheticSignalPairBatcher:
    """Vectorized GPU renderer for comparator pretraining pairs.

    It uses the same compact scenario bank fields as ``render_scenario_window``
    but materializes whole batches directly on the training device. The CPU
    Dataset remains the reference/fallback for exact scenario rendering.
    """

    def __init__(
        self,
        typewells: list[np.ndarray],
        bank: ScenarioBank,
        window_points: int = 256,
        window_length_ft: float = 256.0,
        device: str | torch.device = "cuda",
        seed: int = 0,
    ) -> None:
        if not typewells:
            raise ValueError("typewells must be non-empty")
        self.device = torch.device(device)
        self.window_points = int(window_points)
        self.window_length_ft = float(window_length_ft)
        self.generator = torch.Generator(device=self.device).manual_seed(int(seed))
        arrays = [np.asarray(x, dtype=np.float32) for x in typewells]
        self.lengths = torch.tensor([len(x) for x in arrays], device=self.device, dtype=torch.long)
        max_len = int(max(len(x) for x in arrays))
        padded = np.zeros((len(arrays), max_len), dtype=np.float32)
        for index, values in enumerate(arrays):
            padded[index, : len(values)] = values
            if len(values) < max_len:
                padded[index, len(values) :] = values[-1]
        self.typewells = torch.as_tensor(padded, device=self.device, dtype=torch.float32)
        self.bank_size = len(bank)
        self.family_id = torch.as_tensor(bank.family_id.astype(np.int64), device=self.device)
        self.velocity_knots = torch.as_tensor(bank.velocity_knots, device=self.device, dtype=torch.float32)
        self.md_length_ft = torch.as_tensor(bank.md_length_ft, device=self.device, dtype=torch.float32)
        self.tvt_span_ft = torch.as_tensor(bank.tvt_span_ft, device=self.device, dtype=torch.float32)
        self.initial_fraction = torch.as_tensor(bank.initial_fraction, device=self.device, dtype=torch.float32)
        self.layer_count = torch.as_tensor(bank.layer_count.astype(np.int64), device=self.device)
        self.layer_boundaries = torch.as_tensor(bank.layer_boundaries, device=self.device, dtype=torch.float32)
        self.layer_gain = torch.as_tensor(bank.layer_gain, device=self.device, dtype=torch.float32)
        self.layer_offset = torch.as_tensor(bank.layer_offset, device=self.device, dtype=torch.float32)
        self.layer_warp_ft = torch.as_tensor(bank.layer_warp_ft, device=self.device, dtype=torch.float32)
        self.tool_sigma_ft = torch.as_tensor(bank.tool_sigma_ft, device=self.device, dtype=torch.float32)
        self.noise_sigma = torch.as_tensor(bank.noise_sigma, device=self.device, dtype=torch.float32)
        self.noise_correlation_ft = torch.as_tensor(bank.noise_correlation_ft, device=self.device, dtype=torch.float32)
        self.drift_sigma = torch.as_tensor(bank.drift_sigma, device=self.device, dtype=torch.float32)
        self.gain = torch.as_tensor(bank.gain, device=self.device, dtype=torch.float32)
        self.offset = torch.as_tensor(bank.offset, device=self.device, dtype=torch.float32)
        self.gap_probability = torch.as_tensor(bank.gap_probability, device=self.device, dtype=torch.float32)
        self.ambiguous_id = FAMILY_NAMES.index("ambiguous")

    def _sample_indices(self, batch_size: int) -> tuple[Tensor, Tensor]:
        typewell_index = torch.randint(
            0,
            self.typewells.shape[0],
            (batch_size,),
            device=self.device,
            generator=self.generator,
        )
        scenario_index = torch.randint(
            0,
            self.bank_size,
            (batch_size,),
            device=self.device,
            generator=self.generator,
        )
        return typewell_index, scenario_index

    def _build_path(self, scenario_index: Tensor, lengths: Tensor) -> Tensor:
        batch = int(scenario_index.numel())
        length = self.window_points
        coordinate = torch.linspace(0.0, 1.0, length, device=self.device)
        knot_count = self.velocity_knots.shape[1]
        knot_position = coordinate * float(knot_count - 1)
        left = torch.floor(knot_position).to(torch.long).clamp(0, knot_count - 1)
        right = (left + 1).clamp(0, knot_count - 1)
        alpha = knot_position - left.to(knot_position.dtype)
        knots = self.velocity_knots[scenario_index]
        velocity = knots[:, left] + alpha[None, :] * (knots[:, right] - knots[:, left])
        tvt_step = self.tvt_span_ft[scenario_index] / (lengths.to(torch.float32) - 1.0).clamp_min(1.0)
        md_step = self.window_length_ft / max(length - 1, 1)
        increments = 0.5 * (velocity[:, 1:] + velocity[:, :-1]) * md_step / tvt_step[:, None].clamp_min(1.0e-6)
        cumulative = torch.cat([torch.zeros(batch, 1, device=self.device), torch.cumsum(increments, dim=-1)], dim=-1)
        cumulative = cumulative - cumulative[:, :1]
        width = (lengths.to(torch.float32) - 1.0).clamp_min(1.0)
        margin = torch.maximum(torch.ones_like(width), 0.015 * width)
        span = (cumulative.max(dim=-1).values - cumulative.min(dim=-1).values).clamp_min(1.0e-6)
        available = (width - 2.0 * margin).clamp_min(1.0)
        scale = torch.minimum(torch.ones_like(span), available / span)
        scaled = scale[:, None] * cumulative
        lower = margin - scaled.min(dim=-1).values
        upper = width - margin - scaled.max(dim=-1).values
        desired = self.initial_fraction[scenario_index] * width
        offset = desired.maximum(lower).minimum(upper)
        path = offset[:, None] + scaled

        short = (
            0.7 * torch.sin(2.0 * torch.pi * (8.0 * coordinate[None, :] + torch.rand(batch, 1, device=self.device, generator=self.generator)))
            + 0.3 * torch.sin(2.0 * torch.pi * (25.0 * coordinate[None, :] + torch.rand(batch, 1, device=self.device, generator=self.generator)))
        )
        amplitude = (0.0009 + 0.0014 * torch.rand(batch, device=self.device, generator=self.generator)) * width
        path = path + amplitude[:, None] * short
        return path.clamp(margin[:, None], (width - margin)[:, None])

    def _apply_layer_transform(
        self,
        typewell: Tensor,
        lengths: Tensor,
        scenario_index: Tensor,
        path: Tensor,
    ) -> tuple[Tensor, Tensor]:
        width = (lengths.to(torch.float32) - 1.0).clamp_min(1.0)
        clean = _linear_interpolate_rows(typewell, lengths, path)
        boundaries = self.layer_boundaries[scenario_index]
        valid_boundary = torch.arange(boundaries.shape[1], device=self.device)[None, :] < (self.layer_count[scenario_index] - 1)[:, None]
        layer_index = ((path[:, :, None] / width[:, None, None]) > boundaries[:, None, :]).logical_and(valid_boundary[:, None, :]).sum(dim=-1)
        layer_index = layer_index.clamp_max(self.layer_gain.shape[1] - 1)
        gains = torch.gather(self.layer_gain[scenario_index], 1, layer_index)
        offsets = torch.gather(self.layer_offset[scenario_index], 1, layer_index)
        warp_ft = torch.gather(self.layer_warp_ft[scenario_index], 1, layer_index)
        tvt_step = self.tvt_span_ft[scenario_index] / width
        warped_path = (path + warp_ft / tvt_step[:, None].clamp_min(1.0e-6)).clamp_min(0.0).minimum(width[:, None])
        warped = _linear_interpolate_rows(typewell, lengths, warped_path)
        return clean, gains * warped + offsets

    def sample(self, batch_size: int) -> dict[str, Tensor]:
        typewell_index, scenario_index = self._sample_indices(int(batch_size))
        typewell = self.typewells[typewell_index]
        lengths = self.lengths[typewell_index]
        path = self._build_path(scenario_index, lengths)
        clean, latent = self._apply_layer_transform(typewell, lengths, scenario_index, path)
        md_step = self.window_length_ft / max(self.window_points - 1, 1)
        observed = _smooth_noise(latent, self.tool_sigma_ft[scenario_index] / max(md_step, 1.0e-6))
        rho = torch.exp(-1.0 / (self.noise_correlation_ft[scenario_index] / max(md_step, 1.0e-6)).clamp_min(1.0))
        observed = (
            self.gain[scenario_index, None] * observed
            + self.offset[scenario_index, None]
            + _colored_noise_torch(batch_size, self.window_points, rho, self.noise_sigma[scenario_index], self.generator)
            + _colored_noise_torch(batch_size, self.window_points, (rho + 0.02).clamp_max(0.999), self.drift_sigma[scenario_index], self.generator)
        )
        negative_path = self._perturb_path_torch(path, lengths)
        negative = _linear_interpolate_rows(typewell, lengths, negative_path)
        observed = _robust_normalize_torch(observed)
        positive = _robust_normalize_torch(clean)
        negative = _robust_normalize_torch(negative)
        ones = torch.ones_like(observed)
        return {
            "x": torch.stack([observed, ones], dim=1),
            "y_positive": torch.stack([positive, ones], dim=1),
            "y_negative": torch.stack([negative, ones], dim=1),
            "family_id": self.family_id[scenario_index],
        }

    def _perturb_path_torch(self, path: Tensor, lengths: Tensor) -> Tensor:
        batch, length = path.shape
        coordinate = torch.linspace(0.0, 1.0, length, device=self.device)
        knot_count = 8
        knot_x = torch.linspace(0.0, 1.0, knot_count, device=self.device)
        knot_noise = torch.randn(batch, knot_count, device=self.device, generator=self.generator)
        position = coordinate * float(knot_count - 1)
        left = torch.floor(position).to(torch.long).clamp(0, knot_count - 1)
        right = (left + 1).clamp(0, knot_count - 1)
        del knot_x
        alpha = position - left.to(position.dtype)
        smooth = knot_noise[:, left] + alpha[None, :] * (knot_noise[:, right] - knot_noise[:, left])
        smooth = torch.cumsum(smooth, dim=-1)
        smooth = smooth - smooth[:, :1]
        smooth = smooth / smooth.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-6)
        sign = torch.where(
            torch.rand(batch, device=self.device, generator=self.generator) < 0.5,
            -torch.ones(batch, device=self.device),
            torch.ones(batch, device=self.device),
        )
        amplitude = 2.0 + 10.0 * torch.rand(batch, device=self.device, generator=self.generator)
        offset = -8.0 + 16.0 * torch.rand(batch, device=self.device, generator=self.generator)
        width = (lengths.to(torch.float32) - 1.0).clamp_min(1.0)
        return (path + sign[:, None] * amplitude[:, None] * smooth + offset[:, None]).clamp_min(0.0).minimum(width[:, None])


class SyntheticSignalPairDataset(Dataset[dict[str, Tensor]]):
    """On-the-fly Typewell pairs: positive truth and hard negative path."""

    def __init__(
        self,
        typewells: list[np.ndarray],
        bank: ScenarioBank,
        length: int,
        window_points: int = 256,
        window_length_ft: float = 256.0,
        seed: int = 0,
    ) -> None:
        if not typewells or length < 1:
            raise ValueError("typewells and length must be non-empty")
        self.typewells = [np.asarray(x, dtype=np.float32) for x in typewells]
        self.bank = bank
        self.length = int(length)
        self.window_points = int(window_points)
        self.window_length_ft = float(window_length_ft)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, item: int) -> dict[str, Tensor]:
        rng = np.random.default_rng(self.seed + int(item) * 1000003)
        typewell = self.typewells[int(rng.integers(len(self.typewells)))]
        scenario_index = int(rng.integers(len(self.bank)))
        rendered = render_scenario_window(
            self.bank, scenario_index, typewell, self.window_points,
            int(rng.integers(2**31 - 1)), window_length_ft=self.window_length_ft,
        )
        observed = _robust_normalize(rendered["horizontal_gr"])
        positive = _robust_normalize(rendered["clean_gr"])
        negative_path = _perturb_path(rendered["path"], rng, len(typewell))
        negative = _robust_normalize(np.interp(negative_path, np.arange(len(typewell)), typewell))
        return {
            "x": torch.from_numpy(np.stack([observed, np.ones_like(observed)], axis=0)),
            "y_positive": torch.from_numpy(np.stack([positive, np.ones_like(positive)], axis=0)),
            "y_negative": torch.from_numpy(np.stack([negative, np.ones_like(negative)], axis=0)),
            "family_id": torch.tensor(int(rendered["family_id"]), dtype=torch.long),
        }


def pairwise_ranking_loss(positive_score: Tensor, negative_score: Tensor, margin: float = 0.2) -> Tensor:
    return F.softplus(-(positive_score - negative_score - float(margin))).mean()


__all__ = [
    "SignalComparatorConfig",
    "NeuralSignalComparator",
    "GpuSyntheticSignalPairBatcher",
    "SyntheticSignalPairDataset",
    "pairwise_ranking_loss",
]
