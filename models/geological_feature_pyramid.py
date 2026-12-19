"""Geological feature-pyramid encoder and synthetic verification utilities.

This module treats the convolutional encoder as a learned formalization of the
preliminary work performed by a geologist: detecting gradients, boundaries,
peaks, curvatures, textures, bed-scale motifs, and larger stratigraphic context.

The module contains:
- a synthetic Typewell/horizontal-well generator with exact alignment labels;
- an interpretable fixed geological primitive bank;
- a lightweight CNN feature pyramid with domain-specific stems and shared blocks;
- auxiliary geological heads;
- a cross-scale alignment matcher;
- evaluation utilities for block-by-block verification.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class SyntheticConfig:
    type_length: int = 256
    horizontal_length: int = 128
    batch_size: int = 8
    noise_std: float = 0.07
    min_margin: int = 20


@dataclass
class PyramidConfig:
    primitive_channels: int = 10
    hidden: int = 32
    scale_dim: int = 16
    fused_dim: int = 32
    dilations: tuple[int, ...] = (1, 2, 4)
    dropout: float = 0.03
    temperature: float = 0.10


@dataclass
class OrderedContextConfig:
    radii: tuple[int, ...] = (2, 4, 8)
    feature_levels: tuple[str, ...] = ("local", "motif", "context")
    temperature: float = 0.12
    orientation_invariant: bool = True


@dataclass
class DeformationConfig:
    scales: tuple[float, ...] = (
        -3.0,
        -2.0,
        -1.5,
        -1.0,
        -0.75,
        -0.5,
        0.5,
        0.75,
        1.0,
        1.5,
        2.0,
        3.0,
    )
    radius: int = 4
    top_k: int = 24
    feature_levels: tuple[str, ...] = ("motif",)


@dataclass
class LocalRateConfig:
    rates: tuple[float, ...] = (
        -6.0,
        -4.0,
        -3.0,
        -2.0,
        -1.5,
        -1.0,
        -0.5,
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
    )
    radius: int = 4
    feature_levels: tuple[str, ...] = ("local", "motif", "context")
    temperature: float = 0.12
    rate_prior_sigma: float = 0.85
    max_residual_rate: float = 2.5
    min_predicted_sigma: float = 0.20
    max_predicted_sigma: float = 2.50


@dataclass
class GeologicalWorkupConfig:
    """Configuration for preliminary geologist-style workup heads."""

    hidden: int = 64
    evidence_dim: int = 32
    regime_classes: int = 4
    temperature: float = 0.12


def _gaussian_kernel(sigma: float, radius: int | None = None) -> torch.Tensor:
    radius = radius if radius is not None else max(2, int(math.ceil(3 * sigma)))
    x = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (x / sigma).square())
    return kernel / kernel.sum()


def _conv_same(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    weight = kernel.to(device=x.device, dtype=x.dtype).view(1, 1, -1)
    pad = weight.shape[-1] // 2
    return F.conv1d(F.pad(x, (pad, pad), mode="reflect"), weight)


def _sample_linear(signal: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Sample [B,1,L] at floating positions [B,Lh]."""
    bsz, _, length = signal.shape
    pos = positions.clamp(0, length - 1 - 1e-5)
    left = pos.floor().long()
    right = (left + 1).clamp_max(length - 1)
    alpha = pos - left.to(pos.dtype)
    base = signal[:, 0]
    y0 = base.gather(1, left)
    y1 = base.gather(1, right)
    return ((1 - alpha) * y0 + alpha * y1).unsqueeze(1)


def _piecewise_typewell(batch_size: int, length: int, device: torch.device) -> torch.Tensor:
    wells = []
    for _ in range(batch_size):
        x = torch.zeros(length, device=device)
        cursor = 0
        previous = torch.empty((), device=device).uniform_(0.15, 0.85)
        while cursor < length:
            bed = int(torch.randint(8, 28, (1,), device=device).item())
            end = min(length, cursor + bed)
            level = (0.65 * previous + 0.35 * torch.empty((), device=device).uniform_(0.05, 0.95)).clamp(0, 1)
            x[cursor:end] = level
            previous = level
            cursor = end

        # Bed boundaries become finite-width transitions.
        x = _conv_same(x[None, None], _gaussian_kernel(1.2).to(device))[0, 0]

        grid = torch.arange(length, device=device, dtype=torch.float32)
        # Distinctive peaks/troughs.
        for _ in range(7):
            center = torch.empty((), device=device).uniform_(12, length - 12)
            width = torch.empty((), device=device).uniform_(1.5, 5.0)
            amp = torch.empty((), device=device).uniform_(-0.35, 0.35)
            x = x + amp * torch.exp(-0.5 * ((grid - center) / width).square())

        # Laminated intervals.
        for _ in range(2):
            start = int(torch.randint(10, max(11, length - 55), (1,), device=device).item())
            width = int(torch.randint(24, 50, (1,), device=device).item())
            end = min(length, start + width)
            freq = torch.empty((), device=device).uniform_(0.45, 0.9)
            window = torch.hann_window(end - start, device=device)
            oscillation = 0.13 * torch.sin(freq * torch.arange(end - start, device=device)) * window
            x[start:end] += oscillation

        # Deliberate repeated motif with small amplitude perturbation.
        seg_len = min(32, max(16, length // 8))
        source = int(torch.randint(8, length // 2 - seg_len, (1,), device=device).item())
        target = int(torch.randint(length // 2, length - seg_len - 4, (1,), device=device).item())
        motif = x[source:source + seg_len]
        x[target:target + seg_len] = 0.92 * motif + 0.04

        x = x.clamp(-0.2, 1.2)
        wells.append(x)
    return torch.stack(wells).unsqueeze(1)


def generate_synthetic_batch(
    cfg: SyntheticConfig,
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Generate Typewell, horizontal log, mapping and geometry channels."""
    device = torch.device(device)
    bsz, lt, lh = cfg.batch_size, cfg.type_length, cfg.horizontal_length
    typewell = _piecewise_typewell(bsz, lt, device)

    s = torch.linspace(0, 1, lh, device=device)
    paths = []
    for _ in range(bsz):
        # Signed, smoothly varying TVT rate with at least one reversal.
        p1 = torch.empty((), device=device).uniform_(0, 2 * math.pi)
        p2 = torch.empty((), device=device).uniform_(0, 2 * math.pi)
        rate = (
            0.18 * torch.sin(2 * math.pi * s + p1)
            + 0.10 * torch.sin(5 * math.pi * s + p2)
            + 0.035 * torch.randn(lh, device=device)
        )
        rate = _conv_same(rate[None, None], _gaussian_kernel(2.0).to(device))[0, 0]
        raw = torch.cumsum(rate, dim=0)
        raw = (raw - raw.min()) / (raw.max() - raw.min() + 1e-6)
        lo = torch.empty((), device=device).uniform_(cfg.min_margin, lt * 0.28)
        hi = torch.empty((), device=device).uniform_(lt * 0.72, lt - cfg.min_margin)
        path = lo + (hi - lo) * raw
        paths.append(path)
    path_index = torch.stack(paths)

    horizontal_clean = _sample_linear(typewell, path_index)
    # Domain shift: gain, offset, colored noise and mild smoothing.
    gain = torch.empty(bsz, 1, 1, device=device).uniform_(0.75, 1.25)
    offset = torch.empty(bsz, 1, 1, device=device).uniform_(-0.12, 0.12)
    noise = torch.randn_like(horizontal_clean)
    noise = _conv_same(noise, _gaussian_kernel(0.8).to(device))
    horizontal = gain * horizontal_clean + offset + cfg.noise_std * noise
    horizontal = _conv_same(horizontal, _gaussian_kernel(0.65).to(device))

    # Imperfect geometric estimate: low-frequency bias around the true path.
    bias = torch.randn(bsz, 1, lh, device=device)
    bias = _conv_same(bias, _gaussian_kernel(9.0).to(device))[:, 0]
    bias = 7.0 * bias / (bias.std(dim=-1, keepdim=True) + 1e-6)
    geometry_index = (path_index + bias).clamp(0, lt - 1)

    type_axis = torch.linspace(0, 1, lt, device=device)[None, None].expand(bsz, -1, -1)
    horizontal_axis = torch.linspace(0, 1, lh, device=device)[None, None].expand(bsz, -1, -1)
    horizontal_geometry = (geometry_index / (lt - 1)).unsqueeze(1)

    return {
        "typewell_gr": typewell,
        "horizontal_gr": horizontal,
        "horizontal_clean": horizontal_clean,
        "path_index": path_index,
        "geometry_index": geometry_index,
        "type_axis": type_axis,
        "horizontal_axis": horizontal_axis,
        "horizontal_geometry": horizontal_geometry,
    }


class FixedGeologicalFrontEnd(nn.Module):
    """Interpretable fixed geological primitive bank.

    Output channels:
      0 standardized raw GR
      1 fine smooth
      2 medium smooth
      3 broad smooth
      4 fine gradient
      5 medium gradient
      6 fine curvature
      7 medium curvature
      8 medium local variance
      9 broad local variance
    """

    def __init__(self) -> None:
        super().__init__()
        for name, sigma in (("fine", 0.8), ("medium", 1.8), ("broad", 4.0)):
            self.register_buffer(f"kernel_{name}", _gaussian_kernel(sigma))

    @staticmethod
    def _difference(x: torch.Tensor) -> torch.Tensor:
        return F.pad(x[..., 1:] - x[..., :-1], (1, 0))

    def forward(self, gr: torch.Tensor) -> torch.Tensor:
        mean = gr.mean(dim=-1, keepdim=True)
        std = gr.std(dim=-1, keepdim=True).clamp_min(1e-4)
        raw = (gr - mean) / std
        fine = _conv_same(raw, self.kernel_fine)
        medium = _conv_same(raw, self.kernel_medium)
        broad = _conv_same(raw, self.kernel_broad)
        grad_f = self._difference(fine)
        grad_m = self._difference(medium)
        curv_f = self._difference(grad_f)
        curv_m = self._difference(grad_m)
        var_m = _conv_same(raw.square(), self.kernel_medium) - medium.square()
        var_b = _conv_same(raw.square(), self.kernel_broad) - broad.square()
        return torch.cat(
            [raw, fine, medium, broad, grad_f, grad_m, curv_f, curv_m, var_m, var_b],
            dim=1,
        )

    def targets(self, gr: torch.Tensor) -> Dict[str, torch.Tensor]:
        p = self(gr)
        boundary_strength = p[:, 5:6].abs()
        threshold = torch.quantile(boundary_strength.detach(), 0.84, dim=-1, keepdim=True)
        boundary = (boundary_strength >= threshold).to(gr.dtype)
        return {
            "grad": p[:, 5:6],
            "curvature": p[:, 7:8],
            "smooth_medium": p[:, 2:3],
            "smooth_broad": p[:, 3:4],
            "variance": p[:, 8:9],
            "boundary": boundary,
        }


class DepthwiseResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation
        self.depthwise = nn.Conv1d(
            channels, channels, kernel_size=3, padding=padding,
            dilation=dilation, groups=channels, bias=False,
        )
        self.pointwise = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.norm1 = nn.GroupNorm(8 if channels % 8 == 0 else 1, channels)
        self.norm2 = nn.GroupNorm(8 if channels % 8 == 0 else 1, channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.norm1(self.depthwise(x)))
        y = self.drop(self.norm2(self.pointwise(y)))
        return F.silu(x + y)


class GeologicalFeaturePyramid(nn.Module):
    """Domain-specific stems plus shared geological feature hierarchy."""

    def __init__(self, cfg: PyramidConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.front_end = FixedGeologicalFrontEnd()
        self.horizontal_stem = nn.Conv1d(cfg.primitive_channels + 1, cfg.hidden, 1)
        self.typewell_stem = nn.Conv1d(cfg.primitive_channels + 1, cfg.hidden, 1)
        self.blocks = nn.ModuleList([
            DepthwiseResidualBlock(cfg.hidden, d, cfg.dropout) for d in cfg.dilations
        ])
        self.local_proj = nn.Conv1d(cfg.hidden, cfg.scale_dim, 1)
        self.motif_proj = nn.Conv1d(cfg.hidden, cfg.scale_dim, 1)
        self.context_proj = nn.Conv1d(cfg.hidden, cfg.scale_dim, 1)
        self.fusion = nn.Sequential(
            nn.Conv1d(cfg.scale_dim * 3, cfg.fused_dim, 1),
            nn.GroupNorm(8 if cfg.fused_dim % 8 == 0 else 1, cfg.fused_dim),
            nn.SiLU(),
        )

    def forward(self, gr: torch.Tensor, auxiliary: torch.Tensor, domain: str) -> Dict[str, torch.Tensor]:
        primitives = self.front_end(gr)
        x = torch.cat([primitives, auxiliary], dim=1)
        if domain == "horizontal":
            h = F.silu(self.horizontal_stem(x))
        elif domain == "typewell":
            h = F.silu(self.typewell_stem(x))
        else:
            raise ValueError("domain must be 'horizontal' or 'typewell'.")

        h1 = self.blocks[0](h)
        h2 = self.blocks[1](h1)
        h3 = self.blocks[2](h2)
        local = self.local_proj(h1)
        motif = self.motif_proj(h2)
        context = self.context_proj(h3)
        fused = self.fusion(torch.cat([local, motif, context], dim=1))
        return {
            "primitives": primitives,
            "local": local.transpose(1, 2).contiguous(),
            "motif": motif.transpose(1, 2).contiguous(),
            "context": context.transpose(1, 2).contiguous(),
            "fused": fused.transpose(1, 2).contiguous(),
        }


class GeologicalAuxiliaryHeads(nn.Module):
    def __init__(self, cfg: PyramidConfig) -> None:
        super().__init__()
        self.local = nn.Conv1d(cfg.scale_dim, 3, 1)   # grad, curvature, boundary logit
        self.motif = nn.Conv1d(cfg.scale_dim, 2, 1)   # medium smooth, variance
        self.context = nn.Conv1d(cfg.scale_dim, 1, 1) # broad smooth

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        local = self.local(features["local"].transpose(1, 2))
        motif = self.motif(features["motif"].transpose(1, 2))
        context = self.context(features["context"].transpose(1, 2))
        return {
            "grad": local[:, 0:1],
            "curvature": local[:, 1:2],
            "boundary_logits": local[:, 2:3],
            "smooth_medium": motif[:, 0:1],
            "variance": motif[:, 1:2],
            "smooth_broad": context,
        }


class CrossScaleMatcher(nn.Module):
    """Lightweight cross-scale matcher with learned convex scale weights."""

    def __init__(self, cfg: PyramidConfig) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.zeros(3))
        self.temperature = cfg.temperature

    def similarity(
        self,
        h_features: Dict[str, torch.Tensor],
        t_features: Dict[str, torch.Tensor],
        h_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weights = torch.softmax(self.logits, dim=0)
        result = 0.0
        for weight, name in zip(weights, ("local", "motif", "context")):
            h = h_features[name]
            if h_indices is not None:
                gather = h_indices[..., None].expand(-1, -1, h.shape[-1])
                h = h.gather(1, gather)
            h = F.normalize(h, dim=-1)
            t = F.normalize(t_features[name], dim=-1)
            result = result + weight * torch.einsum("bpd,bkd->bpk", h, t)
        return result / self.temperature

    def scale_weights(self) -> torch.Tensor:
        return torch.softmax(self.logits.detach(), dim=0)


def auxiliary_loss(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    losses = {
        "grad": F.smooth_l1_loss(predictions["grad"], targets["grad"]),
        "curvature": F.smooth_l1_loss(predictions["curvature"], targets["curvature"]),
        "smooth_medium": F.mse_loss(predictions["smooth_medium"], targets["smooth_medium"]),
        "smooth_broad": F.mse_loss(predictions["smooth_broad"], targets["smooth_broad"]),
        "variance": F.smooth_l1_loss(predictions["variance"], targets["variance"]),
        "boundary": F.binary_cross_entropy_with_logits(
            predictions["boundary_logits"], targets["boundary"], pos_weight=torch.tensor(4.0, device=predictions["boundary_logits"].device)
        ),
    }
    total = (
        losses["grad"] + losses["curvature"] + 0.5 * losses["smooth_medium"]
        + 0.5 * losses["smooth_broad"] + 0.5 * losses["variance"]
        + 0.7 * losses["boundary"]
    )
    return total, losses


def sample_alignment_positions(batch_size: int, horizontal_length: int, points: int, device: torch.device) -> torch.Tensor:
    base = torch.linspace(4, horizontal_length - 5, points, device=device).round().long()
    return base[None].expand(batch_size, -1)


def nearest_type_indices(path_index: torch.Tensor, h_indices: torch.Tensor) -> torch.Tensor:
    return path_index.gather(1, h_indices).round().long().clamp_min(0)


def retrieval_metrics(logits: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
    # logits [B,P,Lt], targets [B,P]
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    ranking = torch.argsort(flat_logits, dim=-1, descending=True)
    matches = ranking == flat_targets[:, None]
    rank = matches.float().argmax(dim=-1) + 1
    pred = flat_logits.argmax(dim=-1)
    abs_error = (pred - flat_targets).abs().float()
    return {
        "recall@1": float((rank <= 1).float().mean()),
        "recall@5": float((rank <= 5).float().mean()),
        "recall@10": float((rank <= 10).float().mean()),
        "median_abs_error_bins": float(abs_error.median()),
        "mean_abs_error_bins": float(abs_error.mean()),
    }


def raw_pointwise_logits(horizontal_gr: torch.Tensor, typewell_gr: torch.Tensor, h_indices: torch.Tensor) -> torch.Tensor:
    h = horizontal_gr[:, 0]
    t = typewell_gr[:, 0]
    h = (h - h.mean(dim=-1, keepdim=True)) / h.std(dim=-1, keepdim=True).clamp_min(1e-4)
    t = (t - t.mean(dim=-1, keepdim=True)) / t.std(dim=-1, keepdim=True).clamp_min(1e-4)
    sampled = h.gather(1, h_indices)
    return -(sampled[:, :, None] - t[:, None, :]).square()


def raw_ncc_logits(
    horizontal_gr: torch.Tensor,
    typewell_gr: torch.Tensor,
    h_indices: torch.Tensor,
    window: int = 17,
) -> torch.Tensor:
    pad = window // 2
    h_windows = F.pad(horizontal_gr, (pad, pad), mode="reflect").unfold(-1, window, 1)[:, 0]
    t_windows = F.pad(typewell_gr, (pad, pad), mode="reflect").unfold(-1, window, 1)[:, 0]
    gather = h_indices[..., None].expand(-1, -1, window)
    h_sel = h_windows.gather(1, gather)
    h_sel = h_sel - h_sel.mean(dim=-1, keepdim=True)
    t_windows = t_windows - t_windows.mean(dim=-1, keepdim=True)
    h_sel = F.normalize(h_sel, dim=-1)
    t_windows = F.normalize(t_windows, dim=-1)
    return torch.einsum("bpw,bkw->bpk", h_sel, t_windows)

class TopKCrossAttentionDecoder(nn.Module):
    """Tiny cross-attention decoder operating only on coarse top-K candidates.

    The convolutional feature pyramid does the geological reading. This block
    only compares a horizontal representation with a small set of candidate
    Typewell representations.
    """

    def __init__(self, fused_dim: int, num_heads: int = 4, top_k: int = 16) -> None:
        super().__init__()
        if fused_dim % num_heads != 0:
            raise ValueError("fused_dim must be divisible by num_heads.")
        self.num_heads = num_heads
        self.head_dim = fused_dim // num_heads
        self.top_k = top_k
        self.query = nn.Linear(fused_dim, fused_dim, bias=False)
        self.key = nn.Linear(fused_dim, fused_dim, bias=False)
        self.pair_bias = nn.Sequential(
            nn.Linear(fused_dim * 3 + 1, fused_dim),
            nn.SiLU(),
            nn.Linear(fused_dim, 1),
        )
        # Preserve the strong coarse ranking at initialization. The refiner
        # learns a residual correction rather than relearning matching from zero.
        self.coarse_weight = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _force_target(
        candidate_indices: torch.Tensor,
        target_indices: torch.Tensor,
    ) -> torch.Tensor:
        present = (candidate_indices == target_indices[..., None]).any(dim=-1)
        forced = candidate_indices.clone()
        forced[..., -1] = torch.where(present, forced[..., -1], target_indices)
        return forced

    def forward(
        self,
        horizontal_fused: torch.Tensor,
        typewell_fused: torch.Tensor,
        coarse_logits: torch.Tensor,
        h_indices: torch.Tensor,
        target_indices: torch.Tensor | None = None,
        force_target: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # horizontal_fused [B,Lh,D], typewell_fused [B,Lt,D]
        # coarse_logits [B,P,Lt], h_indices [B,P]
        k = min(self.top_k, coarse_logits.shape[-1])
        candidates = coarse_logits.topk(k, dim=-1).indices
        if force_target:
            if target_indices is None:
                raise ValueError("target_indices required when force_target=True.")
            candidates = self._force_target(candidates, target_indices)

        dim = horizontal_fused.shape[-1]
        h_gather = h_indices[..., None].expand(-1, -1, dim)
        h = horizontal_fused.gather(1, h_gather)  # [B,P,D]

        t_expanded = typewell_fused[:, None].expand(-1, h.shape[1], -1, -1)
        t_gather = candidates[..., None].expand(-1, -1, -1, dim)
        t = t_expanded.gather(2, t_gather)  # [B,P,K,D]

        q = self.query(h).view(*h.shape[:-1], self.num_heads, self.head_dim)
        key = self.key(t).view(*t.shape[:-1], self.num_heads, self.head_dim)
        attention_score = torch.einsum("bphd,bpkhd->bpkh", q, key).mean(dim=-1)
        attention_score = attention_score / math.sqrt(self.head_dim)

        h_pair = h[:, :, None].expand_as(t)
        relative = (
            candidates.to(h.dtype) / max(typewell_fused.shape[1] - 1, 1)
        ).unsqueeze(-1)
        pair_features = torch.cat(
            [h_pair, t, (h_pair - t).abs(), relative], dim=-1
        )
        bias = self.pair_bias(pair_features).squeeze(-1)
        coarse_candidate_score = coarse_logits.gather(-1, candidates)
        return self.coarse_weight * coarse_candidate_score + attention_score + bias, candidates


def candidate_class_targets(
    candidate_indices: torch.Tensor,
    target_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    matches = candidate_indices == target_indices[..., None]
    present = matches.any(dim=-1)
    target_class = matches.float().argmax(dim=-1)
    return target_class, present


def _shift_sequence(sequence: torch.Tensor, delta: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return output[i] = sequence[i + delta] and a validity mask.

    sequence: [B, L, D]
    """
    if sequence.ndim != 3:
        raise ValueError("sequence must have shape [B, L, D].")
    batch, length, _ = sequence.shape
    output = torch.zeros_like(sequence)
    valid = torch.zeros(batch, length, 1, device=sequence.device, dtype=sequence.dtype)

    if delta < 0:
        width = -delta
        if width < length:
            output[:, width:] = sequence[:, : length - width]
            valid[:, width:] = 1
    elif delta > 0:
        width = delta
        if width < length:
            output[:, : length - width] = sequence[:, width:]
            valid[:, : length - width] = 1
    else:
        output = sequence
        valid.fill_(1)
    return output, valid


def ordered_context_descriptor(sequence: torch.Tensor, radius: int) -> torch.Tensor:
    """Build an explicit left-center-right geological descriptor.

    For each position i, the descriptor is:

        [left_mean, center, right_mean, center-left_mean, right_mean-center]

    Left and right are kept separate, so the descriptor preserves the ordered
    geological context around a motif.
    """
    if radius <= 0:
        raise ValueError("radius must be positive.")

    left_values, left_masks = [], []
    right_values, right_masks = [], []
    for distance in range(1, radius + 1):
        shifted, valid = _shift_sequence(sequence, -distance)
        left_values.append(shifted)
        left_masks.append(valid)
        shifted, valid = _shift_sequence(sequence, distance)
        right_values.append(shifted)
        right_masks.append(valid)

    left = torch.stack(left_values).sum(dim=0) / torch.stack(left_masks).sum(dim=0).clamp_min(1)
    right = torch.stack(right_values).sum(dim=0) / torch.stack(right_masks).sum(dim=0).clamp_min(1)
    center = sequence
    return torch.cat([left, center, right, center - left, right - center], dim=-1)


class OrderedContextMatcher(nn.Module):
    """Parameter-free cross-scale ordered-context matcher.

    Each selected horizontal context radius is compared with each Typewell
    context radius.  When enabled, reversed Typewell order is evaluated too,
    allowing local signed TVT progression without a Transformer.
    """

    def __init__(self, cfg: OrderedContextConfig) -> None:
        super().__init__()
        self.cfg = cfg

    @staticmethod
    def _gather_positions(sequence: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        gather = indices[..., None].expand(-1, -1, sequence.shape[-1])
        return sequence.gather(1, gather)

    def similarity(
        self,
        horizontal_features: Dict[str, torch.Tensor],
        typewell_features: Dict[str, torch.Tensor],
        horizontal_indices: torch.Tensor,
    ) -> torch.Tensor:
        scores: list[torch.Tensor] = []

        for level in self.cfg.feature_levels:
            horizontal_descriptors = [
                ordered_context_descriptor(horizontal_features[level], radius)
                for radius in self.cfg.radii
            ]
            typewell_forward = [
                ordered_context_descriptor(typewell_features[level], radius)
                for radius in self.cfg.radii
            ]

            if self.cfg.orientation_invariant:
                reversed_input = torch.flip(typewell_features[level], dims=[1])
                typewell_reverse = [
                    torch.flip(ordered_context_descriptor(reversed_input, radius), dims=[1])
                    for radius in self.cfg.radii
                ]
            else:
                typewell_reverse = typewell_forward

            for horizontal_descriptor in horizontal_descriptors:
                selected = self._gather_positions(horizontal_descriptor, horizontal_indices)
                selected = F.normalize(selected, dim=-1)

                for forward, reverse in zip(typewell_forward, typewell_reverse):
                    score_forward = torch.einsum(
                        "bpd,bkd->bpk",
                        selected,
                        F.normalize(forward, dim=-1),
                    )
                    if self.cfg.orientation_invariant:
                        score_reverse = torch.einsum(
                            "bpd,bkd->bpk",
                            selected,
                            F.normalize(reverse, dim=-1),
                        )
                        score = torch.maximum(score_forward, score_reverse)
                    else:
                        score = score_forward
                    scores.append(score)

        return torch.stack(scores, dim=0).mean(dim=0) / max(float(self.cfg.temperature), 1.0e-6)


def linear_sample_sequence(sequence: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Linearly sample [B, L, D] at arbitrary positions [B, ...]."""
    if sequence.ndim != 3:
        raise ValueError("sequence must have shape [B, L, D].")
    batch, length, channels = sequence.shape
    if positions.shape[0] != batch:
        raise ValueError("positions and sequence must share the batch dimension.")

    position = positions.clamp(0, length - 1 - 1.0e-5)
    lower = position.floor().long()
    upper = (lower + 1).clamp_max(length - 1)
    alpha = (position - lower.to(position.dtype)).unsqueeze(-1)

    flat_lower = lower.reshape(batch, -1)
    flat_upper = upper.reshape(batch, -1)
    lower_value = sequence.gather(
        1,
        flat_lower[..., None].expand(-1, -1, channels),
    ).reshape(*lower.shape, channels)
    upper_value = sequence.gather(
        1,
        flat_upper[..., None].expand(-1, -1, channels),
    ).reshape(*upper.shape, channels)
    return (1 - alpha) * lower_value + alpha * upper_value


class DeformationAwareTopKRefiner(nn.Module):
    """Parameter-free signed-scale window matcher over coarse candidates.

    For each candidate Typewell index, the refiner samples a Typewell feature
    window under signed scale hypotheses:

        type_position = candidate + scale * horizontal_offset

    Negative scales represent locally reversed TVT progression.  This block is
    intentionally non-neural so we can test whether explicit local deformation
    is useful before learning a larger module.
    """

    def __init__(self, cfg: DeformationConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def candidate_deformation_scores(
        self,
        horizontal_features: Dict[str, torch.Tensor],
        typewell_features: Dict[str, torch.Tensor],
        horizontal_indices: torch.Tensor,
        candidate_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        offsets = torch.arange(
            -self.cfg.radius,
            self.cfg.radius + 1,
            device=horizontal_indices.device,
            dtype=next(iter(horizontal_features.values())).dtype,
        )

        level_scores: list[torch.Tensor] = []
        for level in self.cfg.feature_levels:
            horizontal_positions = horizontal_indices[:, :, None].to(offsets.dtype) + offsets[None, None, :]
            horizontal_window = linear_sample_sequence(horizontal_features[level], horizontal_positions)
            horizontal_window = F.normalize(horizontal_window, dim=-1)

            scale_scores: list[torch.Tensor] = []
            for scale in self.cfg.scales:
                type_positions = (
                    candidate_indices[:, :, :, None].to(offsets.dtype)
                    + float(scale) * offsets[None, None, None, :]
                )
                type_window = linear_sample_sequence(typewell_features[level], type_positions)
                type_window = F.normalize(type_window, dim=-1)
                score = (horizontal_window[:, :, None] * type_window).sum(dim=-1).mean(dim=-1)
                scale_scores.append(score)

            level_scores.append(torch.stack(scale_scores, dim=-1))

        all_scale_scores = torch.stack(level_scores, dim=0).mean(dim=0)
        best_score, best_scale_index = all_scale_scores.max(dim=-1)
        scales = torch.tensor(self.cfg.scales, device=best_scale_index.device, dtype=best_score.dtype)
        best_scale = scales[best_scale_index]
        return best_score, best_scale, all_scale_scores

    def refine(
        self,
        coarse_logits: torch.Tensor,
        horizontal_features: Dict[str, torch.Tensor],
        typewell_features: Dict[str, torch.Tensor],
        horizontal_indices: torch.Tensor,
        deformation_weight: float,
    ) -> Dict[str, torch.Tensor]:
        top_k = min(int(self.cfg.top_k), coarse_logits.shape[-1])
        candidate_indices = coarse_logits.topk(top_k, dim=-1).indices
        coarse_candidate_logits = coarse_logits.gather(-1, candidate_indices)
        deformation_score, best_scale, scale_scores = self.candidate_deformation_scores(
            horizontal_features,
            typewell_features,
            horizontal_indices,
            candidate_indices,
        )
        refined_candidate_logits = coarse_candidate_logits + float(deformation_weight) * deformation_score
        selected_slot = refined_candidate_logits.argmax(dim=-1, keepdim=True)
        selected_index = candidate_indices.gather(-1, selected_slot).squeeze(-1)
        selected_scale = best_scale.gather(-1, selected_slot).squeeze(-1)
        return {
            "candidate_indices": candidate_indices,
            "coarse_candidate_logits": coarse_candidate_logits,
            "deformation_scores": deformation_score,
            "scale_scores": scale_scores,
            "best_scale_per_candidate": best_scale,
            "refined_candidate_logits": refined_candidate_logits,
            "selected_index": selected_index,
            "selected_scale": selected_scale,
        }


def local_path_rate(path_index: torch.Tensor, horizontal_indices: torch.Tensor, radius: int = 2) -> torch.Tensor:
    """Estimate signed local Typewell-bin rate from the true synthetic path."""
    length = path_index.shape[-1]
    left = (horizontal_indices - radius).clamp_min(0)
    right = (horizontal_indices + radius).clamp_max(length - 1)
    left_value = path_index.gather(1, left)
    right_value = path_index.gather(1, right)
    denominator = (right - left).to(path_index.dtype).clamp_min(1)
    return (right_value - left_value) / denominator


def prediction_metrics(prediction: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    error = (prediction - target).abs().float()
    return {
        "exact": float((error == 0).float().mean()),
        "within_5_bins": float((error <= 5).float().mean()),
        "within_10_bins": float((error <= 10).float().mean()),
        "median_abs_error_bins": float(error.median()),
        "mean_abs_error_bins": float(error.mean()),
    }


def candidate_coverage(candidate_indices: torch.Tensor, target: torch.Tensor) -> float:
    return float((candidate_indices == target[..., None]).any(dim=-1).float().mean())


def local_signed_rate(
    path_index: torch.Tensor,
    horizontal_indices: torch.Tensor,
    radius: int = 2,
) -> torch.Tensor:
    """Central finite-difference rate in Typewell bins per horizontal sample."""
    if path_index.ndim != 2 or horizontal_indices.ndim != 2:
        raise ValueError("path_index and horizontal_indices must have shape [B, L].")
    length = path_index.shape[-1]
    left = (horizontal_indices - radius).clamp_min(0)
    right = (horizontal_indices + radius).clamp_max(length - 1)
    left_value = path_index.gather(1, left)
    right_value = path_index.gather(1, right)
    denominator = (right - left).to(path_index.dtype).clamp_min(1)
    return (right_value - left_value) / denominator


def nearest_rate_index(rate: torch.Tensor, rates: tuple[float, ...]) -> torch.Tensor:
    bank = torch.tensor(rates, device=rate.device, dtype=rate.dtype)
    return (rate[..., None] - bank).abs().argmin(dim=-1)


class LocalRateHead(nn.Module):
    """Tiny residual predictor around an available geometric rate."""

    def __init__(self, fused_dim: int, cfg: LocalRateConfig) -> None:
        super().__init__()
        self.cfg = cfg
        hidden = max(12, fused_dim // 2)
        self.net = nn.Sequential(
            nn.LayerNorm(fused_dim + 1),
            nn.Linear(fused_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    @staticmethod
    def gather(sequence: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        gather = indices[..., None].expand(-1, -1, sequence.shape[-1])
        return sequence.gather(1, gather)

    def forward(
        self,
        horizontal_fused: torch.Tensor,
        horizontal_indices: torch.Tensor,
        geometry_rate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        selected = self.gather(horizontal_fused, horizontal_indices)
        raw = self.net(torch.cat([selected, geometry_rate[..., None]], dim=-1))
        residual = torch.tanh(raw[..., 0]) * float(self.cfg.max_residual_rate)
        sigma01 = torch.sigmoid(raw[..., 1])
        sigma = float(self.cfg.min_predicted_sigma) + sigma01 * (
            float(self.cfg.max_predicted_sigma) - float(self.cfg.min_predicted_sigma)
        )
        prediction = geometry_rate + residual
        return prediction, sigma, residual


class SignedRateWindowMatcher(nn.Module):
    """Dense local matching under a small bank of signed traversal rates."""

    def __init__(self, cfg: LocalRateConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.register_buffer("rate_bank", torch.tensor(cfg.rates, dtype=torch.float32), persistent=False)

    def _horizontal_windows(
        self,
        sequence: torch.Tensor,
        horizontal_indices: torch.Tensor,
    ) -> torch.Tensor:
        offsets = torch.arange(
            -self.cfg.radius,
            self.cfg.radius + 1,
            device=sequence.device,
            dtype=sequence.dtype,
        )
        positions = horizontal_indices[..., None].to(sequence.dtype) + offsets
        return linear_sample_sequence(sequence, positions)

    def _typewell_windows_all_centers(
        self,
        sequence: torch.Tensor,
        rate: float,
    ) -> torch.Tensor:
        batch, length, _ = sequence.shape
        offsets = torch.arange(
            -self.cfg.radius,
            self.cfg.radius + 1,
            device=sequence.device,
            dtype=sequence.dtype,
        )
        centers = torch.arange(length, device=sequence.device, dtype=sequence.dtype)
        positions = centers[None, :, None] + float(rate) * offsets[None, None, :]
        positions = positions.expand(batch, -1, -1)
        return linear_sample_sequence(sequence, positions)

    def score_volume(
        self,
        horizontal_features: Dict[str, torch.Tensor],
        typewell_features: Dict[str, torch.Tensor],
        horizontal_indices: torch.Tensor,
    ) -> torch.Tensor:
        level_volumes: list[torch.Tensor] = []
        for level in self.cfg.feature_levels:
            horizontal_window = self._horizontal_windows(horizontal_features[level], horizontal_indices)
            horizontal_window = F.normalize(horizontal_window, dim=-1)

            rate_scores: list[torch.Tensor] = []
            for rate in self.cfg.rates:
                typewell_window = self._typewell_windows_all_centers(typewell_features[level], rate)
                typewell_window = F.normalize(typewell_window, dim=-1)
                score = torch.einsum("bpwd,bkwd->bpk", horizontal_window, typewell_window)
                score = score / float(horizontal_window.shape[-2])
                rate_scores.append(score)
            level_volumes.append(torch.stack(rate_scores, dim=-1))

        return torch.stack(level_volumes, dim=0).mean(dim=0) / max(float(self.cfg.temperature), 1.0e-6)

    def aggregate(
        self,
        score_volume: torch.Tensor,
        predicted_rate: torch.Tensor | None = None,
        predicted_sigma: torch.Tensor | float | None = None,
        mode: str = "logsumexp",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bank = self.rate_bank.to(device=score_volume.device, dtype=score_volume.dtype)
        conditioned = score_volume
        if predicted_rate is not None:
            if predicted_sigma is None:
                predicted_sigma = float(self.cfg.rate_prior_sigma)
            if torch.is_tensor(predicted_sigma):
                sigma = predicted_sigma.to(score_volume.dtype).clamp_min(1.0e-3)
            else:
                sigma = torch.full_like(predicted_rate, float(predicted_sigma))
            rate_prior = -0.5 * ((bank[None, None, :] - predicted_rate[..., None]) / sigma[..., None]).square()
            conditioned = conditioned + rate_prior[:, :, None, :]

        best_rate_index = conditioned.argmax(dim=-1)
        best_rate = bank[best_rate_index]

        if mode == "max":
            position_logits = conditioned.max(dim=-1).values
        elif mode == "logsumexp":
            position_logits = torch.logsumexp(conditioned, dim=-1)
        else:
            raise ValueError("mode must be 'max' or 'logsumexp'.")
        return position_logits, best_rate

    def rate_at_targets(
        self,
        score_volume: torch.Tensor,
        target_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gather = target_indices[..., None, None].expand(-1, -1, 1, score_volume.shape[-1])
        target_rate_scores = score_volume.gather(2, gather).squeeze(2)
        index = target_rate_scores.argmax(dim=-1)
        bank = self.rate_bank.to(device=score_volume.device, dtype=score_volume.dtype)
        return bank[index], target_rate_scores


def rate_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    zero_threshold: float = 0.35,
) -> dict[str, float]:
    error = (prediction - target).abs()
    target_sign = torch.where(target.abs() <= zero_threshold, torch.zeros_like(target), torch.sign(target))
    prediction_sign = torch.where(
        prediction.abs() <= zero_threshold,
        torch.zeros_like(prediction),
        torch.sign(prediction),
    )
    return {
        "mae_rate": float(error.mean()),
        "median_abs_rate_error": float(error.median()),
        "direction_accuracy": float((prediction_sign == target_sign).float().mean()),
        "within_0.5": float((error <= 0.5).float().mean()),
        "within_1.0": float((error <= 1.0).float().mean()),
    }


def canonical_rate_bank_test(device: torch.device | str = "cpu") -> dict[str, float]:
    """Verify exact signed-rate recovery on controlled feature sequences."""
    device = torch.device(device)
    torch.manual_seed(123)
    length = 121
    dim = 6
    center = 60
    radius = 4
    rates = (-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0)

    base = torch.randn(1, length, dim, device=device)
    base_cf = base.transpose(1, 2)
    kernel = torch.tensor([0.2, 0.6, 0.2], device=device).view(1, 1, -1)
    base_cf = F.conv1d(F.pad(base_cf, (1, 1), mode="reflect"), kernel.expand(dim, 1, -1), groups=dim)
    base = base_cf.transpose(1, 2)

    offsets = torch.arange(-radius, radius + 1, device=device, dtype=base.dtype)
    rows = {}
    for true_rate in (-1.5, 0.0, 1.5):
        positions = center + true_rate * offsets
        query = linear_sample_sequence(base, positions[None, :])
        query = F.normalize(query, dim=-1)
        scores = []
        for rate in rates:
            candidate = linear_sample_sequence(base, (center + rate * offsets)[None, :])
            candidate = F.normalize(candidate, dim=-1)
            scores.append((query * candidate).sum(dim=-1).mean())
        score_tensor = torch.stack(scores)
        recovered = float(rates[int(score_tensor.argmax())])
        rows[f"true_{true_rate:+.1f}"] = recovered

    passed = all(abs(rows[f"true_{r:+.1f}"] - r) < 1.0e-6 for r in (-1.5, 0.0, 1.5))
    rows["passed"] = float(passed)
    return rows


class GeologicalWorkupHead(nn.Module):
    """Preliminary geological interpretation heads before path decoding.

    The module does not decode TVT and does not predict an anchor residual. It
    produces auditable intermediate quantities a geologist would establish
    before committing to a Typewell path:
      - horizontal local regime logits;
      - durable anchor-break logits;
      - Typewell ambiguity logits;
      - dense geological evidence logits over Typewell positions.
    """

    def __init__(self, fused_dim: int, cfg: GeologicalWorkupConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or GeologicalWorkupConfig()
        self.horizontal_context = nn.Sequential(
            nn.Linear(fused_dim + 2, self.cfg.hidden),
            nn.SiLU(),
            nn.Linear(self.cfg.hidden, self.cfg.hidden),
            nn.SiLU(),
        )
        self.regime_head = nn.Linear(self.cfg.hidden, self.cfg.regime_classes)
        self.break_head = nn.Linear(self.cfg.hidden, 1)
        self.typewell_context = nn.Sequential(
            nn.Linear(fused_dim, self.cfg.hidden),
            nn.SiLU(),
            nn.Linear(self.cfg.hidden, self.cfg.hidden),
            nn.SiLU(),
        )
        self.ambiguity_head = nn.Linear(self.cfg.hidden, 1)
        self.query = nn.Linear(self.cfg.hidden, self.cfg.evidence_dim, bias=False)
        self.key = nn.Linear(self.cfg.hidden, self.cfg.evidence_dim, bias=False)
        self.relative_bias = nn.Sequential(
            nn.Linear(1, self.cfg.hidden // 2),
            nn.SiLU(),
            nn.Linear(self.cfg.hidden // 2, 1),
        )

    @staticmethod
    def _gather(sequence: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        gather = indices[..., None].expand(-1, -1, sequence.shape[-1])
        return sequence.gather(1, gather)

    def forward(
        self,
        horizontal_features: Dict[str, torch.Tensor],
        typewell_features: Dict[str, torch.Tensor],
        horizontal_indices: torch.Tensor,
        geometry_rate: torch.Tensor | None = None,
        anchor_error: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h = self._gather(horizontal_features["fused"], horizontal_indices)
        if geometry_rate is None:
            geometry_rate = torch.zeros(h.shape[:2], device=h.device, dtype=h.dtype)
        if anchor_error is None:
            anchor_error = torch.zeros(h.shape[:2], device=h.device, dtype=h.dtype)
        h_ctx = self.horizontal_context(torch.cat([h, geometry_rate[..., None], anchor_error[..., None]], dim=-1))
        t_ctx = self.typewell_context(typewell_features["fused"])

        q = F.normalize(self.query(h_ctx), dim=-1)
        k = F.normalize(self.key(t_ctx), dim=-1)
        evidence = torch.einsum("bpd,bkd->bpk", q, k) / max(float(self.cfg.temperature), 1.0e-6)

        h_pos = horizontal_indices.to(h.dtype)
        h_pos = h_pos / max(horizontal_features["fused"].shape[1] - 1, 1)
        t_pos = torch.linspace(0, 1, typewell_features["fused"].shape[1], device=h.device, dtype=h.dtype)
        relative = (t_pos[None, None, :] - h_pos[:, :, None]).unsqueeze(-1)
        evidence = evidence + self.relative_bias(relative).squeeze(-1)

        return {
            "regime_logits": self.regime_head(h_ctx),
            "break_logits": self.break_head(h_ctx).squeeze(-1),
            "typewell_ambiguity_logits": self.ambiguity_head(t_ctx).squeeze(-1),
            "evidence_logits": evidence,
        }
