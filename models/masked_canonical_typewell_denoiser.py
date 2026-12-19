"""Masked canonical-GR reconstruction conditioned on the complete Typewell."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.learned_matching_volume_denoiser import (
    DilatedSignalBlock,
    EfficientAnisotropicUNet2d,
    GroupedCorrelationVolume,
    MultiScaleSignalEncoder1d,
)
from models.probabilistic_typewell_reconstruction import (
    masked_mean,
    multiscale_signal_loss,
    signal_mixture_nll,
)


def _group_count(channels: int, preferred: int = 8) -> int:
    for groups in range(min(int(preferred), int(channels)), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _as_signal(value: Tensor, name: str) -> Tensor:
    if value.ndim == 3 and value.shape[1] == 1:
        value = value[:, 0]
    if value.ndim != 2:
        raise ValueError(f"{name} must have shape [B,N] or [B,1,N]")
    return value


def _as_xy(value: Tensor, name: str) -> Tensor:
    if value.ndim != 3 or value.shape[1] != 2:
        raise ValueError(f"{name} must have shape [B,2,N]")
    return value


class MultiChannelSignalEncoder1d(nn.Module):
    """Multi-scale context encoder for observed, known, and mask channels."""

    def __init__(self, in_channels: int, feature_dim: int, dropout: float) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, feature_dim, kernel_size=9, padding=4, bias=False),
            nn.GroupNorm(_group_count(feature_dim), feature_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            DilatedSignalBlock(feature_dim, 1, dropout),
            DilatedSignalBlock(feature_dim, 2, dropout),
            DilatedSignalBlock(feature_dim, 4, dropout),
            DilatedSignalBlock(feature_dim, 8, dropout),
        )
        self.output_norm = nn.GroupNorm(_group_count(feature_dim), feature_dim)

    def forward(self, channels: Tensor) -> Tensor:
        if channels.ndim != 3:
            raise ValueError("channels must have shape [B,C,N]")
        return self.output_norm(self.blocks(self.stem(channels)))


class AnchorCalibrationEncoder(nn.Module):
    """Encode the observed/canonical relationship in the visible prefix."""

    def __init__(self, feature_dim: int, dropout: float) -> None:
        super().__init__()
        self.encoder = MultiChannelSignalEncoder1d(4, feature_dim, dropout)
        self.projection = nn.Sequential(
            nn.Linear(feature_dim, 2 * feature_dim),
            nn.GELU(),
            nn.Linear(2 * feature_dim, 2 * feature_dim),
        )
        nn.init.zeros_(self.projection[-1].weight)
        nn.init.zeros_(self.projection[-1].bias)

    def forward(
        self, observed: Tensor, canonical: Tensor, valid_mask: Tensor
    ) -> tuple[Tensor, Tensor]:
        observed = _as_signal(observed, "anchor_observed")
        canonical = _as_signal(canonical, "anchor_canonical")
        valid_mask = _as_signal(valid_mask, "anchor_mask").to(observed.dtype).clamp(0, 1)
        if observed.shape != canonical.shape or observed.shape != valid_mask.shape:
            raise ValueError("anchor tensors must have identical shapes")
        known = canonical * valid_mask
        channels = torch.stack(
            [observed * valid_mask, known, (observed - known) * valid_mask, valid_mask],
            dim=1,
        )
        features = self.encoder(channels)
        denominator = valid_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pooled = (features * valid_mask[:, None]).sum(dim=-1) / denominator
        scale, shift = self.projection(pooled).chunk(2, dim=-1)
        return 0.25 * torch.tanh(scale), 0.25 * torch.tanh(shift)


@dataclass(frozen=True)
class MaskedCanonicalDenoiserConfig:
    feature_dim: int = 32
    correlation_groups: int = 8
    volume_channels: int = 24
    dropout: float = 0.05
    minimum_temperature: float = 0.05
    use_xy_geometry: bool = False


@dataclass(frozen=True)
class MaskedCanonicalLossConfig:
    readout_weight: float = 1.0
    visible_weight: float = 0.10
    derivative_weight: float = 0.20
    multiscale_weight: float = 0.20
    mixture_weight: float = 0.25
    support_weight: float = 0.0
    entropy_weight: float = 0.0
    huber_beta: float = 0.25
    signal_sigma: float = 0.25
    support_tolerance_ft: float = 5.0
    multiscale_windows: tuple[int, ...] = (5, 17, 33)
    mixture_chunk_size: int = 0


class MaskedCanonicalTypewellDenoiser(nn.Module):
    """Reconstruct masked canonical GR through a full-Typewell latent readout."""

    def __init__(self, config: MaskedCanonicalDenoiserConfig | None = None) -> None:
        super().__init__()
        self.config = config or MaskedCanonicalDenoiserConfig()
        cfg = self.config
        if cfg.feature_dim % cfg.correlation_groups:
            raise ValueError("feature_dim must be divisible by correlation_groups")
        self.horizontal_encoder = MultiChannelSignalEncoder1d(
            4, cfg.feature_dim, cfg.dropout
        )
        if cfg.use_xy_geometry:
            self.geometry_encoder = MultiChannelSignalEncoder1d(
                2, cfg.feature_dim, cfg.dropout
            )
            self.geometry_projection = nn.Conv1d(
                cfg.feature_dim, cfg.feature_dim, kernel_size=1
            )
            nn.init.normal_(self.geometry_projection.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.geometry_projection.bias)
        else:
            self.geometry_encoder = None
            self.geometry_projection = None
        self.typewell_encoder = MultiScaleSignalEncoder1d(
            cfg.feature_dim, cfg.dropout
        )
        self.anchor_encoder = AnchorCalibrationEncoder(cfg.feature_dim, cfg.dropout)
        self.correlation = GroupedCorrelationVolume(
            cfg.feature_dim, cfg.correlation_groups
        )
        self.volume_network = EfficientAnisotropicUNet2d(
            cfg.correlation_groups + 2, cfg.volume_channels, cfg.dropout
        )
        self.score_head = nn.Conv2d(cfg.volume_channels, 1, kernel_size=1)
        self.log_temperature = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.score_head.weight)
        nn.init.zeros_(self.score_head.bias)

    def forward(
        self,
        horizontal_gr: Tensor,
        typewell_gr: Tensor,
        known_canonical_gr: Tensor,
        canonical_mask: Tensor,
        anchor_observed_gr: Tensor,
        anchor_canonical_gr: Tensor,
        anchor_mask: Tensor,
        horizontal_xy: Tensor | None = None,
        typewell_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        horizontal = _as_signal(horizontal_gr, "horizontal_gr")
        typewell = _as_signal(typewell_gr, "typewell_gr")
        known = _as_signal(known_canonical_gr, "known_canonical_gr")
        mask = _as_signal(canonical_mask, "canonical_mask").to(horizontal.dtype).clamp(0, 1)
        if horizontal.shape != known.shape or horizontal.shape != mask.shape:
            raise ValueError("horizontal, known canonical, and mask shapes must match")
        if typewell_mask is None:
            valid_typewell = torch.ones_like(typewell, dtype=torch.bool)
        else:
            valid_typewell = _as_signal(
                typewell_mask, "typewell_mask"
            ).to(dtype=torch.bool)
            if valid_typewell.shape != typewell.shape:
                raise ValueError("typewell_mask must align with typewell_gr")
            if torch.any(~valid_typewell.any(dim=-1)):
                raise ValueError("every Typewell must contain at least one valid sample")
        typewell = typewell * valid_typewell.to(typewell.dtype)

        # Enforce the information boundary even if the caller passes non-zero
        # target values at masked positions.
        known = known * mask
        horizontal_channels = torch.stack(
            [horizontal, known, mask, (horizontal - known) * mask], dim=1
        )
        horizontal_features = self.horizontal_encoder(horizontal_channels)
        if self.config.use_xy_geometry:
            if horizontal_xy is None:
                raise ValueError("horizontal_xy is required when use_xy_geometry=True")
            geometry = _as_xy(horizontal_xy, "horizontal_xy").to(horizontal.dtype)
            if geometry.shape[0] != horizontal.shape[0] or geometry.shape[-1] != horizontal.shape[-1]:
                raise ValueError("horizontal_xy must align with horizontal_gr")
            horizontal_features = horizontal_features + self.geometry_projection(
                self.geometry_encoder(geometry)
            )
        scale, shift = self.anchor_encoder(
            anchor_observed_gr, anchor_canonical_gr, anchor_mask
        )
        horizontal_features = horizontal_features * (1.0 + scale[:, :, None])
        horizontal_features = horizontal_features + shift[:, :, None]
        typewell_features = self.typewell_encoder(typewell)
        typewell_features = typewell_features * valid_typewell[:, None].to(
            typewell_features.dtype
        )
        grouped_correlation = self.correlation(horizontal_features, typewell_features)

        anchor_evidence = -(
            known[:, :, None].float() - typewell[:, None, :].float()
        ).abs() * mask[:, :, None].float()
        mask_volume = mask[:, None, :, None].expand(
            -1, 1, -1, typewell.shape[-1]
        )
        volume_input = torch.cat(
            [grouped_correlation, anchor_evidence[:, None], mask_volume], dim=1
        )
        hidden = self.volume_network(volume_input)
        residual_logits = self.score_head(hidden)[:, 0]
        base_logits = grouped_correlation.mean(dim=1)
        temperature = F.softplus(self.log_temperature) + float(
            self.config.minimum_temperature
        )
        logits = (base_logits + residual_logits) / temperature
        logits = logits.masked_fill(
            ~valid_typewell[:, None], torch.finfo(logits.dtype).min
        )
        probabilities = torch.softmax(logits.float(), dim=-1)
        reconstructed = torch.bmm(
            probabilities, typewell.float().unsqueeze(-1)
        ).squeeze(-1)
        entropy = -(
            probabilities * probabilities.clamp_min(1.0e-12).log()
        ).sum(dim=-1)
        return {
            "logits": logits,
            "probabilities": probabilities,
            "predicted_gr": reconstructed,
            "entropy": entropy,
            "grouped_correlation": grouped_correlation,
            "masked_known_canonical": known,
            "anchor_scale": scale,
            "anchor_shift": shift,
            "typewell_gr": typewell,
            "typewell_mask": valid_typewell,
        }


def physical_support_mass_loss(
    log_probabilities: Tensor,
    target_tvt: Tensor,
    tvt_grid: Tensor,
    weights: Tensor,
    tolerance_ft: float,
    typewell_mask: Tensor | None = None,
) -> Tensor:
    """Maximize probability mass inside a physical TVT tolerance."""
    distance = (tvt_grid[:, None, :] - target_tvt[:, :, None]).abs()
    positive = distance <= float(tolerance_ft)
    if typewell_mask is not None:
        valid = _as_signal(typewell_mask, "typewell_mask").to(dtype=torch.bool)
        if valid.shape != tvt_grid.shape:
            raise ValueError("typewell_mask must align with tvt_grid")
        positive = positive & valid[:, None, :]
        distance = distance.masked_fill(~valid[:, None, :], torch.inf)
    empty = ~positive.any(dim=-1, keepdim=True)
    if torch.any(empty):
        nearest = distance.argmin(dim=-1, keepdim=True)
        fallback = torch.zeros_like(positive).scatter_(-1, nearest, True)
        positive = torch.where(empty, fallback, positive)
    selected = log_probabilities.masked_fill(~positive, -torch.inf)
    row_loss = -torch.logsumexp(selected, dim=-1)
    return masked_mean(row_loss, weights)


def masked_canonical_objective(
    output: dict[str, Tensor],
    target_gr: Tensor,
    canonical_mask: Tensor,
    supervision_region: Tensor | None = None,
    config: MaskedCanonicalLossConfig | None = None,
    target_tvt: Tensor | None = None,
    tvt_grid: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    cfg = config or MaskedCanonicalLossConfig()
    target = _as_signal(target_gr, "target_gr").float()
    mask = _as_signal(canonical_mask, "canonical_mask").float().clamp(0, 1)
    prediction = _as_signal(output["predicted_gr"], "predicted_gr").float()
    region = torch.ones_like(mask) if supervision_region is None else _as_signal(
        supervision_region, "supervision_region"
    ).float().clamp(0, 1)
    hidden_weights = region * (1.0 - mask)
    visible_weights = region * mask
    rows = F.smooth_l1_loss(
        prediction, target, beta=float(cfg.huber_beta), reduction="none"
    )
    readout = masked_mean(rows, hidden_weights)
    visible = masked_mean(rows, visible_weights)

    pair_region = region[:, 1:] * region[:, :-1]
    pair_requires_prediction = 1.0 - mask[:, 1:] * mask[:, :-1]
    derivative_weights = pair_region * pair_requires_prediction
    derivative_rows = F.smooth_l1_loss(
        prediction[:, 1:] - prediction[:, :-1],
        target[:, 1:] - target[:, :-1],
        beta=float(cfg.huber_beta),
        reduction="none",
    )
    derivative = masked_mean(derivative_rows, derivative_weights)
    multiscale = multiscale_signal_loss(
        prediction,
        target,
        hidden_weights,
        cfg.multiscale_windows,
        cfg.huber_beta,
    )
    log_probabilities = output["probabilities"].float().clamp_min(1.0e-12).log()
    if "typewell_gr" not in output:
        raise KeyError("output must contain typewell_gr")
    mixture = signal_mixture_nll(
        log_probabilities,
        _as_signal(output["typewell_gr"], "typewell_gr").float(),
        target,
        hidden_weights,
        cfg.signal_sigma,
        cfg.mixture_chunk_size,
    )

    support = prediction.new_zeros(())
    if cfg.support_weight != 0.0:
        if target_tvt is None or tvt_grid is None:
            raise ValueError("target_tvt and tvt_grid are required for support loss")
        support = physical_support_mass_loss(
            log_probabilities,
            target_tvt.float(),
            tvt_grid.float(),
            hidden_weights,
            cfg.support_tolerance_ft,
            output.get("typewell_mask"),
        )
    entropy = masked_mean(output["entropy"].float(), hidden_weights)
    total = (
        float(cfg.readout_weight) * readout
        + float(cfg.visible_weight) * visible
        + float(cfg.derivative_weight) * derivative
        + float(cfg.multiscale_weight) * multiscale
        + float(cfg.mixture_weight) * mixture
        + float(cfg.support_weight) * support
        + float(cfg.entropy_weight) * entropy
    )
    squared = (prediction - target).square()
    hidden_rmse = torch.sqrt(masked_mean(squared, hidden_weights))
    return total, {
        "readout_loss": readout,
        "visible_loss": visible,
        "derivative_loss": derivative,
        "multiscale_loss": multiscale,
        "mixture_nll": mixture,
        "support_loss": support,
        "entropy_loss": entropy,
        "hidden_rmse": hidden_rmse,
        "hidden_count": hidden_weights.sum(),
    }


def overlapping_canonical_reconstruction(
    model: MaskedCanonicalTypewellDenoiser,
    horizontal_gr: Tensor,
    typewell_gr: Tensor,
    known_canonical_gr: Tensor,
    canonical_mask: Tensor,
    anchor_observed_gr: Tensor,
    anchor_canonical_gr: Tensor,
    anchor_mask: Tensor,
    patch_length: int = 128,
    core_length: int = 64,
    stride: int = 32,
    window_batch_size: int = 0,
    horizontal_xy: Tensor | None = None,
) -> dict[str, Tensor]:
    """Reconstruct a complete well from overlapping patch cores.

    This function remains differentiable. Validation can wrap it in
    ``torch.inference_mode`` while later whole-well regularization may retain
    gradients.
    """
    horizontal = _as_signal(horizontal_gr, "horizontal_gr")
    typewell = _as_signal(typewell_gr, "typewell_gr")
    known = _as_signal(known_canonical_gr, "known_canonical_gr")
    mask = _as_signal(canonical_mask, "canonical_mask")
    if horizontal.shape != known.shape or horizontal.shape != mask.shape:
        raise ValueError("full-well horizontal, known, and mask shapes must match")
    if not 0 < core_length <= patch_length or (patch_length - core_length) % 2:
        raise ValueError("expected 0 < core_length <= patch_length with an even halo")
    if stride <= 0 or stride > core_length:
        raise ValueError("stride must be in [1, core_length]")
    batch, length = horizontal.shape
    if core_length > length:
        raise ValueError("core_length exceeds full-well length")
    halo = (patch_length - core_length) // 2
    starts = list(range(0, max(length - core_length, 0) + 1, stride))
    final_start = length - core_length
    if not starts or starts[-1] != final_start:
        starts.append(final_start)

    patch_indices = []
    patch_valid = []
    for start in starts:
        raw = torch.arange(
            start - halo, start + core_length + halo, device=horizontal.device
        )
        patch_valid.append((raw >= 0) & (raw < length))
        patch_indices.append(raw.clamp(0, length - 1))
    indices = torch.stack(patch_indices)
    valid = torch.stack(patch_valid).to(horizontal.dtype)
    windows = len(starts)

    def gather(signal: Tensor, zero_outside: bool = False) -> Tensor:
        gathered = signal[:, indices].reshape(batch * windows, patch_length)
        if zero_outside:
            gathered = gathered * valid[None].expand(batch, -1, -1).reshape(
                batch * windows, patch_length
            )
        return gathered

    horizontal_patches = gather(horizontal)
    xy_patches = None
    if horizontal_xy is not None:
        xy = _as_xy(horizontal_xy, "horizontal_xy")
        if xy.shape[0] != batch or xy.shape[-1] != length:
            raise ValueError("horizontal_xy must align with the full well")
        xy_patches = torch.stack(
            [gather(xy[:, component]) for component in range(2)], dim=1
        )
    known_patches = gather(known, zero_outside=True)
    mask_patches = gather(mask, zero_outside=True)
    repeated_typewell = typewell[:, None].expand(-1, windows, -1).reshape(
        batch * windows, typewell.shape[-1]
    )
    repeated_anchor_observed = _as_signal(
        anchor_observed_gr, "anchor_observed_gr"
    )[:, None].expand(-1, windows, -1).reshape(batch * windows, -1)
    repeated_anchor_canonical = _as_signal(
        anchor_canonical_gr, "anchor_canonical_gr"
    )[:, None].expand(-1, windows, -1).reshape(batch * windows, -1)
    repeated_anchor_mask = _as_signal(anchor_mask, "anchor_mask")[:, None].expand(
        -1, windows, -1
    ).reshape(batch * windows, -1)

    chunk = int(window_batch_size) if window_batch_size > 0 else batch * windows
    predicted_parts = []
    entropy_parts = []
    for first in range(0, batch * windows, chunk):
        last = min(first + chunk, batch * windows)
        output = model(
            horizontal_patches[first:last],
            repeated_typewell[first:last],
            known_patches[first:last],
            mask_patches[first:last],
            repeated_anchor_observed[first:last],
            repeated_anchor_canonical[first:last],
            repeated_anchor_mask[first:last],
            horizontal_xy=(
                xy_patches[first:last] if xy_patches is not None else None
            ),
        )
        predicted_parts.append(output["predicted_gr"][:, halo : halo + core_length])
        entropy_parts.append(output["entropy"][:, halo : halo + core_length])
    predicted_cores = torch.cat(predicted_parts).reshape(batch, windows, core_length)
    entropy_cores = torch.cat(entropy_parts).reshape(batch, windows, core_length)

    blend = torch.hann_window(
        core_length, periodic=False, device=horizontal.device, dtype=predicted_cores.dtype
    ).clamp_min(0.05)
    prediction = predicted_cores.new_zeros(batch, length)
    entropy = predicted_cores.new_zeros(batch, length)
    weight = predicted_cores.new_zeros(length)
    for window_index, start in enumerate(starts):
        end = start + core_length
        prediction[:, start:end] += predicted_cores[:, window_index] * blend
        entropy[:, start:end] += entropy_cores[:, window_index] * blend
        weight[start:end] += blend
    denominator = weight.clamp_min(1.0e-6)
    return {
        "predicted_gr": prediction / denominator[None],
        "entropy": entropy / denominator[None],
        "overlap_weight": weight,
        "window_starts": torch.tensor(starts, device=horizontal.device),
    }


def _sample_irregular_signal(signal: Tensor, coordinates: Tensor, query: Tensor) -> Tensor:
    """Differentiably sample one 1D signal defined on increasing coordinates."""
    if signal.ndim != 1 or coordinates.ndim != 1 or signal.shape != coordinates.shape:
        raise ValueError("signal and coordinates must be matching 1D tensors")
    if torch.any(coordinates[1:] <= coordinates[:-1]):
        raise ValueError("coordinates must be strictly increasing")
    bounded = query.clamp(coordinates[0], coordinates[-1])
    right = torch.searchsorted(coordinates, bounded, right=False).clamp(1, len(coordinates) - 1)
    left = right - 1
    denominator = (coordinates[right] - coordinates[left]).clamp_min(1.0e-8)
    alpha = (bounded - coordinates[left]) / denominator
    return signal[left] * (1.0 - alpha) + signal[right] * alpha


def _sample_irregular_features(
    features: Tensor, coordinates: Tensor, query: Tensor
) -> Tensor:
    """Sample aligned ``[position, feature]`` values on irregular coordinates."""
    if features.ndim != 2 or coordinates.ndim != 1 or features.shape[0] != len(coordinates):
        raise ValueError("features must be [position, feature] on matching coordinates")
    if torch.any(coordinates[1:] <= coordinates[:-1]):
        raise ValueError("coordinates must be strictly increasing")
    bounded = query.clamp(coordinates[0], coordinates[-1])
    right = torch.searchsorted(coordinates, bounded, right=False).clamp(1, len(coordinates) - 1)
    left = right - 1
    denominator = (coordinates[right] - coordinates[left]).clamp_min(1.0e-8)
    alpha = ((bounded - coordinates[left]) / denominator)[:, None]
    return features[left] * (1.0 - alpha) + features[right] * alpha


def physical_overlapping_canonical_reconstruction(
    model: MaskedCanonicalTypewellDenoiser,
    md: Tensor,
    horizontal_gr: Tensor,
    typewell_gr: Tensor,
    known_canonical_gr: Tensor,
    canonical_mask: Tensor,
    anchor_observed_gr: Tensor,
    anchor_canonical_gr: Tensor,
    anchor_mask: Tensor,
    patch_width_ft: float = 1600.0,
    core_width_ft: float = 800.0,
    stride_ft: float = 400.0,
    patch_samples: int = 128,
    window_batch_size: int = 32,
    return_probabilities: bool = False,
    horizontal_xy: Tensor | None = None,
) -> dict[str, Tensor]:
    """Reconstruct native MD samples from fixed-width physical windows."""
    md = _as_signal(md, "md")
    horizontal = _as_signal(horizontal_gr, "horizontal_gr")
    typewell = _as_signal(typewell_gr, "typewell_gr")
    known = _as_signal(known_canonical_gr, "known_canonical_gr")
    mask = _as_signal(canonical_mask, "canonical_mask")
    if md.shape != horizontal.shape or md.shape != known.shape or md.shape != mask.shape:
        raise ValueError("md, horizontal, known, and mask shapes must match")
    xy = None
    if horizontal_xy is not None:
        xy = _as_xy(horizontal_xy, "horizontal_xy")
        if xy.shape[0] != md.shape[0] or xy.shape[-1] != md.shape[-1]:
            raise ValueError("horizontal_xy must align with md")
    if not 0 < core_width_ft <= patch_width_ft:
        raise ValueError("expected 0 < core_width_ft <= patch_width_ft")
    if stride_ft <= 0 or stride_ft > core_width_ft:
        raise ValueError("stride_ft must be in (0, core_width_ft]")
    if patch_samples < 4:
        raise ValueError("patch_samples must be at least four")
    all_predictions = []
    all_entropies = []
    all_weights = []
    all_probabilities = []
    starts_by_well: list[Tensor] = []

    for batch_index in range(md.shape[0]):
        coordinates = md[batch_index].float()
        span = float((coordinates[-1] - coordinates[0]).detach().cpu())
        if span <= 0.0:
            raise ValueError("well MD span must be positive")
        # A short well still defines a valid single physical window. Keep the
        # learned patch width and shrink only its supervised overlap-add core.
        well_core_width = min(float(core_width_ft), span)
        well_stride = min(float(stride_ft), well_core_width)
        halo_width = 0.5 * (float(patch_width_ft) - well_core_width)
        first = float(coordinates[0].detach().cpu())
        final = float(coordinates[-1].detach().cpu()) - well_core_width
        starts = list(
            np.arange(first, final + 0.5 * well_stride, well_stride, dtype=float)
        )
        if not starts or abs(starts[-1] - final) > 1.0e-4:
            starts.append(final)
        starts = sorted(set(round(value, 6) for value in starts))
        patch_gr = []
        patch_xy = []
        patch_known = []
        patch_mask = []
        core_local_masks = []
        core_grids = []
        for core_start in starts:
            patch_start = core_start - halo_width
            grid = torch.linspace(
                patch_start,
                patch_start + patch_width_ft,
                patch_samples,
                device=md.device,
                dtype=coordinates.dtype,
            )
            local_core = (grid >= core_start) & (grid <= core_start + well_core_width)
            patch_gr.append(
                _sample_irregular_signal(horizontal[batch_index].float(), coordinates, grid)
            )
            if xy is not None:
                patch_xy.append(
                    torch.stack(
                        [
                            _sample_irregular_signal(
                                xy[batch_index, component].float(), coordinates, grid
                            )
                            for component in range(2)
                        ],
                        dim=0,
                    )
                )
            sampled_known = _sample_irregular_signal(known[batch_index].float(), coordinates, grid)
            # Availability is categorical. Nearest-neighbor selection avoids
            # creating partially known canonical values at a mask boundary.
            nearest_right = torch.searchsorted(coordinates, grid.clamp(coordinates[0], coordinates[-1]))
            nearest_right = nearest_right.clamp(1, len(coordinates) - 1)
            nearest_left = nearest_right - 1
            choose_right = (
                (coordinates[nearest_right] - grid).abs()
                < (grid - coordinates[nearest_left]).abs()
            )
            nearest = torch.where(choose_right, nearest_right, nearest_left)
            sampled_mask = mask[batch_index, nearest].float()
            in_bounds = (grid >= coordinates[0]) & (grid <= coordinates[-1])
            sampled_mask = sampled_mask * in_bounds.to(sampled_mask.dtype)
            patch_known.append(sampled_known * sampled_mask)
            patch_mask.append(sampled_mask)
            core_local_masks.append(local_core)
            core_grids.append(grid[local_core])

        patch_gr_tensor = torch.stack(patch_gr)
        patch_xy_tensor = torch.stack(patch_xy) if patch_xy else None
        patch_known_tensor = torch.stack(patch_known)
        patch_mask_tensor = torch.stack(patch_mask)
        window_count = len(starts)
        repeated_typewell = typewell[batch_index : batch_index + 1].expand(window_count, -1)
        repeated_anchor_observed = _as_signal(
            anchor_observed_gr, "anchor_observed_gr"
        )[batch_index : batch_index + 1].expand(window_count, -1)
        repeated_anchor_canonical = _as_signal(
            anchor_canonical_gr, "anchor_canonical_gr"
        )[batch_index : batch_index + 1].expand(window_count, -1)
        repeated_anchor_mask = _as_signal(anchor_mask, "anchor_mask")[
            batch_index : batch_index + 1
        ].expand(window_count, -1)
        predicted_windows = []
        entropy_windows = []
        probability_windows = []
        chunk = max(1, int(window_batch_size))
        for window_start in range(0, window_count, chunk):
            window_end = min(window_start + chunk, window_count)
            output = model(
                patch_gr_tensor[window_start:window_end],
                repeated_typewell[window_start:window_end],
                patch_known_tensor[window_start:window_end],
                patch_mask_tensor[window_start:window_end],
                repeated_anchor_observed[window_start:window_end],
                repeated_anchor_canonical[window_start:window_end],
                repeated_anchor_mask[window_start:window_end],
                horizontal_xy=(
                    patch_xy_tensor[window_start:window_end]
                    if patch_xy_tensor is not None else None
                ),
            )
            predicted_windows.extend(output["predicted_gr"].unbind(0))
            entropy_windows.extend(output["entropy"].unbind(0))
            if return_probabilities:
                probability_windows.extend(output["probabilities"].float().unbind(0))

        prediction = horizontal.new_zeros(horizontal.shape[1], dtype=torch.float32)
        entropy = prediction.clone()
        weight = prediction.clone()
        probability = (
            horizontal.new_zeros(
                horizontal.shape[1], typewell.shape[1], dtype=torch.float32
            )
            if return_probabilities else None
        )
        for window_index, core_start in enumerate(starts):
            local_core = core_local_masks[window_index]
            core_grid = core_grids[window_index]
            core_prediction = predicted_windows[window_index][local_core]
            core_entropy = entropy_windows[window_index][local_core]
            blend = torch.hann_window(
                len(core_grid), periodic=False, device=md.device, dtype=torch.float32
            ).clamp_min(0.05)
            native = (coordinates >= core_start) & (
                coordinates <= core_start + well_core_width
            )
            native_md = coordinates[native]
            prediction[native] += _sample_irregular_signal(
                core_prediction.float(), core_grid, native_md
            ) * _sample_irregular_signal(blend, core_grid, native_md)
            entropy[native] += _sample_irregular_signal(
                core_entropy.float(), core_grid, native_md
            ) * _sample_irregular_signal(blend, core_grid, native_md)
            weight[native] += _sample_irregular_signal(blend, core_grid, native_md)
            if probability is not None:
                core_probability = probability_windows[window_index][local_core]
                probability[native] += _sample_irregular_features(
                    core_probability, core_grid, native_md
                ) * _sample_irregular_signal(blend, core_grid, native_md)[:, None]
        denominator = weight.clamp_min(1.0e-6)
        all_predictions.append(prediction / denominator)
        all_entropies.append(entropy / denominator)
        all_weights.append(weight)
        if probability is not None:
            normalized = probability / denominator[:, None]
            normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
            all_probabilities.append(normalized)
        starts_by_well.append(torch.tensor(starts, device=md.device))

    result = {
        "predicted_gr": torch.stack(all_predictions),
        "entropy": torch.stack(all_entropies),
        "overlap_weight": torch.stack(all_weights),
        "window_starts": starts_by_well,
    }
    if return_probabilities:
        result["probabilities"] = torch.stack(all_probabilities)
    return result


__all__ = [
    "MaskedCanonicalDenoiserConfig",
    "MaskedCanonicalLossConfig",
    "MaskedCanonicalTypewellDenoiser",
    "masked_canonical_objective",
    "overlapping_canonical_reconstruction",
    "physical_overlapping_canonical_reconstruction",
    "physical_support_mass_loss",
]
