"""Multi-resolution Typewell matching without treating its projection as clean GR.

The Typewell branch supervises a shared, coarse stratigraphic representation.
An independent horizontal-texture branch preserves information that cannot be
represented by the lower-resolution Typewell observation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.learned_matching_volume_denoiser import (
    EfficientAnisotropicUNet2d,
    GroupedCorrelationVolume,
    MultiScaleSignalEncoder1d,
)
from models.masked_canonical_typewell_denoiser import (
    AnchorCalibrationEncoder,
    MultiChannelSignalEncoder1d,
    _as_signal,
    _as_xy,
    physical_support_mass_loss,
)
from models.probabilistic_typewell_reconstruction import masked_mean


def _odd_window(value: int) -> int:
    value = max(int(value), 1)
    return value if value % 2 else value + 1


def lowpass_signal(signal: Tensor, window: int) -> Tensor:
    """Stable same-length low-pass used only to define signal scale bands."""
    signal = _as_signal(signal, "signal")
    kernel = min(_odd_window(window), signal.shape[-1] | 1)
    if kernel <= 1:
        return signal
    if kernel > signal.shape[-1]:
        kernel = signal.shape[-1] if signal.shape[-1] % 2 else signal.shape[-1] - 1
    padding = kernel // 2
    return F.avg_pool1d(
        F.pad(signal[:, None], (padding, padding), mode="replicate"),
        kernel_size=kernel,
        stride=1,
    )[:, 0]


class HorizontalTextureEncoder(nn.Module):
    """Local high-frequency encoder followed by within-patch self-attention."""

    def __init__(
        self,
        feature_dim: int,
        dropout: float,
        attention_heads: int,
        attention_layers: int,
    ) -> None:
        super().__init__()
        if feature_dim % attention_heads:
            raise ValueError("feature_dim must be divisible by attention_heads")
        self.local = MultiChannelSignalEncoder1d(2, feature_dim, dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=attention_heads,
            dim_feedforward=4 * feature_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context = nn.TransformerEncoder(
            layer, num_layers=max(int(attention_layers), 1),
            enable_nested_tensor=False,
        )
        self.output_norm = nn.LayerNorm(feature_dim)

    def forward(self, horizontal: Tensor, highpass: Tensor) -> Tensor:
        local = self.local(torch.stack([horizontal, highpass], dim=1))
        contextual = self.context(local.transpose(1, 2))
        return self.output_norm(contextual).transpose(1, 2)


@dataclass(frozen=True)
class MultiResolutionMatcherConfig:
    feature_dim: int = 32
    correlation_groups: int = 8
    volume_channels: int = 24
    dropout: float = 0.05
    attention_heads: int = 4
    attention_layers: int = 2
    texture_window_samples: int = 9
    minimum_temperature: float = 0.05
    use_xy_geometry: bool = False


@dataclass(frozen=True)
class MultiResolutionLossConfig:
    position_weight: float = 1.0
    coarse_readout_weight: float = 0.15
    horizontal_reconstruction_weight: float = 0.50
    texture_weight: float = 0.50
    texture_derivative_weight: float = 0.20
    orthogonality_weight: float = 0.02
    entropy_weight: float = 0.0
    position_tolerance_ft: float = 5.0
    huber_beta: float = 0.25


class MultiResolutionTypewellMatcher(nn.Module):
    """Match in a shared latent space while retaining horizontal-only texture."""

    def __init__(self, config: MultiResolutionMatcherConfig | None = None) -> None:
        super().__init__()
        self.config = config or MultiResolutionMatcherConfig()
        cfg = self.config
        if cfg.feature_dim % cfg.correlation_groups:
            raise ValueError("feature_dim must be divisible by correlation_groups")
        self.common_encoder = MultiChannelSignalEncoder1d(
            4, cfg.feature_dim, cfg.dropout
        )
        self.texture_encoder = HorizontalTextureEncoder(
            cfg.feature_dim,
            cfg.dropout,
            cfg.attention_heads,
            cfg.attention_layers,
        )
        self.typewell_encoder = MultiScaleSignalEncoder1d(
            cfg.feature_dim, cfg.dropout
        )
        self.anchor_encoder = AnchorCalibrationEncoder(cfg.feature_dim, cfg.dropout)
        if cfg.use_xy_geometry:
            self.geometry_encoder = MultiChannelSignalEncoder1d(
                2, cfg.feature_dim, cfg.dropout
            )
            self.geometry_projection = nn.Conv1d(cfg.feature_dim, cfg.feature_dim, 1)
        else:
            self.geometry_encoder = None
            self.geometry_projection = None
        self.correlation = GroupedCorrelationVolume(
            cfg.feature_dim, cfg.correlation_groups
        )
        self.volume_network = EfficientAnisotropicUNet2d(
            cfg.correlation_groups + 2, cfg.volume_channels, cfg.dropout
        )
        self.score_head = nn.Conv2d(cfg.volume_channels, 1, 1)
        self.horizontal_head = nn.Sequential(
            nn.Conv1d(cfg.feature_dim, cfg.feature_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(cfg.feature_dim, 1, 1),
        )
        self.texture_head = nn.Sequential(
            nn.Conv1d(cfg.feature_dim, cfg.feature_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(cfg.feature_dim, 1, 1),
        )
        self.log_temperature = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.score_head.weight)
        nn.init.zeros_(self.score_head.bias)

    def forward_texture(self, horizontal_gr: Tensor) -> dict[str, Tensor]:
        """Run the horizontal-only branch without building the MD x TVT volume."""
        horizontal = _as_signal(horizontal_gr, "horizontal_gr")
        highpass = horizontal - lowpass_signal(
            horizontal, self.config.texture_window_samples
        )
        texture = self.texture_encoder(horizontal, highpass)
        return {
            "horizontal_reconstruction": self.horizontal_head(texture)[:, 0],
            "texture_reconstruction": self.texture_head(texture)[:, 0],
            "horizontal_highpass": highpass,
            "texture_features": texture,
        }

    def forward(
        self,
        horizontal_gr: Tensor,
        typewell_gr: Tensor,
        known_typewell_projection: Tensor,
        projection_mask: Tensor,
        anchor_observed_gr: Tensor,
        anchor_typewell_projection: Tensor,
        anchor_mask: Tensor,
        horizontal_xy: Tensor | None = None,
        typewell_mask: Tensor | None = None,
        compute_texture: bool = True,
    ) -> dict[str, Tensor]:
        horizontal = _as_signal(horizontal_gr, "horizontal_gr")
        typewell = _as_signal(typewell_gr, "typewell_gr")
        known = _as_signal(
            known_typewell_projection, "known_typewell_projection"
        )
        mask = _as_signal(projection_mask, "projection_mask").to(
            horizontal.dtype
        ).clamp(0, 1)
        if horizontal.shape != known.shape or horizontal.shape != mask.shape:
            raise ValueError("horizontal, known projection, and mask must align")
        if typewell_mask is None:
            valid_typewell = torch.ones_like(typewell, dtype=torch.bool)
        else:
            valid_typewell = _as_signal(typewell_mask, "typewell_mask").bool()
            if valid_typewell.shape != typewell.shape:
                raise ValueError("typewell_mask must align with typewell_gr")
        known = known * mask
        common_channels = torch.stack(
            [horizontal, known, mask, (horizontal - known) * mask], dim=1
        )
        common = self.common_encoder(common_channels)
        if self.config.use_xy_geometry:
            if horizontal_xy is None:
                raise ValueError("horizontal_xy is required when geometry is enabled")
            xy = _as_xy(horizontal_xy, "horizontal_xy").to(horizontal.dtype)
            common = common + self.geometry_projection(self.geometry_encoder(xy))
        scale, shift = self.anchor_encoder(
            anchor_observed_gr, anchor_typewell_projection, anchor_mask
        )
        common = common * (1.0 + scale[:, :, None]) + shift[:, :, None]
        typewell_features = self.typewell_encoder(
            typewell * valid_typewell.to(typewell.dtype)
        )
        typewell_features = typewell_features * valid_typewell[:, None].to(
            typewell_features.dtype
        )
        grouped_correlation = self.correlation(common, typewell_features)
        anchor_evidence = -(
            known[:, :, None].float() - typewell[:, None, :].float()
        ).abs() * mask[:, :, None].float()
        mask_volume = mask[:, None, :, None].expand(-1, 1, -1, typewell.shape[-1])
        volume = torch.cat(
            [grouped_correlation, anchor_evidence[:, None], mask_volume], dim=1
        )
        residual_logits = self.score_head(self.volume_network(volume))[:, 0]
        temperature = F.softplus(self.log_temperature) + float(
            self.config.minimum_temperature
        )
        logits = (grouped_correlation.mean(dim=1) + residual_logits) / temperature
        logits = logits.masked_fill(
            ~valid_typewell[:, None], torch.finfo(logits.dtype).min
        )
        probabilities = torch.softmax(logits.float(), dim=-1)
        typewell_readout = torch.bmm(
            probabilities, typewell.float().unsqueeze(-1)
        ).squeeze(-1)
        entropy = -(
            probabilities * probabilities.clamp_min(1.0e-12).log()
        ).sum(dim=-1)
        result = {
            "logits": logits,
            "probabilities": probabilities,
            "typewell_projected_readout": typewell_readout,
            "common_features": common,
            "grouped_correlation": grouped_correlation,
            "entropy": entropy,
            "typewell_gr": typewell,
            "typewell_mask": valid_typewell,
        }
        if compute_texture:
            # Horizontal reconstruction is deliberately texture-only. Its loss
            # cannot pull the common matcher representation toward an identity map.
            result.update(self.forward_texture(horizontal))
        return result


def multiresolution_texture_objective(
    output: dict[str, Tensor],
    horizontal_gr: Tensor,
    supervision_region: Tensor,
    config: MultiResolutionLossConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Optimize texture preservation without constructing matching activations."""
    cfg = config or MultiResolutionLossConfig()
    horizontal = _as_signal(horizontal_gr, "horizontal_gr").float()
    region = _as_signal(supervision_region, "supervision_region").float().clamp(0, 1)
    horizontal_rows = F.smooth_l1_loss(
        output["horizontal_reconstruction"].float(),
        horizontal,
        beta=cfg.huber_beta,
        reduction="none",
    )
    horizontal_reconstruction = masked_mean(horizontal_rows, region)
    texture_target = output["horizontal_highpass"].detach().float()
    texture_prediction = output["texture_reconstruction"].float()
    texture_rows = F.smooth_l1_loss(
        texture_prediction, texture_target, beta=cfg.huber_beta, reduction="none"
    )
    texture = masked_mean(texture_rows, region)
    derivative_region = region[:, 1:] * region[:, :-1]
    texture_derivative_rows = F.smooth_l1_loss(
        texture_prediction[:, 1:] - texture_prediction[:, :-1],
        texture_target[:, 1:] - texture_target[:, :-1],
        beta=cfg.huber_beta,
        reduction="none",
    )
    texture_derivative = masked_mean(texture_derivative_rows, derivative_region)
    total = (
        cfg.horizontal_reconstruction_weight * horizontal_reconstruction
        + cfg.texture_weight * texture
        + cfg.texture_derivative_weight * texture_derivative
    )
    return total, {
        "horizontal_reconstruction_loss": horizontal_reconstruction,
        "texture_loss": texture,
        "texture_derivative_loss": texture_derivative,
    }


def multiresolution_matching_objective(
    output: dict[str, Tensor],
    horizontal_gr: Tensor,
    typewell_projected_gr: Tensor,
    projection_mask: Tensor,
    supervision_region: Tensor,
    target_tvt: Tensor,
    tvt_grid: Tensor,
    config: MultiResolutionLossConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Train position and signal-scale tasks without conflating their targets."""
    cfg = config or MultiResolutionLossConfig()
    horizontal = _as_signal(horizontal_gr, "horizontal_gr").float()
    projected = _as_signal(
        typewell_projected_gr, "typewell_projected_gr"
    ).float()
    mask = _as_signal(projection_mask, "projection_mask").float().clamp(0, 1)
    region = _as_signal(supervision_region, "supervision_region").float().clamp(0, 1)
    hidden = region * (1.0 - mask)
    log_probabilities = output["probabilities"].float().clamp_min(1.0e-12).log()
    zero = log_probabilities.sum() * 0.0
    position = zero
    if cfg.position_weight:
        position = physical_support_mass_loss(
            log_probabilities,
            _as_signal(target_tvt, "target_tvt").float(),
            _as_signal(tvt_grid, "tvt_grid").float(),
            hidden,
            cfg.position_tolerance_ft,
            output.get("typewell_mask"),
        )

    coarse_readout = zero
    if cfg.coarse_readout_weight:
        coarse_prediction = lowpass_signal(
            output["typewell_projected_readout"].float(), 9
        )
        coarse_target = lowpass_signal(projected, 9)
        coarse_rows = F.smooth_l1_loss(
            coarse_prediction, coarse_target, beta=cfg.huber_beta, reduction="none"
        )
        coarse_readout = masked_mean(coarse_rows, hidden)

    horizontal_reconstruction = texture = texture_derivative = zero
    if (
        cfg.horizontal_reconstruction_weight
        or cfg.texture_weight
        or cfg.texture_derivative_weight
    ):
        _, texture_parts = multiresolution_texture_objective(
            output, horizontal, region, cfg
        )
        horizontal_reconstruction = texture_parts[
            "horizontal_reconstruction_loss"
        ]
        texture = texture_parts["texture_loss"]
        texture_derivative = texture_parts["texture_derivative_loss"]

    orthogonality = zero
    if cfg.orthogonality_weight:
        common = F.normalize(output["common_features"].float(), dim=1)
        detail = F.normalize(output["texture_features"].float(), dim=1)
        orthogonality = masked_mean((common * detail).sum(dim=1).square(), region)
    entropy = zero
    if cfg.entropy_weight:
        entropy = masked_mean(output["entropy"].float(), hidden)
    total = (
        cfg.position_weight * position
        + cfg.coarse_readout_weight * coarse_readout
        + cfg.horizontal_reconstruction_weight * horizontal_reconstruction
        + cfg.texture_weight * texture
        + cfg.texture_derivative_weight * texture_derivative
        + cfg.orthogonality_weight * orthogonality
        + cfg.entropy_weight * entropy
    )
    return total, {
        "position_loss": position,
        "coarse_readout_loss": coarse_readout,
        "horizontal_reconstruction_loss": horizontal_reconstruction,
        "texture_loss": texture,
        "texture_derivative_loss": texture_derivative,
        "orthogonality_loss": orthogonality,
        "entropy_loss": entropy,
        "hidden_count": hidden.sum(),
    }


__all__ = [
    "MultiResolutionLossConfig",
    "MultiResolutionMatcherConfig",
    "MultiResolutionTypewellMatcher",
    "lowpass_signal",
    "multiresolution_matching_objective",
]
