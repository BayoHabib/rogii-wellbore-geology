"""Learned MD-by-TVT matching-volume denoiser.

The module keeps the legacy deterministic matching image as an interpretable
auxiliary representation, but learns additional 1D signal embeddings and an
efficient grouped correlation volume. Only appearance channels are predicted;
anchor and coordinate channels bypass the denoiser unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from models.typewell_matching_image import build_matching_image_torch


def _group_count(channels: int, preferred: int = 8) -> int:
    for groups in range(min(int(preferred), int(channels)), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


@dataclass(frozen=True)
class LearnedVolumeDenoiserConfig:
    appearance_channels: int = 12
    structural_channels: int = 4
    signal_dim: int = 32
    correlation_groups: int = 8
    deterministic_dim: int = 8
    base_channels: int = 24
    latent_channels: int = 8
    dropout: float = 0.05
    correction_scale: float = 1.0


@dataclass(frozen=True)
class VolumeDenoiserLossConfig:
    reconstruction_weight: float = 1.0
    md_gradient_weight: float = 0.25
    tvt_gradient_weight: float = 0.25
    multiscale_weight: float = 0.20
    identity_weight: float = 0.10
    huber_beta: float = 0.25
    multiscale_windows: tuple[tuple[int, int], ...] = ((3, 1), (9, 3), (17, 5))


class DilatedSignalBlock(nn.Module):
    """Depthwise residual signal block with bounded activation workspace."""

    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_group_count(channels), channels)
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=5,
            padding=2 * int(dilation),
            dilation=int(dilation),
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Sequential(
            nn.Conv1d(channels, 2 * channels, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(2 * channels, channels, kernel_size=1),
        )

    def forward(self, signal: Tensor) -> Tensor:
        hidden = self.depthwise(F.gelu(self.norm(signal)))
        return signal + self.pointwise(hidden)


class MultiScaleSignalEncoder1d(nn.Module):
    """Learn local morphology and long GR context without fixed derivatives."""

    def __init__(self, feature_dim: int, dropout: float) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, feature_dim, kernel_size=9, padding=4, bias=False),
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

    def forward(self, signal: Tensor) -> Tensor:
        if signal.ndim == 2:
            signal = signal[:, None]
        if signal.ndim != 3 or signal.shape[1] != 1:
            raise ValueError("signal must have shape [B,N] or [B,1,N]")
        return self.output_norm(self.blocks(self.stem(signal)))


class GroupedCorrelationVolume(nn.Module):
    """Compute multi-head correlations in O(B*G*N_md*N_tvt) memory."""

    def __init__(self, feature_dim: int, groups: int) -> None:
        super().__init__()
        if feature_dim % groups:
            raise ValueError("feature_dim must be divisible by correlation groups")
        self.groups = int(groups)
        self.group_dim = int(feature_dim // groups)
        self.horizontal_projection = nn.Conv1d(feature_dim, feature_dim, 1, bias=False)
        self.typewell_projection = nn.Conv1d(feature_dim, feature_dim, 1, bias=False)
        self.log_temperature = nn.Parameter(torch.zeros(groups))

    def forward(self, horizontal: Tensor, typewell: Tensor) -> Tensor:
        batch, channels, n_md = horizontal.shape
        if typewell.shape[:2] != (batch, channels):
            raise ValueError("horizontal and Typewell feature dimensions differ")
        n_tvt = typewell.shape[-1]
        h = self.horizontal_projection(horizontal).reshape(
            batch, self.groups, self.group_dim, n_md
        )
        t = self.typewell_projection(typewell).reshape(
            batch, self.groups, self.group_dim, n_tvt
        )
        h = F.normalize(h, dim=2, eps=1.0e-6)
        t = F.normalize(t, dim=2, eps=1.0e-6)
        correlation = torch.einsum("bgdi,bgdj->bgij", h, t)
        temperature = self.log_temperature.exp().clamp(0.25, 4.0)[None, :, None, None]
        return correlation * temperature


class AnisotropicResidualBlock2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.input_projection = (
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
            if in_channels != out_channels
            else nn.Identity()
        )
        self.norm = nn.GroupNorm(_group_count(in_channels), in_channels)
        self.md_depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(9, 3),
            padding=(4, 1),
            groups=in_channels,
            bias=False,
        )
        self.tvt_depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=(3, 9),
            padding=(1, 4),
            groups=in_channels,
            bias=False,
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * in_channels, out_channels, 1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
        )

    def forward(self, volume: Tensor) -> Tensor:
        hidden = F.gelu(self.norm(volume))
        branches = torch.cat(
            [self.md_depthwise(hidden), self.tvt_depthwise(hidden)], dim=1
        )
        return F.gelu(self.input_projection(volume) + self.fusion(branches))


class EfficientAnisotropicUNet2d(nn.Module):
    """Two-level U-Net; feature maps dominate memory rather than parameters."""

    def __init__(self, in_channels: int, base: int, dropout: float) -> None:
        super().__init__()
        self.enc0 = AnisotropicResidualBlock2d(in_channels, base, dropout)
        self.down1 = nn.Conv2d(base, 2 * base, 3, stride=2, padding=1, bias=False)
        self.enc1 = AnisotropicResidualBlock2d(2 * base, 2 * base, dropout)
        self.down2 = nn.Conv2d(2 * base, 4 * base, 3, stride=2, padding=1, bias=False)
        self.bottleneck = AnisotropicResidualBlock2d(4 * base, 4 * base, dropout)
        self.dec1 = AnisotropicResidualBlock2d(6 * base, 2 * base, dropout)
        self.dec0 = AnisotropicResidualBlock2d(3 * base, base, dropout)

    def forward(self, volume: Tensor) -> Tensor:
        enc0 = self.enc0(volume)
        enc1 = self.enc1(self.down1(enc0))
        bottleneck = self.bottleneck(self.down2(enc1))
        up1 = F.interpolate(
            bottleneck, size=enc1.shape[-2:], mode="bilinear", align_corners=False
        )
        dec1 = self.dec1(torch.cat([up1, enc1], dim=1))
        up0 = F.interpolate(dec1, size=enc0.shape[-2:], mode="bilinear", align_corners=False)
        return self.dec0(torch.cat([up0, enc0], dim=1))


class LearnedMatchingVolumeDenoiser(nn.Module):
    """Denoise appearance evidence while retaining an unconstrained latent volume."""

    def __init__(self, config: LearnedVolumeDenoiserConfig | None = None) -> None:
        super().__init__()
        self.config = config or LearnedVolumeDenoiserConfig()
        cfg = self.config
        if cfg.signal_dim % cfg.correlation_groups:
            raise ValueError("signal_dim must be divisible by correlation_groups")
        self.horizontal_encoder = MultiScaleSignalEncoder1d(cfg.signal_dim, cfg.dropout)
        self.typewell_encoder = MultiScaleSignalEncoder1d(cfg.signal_dim, cfg.dropout)
        self.correlation = GroupedCorrelationVolume(
            cfg.signal_dim, cfg.correlation_groups
        )
        self.deterministic_projection = nn.Sequential(
            nn.Conv2d(cfg.appearance_channels, cfg.deterministic_dim, 1, bias=False),
            nn.GroupNorm(_group_count(cfg.deterministic_dim), cfg.deterministic_dim),
            nn.GELU(),
        )
        input_channels = (
            cfg.deterministic_dim + cfg.correlation_groups + cfg.structural_channels
        )
        self.volume_network = EfficientAnisotropicUNet2d(
            input_channels, cfg.base_channels, cfg.dropout
        )
        self.correction_head = nn.Conv2d(
            cfg.base_channels, cfg.appearance_channels, kernel_size=1
        )
        self.latent_head = nn.Conv2d(
            cfg.base_channels, cfg.latent_channels, kernel_size=1
        )
        nn.init.normal_(self.correction_head.weight, mean=0.0, std=1.0e-3)
        nn.init.zeros_(self.correction_head.bias)

    def forward(
        self,
        horizontal_gr: Tensor,
        typewell_gr: Tensor,
        visible_position: Tensor,
        visible_mask: Tensor,
        deterministic_image: Tensor | None = None,
    ) -> dict[str, Tensor]:
        cfg = self.config
        image = deterministic_image
        if image is None:
            image = build_matching_image_torch(
                horizontal_gr, typewell_gr, visible_position, visible_mask
            )
        expected_channels = cfg.appearance_channels + cfg.structural_channels
        if image.ndim != 4 or image.shape[1] != expected_channels:
            raise ValueError(
                f"deterministic image must have shape [B,{expected_channels},N_md,N_tvt]"
            )
        appearance = image[:, : cfg.appearance_channels]
        structure = image[:, cfg.appearance_channels :]
        horizontal_features = self.horizontal_encoder(horizontal_gr)
        typewell_features = self.typewell_encoder(typewell_gr)
        learned_correlation = self.correlation(horizontal_features, typewell_features)
        network_input = torch.cat(
            [
                self.deterministic_projection(appearance),
                learned_correlation,
                structure,
            ],
            dim=1,
        )
        hidden = self.volume_network(network_input)
        correction = float(cfg.correction_scale) * self.correction_head(hidden)
        cleaned_appearance = appearance + correction
        cleaned_image = torch.cat([cleaned_appearance, structure], dim=1)
        return {
            "deterministic_image": image,
            "learned_correlation": learned_correlation,
            "correction": correction,
            "cleaned_appearance": cleaned_appearance,
            "cleaned_matching_image": cleaned_image,
            "latent_volume": self.latent_head(hidden),
        }


def _huber(prediction: Tensor, target: Tensor, beta: float) -> Tensor:
    return F.smooth_l1_loss(
        prediction.float(), target.float(), beta=float(beta), reduction="mean"
    )


def _multiscale_loss(
    prediction: Tensor,
    target: Tensor,
    windows: tuple[tuple[int, int], ...],
    beta: float,
) -> Tensor:
    losses: list[Tensor] = []
    for md_window, tvt_window in windows:
        md_kernel = min(int(md_window), prediction.shape[-2])
        tvt_kernel = min(int(tvt_window), prediction.shape[-1])
        md_kernel -= 1 - md_kernel % 2
        tvt_kernel -= 1 - tvt_kernel % 2
        if md_kernel <= 1 and tvt_kernel <= 1:
            continue
        kernel = (max(md_kernel, 1), max(tvt_kernel, 1))
        padding = (kernel[0] // 2, kernel[1] // 2)
        pred_scale = F.avg_pool2d(
            prediction.float(), kernel, stride=1, padding=padding, count_include_pad=False
        )
        target_scale = F.avg_pool2d(
            target.float(), kernel, stride=1, padding=padding, count_include_pad=False
        )
        losses.append(_huber(pred_scale, target_scale, beta))
    return torch.stack(losses).mean() if losses else prediction.new_zeros(())


def volume_denoiser_objective(
    output: dict[str, Tensor],
    clean_matching_image: Tensor,
    config: VolumeDenoiserLossConfig | None = None,
    identity_output: dict[str, Tensor] | None = None,
    identity_target_matching_image: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    cfg = config or VolumeDenoiserLossConfig()
    prediction = output["cleaned_appearance"]
    target = clean_matching_image[:, : prediction.shape[1]]
    reconstruction = _huber(prediction, target, cfg.huber_beta)
    md_gradient = _huber(
        prediction[:, :, 1:] - prediction[:, :, :-1],
        target[:, :, 1:] - target[:, :, :-1],
        cfg.huber_beta,
    )
    tvt_gradient = _huber(
        prediction[:, :, :, 1:] - prediction[:, :, :, :-1],
        target[:, :, :, 1:] - target[:, :, :, :-1],
        cfg.huber_beta,
    )
    multiscale = _multiscale_loss(
        prediction, target, cfg.multiscale_windows, cfg.huber_beta
    )
    identity = prediction.new_zeros((), dtype=torch.float32)
    if identity_output is not None:
        identity_target = (
            clean_matching_image
            if identity_target_matching_image is None
            else identity_target_matching_image
        )
        identity_target = identity_target[
            :, : identity_output["cleaned_appearance"].shape[1]
        ]
        identity = _huber(
            identity_output["cleaned_appearance"], identity_target, cfg.huber_beta
        )
    total = (
        float(cfg.reconstruction_weight) * reconstruction
        + float(cfg.md_gradient_weight) * md_gradient
        + float(cfg.tvt_gradient_weight) * tvt_gradient
        + float(cfg.multiscale_weight) * multiscale
        + float(cfg.identity_weight) * identity
    )
    return total, {
        "reconstruction_loss": reconstruction,
        "md_gradient_loss": md_gradient,
        "tvt_gradient_loss": tvt_gradient,
        "multiscale_loss": multiscale,
        "identity_loss": identity,
        "appearance_rmse": torch.sqrt(
            torch.mean((prediction.float() - target.float()).square())
        ),
    }


__all__ = [
    "GroupedCorrelationVolume",
    "LearnedMatchingVolumeDenoiser",
    "LearnedVolumeDenoiserConfig",
    "MultiScaleSignalEncoder1d",
    "VolumeDenoiserLossConfig",
    "volume_denoiser_objective",
]
