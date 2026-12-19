"""Reference-calibrated 1D denoising, matching and appearance reconstruction."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _group_count(channels: int, maximum: int = 8) -> int:
    groups = min(maximum, channels)
    while channels % groups:
        groups -= 1
    return groups


def sample_typewell(typewell: Tensor, position: Tensor) -> Tensor:
    """Linearly sample ``typewell`` at continuous bin positions."""
    if typewell.ndim != 3 or typewell.shape[1] != 1:
        raise ValueError("typewell must have shape [B, 1, N_TVT]")
    if position.ndim != 2 or position.shape[0] != typewell.shape[0]:
        raise ValueError("position must have shape [B, N_MD]")
    maximum = typewell.shape[-1] - 1
    clipped = position.clamp(0.0, float(maximum))
    lower = torch.floor(clipped).long()
    upper = torch.clamp(lower + 1, max=maximum)
    weight = clipped - lower.to(clipped.dtype)
    values = typewell[:, 0]
    low_value = torch.gather(values, 1, lower)
    high_value = torch.gather(values, 1, upper)
    return ((1.0 - weight) * low_value + weight * high_value).unsqueeze(1)


class ConvNormAct1d(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 5):
        super().__init__(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(),
        )


class ResidualFiLMBlock1d(nn.Module):
    def __init__(self, channels: int, condition_dim: int, dilation: int = 1):
        super().__init__()
        self.norm1 = nn.GroupNorm(_group_count(channels), channels)
        self.conv1 = nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(_group_count(channels), channels)
        self.conv2 = nn.Conv1d(channels, channels, 5, padding=2 * dilation, dilation=dilation)
        self.condition = nn.Linear(condition_dim, 2 * channels)
        nn.init.zeros_(self.condition.weight)
        nn.init.zeros_(self.condition.bias)

    def forward(self, signal: Tensor, condition: Tensor) -> Tensor:
        hidden = self.conv1(F.silu(self.norm1(signal)))
        hidden = self.norm2(hidden)
        scale, shift = self.condition(condition).chunk(2, dim=-1)
        hidden = hidden * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        hidden = self.conv2(F.silu(hidden))
        return signal + hidden


class BlurDownsample1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.register_buffer("kernel", torch.tensor([1.0, 3.0, 3.0, 1.0]).view(1, 1, 4) / 8.0)
        self.project = nn.Conv1d(in_channels, out_channels, 1)

    def forward(self, signal: Tensor) -> Tensor:
        kernel = self.kernel.to(dtype=signal.dtype).expand(signal.shape[1], 1, -1)
        blurred = F.conv1d(F.pad(signal, (1, 2), mode="reflect"), kernel, groups=signal.shape[1])
        return self.project(blurred[..., ::2])


class DegradationEncoder1d(nn.Module):
    """Estimate global and local degradation codes from the known prefix."""

    def __init__(self, global_dim: int = 64, local_channels: int = 16, hidden: int = 32):
        super().__init__()
        self.local = nn.Sequential(
            ConvNormAct1d(4, hidden, 7),
            nn.Conv1d(hidden, hidden, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(hidden, local_channels, 3, padding=1),
        )
        self.global_encoder = nn.Sequential(
            BlurDownsample1d(local_channels, 2 * hidden),
            nn.SiLU(),
            BlurDownsample1d(2 * hidden, 2 * hidden),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.global_head = nn.Linear(2 * hidden, global_dim)

    def forward(self, observed: Tensor, visible_canonical: Tensor, visible_mask: Tensor) -> tuple[Tensor, Tensor]:
        mask = visible_mask.to(observed.dtype)
        inputs = torch.cat(
            [observed * mask, visible_canonical * mask, (observed - visible_canonical) * mask, mask],
            dim=1,
        )
        local = self.local(inputs)
        global_code = self.global_head(self.global_encoder(local).squeeze(-1))
        return global_code, local


class ReferenceCalibratedDenoiser1d(nn.Module):
    """Non-causal conditional 1D U-Net with identity initialization."""

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        condition_dim: int = 64,
        local_channels: int = 16,
    ):
        super().__init__()
        self.stem = ConvNormAct1d(1 + local_channels, channels[0], 7)
        self.encoders = nn.ModuleList(
            ResidualFiLMBlock1d(channel, condition_dim, dilation=min(2**index, 4))
            for index, channel in enumerate(channels)
        )
        self.downsamples = nn.ModuleList(
            BlurDownsample1d(channels[index], channels[index + 1])
            for index in range(len(channels) - 1)
        )
        self.bottleneck = nn.ModuleList(
            [ResidualFiLMBlock1d(channels[-1], condition_dim, 2), ResidualFiLMBlock1d(channels[-1], condition_dim, 4)]
        )
        self.up_projects = nn.ModuleList()
        self.mergers = nn.ModuleList()
        self.decoders = nn.ModuleList()
        current = channels[-1]
        for skip_channels in reversed(channels[:-1]):
            self.up_projects.append(nn.Conv1d(current, skip_channels, 3, padding=1))
            self.mergers.append(ConvNormAct1d(2 * skip_channels, skip_channels, 3))
            self.decoders.append(ResidualFiLMBlock1d(skip_channels, condition_dim, 1))
            current = skip_channels
        self.correction_head = nn.Conv1d(channels[0], 1, 1)
        self.log_variance_head = nn.Conv1d(channels[0], 1, 1)
        nn.init.normal_(self.correction_head.weight, mean=0.0, std=1.0e-3)
        nn.init.zeros_(self.correction_head.bias)
        nn.init.normal_(self.log_variance_head.weight, mean=0.0, std=1.0e-3)
        nn.init.constant_(self.log_variance_head.bias, -2.0)

    def forward(self, observed: Tensor, global_code: Tensor, local_code: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.stem(torch.cat([observed, local_code], dim=1))
        skips: list[Tensor] = []
        for index, block in enumerate(self.encoders):
            hidden = block(hidden, global_code)
            skips.append(hidden)
            if index < len(self.downsamples):
                hidden = self.downsamples[index](hidden)
        for block in self.bottleneck:
            hidden = block(hidden, global_code)
        for project, merge, block, skip in zip(
            self.up_projects,
            self.mergers,
            self.decoders,
            reversed(skips[:-1]),
        ):
            hidden = F.interpolate(hidden, size=skip.shape[-1], mode="linear", align_corners=False)
            hidden = project(hidden)
            hidden = merge(torch.cat([hidden, skip], dim=1))
            hidden = block(hidden, global_code)
        correction = self.correction_head(hidden)
        clean = observed + correction
        log_variance = self.log_variance_head(hidden).clamp(-8.0, 4.0)
        return clean, log_variance


class SignalEncoder1d(nn.Module):
    def __init__(self, embedding_dim: int = 64, hidden: int = 64):
        super().__init__()
        self.network = nn.Sequential(
            ConvNormAct1d(1, hidden, 9),
            nn.Conv1d(hidden, hidden, 5, padding=2, dilation=1),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 5, padding=4, dilation=2),
            nn.SiLU(),
            nn.Conv1d(hidden, embedding_dim, 5, padding=8, dilation=4),
        )

    def forward(self, signal: Tensor) -> Tensor:
        return F.normalize(self.network(signal).transpose(1, 2), dim=-1, eps=1.0e-6)


class AppearanceForwardModel1d(nn.Module):
    """Bounded appearance model; it cannot resample or move the canonical signal."""

    def __init__(self, condition_dim: int = 64, local_channels: int = 16, kernel_size: int = 9):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd")
        self.kernel_size = int(kernel_size)
        self.global_head = nn.Linear(condition_dim, 3 + self.kernel_size)
        self.drift_head = nn.Sequential(
            ConvNormAct1d(1 + local_channels, 32, 9),
            nn.Conv1d(32, 1, 9, padding=4),
        )

    def forward(self, canonical: Tensor, global_code: Tensor, local_code: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        parameters = self.global_head(global_code)
        log_gain, offset, log_noise = parameters[:, :3].unbind(dim=-1)
        kernel = torch.softmax(parameters[:, 3:], dim=-1)
        gain = torch.exp(0.4 * torch.tanh(log_gain))
        offset = 0.5 * torch.tanh(offset)
        noise_scale = F.softplus(log_noise) + 1.0e-4
        radius = self.kernel_size // 2
        padded = F.pad(canonical, (radius, radius), mode="reflect")
        grouped_input = padded.transpose(0, 1)
        grouped_kernel = kernel.unsqueeze(1)
        blurred = F.conv1d(grouped_input, grouped_kernel, groups=canonical.shape[0]).transpose(0, 1)
        drift = 0.5 * torch.tanh(self.drift_head(torch.cat([canonical, local_code], dim=1)))
        reconstructed = gain[:, None, None] * blurred + offset[:, None, None] + drift
        return reconstructed, {
            "appearance_gain": gain,
            "appearance_offset": offset,
            "appearance_kernel": kernel,
            "appearance_drift": drift,
            "appearance_noise_scale": noise_scale,
        }


@dataclass(frozen=True)
class ReferenceCalibratedTypewellConfig:
    denoiser_channels: tuple[int, ...] = (32, 64, 128, 256)
    degradation_dim: int = 64
    degradation_local_channels: int = 16
    embedding_dim: int = 64
    embedding_hidden: int = 64
    appearance_kernel_size: int = 9
    visible_sigma_bins: float = 1.0


class ReferenceCalibratedTypewellModel(nn.Module):
    """Joint appearance canonicalization and non-monotone TVT matching model."""

    def __init__(self, config: ReferenceCalibratedTypewellConfig | None = None):
        super().__init__()
        self.config = config or ReferenceCalibratedTypewellConfig()
        cfg = self.config
        self.degradation_encoder = DegradationEncoder1d(
            global_dim=cfg.degradation_dim,
            local_channels=cfg.degradation_local_channels,
        )
        self.denoiser = ReferenceCalibratedDenoiser1d(
            channels=cfg.denoiser_channels,
            condition_dim=cfg.degradation_dim,
            local_channels=cfg.degradation_local_channels,
        )
        self.horizontal_encoder = SignalEncoder1d(cfg.embedding_dim, cfg.embedding_hidden)
        self.typewell_encoder = SignalEncoder1d(cfg.embedding_dim, cfg.embedding_hidden)
        self.appearance_model = AppearanceForwardModel1d(
            condition_dim=cfg.degradation_dim,
            local_channels=cfg.degradation_local_channels,
            kernel_size=cfg.appearance_kernel_size,
        )
        self.log_temperature = nn.Parameter(torch.tensor(0.0))

    def encode_degradation(
        self,
        horizontal_gr: Tensor,
        typewell_gr: Tensor,
        visible_position: Tensor,
        visible_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if visible_mask.ndim == 2:
            visible_mask = visible_mask.unsqueeze(1)
        visible_canonical = sample_typewell(typewell_gr, visible_position) * visible_mask
        return self.degradation_encoder(horizontal_gr, visible_canonical, visible_mask)

    def match_denoised(
        self,
        denoised: Tensor,
        typewell_gr: Tensor,
        visible_position: Tensor,
        visible_mask: Tensor,
    ) -> dict[str, Tensor]:
        if visible_mask.ndim == 2:
            visible_mask = visible_mask.unsqueeze(1)
        horizontal_features = self.horizontal_encoder(denoised)
        typewell_features = self.typewell_encoder(typewell_gr)
        temperature = F.softplus(self.log_temperature) + 0.05
        logits = torch.einsum("bnd,bmd->bnm", horizontal_features, typewell_features) / temperature

        tvt_grid = torch.arange(typewell_gr.shape[-1], device=logits.device, dtype=logits.dtype)
        visible_prior = -0.5 * (
            (tvt_grid[None, None, :] - visible_position[:, :, None])
            / max(float(self.config.visible_sigma_bins), 1.0e-3)
        ).square()
        logits = torch.where(visible_mask.transpose(1, 2).bool(), visible_prior, logits)
        probabilities = torch.softmax(logits, dim=-1)
        expected_position = torch.sum(probabilities * tvt_grid[None, None, :], dim=-1)
        position_variance = torch.sum(
            probabilities * (tvt_grid[None, None, :] - expected_position[:, :, None]).square(),
            dim=-1,
        )
        canonical_readout = torch.einsum("bnm,bcm->bcn", probabilities, typewell_gr)
        entropy = -torch.sum(probabilities * torch.log(probabilities.clamp_min(1.0e-8)), dim=-1)
        return {
            "horizontal_features": horizontal_features,
            "typewell_features": typewell_features,
            "position_logits": logits,
            "position_probabilities": probabilities,
            "expected_position": expected_position,
            "position_variance": position_variance,
            "position_entropy": entropy,
            "canonical_readout": canonical_readout,
        }

    def forward(
        self,
        horizontal_gr: Tensor,
        typewell_gr: Tensor,
        visible_position: Tensor,
        visible_mask: Tensor,
    ) -> dict[str, Tensor]:
        if horizontal_gr.ndim != 3 or horizontal_gr.shape[1] != 1:
            raise ValueError("horizontal_gr must have shape [B, 1, N_MD]")
        if visible_mask.ndim == 2:
            visible_mask = visible_mask.unsqueeze(1)
        if visible_mask.shape != horizontal_gr.shape:
            raise ValueError("visible_mask must have shape [B, 1, N_MD] or [B, N_MD]")
        global_code, local_code = self.encode_degradation(
            horizontal_gr, typewell_gr, visible_position, visible_mask
        )
        denoised, log_variance = self.denoiser(horizontal_gr, global_code, local_code)
        matching = self.match_denoised(denoised, typewell_gr, visible_position, visible_mask)
        reconstructed_observation, appearance = self.appearance_model(
            matching["canonical_readout"],
            global_code,
            local_code,
        )
        return {
            "denoised_gr": denoised,
            "denoising_log_variance": log_variance,
            "degradation_global": global_code,
            "degradation_local": local_code,
            **matching,
            "reconstructed_observation": reconstructed_observation,
            **appearance,
        }


__all__ = [
    "AppearanceForwardModel1d",
    "DegradationEncoder1d",
    "ReferenceCalibratedDenoiser1d",
    "ReferenceCalibratedTypewellConfig",
    "ReferenceCalibratedTypewellModel",
    "SignalEncoder1d",
    "sample_typewell",
]
