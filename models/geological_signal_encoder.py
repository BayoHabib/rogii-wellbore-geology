"""Dual-domain, physically multi-scale encoder for GR signal matching.

Horizontal GR and projected Typewell GR pass through distinct acquisition
stems, then through one shared geological trunk.  Every level preserves the
input sampling grid so local phase and layer boundaries remain available to a
later matcher.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class GeologicalSignalEncoderConfig:
    input_channels: int = 2
    hidden_channels: int = 96
    embedding_channels: int = 64
    expansion: int = 3
    kernel_size: int = 5
    context_scales_ft: tuple[float, ...] = (8.0, 24.0, 64.0, 128.0)
    sample_spacing_ft: float = 1.0
    dropout: float = 0.05


class _ChannelLayerNorm(nn.Module):
    """LayerNorm over channels without mixing positions or padded length."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, features: Tensor) -> Tensor:
        return self.norm(features.transpose(1, 2)).transpose(1, 2)


def _dilations_for_contexts(
    contexts_ft: tuple[float, ...],
    sample_spacing_ft: float,
    kernel_size: int,
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    if not contexts_ft:
        raise ValueError("context_scales_ft must not be empty")
    if sample_spacing_ft <= 0.0:
        raise ValueError("sample_spacing_ft must be positive")
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd and at least 3")
    if any(right <= left for left, right in zip(contexts_ft, contexts_ft[1:])):
        raise ValueError("context_scales_ft must be strictly increasing")

    receptive_samples = kernel_size
    dilations: list[int] = []
    actual_contexts: list[float] = []
    increment = kernel_size - 1
    for requested_ft in contexts_ft:
        requested_samples = max(kernel_size, int(round(requested_ft / sample_spacing_ft)))
        dilation = max(1, int(round((requested_samples - receptive_samples) / increment)))
        receptive_samples += increment * dilation
        dilations.append(dilation)
        actual_contexts.append(receptive_samples * sample_spacing_ft)
    return tuple(dilations), tuple(actual_contexts)


def _apply_mask(features: Tensor, mask: Tensor) -> Tensor:
    return features * mask[:, None, :].to(features.dtype)


class _DomainStem(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            input_channels,
            hidden_channels,
            kernel_size,
            padding=kernel_size // 2,
        )
        self.norm = _ChannelLayerNorm(hidden_channels)

    def forward(self, values: Tensor, mask: Tensor) -> Tensor:
        values = _apply_mask(values, mask)
        return _apply_mask(F.gelu(self.norm(self.conv(values))), mask)


class _SharedGeologicalBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        dilation: int,
        kernel_size: int,
        expansion: int,
        dropout: float,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size // 2)
        expanded = channels * expansion
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
            groups=channels,
        )
        self.norm = _ChannelLayerNorm(channels)
        self.expand = nn.Conv1d(channels, expanded, 1)
        self.contract = nn.Conv1d(expanded, channels, 1)
        self.dropout = nn.Dropout(dropout)
        self.residual_scale = nn.Parameter(torch.full((1, channels, 1), 1.0e-2))

    def forward(self, features: Tensor, mask: Tensor) -> Tensor:
        residual = features
        features = self.depthwise(features)
        features = self.norm(features)
        features = self.expand(features)
        features = F.gelu(features)
        features = self.dropout(features)
        features = self.contract(features)
        return _apply_mask(residual + self.residual_scale * features, mask)


class GeologicalSignalEncoder(nn.Module):
    """Encode horizontal and canonical GR in a shared geological space."""

    def __init__(self, config: GeologicalSignalEncoderConfig | None = None) -> None:
        super().__init__()
        self.config = config or GeologicalSignalEncoderConfig()
        cfg = self.config
        self.dilations, self.receptive_fields_ft = _dilations_for_contexts(
            cfg.context_scales_ft,
            cfg.sample_spacing_ft,
            cfg.kernel_size,
        )
        self.horizontal_stem = _DomainStem(
            cfg.input_channels, cfg.hidden_channels, cfg.kernel_size
        )
        self.typewell_stem = _DomainStem(
            cfg.input_channels, cfg.hidden_channels, cfg.kernel_size
        )
        self.shared_blocks = nn.ModuleList(
            _SharedGeologicalBlock(
                cfg.hidden_channels,
                dilation,
                cfg.kernel_size,
                cfg.expansion,
                cfg.dropout,
            )
            for dilation in self.dilations
        )
        self.level_projections = nn.ModuleList(
            nn.Conv1d(cfg.hidden_channels, cfg.embedding_channels, 1)
            for _ in self.shared_blocks
        )
        confidence_input = cfg.hidden_channels + cfg.input_channels
        self.horizontal_confidence = nn.Sequential(
            nn.Conv1d(confidence_input, cfg.hidden_channels // 2, 1),
            nn.GELU(),
            nn.Conv1d(cfg.hidden_channels // 2, 1, 1),
        )
        self.typewell_confidence = nn.Sequential(
            nn.Conv1d(confidence_input, cfg.hidden_channels // 2, 1),
            nn.GELU(),
            nn.Conv1d(cfg.hidden_channels // 2, 1, 1),
        )

    @staticmethod
    def _check_input(values: Tensor, mask: Tensor | None) -> Tensor:
        if values.ndim != 3:
            raise ValueError("signals must have shape [B, C, L]")
        if mask is None:
            mask = torch.ones(
                values.shape[0], values.shape[-1], device=values.device, dtype=torch.bool
            )
        if mask.shape != (values.shape[0], values.shape[-1]):
            raise ValueError("mask must have shape [B, L]")
        return mask.to(device=values.device, dtype=torch.bool)

    def _encode_domain(
        self,
        values: Tensor,
        mask: Tensor,
        stem: _DomainStem,
        confidence_head: nn.Module,
    ) -> dict[str, Tensor | tuple[Tensor, ...]]:
        features = stem(values, mask)
        levels: list[Tensor] = []
        for block, projection in zip(self.shared_blocks, self.level_projections):
            features = block(features, mask)
            embedding = F.normalize(projection(features), dim=1)
            levels.append(_apply_mask(embedding, mask))
        confidence_features = torch.cat([features, values], dim=1)
        confidence_logits = confidence_head(confidence_features)[:, 0]
        confidence = torch.sigmoid(confidence_logits)
        confidence = confidence * mask.to(confidence.dtype)
        return {
            "levels": tuple(levels),
            "final": levels[-1],
            "confidence": confidence,
            "confidence_logits": confidence_logits,
            "mask": mask,
        }

    def encode_horizontal(
        self, values: Tensor, mask: Tensor | None = None
    ) -> dict[str, Tensor | tuple[Tensor, ...]]:
        if values.shape[1] != self.config.input_channels:
            raise ValueError(
                f"expected {self.config.input_channels} channels, got {values.shape[1]}"
            )
        mask = self._check_input(values, mask)
        return self._encode_domain(
            values, mask, self.horizontal_stem, self.horizontal_confidence
        )

    def encode_typewell(
        self, values: Tensor, mask: Tensor | None = None
    ) -> dict[str, Tensor | tuple[Tensor, ...]]:
        if values.shape[1] != self.config.input_channels:
            raise ValueError(
                f"expected {self.config.input_channels} channels, got {values.shape[1]}"
            )
        mask = self._check_input(values, mask)
        return self._encode_domain(
            values, mask, self.typewell_stem, self.typewell_confidence
        )

    def forward(
        self,
        horizontal: Tensor,
        typewell: Tensor,
        horizontal_mask: Tensor | None = None,
        typewell_mask: Tensor | None = None,
    ) -> dict[str, dict[str, Tensor | tuple[Tensor, ...]]]:
        if horizontal.shape[:2] != typewell.shape[:2]:
            raise ValueError("horizontal and typewell must share batch and channel dimensions")
        if horizontal.shape[1] != self.config.input_channels:
            raise ValueError(
                f"expected {self.config.input_channels} channels, got {horizontal.shape[1]}"
            )
        return {
            "horizontal": self.encode_horizontal(horizontal, horizontal_mask),
            "typewell": self.encode_typewell(typewell, typewell_mask),
        }


__all__ = ["GeologicalSignalEncoder", "GeologicalSignalEncoderConfig"]
