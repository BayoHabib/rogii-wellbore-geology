"""Structural deformable registration in S=TVT+Z coordinates.

This module reformulates the single-trajectory registration idea around the
structural coordinate that our audits identified as the right state variable:

    S(MD) = TVT(MD) + Z(MD)

The model maintains one continuous S trajectory.  Typewell lookup is done by
projection back to TVT at each horizontal sample:

    TVT_candidate_i = S_candidate_i - Z_horizontal_i

The learned correction is therefore a residual structural rate dS/dMD, not a
direct TVT correction.  This keeps the dynamical state shared across wells and
leaves TVT as a derived quantity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class StructuralRegistrationStageConfig:
    name: str
    radius_s: float
    n_offsets: int
    feature_levels: tuple[str, ...]
    max_rate_update_s_per_md: float
    max_global_offset_s: float
    n_control_points: int

    def __post_init__(self) -> None:
        if self.radius_s <= 0:
            raise ValueError("radius_s must be positive.")
        if self.n_offsets < 3 or self.n_offsets % 2 == 0:
            raise ValueError("n_offsets must be an odd integer >= 3.")
        if not self.feature_levels:
            raise ValueError("feature_levels must not be empty.")
        if self.n_control_points < 2:
            raise ValueError("n_control_points must be >= 2.")


def _default_stages() -> tuple[StructuralRegistrationStageConfig, ...]:
    return (
        StructuralRegistrationStageConfig(
            name="coarse",
            radius_s=80.0,
            n_offsets=25,
            feature_levels=("context",),
            max_rate_update_s_per_md=0.08,
            max_global_offset_s=30.0,
            n_control_points=12,
        ),
        StructuralRegistrationStageConfig(
            name="motif",
            radius_s=32.0,
            n_offsets=17,
            feature_levels=("motif", "context"),
            max_rate_update_s_per_md=0.04,
            max_global_offset_s=12.0,
            n_control_points=20,
        ),
        StructuralRegistrationStageConfig(
            name="fine",
            radius_s=10.0,
            n_offsets=11,
            feature_levels=("local", "motif", "context"),
            max_rate_update_s_per_md=0.02,
            max_global_offset_s=4.0,
            n_control_points=32,
        ),
    )


@dataclass
class StructuralRegistrationConfig:
    h_in: int = 3
    t_in: int = 3
    hidden: int = 48
    embedding_dim: int = 24
    backbone_dilations: tuple[int, ...] = (1, 2, 4, 8)
    primitive_windows: tuple[int, ...] = (5, 11, 21)
    dropout: float = 0.05
    max_groupnorm_groups: int = 8
    stage_hidden: int = 48
    stages: tuple[StructuralRegistrationStageConfig, ...] = field(default_factory=_default_stages)
    max_total_residual_rate_s_per_md: float = 0.25
    max_total_global_offset_s: float = 80.0
    invalid_similarity: float = -1.0
    learned_matcher: bool = False
    matcher_hidden: int = 48


def _valid_group_count(channels: int, max_groups: int) -> int:
    for groups in range(min(channels, max_groups), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _expand_axis(tensor: torch.Tensor, batch_size: int, expected_length: int, name: str) -> torch.Tensor:
    if tensor.ndim == 1:
        if tensor.shape[0] != expected_length:
            raise ValueError(f"{name} length={tensor.shape[0]}, expected {expected_length}.")
        tensor = tensor.unsqueeze(0).expand(batch_size, -1)
    elif tensor.ndim != 2:
        raise ValueError(f"{name} must have shape [L] or [B, L].")
    if tensor.shape != (batch_size, expected_length):
        raise ValueError(f"{name} shape={tuple(tensor.shape)}, expected ({batch_size}, {expected_length}).")
    return tensor


def _check_strictly_increasing(axis: torch.Tensor, name: str) -> None:
    if not bool((axis[:, 1:] > axis[:, :-1]).all()):
        raise ValueError(f"{name} must be strictly increasing.")


def finite_difference_rate(values: torch.Tensor, horizontal_md: torch.Tensor) -> torch.Tensor:
    """Pointwise d(values)/dMD for [B,L] trajectories."""
    if values.shape != horizontal_md.shape:
        raise ValueError("values and horizontal_md must share [B, L].")
    if values.shape[1] < 2:
        return torch.zeros_like(values)
    segment_rate = (values[:, 1:] - values[:, :-1]) / (horizontal_md[:, 1:] - horizontal_md[:, :-1]).clamp_min(1.0e-6)
    point_rate = torch.empty_like(values)
    point_rate[:, 0] = segment_rate[:, 0]
    point_rate[:, -1] = segment_rate[:, -1]
    if values.shape[1] > 2:
        point_rate[:, 1:-1] = 0.5 * (segment_rate[:, :-1] + segment_rate[:, 1:])
    return point_rate


def trapezoidal_integral(point_rate: torch.Tensor, horizontal_md: torch.Tensor) -> torch.Tensor:
    """Integrate pointwise dS/dMD; the correction starts at zero."""
    if point_rate.shape != horizontal_md.shape:
        raise ValueError("point_rate and horizontal_md must share [B, L].")
    if point_rate.shape[1] == 1:
        return torch.zeros_like(point_rate)
    delta_md = horizontal_md[:, 1:] - horizontal_md[:, :-1]
    increment = 0.5 * (point_rate[:, :-1] + point_rate[:, 1:]) * delta_md
    correction = torch.zeros_like(point_rate)
    correction[:, 1:] = torch.cumsum(increment, dim=-1)
    return correction


def sample_sequence_linear(
    values: torch.Tensor,
    axis: torch.Tensor,
    coordinates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably sample [B,L,D] sequences on physical coordinates."""
    if values.ndim != 3 or axis.ndim != 2:
        raise ValueError("values must be [B,L,D] and axis [B,L].")
    if values.shape[:2] != axis.shape:
        raise ValueError("values and axis are incompatible.")
    if coordinates.shape[0] != values.shape[0]:
        raise ValueError("coordinates must share the batch dimension.")

    batch_size, length, channels = values.shape
    original_shape = coordinates.shape[1:]
    flat = coordinates.reshape(batch_size, -1)
    valid = (flat >= axis[:, :1]) & (flat <= axis[:, -1:])
    clamped = torch.maximum(torch.minimum(flat, axis[:, -1:]), axis[:, :1])
    right = torch.searchsorted(axis.contiguous(), clamped.contiguous(), right=False).clamp(1, length - 1)
    left = right - 1
    x0 = axis.gather(1, left)
    x1 = axis.gather(1, right)
    w1 = (clamped - x0) / (x1 - x0).clamp_min(1.0e-12)
    w0 = 1.0 - w1
    v0 = values.gather(1, left[..., None].expand(-1, -1, channels))
    v1 = values.gather(1, right[..., None].expand(-1, -1, channels))
    sampled = w0[..., None] * v0 + w1[..., None] * v1
    return sampled.reshape(batch_size, *original_shape, channels), valid.reshape(batch_size, *original_shape)


class FixedGeologicalPrimitives(nn.Module):
    """Explicit GR primitives: derivative, curvature, texture and scale."""

    def __init__(self, input_channels: int, windows: Iterable[int]) -> None:
        super().__init__()
        self.input_channels = int(input_channels)
        self.windows = tuple(int(window) for window in windows)
        if any(window < 3 or window % 2 == 0 for window in self.windows):
            raise ValueError("primitive windows must be odd integers >= 3.")
        self.register_buffer("gradient_kernel", torch.tensor([-0.5, 0.0, 0.5]).view(1, 1, 3))
        self.register_buffer("curvature_kernel", torch.tensor([1.0, -2.0, 1.0]).view(1, 1, 3))

    @property
    def output_channels(self) -> int:
        return self.input_channels + 2 + 3 * len(self.windows)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.input_channels:
            raise ValueError("Invalid geological primitive input shape.")
        gr = x[:, :1]
        gradient = F.conv1d(gr, self.gradient_kernel, padding=1)
        curvature = F.conv1d(gr, self.curvature_kernel, padding=1)
        outputs = [x, gradient, curvature]
        for window in self.windows:
            padding = window // 2
            mean = F.avg_pool1d(gr, window, 1, padding)
            second = F.avg_pool1d(gr.square(), window, 1, padding)
            std = (second - mean.square()).clamp_min(0.0).sqrt()
            outputs.extend([mean, std, gr - mean])
        return torch.cat(outputs, dim=1)


class DomainStem(nn.Module):
    def __init__(self, cin: int, hidden: int, max_groups: int) -> None:
        super().__init__()
        groups = _valid_group_count(hidden, max_groups)
        self.net = nn.Sequential(
            nn.Conv1d(cin, hidden, 1, bias=False),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1, bias=False),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GeologicalResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float, max_groups: int) -> None:
        super().__init__()
        self.dilation = int(dilation)
        groups = _valid_group_count(channels, max_groups)
        self.depthwise = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            dilation=dilation,
            groups=channels,
            padding=0,
            bias=False,
        )
        self.norm1 = nn.GroupNorm(groups, channels)
        self.pointwise = nn.Conv1d(channels, channels, 1, bias=False)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.pad(x, (self.dilation, self.dilation))
        hidden = self.depthwise(hidden)
        hidden = self.act(self.norm1(hidden))
        hidden = self.drop(self.norm2(self.pointwise(hidden)))
        return self.act(x + hidden)


class GeologicalFeatureEncoder(nn.Module):
    LEVELS = ("local", "motif", "context")

    def __init__(self, cfg: StructuralRegistrationConfig) -> None:
        super().__init__()
        self.h_primitives = FixedGeologicalPrimitives(cfg.h_in, cfg.primitive_windows)
        self.t_primitives = FixedGeologicalPrimitives(cfg.t_in, cfg.primitive_windows)
        self.h_stem = DomainStem(self.h_primitives.output_channels, cfg.hidden, cfg.max_groupnorm_groups)
        self.t_stem = DomainStem(self.t_primitives.output_channels, cfg.hidden, cfg.max_groupnorm_groups)
        self.blocks = nn.ModuleList(
            [
                GeologicalResidualBlock(cfg.hidden, dilation, cfg.dropout, cfg.max_groupnorm_groups)
                for dilation in cfg.backbone_dilations
            ]
        )
        self.local_proj = nn.Conv1d(cfg.hidden, cfg.embedding_dim, 1)
        self.motif_proj = nn.Conv1d(cfg.hidden, cfg.embedding_dim, 1)
        self.context_proj = nn.Conv1d(cfg.hidden, cfg.embedding_dim, 1)

    def _shared(self, hidden: torch.Tensor) -> dict[str, torch.Tensor]:
        snapshots = []
        for block in self.blocks:
            hidden = block(hidden)
            snapshots.append(hidden)
        if len(snapshots) == 1:
            local = motif = context = snapshots[0]
        elif len(snapshots) == 2:
            local, motif, context = snapshots[0], snapshots[1], snapshots[1]
        else:
            local = snapshots[0]
            motif = snapshots[len(snapshots) // 2]
            context = snapshots[-1]

        def seq(projector: nn.Module, x: torch.Tensor) -> torch.Tensor:
            return projector(x).transpose(1, 2).contiguous()

        return {
            "local": seq(self.local_proj, local),
            "motif": seq(self.motif_proj, motif),
            "context": seq(self.context_proj, context),
        }

    def encode_horizontal(self, horizontal_x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self._shared(self.h_stem(self.h_primitives(horizontal_x)))

    def encode_typewell(self, typewell_x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self._shared(self.t_stem(self.t_primitives(typewell_x)))


class StructuralRateCorrectionHead(nn.Module):
    """Continuous dS/dMD correction through a low-dimensional control field."""

    def __init__(
        self,
        input_channels: int,
        hidden: int,
        n_control_points: int,
        max_rate_update: float,
        max_offset_update: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.n_control_points = int(n_control_points)
        self.max_rate_update = float(max_rate_update)
        self.max_offset_update = float(max_offset_update)
        groups = _valid_group_count(hidden, 8)
        self.pre = nn.Sequential(nn.Conv1d(input_channels, hidden, 1), nn.GroupNorm(groups, hidden), nn.SiLU())
        self.temporal = nn.Sequential(
            nn.Conv1d(hidden, hidden, 5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, 1),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 5, padding=4, dilation=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, 1),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(),
        )
        self.rate_head = nn.Conv1d(hidden, 1, 1)
        self.offset_head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden, max(8, hidden // 2)),
            nn.SiLU(),
            nn.Linear(max(8, hidden // 2), 1),
        )
        nn.init.zeros_(self.rate_head.weight)
        nn.init.zeros_(self.rate_head.bias)
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)

    def forward(self, x: torch.Tensor, output_length: int) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.pre(x)
        hidden = hidden + self.temporal(hidden)
        raw_rate = self.rate_head(hidden)
        control = F.adaptive_avg_pool1d(raw_rate, self.n_control_points)
        control = torch.tanh(control) * self.max_rate_update
        rate_update = F.interpolate(control, size=output_length, mode="linear", align_corners=True).squeeze(1)
        offset_update = torch.tanh(self.offset_head(hidden).squeeze(-1)) * self.max_offset_update
        return rate_update, offset_update


class StructuralOffsetScorer(nn.Module):
    """Learned local matcher over candidate S offsets.

    The raw correlation tensor is intentionally kept as input instead of being
    replaced.  This lets the scorer learn domain-specific combinations of
    cosine, squared-distance, stage scale and local context while preserving a
    direct path to the old evidence.
    """

    def __init__(
        self,
        input_channels: int,
        hidden: int,
        n_offsets: int,
        dropout: float,
        max_groups: int,
    ) -> None:
        super().__init__()
        groups = _valid_group_count(hidden, max_groups)
        self.net = nn.Sequential(
            nn.Conv1d(input_channels, hidden, 1, bias=False),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2, groups=hidden, bias=False),
            nn.Conv1d(hidden, hidden, 1),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, n_offsets, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).transpose(1, 2).contiguous()


class StructuralDeformableRegistration(nn.Module):
    """Coarse-to-fine single-trajectory registration in structural S space."""

    def __init__(self, cfg: StructuralRegistrationConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = GeologicalFeatureEncoder(cfg)
        self.stage_matchers = nn.ModuleDict()
        self.stage_heads = nn.ModuleDict()
        for stage in cfg.stages:
            raw_correlation_channels = 2 * stage.n_offsets * len(stage.feature_levels)
            if cfg.learned_matcher:
                matcher_input_channels = raw_correlation_channels + cfg.embedding_dim + 4
                self.stage_matchers[stage.name] = StructuralOffsetScorer(
                    input_channels=matcher_input_channels,
                    hidden=cfg.matcher_hidden,
                    n_offsets=stage.n_offsets,
                    dropout=cfg.dropout,
                    max_groups=cfg.max_groupnorm_groups,
                )
                correlation_channels = stage.n_offsets
            else:
                correlation_channels = raw_correlation_channels
            input_channels = correlation_channels + cfg.embedding_dim + 4
            self.stage_heads[stage.name] = StructuralRateCorrectionHead(
                input_channels=input_channels,
                hidden=cfg.stage_hidden,
                n_control_points=stage.n_control_points,
                max_rate_update=stage.max_rate_update_s_per_md,
                max_offset_update=stage.max_global_offset_s,
                dropout=cfg.dropout,
            )

    @staticmethod
    def _normalized_md(horizontal_md: torch.Tensor) -> torch.Tensor:
        start = horizontal_md[:, :1]
        span = (horizontal_md[:, -1:] - start).abs().clamp_min(1.0e-6)
        return (horizontal_md - start) / span

    @staticmethod
    def _normalized_z(horizontal_z: torch.Tensor) -> torch.Tensor:
        start = horizontal_z[:, :1]
        scale = (horizontal_z - start).abs().amax(dim=1, keepdim=True).clamp_min(1.0)
        return (horizontal_z - start) / scale

    def _trajectory_s(
        self,
        geometry_s: torch.Tensor,
        horizontal_md: torch.Tensor,
        residual_rate_s: torch.Tensor,
        global_offset_s: torch.Tensor,
    ) -> torch.Tensor:
        return geometry_s + global_offset_s[:, None] + trapezoidal_integral(residual_rate_s, horizontal_md)

    def _correlation_features(
        self,
        h_features: dict[str, torch.Tensor],
        t_features: dict[str, torch.Tensor],
        tvt_type: torch.Tensor,
        horizontal_z: torch.Tensor,
        current_s: torch.Tensor,
        stage: StructuralRegistrationStageConfig,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        offsets_s = torch.linspace(
            -stage.radius_s,
            stage.radius_s,
            stage.n_offsets,
            device=current_s.device,
            dtype=current_s.dtype,
        )
        candidate_s = current_s[:, :, None] + offsets_s[None, None, :]
        candidate_tvt = candidate_s - horizontal_z[:, :, None]

        blocks = []
        masks = []
        for level in stage.feature_levels:
            h = F.normalize(h_features[level], dim=-1)
            sampled, valid = sample_sequence_linear(t_features[level], tvt_type, candidate_tvt)
            sampled = F.normalize(sampled, dim=-1)
            h_expanded = h[:, :, None, :]
            cosine = (h_expanded * sampled).sum(dim=-1)
            negative_distance = -(h_expanded - sampled).square().mean(dim=-1)
            fill = self.cfg.invalid_similarity
            cosine = torch.where(valid, cosine, torch.full_like(cosine, fill))
            negative_distance = torch.where(valid, negative_distance, torch.full_like(negative_distance, fill))
            blocks.extend([cosine, negative_distance])
            masks.append(valid)
        return torch.cat(blocks, dim=-1), torch.stack(masks, dim=-1).any(dim=-1)

    def _alignment_similarity(
        self,
        h_features: dict[str, torch.Tensor],
        t_features: dict[str, torch.Tensor],
        tvt_type: torch.Tensor,
        horizontal_z: torch.Tensor,
        trajectory_s: torch.Tensor,
    ) -> torch.Tensor:
        trajectory_tvt = trajectory_s - horizontal_z
        scores = []
        for level in GeologicalFeatureEncoder.LEVELS:
            sampled, valid = sample_sequence_linear(t_features[level], tvt_type, trajectory_tvt)
            h = F.normalize(h_features[level], dim=-1)
            sampled = F.normalize(sampled, dim=-1)
            score = (h * sampled).sum(dim=-1)
            score = torch.where(valid, score, torch.full_like(score, -1.0))
            scores.append(score)
        return torch.stack(scores, dim=-1).mean(dim=-1)

    def forward(
        self,
        horizontal_x: torch.Tensor,
        typewell_x: torch.Tensor,
        horizontal_md: torch.Tensor,
        horizontal_z: torch.Tensor,
        tvt_type: torch.Tensor,
        geometry_s: torch.Tensor,
        return_stage_correlations: bool = False,
    ) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
        if horizontal_x.ndim != 3 or typewell_x.ndim != 3:
            raise ValueError("Inputs must have shape [B,C,L].")
        batch_size, _, lh = horizontal_x.shape
        batch_type, _, lt = typewell_x.shape
        if batch_size != batch_type:
            raise ValueError("Batch sizes differ.")
        device = horizontal_x.device
        dtype = horizontal_x.dtype
        horizontal_md = _expand_axis(horizontal_md, batch_size, lh, "horizontal_md").to(device=device, dtype=dtype)
        horizontal_z = _expand_axis(horizontal_z, batch_size, lh, "horizontal_z").to(device=device, dtype=dtype)
        tvt_type = _expand_axis(tvt_type, batch_size, lt, "tvt_type").to(device=device, dtype=dtype)
        geometry_s = _expand_axis(geometry_s, batch_size, lh, "geometry_s").to(device=device, dtype=dtype)
        _check_strictly_increasing(horizontal_md, "horizontal_md")
        _check_strictly_increasing(tvt_type, "tvt_type")

        h_features = self.encoder.encode_horizontal(horizontal_x)
        t_features = self.encoder.encode_typewell(typewell_x)
        geometry_rate_s = finite_difference_rate(geometry_s, horizontal_md)
        residual_rate_s = torch.zeros_like(geometry_rate_s)
        global_offset_s = torch.zeros(batch_size, device=device, dtype=dtype)
        normalized_md = self._normalized_md(horizontal_md)
        normalized_z = self._normalized_z(horizontal_z)
        stage_s = []
        stage_tvt = []
        stage_rate = []
        stage_offset = []
        stage_valid = []
        correlation_outputs = {}
        current_s = geometry_s

        for stage in self.cfg.stages:
            raw_correlation, valid = self._correlation_features(
                h_features,
                t_features,
                tvt_type,
                horizontal_z,
                current_s,
                stage,
            )
            context_features = [
                h_features["context"],
                geometry_rate_s[..., None],
                residual_rate_s[..., None],
                normalized_md[..., None],
                normalized_z[..., None],
            ]
            if self.cfg.learned_matcher:
                matcher_input = torch.cat([raw_correlation, *context_features], dim=-1).transpose(1, 2).contiguous()
                correlation = self.stage_matchers[stage.name](matcher_input)
            else:
                correlation = raw_correlation
            head_input = torch.cat(
                [
                    correlation,
                    *context_features,
                ],
                dim=-1,
            ).transpose(1, 2).contiguous()
            delta_rate, delta_offset = self.stage_heads[stage.name](head_input, output_length=lh)
            residual_rate_s = (residual_rate_s + delta_rate).clamp(
                -self.cfg.max_total_residual_rate_s_per_md,
                self.cfg.max_total_residual_rate_s_per_md,
            )
            global_offset_s = (global_offset_s + delta_offset).clamp(
                -self.cfg.max_total_global_offset_s,
                self.cfg.max_total_global_offset_s,
            )
            current_s = self._trajectory_s(geometry_s, horizontal_md, residual_rate_s, global_offset_s)
            current_tvt = current_s - horizontal_z
            stage_s.append(current_s)
            stage_tvt.append(current_tvt)
            stage_rate.append(residual_rate_s)
            stage_offset.append(global_offset_s)
            stage_valid.append(valid.float().mean(dim=-1))
            if return_stage_correlations:
                correlation_outputs[stage.name] = correlation

        final_s = current_s
        final_tvt = final_s - horizontal_z
        output: dict[str, torch.Tensor | dict[str, torch.Tensor]] = {
            "final_s": final_s,
            "final_tvt": final_tvt,
            "geometry_s": geometry_s,
            "geometry_tvt": geometry_s - horizontal_z,
            "geometry_rate_s_per_md": geometry_rate_s,
            "residual_rate_s_per_md": residual_rate_s,
            "final_rate_s_per_md": geometry_rate_s + residual_rate_s,
            "global_offset_s": global_offset_s,
            "stage_s": torch.stack(stage_s, dim=1),
            "stage_tvt": torch.stack(stage_tvt, dim=1),
            "stage_residual_rate_s_per_md": torch.stack(stage_rate, dim=1),
            "stage_global_offset_s": torch.stack(stage_offset, dim=1),
            "stage_valid_fraction": torch.stack(stage_valid, dim=1),
            "final_alignment_similarity": self._alignment_similarity(
                h_features,
                t_features,
                tvt_type,
                horizontal_z,
                final_s,
            ),
        }
        if return_stage_correlations:
            output["stage_correlations"] = correlation_outputs
        return output


@dataclass
class StructuralRegistrationLossConfig:
    final_s_weight: float = 1.0
    final_tvt_weight: float = 0.25
    stage_s_weight: float = 0.20
    rate_weight: float = 0.30
    feature_alignment_weight: float = 0.05
    residual_rate_smoothness_weight: float = 0.02
    residual_rate_magnitude_weight: float = 0.005
    huber_delta_s: float = 2.0
    huber_delta_tvt: float = 2.0
    huber_delta_rate: float = 0.005


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    mask = mask.to(device=values.device, dtype=values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def structural_registration_loss(
    output: dict[str, torch.Tensor | dict[str, torch.Tensor]],
    target_tvt: torch.Tensor,
    horizontal_md: torch.Tensor,
    horizontal_z: torch.Tensor,
    cfg: StructuralRegistrationLossConfig | None = None,
    target_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    cfg = cfg or StructuralRegistrationLossConfig()
    final_s = output["final_s"]
    final_tvt = output["final_tvt"]
    stage_s = output["stage_s"]
    residual_rate = output["residual_rate_s_per_md"]
    batch_size, length = final_s.shape
    target_tvt = _expand_axis(target_tvt, batch_size, length, "target_tvt").to(device=final_s.device, dtype=final_s.dtype)
    horizontal_md = _expand_axis(horizontal_md, batch_size, length, "horizontal_md").to(device=final_s.device, dtype=final_s.dtype)
    horizontal_z = _expand_axis(horizontal_z, batch_size, length, "horizontal_z").to(device=final_s.device, dtype=final_s.dtype)
    target_s = target_tvt + horizontal_z

    final_s_loss = _masked_mean(F.huber_loss(final_s, target_s, delta=cfg.huber_delta_s, reduction="none"), target_mask)
    final_tvt_loss = _masked_mean(
        F.huber_loss(final_tvt, target_tvt, delta=cfg.huber_delta_tvt, reduction="none"),
        target_mask,
    )
    stage_error = F.huber_loss(stage_s, target_s[:, None, :].expand_as(stage_s), delta=cfg.huber_delta_s, reduction="none")
    stage_mask = None if target_mask is None else target_mask[:, None, :].expand_as(stage_error)
    stage_s_loss = _masked_mean(stage_error, stage_mask)
    target_rate_s = finite_difference_rate(target_s, horizontal_md)
    rate_loss = _masked_mean(
        F.huber_loss(output["final_rate_s_per_md"], target_rate_s, delta=cfg.huber_delta_rate, reduction="none"),
        target_mask,
    )
    feature_alignment_loss = -_masked_mean(output["final_alignment_similarity"], target_mask)
    smoothness_loss = (
        (residual_rate[:, 1:] - residual_rate[:, :-1]).square().mean()
        if length > 1
        else residual_rate.new_zeros(())
    )
    magnitude_loss = residual_rate.square().mean()
    total = (
        cfg.final_s_weight * final_s_loss
        + cfg.final_tvt_weight * final_tvt_loss
        + cfg.stage_s_weight * stage_s_loss
        + cfg.rate_weight * rate_loss
        + cfg.feature_alignment_weight * feature_alignment_loss
        + cfg.residual_rate_smoothness_weight * smoothness_loss
        + cfg.residual_rate_magnitude_weight * magnitude_loss
    )
    return {
        "loss": total,
        "final_s_loss": final_s_loss,
        "final_tvt_loss": final_tvt_loss,
        "stage_s_loss": stage_s_loss,
        "rate_s_loss": rate_loss,
        "feature_alignment_loss": feature_alignment_loss,
        "residual_rate_s_smoothness_loss": smoothness_loss,
        "residual_rate_s_magnitude_loss": magnitude_loss,
    }


def _synthetic_signal(axis: torch.Tensor) -> torch.Tensor:
    return (
        0.55 * torch.sin(axis / 6.0)
        + 0.25 * torch.sin(axis / 2.3)
        + 0.18 * torch.tanh(torch.sin(axis / 15.0) * 4.0)
        + 0.35 * torch.exp(-0.5 * ((axis - 45.0) / 2.5).square())
        - 0.30 * torch.exp(-0.5 * ((axis - 78.0) / 4.0).square())
    )


def make_synthetic_structural_registration_batch(
    batch_size: int = 4,
    horizontal_length: int = 96,
    typewell_length: int = 256,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    device = torch.device(device)
    type_tvt = torch.linspace(0.0, 120.0, typewell_length, device=device)
    horizontal_md_1d = torch.linspace(0.0, 100.0, horizontal_length, device=device)
    md = horizontal_md_1d[None, :].expand(batch_size, -1)
    z = (-0.45 * md + 2.0 * torch.sin(md / 18.0)).to(device)
    type_gr = _synthetic_signal(type_tvt)
    type_gr = type_gr[None, None, :].expand(batch_size, -1, -1).clone()

    anchor_s = 12.0
    geometry_rate_s = 0.02 + 0.004 * torch.sin(md / 35.0)
    geometry_s = anchor_s + trapezoidal_integral(geometry_rate_s, md)
    true_residual_rate_s = 0.012 * torch.sin(md / 12.0) - 0.006 * torch.cos(md / 22.0)
    true_offset_s = torch.linspace(-3.0, 3.0, batch_size, device=device)[:, None]
    true_s = geometry_s + true_offset_s + trapezoidal_integral(true_residual_rate_s, md)
    true_tvt = true_s - z
    geometry_tvt = geometry_s - z

    sampled_gr, valid = sample_sequence_linear(type_gr.transpose(1, 2), type_tvt[None, :].expand(batch_size, -1), true_tvt)
    horizontal_gr = sampled_gr.transpose(1, 2) + 0.025 * torch.randn(batch_size, 1, horizontal_length, device=device)
    horizontal_x = torch.cat([horizontal_gr, geometry_tvt[:, None, :] / 120.0, md[:, None, :] / 100.0], dim=1)
    typewell_x = torch.cat(
        [
            type_gr,
            type_tvt[None, None, :].expand(batch_size, -1, -1) / 120.0,
            torch.linspace(0.0, 1.0, typewell_length, device=device)[None, None, :].expand(batch_size, -1, -1),
        ],
        dim=1,
    )
    return {
        "horizontal_x": horizontal_x,
        "typewell_x": typewell_x,
        "horizontal_md": md,
        "horizontal_z": z,
        "tvt_type": type_tvt[None, :].expand(batch_size, -1),
        "geometry_s": geometry_s,
        "geometry_tvt": geometry_tvt,
        "target_s": true_s,
        "target_tvt": true_tvt,
        "valid": valid,
    }


def smoke_test() -> dict[str, float]:
    torch.manual_seed(7)
    torch.set_num_threads(1)
    data = make_synthetic_structural_registration_batch(batch_size=2, horizontal_length=48, typewell_length=128)
    compact_stages = (
        StructuralRegistrationStageConfig("coarse", 50.0, 11, ("context",), 0.06, 12.0, 8),
        StructuralRegistrationStageConfig("fine", 16.0, 7, ("local", "motif", "context"), 0.03, 4.0, 12),
    )
    model = StructuralDeformableRegistration(
        StructuralRegistrationConfig(
            hidden=24,
            embedding_dim=12,
            stage_hidden=24,
            backbone_dilations=(1, 2, 4),
            stages=compact_stages,
        )
    )
    output = model(
        horizontal_x=data["horizontal_x"],
        typewell_x=data["typewell_x"],
        horizontal_md=data["horizontal_md"],
        horizontal_z=data["horizontal_z"],
        tvt_type=data["tvt_type"],
        geometry_s=data["geometry_s"],
        return_stage_correlations=True,
    )
    losses = structural_registration_loss(output, data["target_tvt"], data["horizontal_md"], data["horizontal_z"])
    losses["loss"].backward()
    gradient_norm = sum(float(p.grad.detach().norm()) for p in model.parameters() if p.grad is not None)
    assert output["final_s"].shape == data["target_s"].shape
    assert output["final_tvt"].shape == data["target_tvt"].shape
    assert output["stage_s"].shape[1] == len(compact_stages)
    assert torch.isfinite(losses["loss"])
    assert gradient_norm > 0.0
    return {
        "parameter_count": float(sum(p.numel() for p in model.parameters())),
        "initial_geometry_s_mae": float((data["geometry_s"] - data["target_s"]).abs().mean()),
        "untrained_output_s_mae": float((output["final_s"] - data["target_s"]).abs().mean().detach()),
        "untrained_output_tvt_mae": float((output["final_tvt"] - data["target_tvt"]).abs().mean().detach()),
        "loss": float(losses["loss"].detach()),
        "gradient_norm_sum": gradient_norm,
        "stage_count": float(len(compact_stages)),
    }


if __name__ == "__main__":
    print(smoke_test())
