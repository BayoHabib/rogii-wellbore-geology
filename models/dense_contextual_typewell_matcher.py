"""Dense MD x TVT contextual matcher with physically calibrated objectives."""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class DenseContextualMatcherConfig:
    signal_hidden: int = 32
    embedding_dim: int = 32
    correlation_groups: int = 8
    interaction_channels: int = 6
    context_channels: int = 32
    context_blocks: int = 6
    transition_hidden: int = 32
    dropout: float = 0.05
    xy_scale_ft: float = 1600.0
    md_step_scale_ft: float = 25.0
    tvt_step_scale_ft: float = 2.0
    context_residual_limit: float = 0.0


@dataclass(frozen=True)
class DenseContextualLossConfig:
    position_sigma_ft: float = 2.0
    recall_tolerance_ft: float = 5.0
    alias_exclusion_ft: float = 10.0
    alias_gr_tolerance: float = 0.12
    alias_margin: float = 0.5
    transition_k: int = 24
    transition_stride: int = 4
    position_weight: float = 1.0
    recall_weight: float = 0.5
    alias_weight: float = 0.2
    transition_weight: float = 0.25
    hard_negative_k: int = 32
    hard_negative_exclusion_ft: float = 10.0
    hard_negative_margin: float = 0.5
    hard_negative_weight: float = 0.0
    preservation_weight: float = 0.0


class ResidualSignalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, values: Tensor) -> Tensor:
        return values + self.network(values)


class SignalEncoder(nn.Module):
    def __init__(self, inputs: int, hidden: int, embedding: int, dropout: float) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(inputs, hidden, 5, padding=2),
            nn.GroupNorm(min(8, hidden), hidden),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            *[ResidualSignalBlock(hidden, dilation, dropout) for dilation in (1, 2, 4, 8)]
        )
        self.project = nn.Conv1d(hidden, embedding, 1)

    def forward(self, values: Tensor) -> Tensor:
        return self.project(self.blocks(self.stem(values)))


class AnisotropicContextBlock(nn.Module):
    """Factorized MD and TVT context with bounded activation memory."""

    def __init__(
        self, channels: int, md_dilation: int, tvt_dilation: int, dropout: float
    ) -> None:
        super().__init__()
        self.md = nn.Conv2d(
            channels,
            channels,
            (3, 1),
            padding=(md_dilation, 0),
            dilation=(md_dilation, 1),
            groups=channels,
        )
        self.tvt = nn.Conv2d(
            channels,
            channels,
            (1, 3),
            padding=(0, tvt_dilation),
            dilation=(1, tvt_dilation),
            groups=channels,
        )
        self.mix = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1),
            nn.GroupNorm(min(8, channels), channels),
            nn.SiLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(self, values: Tensor) -> Tensor:
        return values + self.mix(torch.cat([self.md(values), self.tvt(values)], dim=1))


def _last_visible_xy(xy: Tensor, visible_mask: Tensor) -> Tensor:
    indices = torch.arange(xy.shape[1], device=xy.device)[None].expand(xy.shape[0], -1)
    last = indices.masked_fill(~visible_mask.bool(), -1).amax(dim=1).clamp_min(0)
    return xy[torch.arange(xy.shape[0], device=xy.device), last]


def _grid_step(grid: Tensor, scale: float) -> Tensor:
    difference = grid[:, 1:] - grid[:, :-1]
    first = difference[:, :1]
    return torch.cat([first, difference], dim=1).div(float(scale)).clamp(-8.0, 8.0)


class DenseContextualTypewellMatcher(nn.Module):
    """Produce local and context-refined logits over the complete TVT grid."""

    def __init__(self, config: DenseContextualMatcherConfig | None = None) -> None:
        super().__init__()
        self.config = config or DenseContextualMatcherConfig()
        cfg = self.config
        self.horizontal_encoder = SignalEncoder(7, cfg.signal_hidden, cfg.embedding_dim, cfg.dropout)
        self.typewell_encoder = SignalEncoder(2, cfg.signal_hidden, cfg.embedding_dim, cfg.dropout)
        if cfg.embedding_dim % cfg.correlation_groups:
            raise ValueError("embedding_dim must be divisible by correlation_groups")
        self.horizontal_correlation = nn.Conv1d(cfg.embedding_dim, cfg.embedding_dim, 1)
        self.typewell_correlation = nn.Conv1d(cfg.embedding_dim, cfg.embedding_dim, 1)
        self.horizontal_interaction = nn.Conv1d(
            cfg.embedding_dim, cfg.interaction_channels, 1
        )
        self.typewell_interaction = nn.Conv1d(
            cfg.embedding_dim, cfg.interaction_channels, 1
        )
        volume_channels = cfg.correlation_groups + 2 * cfg.interaction_channels + 2
        self.volume_projection = nn.Sequential(
            nn.Conv2d(volume_channels, cfg.context_channels, 1),
            nn.GroupNorm(min(8, cfg.context_channels), cfg.context_channels),
            nn.SiLU(),
        )
        md_dilations = (1, 2, 4, 8, 16, 32)
        tvt_dilations = (1, 1, 2, 2, 4, 4)
        self.context = nn.Sequential(
            *[
                AnisotropicContextBlock(
                    cfg.context_channels,
                    md_dilations[index % len(md_dilations)],
                    tvt_dilations[index % len(tvt_dilations)],
                    cfg.dropout,
                )
                for index in range(cfg.context_blocks)
            ]
        )
        self.local_head = nn.Conv2d(cfg.context_channels, 1, 1)
        self.context_head = nn.Conv2d(cfg.context_channels, 1, 1)
        nn.init.zeros_(self.context_head.weight)
        nn.init.zeros_(self.context_head.bias)
        self.transition = nn.Sequential(
            nn.Linear(4, cfg.transition_hidden),
            nn.SiLU(),
            nn.Linear(cfg.transition_hidden, cfg.transition_hidden),
            nn.SiLU(),
            nn.Linear(cfg.transition_hidden, 1),
        )

    def transition_energy(
        self, delta_md: Tensor, delta_tvt: Tensor, delta_xy: Tensor
    ) -> Tensor:
        dmd = delta_md.clamp_min(1.0e-3)
        rate = delta_tvt / dmd
        dx_rate = delta_xy[..., 0] / dmd
        dy_rate = delta_xy[..., 1] / dmd
        features = torch.stack(
            [
                rate / 0.05,
                rate.abs() / 0.05,
                dx_rate / 1.0,
                dy_rate / 1.0,
            ],
            dim=-1,
        ).clamp(-10.0, 10.0)
        return self.transition(features).squeeze(-1)

    def forward(
        self,
        horizontal_gr: Tensor,
        denoised_gr: Tensor,
        typewell_gr: Tensor,
        denoiser_probabilities: Tensor,
        md_grid: Tensor,
        tvt_grid: Tensor,
        trajectory_xy: Tensor,
        visible_mask: Tensor,
        contextualize: bool = True,
    ) -> dict[str, Tensor]:
        if horizontal_gr.shape != denoised_gr.shape or horizontal_gr.shape != md_grid.shape:
            raise ValueError("horizontal_gr, denoised_gr and md_grid must share [B,N]")
        if typewell_gr.shape != tvt_grid.shape:
            raise ValueError("typewell_gr and tvt_grid must share [B,M]")
        expected_probability = (
            horizontal_gr.shape[0], horizontal_gr.shape[1], typewell_gr.shape[1]
        )
        if denoiser_probabilities.shape != expected_probability:
            raise ValueError("denoiser_probabilities must have shape [B,N,M]")
        if trajectory_xy.shape != horizontal_gr.shape + (2,):
            raise ValueError("trajectory_xy must have shape [B,N,2]")

        anchor_xy = _last_visible_xy(trajectory_xy, visible_mask)
        relative_xy = (trajectory_xy - anchor_xy[:, None]) / self.config.xy_scale_ft
        horizontal_input = torch.stack(
            [
                horizontal_gr,
                denoised_gr,
                horizontal_gr - denoised_gr,
                visible_mask.float(),
                relative_xy[..., 0],
                relative_xy[..., 1],
                _grid_step(md_grid, self.config.md_step_scale_ft),
            ],
            dim=1,
        )
        typewell_input = torch.stack(
            [typewell_gr, _grid_step(tvt_grid, self.config.tvt_step_scale_ft)], dim=1
        )
        horizontal_embedding = self.horizontal_encoder(horizontal_input)
        typewell_embedding = self.typewell_encoder(typewell_input)

        batch, embedding, md_count = horizontal_embedding.shape
        tvt_count = typewell_embedding.shape[-1]
        groups = self.config.correlation_groups
        group_dim = embedding // groups
        h_corr = self.horizontal_correlation(horizontal_embedding).reshape(
            batch, groups, group_dim, md_count
        )
        t_corr = self.typewell_correlation(typewell_embedding).reshape(
            batch, groups, group_dim, tvt_count
        )
        correlation = torch.einsum("bgdn,bgdm->bgnm", h_corr, t_corr) / math.sqrt(group_dim)
        h_pair = self.horizontal_interaction(horizontal_embedding)
        t_pair = self.typewell_interaction(typewell_embedding)
        product = h_pair[:, :, :, None] * t_pair[:, :, None, :]
        difference = (h_pair[:, :, :, None] - t_pair[:, :, None, :]).abs()
        probability = denoiser_probabilities.float().clamp_min(1.0e-8)
        log_prior = probability.log()
        log_prior = (log_prior - log_prior.amax(dim=-1, keepdim=True)).clamp_min(-16.0) / 8.0
        entropy = -(probability * probability.log()).sum(dim=-1)
        entropy = entropy / math.log(max(tvt_count, 2))
        entropy_volume = entropy[:, None, :, None].expand(-1, -1, -1, tvt_count)
        volume = torch.cat(
            [correlation, product, difference, log_prior[:, None], entropy_volume], dim=1
        )
        local_features = self.volume_projection(volume.to(horizontal_embedding.dtype))
        local_logits = self.local_head(local_features).squeeze(1)
        if contextualize:
            contextual_features = self.context(local_features)
            context_residual = self.context_head(contextual_features).squeeze(1)
            if self.config.context_residual_limit > 0:
                limit = float(self.config.context_residual_limit)
                context_residual = limit * torch.tanh(context_residual / limit)
            contextual_logits = local_logits + context_residual
        else:
            contextual_logits = local_logits
        return {
            "local_logits": local_logits,
            "contextual_logits": contextual_logits,
            "horizontal_embedding": horizontal_embedding,
            "typewell_embedding": typewell_embedding,
        }


def _sample_typewell_at_target(typewell: Tensor, grid: Tensor, target: Tensor) -> Tensor:
    right = torch.searchsorted(grid.contiguous(), target.contiguous()).clamp(1, grid.shape[1] - 1)
    left = right - 1
    low_grid = torch.gather(grid, 1, left)
    high_grid = torch.gather(grid, 1, right)
    fraction = (target - low_grid) / (high_grid - low_grid).clamp_min(1.0e-6)
    return torch.gather(typewell, 1, left) + fraction * (
        torch.gather(typewell, 1, right) - torch.gather(typewell, 1, left)
    )


def _masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1)


def dense_contextual_objective(
    model: DenseContextualTypewellMatcher,
    logits: Tensor,
    typewell_gr: Tensor,
    tvt_grid: Tensor,
    target_tvt: Tensor,
    md_grid: Tensor,
    trajectory_xy: Tensor,
    supervision_mask: Tensor,
    config: DenseContextualLossConfig | None = None,
    include_transition: bool = True,
    reference_logits: Tensor | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    cfg = config or DenseContextualLossConfig()
    logits = logits.float()
    distance = (tvt_grid[:, None, :] - target_tvt[:, :, None]).abs()
    target_weight = torch.exp(-0.5 * (distance / cfg.position_sigma_ft).square())
    target_weight /= target_weight.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
    log_probability = F.log_softmax(logits, dim=-1)
    probability = log_probability.exp()
    mask = supervision_mask.bool()
    position_row = -(target_weight * log_probability).sum(dim=-1)
    position_loss = _masked_mean(position_row, mask)

    within = distance <= cfg.recall_tolerance_ft
    positive_mass = (probability * within).sum(dim=-1).clamp_min(1.0e-8)
    recall_loss = _masked_mean(-positive_mass.log(), mask)

    target_gr = _sample_typewell_at_target(typewell_gr.float(), tvt_grid.float(), target_tvt.float())
    alias = (
        (typewell_gr[:, None, :] - target_gr[:, :, None]).abs() <= cfg.alias_gr_tolerance
    ) & (distance >= cfg.alias_exclusion_ft)
    positive_score = torch.logsumexp(logits.masked_fill(~within, -1.0e4), dim=-1)
    alias_score = logits.masked_fill(~alias, -1.0e4).amax(dim=-1)
    alias_rows = mask & alias.any(dim=-1)
    alias_loss = _masked_mean(
        F.relu(cfg.alias_margin + alias_score - positive_score), alias_rows
    )

    hard_negative_loss = logits.new_zeros(())
    if cfg.hard_negative_weight > 0:
        far = distance >= cfg.hard_negative_exclusion_ft
        retained_negatives = min(max(1, cfg.hard_negative_k), logits.shape[-1])
        hard_negative_score = logits.masked_fill(~far, -1.0e4).topk(
            retained_negatives, dim=-1
        ).values
        hard_negative_row = F.softplus(
            hard_negative_score + cfg.hard_negative_margin - positive_score[..., None]
        ).mean(dim=-1)
        hard_negative_loss = _masked_mean(hard_negative_row, mask & far.any(dim=-1))

    preservation_loss = logits.new_zeros(())
    if reference_logits is not None and cfg.preservation_weight > 0:
        reference_probability = F.softmax(reference_logits.detach().float(), dim=-1)
        preservation_row = F.kl_div(
            log_probability, reference_probability, reduction="none"
        ).sum(dim=-1)
        preservation_loss = _masked_mean(preservation_row, mask)

    transition_loss = logits.new_zeros(())
    transition_rows = logits.new_zeros(())
    if include_transition and cfg.transition_weight > 0 and logits.shape[1] > cfg.transition_stride:
        source = torch.arange(
            0, logits.shape[1] - cfg.transition_stride, cfg.transition_stride,
            device=logits.device,
        )
        target_index = source + cfg.transition_stride
        pair_mask = mask[:, source] & mask[:, target_index]
        retained = min(max(2, cfg.transition_k), logits.shape[-1])

        def transition_candidates(row_index: Tensor):
            row_logits = logits[:, row_index]
            top = row_logits.topk(retained - 1, dim=-1).indices
            truth = distance[:, row_index].argmin(dim=-1, keepdim=True)
            indices = torch.cat([top, truth], dim=-1)
            values = torch.gather(
                tvt_grid[:, None, :].expand(-1, len(row_index), -1), 2, indices
            )
            scores = torch.gather(row_logits, 2, indices)
            return values, scores

        source_tvt, source_score = transition_candidates(source)
        target_candidates, target_score = transition_candidates(target_index)
        delta_md = (md_grid[:, target_index] - md_grid[:, source])[:, :, None, None]
        delta_xy = (
            trajectory_xy[:, target_index] - trajectory_xy[:, source]
        )[:, :, None, None, :].expand(-1, -1, retained, retained, -1)
        delta_tvt = target_candidates[:, :, None, :] - source_tvt[:, :, :, None]
        transition_energy = model.transition_energy(
            delta_md.expand_as(delta_tvt), delta_tvt, delta_xy
        )
        joint_logits = (
            source_score[:, :, :, None] + target_score[:, :, None, :] + transition_energy
        )
        source_distance = (
            source_tvt - target_tvt[:, source, None]
        ) / cfg.position_sigma_ft
        target_distance = (
            target_candidates - target_tvt[:, target_index, None]
        ) / cfg.position_sigma_ft
        joint_target = torch.exp(
            -0.5 * source_distance[:, :, :, None].square()
            -0.5 * target_distance[:, :, None, :].square()
        )
        joint_target /= joint_target.sum(dim=(-2, -1), keepdim=True).clamp_min(1.0e-12)
        joint_log_probability = F.log_softmax(
            joint_logits.flatten(-2), dim=-1
        ).reshape_as(joint_logits)
        transition_row = -(joint_target * joint_log_probability).sum(dim=(-2, -1))
        transition_loss = _masked_mean(transition_row, pair_mask)
        transition_rows = pair_mask.sum().float()

    total = (
        cfg.position_weight * position_loss
        + cfg.recall_weight * recall_loss
        + cfg.alias_weight * alias_loss
        + cfg.hard_negative_weight * hard_negative_loss
        + cfg.preservation_weight * preservation_loss
        + (cfg.transition_weight * transition_loss if include_transition else 0.0)
    )
    return total, {
        "position_loss": position_loss.detach(),
        "recall_loss": recall_loss.detach(),
        "alias_loss": alias_loss.detach(),
        "hard_negative_loss": hard_negative_loss.detach(),
        "preservation_loss": preservation_loss.detach(),
        "transition_loss": transition_loss.detach(),
        "positive_mass": _masked_mean(positive_mass.detach(), mask),
        "transition_rows": transition_rows.detach(),
    }


__all__ = [
    "DenseContextualLossConfig",
    "DenseContextualMatcherConfig",
    "DenseContextualTypewellMatcher",
    "dense_contextual_objective",
]
