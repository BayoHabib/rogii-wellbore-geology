"""Listwise scoring of real PF trajectory candidates."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from models.geological_signal_encoder import GeologicalSignalEncoder


@dataclass(frozen=True)
class PFCompetitiveLossConfig:
    listwise_weight: float = 1.0
    pairwise_weight: float = 0.5
    risk_weight: float = 0.1
    anchor_weight: float = 0.5
    score_temperature: float = 0.5
    error_gap_scale_ft: float = 5.0
    anchor_tolerance_ft: float = 1.0


@dataclass(frozen=True)
class PFSignalMatcherConfig:
    hidden_channels: int = 96
    set_attention_heads: int = 4
    set_attention_layers: int = 2
    dropout: float = 0.10


@dataclass(frozen=True)
class PFSignalMatcherLossConfig:
    target_tau_ft: float = 2.0
    score_temperature: float = 0.5
    listwise_weight: float = 1.0
    hard_negative_weight: float = 0.5
    risk_weight: float = 0.25
    hard_negative_gap_ft: float = 5.0
    hard_negative_margin: float = 0.5
    hard_negative_topk: int = 8


class PFCompetitiveTrajectoryScorer(nn.Module):
    """Compare a bank jointly instead of scoring independent signal pairs."""

    def __init__(self, encoder: GeologicalSignalEncoder, hidden_channels: int = 96) -> None:
        super().__init__()
        self.encoder = encoder
        channels = encoder.config.embedding_channels
        pair_channels = 4 * channels
        self.local_interaction = nn.Sequential(
            nn.Conv1d(pair_channels, hidden_channels, 1),
            nn.GELU(),
            nn.Conv1d(
                hidden_channels,
                hidden_channels,
                5,
                padding=2,
                groups=hidden_channels,
            ),
            nn.GELU(),
            nn.Conv1d(hidden_channels, 1, 1),
        )
        # mean/max/std local compatibility plus six inference-time features.
        self.segment_head = nn.Sequential(
            nn.Linear(9, hidden_channels),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.GELU(),
            nn.Linear(hidden_channels // 2, 1),
        )

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        horizontal = batch["horizontal"]
        candidates = batch["candidates"]
        mask = batch["mask"].bool()
        candidate_mask = batch.get("candidate_mask", mask[:, None].expand(candidates.shape[:2] + mask.shape[1:])).bool()
        batch_size, candidate_count, channels, length = candidates.shape
        horizontal_output = self.encoder.encode_horizontal(horizontal, mask)
        candidate_output = self.encoder.encode_typewell(
            candidates.reshape(batch_size * candidate_count, channels, length),
            candidate_mask.reshape(batch_size * candidate_count, length),
        )
        h = horizontal_output["final"][:, None].expand(-1, candidate_count, -1, -1)
        t = candidate_output["final"].reshape(batch_size, candidate_count, -1, length)
        interaction = torch.cat([h, t, (h - t).abs(), h * t], dim=2)
        local_score = self.local_interaction(
            interaction.reshape(batch_size * candidate_count, -1, length)
        ).reshape(batch_size, candidate_count, length)
        common = mask[:, None] & candidate_mask
        valid = common.to(local_score.dtype)
        count = valid.sum(dim=-1).clamp_min(1.0)
        local_mean = (local_score * valid).sum(dim=-1) / count
        local_max = local_score.masked_fill(~common, -1.0e4).max(dim=-1).values
        local_var = ((local_score - local_mean[..., None]).square() * valid).sum(dim=-1) / count
        candidate_path = batch["candidate_tvt"]
        anchor_tvt = batch["anchor_tvt"][:, None, None]
        deviation = candidate_path - anchor_tvt
        physical_score = batch["physical_score"]
        physical_score = (physical_score - physical_score.mean(dim=1, keepdim=True)) / physical_score.std(
            dim=1, keepdim=True, unbiased=False
        ).clamp_min(1.0e-4)
        autocorrelation = batch["autocorrelation"][:, None].expand(-1, candidate_count)
        anchor_indicator = batch["anchor_indicator"].to(local_mean.dtype)
        features = torch.stack(
            [
                local_mean,
                local_max,
                torch.sqrt(local_var.clamp_min(1.0e-8)),
                physical_score,
                deviation.mean(dim=-1) / 20.0,
                deviation.abs().mean(dim=-1) / 20.0,
                deviation.std(dim=-1, unbiased=False) / 10.0,
                autocorrelation,
                anchor_indicator,
            ],
            dim=-1,
        )
        score = self.segment_head(features).squeeze(-1)
        return {"score": score, "local_score": local_score, "features": features}


class PFSignalSetMatcher(nn.Module):
    """Signal-only, permutation-equivariant matcher for a competing PF bank."""

    def __init__(
        self,
        encoder: GeologicalSignalEncoder,
        config: PFSignalMatcherConfig | None = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.config = config or PFSignalMatcherConfig()
        embedding = encoder.config.embedding_channels
        hidden = self.config.hidden_channels
        level_count = len(encoder.config.context_scales_ft)
        self.local_interactions = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(4 * embedding, hidden, 1),
                nn.GELU(),
                nn.Conv1d(hidden, hidden, 5, padding=2, groups=hidden),
                nn.GELU(),
                nn.Conv1d(hidden, 1, 1),
            )
            for _ in range(level_count)
        )
        self.candidate_projection = nn.Sequential(
            nn.Linear(3 * level_count, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=self.config.set_attention_heads,
            dim_feedforward=4 * hidden,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.candidate_context = nn.TransformerEncoder(
            layer, num_layers=self.config.set_attention_layers
        )
        self.score_head = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        horizontal = batch["horizontal"]
        candidates = batch["candidates"]
        mask = batch["mask"].bool()
        candidate_mask = batch.get(
            "candidate_mask", mask[:, None].expand(candidates.shape[:2] + mask.shape[1:])
        ).bool()
        batch_size, candidate_count, channels, length = candidates.shape
        horizontal_output = self.encoder.encode_horizontal(horizontal, mask)
        candidate_output = self.encoder.encode_typewell(
            candidates.reshape(batch_size * candidate_count, channels, length),
            candidate_mask.reshape(batch_size * candidate_count, length),
        )
        common = mask[:, None] & candidate_mask
        valid = common.to(horizontal.dtype)
        count = valid.sum(dim=-1).clamp_min(1.0)
        summaries = []
        local_scores = []
        for horizontal_level, candidate_level, interaction_head in zip(
            horizontal_output["levels"],
            candidate_output["levels"],
            self.local_interactions,
        ):
            h = horizontal_level[:, None].expand(-1, candidate_count, -1, -1)
            t = candidate_level.reshape(batch_size, candidate_count, -1, length)
            interaction = torch.cat([h, t, (h - t).abs(), h * t], dim=2)
            local = interaction_head(
                interaction.reshape(batch_size * candidate_count, -1, length)
            ).reshape(batch_size, candidate_count, length)
            local_scores.append(local)
            mean = (local * valid).sum(dim=-1) / count
            maximum = local.masked_fill(~common, -1.0e4).max(dim=-1).values
            variance = ((local - mean[..., None]).square() * valid).sum(dim=-1) / count
            summaries.extend([mean, maximum, torch.sqrt(variance.clamp_min(1.0e-8))])
        descriptor = self.candidate_projection(torch.stack(summaries, dim=-1))
        contextual = self.candidate_context(descriptor)
        score = self.score_head(contextual).squeeze(-1)
        return {
            "score": score,
            "candidate_embedding": contextual,
            "local_score": torch.stack(local_scores, dim=2),
        }


def pf_signal_matcher_loss(
    batch: dict[str, Tensor],
    output: dict[str, Tensor],
    config: PFSignalMatcherLossConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    cfg = config or PFSignalMatcherLossConfig()
    score = output["score"].float()
    error = batch["candidate_error_ft"].float()
    temperature = max(float(cfg.score_temperature), 1.0e-4)
    target_tau = max(float(cfg.target_tau_ft), 1.0e-4)
    target = torch.softmax(-error / target_tau, dim=1)
    log_probability = torch.log_softmax(score / temperature, dim=1)
    listwise = -(target * log_probability).sum(dim=1).mean()

    best_error, best_index = error.min(dim=1)
    positive_score = (target * score).sum(dim=1)
    negative_mask = error >= best_error[:, None] + float(cfg.hard_negative_gap_ft)
    negative_score = score.masked_fill(~negative_mask, -1.0e4)
    topk = min(max(int(cfg.hard_negative_topk), 1), score.shape[1])
    hard = negative_score.topk(topk, dim=1).values
    hard_valid = hard > -5.0e3
    hard_rows = F.softplus(
        float(cfg.hard_negative_margin) + hard - positive_score[:, None]
    )
    hard_negative = (hard_rows * hard_valid).sum() / hard_valid.sum().clamp_min(1)

    probability = torch.softmax(score / temperature, dim=1)
    risk = (probability * error.clamp_max(100.0)).sum(dim=1).mean() / 100.0
    total = (
        float(cfg.listwise_weight) * listwise
        + float(cfg.hard_negative_weight) * hard_negative
        + float(cfg.risk_weight) * risk
    )
    selected = score.argmax(dim=1)
    selected_error = error.gather(1, selected[:, None])[:, 0]
    physical_selected = batch["physical_score"].argmax(dim=1)
    physical_error = error.gather(1, physical_selected[:, None])[:, 0]
    metrics = {
        "loss": total.detach(),
        "listwise": listwise.detach(),
        "hard_negative": hard_negative.detach(),
        "risk": risk.detach(),
        "top1_accuracy": (selected == best_index).float().mean().detach(),
        "selected_rmse_ft": torch.sqrt(selected_error.square().mean()).detach(),
        "physical_rmse_ft": torch.sqrt(physical_error.square().mean()).detach(),
        "oracle_rmse_ft": torch.sqrt(best_error.square().mean()).detach(),
        "beats_physical_rate": (selected_error < physical_error).float().mean().detach(),
    }
    if "anchor_indicator" in batch:
        anchor_index = batch["anchor_indicator"].to(torch.int64).argmax(dim=1)
        metrics["anchor_selection_rate"] = (selected == anchor_index).float().mean().detach()
        anchor_error = error.gather(1, anchor_index[:, None])[:, 0]
        metrics["anchor_rmse_ft"] = torch.sqrt(anchor_error.square().mean()).detach()
    return total, metrics


def pf_competitive_loss(
    batch: dict[str, Tensor],
    output: dict[str, Tensor],
    config: PFCompetitiveLossConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    cfg = config or PFCompetitiveLossConfig()
    score = output["score"].float()
    error = batch["candidate_error_ft"].float()
    temperature = max(float(cfg.score_temperature), 1.0e-4)
    best = error.argmin(dim=1)
    listwise = F.cross_entropy(score / temperature, best)
    best_score = score.gather(1, best[:, None])
    best_error = error.gather(1, best[:, None])
    gap = (error - best_error).clamp_min(0.0)
    gap_weight = (gap / max(float(cfg.error_gap_scale_ft), 1.0e-6)).clamp_max(4.0)
    pairwise_rows = F.softplus(-(best_score - score) / temperature) * gap_weight
    pairwise = pairwise_rows.sum() / (gap_weight > 0.0).sum().clamp_min(1)
    probability = torch.softmax(score / temperature, dim=1)
    risk = (probability * error.clamp_max(100.0)).sum(dim=1).mean() / 100.0

    anchor_mask = batch["anchor_indicator"].bool()
    if not torch.all(anchor_mask.sum(dim=1) == 1):
        raise ValueError("each candidate bank must contain exactly one anchor")
    anchor_index = anchor_mask.to(torch.int64).argmax(dim=1)
    anchor_score = score.gather(1, anchor_index[:, None])[:, 0]
    anchor_error = error.gather(1, anchor_index[:, None])[:, 0]
    other_score = score.masked_fill(anchor_mask, -1.0e4).logsumexp(dim=1)
    other_error = error.masked_fill(anchor_mask, float("inf")).min(dim=1).values
    anchor_target = (
        anchor_error <= other_error + float(cfg.anchor_tolerance_ft)
    ).to(score.dtype)
    anchor_logit = (anchor_score - other_score) / temperature
    anchor_loss = F.binary_cross_entropy_with_logits(anchor_logit, anchor_target)

    selected = score.argmax(dim=1)
    selected_error = error.gather(1, selected[:, None])[:, 0]
    physical_selected = batch["physical_score"].argmax(dim=1)
    physical_selected_error = error.gather(1, physical_selected[:, None])[:, 0]
    top1_accuracy = (selected == best).float().mean()
    anchor_accuracy = ((anchor_logit >= 0.0) == anchor_target.bool()).float().mean()
    total = (
        float(cfg.listwise_weight) * listwise
        + float(cfg.pairwise_weight) * pairwise
        + float(cfg.risk_weight) * risk
        + float(cfg.anchor_weight) * anchor_loss
    )
    metrics = {
        "loss": total.detach(),
        "listwise": listwise.detach(),
        "pairwise": pairwise.detach(),
        "risk": risk.detach(),
        "anchor_loss": anchor_loss.detach(),
        "top1_accuracy": top1_accuracy.detach(),
        "anchor_accuracy": anchor_accuracy.detach(),
        "selected_rmse_ft": torch.sqrt(selected_error.square().mean()).detach(),
        "physical_rmse_ft": torch.sqrt(physical_selected_error.square().mean()).detach(),
        "anchor_rmse_ft": torch.sqrt(anchor_error.square().mean()).detach(),
        "oracle_rmse_ft": torch.sqrt(best_error[:, 0].square().mean()).detach(),
        "beats_physical_rate": (selected_error < physical_selected_error).float().mean().detach(),
        "anchor_selection_rate": (selected == anchor_index).float().mean().detach(),
    }
    return total, metrics


__all__ = [
    "PFCompetitiveLossConfig",
    "PFCompetitiveTrajectoryScorer",
    "PFSignalMatcherConfig",
    "PFSignalMatcherLossConfig",
    "PFSignalSetMatcher",
    "pf_competitive_loss",
    "pf_signal_matcher_loss",
]
