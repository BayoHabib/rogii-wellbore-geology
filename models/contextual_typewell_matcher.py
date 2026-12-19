"""Learned local matcher over physically calibrated horizontal and Typewell patches."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class ContextualTypewellMatcherConfig:
    horizontal_channels: int = 3
    patch_size: int = 9
    hidden_channels: int = 32
    embedding_dim: int = 64
    scalar_hidden: int = 32


@dataclass(frozen=True)
class ContextualMatcherLossConfig:
    tolerance_ft: float = 5.0
    hard_margin: float = 0.25
    hard_weight: float = 0.25


class OrderedPatchEncoder(nn.Module):
    """Encode a short ordered patch without discarding direction by pooling."""

    def __init__(self, input_channels: int, patch_size: int, hidden: int, embedding: int) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.network = nn.Sequential(
            nn.Conv1d(input_channels, hidden, 3, padding=1),
            nn.GroupNorm(min(8, hidden), hidden),
            nn.SiLU(),
            nn.Conv1d(hidden, hidden, 3, padding=1),
            nn.SiLU(),
        )
        self.project = nn.Linear(hidden * self.patch_size, embedding)

    def forward(self, patch: Tensor) -> Tensor:
        if patch.shape[-1] != self.patch_size:
            raise ValueError(f"expected patch size {self.patch_size}, got {patch.shape[-1]}")
        hidden = self.network(patch)
        return F.normalize(self.project(hidden.flatten(1)), dim=-1, eps=1.0e-6)


class ContextualTypewellMatcher(nn.Module):
    """Score K candidates per MD after the physical slope-bank reduction."""

    def __init__(self, config: ContextualTypewellMatcherConfig | None = None) -> None:
        super().__init__()
        self.config = config or ContextualTypewellMatcherConfig()
        cfg = self.config
        self.horizontal_encoder = OrderedPatchEncoder(
            cfg.horizontal_channels, cfg.patch_size, cfg.hidden_channels, cfg.embedding_dim
        )
        self.typewell_encoder = OrderedPatchEncoder(
            1, cfg.patch_size, cfg.hidden_channels, cfg.embedding_dim
        )
        self.query = nn.Linear(cfg.embedding_dim, cfg.embedding_dim, bias=False)
        self.key = nn.Linear(cfg.embedding_dim, cfg.embedding_dim, bias=False)
        self.scalar_head = nn.Sequential(
            nn.Linear(7, cfg.scalar_hidden),
            nn.SiLU(),
            nn.Linear(cfg.scalar_hidden, 1),
        )
        self.log_temperature = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        horizontal_patch: Tensor,
        typewell_patch: Tensor,
        scalar_mismatch: Tensor,
        patch_cost: Tensor,
        candidate_rate: Tensor,
        horizontal_valid: Tensor | None = None,
        typewell_valid: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if horizontal_patch.ndim != 4:
            raise ValueError("horizontal_patch must have shape [B,N,C,W]")
        if typewell_patch.ndim not in (4, 5):
            raise ValueError("typewell_patch must have shape [B,N,K,W] or [B,N,K,R,W]")
        if typewell_patch.ndim == 4:
            typewell_patch = typewell_patch.unsqueeze(3)
        batch, steps, candidates, retained_rates, width = typewell_patch.shape
        if horizontal_patch.shape[:2] != (batch, steps) or horizontal_patch.shape[-1] != width:
            raise ValueError("horizontal and Typewell patches must share B, N and W")
        expected = (batch, steps, candidates)
        rate_expected = (batch, steps, candidates, retained_rates)

        def expand_rates(values: Tensor, name: str) -> Tensor:
            if values.shape == expected:
                return values[..., None].expand(rate_expected)
            if values.shape == rate_expected:
                return values
            raise ValueError(f"{name} must have shape [B,N,K] or [B,N,K,R]")

        scalar_mismatch = expand_rates(scalar_mismatch, "scalar_mismatch")
        patch_cost = expand_rates(patch_cost, "patch_cost")
        candidate_rate = expand_rates(candidate_rate, "candidate_rate")

        horizontal_embedding = self.horizontal_encoder(
            horizontal_patch.reshape(batch * steps, horizontal_patch.shape[2], width)
        ).reshape(batch, steps, -1)
        typewell_embedding = self.typewell_encoder(
            typewell_patch.reshape(batch * steps * candidates * retained_rates, 1, width)
        ).reshape(batch, steps, candidates, retained_rates, -1)
        query = self.query(horizontal_embedding)
        key = self.key(typewell_embedding)
        similarity = torch.einsum("bnd,bnkrd->bnkr", query, key) / query.shape[-1] ** 0.5
        horizontal_expanded = horizontal_embedding[:, :, None, None]
        embedding_l1 = (horizontal_expanded - typewell_embedding).abs().mean(-1)
        embedding_product = (horizontal_expanded * typewell_embedding).mean(-1)
        scalar_features = torch.stack(
            [
                scalar_mismatch,
                patch_cost,
                candidate_rate,
                candidate_rate.abs(),
                embedding_l1,
                embedding_product,
                similarity,
            ],
            dim=-1,
        )
        correction = self.scalar_head(scalar_features).squeeze(-1)
        temperature = self.log_temperature.exp().clamp(0.1, 10.0)
        rate_logits = (similarity + correction) / temperature
        rate_valid = torch.ones_like(rate_logits, dtype=torch.bool)
        if horizontal_valid is not None:
            rate_valid &= horizontal_valid.any(dim=-1)[:, :, None, None]
        if typewell_valid is not None:
            if typewell_valid.ndim == 4:
                typewell_valid = typewell_valid.unsqueeze(3)
            rate_valid &= typewell_valid.any(dim=-1)
        rate_logits = rate_logits.masked_fill(~rate_valid, -1.0e4)
        valid_count = rate_valid.sum(dim=-1)
        logits = torch.logsumexp(rate_logits, dim=-1) - valid_count.clamp_min(1).log()
        valid = valid_count > 0
        logits = logits.masked_fill(~valid, -1.0e4)
        return {
            "logits": logits,
            "rate_logits": rate_logits,
            "valid_rate": rate_valid,
            "valid_candidate": valid,
            "horizontal_embedding": horizontal_embedding,
            "typewell_embedding": typewell_embedding,
        }


def contextual_matcher_objective(
    output: dict[str, Tensor],
    candidate_tvt: Tensor,
    target_tvt: Tensor,
    supervision_mask: Tensor,
    config: ContextualMatcherLossConfig | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    cfg = config or ContextualMatcherLossConfig()
    logits = output["logits"].float()
    valid_candidate = output["valid_candidate"]
    positive = (
        (candidate_tvt.float() - target_tvt.float()[:, :, None]).abs()
        <= float(cfg.tolerance_ft)
    ) & valid_candidate
    supervised = supervision_mask.bool() & positive.any(dim=-1)
    log_probabilities = F.log_softmax(logits, dim=-1)
    positive_log_mass = torch.logsumexp(
        log_probabilities.masked_fill(~positive, -1.0e4), dim=-1
    )
    recall_loss = -(positive_log_mass * supervised).sum() / supervised.sum().clamp_min(1)

    negative = valid_candidate & ~positive
    hardest_negative = logits.masked_fill(~negative, -1.0e4).max(dim=-1).values
    strongest_positive = logits.masked_fill(~positive, -1.0e4).max(dim=-1).values
    hard_rows = supervised & negative.any(dim=-1)
    hard = F.relu(float(cfg.hard_margin) + hardest_negative - strongest_positive)
    hard_loss = (hard * hard_rows).sum() / hard_rows.sum().clamp_min(1)
    total = recall_loss + float(cfg.hard_weight) * hard_loss
    with torch.no_grad():
        probability = torch.softmax(logits, dim=-1)
        positive_mass = (probability * positive).sum(dim=-1)
        coverage = (positive.any(dim=-1) * supervision_mask.bool()).sum() / supervision_mask.sum().clamp_min(1)
    return total, {
        "recall_loss": recall_loss,
        "hard_loss": hard_loss,
        "positive_coverage": coverage.float(),
        "positive_mass": (positive_mass * supervised).sum() / supervised.sum().clamp_min(1),
    }


__all__ = [
    "ContextualMatcherLossConfig",
    "ContextualTypewellMatcher",
    "ContextualTypewellMatcherConfig",
    "OrderedPatchEncoder",
    "contextual_matcher_objective",
]
