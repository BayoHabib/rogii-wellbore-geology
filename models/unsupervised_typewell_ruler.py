"""Unsupervised typewell-only ruler representation."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class RulerEncoder(nn.Module):
    def __init__(self, hidden: int = 64, zones: int = 16, dropout: float = 0.05):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, hidden, 7, padding=3), nn.GroupNorm(8, hidden), nn.SiLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.GroupNorm(8, hidden), nn.SiLU(),
        )
        self.blocks = nn.ModuleList()
        for dilation in (1, 2, 4, 8):
            self.blocks.append(nn.Sequential(
                nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation),
                nn.GroupNorm(8, hidden), nn.SiLU(), nn.Dropout(dropout),
                nn.Conv1d(hidden, hidden, 1),
            ))
        self.embedding = nn.Conv1d(hidden, hidden, 1)
        self.zone_head = nn.Linear(hidden, zones)
        self.zone_prototypes = nn.Parameter(torch.randn(zones, hidden) * 0.05)
        self.reconstruction = nn.Conv1d(hidden, 1, 1)
        self.zones = int(zones)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.stem(x)
        for block in self.blocks:
            h = h + block(h)
        h = self.embedding(h)
        tokens = h.transpose(1, 2)
        logits = self.zone_head(tokens)
        probs = logits.softmax(-1)
        quantized = torch.einsum("blk,kd->bld", probs, self.zone_prototypes)
        return {
            "embedding": tokens,
            "zone_logits": logits,
            "zone_prob": probs,
            "quantized": quantized,
            "reconstruction": self.reconstruction(quantized.transpose(1, 2)),
        }


def ruler_unsupervised_loss(
    clean: dict[str, torch.Tensor],
    augmented: dict[str, torch.Tensor],
    x: torch.Tensor,
    order_weight: float = 0.2,
    smooth_weight: float = 0.2,
    usage_weight: float = 0.2,
    consistency_weight: float = 0.5,
    confidence_weight: float = 0.3,
    commitment_weight: float = 0.2,
) -> dict[str, torch.Tensor]:
    probs = clean["zone_prob"]
    mean_prob = probs.mean(dim=1)
    entropy = -(probs.clamp_min(1e-7) * probs.clamp_min(1e-7).log()).sum(-1).mean()
    usage_entropy = -(mean_prob.clamp_min(1e-7) * mean_prob.clamp_min(1e-7).log()).sum(-1).mean()
    expected = (probs * torch.arange(probs.shape[-1], device=probs.device, dtype=probs.dtype)).sum(-1)
    order_loss = F.relu(-(expected[:, 1:] - expected[:, :-1])).mean()
    smooth_loss = (probs[:, 1:] - probs[:, :-1]).square().mean()
    reconstruction = F.smooth_l1_loss(clean["reconstruction"], x[:, :1])
    commitment = F.smooth_l1_loss(clean["embedding"], clean["quantized"].detach())
    consistency = F.kl_div(
        augmented["zone_prob"].clamp_min(1e-7).log(),
        probs.detach(),
        reduction="batchmean",
    )
    loss = reconstruction + commitment_weight * commitment + order_weight * order_loss + smooth_weight * smooth_loss
    loss = loss + usage_weight * (-usage_entropy) + confidence_weight * entropy + consistency_weight * consistency
    return {
        "loss": loss,
        "reconstruction": reconstruction.detach(),
        "commitment": commitment.detach(),
        "order": order_loss.detach(),
        "smooth": smooth_loss.detach(),
        "usage_entropy": usage_entropy.detach(),
        "consistency": consistency.detach(),
    }
