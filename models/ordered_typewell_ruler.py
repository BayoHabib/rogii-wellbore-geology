"""Typewell-only ordered ruler model.

The module learns local GR embeddings, a soft ordered zone partition, boundary
evidence, and zone prototypes without geological labels. TVT is used only as an
ordered sampling axis by the training/evaluation code.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def group_count(channels: int, maximum: int = 8) -> int:
    for groups in range(min(maximum, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class MultiScaleBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.05):
        super().__init__()
        widths = [channels // 3, channels // 3, channels - 2 * (channels // 3)]
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(channels, widths[0], 5, padding=2), nn.GroupNorm(group_count(widths[0]), widths[0]), nn.SiLU()),
            nn.Sequential(nn.Conv1d(channels, widths[1], 5, padding=8, dilation=4), nn.GroupNorm(group_count(widths[1]), widths[1]), nn.SiLU()),
            nn.Sequential(nn.Conv1d(channels, widths[2], 5, padding=32, dilation=16), nn.GroupNorm(group_count(widths[2]), widths[2]), nn.SiLU()),
        ])
        self.mix = nn.Sequential(nn.Conv1d(channels, channels, 1), nn.GroupNorm(8, channels), nn.SiLU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mix(torch.cat([branch(x) for branch in self.branches], dim=1))


class OrderedTypewellRuler(nn.Module):
    def __init__(self, hidden: int = 96, zones: int = 16, dropout: float = 0.05):
        super().__init__()
        self.zones = int(zones)
        self.stem = nn.Sequential(
            nn.Conv1d(2, hidden, 7, padding=3), nn.GroupNorm(8, hidden), nn.SiLU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.GroupNorm(8, hidden), nn.SiLU(),
        )
        self.blocks = nn.ModuleList([MultiScaleBlock(hidden, dropout) for _ in range(4)])
        self.token_norm = nn.LayerNorm(hidden)
        self.zone_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, zones))
        self.boundary_head = nn.Sequential(nn.LayerNorm(hidden * 3), nn.Linear(hidden * 3, hidden), nn.GELU(), nn.Linear(hidden, 1))
        self.prototypes = nn.Parameter(torch.randn(zones, hidden) * 0.05)
        self.reconstruction = nn.Sequential(nn.Conv1d(hidden, hidden, 1), nn.SiLU(), nn.Conv1d(hidden, 1, 1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.stem(x)
        for block in self.blocks:
            h = block(h)
        tokens = self.token_norm(h.transpose(1, 2))
        zone_logits = self.zone_head(tokens)
        zone_prob = zone_logits.softmax(-1)
        quantized = torch.einsum("blk,kd->bld", zone_prob, self.prototypes)
        left, right = tokens[:, :-1], tokens[:, 1:]
        boundary_features = torch.cat([left, right, (right - left).abs()], dim=-1)
        boundary_logits = self.boundary_head(boundary_features).squeeze(-1)
        return {
            "tokens": tokens,
            "zone_logits": zone_logits,
            "zone_prob": zone_prob,
            "quantized": quantized,
            "prototypes": self.prototypes,
            "boundary_logits": boundary_logits,
            "boundary_prob": boundary_logits.sigmoid(),
            "reconstruction": self.reconstruction(quantized.transpose(1, 2)),
        }


def ordered_ruler_loss(
    out: dict[str, torch.Tensor],
    aug: dict[str, torch.Tensor],
    x: torch.Tensor,
    min_bins: int = 24,
    w_recon: float = 0.05,
    w_commit: float = 0.20,
    w_order: float = 0.50,
    w_boundary: float = 0.20,
    w_width: float = 0.20,
    w_balance: float = 0.50,
    w_confidence: float = 0.15,
    w_proto: float = 0.10,
    w_consistency: float = 0.50,
) -> dict[str, torch.Tensor]:
    p = out["zone_prob"]
    k = p.shape[-1]
    ids = torch.arange(k, device=p.device, dtype=p.dtype)
    expected = (p * ids).sum(-1)
    order = F.relu(expected[:, :-1] - expected[:, 1:]).mean()
    change = 1.0 - (p[:, :-1] * p[:, 1:]).sum(-1)
    boundary_fit = F.mse_loss(out["boundary_prob"], change.detach())
    boundary_sparse = out["boundary_prob"].mean()
    width = 0.0
    for shift in range(1, max(int(min_bins), 1)):
        width = width + (out["boundary_prob"][:, shift:] * out["boundary_prob"][:, :-shift]).mean() / float(shift)
    mean_p = p.mean(dim=1)
    uniform = torch.full_like(mean_p, 1.0 / k)
    balance = F.kl_div(mean_p.clamp_min(1e-7).log(), uniform, reduction="batchmean")
    entropy = -(p.clamp_min(1e-7) * p.clamp_min(1e-7).log()).sum(-1).mean()
    proto = F.normalize(out["prototypes"], dim=-1)
    proto_dist = 1.0 - proto @ proto.transpose(0, 1)
    proto_sep = F.relu(0.15 - proto_dist[~torch.eye(proto.shape[0], dtype=torch.bool, device=proto.device)]).mean() if proto.shape[0] > 1 else proto.sum() * 0.0
    recon = F.smooth_l1_loss(out["reconstruction"], x[:, :1])
    commit = F.smooth_l1_loss(out["tokens"], out["quantized"].detach())
    consistency = F.kl_div(aug["zone_prob"].clamp_min(1e-7).log(), p.detach(), reduction="batchmean")
    loss = (
        w_recon * recon + w_commit * commit + w_order * order
        + w_boundary * (boundary_fit + boundary_sparse)
        + w_width * width + w_balance * balance + w_confidence * entropy
        + w_proto * proto_sep + w_consistency * consistency
    )
    return {
        "loss": loss, "reconstruction": recon.detach(), "commitment": commit.detach(),
        "order": order.detach(), "boundary": boundary_fit.detach(), "boundary_sparse": boundary_sparse.detach(),
        "width": width.detach() if torch.is_tensor(width) else torch.tensor(width, device=p.device),
        "balance": balance.detach(), "confidence_entropy": entropy.detach(),
        "prototype_separation": proto_sep.detach(), "consistency": consistency.detach(),
    }
