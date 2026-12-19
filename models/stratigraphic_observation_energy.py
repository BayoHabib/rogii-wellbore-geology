"""Learned observation energy for ``GR_h`` versus direct Typewell reads.

The module deliberately contains no TVT coordinate, candidate error, geometry,
or trajectory prior.  It estimates only the observation term

    E_obs(GR_h, Typewell o tau_k)

for a short physical MD patch.  A path model may consume this energy later,
but cannot change what this module considers signal-compatible.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class StratigraphicObservationEnergyConfig:
    channels: int = 48
    dilated_blocks: int = 4
    dropout: float = 0.05


class _ResidualDilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = 2 * dilation
        self.first = nn.Conv1d(channels, channels, 5, padding=padding, dilation=dilation)
        self.second = nn.Conv1d(channels, channels, 5, padding=padding, dilation=dilation)
        self.norm_first = nn.GroupNorm(8, channels)
        self.norm_second = nn.GroupNorm(8, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: Tensor) -> Tensor:
        residual = values
        values = F.gelu(self.norm_first(self.first(values)))
        values = self.dropout(values)
        values = self.norm_second(self.second(values))
        return F.gelu(values + residual)


class _DomainEncoder(nn.Module):
    """Domain-specific temporal encoder; no shared weights across GR domains."""

    def __init__(self, channels: int, blocks: int, dropout: float) -> None:
        super().__init__()
        self.stem = nn.Conv1d(1, channels, 5, padding=2)
        self.blocks = nn.ModuleList(
            _ResidualDilatedBlock(channels, 2**index, dropout) for index in range(blocks)
        )
        self.project = nn.Conv1d(channels, channels, 1)

    def forward(self, signal: Tensor) -> Tensor:
        encoded = F.gelu(self.stem(signal))
        for block in self.blocks:
            encoded = block(encoded)
        return self.project(encoded)


class StratigraphicObservationEnergy(nn.Module):
    """Return a learned compatibility energy for each candidate projection.

    Inputs are robustly normalized on the shared well scale before entering the
    module.  Lower values mean stronger stratigraphic compatibility.
    """

    def __init__(self, config: StratigraphicObservationEnergyConfig | None = None) -> None:
        super().__init__()
        self.config = config or StratigraphicObservationEnergyConfig()
        channels = self.config.channels
        self.horizontal_encoder = _DomainEncoder(
            channels, self.config.dilated_blocks, self.config.dropout
        )
        self.typewell_encoder = _DomainEncoder(
            channels, self.config.dilated_blocks, self.config.dropout
        )
        self.comparison = nn.Sequential(
            nn.Conv1d(4 * channels, channels, 1),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Conv1d(channels, 1, 1),
        )

    def forward(
        self,
        horizontal: Tensor,
        candidate_reads: Tensor,
        mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Score direct Typewell reads.

        Args:
            horizontal: ``[B, L]`` or ``[B, 1, L]`` observed horizontal GR.
            candidate_reads: ``[B, K, L]`` direct projected Typewell GR.
            mask: optional valid-patch mask ``[B, L]``.
        """
        if horizontal.ndim == 2:
            horizontal = horizontal[:, None]
        if horizontal.ndim != 3 or horizontal.shape[1] != 1:
            raise ValueError("horizontal must have shape [B,L] or [B,1,L]")
        if candidate_reads.ndim != 3:
            raise ValueError("candidate_reads must have shape [B,K,L]")
        batch, candidates, length = candidate_reads.shape
        if horizontal.shape[0] != batch or horizontal.shape[-1] != length:
            raise ValueError("horizontal and candidate_reads must share B and L")
        if candidates < 1:
            raise ValueError("candidate_reads must contain at least one candidate")
        horizontal_embedding = self.horizontal_encoder(horizontal)
        typewell_embedding = self.typewell_encoder(candidate_reads.reshape(batch * candidates, 1, length))
        typewell_embedding = typewell_embedding.reshape(batch, candidates, -1, length)
        horizontal_embedding = horizontal_embedding[:, None].expand(-1, candidates, -1, -1)
        pair = torch.cat(
            [
                horizontal_embedding,
                typewell_embedding,
                (horizontal_embedding - typewell_embedding).abs(),
                horizontal_embedding * typewell_embedding,
            ],
            dim=2,
        ).reshape(batch * candidates, -1, length)
        local_energy = F.softplus(self.comparison(pair)).reshape(batch, candidates, length)
        if mask is None:
            valid = torch.ones(batch, length, dtype=torch.bool, device=local_energy.device)
        else:
            if mask.shape != (batch, length):
                raise ValueError("mask must have shape [B,L]")
            valid = mask.bool()
        denominator = valid.sum(dim=-1, keepdim=True).clamp_min(1).to(local_energy.dtype)
        energy = (local_energy * valid[:, None].to(local_energy.dtype)).sum(dim=-1) / denominator
        return {
            "energy": energy,
            "local_energy": local_energy,
            "horizontal_embedding": horizontal_embedding[:, 0],
            "typewell_embedding": typewell_embedding,
        }


def stratigraphic_energy_loss(
    output: dict[str, Tensor],
    *,
    candidate_error_ft: Tensor | None = None,
    positive_index: int = 0,
    margin: float = 0.15,
    direct_auxiliary_weight: float = 0.25,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Listwise PF-oracle objective with optional direct-read calibration.

    If ``candidate_error_ft`` is supplied, candidate zero remains the direct
    read on ``TVT_true`` but is excluded from the operational softmax.  The
    target is then the best *actual PF candidate*.  The direct read is only a
    weak auxiliary: it should be more compatible than that oracle, but cannot
    replace it as the decision target.
    """
    energy = output["energy"].float()
    if energy.ndim != 2 or not 0 <= positive_index < energy.shape[1]:
        raise ValueError("energy must have shape [B,K] and positive_index must be valid")
    if candidate_error_ft is None:
        target = torch.full((energy.shape[0],), positive_index, dtype=torch.long, device=energy.device)
        decision_energy = energy
        decision_target = target
        direct_auxiliary = energy.new_zeros(())
    else:
        if candidate_error_ft.shape != energy.shape or energy.shape[1] < 2:
            raise ValueError("candidate_error_ft must match energy [B,K] with K >= 2")
        decision_energy = energy[:, 1:]
        decision_target = candidate_error_ft[:, 1:].argmin(dim=1)
        oracle_energy = decision_energy.gather(1, decision_target[:, None]).squeeze(1)
        direct_energy = energy[:, positive_index]
        direct_auxiliary = F.relu(float(margin) + direct_energy - oracle_energy).mean()
    listwise = F.cross_entropy(-decision_energy, decision_target)
    positive = decision_energy.gather(1, decision_target[:, None]).squeeze(1)
    negative_mask = torch.ones_like(decision_energy, dtype=torch.bool)
    negative_mask.scatter_(1, decision_target[:, None], False)
    negatives = decision_energy[negative_mask].reshape(energy.shape[0], -1)
    pairwise = F.relu(float(margin) + positive[:, None] - negatives).mean() if negatives.numel() else energy.new_zeros(())
    total = listwise + pairwise + float(direct_auxiliary_weight) * direct_auxiliary
    return total, {
        "loss_listwise": listwise.detach(),
        "loss_pairwise": pairwise.detach(),
        "loss_direct_auxiliary": direct_auxiliary.detach(),
        "positive_energy": positive.detach().mean(),
        "negative_energy": negatives.detach().mean() if negatives.numel() else energy.new_zeros(()),
        "top1": (decision_energy.argmin(dim=1) == decision_target).float().mean().detach(),
    }


__all__ = [
    "StratigraphicObservationEnergy",
    "StratigraphicObservationEnergyConfig",
    "stratigraphic_energy_loss",
]
