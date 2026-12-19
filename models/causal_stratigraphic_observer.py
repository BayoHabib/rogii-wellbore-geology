"""Causal learned observation term for sequential Typewell particle filtering.

This module does not propose TVT paths.  The existing particle filter owns the
state transition and diversity.  Given each proposed path's direct Typewell
read, this observer produces a causal local emission energy.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass(frozen=True)
class CausalStratigraphicObserverConfig:
    channels: int = 48
    blocks: int = 4
    dropout: float = 0.05
    return_lags_ft: tuple[int, ...] = (8, 16, 32, 64, 128, 256)
    return_tvt_sigma_ft: float = 3.0


class _CausalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.dilation = int(dilation)
        self.first = nn.Conv1d(channels, channels, 5, dilation=dilation)
        self.second = nn.Conv1d(channels, channels, 5, dilation=dilation)
        self.norm_first = nn.LayerNorm(channels)
        self.norm_second = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _norm(values: Tensor, norm: nn.LayerNorm) -> Tensor:
        return norm(values.transpose(1, 2)).transpose(1, 2)

    def _causal(self, layer: nn.Conv1d, values: Tensor) -> Tensor:
        return layer(F.pad(values, (4 * self.dilation, 0)))

    def forward(self, values: Tensor) -> Tensor:
        residual = values
        values = F.gelu(self._norm(self._causal(self.first, values), self.norm_first))
        values = self.dropout(values)
        values = self._norm(self._causal(self.second, values), self.norm_second)
        return F.gelu(values + residual)


class _CausalEncoder(nn.Module):
    def __init__(self, channels: int, blocks: int, dropout: float) -> None:
        super().__init__()
        self.stem = nn.Conv1d(1, channels, 5)
        self.blocks = nn.ModuleList(
            _CausalBlock(channels, 2**index, dropout) for index in range(blocks)
        )
        self.output = nn.Conv1d(channels, channels, 1)

    def forward(self, signal: Tensor) -> Tensor:
        values = F.gelu(self.stem(F.pad(signal, (4, 0))))
        for block in self.blocks:
            values = block(values)
        return self.output(values)


class CausalStratigraphicObserver(nn.Module):
    """Causal emission energy with explicit sparse GR-return evidence.

    ``candidate_tvt`` is used only to gate a comparison to *past* GR windows:
    a return is evidence only if a candidate says the current and prior TVT are
    the same. It is not passed to the learned encoder or head.
    """

    def __init__(self, config: CausalStratigraphicObserverConfig | None = None) -> None:
        super().__init__()
        self.config = config or CausalStratigraphicObserverConfig()
        channels = self.config.channels
        self.horizontal_encoder = _CausalEncoder(channels, self.config.blocks, self.config.dropout)
        self.typewell_encoder = _CausalEncoder(channels, self.config.blocks, self.config.dropout)
        self.head = nn.Sequential(
            nn.Conv1d(4 * channels, channels, 1),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Conv1d(channels, 1, 1),
        )
        self.return_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, horizontal: Tensor, candidate_reads: Tensor, candidate_tvt: Tensor) -> dict[str, Tensor]:
        if horizontal.ndim == 2:
            horizontal = horizontal[:, None]
        if horizontal.ndim != 3 or horizontal.shape[1] != 1:
            raise ValueError("horizontal must have shape [B,N] or [B,1,N]")
        if candidate_reads.ndim != 3 or candidate_tvt.shape != candidate_reads.shape:
            raise ValueError("candidate_reads and candidate_tvt must both have shape [B,K,N]")
        batch, candidates, length = candidate_reads.shape
        if horizontal.shape[0] != batch or horizontal.shape[-1] != length:
            raise ValueError("horizontal and candidates must align in B and N")
        h = self.horizontal_encoder(horizontal)
        t = self.typewell_encoder(candidate_reads.reshape(batch * candidates, 1, length))
        t = t.reshape(batch, candidates, -1, length)
        h_expanded = h[:, None].expand(-1, candidates, -1, -1)
        pair = torch.cat([h_expanded, t, (h_expanded - t).abs(), h_expanded * t], dim=2)
        learned_energy = F.softplus(self.head(pair.reshape(batch * candidates, -1, length))).reshape(batch, candidates, length)

        # Sparse causal return memory. Every term compares time i only with
        # i-lag; there is no access to future GR samples.
        normalized_h = F.normalize(h, dim=1)
        evidence_by_lag: list[Tensor] = []
        for lag in self.config.return_lags_ft:
            if lag >= length:
                continue
            gr_similarity = (normalized_h[:, :, lag:] * normalized_h[:, :, :-lag]).sum(dim=1)
            tvt_gap = (candidate_tvt[:, :, lag:] - candidate_tvt[:, :, :-lag]).abs()
            compatible = torch.exp(-0.5 * (tvt_gap / self.config.return_tvt_sigma_ft).square())
            evidence = gr_similarity[:, None] * compatible
            evidence_by_lag.append(F.pad(evidence, (lag, 0)))
        return_evidence = (
            torch.stack(evidence_by_lag, dim=0).amax(dim=0)
            if evidence_by_lag
            else torch.zeros(batch, candidates, length, device=h.device, dtype=h.dtype)
        )
        scale = F.softplus(self.return_scale)
        local_energy = learned_energy - scale * return_evidence
        return {
            "local_energy": local_energy,
            "learned_energy": learned_energy,
            "return_evidence": return_evidence,
            "horizontal_embedding": h,
            "typewell_embedding": t,
        }


__all__ = ["CausalStratigraphicObserver", "CausalStratigraphicObserverConfig"]
