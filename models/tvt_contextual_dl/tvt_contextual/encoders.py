from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .data import WellBatch, filled_visible_tvt


class ResidualDilatedBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        dilation: int,
        kernel_size: int = 5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        groups = max(1, min(8, channels))
        while channels % groups != 0:
            groups -= 1

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            padding=padding,
            dilation=dilation,
        )
        self.norm2 = nn.GroupNorm(groups, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        x = self.conv1(x)
        x = F.gelu(self.norm1(x))
        x = self.dropout(x)
        x = self.conv2(x)
        x = self.norm2(x)
        return F.gelu(x + residual)


class SharedTCNEncoder(nn.Module):
    """Encodeur multi-échelle partagé par GR_h et GR_type."""

    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 32,
        out_channels: int = 32,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.stem = nn.Conv1d(in_channels, hidden_channels, kernel_size=7, padding=3)
        self.blocks = nn.ModuleList(
            [
                ResidualDilatedBlock(
                    hidden_channels,
                    dilation=d,
                    kernel_size=5,
                    dropout=dropout,
                )
                for d in dilations
            ]
        )
        self.projection = nn.Conv1d(hidden_channels, out_channels, kernel_size=1)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise ValueError("L'entrée doit avoir la forme [B,C,L].")
        x = F.gelu(self.stem(x))
        for block in self.blocks:
            x = block(x)
        return self.projection(x)


class AnchorContextEncoder(nn.Module):
    """Encode le préfixe [GR_h, TVT_visible, mask] sans voir le futur."""

    def __init__(
        self,
        context_dim: int = 32,
        hidden_channels: int = 32,
    ) -> None:
        super().__init__()
        self.encoder = SharedTCNEncoder(
            in_channels=3,
            hidden_channels=hidden_channels,
            out_channels=context_dim,
            dilations=(1, 2, 4),
        )
        self.last_projection = nn.Linear(context_dim, context_dim)
        self.pool_projection = nn.Linear(context_dim, context_dim)

    def forward(self, batch: WellBatch) -> Tensor:
        mask = batch.observed_mask.to(batch.gr_h.dtype)
        tvt = filled_visible_tvt(batch, fill_value=0.0)

        # Le GR futur est volontairement exclu de cet encodeur:
        # l'ancre décrit uniquement le contexte déjà indexé en TVT.
        prefix_gr = batch.gr_h * mask
        features = torch.stack([prefix_gr, tvt, mask], dim=1)
        encoded = self.encoder(features)

        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (encoded * mask[:, None, :]).sum(dim=2) / denom

        anchors = batch.anchor_indices()
        gather_index = anchors[:, None, None].expand(-1, encoded.shape[1], 1)
        last = encoded.gather(2, gather_index).squeeze(2)

        return torch.tanh(
            self.pool_projection(pooled)
            + self.last_projection(last)
        )


class FiLMAdapter(nn.Module):
    """Adaptation du typewell conditionnée par le contexte d'ancre."""

    def __init__(self, feature_dim: int, context_dim: int) -> None:
        super().__init__()
        self.to_gamma_beta = nn.Linear(context_dim, 2 * feature_dim)
        nn.init.zeros_(self.to_gamma_beta.weight)
        nn.init.zeros_(self.to_gamma_beta.bias)

    def forward(self, type_features: Tensor, context: Tensor) -> Tensor:
        if type_features.ndim != 3:
            raise ValueError("type_features doit être [B,D,M].")
        gamma_beta = self.to_gamma_beta(context)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        gamma = 1.0 + gamma[:, :, None]
        beta = beta[:, :, None]
        return gamma * type_features + beta
