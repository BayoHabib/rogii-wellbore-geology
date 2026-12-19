"""Neural GR window similarity models."""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F


class GRWindowEncoder(nn.Module):
    """Small Conv1D encoder for one GR window."""

    def __init__(self, hidden: int = 64, emb_dim: int = 64, dropout: float = 0.05):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=7, padding=3),
            nn.GELU(),
            nn.BatchNorm1d(hidden),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.BatchNorm1d(hidden),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden, emb_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Encode windows.

        Parameters
        ----------
        x:
            Tensor with shape [B, L] or [B, C, L].
        """

        original_shape = x.shape
        if x.ndim == 3:
            b, c, l = x.shape
            x = x.reshape(b * c, l)
        elif x.ndim != 2:
            raise ValueError("GRWindowEncoder expects [B,L] or [B,C,L]")

        x = x.float()
        x = x - x.mean(dim=1, keepdim=True)
        x = x / x.std(dim=1, keepdim=True).clamp_min(1e-4)
        z = self.proj(self.net(x[:, None, :]))
        z = F.normalize(z, p=2, dim=-1)

        if len(original_shape) == 3:
            return z.reshape(original_shape[0], original_shape[1], -1)
        return z


class SiameseGRSimilarity(nn.Module):
    """Shared-window encoder with dot-product similarity."""

    def __init__(self, hidden: int = 64, emb_dim: int = 64, temperature: float = 0.07):
        super().__init__()
        self.encoder = GRWindowEncoder(hidden=hidden, emb_dim=emb_dim)
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(float(temperature))))

    def encode(self, windows: Tensor) -> Tensor:
        return self.encoder(windows)

    def score_candidates(self, horizontal_windows: Tensor, typewell_windows: Tensor) -> Tensor:
        """Score [B,L] against [B,C,L], returning [B,C] logits."""

        zh = self.encode(horizontal_windows)
        zv = self.encode(typewell_windows)
        logits = torch.einsum("bd,bcd->bc", zh, zv)
        return logits / self.log_temperature.exp().clamp_min(1e-3)

    def info_nce_loss(self, horizontal_windows: Tensor, candidate_windows: Tensor) -> Tensor:
        """Assume candidate 0 is the positive window for every sample."""

        logits = self.score_candidates(horizontal_windows, candidate_windows)
        target = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, target)

