"""Bipartite spatial GNN over HiFormer-encoded well trajectory points."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class SpatialPointGNNConfig:
    token_dim: int = 64
    query_feature_dim: int = 12
    support_feature_dim: int = 12
    support_state_dim: int = 1
    edge_dim: int = 6
    hidden: int = 128
    layers: int = 3
    dropout: float = 0.05
    output_scale_ft: float = 100.0
    sequence_dilations: tuple[int, ...] = ()
    gr_context_dilations: tuple[int, ...] = ()
    far_md_start_norm: float = 0.8
    far_md_transition_norm: float = 0.2


class SequenceRefinementBlock(nn.Module):
    """Dilated residual refinement along contiguous target points."""

    def __init__(self, hidden: int, dilation: int, dropout: float) -> None:
        super().__init__()
        groups = 8 if hidden % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv1d(hidden, hidden, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(groups, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, 1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.net(x)


class FarFieldGREncoder(nn.Module):
    """Encode target-well GR context before distance-conditioned fusion."""

    def __init__(self, hidden: int, dilations: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(3, hidden, 1), nn.SiLU())
        self.blocks = nn.ModuleList(
            [SequenceRefinementBlock(hidden, dilation, dropout) for dilation in dilations]
        )

    def forward(self, features: Tensor) -> Tensor:
        # GR, GR-validity and relative MD are channels 0, 9 and 1 in h_x.
        sequence = features[:, (0, 9, 1)].transpose(0, 1)[None, ...]
        sequence = self.stem(sequence)
        for block in self.blocks:
            sequence = block(sequence)
        return sequence.squeeze(0).transpose(0, 1)


class SpatialMessageBlock(nn.Module):
    """Update query nodes from fixed neighboring support nodes."""

    def __init__(self, hidden: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(hidden)
        self.support_norm = nn.LayerNorm(hidden)
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.score = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1)
        )
        self.value = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.update = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, 2 * hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, hidden),
        )

    def forward(self, query: Tensor, support: Tensor, edge: Tensor) -> tuple[Tensor, Tensor]:
        # query [Q,H], support/edge [Q,K,*]
        q = self.query_norm(query)
        s = self.support_norm(support)
        e = self.edge_encoder(edge)
        qk = q[:, None, :].expand(-1, support.shape[1], -1)
        logits = self.score(torch.cat([qk, s, e], dim=-1)).squeeze(-1)
        weights = torch.softmax(logits, dim=-1)
        values = self.value(torch.cat([s, e], dim=-1))
        message = torch.sum(weights[..., None] * values, dim=1)
        return query + self.update(torch.cat([query, message], dim=-1)), weights


class HiFormerSpatialPointGNN(nn.Module):
    """Decode delta-S from target tokens and observed inter-well support points."""

    def __init__(self, cfg: SpatialPointGNNConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.query_encoder = nn.Sequential(
            nn.LayerNorm(cfg.token_dim + cfg.query_feature_dim),
            nn.Linear(cfg.token_dim + cfg.query_feature_dim, cfg.hidden),
            nn.SiLU(),
        )
        # Structural state contains observed support S and optional local slopes.
        self.support_encoder = nn.Sequential(
            nn.LayerNorm(cfg.token_dim + cfg.support_feature_dim + cfg.support_state_dim),
            nn.Linear(cfg.token_dim + cfg.support_feature_dim + cfg.support_state_dim, cfg.hidden),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            [SpatialMessageBlock(cfg.hidden, cfg.edge_dim, cfg.dropout) for _ in range(cfg.layers)]
        )
        self.sequence_refiner = nn.ModuleList(
            [SequenceRefinementBlock(cfg.hidden, dilation, cfg.dropout) for dilation in cfg.sequence_dilations]
        )
        self.gr_encoder = None
        self.gr_update = None
        if cfg.gr_context_dilations:
            if cfg.query_feature_dim <= 9:
                raise ValueError("Far-field GR conditioning requires h_x channels 0, 1 and 9")
            self.gr_encoder = FarFieldGREncoder(
                cfg.hidden, cfg.gr_context_dilations, cfg.dropout
            )
            self.gr_update = nn.Sequential(
                nn.LayerNorm(2 * cfg.hidden),
                nn.Linear(2 * cfg.hidden, 2 * cfg.hidden),
                nn.SiLU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(2 * cfg.hidden, cfg.hidden),
            )
        self.surface_head = nn.Sequential(
            nn.LayerNorm(cfg.hidden),
            nn.Linear(cfg.hidden, cfg.hidden),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 1),
        )
        self.sign_head = nn.Sequential(nn.LayerNorm(cfg.hidden), nn.Linear(cfg.hidden, 3))

    def forward(
        self,
        query_token: Tensor,
        query_features: Tensor,
        support_token: Tensor,
        support_features: Tensor,
        support_s_relative: Tensor,
        edge_features: Tensor,
    ) -> dict[str, Tensor]:
        query = self.query_encoder(torch.cat([query_token, query_features], dim=-1))
        support_state = support_s_relative[..., None] if support_s_relative.ndim == 2 else support_s_relative
        support = self.support_encoder(torch.cat([support_token, support_features, support_state], dim=-1))
        weights = None
        for block in self.blocks:
            query, weights = block(query, support, edge_features)
        if self.sequence_refiner:
            sequence = query.transpose(0, 1)[None, ...]
            for block in self.sequence_refiner:
                sequence = block(sequence)
            query = sequence.squeeze(0).transpose(0, 1)
        far_weight = torch.zeros(query.shape[0], device=query.device, dtype=query.dtype)
        far_query = query
        gr_context = None
        if self.gr_encoder is not None and self.gr_update is not None:
            gr_context = self.gr_encoder(query_features)
            gr_update = self.gr_update(torch.cat([query, gr_context], dim=-1))
            transition = max(float(self.cfg.far_md_transition_norm), 1e-4)
            far_weight = torch.sigmoid(
                (query_features[:, 1] - float(self.cfg.far_md_start_norm)) / transition
            )
            far_query = query + gr_update
            query = query + far_weight[:, None] * gr_update
        return {
            "delta_s": self.surface_head(query).squeeze(-1) * float(self.cfg.output_scale_ft),
            "far_delta_s": self.surface_head(far_query).squeeze(-1) * float(self.cfg.output_scale_ft),
            "sign_logits": self.sign_head(query),
            "neighbor_weights": weights,
            "query_state": query,
            "gr_context": gr_context,
            "far_weight": far_weight,
        }
