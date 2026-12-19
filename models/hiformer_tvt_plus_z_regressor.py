"""HiFormer regressor for the structural coordinate S = TVT + Z.

The Typewell branch is used as GR memory.  Unlike the alignment models, the
output is not constrained to the Typewell TVT grid: horizontal tokens directly
predict the change in S relative to the last known TVT sample.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from models.geology_informed_hiformer import CMTEnhancedHiFormer1DBackbone, GIHiFormerConfig
from models.hiformer_typewell_reader import CrossAttentionReaderBlock


@dataclass
class HiFormerTVTPlusZConfig:
    h_in_channels: int = 12
    t_in_channels: int = 3
    embed_dim: int = 64
    out_dim: int = 64
    heads: int = 4
    dropout: float = 0.05
    attn_dropout: float = 0.05
    drop_path: float = 0.02
    kv_reduction: int = 4
    reader_heads: int = 4
    reader_layers: int = 2
    output_scale_ft: float = 100.0


class HiFormerTVTPlusZRegressor(nn.Module):
    """Predict delta-S while reading a GR Typewell memory."""

    def __init__(self, cfg: HiFormerTVTPlusZConfig) -> None:
        super().__init__()
        self.cfg = cfg
        common = dict(
            embed_dim=cfg.embed_dim,
            out_dim=cfg.out_dim,
            num_heads=cfg.heads,
            dropout=cfg.dropout,
            attn_dropout=cfg.attn_dropout,
            drop_path=cfg.drop_path,
            kv_reduction=cfg.kv_reduction,
        )
        self.horizontal_encoder = CMTEnhancedHiFormer1DBackbone(
            GIHiFormerConfig(in_channels=cfg.h_in_channels, **common)
        )
        self.typewell_encoder = CMTEnhancedHiFormer1DBackbone(
            GIHiFormerConfig(in_channels=cfg.t_in_channels, **common)
        )
        self.reader = nn.ModuleList(
            [CrossAttentionReaderBlock(cfg.out_dim, cfg.reader_heads, cfg.dropout) for _ in range(cfg.reader_layers)]
        )
        self.surface_head = nn.Sequential(
            nn.LayerNorm(cfg.out_dim),
            nn.Linear(cfg.out_dim, 2 * cfg.out_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * cfg.out_dim, 1),
        )
        self.slope_sign_head = nn.Sequential(
            nn.LayerNorm(cfg.out_dim),
            nn.Linear(cfg.out_dim, 3),
        )

    def forward(
        self,
        horizontal_x: Tensor,
        typewell_x: Tensor,
        return_attention: bool = False,
    ) -> dict[str, Tensor]:
        h = self.horizontal_encoder(horizontal_x, output_len=horizontal_x.shape[-1])
        t = self.typewell_encoder(typewell_x, output_len=typewell_x.shape[-1])
        if t.shape[0] == 1 and h.shape[0] > 1:
            t = t.expand(h.shape[0], -1, -1)
        if t.shape[0] != h.shape[0]:
            raise ValueError(f"Batch mismatch: horizontal={h.shape[0]} typewell={t.shape[0]}")

        tokens = h
        attention = None
        for block in self.reader:
            tokens, attention = block(tokens, t, need_weights=return_attention)
        delta_s = self.surface_head(tokens).squeeze(-1) * float(self.cfg.output_scale_ft)
        out = {
            "delta_s": delta_s,
            "slope_sign_logits": self.slope_sign_head(tokens),
            "horizontal_tokens": h,
            "typewell_tokens": t,
            "read_tokens": tokens,
        }
        if attention is not None:
            out["cross_attention"] = attention
        return out

