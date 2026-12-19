"""HiFormer reader without an explicit similarity-matrix head.

The model keeps the useful part of HiFormer for this problem: contextual
horizontal and Typewell encoders.  It removes the cosine/dot-product alignment
matrix as the training head.  Horizontal tokens read a Typewell memory through
cross-attention, then a compact head predicts a quantized Typewell coordinate.
The attention weights are returned only for audit.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from models.geology_informed_hiformer import CMTEnhancedHiFormer1DBackbone, GIHiFormerConfig


@dataclass
class HiFormerTypewellReaderConfig:
    h_in_channels: int = 2
    t_in_channels: int = 2
    embed_dim: int = 64
    out_dim: int = 64
    heads: int = 4
    dropout: float = 0.05
    attn_dropout: float = 0.05
    drop_path: float = 0.0
    kv_reduction: int = 2
    reader_heads: int = 4
    reader_layers: int = 2
    reader_dropout: float = 0.05
    n_bins: int = 256


class CrossAttentionReaderBlock(nn.Module):
    """Read Typewell memory from horizontal queries."""

    def __init__(self, dim: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.mem_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, query: Tensor, memory: Tensor, need_weights: bool = False) -> tuple[Tensor, Tensor | None]:
        out, weights = self.attn(
            self.q_norm(query),
            self.mem_norm(memory),
            self.mem_norm(memory),
            need_weights=need_weights,
            average_attn_weights=False,
        )
        query = query + self.drop(out)
        query = query + self.ffn(query)
        return query, weights if need_weights else None


class HiFormerTypewellReader(nn.Module):
    """Contextual Typewell reader with compact coordinate output."""

    def __init__(self, cfg: HiFormerTypewellReaderConfig) -> None:
        super().__init__()
        self.cfg = cfg
        hcfg = GIHiFormerConfig(
            in_channels=cfg.h_in_channels,
            embed_dim=cfg.embed_dim,
            out_dim=cfg.out_dim,
            num_heads=cfg.heads,
            dropout=cfg.dropout,
            attn_dropout=cfg.attn_dropout,
            drop_path=cfg.drop_path,
            kv_reduction=cfg.kv_reduction,
        )
        tcfg = GIHiFormerConfig(
            in_channels=cfg.t_in_channels,
            embed_dim=cfg.embed_dim,
            out_dim=cfg.out_dim,
            num_heads=cfg.heads,
            dropout=cfg.dropout,
            attn_dropout=cfg.attn_dropout,
            drop_path=cfg.drop_path,
            kv_reduction=cfg.kv_reduction,
        )
        self.horizontal_encoder = CMTEnhancedHiFormer1DBackbone(hcfg)
        self.typewell_encoder = CMTEnhancedHiFormer1DBackbone(tcfg)
        self.reader = nn.ModuleList(
            [CrossAttentionReaderBlock(cfg.out_dim, cfg.reader_heads, cfg.reader_dropout) for _ in range(cfg.reader_layers)]
        )
        self.coordinate_head = nn.Sequential(
            nn.LayerNorm(cfg.out_dim),
            nn.Linear(cfg.out_dim, cfg.out_dim),
            nn.GELU(),
            nn.Dropout(cfg.reader_dropout),
            nn.Linear(cfg.out_dim, cfg.n_bins),
        )
        self.confidence_head = nn.Sequential(nn.LayerNorm(cfg.out_dim), nn.Linear(cfg.out_dim, 1))

    def forward(
        self,
        horizontal_x: Tensor,
        typewell_x: Tensor,
        horizontal_indices: Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, Tensor]:
        h = self.horizontal_encoder(horizontal_x, output_len=horizontal_x.shape[-1])
        t = self.typewell_encoder(typewell_x, output_len=typewell_x.shape[-1])
        if t.shape[0] == 1 and h.shape[0] != 1:
            t = t.expand(h.shape[0], -1, -1)
        elif t.shape[0] != h.shape[0]:
            raise ValueError(f"Batch mismatch: horizontal batch={h.shape[0]} typewell batch={t.shape[0]}")
        query = h
        attention: Tensor | None = None
        for block in self.reader:
            query, attention = block(query, t, need_weights=return_attention)
        if horizontal_indices is not None:
            gather = horizontal_indices[..., None].expand(-1, -1, query.shape[-1])
            selected = query.gather(1, gather)
            h_selected = h.gather(1, gather)
            if attention is not None:
                attn_gather = horizontal_indices[:, None, :, None].expand(
                    -1,
                    attention.shape[1],
                    -1,
                    attention.shape[-1],
                )
                attention = attention.gather(2, attn_gather)
        else:
            selected = query
            h_selected = h
        logits = self.coordinate_head(selected)
        confidence = self.confidence_head(selected).squeeze(-1)
        out = {
            "bin_logits": logits,
            "confidence_logits": confidence,
            "read_tokens": selected,
            "horizontal_tokens": h_selected,
            "typewell_tokens": t,
        }
        if attention is not None:
            out["cross_attention"] = attention
        return out


def index_to_bin(target_index: Tensor, typewell_length: int, n_bins: int) -> Tensor:
    scale = float(n_bins - 1) / max(typewell_length - 1, 1)
    return (target_index.float() * scale).round().long().clamp(0, n_bins - 1)


def bin_to_index_distribution(bin_prob: Tensor, typewell_length: int) -> Tensor:
    bins = torch.linspace(0, typewell_length - 1, bin_prob.shape[-1], device=bin_prob.device, dtype=bin_prob.dtype)
    return torch.sum(bin_prob * bins, dim=-1)


def bin_argmax_to_index(bin_logits: Tensor, typewell_length: int) -> Tensor:
    bins = bin_logits.argmax(dim=-1).to(bin_logits.dtype)
    return bins * float(typewell_length - 1) / max(bin_logits.shape[-1] - 1, 1)


def attention_expected_index(attention: Tensor) -> Tensor:
    # attention: [B, H, P, Lt]
    weights = attention.mean(dim=1)
    idx = torch.arange(weights.shape[-1], device=weights.device, dtype=weights.dtype)
    return torch.sum(weights * idx[None, None, :], dim=-1)


def attention_argmax_index(attention: Tensor) -> Tensor:
    return attention.mean(dim=1).argmax(dim=-1).to(attention.dtype)


def attention_mass_near(attention: Tensor, target_index: Tensor, radius: int) -> Tensor:
    weights = attention.mean(dim=1)
    idx = torch.arange(weights.shape[-1], device=weights.device)
    mask = (idx[None, None, :] - target_index[..., None]).abs() <= int(radius)
    return (weights * mask.to(weights.dtype)).sum(dim=-1)


def entropy_from_logits(logits: Tensor) -> Tensor:
    prob = F.softmax(logits, dim=-1)
    logp = F.log_softmax(logits, dim=-1)
    return -(prob * logp).sum(dim=-1)
