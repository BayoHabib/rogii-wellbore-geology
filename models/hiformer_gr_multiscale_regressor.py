"""GR-specialized TVT+Z regressor with a shared multi-scale log encoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from models.hiformer_typewell_reader import CrossAttentionReaderBlock


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        groups = min(8, channels)
        while channels % groups:
            groups -= 1
        padding = 2 * dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=padding, dilation=dilation),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, 5, padding=padding, dilation=dilation),
            nn.GroupNorm(groups, channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return F.gelu(x + self.net(x))


class SharedTCNEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int,
                 dilations: tuple[int, ...], dropout: float) -> None:
        super().__init__()
        self.stem = nn.Conv1d(in_channels, hidden_channels, 7, padding=3)
        self.blocks = nn.ModuleList(
            [ResidualDilatedBlock(hidden_channels, dilation, dropout) for dilation in dilations]
        )
        self.projection = nn.Conv1d(hidden_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = F.gelu(self.stem(x))
        for block in self.blocks:
            x = block(x)
        return self.projection(x)


@dataclass
class HiFormerGRMultiScaleConfig:
    gr_channels: int = 14
    geometry_channels: int = 11
    hidden: int = 96
    gr_hidden: int = 64
    out_dim: int = 96
    reader_heads: int = 4
    reader_layers: int = 2
    dropout: float = 0.05
    gr_dilations: tuple[int, ...] = (1, 2, 4, 8, 16)
    geometry_dilations: tuple[int, ...] = (1, 2, 4, 8)
    match_dim: int = 48
    output_scale_ft: float = 100.0
    use_type_axis: bool = True


class HiFormerGRMultiScaleRegressor(nn.Module):
    """Predict delta-S from morphology-comparable horizontal/typewell GR tokens."""

    def __init__(self, cfg: HiFormerGRMultiScaleConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.shared_gr_encoder = SharedTCNEncoder(
            in_channels=cfg.gr_channels,
            hidden_channels=cfg.gr_hidden,
            out_channels=cfg.gr_hidden,
            dilations=cfg.gr_dilations,
            dropout=cfg.dropout,
        )
        self.horizontal_gr_adapter = nn.Conv1d(cfg.gr_hidden, cfg.hidden, 1)
        self.typewell_gr_adapter = nn.Conv1d(cfg.gr_hidden, cfg.hidden, 1)
        self.geometry_encoder = SharedTCNEncoder(
            in_channels=cfg.geometry_channels,
            hidden_channels=cfg.hidden,
            out_channels=cfg.hidden,
            dilations=cfg.geometry_dilations,
            dropout=cfg.dropout,
        )
        self.horizontal_fusion = nn.Sequential(
            nn.LayerNorm(2 * cfg.hidden),
            nn.Linear(2 * cfg.hidden, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.type_axis_encoder = nn.Sequential(
            nn.Linear(1, cfg.hidden), nn.GELU(), nn.Linear(cfg.hidden, cfg.hidden)
        )
        self.reader = nn.ModuleList(
            [CrossAttentionReaderBlock(cfg.hidden, cfg.reader_heads, cfg.dropout)
             for _ in range(cfg.reader_layers)]
        )
        self.output_projection = nn.Sequential(
            nn.LayerNorm(cfg.hidden), nn.Linear(cfg.hidden, cfg.out_dim), nn.GELU()
        )
        self.surface_head = nn.Sequential(
            nn.LayerNorm(cfg.out_dim),
            nn.Linear(cfg.out_dim, 2 * cfg.out_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * cfg.out_dim, 1),
        )
        self.slope_sign_head = nn.Sequential(nn.LayerNorm(cfg.out_dim), nn.Linear(cfg.out_dim, 3))
        self.horizontal_match = nn.Linear(cfg.gr_hidden, cfg.match_dim, bias=False)
        self.typewell_match = nn.Linear(cfg.gr_hidden, cfg.match_dim, bias=False)
        self.log_match_temperature = nn.Parameter(torch.tensor(0.15).log())
        self.gr_reconstruction_head = nn.Sequential(
            nn.LayerNorm(cfg.gr_hidden),
            nn.Linear(cfg.gr_hidden, cfg.gr_hidden),
            nn.GELU(),
            nn.Linear(cfg.gr_hidden, 1),
        )

    def forward(
        self,
        horizontal_x: Tensor,
        typewell_x: Tensor,
        return_attention: bool = False,
    ) -> dict[str, Tensor]:
        expected_h = self.cfg.gr_channels + self.cfg.geometry_channels
        expected_t = self.cfg.gr_channels + 1
        if horizontal_x.shape[1] != expected_h or typewell_x.shape[1] != expected_t:
            raise ValueError(
                f"Expected horizontal/typewell channels {expected_h}/{expected_t}, got "
                f"{horizontal_x.shape[1]}/{typewell_x.shape[1]}"
            )
        horizontal_gr = horizontal_x[:, :self.cfg.gr_channels]
        geometry = horizontal_x[:, self.cfg.gr_channels:]
        typewell_gr = typewell_x[:, :self.cfg.gr_channels]
        type_axis = typewell_x[:, self.cfg.gr_channels:].transpose(1, 2)

        shared_h = self.shared_gr_encoder(horizontal_gr)
        shared_t = self.shared_gr_encoder(typewell_gr)
        h_gr = self.horizontal_gr_adapter(shared_h).transpose(1, 2)
        t_gr = self.typewell_gr_adapter(shared_t).transpose(1, 2)
        h_geometry = self.geometry_encoder(geometry).transpose(1, 2)
        horizontal = self.horizontal_fusion(torch.cat([h_gr, h_geometry], dim=-1))
        typewell = t_gr
        if self.cfg.use_type_axis:
            typewell = typewell + self.type_axis_encoder(type_axis)

        tokens = horizontal
        attention = None
        for block in self.reader:
            tokens, attention = block(tokens, typewell, need_weights=return_attention)
        tokens = self.output_projection(tokens)

        h_match = F.normalize(self.horizontal_match(shared_h.transpose(1, 2)), dim=-1, eps=1e-6)
        t_match = F.normalize(self.typewell_match(shared_t.transpose(1, 2)), dim=-1, eps=1e-6)
        temperature = self.log_match_temperature.exp().clamp(0.03, 1.0)
        match_logits = torch.einsum("bld,bmd->blm", h_match, t_match) / temperature
        delta_s = self.surface_head(tokens).squeeze(-1) * float(self.cfg.output_scale_ft)
        out = {
            "delta_s": delta_s,
            "slope_sign_logits": self.slope_sign_head(tokens),
            # Preserve the shared horizontal GR representation explicitly for downstream models.
            "read_tokens": torch.cat([tokens, shared_h.transpose(1, 2)], dim=-1),
            "surface_tokens": tokens,
            "horizontal_gr_tokens": shared_h.transpose(1, 2),
            "typewell_gr_tokens": shared_t.transpose(1, 2),
            "match_logits": match_logits,
            "gr_reconstruction": self.gr_reconstruction_head(shared_h.transpose(1, 2)).squeeze(-1),
        }
        if attention is not None:
            out["cross_attention"] = attention
        return out

    def reconstruct_horizontal_gr(self, masked_horizontal_gr: Tensor) -> Tensor:
        shared = self.shared_gr_encoder(masked_horizontal_gr).transpose(1, 2)
        return self.gr_reconstruction_head(shared).squeeze(-1)
