"""Article-style HiFormer heads for latent stratigraphic support prediction."""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor, nn

from models.geology_informed_hiformer import (
    CMTEnhancedHiFormer1DBackbone,
    GIHiFormerConfig,
)


@dataclass
class StratigraphicSupportConfig:
    in_channels: int
    num_units: int = 7
    num_boundaries: int = 6
    embed_dim: int = 64
    out_dim: int = 64
    num_heads: int = 4
    mlp_expansion: int = 4
    dropout: float = 0.05
    attn_dropout: float = 0.05
    drop_path: float = 0.02
    kv_reduction: int = 4


class StratigraphicSupportHiFormer(nn.Module):
    """Predict coarse stratigraphic units and named boundary positions.

    Boundary class zero means non-boundary. Classes ``1..num_boundaries``
    identify the ordered named surfaces. Keeping this output separate from the
    unit classifier follows the CE + geological-constraint formulation in Xu
    et al. (2025) more closely than merely reweighting unit errors near a top.
    """

    def __init__(self, cfg: StratigraphicSupportConfig) -> None:
        super().__init__()
        self.cfg = cfg
        backbone_cfg = GIHiFormerConfig(
            in_channels=cfg.in_channels,
            embed_dim=cfg.embed_dim,
            num_heads=cfg.num_heads,
            mlp_expansion=cfg.mlp_expansion,
            dropout=cfg.dropout,
            attn_dropout=cfg.attn_dropout,
            drop_path=cfg.drop_path,
            kv_reduction=cfg.kv_reduction,
            out_dim=cfg.out_dim,
        )
        self.backbone = CMTEnhancedHiFormer1DBackbone(backbone_cfg)
        self.unit_head = nn.Sequential(
            nn.LayerNorm(cfg.out_dim),
            nn.Linear(cfg.out_dim, cfg.num_units),
        )
        self.boundary_head = nn.Sequential(
            nn.LayerNorm(cfg.out_dim),
            nn.Linear(cfg.out_dim, cfg.num_boundaries + 1),
        )

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        features = self.backbone(x, output_len=x.shape[-1])
        return {
            "features": features,
            "unit_logits": self.unit_head(features),
            "boundary_logits": self.boundary_head(features),
        }

