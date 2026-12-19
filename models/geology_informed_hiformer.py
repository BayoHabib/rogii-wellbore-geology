"""
Geology-Informed HiFormer modules for GR-Typewell alignment.

This file implements a 1D adaptation of the main architectural blocks described in:
Xu et al. (2025), "Stratigraphic Correlation of Well Logs Using Geology-Informed
Deep Learning Networks", Processes 13(5):1288.

Article blocks preserved in 1D form:
  - CMTSTEM: Conv stem with stride-2 downsampling + two stride-1 convolutions.
  - CMTBLOCK: Depth-wise local convolution + lightweight MHSA + cross-attention
    fusion + IRFFN.
  - CONVUP: convolutional upsampling decoder with GroupNorm/ReLU and interpolation.
  - CE + Geological Constraint loss for stratigraphic segmentation.

Extension for our problem:
  - Dual 1D encoders for horizontal GR(MD) and typewell GR(TVT).
  - Cross-attention alignment matrix A_{MD,TVT}.
  - Gaussian alignment loss and stratigraphic path regularizers.

The article is a stratigraphic classification/segmentation model. The alignment head
below is the minimal extension needed to make alignment the first-class output.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# Utility layers
# -----------------------------------------------------------------------------


def _valid_num_groups(channels: int, requested: int = 8) -> int:
    """Return a GroupNorm group count that divides channels."""
    requested = min(requested, channels)
    for g in range(requested, 0, -1):
        if channels % g == 0:
            return g
    return 1


class DropPath(nn.Module):
    """Stochastic depth. Identity when drop_prob=0 or eval mode."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class ConvBNGELU1d(nn.Module):
    """Conv1d + BatchNorm1d + GELU, matching the article stem convention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class ConvGNReLU1d(nn.Module):
    """Conv1d + GroupNorm + ReLU, matching the article CONVUP convention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        groups: int = 8,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.GroupNorm(_valid_num_groups(out_channels, groups), out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


# -----------------------------------------------------------------------------
# Article block 1: CMTSTEM, 1D adaptation
# -----------------------------------------------------------------------------

class CMTStem1D(nn.Module):
    """
    1D CMTSTEM.

    Article description:
      - front layer;
      - 3x3 convolution with stride 2 for initial feature extraction/downsampling;
      - two consecutive 3x3 stride-1 convolution layers;
      - GELU + BN integrated.

    1D adaptation:
      - 3x3 -> Conv1d kernel_size=3.
      - spatial resolution -> sequence length.
    """

    def __init__(self, in_channels: int, embed_dim: int) -> None:
        super().__init__()
        mid = max(embed_dim // 2, 8)
        self.conv1 = ConvBNGELU1d(in_channels, mid, kernel_size=3, stride=2)
        self.conv2 = ConvBNGELU1d(mid, mid, kernel_size=3, stride=1)
        self.conv3 = ConvBNGELU1d(mid, embed_dim, kernel_size=3, stride=1)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, C_in, L]
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x  # [B, embed_dim, ceil(L/2)]


# -----------------------------------------------------------------------------
# Article block 2a: Lightweight MHSA, 1D adaptation
# -----------------------------------------------------------------------------

class LightweightMHSA1D(nn.Module):
    """
    Lightweight Multi-Head Self-Attention over a 1D sequence.

    To keep memory controlled for long logs, keys/values can be length-reduced by
    average pooling. This plays the same role as lightweight attention in CMT-like
    designs: preserve global context at lower cost.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        kv_reduction: int = 1,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.kv_reduction = int(kv_reduction)

        self.q = nn.Linear(dim, dim, bias=True)
        self.kv = nn.Linear(dim, 2 * dim, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _reduce_kv(self, x: Tensor) -> Tensor:
        # x: [B, L, C]
        if self.kv_reduction <= 1 or x.shape[1] < self.kv_reduction:
            return x
        y = x.transpose(1, 2)  # [B, C, L]
        y = F.avg_pool1d(y, kernel_size=self.kv_reduction, stride=self.kv_reduction)
        return y.transpose(1, 2)  # [B, Lr, C]

    def forward(self, x: Tensor, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        # x: [B, L, C]
        b, l, c = x.shape
        q = self.q(x).reshape(b, l, self.num_heads, self.head_dim).transpose(1, 2)

        kv_input = self._reduce_kv(x)
        kv = self.kv(kv_input).reshape(b, kv_input.shape[1], 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # [B, H, Lr, D]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        # For simplicity, masks are not downsampled here. For padded batches, prefer fixed length crops.
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(b, l, c)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


# -----------------------------------------------------------------------------
# Article block 2b: Cross Attention fusion, 1D adaptation
# -----------------------------------------------------------------------------

class CrossAttention1D(nn.Module):
    """
    Cross-attention fusion module.

    Article role:
      - fuse smallest/largest feature levels;
      - use weighted embeddings as query and raw feature map as value;
      - correct CNN-local vs Transformer-global inconsistency near boundaries.

    1D usage here:
      - query_seq: contextual sequence [B, Lq, C]
      - context_seq: raw/local sequence [B, Lk, C]
    """

    def __init__(self, dim: int, num_heads: int = 4, attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(
        self,
        query_seq: Tensor,
        context_seq: Tensor,
        context_mask: Optional[Tensor] = None,
        return_attention: bool = False,
    ) -> Tensor | Tuple[Tensor, Tensor]:
        b, lq, c = query_seq.shape
        lk = context_seq.shape[1]
        q = self.q(query_seq).reshape(b, lq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(context_seq).reshape(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(context_seq).reshape(b, lk, self.num_heads, self.head_dim).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        if context_mask is not None:
            # context_mask: [B, Lk], True for valid positions.
            attn = attn.masked_fill(~context_mask[:, None, None, :], torch.finfo(attn.dtype).min)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(b, lq, c)
        out = self.proj(out)
        out = self.proj_drop(out)
        if return_attention:
            return out, attn.mean(dim=1)
        return out


# -----------------------------------------------------------------------------
# Article block 2c: IRFFN, 1D adaptation
# -----------------------------------------------------------------------------

class IRFFN1D(nn.Module):
    """
    Inverted Residual Feed-Forward Network.

    CMT-like block: pointwise expansion -> depthwise convolution -> activation ->
    pointwise projection. This injects local convolutional inductive bias into the
    Transformer-style feed-forward stage.
    """

    def __init__(self, dim: int, expansion: int = 4, drop: float = 0.0) -> None:
        super().__init__()
        hidden = dim * expansion
        self.pw1 = nn.Conv1d(dim, hidden, kernel_size=1, bias=False)
        self.dw = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1, groups=hidden, bias=False)
        self.bn = nn.BatchNorm1d(hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(drop)
        self.pw2 = nn.Conv1d(hidden, dim, kernel_size=1, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, C, L]
        x = self.pw1(x)
        x = self.dw(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.pw2(x)
        return x


# -----------------------------------------------------------------------------
# Article block 2: CMTBLOCK, 1D adaptation
# -----------------------------------------------------------------------------

class CMTBlock1D(nn.Module):
    """
    1D CMTBLOCK.

    Preserved components:
      1. 3x3 depth-wise convolution for local fine-grained features.
      2. Lightweight MHSA for global dependency modeling.
      3. Cross-attention fusion between contextual and raw/local representations.
      4. IRFFN to reformulate the feature map into the required output size.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_expansion: int = 4,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        kv_reduction: int = 1,
    ) -> None:
        super().__init__()
        self.local_dw = ConvBNGELU1d(dim, dim, kernel_size=3, stride=1, groups=dim)
        self.norm_attn = nn.LayerNorm(dim)
        self.lmhsa = LightweightMHSA1D(dim, num_heads, attn_drop, drop, kv_reduction=kv_reduction)
        self.norm_cross_q = nn.LayerNorm(dim)
        self.norm_cross_ctx = nn.LayerNorm(dim)
        self.cross = CrossAttention1D(dim, num_heads, attn_drop, drop)
        self.norm_ffn = nn.BatchNorm1d(dim)
        self.irffn = IRFFN1D(dim, expansion=mlp_expansion, drop=drop)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        # x: [B, C, L]
        raw = x
        local = self.local_dw(x)
        tokens = local.transpose(1, 2)  # [B, L, C]

        # LMHSA residual in token space.
        tokens = tokens + self.drop_path(self.lmhsa(self.norm_attn(tokens)))

        # Cross-attention: contextual tokens query the raw/local feature map.
        raw_tokens = raw.transpose(1, 2)
        cross_out = self.cross(self.norm_cross_q(tokens), self.norm_cross_ctx(raw_tokens))
        tokens = tokens + self.drop_path(cross_out)

        x = tokens.transpose(1, 2)
        x = raw + self.drop_path(x - raw)  # stable residual fusion
        x = x + self.drop_path(self.irffn(self.norm_ffn(x)))
        return x


# -----------------------------------------------------------------------------
# Article block 3: CONVUP, 1D adaptation
# -----------------------------------------------------------------------------

class ConvUp1D(nn.Module):
    """
    1D CONVUP decoder.

    Article role:
      - reduce channels through convolution;
      - use GroupNorm and ReLU;
      - upsample via interpolation;
      - fuse deep semantic features with shallow detailed features.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.reduce = ConvGNReLU1d(in_channels, out_channels, kernel_size=3)
        fusion_in = out_channels + skip_channels if skip_channels > 0 else out_channels
        self.fuse = nn.Sequential(
            ConvGNReLU1d(fusion_in, out_channels, kernel_size=3),
            ConvGNReLU1d(out_channels, out_channels, kernel_size=3),
        )

    def forward(self, x: Tensor, skip: Optional[Tensor] = None, target_len: Optional[int] = None) -> Tensor:
        x = self.reduce(x)
        if skip is not None:
            target_len = skip.shape[-1]
        if target_len is not None and x.shape[-1] != target_len:
            x = F.interpolate(x, size=target_len, mode="linear", align_corners=False)
        else:
            x = F.interpolate(x, scale_factor=2, mode="linear", align_corners=False)
        if skip is not None:
            if skip.shape[-1] != x.shape[-1]:
                skip = F.interpolate(skip, size=x.shape[-1], mode="linear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


# -----------------------------------------------------------------------------
# CMT-enhanced HiFormer encoder-decoder for 1D well logs
# -----------------------------------------------------------------------------

@dataclass
class GIHiFormerConfig:
    in_channels: int = 1
    embed_dim: int = 64
    num_heads: int = 4
    mlp_expansion: int = 4
    dropout: float = 0.0
    attn_dropout: float = 0.0
    drop_path: float = 0.0
    kv_reduction: int = 2
    out_dim: int = 64


class CMTEnhancedHiFormer1DBackbone(nn.Module):
    """
    Article-style feature extractor + decoder in 1D.

    Structure aligned with article text:
      Feature extractor: CMTSTEM -> CMTBLOCK1 -> Pool -> CMTBLOCK2 -> Pool
      Decoder: CONVUP2 -> CONVUP1 -> final projection to original length.

    Returns per-position embeddings [B, L, out_dim], suitable for segmentation or alignment.
    """

    def __init__(self, cfg: GIHiFormerConfig) -> None:
        super().__init__()
        c = cfg.embed_dim
        self.stem = CMTStem1D(cfg.in_channels, c)
        self.block1 = CMTBlock1D(
            c, cfg.num_heads, cfg.mlp_expansion, cfg.dropout, cfg.attn_dropout,
            cfg.drop_path, kv_reduction=cfg.kv_reduction,
        )
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        self.block2 = CMTBlock1D(
            c, cfg.num_heads, cfg.mlp_expansion, cfg.dropout, cfg.attn_dropout,
            cfg.drop_path, kv_reduction=cfg.kv_reduction,
        )
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        self.up2 = ConvUp1D(c, skip_channels=c, out_channels=c)
        self.up1 = ConvUp1D(c, skip_channels=c, out_channels=c)
        self.out_proj = nn.Conv1d(c, cfg.out_dim, kernel_size=1)

    def forward(self, x: Tensor, output_len: Optional[int] = None) -> Tensor:
        # x: [B, C, L]
        if output_len is None:
            output_len = x.shape[-1]
        s0 = self.stem(x)         # [B, C, L/2]
        b1 = self.block1(s0)      # [B, C, L/2]
        p1 = self.pool1(b1)       # [B, C, L/4]
        b2 = self.block2(p1)      # [B, C, L/4]
        p2 = self.pool2(b2)       # [B, C, L/8]

        y = self.up2(p2, skip=b2) # [B, C, L/4]
        y = self.up1(y, skip=b1)  # [B, C, L/2]
        if y.shape[-1] != output_len:
            y = F.interpolate(y, size=output_len, mode="linear", align_corners=False)
        y = self.out_proj(y)
        return y.transpose(1, 2).contiguous()  # [B, L, out_dim]


class CMTEnhancedHiFormer1DSegmenter(nn.Module):
    """Original article task: stratigraphic segmentation/classification of well logs."""

    def __init__(self, cfg: GIHiFormerConfig, num_classes: int) -> None:
        super().__init__()
        self.backbone = CMTEnhancedHiFormer1DBackbone(cfg)
        self.head = nn.Linear(cfg.out_dim, num_classes)

    def forward(self, x: Tensor) -> Tensor:
        feats = self.backbone(x, output_len=x.shape[-1])
        return self.head(feats)  # [B, L, K]


# -----------------------------------------------------------------------------
# Alignment extension: GR horizontal <-> GR typewell
# -----------------------------------------------------------------------------

class GIHiFormerGRTypewellAligner(nn.Module):
    """
    Dual-encoder CMT-enhanced HiFormer aligner.

    Inputs:
      horizontal_x: [B, C_h, L_md], e.g. [GR_h, normalized_MD]
      typewell_x:   [B, C_t, L_tvt], e.g. [GR_t, normalized_TVT]
      tvt_values:   [B, L_tvt] or [L_tvt], physical TVT grid used for expectation.

    Outputs:
      scores: [B, L_md, L_tvt]
      align_prob: row-stochastic A_{MD,TVT}
      tvt_hat: [B, L_md], expectation under A.
    """

    def __init__(
        self,
        horizontal_cfg: GIHiFormerConfig,
        typewell_cfg: GIHiFormerConfig,
        align_dim: int = 64,
        temperature: float = 1.0,
        n_seg_classes: int = 0,
        n_direction_classes: int = 0,
        trajectory_bias_correction: bool = False,
        trajectory_bias_max_ft: float = 0.0,
    ) -> None:
        super().__init__()
        self.horizontal_encoder = CMTEnhancedHiFormer1DBackbone(horizontal_cfg)
        self.typewell_encoder = CMTEnhancedHiFormer1DBackbone(typewell_cfg)
        self.q_proj = nn.Sequential(nn.LayerNorm(horizontal_cfg.out_dim), nn.Linear(horizontal_cfg.out_dim, align_dim))
        self.k_proj = nn.Sequential(nn.LayerNorm(typewell_cfg.out_dim), nn.Linear(typewell_cfg.out_dim, align_dim))
        self.temperature = float(temperature)
        self.align_dim = int(align_dim)
        self.seg_head = (
            nn.Sequential(nn.LayerNorm(horizontal_cfg.out_dim), nn.Linear(horizontal_cfg.out_dim, n_seg_classes))
            if int(n_seg_classes) > 0
            else None
        )
        self.direction_head = (
            nn.Sequential(
                nn.LayerNorm(horizontal_cfg.out_dim),
                nn.Linear(horizontal_cfg.out_dim, horizontal_cfg.out_dim),
                nn.GELU(),
                nn.Dropout(horizontal_cfg.dropout),
                nn.Linear(horizontal_cfg.out_dim, n_direction_classes),
            )
            if int(n_direction_classes) > 0
            else None
        )
        self.trajectory_bias_correction = bool(trajectory_bias_correction)
        self.trajectory_bias_max_ft = float(trajectory_bias_max_ft)
        self.trajectory_bias_head = None
        if self.trajectory_bias_correction:
            self.trajectory_bias_head = nn.Sequential(
                nn.LayerNorm(horizontal_cfg.out_dim),
                nn.Linear(horizontal_cfg.out_dim, horizontal_cfg.out_dim),
                nn.GELU(),
                nn.Linear(horizontal_cfg.out_dim, 1),
            )
            final = self.trajectory_bias_head[-1]
            if isinstance(final, nn.Linear):
                nn.init.zeros_(final.weight)
                nn.init.zeros_(final.bias)

    @staticmethod
    def _shift_scores_by_tvt_bias(scores: Tensor, tvt_values: Tensor, bias_ft: Tensor) -> Tensor:
        """Shift score rows along the typewell TVT axis by a physical bias.

        The corrected score at candidate TVT tau_j reads the raw score at
        tau_j + bias_i. This removes a trajectory-predicted nuisance translation
        from the MD x TVT matrix while preserving the same output grid.
        """
        if tvt_values.ndim == 1:
            tvt_values = tvt_values[None, :].expand(scores.shape[0], -1)
        b, lh, lt = scores.shape
        if lt < 2:
            return scores
        tvt_min = tvt_values[:, :1]
        tvt_max = tvt_values[:, -1:]
        span = (tvt_max - tvt_min).abs().clamp_min(1e-6)
        query = tvt_values[:, None, :] + bias_ft[:, :, None]
        x = 2.0 * (query - tvt_min[:, None, :]) / span[:, None, :] - 1.0
        y = torch.linspace(-1.0, 1.0, lh, device=scores.device, dtype=scores.dtype)
        y = y[None, :, None].expand(b, lh, lt)
        grid = torch.stack([x, y], dim=-1)
        sampled = F.grid_sample(
            scores[:, None, :, :],
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled[:, 0, :, :]

    def forward(
        self,
        horizontal_x: Tensor,
        typewell_x: Tensor,
        tvt_values: Tensor,
        typewell_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        h = self.horizontal_encoder(horizontal_x, output_len=horizontal_x.shape[-1])  # [B,Lh,Dh]
        t = self.typewell_encoder(typewell_x, output_len=typewell_x.shape[-1])        # [B,Lt,Dt]
        q = F.normalize(self.q_proj(h), dim=-1)
        k = F.normalize(self.k_proj(t), dim=-1)
        raw_scores = torch.matmul(q, k.transpose(1, 2)) / max(self.temperature, 1e-6)
        scores = raw_scores
        trajectory_bias_ft = None
        if self.trajectory_bias_head is not None:
            bias_raw = self.trajectory_bias_head(h).squeeze(-1)
            max_ft = max(abs(self.trajectory_bias_max_ft), 1e-6)
            trajectory_bias_ft = max_ft * torch.tanh(bias_raw)
            scores = self._shift_scores_by_tvt_bias(raw_scores, tvt_values, trajectory_bias_ft)
        if typewell_mask is not None:
            scores = scores.masked_fill(~typewell_mask[:, None, :], torch.finfo(scores.dtype).min)
        align_prob = F.softmax(scores, dim=-1)
        if tvt_values.ndim == 1:
            tvt_values = tvt_values[None, :].expand(horizontal_x.shape[0], -1)
        tvt_hat = torch.sum(align_prob * tvt_values[:, None, :], dim=-1)
        out = {"scores": scores, "raw_scores": raw_scores, "align_prob": align_prob, "tvt_hat": tvt_hat, "h_feats": h, "t_feats": t}
        if trajectory_bias_ft is not None:
            out["trajectory_bias_ft"] = trajectory_bias_ft
        if self.seg_head is not None:
            out["seg_logits"] = self.seg_head(h)
        if self.direction_head is not None:
            out["direction_logits"] = self.direction_head(h)
        return out


# -----------------------------------------------------------------------------
# Losses: article CE+GC and alignment-specific losses
# -----------------------------------------------------------------------------

class GeologyConstraintSegmentationLoss(nn.Module):
    """
    Article-style mixed loss: alpha * CE + beta * GC.

    The paper defines CE for stratigraphic classes and a geological constraint centered
    on stratigraphic boundaries. Because the printed formula does not fully specify an
    implementation detail for extracting boundary probabilities, this module implements
    the standard faithful interpretation: CE everywhere plus extra CE weight on boundary
    neighborhoods where class transitions occur.

    labels: [B, L] class ids; ignore_index allowed.
    logits: [B, L, K]
    """

    def __init__(self, alpha_ce: float = 0.8, beta_gc: float = 0.2, boundary_radius: int = 1, ignore_index: int = -100) -> None:
        super().__init__()
        self.alpha_ce = float(alpha_ce)
        self.beta_gc = float(beta_gc)
        self.boundary_radius = int(boundary_radius)
        self.ignore_index = int(ignore_index)

    @staticmethod
    def boundary_mask_from_labels(labels: Tensor, ignore_index: int = -100, radius: int = 1) -> Tensor:
        valid = labels.ne(ignore_index)
        left = labels[:, 1:]
        right = labels[:, :-1]
        trans = left.ne(right) & valid[:, 1:] & valid[:, :-1]
        mask = torch.zeros_like(labels, dtype=torch.bool)
        mask[:, 1:] |= trans
        mask[:, :-1] |= trans
        if radius > 1:
            x = mask.float().unsqueeze(1)
            x = F.max_pool1d(x, kernel_size=2 * radius + 1, stride=1, padding=radius)
            mask = x.squeeze(1).bool()
        return mask & valid

    def forward(self, logits: Tensor, labels: Tensor) -> Dict[str, Tensor]:
        b, l, k = logits.shape
        ce_per_pos = F.cross_entropy(
            logits.reshape(b * l, k),
            labels.reshape(b * l),
            reduction="none",
            ignore_index=self.ignore_index,
        ).reshape(b, l)
        valid = labels.ne(self.ignore_index)
        ce = ce_per_pos[valid].mean() if valid.any() else ce_per_pos.mean() * 0.0

        boundary_mask = self.boundary_mask_from_labels(labels, self.ignore_index, self.boundary_radius)
        gc = ce_per_pos[boundary_mask].mean() if boundary_mask.any() else ce * 0.0
        total = self.alpha_ce * ce + self.beta_gc * gc
        return {"loss": total, "ce": ce.detach(), "gc": gc.detach(), "boundary_frac": boundary_mask.float().mean().detach()}


def gaussian_alignment_targets(tvt_grid: Tensor, true_tvt: Tensor, sigma: float, mask: Optional[Tensor] = None) -> Tensor:
    """
    Build soft targets Y_{ij} proportional to exp(-(TVT_j - true_TVT_i)^2 / (2 sigma^2)).

    tvt_grid: [B, Lt] or [Lt]
    true_tvt: [B, Lh]
    mask: optional [B, Lt] True for valid TVT bins.
    returns: [B, Lh, Lt]
    """
    if tvt_grid.ndim == 1:
        tvt_grid = tvt_grid[None, :].expand(true_tvt.shape[0], -1)
    dist2 = (tvt_grid[:, None, :] - true_tvt[:, :, None]).pow(2)
    y = torch.exp(-dist2 / (2.0 * sigma * sigma))
    if mask is not None:
        y = y * mask[:, None, :].to(y.dtype)
    y = y / y.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return y


def soft_alignment_ce(scores: Tensor, target_dist: Tensor, md_mask: Optional[Tensor] = None) -> Tensor:
    """Cross-entropy between soft TVT target distribution and alignment logits."""
    logp = F.log_softmax(scores, dim=-1)
    loss = -(target_dist * logp).sum(dim=-1)  # [B, Lh]
    if md_mask is not None:
        loss = loss[md_mask]
    return loss.mean()


def tvt_expectation(align_prob: Tensor, tvt_grid: Tensor) -> Tensor:
    if tvt_grid.ndim == 1:
        tvt_grid = tvt_grid[None, :].expand(align_prob.shape[0], -1)
    return torch.sum(align_prob * tvt_grid[:, None, :], dim=-1)


def path_smoothness_loss(tvt_hat: Tensor, md_mask: Optional[Tensor] = None, robust: bool = True) -> Tensor:
    """Curvature penalty |TVT_{i+1} - 2 TVT_i + TVT_{i-1}|."""
    if tvt_hat.shape[1] < 3:
        return tvt_hat.sum() * 0.0
    curv = tvt_hat[:, 2:] - 2.0 * tvt_hat[:, 1:-1] + tvt_hat[:, :-2]
    if robust:
        val = torch.sqrt(curv.pow(2) + 1e-6)
    else:
        val = curv.pow(2)
    if md_mask is not None:
        m = md_mask[:, 2:] & md_mask[:, 1:-1] & md_mask[:, :-2]
        val = val[m]
    return val.mean() if val.numel() else tvt_hat.sum() * 0.0


def slope_bound_loss(tvt_hat: Tensor, md_grid: Tensor, smax: float, md_mask: Optional[Tensor] = None) -> Tensor:
    """Penalize |dTVT/dMD| above smax. Allows positive, negative, or near-zero TVT slope."""
    if md_grid.ndim == 1:
        md_grid = md_grid[None, :].expand(tvt_hat.shape[0], -1)
    dtvt = tvt_hat[:, 1:] - tvt_hat[:, :-1]
    dmd = (md_grid[:, 1:] - md_grid[:, :-1]).abs().clamp_min(1e-6)
    excess = (dtvt.abs() - smax * dmd).clamp_min(0.0)
    if md_mask is not None:
        m = md_mask[:, 1:] & md_mask[:, :-1]
        excess = excess[m]
    return excess.mean() if excess.numel() else tvt_hat.sum() * 0.0


def alignment_entropy_loss(align_prob: Tensor, md_mask: Optional[Tensor] = None) -> Tensor:
    """Mean row entropy. Minimize to sharpen, maximize/regularize to avoid overconfidence."""
    ent = -(align_prob * align_prob.clamp_min(1e-12).log()).sum(dim=-1)
    if md_mask is not None:
        ent = ent[md_mask]
    return ent.mean()


def coverage_collapse_loss(tvt_hat: Tensor, min_std: float = 1.0, md_mask: Optional[Tensor] = None) -> Tensor:
    """Soft anti-collapse penalty: discourage all MD positions mapping to almost one TVT."""
    vals = []
    for b in range(tvt_hat.shape[0]):
        x = tvt_hat[b]
        if md_mask is not None:
            x = x[md_mask[b]]
        if x.numel() > 1:
            vals.append(F.relu(torch.as_tensor(min_std, device=x.device, dtype=x.dtype) - x.std()))
    if not vals:
        return tvt_hat.sum() * 0.0
    return torch.stack(vals).mean()


@dataclass
class AlignmentLossWeights:
    align: float = 1.0
    smooth: float = 0.05
    slope: float = 0.05
    entropy: float = 0.0
    coverage: float = 0.0


class GRTypewellAlignmentLoss(nn.Module):
    """Loss centered on the alignment matrix A_{MD,TVT}."""

    def __init__(
        self,
        sigma_tvt: float = 2.0,
        smax: float = 0.05,
        weights: AlignmentLossWeights = AlignmentLossWeights(),
        min_coverage_std: float = 1.0,
    ) -> None:
        super().__init__()
        self.sigma_tvt = float(sigma_tvt)
        self.smax = float(smax)
        self.weights = weights
        self.min_coverage_std = float(min_coverage_std)

    def forward(
        self,
        outputs: Dict[str, Tensor],
        true_tvt: Tensor,
        tvt_grid: Tensor,
        md_grid: Tensor,
        md_mask: Optional[Tensor] = None,
        typewell_mask: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        scores = outputs["scores"]
        align_prob = outputs["align_prob"]
        tvt_hat = outputs.get("tvt_hat", tvt_expectation(align_prob, tvt_grid))

        target = gaussian_alignment_targets(tvt_grid, true_tvt, self.sigma_tvt, mask=typewell_mask)
        l_align = soft_alignment_ce(scores, target, md_mask=md_mask)
        l_smooth = path_smoothness_loss(tvt_hat, md_mask=md_mask)
        l_slope = slope_bound_loss(tvt_hat, md_grid, self.smax, md_mask=md_mask)
        l_entropy = alignment_entropy_loss(align_prob, md_mask=md_mask)
        l_coverage = coverage_collapse_loss(tvt_hat, self.min_coverage_std, md_mask=md_mask)

        total = (
            self.weights.align * l_align
            + self.weights.smooth * l_smooth
            + self.weights.slope * l_slope
            + self.weights.entropy * l_entropy
            + self.weights.coverage * l_coverage
        )
        return {
            "loss": total,
            "align": l_align.detach(),
            "smooth": l_smooth.detach(),
            "slope": l_slope.detach(),
            "entropy": l_entropy.detach(),
            "coverage": l_coverage.detach(),
        }


# -----------------------------------------------------------------------------
# Smoke test
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(7)
    b, lh, lt = 2, 256, 96
    h_x = torch.randn(b, 2, lh)   # e.g. GR_h + normalized MD
    t_x = torch.randn(b, 2, lt)   # e.g. GR_t + normalized TVT
    tvt_grid = torch.linspace(0, 95, lt)
    md_grid = torch.linspace(0, 1275, lh)
    true_tvt = torch.linspace(5, 80, lh)[None, :].repeat(b, 1)

    hcfg = GIHiFormerConfig(in_channels=2, embed_dim=32, out_dim=32, num_heads=4, kv_reduction=2)
    tcfg = GIHiFormerConfig(in_channels=2, embed_dim=32, out_dim=32, num_heads=4, kv_reduction=2)
    model = GIHiFormerGRTypewellAligner(hcfg, tcfg, align_dim=32, temperature=0.1)
    out = model(h_x, t_x, tvt_grid)
    assert out["scores"].shape == (b, lh, lt), out["scores"].shape
    assert out["align_prob"].shape == (b, lh, lt)
    assert out["tvt_hat"].shape == (b, lh)

    crit = GRTypewellAlignmentLoss(sigma_tvt=2.0, smax=0.1)
    losses = crit(out, true_tvt=true_tvt, tvt_grid=tvt_grid, md_grid=md_grid)
    losses["loss"].backward()
    print("OK", {k: float(v) for k, v in losses.items()})
