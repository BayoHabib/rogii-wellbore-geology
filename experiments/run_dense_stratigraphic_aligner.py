#!/usr/bin/env python3
"""Dense GR/typewell stratigraphic aligner.

This model removes the hard EventListener -> candidate-table split.  It encodes
the horizontal GR sequence and the typewell GR sequence directly, then trains a
candidate-distribution objective over TVT positions sampled around the true
alignment and hard aliases.

The first gate is synthetic validation.  Real OOF is implemented with sampled
training rows and chunked validation scoring so the same script can run on a
single 4090-class GPU.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from sklearn.model_selection import GroupKFold
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rogii.config import CFG  # noqa: E402
from rogii.gr_signal_processing import (  # noqa: E402
    interpolate_internal,
    low_high_split,
    multiscale_boundary_score,
    robust_zscore,
)
from rogii.io import WellPaths, discover_wells, load_horizontal_well, load_typewell  # noqa: E402


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def finite_robust_z(values: np.ndarray) -> np.ndarray:
    z = robust_zscore(np.asarray(values, dtype=float))
    return np.where(np.isfinite(z), z, 0.0).astype(np.float32)


def normalize_01(values: np.ndarray, cap: float | None = None) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if cap is not None:
        x = np.minimum(x, float(cap))
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros(len(x), dtype=np.float32)
    lo = float(np.nanpercentile(x[finite], 1))
    hi = float(np.nanpercentile(x[finite], 99))
    if hi <= lo + 1e-9:
        return np.zeros(len(x), dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def make_grad_scaler(device: torch.device, enabled: bool):
    active = bool(enabled) and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=active)
    return torch.cuda.amp.GradScaler(enabled=active)


def autocast_context(device: torch.device, enabled: bool):
    active = bool(enabled) and device.type == "cuda"
    if not active:
        return nullcontext()
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def gr_channels(gr: np.ndarray, low_sigma: float = 20.0) -> np.ndarray:
    """Return dense GR feature channels as [C, L]."""

    sig = interpolate_internal(np.asarray(gr, dtype=float))
    x = sig.imputed.astype(float)
    z = finite_robust_z(x)
    d1 = finite_robust_z(np.gradient(z))
    d2 = finite_robust_z(np.gradient(d1))
    low, high = low_high_split(z, sigma=low_sigma)
    boundary = multiscale_boundary_score(z)
    obs = sig.observed_mask.astype(np.float32)
    dist = normalize_01(sig.distance_to_observed, cap=80.0)
    gap = normalize_01(sig.gap_len_at_sample, cap=120.0)
    channels = np.vstack(
        [
            z,
            d1,
            d2,
            low.astype(np.float32),
            high.astype(np.float32),
            finite_robust_z(boundary["boundary_d1_max"]),
            finite_robust_z(boundary["boundary_d2_max"]),
            obs,
            dist,
            gap,
        ]
    )
    return np.nan_to_num(channels, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def append_visible_tvt_channels(
    h_channels: np.ndarray,
    t_channels: np.ndarray,
    h_tvt_input: np.ndarray,
    t_tvt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Append deployable TVT-coordinate channels to horizontal/typewell inputs.

    Horizontal side receives the visible TVT_input coordinate and a visibility
    mask. Evaluation rows remain zero-masked. Typewell side receives its TVT
    coordinate and an always-visible mask, so the shared score space can compare
    observed horizontal anchors with typewell positions without using hidden TVT.
    """

    h_tvt_input = np.asarray(h_tvt_input, dtype=float)
    t_tvt = np.asarray(t_tvt, dtype=float)
    finite_t = np.isfinite(t_tvt)
    if finite_t.any():
        t_min = float(np.nanmin(t_tvt[finite_t]))
        t_max = float(np.nanmax(t_tvt[finite_t]))
    else:
        t_min, t_max = 0.0, 1.0
    span = max(t_max - t_min, 1.0)

    h_visible = np.isfinite(h_tvt_input).astype(np.float32)
    h_coord = np.where(np.isfinite(h_tvt_input), (h_tvt_input - t_min) / span, 0.0)
    h_coord = np.clip(h_coord, 0.0, 1.0).astype(np.float32)
    t_coord = np.clip((t_tvt - t_min) / span, 0.0, 1.0).astype(np.float32)
    t_coord = np.where(np.isfinite(t_coord), t_coord, 0.0).astype(np.float32)
    t_visible = np.ones(len(t_tvt), dtype=np.float32)

    h_aug = np.vstack([h_channels, h_coord[None, :], h_visible[None, :]])
    t_aug = np.vstack([t_channels, t_coord[None, :], t_visible[None, :]])
    return h_aug.astype(np.float32), t_aug.astype(np.float32)


@dataclass
class DenseCase:
    well_id: str
    h_channels: np.ndarray
    t_channels: np.ndarray
    h_md: np.ndarray
    h_x: np.ndarray
    h_y: np.ndarray
    h_z: np.ndarray
    t_tvt: np.ndarray
    true_tvt: np.ndarray
    h_tvt_input: np.ndarray
    train_mask: np.ndarray
    eval_mask: np.ndarray
    anchor_tvt: float
    anchor_md: float
    anchor_x: float
    anchor_y: float
    anchor_z: float


def nearest_indices(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    grid = np.asarray(grid, dtype=float)
    values = np.asarray(values, dtype=float)
    pos = np.searchsorted(grid, values)
    pos = np.clip(pos, 1, len(grid) - 1)
    left = pos - 1
    right = pos
    choose_right = np.abs(grid[right] - values) < np.abs(grid[left] - values)
    return np.where(choose_right, right, left).astype(np.int64)


def stable_int_seed(value: str, base: int = 0) -> int:
    acc = int(base) & 0xFFFFFFFF
    for b in str(value).encode("utf-8"):
        acc = ((acc * 16777619) ^ int(b)) & 0xFFFFFFFF
    return int(acc)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    m = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not m.any():
        return float("nan")
    v = values[m]
    w = weights[m]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    c = np.cumsum(w)
    total = float(c[-1])
    if total <= 0:
        return float("nan")
    return float(v[np.searchsorted(c, float(q) * total, side="left")])


def torch_nearest_indices(grid: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
    pos = torch.searchsorted(grid, values)
    pos = torch.clamp(pos, 1, grid.numel() - 1)
    left = pos - 1
    right = pos
    choose_right = torch.abs(grid[right] - values) < torch.abs(grid[left] - values)
    return torch.where(choose_right, right, left).long()


def torch_weighted_quantile(values: torch.Tensor, weights: torch.Tensor, q: float) -> torch.Tensor:
    order = torch.argsort(values)
    v = values[order]
    w = weights[order]
    c = torch.cumsum(w, dim=0)
    total = c[-1].clamp_min(1e-12)
    threshold = total * float(q)
    idx = torch.searchsorted(c, threshold)
    idx = torch.clamp(idx, 0, v.numel() - 1)
    return v[idx]


def make_typewell_curve(rng: np.random.Generator, n_tvt: int, n_events: int) -> np.ndarray:
    event_pos = sorted(rng.choice(np.arange(50, n_tvt - 50), size=n_events, replace=False).tolist())
    bounds = [0] + event_pos + [n_tvt]
    gr = np.zeros(n_tvt, dtype=float)
    level = float(rng.uniform(50, 130))
    for a, b in zip(bounds[:-1], bounds[1:]):
        level = float(np.clip(level + rng.choice([-1, 1]) * rng.uniform(12, 42), 20, 190))
        n = b - a
        trend = rng.normal(0, 5) * np.linspace(-0.5, 0.5, n)
        rough = gaussian_filter1d(rng.normal(0, rng.uniform(1.5, 5.5), n), sigma=rng.uniform(0.8, 2.0), mode="nearest")
        gr[a:b] = level + trend + rough
    return gaussian_filter1d(gr, sigma=1.0, mode="nearest")


def synthetic_case(args: argparse.Namespace, case_id: int) -> DenseCase:
    rng = np.random.default_rng(int(args.seed) + 10007 * int(case_id))
    n_h = int(args.synthetic_h_len)
    n_t = int(args.synthetic_t_len)
    t_tvt = np.arange(n_t, dtype=np.float32)
    tw_gr = make_typewell_curve(
        rng,
        n_tvt=n_t,
        n_events=int(rng.integers(args.synthetic_min_events, args.synthetic_max_events + 1)),
    )
    start = float(rng.uniform(80, n_t - args.synthetic_tvt_span_max - 80))
    span = float(rng.uniform(args.synthetic_tvt_span_min, args.synthetic_tvt_span_max))
    md = np.arange(n_h, dtype=np.float32)
    progress = np.linspace(0, 1, n_h)
    true_tvt = start + span * progress
    true_tvt += rng.uniform(-0.20, 0.20) * span * np.sin(np.pi * progress)
    true_tvt += rng.uniform(0, 10) * np.sin(2 * np.pi * progress * rng.uniform(1.0, 3.0))
    if float(args.synthetic_strat_residual_amp) > 0:
        grad_drive = np.gradient(finite_robust_z(tw_gr))
        strat_drive = np.interp(true_tvt, t_tvt, grad_drive)
        strat_drive = gaussian_filter1d(strat_drive, sigma=10, mode="nearest")
        true_tvt += float(args.synthetic_strat_residual_amp) * finite_robust_z(strat_drive)
    true_tvt = np.clip(true_tvt, 0, n_t - 1).astype(np.float32)
    h_gr = np.interp(true_tvt, t_tvt, tw_gr)
    h_gr *= rng.uniform(args.synthetic_gr_scale_min, args.synthetic_gr_scale_max)
    h_gr += rng.normal(0, args.synthetic_noise, n_h)
    h_gr += gaussian_filter1d(rng.normal(0, args.synthetic_lowfreq_noise, n_h), sigma=35, mode="nearest")
    if rng.random() < args.synthetic_missing_prob:
        for _ in range(int(rng.integers(1, args.synthetic_max_missing_gaps + 1))):
            a = int(rng.integers(20, n_h - 30))
            b = min(n_h, a + int(rng.integers(args.synthetic_missing_min, args.synthetic_missing_max + 1)))
            h_gr[a:b] = np.nan
    if rng.random() < args.synthetic_plateau_prob:
        a = int(rng.integers(20, n_h - 80))
        b = min(n_h, a + int(rng.integers(30, 110)))
        h_gr[a:b] = np.nanmedian(h_gr[max(0, a - 20) : min(n_h, b + 20)])

    visible_n = max(10, int(0.35 * n_h))
    visible = np.zeros(n_h, dtype=bool)
    visible[:visible_n] = True
    eval_mask = ~visible
    h_tvt_input = np.where(visible, true_tvt, np.nan).astype(np.float32)
    x = 500000.0 + md * rng.uniform(0.4, 1.4) + gaussian_filter1d(rng.normal(0, 3.0, n_h), sigma=20, mode="nearest")
    y = 3200000.0 + md * rng.uniform(-0.8, 0.8) + gaussian_filter1d(rng.normal(0, 3.0, n_h), sigma=20, mode="nearest")
    z = -9000.0 - 0.15 * md + rng.normal(0, 1.0, n_h)
    h_channels, t_channels = append_visible_tvt_channels(
        gr_channels(h_gr, args.low_sigma),
        gr_channels(tw_gr, args.low_sigma),
        h_tvt_input,
        t_tvt,
    )
    return DenseCase(
        well_id=str(case_id),
        h_channels=h_channels,
        t_channels=t_channels,
        h_md=md.astype(np.float32),
        h_x=x.astype(np.float32),
        h_y=y.astype(np.float32),
        h_z=z.astype(np.float32),
        t_tvt=t_tvt.astype(np.float32),
        true_tvt=true_tvt.astype(np.float32),
        h_tvt_input=h_tvt_input.astype(np.float32),
        train_mask=np.isfinite(true_tvt),
        eval_mask=eval_mask & np.isfinite(true_tvt),
        anchor_tvt=float(true_tvt[visible_n - 1]),
        anchor_md=float(md[visible_n - 1]),
        anchor_x=float(x[visible_n - 1]),
        anchor_y=float(y[visible_n - 1]),
        anchor_z=float(z[visible_n - 1]),
    )


def load_real_case(path_info, data_root: Path) -> DenseCase | None:
    h = load_horizontal_well(path_info.horizontal_path)
    tw = load_typewell(path_info.typewell_path)
    required_h = {"MD", "Z", "GR", "TVT", "TVT_input"}
    required_t = {"TVT", "GR"}
    if not required_h.issubset(h.columns) or not required_t.issubset(tw.columns):
        return None
    tvt = pd.to_numeric(h["TVT"], errors="coerce").to_numpy(float)
    tvt_input = pd.to_numeric(h["TVT_input"], errors="coerce").to_numpy(float)
    visible = np.isfinite(tvt_input)
    if not visible.any() or not np.isfinite(tvt).any():
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_mask = (~visible) & np.isfinite(tvt)
    train_mask = np.isfinite(tvt)
    if int(eval_mask.sum()) < 10:
        return None
    t_tvt_arr = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(np.float32)
    h_channels, t_channels = append_visible_tvt_channels(
        gr_channels(pd.to_numeric(h["GR"], errors="coerce").to_numpy(float)),
        gr_channels(pd.to_numeric(tw["GR"], errors="coerce").to_numpy(float)),
        tvt_input,
        t_tvt_arr,
    )
    return DenseCase(
        well_id=str(path_info.well_id),
        h_channels=h_channels,
        t_channels=t_channels,
        h_md=pd.to_numeric(h["MD"], errors="coerce").to_numpy(np.float32),
        h_x=pd.to_numeric(h["X"], errors="coerce").to_numpy(np.float32) if "X" in h.columns else np.zeros(len(h), dtype=np.float32),
        h_y=pd.to_numeric(h["Y"], errors="coerce").to_numpy(np.float32) if "Y" in h.columns else np.zeros(len(h), dtype=np.float32),
        h_z=pd.to_numeric(h["Z"], errors="coerce").to_numpy(np.float32),
        t_tvt=t_tvt_arr,
        true_tvt=tvt.astype(np.float32),
        h_tvt_input=tvt_input.astype(np.float32),
        train_mask=train_mask,
        eval_mask=eval_mask,
        anchor_tvt=float(tvt_input[anchor_idx]),
        anchor_md=float(h.loc[anchor_idx, "MD"]),
        anchor_x=float(h.loc[anchor_idx, "X"]) if "X" in h.columns else 0.0,
        anchor_y=float(h.loc[anchor_idx, "Y"]) if "Y" in h.columns else 0.0,
        anchor_z=float(h.loc[anchor_idx, "Z"]),
    )


def load_cached_real_case(record: dict) -> DenseCase | None:
    path = Path(record["path"])
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        well_id = str(z["well_id"].item())
        h_md = z["h_MD"].astype(np.float32)
        h_x = z["h_X"].astype(np.float32) if "h_X" in z.files else np.zeros_like(h_md, dtype=np.float32)
        h_y = z["h_Y"].astype(np.float32) if "h_Y" in z.files else np.zeros_like(h_md, dtype=np.float32)
        h_z = z["h_Z"].astype(np.float32)
        h_gr = z["h_GR"].astype(float)
        h_tvt = z["h_TVT"].astype(np.float32)
        h_tvt_input = z["h_TVT_input"].astype(np.float32)
        t_tvt = z["t_TVT"].astype(np.float32)
        t_gr = z["t_GR"].astype(float)
        visible = np.isfinite(h_tvt_input)
        if not visible.any() or not np.isfinite(h_tvt).any():
            return None
        anchor_idx = int(np.flatnonzero(visible)[-1])
        eval_mask = (~visible) & np.isfinite(h_tvt)
        train_mask = np.isfinite(h_tvt)
        if int(eval_mask.sum()) < 10:
            return None
        h_channels, t_channels = append_visible_tvt_channels(
            gr_channels(h_gr),
            gr_channels(t_gr),
            h_tvt_input,
            t_tvt,
        )
        return DenseCase(
            well_id=well_id,
            h_channels=h_channels,
            t_channels=t_channels,
            h_md=h_md,
            h_x=h_x,
            h_y=h_y,
            h_z=h_z,
            t_tvt=t_tvt,
            true_tvt=h_tvt,
            h_tvt_input=h_tvt_input.astype(np.float32),
            train_mask=train_mask,
            eval_mask=eval_mask,
            anchor_tvt=float(h_tvt_input[anchor_idx]),
            anchor_md=float(h_md[anchor_idx]),
            anchor_x=float(h_x[anchor_idx]),
            anchor_y=float(h_y[anchor_idx]),
            anchor_z=float(h_z[anchor_idx]),
        )


class ResidualTCNBlock(nn.Module):
    def __init__(self, hidden: int, dilation: int, dropout: float):
        super().__init__()
        pad = int(dilation) * 3
        self.net = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=7, padding=pad, dilation=dilation),
            nn.GroupNorm(8 if hidden % 8 == 0 else 4, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8 if hidden % 8 == 0 else 4, hidden),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DenseEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden: int, layers: int, dropout: float, use_bigru: bool = False):
        super().__init__()
        self.input = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=9, padding=4),
            nn.GroupNorm(8 if hidden % 8 == 0 else 4, hidden),
            nn.GELU(),
        )
        blocks = []
        for i in range(int(layers)):
            blocks.append(ResidualTCNBlock(hidden, dilation=2 ** (i % 5), dropout=dropout))
        self.blocks = nn.Sequential(*blocks)
        self.out = nn.Sequential(
            nn.Conv1d(hidden, hidden, kernel_size=1),
            nn.GELU(),
        )
        self.use_bigru = bool(use_bigru)
        if self.use_bigru:
            if hidden % 2 != 0:
                raise ValueError("hidden must be even when --use-bigru is enabled")
            self.rnn = nn.GRU(
                input_size=hidden,
                hidden_size=hidden // 2,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.rnn_norm = nn.LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.out(self.blocks(self.input(x))).transpose(1, 2)
        if self.use_bigru:
            zr, _ = self.rnn(z)
            z = self.rnn_norm(z + zr)
        return F.normalize(z, dim=-1)


def refiner_norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(8 if channels % 8 == 0 else 4, channels)


def make_logit_refiner_input(scores: torch.Tensor) -> torch.Tensor:
    # scores: [R, T]
    r, t = scores.shape
    row_coord = torch.linspace(0.0, 1.0, r, device=scores.device, dtype=scores.dtype)[:, None].expand(r, t)
    tvt_coord = torch.linspace(0.0, 1.0, t, device=scores.device, dtype=scores.dtype)[None, :].expand(r, t)
    s = (scores - scores.mean(dim=1, keepdim=True)) / scores.std(dim=1, keepdim=True).clamp_min(1e-3)
    return torch.stack([s, row_coord, tvt_coord], dim=0).unsqueeze(0)


class Conv2dBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float, kernel_size: tuple[int, int] = (3, 5)):
        super().__init__()
        pad = (kernel_size[0] // 2, kernel_size[1] // 2)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=pad),
            refiner_norm(out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=pad),
            refiner_norm(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LogitSequenceRefiner(nn.Module):
    """Lightweight decoder over the row x TVT score image.

    The pair scorer produces local GR/typewell emission scores.  This module
    gives the model a trainable way to prefer coherent stratigraphic paths by
    processing neighboring rows and neighboring TVT candidates jointly.
    """

    def __init__(self, hidden: int = 32, layers: int = 4, dropout: float = 0.05):
        super().__init__()
        self.input = nn.Sequential(
            nn.Conv2d(3, hidden, kernel_size=(5, 9), padding=(2, 4)),
            refiner_norm(hidden),
            nn.GELU(),
        )
        blocks = []
        for i in range(int(layers)):
            dilation_t = 2 ** (i % 3)
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(
                        hidden,
                        hidden,
                        kernel_size=(5, 9),
                        padding=(2, 4 * dilation_t),
                        dilation=(1, dilation_t),
                    ),
                    refiner_norm(hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Conv2d(hidden, hidden, kernel_size=1),
                    refiner_norm(hidden),
                    nn.GELU(),
                )
            )
        self.blocks = nn.ModuleList(blocks)
        self.output = nn.Conv2d(hidden, 1, kernel_size=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        x = make_logit_refiner_input(scores)
        z = self.input(x)
        for block in self.blocks:
            z = z + block(z)
        delta = self.output(z).squeeze(0).squeeze(0)
        return scores + delta


class LogitUNetRefiner(nn.Module):
    """Multi-scale U-Net decoder over the row x TVT alignment image."""

    def __init__(self, hidden: int = 32, layers: int = 3, dropout: float = 0.05):
        super().__init__()
        depth = max(2, min(int(layers), 4))
        widths = [hidden * (2 ** i) for i in range(depth)]
        self.enc = nn.ModuleList()
        in_ch = 3
        for w in widths:
            self.enc.append(Conv2dBlock(in_ch, w, dropout, kernel_size=(3, 7)))
            in_ch = w
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2, ceil_mode=True)
        self.bottleneck = Conv2dBlock(widths[-1], widths[-1], dropout, kernel_size=(3, 7))
        self.dec = nn.ModuleList()
        for i in range(depth - 2, -1, -1):
            self.dec.append(Conv2dBlock(widths[i + 1] + widths[i], widths[i], dropout, kernel_size=(3, 7)))
        self.output = nn.Conv2d(widths[0], 1, kernel_size=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, scores: torch.Tensor) -> torch.Tensor:
        x = make_logit_refiner_input(scores)
        skips = []
        z = x
        for i, block in enumerate(self.enc):
            z = block(z)
            skips.append(z)
            if i < len(self.enc) - 1:
                z = self.pool(z)
        z = self.bottleneck(z)
        for block, skip in zip(self.dec, reversed(skips[:-1])):
            z = F.interpolate(z, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            z = torch.cat([z, skip], dim=1)
            z = block(z)
        delta = self.output(z).squeeze(0).squeeze(0)
        return scores + delta


def interpolate_embeddings_by_tvt(t_emb: torch.Tensor, t_tvt: torch.Tensor, tvt_values: torch.Tensor) -> torch.Tensor:
    """Linearly interpolate typewell embeddings at continuous TVT values."""

    tvt = tvt_values.float()
    grid = t_tvt.float()
    pos = torch.searchsorted(grid, tvt)
    pos = torch.clamp(pos, 1, grid.numel() - 1)
    left = pos - 1
    right = pos
    denom = (grid[right] - grid[left]).clamp_min(1e-6)
    w = ((tvt - grid[left]) / denom).clamp(0.0, 1.0).unsqueeze(-1)
    return t_emb[left] * (1.0 - w) + t_emb[right] * w


class DenseStratigraphicAligner(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden: int,
        layers: int,
        scalar_dim: int,
        geom_dim: int,
        curve_global_dim: int,
        curve_control_points: int,
        dropout: float,
        use_bigru: bool = False,
        sequence_refiner_layers: int = 4,
        sequence_refiner_kind: str = "conv",
    ):
        super().__init__()
        self.encoder = DenseEncoder(in_channels, hidden, layers, dropout, use_bigru=use_bigru)
        ref_hidden = max(16, hidden // 2)
        if str(sequence_refiner_kind) == "unet":
            self.sequence_refiner = LogitUNetRefiner(
                hidden=ref_hidden,
                layers=sequence_refiner_layers,
                dropout=dropout,
            )
        else:
            self.sequence_refiner = LogitSequenceRefiner(
                hidden=ref_hidden,
                layers=sequence_refiner_layers,
                dropout=dropout,
            )
        self.temperature = nn.Parameter(torch.tensor(0.07, dtype=torch.float32))
        self.pair_mlp = nn.Sequential(
            nn.Linear(hidden * 4 + scalar_dim + 1, hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.structural_head = nn.Sequential(
            nn.Linear(hidden + geom_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        self.residual_head = nn.Sequential(
            nn.Linear(hidden * 4 + geom_dim + 3, hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        self.curve_control_points = int(curve_control_points)
        self.curve_head = nn.Sequential(
            nn.Linear(hidden * 4 + curve_global_dim, hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.curve_control_points),
        )
        nn.init.zeros_(self.curve_head[-1].weight)
        nn.init.zeros_(self.curve_head[-1].bias)

    def encode(self, channels: torch.Tensor) -> torch.Tensor:
        return self.encoder(channels)

    def score_candidates(
        self,
        h_emb: torch.Tensor,
        t_emb: torch.Tensor,
        row_idx: torch.Tensor,
        cand_idx: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        hp = h_emb[row_idx]
        tp = t_emb[cand_idx]
        temp = torch.clamp(self.temperature.abs(), min=0.02, max=0.50)
        dot = (hp * tp).sum(dim=-1, keepdim=True) / temp
        feat = torch.cat([hp, tp, torch.abs(hp - tp), hp * tp, scalars, dot], dim=-1)
        return self.pair_mlp(feat).squeeze(-1)

    def refine_sequence_scores(self, scores: torch.Tensor) -> torch.Tensor:
        return self.sequence_refiner(scores)

    def predict_curve_control_residuals(
        self,
        h_emb: torch.Tensor,
        t_emb: torch.Tensor,
        global_scalars: torch.Tensor,
    ) -> torch.Tensor:
        h_mean = h_emb.mean(dim=0)
        h_max = h_emb.amax(dim=0)
        t_mean = t_emb.mean(dim=0)
        t_max = t_emb.amax(dim=0)
        feat = torch.cat([h_mean, h_max, t_mean, t_max, global_scalars], dim=0).unsqueeze(0)
        return self.curve_head(feat).squeeze(0)

    def predict_structural_delta_s(
        self,
        h_emb: torch.Tensor,
        row_idx: torch.Tensor,
        geom: torch.Tensor,
    ) -> torch.Tensor:
        hp = h_emb[row_idx]
        return self.structural_head(torch.cat([hp, geom], dim=-1)).squeeze(-1)

    def predict_tvt_residual(
        self,
        h_emb: torch.Tensor,
        t_emb: torch.Tensor,
        row_idx: torch.Tensor,
        geom: torch.Tensor,
        t_tvt: torch.Tensor,
        coarse_tvt: torch.Tensor,
        anchor_tvt: float,
        residual_scale_ft: float,
    ) -> torch.Tensor:
        hp = h_emb[row_idx]
        tp = interpolate_embeddings_by_tvt(t_emb, t_tvt, coarse_tvt)
        span = (t_tvt[-1] - t_tvt[0]).abs().clamp_min(1.0)
        coarse_progress = ((coarse_tvt - t_tvt[0]) / span).clamp(0.0, 1.0)
        coarse_delta_anchor = (coarse_tvt - float(anchor_tvt)) / 200.0
        residual_scale = torch.full_like(coarse_tvt, float(residual_scale_ft) / 100.0)
        scalars = torch.stack([coarse_progress, coarse_delta_anchor, residual_scale], dim=-1)
        feat = torch.cat([hp, tp, torch.abs(hp - tp), hp * tp, geom, scalars], dim=-1)
        return float(residual_scale_ft) * torch.tanh(self.residual_head(feat).squeeze(-1))


def case_static_tensors(case: DenseCase, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "h_channels": torch.from_numpy(case.h_channels[None]).to(device),
        "t_channels": torch.from_numpy(case.t_channels[None]).to(device),
        "h_md": torch.from_numpy(case.h_md).to(device),
        "h_z": torch.from_numpy(case.h_z).to(device),
        "t_tvt": torch.from_numpy(case.t_tvt).to(device),
        "true_tvt": torch.from_numpy(case.true_tvt).to(device),
        "h_tvt_input": torch.from_numpy(case.h_tvt_input).to(device),
    }


def sample_training_rows(case: DenseCase, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(case.train_mask & np.isfinite(case.true_tvt))
    if len(idx) == 0:
        return idx
    if int(max_rows) > 0 and len(idx) > int(max_rows):
        eval_idx = idx[case.eval_mask[idx]]
        visible_idx = np.setdiff1d(idx, eval_idx, assume_unique=False)
        n_eval = min(len(eval_idx), int(round(max_rows * 0.70)))
        n_vis = min(len(visible_idx), int(max_rows) - n_eval)
        parts = []
        if n_eval:
            parts.append(rng.choice(eval_idx, size=n_eval, replace=False))
        if n_vis:
            parts.append(rng.choice(visible_idx, size=n_vis, replace=False))
        remaining = int(max_rows) - sum(len(p) for p in parts)
        if remaining > 0:
            parts.append(rng.choice(idx, size=min(remaining, len(idx)), replace=False))
        idx = np.unique(np.concatenate(parts)) if parts else rng.choice(idx, size=int(max_rows), replace=False)
    return np.asarray(idx, dtype=np.int64)


def make_candidate_indices(
    case: DenseCase,
    row_idx: np.ndarray,
    candidates_per_row: int,
    rng: np.random.Generator,
    hard_sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t_grid = case.t_tvt
    true = case.true_tvt[row_idx]
    pos_idx = nearest_indices(t_grid, true)
    n_rows = len(row_idx)
    k = int(candidates_per_row)
    cand = np.empty((n_rows, k), dtype=np.int64)
    cand[:, 0] = pos_idx
    offsets = np.asarray([-160, -100, -60, -35, -18, -8, 8, 18, 35, 60, 100, 160], dtype=float)
    for i in range(n_rows):
        vals = [int(pos_idx[i])]
        shifted = true[i] + offsets
        vals.extend(nearest_indices(t_grid, np.clip(shifted, float(t_grid[0]), float(t_grid[-1]))).tolist())
        n_hard = min(max(k // 2, 1), k - len(vals))
        if n_hard > 0:
            hard_tvt = true[i] + rng.normal(0, hard_sigma, size=n_hard * 2)
            hard_tvt = np.clip(hard_tvt, float(t_grid[0]), float(t_grid[-1]))
            vals.extend(nearest_indices(t_grid, hard_tvt).tolist())
        while len(set(vals)) < k:
            vals.append(int(rng.integers(0, len(t_grid))))
        uniq = []
        seen = set()
        for v in vals:
            vv = int(np.clip(v, 0, len(t_grid) - 1))
            if vv not in seen:
                uniq.append(vv)
                seen.add(vv)
            if len(uniq) == k:
                break
        cand[i] = np.asarray(uniq[:k], dtype=np.int64)
    abs_err = np.abs(t_grid[cand] - true[:, None]).astype(np.float32)
    target = np.exp(-abs_err / max(float(hard_sigma) * 0.35, 1.0)).astype(np.float32)
    target = target / np.maximum(target.sum(axis=1, keepdims=True), 1e-8)
    return cand, target.astype(np.float32), abs_err


def candidate_scalars(case: DenseCase, row_idx: np.ndarray, cand_idx: np.ndarray) -> np.ndarray:
    n, k = cand_idx.shape
    h_md = case.h_md[row_idx]
    h_x = case.h_x[row_idx]
    h_y = case.h_y[row_idx]
    h_z = case.h_z[row_idx]
    t_tvt = case.t_tvt[cand_idx]
    h_progress = row_idx.astype(np.float32) / max(len(case.h_md) - 1, 1)
    t_progress = cand_idx.astype(np.float32) / max(len(case.t_tvt) - 1, 1)
    delta_anchor_t = (t_tvt - float(case.anchor_tvt)) / 200.0
    delta_anchor_md = ((h_md - float(case.anchor_md)) / 1000.0)[:, None]
    delta_anchor_z = ((h_z - float(case.anchor_z)) / 100.0)[:, None]
    delta_anchor_x = ((h_x - float(case.anchor_x)) / 5000.0)[:, None]
    delta_anchor_y = ((h_y - float(case.anchor_y)) / 5000.0)[:, None]
    dist_anchor_xy = (np.sqrt((h_x - float(case.anchor_x)) ** 2 + (h_y - float(case.anchor_y)) ** 2) / 5000.0)[:, None]
    out = np.stack(
        [
            np.repeat(h_progress[:, None], k, axis=1),
            t_progress,
            delta_anchor_t,
            np.repeat(delta_anchor_md, k, axis=1),
            np.repeat(delta_anchor_z, k, axis=1),
            np.repeat(delta_anchor_x, k, axis=1),
            np.repeat(delta_anchor_y, k, axis=1),
            np.repeat(dist_anchor_xy, k, axis=1),
        ],
        axis=-1,
    )
    return np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)


def geometry_candidate_scalars(case: DenseCase, row_idx: np.ndarray, cand_idx: np.ndarray) -> np.ndarray:
    """Pair scalars that do not encode the last visible TVT anchor.

    This is intended for direct TVT-distribution training where the target is
    the typewell position itself, not a residual around the anchor.  The model
    still receives measured well geometry, but no scalar can trivially say
    "stay near the anchor TVT".
    """

    n, k = cand_idx.shape
    h_md = case.h_md[row_idx]
    h_x = case.h_x[row_idx]
    h_y = case.h_y[row_idx]
    h_z = case.h_z[row_idx]
    t_tvt = case.t_tvt[cand_idx]

    h_progress = row_idx.astype(np.float32) / max(len(case.h_md) - 1, 1)
    t_progress = cand_idx.astype(np.float32) / max(len(case.t_tvt) - 1, 1)
    t_center = float(np.nanmedian(case.t_tvt))
    h_md0 = float(case.h_md[0]) if len(case.h_md) else 0.0
    h_x0 = float(case.h_x[0]) if len(case.h_x) else 0.0
    h_y0 = float(case.h_y[0]) if len(case.h_y) else 0.0
    h_z0 = float(case.h_z[0]) if len(case.h_z) else 0.0

    t_tvt_centered = (t_tvt - t_center) / 500.0
    delta_md0 = ((h_md - h_md0) / 1000.0)[:, None]
    delta_z0 = ((h_z - h_z0) / 100.0)[:, None]
    delta_x0 = ((h_x - h_x0) / 5000.0)[:, None]
    delta_y0 = ((h_y - h_y0) / 5000.0)[:, None]
    dist0_xy = (np.sqrt((h_x - h_x0) ** 2 + (h_y - h_y0) ** 2) / 5000.0)[:, None]
    out = np.stack(
        [
            np.repeat(h_progress[:, None], k, axis=1),
            t_progress,
            t_tvt_centered,
            np.repeat(delta_md0, k, axis=1),
            np.repeat(delta_z0, k, axis=1),
            np.repeat(delta_x0, k, axis=1),
            np.repeat(delta_y0, k, axis=1),
            np.repeat(dist0_xy, k, axis=1),
        ],
        axis=-1,
    )
    return np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)


def pair_scalars(case: DenseCase, row_idx: np.ndarray, cand_idx: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    if str(getattr(args, "pair_scalar_mode", "anchor")) == "geometry":
        return geometry_candidate_scalars(case, row_idx, cand_idx)
    return candidate_scalars(case, row_idx, cand_idx)


def row_geom_scalars(case: DenseCase, row_idx: np.ndarray) -> np.ndarray:
    row_idx = np.asarray(row_idx, dtype=np.int64)
    h_md = case.h_md[row_idx]
    h_x = case.h_x[row_idx]
    h_y = case.h_y[row_idx]
    h_z = case.h_z[row_idx]
    h_progress = row_idx.astype(np.float32) / max(len(case.h_md) - 1, 1)
    delta_md = (h_md - float(case.anchor_md)) / 1000.0
    delta_z = (h_z - float(case.anchor_z)) / 100.0
    delta_x = (h_x - float(case.anchor_x)) / 5000.0
    delta_y = (h_y - float(case.anchor_y)) / 5000.0
    dist_xy = np.sqrt((h_x - float(case.anchor_x)) ** 2 + (h_y - float(case.anchor_y)) ** 2) / 5000.0
    anchor_s = (float(case.anchor_tvt) + float(case.anchor_z)) / 10000.0
    out = np.column_stack(
        [
            h_progress,
            delta_md,
            delta_z,
            delta_x,
            delta_y,
            dist_xy,
            np.full(len(row_idx), anchor_s, dtype=np.float32),
        ]
    )
    return np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)


def particle_filter_decode_scores(
    case: DenseCase,
    row_idx: np.ndarray,
    score_matrix: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, np.ndarray]:
    """Decode a dense score matrix into a sequential TVT path.

    The anchor is used only as a mixed initial condition.  A configurable
    fraction of particles starts near the visible TVT; the rest covers the
    full typewell so the decoder can move away when the GR/typewell evidence
    supports it.
    """

    row_idx = np.asarray(row_idx, dtype=np.int64)
    scores = np.nan_to_num(np.asarray(score_matrix, dtype=np.float32), nan=0.0, posinf=50.0, neginf=-50.0)
    t_tvt = np.asarray(case.t_tvt, dtype=np.float32)
    n_rows, n_t = scores.shape
    n_particles = max(16, int(args.pf_particles))
    if n_rows == 0 or n_t == 0:
        empty = np.zeros(0, dtype=np.float32)
        return {
            "pf_mean": empty,
            "pf_median": empty,
            "pf_map": empty,
            "pf_ess": empty,
            "pf_spread": empty,
        }

    rng = np.random.default_rng(stable_int_seed(case.well_id, int(args.seed) + int(args.pf_seed_offset)))
    init_anchor_weight = float(np.clip(args.pf_init_anchor_weight, 0.0, 1.0))
    n_anchor = int(round(n_particles * init_anchor_weight))
    n_global = n_particles - n_anchor

    particles = np.empty(n_particles, dtype=np.int64)
    if n_anchor > 0:
        anchor_tvt = rng.normal(float(case.anchor_tvt), max(float(args.pf_init_sigma_ft), 1.0), size=n_anchor)
        particles[:n_anchor] = nearest_indices(t_tvt, np.clip(anchor_tvt, float(np.nanmin(t_tvt)), float(np.nanmax(t_tvt))))
    if n_global > 0:
        if bool(args.pf_stratified_global_init):
            grid = np.linspace(0, n_t - 1, n_global)
            jitter = rng.normal(0.0, max(n_t / max(n_global, 1) * 0.25, 1.0), size=n_global)
            particles[n_anchor:] = np.clip(np.rint(grid + jitter), 0, n_t - 1).astype(np.int64)
        else:
            particles[n_anchor:] = rng.integers(0, n_t, size=n_global, endpoint=False)
    rng.shuffle(particles)

    weights = np.full(n_particles, 1.0 / n_particles, dtype=np.float64)
    pred_mean = np.zeros(n_rows, dtype=np.float32)
    pred_median = np.zeros(n_rows, dtype=np.float32)
    pred_map = np.zeros(n_rows, dtype=np.float32)
    ess_arr = np.zeros(n_rows, dtype=np.float32)
    spread_arr = np.zeros(n_rows, dtype=np.float32)

    prev_row = int(row_idx[0])
    score_temp = max(float(args.pf_score_temperature), 1e-3)
    ref_md = max(float(args.pf_reference_md_step), 1.0)
    t_min = float(np.nanmin(t_tvt))
    t_max = float(np.nanmax(t_tvt))

    for step, ridx in enumerate(row_idx):
        ridx = int(ridx)
        if step > 0:
            dmd = abs(float(case.h_md[ridx]) - float(case.h_md[prev_row]))
            scale = math.sqrt(max(dmd, 1.0) / ref_md)
            current_tvt = t_tvt[particles].astype(np.float64)
            proposal_tvt = current_tvt + rng.normal(0.0, float(args.pf_step_sigma_ft) * scale, size=n_particles)
            if float(args.pf_jump_prob) > 0:
                jump = rng.random(n_particles) < float(args.pf_jump_prob)
                if jump.any():
                    proposal_tvt[jump] += rng.normal(0.0, float(args.pf_jump_sigma_ft), size=int(jump.sum()))
            proposal_tvt = np.clip(proposal_tvt, t_min, t_max)
            particles = nearest_indices(t_tvt, proposal_tvt)

        local_score = scores[step, particles].astype(np.float64) / score_temp
        local_score -= float(np.nanmax(local_score))
        obs_w = np.exp(np.clip(local_score, -60.0, 60.0))
        weights *= obs_w
        wsum = float(weights.sum())
        if not np.isfinite(wsum) or wsum <= 0:
            weights.fill(1.0 / n_particles)
        else:
            weights /= wsum

        tvt_particles = t_tvt[particles].astype(np.float64)
        pred_mean[step] = float(np.sum(weights * tvt_particles))
        pred_median[step] = weighted_quantile(tvt_particles, weights, 0.5)
        pred_map[step] = float(tvt_particles[int(np.argmax(weights))])
        ess = 1.0 / max(float(np.sum(weights * weights)), 1e-12)
        ess_arr[step] = float(ess)
        q16 = weighted_quantile(tvt_particles, weights, 0.16)
        q84 = weighted_quantile(tvt_particles, weights, 0.84)
        spread_arr[step] = float(q84 - q16) if np.isfinite(q16) and np.isfinite(q84) else np.nan

        if ess < float(args.pf_resample_threshold) * n_particles:
            cdf = np.cumsum(weights)
            cdf[-1] = 1.0
            u0 = rng.random() / n_particles
            u = u0 + np.arange(n_particles) / n_particles
            particles = particles[np.searchsorted(cdf, u, side="left")]
            if float(args.pf_resample_jitter_ft) > 0:
                jitter_tvt = t_tvt[particles].astype(np.float64) + rng.normal(0.0, float(args.pf_resample_jitter_ft), size=n_particles)
                particles = nearest_indices(t_tvt, np.clip(jitter_tvt, t_min, t_max))
            weights.fill(1.0 / n_particles)
        prev_row = ridx

    return {
        "pf_mean": pred_mean,
        "pf_median": pred_median,
        "pf_map": pred_map,
        "pf_ess": ess_arr,
        "pf_spread": spread_arr,
    }


@torch.no_grad()
def particle_filter_decode_scores_torch(
    case: DenseCase,
    row_idx: np.ndarray,
    score_matrix: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, np.ndarray]:
    row_idx = np.asarray(row_idx, dtype=np.int64)
    scores = torch.nan_to_num(score_matrix.to(device=device, dtype=torch.float32), nan=0.0, posinf=50.0, neginf=-50.0)
    t_tvt = torch.from_numpy(np.asarray(case.t_tvt, dtype=np.float32)).to(device)
    h_md = torch.from_numpy(np.asarray(case.h_md, dtype=np.float32)).to(device)
    n_rows, n_t = scores.shape
    n_particles = max(16, int(args.pf_particles))
    if n_rows == 0 or n_t == 0:
        empty = np.zeros(0, dtype=np.float32)
        return {
            "pf_mean": empty,
            "pf_median": empty,
            "pf_map": empty,
            "pf_ess": empty,
            "pf_spread": empty,
        }

    gen = torch.Generator(device=device)
    gen.manual_seed(stable_int_seed(case.well_id, int(args.seed) + int(args.pf_seed_offset)))
    init_anchor_weight = float(np.clip(args.pf_init_anchor_weight, 0.0, 1.0))
    n_anchor = int(round(n_particles * init_anchor_weight))
    n_global = n_particles - n_anchor
    particles = torch.empty(n_particles, dtype=torch.long, device=device)
    t_min = t_tvt.min()
    t_max = t_tvt.max()

    if n_anchor > 0:
        anchor_noise = torch.randn(n_anchor, generator=gen, device=device) * max(float(args.pf_init_sigma_ft), 1.0)
        anchor_tvt = torch.clamp(torch.tensor(float(case.anchor_tvt), device=device) + anchor_noise, t_min, t_max)
        particles[:n_anchor] = torch_nearest_indices(t_tvt, anchor_tvt)
    if n_global > 0:
        if bool(args.pf_stratified_global_init):
            grid = torch.linspace(0, n_t - 1, n_global, device=device)
            jitter = torch.randn(n_global, generator=gen, device=device) * max(n_t / max(n_global, 1) * 0.25, 1.0)
            particles[n_anchor:] = torch.clamp(torch.round(grid + jitter), 0, n_t - 1).long()
        else:
            particles[n_anchor:] = torch.randint(0, n_t, (n_global,), generator=gen, device=device)
    particles = particles[torch.randperm(n_particles, generator=gen, device=device)]

    weights = torch.full((n_particles,), 1.0 / n_particles, dtype=torch.float32, device=device)
    pred_mean = torch.zeros(n_rows, dtype=torch.float32, device=device)
    pred_median = torch.zeros(n_rows, dtype=torch.float32, device=device)
    pred_map = torch.zeros(n_rows, dtype=torch.float32, device=device)
    ess_arr = torch.zeros(n_rows, dtype=torch.float32, device=device)
    spread_arr = torch.zeros(n_rows, dtype=torch.float32, device=device)

    row_tensor = torch.from_numpy(row_idx).long().to(device)
    score_temp = max(float(args.pf_score_temperature), 1e-3)
    ref_md = max(float(args.pf_reference_md_step), 1.0)
    prev_row = row_tensor[0]

    for step in range(n_rows):
        ridx = row_tensor[step]
        if step > 0:
            dmd = torch.abs(h_md[ridx] - h_md[prev_row]).clamp_min(1.0)
            scale = torch.sqrt(dmd / ref_md)
            current_tvt = t_tvt[particles]
            proposal_tvt = current_tvt + torch.randn(n_particles, generator=gen, device=device) * float(args.pf_step_sigma_ft) * scale
            if float(args.pf_jump_prob) > 0:
                jump = torch.rand(n_particles, generator=gen, device=device) < float(args.pf_jump_prob)
                if bool(jump.any()):
                    proposal_tvt[jump] += torch.randn(int(jump.sum().item()), generator=gen, device=device) * float(args.pf_jump_sigma_ft)
            particles = torch_nearest_indices(t_tvt, torch.clamp(proposal_tvt, t_min, t_max))

        local_score = scores[step, particles] / score_temp
        local_score = local_score - torch.max(local_score)
        obs_w = torch.exp(torch.clamp(local_score, -60.0, 60.0))
        weights = weights * obs_w
        wsum = weights.sum()
        if not bool(torch.isfinite(wsum)) or float(wsum.detach().cpu()) <= 0:
            weights.fill_(1.0 / n_particles)
        else:
            weights = weights / wsum

        tvt_particles = t_tvt[particles]
        pred_mean[step] = torch.sum(weights * tvt_particles)
        pred_median[step] = torch_weighted_quantile(tvt_particles, weights, 0.5)
        pred_map[step] = tvt_particles[torch.argmax(weights)]
        ess = 1.0 / torch.sum(weights * weights).clamp_min(1e-12)
        ess_arr[step] = ess
        q16 = torch_weighted_quantile(tvt_particles, weights, 0.16)
        q84 = torch_weighted_quantile(tvt_particles, weights, 0.84)
        spread_arr[step] = q84 - q16

        if float(ess.detach().cpu()) < float(args.pf_resample_threshold) * n_particles:
            cdf = torch.cumsum(weights, dim=0)
            cdf[-1] = 1.0
            u0 = torch.rand((), generator=gen, device=device) / n_particles
            u = u0 + torch.arange(n_particles, device=device, dtype=torch.float32) / n_particles
            particles = particles[torch.searchsorted(cdf, u)]
            if float(args.pf_resample_jitter_ft) > 0:
                jitter_tvt = t_tvt[particles] + torch.randn(n_particles, generator=gen, device=device) * float(args.pf_resample_jitter_ft)
                particles = torch_nearest_indices(t_tvt, torch.clamp(jitter_tvt, t_min, t_max))
            weights.fill_(1.0 / n_particles)
        prev_row = ridx

    return {
        "pf_mean": pred_mean.detach().cpu().numpy(),
        "pf_median": pred_median.detach().cpu().numpy(),
        "pf_map": pred_map.detach().cpu().numpy(),
        "pf_ess": ess_arr.detach().cpu().numpy(),
        "pf_spread": spread_arr.detach().cpu().numpy(),
    }


def dense_score_matrix_for_rows(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    h_emb: torch.Tensor,
    t_emb: torch.Tensor,
    row_idx_np: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    row_chunk: int | None = None,
    t_chunk: int | None = None,
) -> torch.Tensor:
    """Return local emission scores for all requested rows and all typewell TVT bins."""

    row_idx_np = np.asarray(row_idx_np, dtype=np.int64)
    t_all_np = np.arange(len(case.t_tvt), dtype=np.int64)
    row_chunk = int(row_chunk or args.dense_train_row_chunk)
    t_chunk = int(t_chunk or args.val_t_chunk)
    row_parts = []
    for start in range(0, len(row_idx_np), max(row_chunk, 1)):
        rows_np = row_idx_np[start : start + max(row_chunk, 1)]
        chunk_parts = []
        for t0 in range(0, len(t_all_np), max(t_chunk, 1)):
            cand_np = t_all_np[t0 : t0 + max(t_chunk, 1)]
            cand = np.repeat(cand_np[None, :], len(rows_np), axis=0)
            scalars_np = pair_scalars(case, rows_np, cand, args)
            row_idx = torch.from_numpy(np.repeat(rows_np, len(cand_np))).to(device)
            cand_idx = torch.from_numpy(cand.reshape(-1)).to(device)
            scalars = torch.from_numpy(scalars_np.reshape(-1, scalars_np.shape[-1])).to(device)
            scores = model.score_candidates(h_emb, t_emb, row_idx, cand_idx, scalars).reshape(len(rows_np), len(cand_np))
            chunk_parts.append(torch.nan_to_num(scores, nan=0.0, posinf=50.0, neginf=-50.0))
        row_parts.append(torch.cat(chunk_parts, dim=1))
    return torch.cat(row_parts, dim=0)


def curve_values_from_controls(ctrl: torch.Tensor, progress: torch.Tensor) -> torch.Tensor:
    k = ctrl.numel()
    if k == 1:
        return ctrl[0].expand_as(progress)
    pos = torch.clamp(progress, 0.0, 1.0) * float(k - 1)
    left = torch.floor(pos).long().clamp(0, k - 1)
    right = torch.clamp(left + 1, 0, k - 1)
    w = (pos - left.float()).clamp(0.0, 1.0)
    return ctrl[left] * (1.0 - w) + ctrl[right] * w


def interpolate_score_matrix_by_tvt(scores: torch.Tensor, t_tvt: torch.Tensor, tvt_values: torch.Tensor) -> torch.Tensor:
    pos = torch.searchsorted(t_tvt, tvt_values)
    pos = torch.clamp(pos, 1, t_tvt.numel() - 1)
    left = pos - 1
    right = pos
    denom = (t_tvt[right] - t_tvt[left]).clamp_min(1e-6)
    w = ((tvt_values - t_tvt[left]) / denom).clamp(0.0, 1.0)
    rows = torch.arange(scores.shape[0], device=scores.device)
    return scores[rows, left] * (1.0 - w) + scores[rows, right] * w


def visible_curve_rows(case: DenseCase, row_idx_np: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    visible = np.flatnonzero(np.isfinite(case.h_tvt_input))
    if int(args.curve_visible_stride) > 1 and len(visible) > 0:
        kept = visible[:: int(args.curve_visible_stride)]
        if kept[-1] != visible[-1]:
            kept = np.unique(np.concatenate([kept, visible[-1:]]))
        visible = kept
    return np.unique(np.concatenate([np.asarray(row_idx_np, dtype=np.int64), visible.astype(np.int64)])).astype(np.int64)


def row_progress_np(case: DenseCase, row_idx_np: np.ndarray) -> np.ndarray:
    md = np.asarray(case.h_md, dtype=np.float32)
    row_idx_np = np.asarray(row_idx_np, dtype=np.int64)
    if len(md) == 0:
        return np.zeros(len(row_idx_np), dtype=np.float32)
    lo = float(np.nanmin(md))
    hi = float(np.nanmax(md))
    return np.clip((md[row_idx_np] - lo) / max(hi - lo, 1.0), 0.0, 1.0).astype(np.float32)


def base_curve_controls_np(case: DenseCase, n_controls: int) -> np.ndarray:
    """Deployable visible-TVt baseline controls.

    The baseline is only an initialization/low-frequency reference.  Past the
    visible interval it is clamped, so the trainable residual controls must
    learn the actual stratigraphic departure instead of receiving hidden TVT.
    """

    n_controls = max(1, int(n_controls))
    ctrl_progress = np.linspace(0.0, 1.0, n_controls, dtype=np.float32)
    visible = np.flatnonzero(np.isfinite(case.h_tvt_input))
    if len(visible) == 0:
        return np.full(n_controls, float(case.anchor_tvt), dtype=np.float32)
    p = row_progress_np(case, visible)
    v = case.h_tvt_input[visible].astype(np.float32)
    order = np.argsort(p)
    p = p[order]
    v = v[order]
    if len(np.unique(p)) < 2:
        return np.full(n_controls, float(v[-1]), dtype=np.float32)
    return np.interp(ctrl_progress, p, v).astype(np.float32)


def curve_global_scalars_np(case: DenseCase) -> np.ndarray:
    t_tvt = np.asarray(case.t_tvt, dtype=np.float32)
    h_md = np.asarray(case.h_md, dtype=np.float32)
    h_x = np.asarray(case.h_x, dtype=np.float32)
    h_y = np.asarray(case.h_y, dtype=np.float32)
    h_z = np.asarray(case.h_z, dtype=np.float32)
    visible = np.flatnonzero(np.isfinite(case.h_tvt_input))
    t_min = float(np.nanmin(t_tvt)) if len(t_tvt) else 0.0
    t_max = float(np.nanmax(t_tvt)) if len(t_tvt) else 1.0
    t_span = max(t_max - t_min, 1.0)
    anchor_progress = row_progress_np(case, np.asarray([visible[-1] if len(visible) else 0], dtype=np.int64))[0]
    if len(visible) >= 2:
        p_vis = row_progress_np(case, visible)
        v_vis = case.h_tvt_input[visible].astype(np.float32)
        visible_slope = float((v_vis[-1] - v_vis[0]) / max(p_vis[-1] - p_vis[0], 1e-3) / t_span)
    else:
        visible_slope = 0.0
    xy_span = float(np.sqrt((np.nanmax(h_x) - np.nanmin(h_x)) ** 2 + (np.nanmax(h_y) - np.nanmin(h_y)) ** 2)) if len(h_x) else 0.0
    out = np.asarray(
        [
            (float(case.anchor_tvt) - t_min) / t_span,
            float(anchor_progress),
            float(len(visible) / max(len(h_md), 1)),
            float(len(h_md) / 2000.0),
            float(len(t_tvt) / 2000.0),
            float((np.nanmax(h_md) - np.nanmin(h_md)) / 10000.0) if len(h_md) else 0.0,
            float((np.nanmax(h_z) - np.nanmin(h_z)) / 1000.0) if len(h_z) else 0.0,
            xy_span / 10000.0,
            t_span / 1000.0,
            visible_slope,
            float((float(case.anchor_z) - np.nanmedian(h_z)) / 1000.0) if len(h_z) else 0.0,
            float(np.nanmedian(np.diff(h_md)) / 10.0) if len(h_md) > 1 else 0.0,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(out, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)


def predict_parametric_curve(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    h_emb: torch.Tensor,
    t_emb: torch.Tensor,
    row_idx_np: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    row_idx_np = np.asarray(row_idx_np, dtype=np.int64)
    base_ctrl = torch.from_numpy(base_curve_controls_np(case, int(args.curve_control_points))).to(device)
    global_scalars = torch.from_numpy(curve_global_scalars_np(case)).to(device)
    residual_raw = model.predict_curve_control_residuals(h_emb, t_emb, global_scalars)
    residual = float(args.curve_head_residual_scale_ft) * torch.tanh(residual_raw)
    ctrl = base_ctrl + residual
    progress = torch.from_numpy(row_progress_np(case, row_idx_np)).to(device)
    pred_tvt = curve_values_from_controls(ctrl, progress)
    return pred_tvt, ctrl, base_ctrl


def decode_parametric_curve(
    case: DenseCase,
    curve_rows_np: np.ndarray,
    score_matrix: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, np.ndarray | float]:
    """Optimize a low-dimensional curve TVT(row) against the score image."""

    curve_rows_np = np.asarray(curve_rows_np, dtype=np.int64)
    if len(curve_rows_np) == 0:
        return {"curve_tvt": np.zeros(0, dtype=np.float32), "curve_loss": float("nan")}

    with torch.enable_grad():
        scores = score_matrix.detach().float()
        scores = (scores - scores.mean(dim=1, keepdim=True)) / scores.std(dim=1, keepdim=True).clamp_min(1e-3)
        t_tvt = torch.from_numpy(case.t_tvt.astype(np.float32)).to(device)
        md_np = case.h_md[curve_rows_np].astype(np.float32)
        md_min = float(np.nanmin(md_np))
        md_max = float(np.nanmax(md_np))
        progress_np = (md_np - md_min) / max(md_max - md_min, 1.0)
        progress = torch.from_numpy(np.nan_to_num(progress_np, nan=0.0).astype(np.float32)).to(device)

        score_prob = torch.softmax(scores / max(float(args.curve_init_temperature), 1e-3), dim=1)
        score_expect = (score_prob * t_tvt[None, :]).sum(dim=1).detach().cpu().numpy()

        visible_mask_np = np.isfinite(case.h_tvt_input[curve_rows_np])
        init_rows = score_expect.astype(np.float32)
        if visible_mask_np.any():
            vis_p = progress_np[visible_mask_np]
            vis_v = case.h_tvt_input[curve_rows_np][visible_mask_np].astype(np.float32)
            order = np.argsort(vis_p)
            interp_visible = np.interp(progress_np, vis_p[order], vis_v[order]).astype(np.float32)
            blend = float(np.clip(args.curve_init_visible_blend, 0.0, 1.0))
            init_rows = (1.0 - blend) * score_expect.astype(np.float32) + blend * interp_visible
            init_rows[visible_mask_np] = vis_v

        ctrl_pos_np = np.linspace(0.0, 1.0, int(args.curve_control_points), dtype=np.float32)
        init_ctrl_np = np.interp(ctrl_pos_np, progress_np, init_rows).astype(np.float32)
        ctrl = torch.nn.Parameter(torch.from_numpy(init_ctrl_np).to(device))
        opt = torch.optim.Adam([ctrl], lr=float(args.curve_lr))
        visible_mask = torch.from_numpy(visible_mask_np).to(device)
        visible_tvt = torch.from_numpy(np.nan_to_num(case.h_tvt_input[curve_rows_np], nan=0.0).astype(np.float32)).to(device)
        t_min = float(np.nanmin(case.t_tvt))
        t_max = float(np.nanmax(case.t_tvt))
        scale = max(float(args.curve_loss_scale_ft), 1.0)
        last_loss = torch.tensor(float("nan"), device=device)

        for _ in range(int(args.curve_iters)):
            opt.zero_grad(set_to_none=True)
            curve = curve_values_from_controls(ctrl, progress)
            emission = interpolate_score_matrix_by_tvt(scores, t_tvt, curve)
            loss = -float(args.curve_emission_weight) * emission.mean()
            if bool(visible_mask.any()):
                anchor_res = (curve[visible_mask] - visible_tvt[visible_mask]) / scale
                loss = loss + float(args.curve_anchor_weight) * F.smooth_l1_loss(anchor_res, torch.zeros_like(anchor_res))
            if curve.numel() > 2 and float(args.curve_smooth_weight) > 0:
                d = curve[1:] - curve[:-1]
                loss = loss + float(args.curve_smooth_weight) * F.smooth_l1_loss(d / scale, torch.zeros_like(d))
            if curve.numel() > 3 and float(args.curve_curv_weight) > 0:
                dd = curve[2:] - 2.0 * curve[1:-1] + curve[:-2]
                loss = loss + float(args.curve_curv_weight) * F.smooth_l1_loss(dd / scale, torch.zeros_like(dd))
            bounds = F.relu(float(t_min) - curve).pow(2).mean() + F.relu(curve - float(t_max)).pow(2).mean()
            loss = loss + float(args.curve_bounds_weight) * bounds / (scale * scale)
            loss.backward()
            opt.step()
            with torch.no_grad():
                ctrl.clamp_(t_min, t_max)
            last_loss = loss.detach()

        curve = curve_values_from_controls(ctrl.detach(), progress)
        return {
            "curve_tvt": curve.detach().cpu().numpy().astype(np.float32),
            "curve_loss": float(last_loss.detach().cpu()),
        }


def train_case_candidate_loss(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    args: argparse.Namespace,
    device: torch.device,
    rng: np.random.Generator,
) -> torch.Tensor:
    row_idx_np = sample_training_rows(case, args.max_train_rows_per_case, rng)
    if len(row_idx_np) == 0:
        return torch.tensor(0.0, device=device)
    cand_np, target_np, abs_err_np = make_candidate_indices(
        case,
        row_idx_np,
        args.candidates_per_row,
        rng,
        args.hard_negative_sigma,
    )
    scalars_np = pair_scalars(case, row_idx_np, cand_np, args)
    b = case_static_tensors(case, device)
    h_emb = model.encode(b["h_channels"]).squeeze(0)
    t_emb = model.encode(b["t_channels"]).squeeze(0)
    row_idx = torch.from_numpy(np.repeat(row_idx_np, cand_np.shape[1])).to(device)
    cand_idx = torch.from_numpy(cand_np.reshape(-1)).to(device)
    scalars = torch.from_numpy(scalars_np.reshape(-1, scalars_np.shape[-1])).to(device)
    scores = model.score_candidates(h_emb, t_emb, row_idx, cand_idx, scalars).reshape(len(row_idx_np), cand_np.shape[1])
    scores = torch.nan_to_num(scores, nan=0.0, posinf=50.0, neginf=-50.0)
    target = torch.from_numpy(target_np).to(device)
    abs_err = torch.from_numpy(abs_err_np).to(device)
    ce = -(target * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
    prob = torch.softmax(scores, dim=1)
    expected_abs = (prob * abs_err).sum(dim=1).mean() / max(float(args.expected_abs_scale), 1.0)
    loss = ce + float(args.expected_abs_weight) * expected_abs
    return torch.nan_to_num(loss, nan=0.0, posinf=1.0e4, neginf=0.0)


def train_case_dense_loss(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    args: argparse.Namespace,
    device: torch.device,
    rng: np.random.Generator,
) -> torch.Tensor:
    row_idx_np = sample_training_rows(case, args.max_train_rows_per_case, rng)
    if len(row_idx_np) == 0:
        return torch.tensor(0.0, device=device)
    b = case_static_tensors(case, device)
    h_emb = model.encode(b["h_channels"]).squeeze(0)
    t_emb = model.encode(b["t_channels"]).squeeze(0)
    t_all_np = np.arange(len(case.t_tvt), dtype=np.int64)
    t_tvt_np = np.asarray(case.t_tvt, dtype=np.float32)
    t_tvt = torch.from_numpy(t_tvt_np).to(device)
    losses = []
    tau = max(float(args.dense_target_tau_ft), 1.0)
    scale_s = max(float(args.structural_scale_ft), 1.0)

    for start in range(0, len(row_idx_np), max(int(args.dense_train_row_chunk), 1)):
        rows_np = row_idx_np[start : start + max(int(args.dense_train_row_chunk), 1)]
        cand = np.repeat(t_all_np[None, :], len(rows_np), axis=0)
        scalars_np = pair_scalars(case, rows_np, cand, args)
        row_idx = torch.from_numpy(np.repeat(rows_np, len(t_all_np))).to(device)
        cand_idx = torch.from_numpy(cand.reshape(-1)).to(device)
        scalars = torch.from_numpy(scalars_np.reshape(-1, scalars_np.shape[-1])).to(device)
        scores = model.score_candidates(h_emb, t_emb, row_idx, cand_idx, scalars).reshape(len(rows_np), len(t_all_np))
        scores = torch.nan_to_num(scores, nan=0.0, posinf=50.0, neginf=-50.0)

        true_tvt_np = case.true_tvt[rows_np].astype(np.float32)
        abs_err_np = np.abs(t_tvt_np[None, :] - true_tvt_np[:, None]).astype(np.float32)
        target_np = np.exp(-abs_err_np / tau).astype(np.float32)
        target_np = target_np / np.maximum(target_np.sum(axis=1, keepdims=True), 1e-8)
        target = torch.from_numpy(target_np).to(device)
        abs_err = torch.from_numpy(abs_err_np).to(device)

        ce = -(target * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
        prob = torch.softmax(scores, dim=1)
        expected_abs = (prob * abs_err).sum(dim=1).mean() / max(float(args.expected_abs_scale), 1.0)
        loss = ce + float(args.expected_abs_weight) * expected_abs

        if float(args.structural_weight) > 0:
            row_idx_simple = torch.from_numpy(rows_np).to(device)
            geom = torch.from_numpy(row_geom_scalars(case, rows_np)).to(device)
            pred_delta_s = model.predict_structural_delta_s(h_emb, row_idx_simple, geom)
            anchor_s = float(case.anchor_tvt) + float(case.anchor_z)
            true_delta_s = ((torch.from_numpy(case.true_tvt[rows_np]).to(device) + torch.from_numpy(case.h_z[rows_np]).to(device)) - anchor_s) / scale_s
            structural = F.smooth_l1_loss(pred_delta_s, true_delta_s)
            loss = loss + float(args.structural_weight) * structural
        losses.append(loss)

    return torch.nan_to_num(torch.stack(losses).mean(), nan=0.0, posinf=1.0e4, neginf=0.0)


def train_case_direct_sequence_loss(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    args: argparse.Namespace,
    device: torch.device,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Train a direct TVT distribution over the typewell for sampled rows.

    Unlike the structural objectives, this loss never rewrites the target as
    TVT+Z or a residual around an anchor.  The model scores every typewell TVT
    position for each horizontal row, then receives supervision on both the
    distribution and the expected TVT trajectory.
    """

    row_idx_np = sample_training_rows(case, args.max_train_rows_per_case, rng)
    if len(row_idx_np) == 0:
        return torch.tensor(0.0, device=device)
    row_idx_np = np.sort(row_idx_np.astype(np.int64))
    b = case_static_tensors(case, device)
    h_emb = model.encode(b["h_channels"]).squeeze(0)
    t_emb = model.encode(b["t_channels"]).squeeze(0)
    t_all_np = np.arange(len(case.t_tvt), dtype=np.int64)
    t_tvt_np = np.asarray(case.t_tvt, dtype=np.float32)
    t_tvt = torch.from_numpy(t_tvt_np).to(device)
    losses = []
    pred_expect_parts = []
    true_parts = []
    tau = max(float(args.dense_target_tau_ft), 1.0)
    tvt_scale = max(float(args.direct_tvt_scale_ft), 1.0)

    for start in range(0, len(row_idx_np), max(int(args.dense_train_row_chunk), 1)):
        rows_np = row_idx_np[start : start + max(int(args.dense_train_row_chunk), 1)]
        cand = np.repeat(t_all_np[None, :], len(rows_np), axis=0)
        scalars_np = pair_scalars(case, rows_np, cand, args)
        row_idx = torch.from_numpy(np.repeat(rows_np, len(t_all_np))).to(device)
        cand_idx = torch.from_numpy(cand.reshape(-1)).to(device)
        scalars = torch.from_numpy(scalars_np.reshape(-1, scalars_np.shape[-1])).to(device)
        scores = model.score_candidates(h_emb, t_emb, row_idx, cand_idx, scalars).reshape(len(rows_np), len(t_all_np))
        scores = torch.nan_to_num(scores, nan=0.0, posinf=50.0, neginf=-50.0)

        true_tvt_np = case.true_tvt[rows_np].astype(np.float32)
        true_tvt = torch.from_numpy(true_tvt_np).to(device)
        abs_err_np = np.abs(t_tvt_np[None, :] - true_tvt_np[:, None]).astype(np.float32)
        target_np = np.exp(-abs_err_np / tau).astype(np.float32)
        target_np = target_np / np.maximum(target_np.sum(axis=1, keepdims=True), 1e-8)
        target = torch.from_numpy(target_np).to(device)
        abs_err = torch.from_numpy(abs_err_np).to(device)

        log_prob = F.log_softmax(scores, dim=1)
        prob = torch.exp(log_prob)
        pred_expect = (prob * t_tvt[None, :]).sum(dim=1)
        ce = -(target * log_prob).sum(dim=1).mean()
        expected_abs = (prob * abs_err).sum(dim=1).mean() / max(float(args.expected_abs_scale), 1.0)
        expect_huber = F.smooth_l1_loss((pred_expect - true_tvt) / tvt_scale, torch.zeros_like(true_tvt))
        losses.append(
            ce
            + float(args.expected_abs_weight) * expected_abs
            + float(args.direct_expect_weight) * expect_huber
        )
        pred_expect_parts.append(pred_expect)
        true_parts.append(true_tvt)

    loss = torch.stack(losses).mean()
    pred_seq = torch.cat(pred_expect_parts, dim=0)
    true_seq = torch.cat(true_parts, dim=0)
    if len(row_idx_np) > 2 and float(args.direct_slope_weight) > 0:
        pred_d = pred_seq[1:] - pred_seq[:-1]
        true_d = true_seq[1:] - true_seq[:-1]
        loss = loss + float(args.direct_slope_weight) * F.smooth_l1_loss(
            pred_d / tvt_scale,
            true_d / tvt_scale,
        )
    if len(row_idx_np) > 3 and float(args.direct_curvature_weight) > 0:
        pred_dd = pred_seq[2:] - 2.0 * pred_seq[1:-1] + pred_seq[:-2]
        true_dd = true_seq[2:] - 2.0 * true_seq[1:-1] + true_seq[:-2]
        loss = loss + float(args.direct_curvature_weight) * F.smooth_l1_loss(
            pred_dd / tvt_scale,
            true_dd / tvt_scale,
        )

    return torch.nan_to_num(loss, nan=0.0, posinf=1.0e4, neginf=0.0)


def train_case_direct_sequence_refined_loss(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    args: argparse.Namespace,
    device: torch.device,
    rng: np.random.Generator,
) -> torch.Tensor:
    row_idx_np = sample_training_rows(case, args.max_train_rows_per_case, rng)
    if len(row_idx_np) == 0:
        return torch.tensor(0.0, device=device)
    row_idx_np = np.sort(row_idx_np.astype(np.int64))
    b = case_static_tensors(case, device)
    h_emb = model.encode(b["h_channels"]).squeeze(0)
    t_emb = model.encode(b["t_channels"]).squeeze(0)
    scores = dense_score_matrix_for_rows(
        model,
        case,
        h_emb,
        t_emb,
        row_idx_np,
        args,
        device,
        row_chunk=args.dense_train_row_chunk,
        t_chunk=args.val_t_chunk,
    )
    scores = model.refine_sequence_scores(scores)

    t_tvt_np = np.asarray(case.t_tvt, dtype=np.float32)
    true_tvt_np = case.true_tvt[row_idx_np].astype(np.float32)
    abs_err_np = np.abs(t_tvt_np[None, :] - true_tvt_np[:, None]).astype(np.float32)
    tau = max(float(args.dense_target_tau_ft), 1.0)
    target_np = np.exp(-abs_err_np / tau).astype(np.float32)
    target_np = target_np / np.maximum(target_np.sum(axis=1, keepdims=True), 1e-8)

    target = torch.from_numpy(target_np).to(device)
    abs_err = torch.from_numpy(abs_err_np).to(device)
    true_tvt = torch.from_numpy(true_tvt_np).to(device)
    t_tvt = torch.from_numpy(t_tvt_np).to(device)
    log_prob = F.log_softmax(scores, dim=1)
    prob = torch.exp(log_prob)
    pred_expect = (prob * t_tvt[None, :]).sum(dim=1)

    tvt_scale = max(float(args.direct_tvt_scale_ft), 1.0)
    ce = -(target * log_prob).sum(dim=1).mean()
    expected_abs = (prob * abs_err).sum(dim=1).mean() / max(float(args.expected_abs_scale), 1.0)
    expect_huber = F.smooth_l1_loss((pred_expect - true_tvt) / tvt_scale, torch.zeros_like(true_tvt))
    loss = ce + float(args.expected_abs_weight) * expected_abs + float(args.direct_expect_weight) * expect_huber

    if float(args.direct_entropy_weight) > 0:
        entropy = -(prob * log_prob).sum(dim=1).mean() / math.log(max(scores.shape[1], 2))
        loss = loss + float(args.direct_entropy_weight) * entropy
    if len(row_idx_np) > 2 and float(args.direct_slope_weight) > 0:
        pred_d = pred_expect[1:] - pred_expect[:-1]
        true_d = true_tvt[1:] - true_tvt[:-1]
        loss = loss + float(args.direct_slope_weight) * F.smooth_l1_loss(
            pred_d / tvt_scale,
            true_d / tvt_scale,
        )
    if len(row_idx_np) > 3 and float(args.direct_curvature_weight) > 0:
        pred_dd = pred_expect[2:] - 2.0 * pred_expect[1:-1] + pred_expect[:-2]
        true_dd = true_tvt[2:] - 2.0 * true_tvt[1:-1] + true_tvt[:-2]
        loss = loss + float(args.direct_curvature_weight) * F.smooth_l1_loss(
            pred_dd / tvt_scale,
            true_dd / tvt_scale,
        )
    return torch.nan_to_num(loss, nan=0.0, posinf=1.0e4, neginf=0.0)


def train_case_curve_parametric_loss(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    args: argparse.Namespace,
    device: torch.device,
    rng: np.random.Generator,
) -> torch.Tensor:
    row_idx_np = sample_training_rows(case, args.max_train_rows_per_case, rng)
    if len(row_idx_np) == 0:
        return torch.tensor(0.0, device=device)
    row_idx_np = np.sort(row_idx_np.astype(np.int64))
    b = case_static_tensors(case, device)
    h_emb = model.encode(b["h_channels"]).squeeze(0)
    t_emb = model.encode(b["t_channels"]).squeeze(0)
    pred_tvt, ctrl, _ = predict_parametric_curve(model, case, h_emb, t_emb, row_idx_np, args, device)

    true_tvt = torch.from_numpy(case.true_tvt[row_idx_np].astype(np.float32)).to(device)
    scale = max(float(args.curve_loss_scale_ft), 1.0)
    loss = F.smooth_l1_loss((pred_tvt - true_tvt) / scale, torch.zeros_like(true_tvt))

    visible_np = np.flatnonzero(np.isfinite(case.h_tvt_input))
    if len(visible_np) > 0 and float(args.curve_anchor_weight) > 0:
        if int(args.curve_visible_stride) > 1:
            visible_np = visible_np[:: int(args.curve_visible_stride)]
        if len(visible_np) > 0 and visible_np[-1] != np.flatnonzero(np.isfinite(case.h_tvt_input))[-1]:
            visible_np = np.unique(np.concatenate([visible_np, np.flatnonzero(np.isfinite(case.h_tvt_input))[-1:]])).astype(np.int64)
        pred_vis, _, _ = predict_parametric_curve(model, case, h_emb, t_emb, visible_np, args, device)
        true_vis = torch.from_numpy(case.h_tvt_input[visible_np].astype(np.float32)).to(device)
        loss = loss + float(args.curve_anchor_weight) * F.smooth_l1_loss(
            (pred_vis - true_vis) / scale,
            torch.zeros_like(true_vis),
        )

    if ctrl.numel() > 1 and float(args.curve_smooth_weight) > 0:
        d = ctrl[1:] - ctrl[:-1]
        loss = loss + float(args.curve_smooth_weight) * torch.mean((d / scale).pow(2))
    if ctrl.numel() > 2 and float(args.curve_curv_weight) > 0:
        dd = ctrl[2:] - 2.0 * ctrl[1:-1] + ctrl[:-2]
        loss = loss + float(args.curve_curv_weight) * torch.mean((dd / scale).pow(2))
    if float(args.curve_bounds_weight) > 0:
        lo = float(np.nanmin(case.t_tvt))
        hi = float(np.nanmax(case.t_tvt))
        below = F.relu(torch.full_like(ctrl, lo) - ctrl)
        above = F.relu(ctrl - torch.full_like(ctrl, hi))
        loss = loss + float(args.curve_bounds_weight) * torch.mean(((below + above) / scale).pow(2))

    if float(args.curve_emission_weight) > 0:
        score_rows_np = row_idx_np
        scores = dense_score_matrix_for_rows(
            model,
            case,
            h_emb,
            t_emb,
            score_rows_np,
            args,
            device,
            row_chunk=args.dense_train_row_chunk,
            t_chunk=args.val_t_chunk,
        )
        if bool(args.curve_use_refiner):
            scores = model.refine_sequence_scores(scores)
        scores = (scores - scores.mean(dim=1, keepdim=True)) / scores.std(dim=1, keepdim=True).clamp_min(1e-3)
        t_tvt = torch.from_numpy(case.t_tvt.astype(np.float32)).to(device)
        emission = interpolate_score_matrix_by_tvt(scores, t_tvt, pred_tvt)
        loss = loss - float(args.curve_emission_weight) * emission.mean()

    return torch.nan_to_num(loss, nan=0.0, posinf=1.0e4, neginf=0.0)


def train_case_structural_loss(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    args: argparse.Namespace,
    device: torch.device,
    rng: np.random.Generator,
) -> torch.Tensor:
    row_idx_np = sample_training_rows(case, args.max_train_rows_per_case, rng)
    if len(row_idx_np) == 0:
        return torch.tensor(0.0, device=device)
    b = case_static_tensors(case, device)
    h_emb = model.encode(b["h_channels"]).squeeze(0)
    row_idx = torch.from_numpy(row_idx_np).to(device)
    geom = torch.from_numpy(row_geom_scalars(case, row_idx_np)).to(device)
    pred_delta_s = model.predict_structural_delta_s(h_emb, row_idx, geom)

    anchor_s = float(case.anchor_tvt) + float(case.anchor_z)
    scale_s = max(float(args.structural_scale_ft), 1.0)
    true_s = torch.from_numpy((case.true_tvt[row_idx_np] + case.h_z[row_idx_np]).astype(np.float32)).to(device)
    true_delta_s = (true_s - anchor_s) / scale_s
    loss = F.smooth_l1_loss(pred_delta_s, true_delta_s)

    if float(args.structural_smooth_weight) > 0 and len(row_idx_np) > 2:
        order = np.argsort(row_idx_np)
        pred_sorted = pred_delta_s[torch.from_numpy(order).to(device)]
        true_sorted = true_delta_s[torch.from_numpy(order).to(device)]
        pred_d = pred_sorted[1:] - pred_sorted[:-1]
        true_d = true_sorted[1:] - true_sorted[:-1]
        loss = loss + float(args.structural_smooth_weight) * F.smooth_l1_loss(pred_d, true_d)

    return torch.nan_to_num(loss, nan=0.0, posinf=1.0e4, neginf=0.0)


def train_case_structural_residual_loss(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    args: argparse.Namespace,
    device: torch.device,
    rng: np.random.Generator,
) -> torch.Tensor:
    if int(getattr(args, "_current_epoch", 0)) <= int(args.structural_warmup_epochs):
        return train_case_structural_loss(model, case, args, device, rng)

    row_idx_np = sample_training_rows(case, args.max_train_rows_per_case, rng)
    if len(row_idx_np) == 0:
        return torch.tensor(0.0, device=device)
    b = case_static_tensors(case, device)
    h_emb = model.encode(b["h_channels"]).squeeze(0)
    t_emb = model.encode(b["t_channels"]).squeeze(0)

    row_idx = torch.from_numpy(row_idx_np).to(device)
    geom = torch.from_numpy(row_geom_scalars(case, row_idx_np)).to(device)
    pred_delta_s = model.predict_structural_delta_s(h_emb, row_idx, geom)

    anchor_s = float(case.anchor_tvt) + float(case.anchor_z)
    structural_scale = max(float(args.structural_scale_ft), 1.0)
    residual_scale = max(float(args.residual_scale_ft), 1.0)
    final_scale = max(float(args.final_scale_ft), 1.0)

    h_z = torch.from_numpy(case.h_z[row_idx_np]).to(device)
    true_tvt = torch.from_numpy(case.true_tvt[row_idx_np].astype(np.float32)).to(device)
    true_s = true_tvt + h_z
    true_delta_s = (true_s - anchor_s) / structural_scale

    pred_s = anchor_s + pred_delta_s * structural_scale
    pred_tvt_struct = pred_s - h_z
    residual = model.predict_tvt_residual(
        h_emb=h_emb,
        t_emb=t_emb,
        row_idx=row_idx,
        geom=geom,
        t_tvt=b["t_tvt"],
        coarse_tvt=pred_tvt_struct.detach(),
        anchor_tvt=float(case.anchor_tvt),
        residual_scale_ft=residual_scale,
    )
    pred_tvt_final = pred_tvt_struct + residual

    final_loss = F.smooth_l1_loss((pred_tvt_final - true_tvt) / final_scale, torch.zeros_like(true_tvt))
    structural_loss = F.smooth_l1_loss(pred_delta_s, true_delta_s)
    structural_weight = 0.0 if bool(getattr(args, "_structure_frozen", False)) else float(args.structural_weight)
    residual_loss = final_loss + structural_weight * structural_loss

    if len(row_idx_np) > 2 and (float(args.final_smooth_weight) > 0 or float(args.residual_smooth_weight) > 0):
        order_np = np.argsort(row_idx_np)
        order = torch.from_numpy(order_np).to(device)
        pred_final_sorted = pred_tvt_final[order]
        true_sorted = true_tvt[order]
        residual_sorted = residual[order]
        if float(args.final_smooth_weight) > 0:
            pred_d = pred_final_sorted[1:] - pred_final_sorted[:-1]
            true_d = true_sorted[1:] - true_sorted[:-1]
            residual_loss = residual_loss + float(args.final_smooth_weight) * F.smooth_l1_loss(
                pred_d / final_scale,
                true_d / final_scale,
            )
        if float(args.residual_smooth_weight) > 0:
            res_d = residual_sorted[1:] - residual_sorted[:-1]
            residual_loss = residual_loss + float(args.residual_smooth_weight) * F.smooth_l1_loss(
                res_d / residual_scale,
                torch.zeros_like(res_d),
            )

    return torch.nan_to_num(residual_loss, nan=0.0, posinf=1.0e4, neginf=0.0)


def train_case_loss(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    args: argparse.Namespace,
    device: torch.device,
    rng: np.random.Generator,
) -> torch.Tensor:
    if str(args.loss_mode) in {"structural_residual", "structural_residual_frozen"}:
        return train_case_structural_residual_loss(model, case, args, device, rng)
    if str(args.loss_mode) == "structural":
        return train_case_structural_loss(model, case, args, device, rng)
    if str(args.loss_mode) == "curve_parametric":
        return train_case_curve_parametric_loss(model, case, args, device, rng)
    if str(args.loss_mode) == "direct_sequence_refined":
        return train_case_direct_sequence_refined_loss(model, case, args, device, rng)
    if str(args.loss_mode) == "direct_sequence":
        return train_case_direct_sequence_loss(model, case, args, device, rng)
    if str(args.loss_mode) == "dense":
        return train_case_dense_loss(model, case, args, device, rng)
    return train_case_candidate_loss(model, case, args, device, rng)


@torch.no_grad()
def score_case_rows(
    model: DenseStratigraphicAligner,
    case: DenseCase,
    row_idx_np: np.ndarray,
    device: torch.device,
    row_chunk: int,
    t_chunk: int,
    args: argparse.Namespace,
) -> pd.DataFrame:
    if len(row_idx_np) == 0:
        return pd.DataFrame()
    model.eval()
    b = case_static_tensors(case, device)
    h_emb = model.encode(b["h_channels"]).squeeze(0)
    do_dense_eval = bool(args.eval_dense) or bool(args.decode_pf) or bool(args.decode_curve)
    do_residual_eval = str(args.loss_mode) in {"structural_residual", "structural_residual_frozen"}
    do_struct_eval = (
        str(args.loss_mode) in {"structural", "structural_residual", "structural_residual_frozen"}
        or float(args.structural_weight) > 0
        or bool(getattr(args, "eval_structural", False))
    )
    t_emb = model.encode(b["t_channels"]).squeeze(0) if (do_dense_eval or do_residual_eval) else None
    rows = []
    score_blocks = []
    pf_backend = str(args.pf_backend)
    use_torch_pf = bool(args.decode_pf) and do_dense_eval and (pf_backend == "torch" or (pf_backend == "auto" and device.type == "cuda"))
    t_all = np.arange(len(case.t_tvt), dtype=np.int64)
    t_tvt = torch.from_numpy(case.t_tvt).to(device)
    if str(args.loss_mode) == "curve_parametric":
        eval_rows_np = np.asarray(row_idx_np, dtype=np.int64)
        if t_emb is None:
            t_emb = model.encode(b["t_channels"]).squeeze(0)
        pred_curve, ctrl, _ = predict_parametric_curve(model, case, h_emb, t_emb, eval_rows_np, args, device)
        true = torch.from_numpy(case.true_tvt[eval_rows_np].astype(np.float32)).to(device)
        curve_abs = torch.abs(pred_curve - true)
        ctrl_d = ctrl[1:] - ctrl[:-1] if ctrl.numel() > 1 else torch.zeros(0, device=device)
        ctrl_dd = ctrl[2:] - 2.0 * ctrl[1:-1] + ctrl[:-2] if ctrl.numel() > 2 else torch.zeros(0, device=device)
        curve_loss = float(F.smooth_l1_loss((pred_curve - true) / max(float(args.curve_loss_scale_ft), 1.0), torch.zeros_like(true)).detach().cpu())
        rows = []
        for i, ridx in enumerate(eval_rows_np):
            pred_v = float(pred_curve[i].detach().cpu())
            true_v = float(case.true_tvt[ridx])
            rows.append(
                {
                    "well_id": case.well_id,
                    "row_index": int(ridx),
                    "MD": float(case.h_md[ridx]),
                    "TVT_true": true_v,
                    "TVT_pred_top1": float("nan"),
                    "TVT_pred_expect": float("nan"),
                    "TVT_pred_curve": pred_v,
                    "TVT_pred_struct": float("nan"),
                    "TVT_pred_final": float("nan"),
                    "S_true": float(case.true_tvt[ridx] + case.h_z[ridx]),
                    "S_pred_struct": float("nan"),
                    "residual_pred": float("nan"),
                    "top1_abs": float("nan"),
                    "expect_abs": float("nan"),
                    "curve_abs": float(curve_abs[i].detach().cpu()),
                    "curve_loss": curve_loss,
                    "struct_abs": float("nan"),
                    "final_abs": float("nan"),
                    "expected_abs_proxy": float("nan"),
                    "tvt_expect_std": float("nan"),
                    "curve_control_std": float(ctrl.detach().float().std().cpu()),
                    "curve_control_slope_std": float(ctrl_d.detach().float().std().cpu()) if ctrl_d.numel() else 0.0,
                    "curve_control_curv_std": float(ctrl_dd.detach().float().std().cpu()) if ctrl_dd.numel() else 0.0,
                    "eval_mask": bool(case.eval_mask[ridx]),
                }
            )
        return pd.DataFrame(rows)
    if do_dense_eval and str(args.loss_mode) == "direct_sequence_refined":
        eval_rows_np = np.asarray(row_idx_np, dtype=np.int64)
        score_rows_np = visible_curve_rows(case, eval_rows_np, args) if bool(args.decode_curve) else eval_rows_np
        score_matrix = dense_score_matrix_for_rows(
            model,
            case,
            h_emb,
            t_emb,
            score_rows_np,
            args,
            device,
            row_chunk=row_chunk,
            t_chunk=t_chunk,
        )
        score_matrix = model.refine_sequence_scores(score_matrix)
        eval_pos_np = np.searchsorted(score_rows_np, eval_rows_np)
        eval_pos = torch.from_numpy(eval_pos_np.astype(np.int64)).to(device)
        eval_score_matrix = score_matrix[eval_pos]
        true = torch.from_numpy(case.true_tvt[eval_rows_np]).to(device)
        prob = torch.softmax(eval_score_matrix, dim=1)
        pred_tvt_expect = (prob * t_tvt[None, :]).sum(dim=1)
        selected_idx = eval_score_matrix.argmax(dim=1)
        pred_tvt = t_tvt[selected_idx]
        err = torch.abs(pred_tvt - true)
        abs_err_all = torch.abs(t_tvt[None, :] - true[:, None])
        exp_abs_proxy = (prob * abs_err_all).sum(dim=1)
        tvt_var = (prob * (t_tvt[None, :] - pred_tvt_expect[:, None]).pow(2)).sum(dim=1)
        tvt_std = torch.sqrt(torch.clamp(tvt_var, min=0.0))

        curve_pred = np.full(len(eval_rows_np), np.nan, dtype=np.float32)
        curve_loss = float("nan")
        if bool(args.decode_curve):
            decoded = decode_parametric_curve(case, score_rows_np, score_matrix, args, device)
            curve_all = np.asarray(decoded["curve_tvt"], dtype=np.float32)
            curve_pred = curve_all[eval_pos_np].astype(np.float32)
            curve_loss = float(decoded["curve_loss"])

        geom = torch.from_numpy(row_geom_scalars(case, eval_rows_np)).to(device)
        row_idx_simple = torch.from_numpy(eval_rows_np).to(device)
        if do_struct_eval:
            pred_delta_s = model.predict_structural_delta_s(h_emb, row_idx_simple, geom)
            pred_s = (float(case.anchor_tvt) + float(case.anchor_z)) + pred_delta_s * float(args.structural_scale_ft)
            pred_tvt_s = pred_s - torch.from_numpy(case.h_z[eval_rows_np]).to(device)
        else:
            pred_s = torch.full_like(true, float("nan"))
            pred_tvt_s = torch.full_like(true, float("nan"))
        residual = torch.full_like(true, float("nan"))
        pred_tvt_final = torch.full_like(true, float("nan"))

        for i, ridx in enumerate(eval_rows_np):
            rows.append(
                {
                    "well_id": case.well_id,
                    "row_index": int(ridx),
                    "MD": float(case.h_md[ridx]),
                    "TVT_true": float(case.true_tvt[ridx]),
                    "TVT_pred_top1": float(pred_tvt[i].detach().cpu()),
                    "TVT_pred_expect": float(pred_tvt_expect[i].detach().cpu()),
                    "TVT_pred_curve": float(curve_pred[i]),
                    "TVT_pred_struct": float(pred_tvt_s[i].detach().cpu()),
                    "TVT_pred_final": float(pred_tvt_final[i].detach().cpu()),
                    "S_true": float(case.true_tvt[ridx] + case.h_z[ridx]),
                    "S_pred_struct": float(pred_s[i].detach().cpu()),
                    "residual_pred": float(residual[i].detach().cpu()),
                    "top1_abs": float(err[i].detach().cpu()),
                    "expect_abs": float(abs(float(pred_tvt_expect[i].detach().cpu()) - float(case.true_tvt[ridx]))),
                    "curve_abs": float(abs(float(curve_pred[i]) - float(case.true_tvt[ridx]))),
                    "curve_loss": float(curve_loss),
                    "struct_abs": float(abs(float(pred_tvt_s[i].detach().cpu()) - float(case.true_tvt[ridx]))),
                    "final_abs": float(abs(float(pred_tvt_final[i].detach().cpu()) - float(case.true_tvt[ridx]))),
                    "expected_abs_proxy": float(exp_abs_proxy[i].detach().cpu()),
                    "tvt_expect_std": float(tvt_std[i].detach().cpu()),
                    "eval_mask": bool(case.eval_mask[ridx]),
                }
            )
        out = pd.DataFrame(rows)
        if bool(args.decode_pf) and len(out) > 0:
            if use_torch_pf:
                pf = particle_filter_decode_scores_torch(case, eval_rows_np, eval_score_matrix.detach().float(), args, device)
            else:
                pf = particle_filter_decode_scores(case, eval_rows_np, eval_score_matrix.detach().float().cpu().numpy().astype(np.float32), args)
            pred_col = f"pf_{args.pf_output}_tvt"
            if args.pf_output == "mean":
                pred = pf["pf_mean"]
            elif args.pf_output == "map":
                pred = pf["pf_map"]
            else:
                pred = pf["pf_median"]
            out["TVT_pred_pf"] = pred.astype(float)
            out[pred_col] = pred.astype(float)
            out["pf_abs"] = np.abs(out["TVT_pred_pf"].to_numpy(float) - out["TVT_true"].to_numpy(float))
            out["pf_ess"] = pf["pf_ess"].astype(float)
            out["pf_spread"] = pf["pf_spread"].astype(float)
        return out
    for start in range(0, len(row_idx_np), int(row_chunk)):
        row_part_np = row_idx_np[start : start + int(row_chunk)]
        best_scores = []
        best_idx = []
        prob_mass_num = []
        prob_mass_den = []
        chunk_score_parts = []
        true = torch.from_numpy(case.true_tvt[row_part_np]).to(device)
        if do_dense_eval:
            for t0 in range(0, len(t_all), int(t_chunk)):
                cand_np = t_all[t0 : t0 + int(t_chunk)]
                cand = np.repeat(cand_np[None, :], len(row_part_np), axis=0)
                scalars_np = pair_scalars(case, row_part_np, cand, args)
                row_idx = torch.from_numpy(np.repeat(row_part_np, len(cand_np))).to(device)
                cand_idx = torch.from_numpy(cand.reshape(-1)).to(device)
                scalars = torch.from_numpy(scalars_np.reshape(-1, scalars_np.shape[-1])).to(device)
                scores = model.score_candidates(h_emb, t_emb, row_idx, cand_idx, scalars).reshape(len(row_part_np), len(cand_np))
                scores = torch.nan_to_num(scores, nan=0.0, posinf=50.0, neginf=-50.0)
                chunk_score_parts.append(scores.detach().float())
                vals, loc = scores.max(dim=1)
                best_scores.append(vals)
                best_idx.append(torch.from_numpy(cand_np).to(device)[loc])
                prob_mass_den.append(torch.ones(len(row_part_np), device=device))
            all_best_scores = torch.stack(best_scores, dim=1)
            chunk_choice = all_best_scores.argmax(dim=1)
            selected_idx = torch.stack(best_idx, dim=1).gather(1, chunk_choice[:, None]).squeeze(1)
            all_scores = torch.cat(chunk_score_parts, dim=1)
            prob = torch.softmax(all_scores, dim=1)
            pred_tvt_expect = (prob * t_tvt[None, :]).sum(dim=1)
            abs_err_all = torch.abs(t_tvt[None, :] - true[:, None])
            exp_abs_proxy = (prob * abs_err_all).sum(dim=1)
            tvt_var = (prob * (t_tvt[None, :] - pred_tvt_expect[:, None]).pow(2)).sum(dim=1)
            tvt_std = torch.sqrt(torch.clamp(tvt_var, min=0.0))
            pred_tvt = t_tvt[selected_idx]
            err = torch.abs(pred_tvt - true)
        else:
            pred_tvt = torch.full_like(true, float("nan"))
            pred_tvt_expect = torch.full_like(true, float("nan"))
            err = torch.full_like(true, float("nan"))
            exp_abs_proxy = torch.full_like(true, float("nan"))
            tvt_std = torch.full_like(true, float("nan"))
        geom = torch.from_numpy(row_geom_scalars(case, row_part_np)).to(device)
        row_idx_simple = torch.from_numpy(row_part_np).to(device)
        if do_struct_eval:
            pred_delta_s = model.predict_structural_delta_s(h_emb, row_idx_simple, geom)
            pred_s = (float(case.anchor_tvt) + float(case.anchor_z)) + pred_delta_s * float(args.structural_scale_ft)
            pred_tvt_s = pred_s - torch.from_numpy(case.h_z[row_part_np]).to(device)
        else:
            pred_s = torch.full_like(true, float("nan"))
            pred_tvt_s = torch.full_like(true, float("nan"))
        if do_residual_eval:
            residual = model.predict_tvt_residual(
                h_emb=h_emb,
                t_emb=t_emb,
                row_idx=row_idx_simple,
                geom=geom,
                t_tvt=b["t_tvt"],
                coarse_tvt=pred_tvt_s,
                anchor_tvt=float(case.anchor_tvt),
                residual_scale_ft=max(float(args.residual_scale_ft), 1.0),
            )
            pred_tvt_final = pred_tvt_s + residual
        else:
            residual = torch.full_like(pred_tvt_s, float("nan"))
            pred_tvt_final = torch.full_like(pred_tvt_s, float("nan"))
        if bool(args.decode_pf) and do_dense_eval:
            if use_torch_pf:
                score_blocks.append(torch.cat(chunk_score_parts, dim=1))
            else:
                score_blocks.append(torch.cat(chunk_score_parts, dim=1).cpu().numpy().astype(np.float32))
        for i, ridx in enumerate(row_part_np):
            rows.append(
                {
                    "well_id": case.well_id,
                    "row_index": int(ridx),
                    "MD": float(case.h_md[ridx]),
                    "TVT_true": float(case.true_tvt[ridx]),
                    "TVT_pred_top1": float(pred_tvt[i].detach().cpu()),
                    "TVT_pred_expect": float(pred_tvt_expect[i].detach().cpu()),
                    "TVT_pred_struct": float(pred_tvt_s[i].detach().cpu()),
                    "TVT_pred_final": float(pred_tvt_final[i].detach().cpu()),
                    "S_true": float(case.true_tvt[ridx] + case.h_z[ridx]),
                    "S_pred_struct": float(pred_s[i].detach().cpu()),
                    "residual_pred": float(residual[i].detach().cpu()),
                    "top1_abs": float(err[i].detach().cpu()),
                    "expect_abs": float(abs(float(pred_tvt_expect[i].detach().cpu()) - float(case.true_tvt[ridx]))),
                    "struct_abs": float(abs(float(pred_tvt_s[i].detach().cpu()) - float(case.true_tvt[ridx]))),
                    "final_abs": float(abs(float(pred_tvt_final[i].detach().cpu()) - float(case.true_tvt[ridx]))),
                    "expected_abs_proxy": float(exp_abs_proxy[i].detach().cpu()),
                    "tvt_expect_std": float(tvt_std[i].detach().cpu()),
                    "eval_mask": bool(case.eval_mask[ridx]),
                }
            )
    out = pd.DataFrame(rows)
    if bool(args.decode_pf) and do_dense_eval and len(out) > 0:
        if use_torch_pf:
            score_matrix = torch.cat(score_blocks, dim=0)
            pf = particle_filter_decode_scores_torch(case, row_idx_np, score_matrix, args, device)
        else:
            score_matrix = np.concatenate(score_blocks, axis=0).astype(np.float32)
            pf = particle_filter_decode_scores(case, row_idx_np, score_matrix, args)
        pred_col = f"pf_{args.pf_output}_tvt"
        if args.pf_output == "mean":
            pred = pf["pf_mean"]
        elif args.pf_output == "map":
            pred = pf["pf_map"]
        else:
            pred = pf["pf_median"]
        out["TVT_pred_pf"] = pred.astype(float)
        out[pred_col] = pred.astype(float)
        out["pf_abs"] = np.abs(out["TVT_pred_pf"].to_numpy(float) - out["TVT_true"].to_numpy(float))
        out["pf_ess"] = pf["pf_ess"].astype(float)
        out["pf_spread"] = pf["pf_spread"].astype(float)
    return out


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if not m.any():
        return float("nan")
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def summarize_predictions(df: pd.DataFrame) -> dict:
    if len(df) == 0:
        return {}
    top1_abs = pd.to_numeric(df["top1_abs"], errors="coerce")
    expect_abs = pd.to_numeric(df.get("expect_abs", pd.Series([], dtype=float)), errors="coerce")
    expected_abs_proxy = pd.to_numeric(df["expected_abs_proxy"], errors="coerce")
    out = {
        "n_rows": int(len(df)),
        "mean_top1_abs": float(top1_abs.mean()),
        "median_top1_abs": float(top1_abs.median()),
        "rmse_top1": rmse(df["TVT_pred_top1"], df["TVT_true"]),
        "mean_expect_abs": float(expect_abs.mean()) if len(expect_abs) else float("nan"),
        "median_expect_abs": float(expect_abs.median()) if len(expect_abs) else float("nan"),
        "rmse_expect": rmse(df["TVT_pred_expect"], df["TVT_true"]) if "TVT_pred_expect" in df.columns else float("nan"),
        "mean_tvt_expect_std": float(pd.to_numeric(df.get("tvt_expect_std", pd.Series([], dtype=float)), errors="coerce").mean()),
        "mean_expected_abs_proxy": float(expected_abs_proxy.mean()),
    }
    if "TVT_pred_struct" in df.columns:
        out.update(
            {
                "mean_struct_abs": float(df["struct_abs"].mean()),
                "median_struct_abs": float(df["struct_abs"].median()),
                "rmse_struct": rmse(df["TVT_pred_struct"], df["TVT_true"]),
                "rmse_s_struct": rmse(df["S_pred_struct"], df["S_true"]),
            }
        )
    if "TVT_pred_final" in df.columns:
        out.update(
            {
                "mean_final_abs": float(df["final_abs"].mean()),
                "median_final_abs": float(df["final_abs"].median()),
                "rmse_final": rmse(df["TVT_pred_final"], df["TVT_true"]),
                "mean_residual_pred": float(pd.to_numeric(df["residual_pred"], errors="coerce").mean()),
                "std_residual_pred": float(pd.to_numeric(df["residual_pred"], errors="coerce").std()),
            }
        )
    if "TVT_pred_curve" in df.columns:
        curve_abs = pd.to_numeric(df["curve_abs"], errors="coerce")
        out.update(
            {
                "mean_curve_abs": float(curve_abs.mean()),
                "median_curve_abs": float(curve_abs.median()),
                "rmse_curve": rmse(df["TVT_pred_curve"], df["TVT_true"]),
                "mean_curve_loss": float(pd.to_numeric(df.get("curve_loss", pd.Series([], dtype=float)), errors="coerce").mean()),
            }
        )
    if "well_id" in df.columns:
        per = df.groupby("well_id").apply(lambda g: rmse(g["TVT_pred_top1"], g["TVT_true"])).rename("rmse")
        out["mean_per_well_rmse"] = float(per.mean())
        out["median_per_well_rmse"] = float(per.median())
        out["n_wells"] = int(len(per))
        if "TVT_pred_expect" in df.columns:
            per_e = df.groupby("well_id").apply(lambda g: rmse(g["TVT_pred_expect"], g["TVT_true"])).rename("rmse_expect")
            out["mean_per_well_rmse_expect"] = float(per_e.mean())
            out["median_per_well_rmse_expect"] = float(per_e.median())
        if "TVT_pred_struct" in df.columns:
            per_s = df.groupby("well_id").apply(lambda g: rmse(g["TVT_pred_struct"], g["TVT_true"])).rename("rmse_struct")
            out["mean_per_well_rmse_struct"] = float(per_s.mean())
            out["median_per_well_rmse_struct"] = float(per_s.median())
        if "TVT_pred_final" in df.columns:
            per_f = df.groupby("well_id").apply(lambda g: rmse(g["TVT_pred_final"], g["TVT_true"])).rename("rmse_final")
            out["mean_per_well_rmse_final"] = float(per_f.mean())
            out["median_per_well_rmse_final"] = float(per_f.median())
        if "TVT_pred_curve" in df.columns:
            per_c = df.groupby("well_id").apply(lambda g: rmse(g["TVT_pred_curve"], g["TVT_true"])).rename("rmse_curve")
            out["mean_per_well_rmse_curve"] = float(per_c.mean())
            out["median_per_well_rmse_curve"] = float(per_c.median())
    if "TVT_pred_pf" in df.columns:
        out.update(
            {
                "mean_pf_abs": float(df["pf_abs"].mean()),
                "median_pf_abs": float(df["pf_abs"].median()),
                "rmse_pf": rmse(df["TVT_pred_pf"], df["TVT_true"]),
                "mean_pf_ess": float(df["pf_ess"].mean()),
                "median_pf_spread": float(df["pf_spread"].median()),
            }
        )
        if "well_id" in df.columns:
            per_pf = df.groupby("well_id").apply(lambda g: rmse(g["TVT_pred_pf"], g["TVT_true"])).rename("rmse_pf")
            out["mean_per_well_rmse_pf"] = float(per_pf.mean())
            out["median_per_well_rmse_pf"] = float(per_pf.median())
    return out


def selection_metric(met: dict, args: argparse.Namespace) -> float:
    name = str(args.selection_metric)
    if name == "auto":
        if str(args.loss_mode) in {"structural_residual", "structural_residual_frozen"}:
            name = "rmse_final"
        elif str(args.loss_mode) == "structural":
            name = "rmse_struct"
        elif str(args.loss_mode) == "curve_parametric":
            name = "rmse_curve"
        elif str(args.loss_mode) in {"dense", "direct_sequence", "direct_sequence_refined"}:
            name = "rmse_curve" if bool(getattr(args, "decode_curve", False)) else "rmse_expect"
        else:
            name = "rmse_pf" if bool(args.decode_pf) else "rmse_top1"
    value = met.get(name)
    if value is None or not np.isfinite(float(value)):
        value = met.get("rmse_curve", met.get("rmse_expect", met.get("rmse_struct", met.get("rmse_top1", met.get("mean_top1_abs", math.inf)))))
    return float(value)


def fmt_metric(value: float | int | None) -> str:
    if value is None:
        return "nan"
    try:
        value_f = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not np.isfinite(value_f):
        return "nan"
    return f"{value_f:.2f}"


def string_array(values) -> np.ndarray:
    return np.asarray(list(values), dtype="U64")


def set_module_trainable(module: nn.Module, trainable: bool) -> None:
    for p in module.parameters():
        p.requires_grad_(bool(trainable))


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def train_model(
    train_cases: list[DenseCase],
    val_cases: list[DenseCase],
    args: argparse.Namespace,
    device: torch.device,
    progress_path: Path,
) -> tuple[DenseStratigraphicAligner, dict, pd.DataFrame]:
    model = DenseStratigraphicAligner(
        in_channels=train_cases[0].h_channels.shape[0],
        hidden=args.hidden,
        layers=args.layers,
        scalar_dim=8,
        geom_dim=7,
        curve_global_dim=12,
        curve_control_points=args.curve_control_points,
        dropout=args.dropout,
        use_bigru=bool(args.use_bigru),
        sequence_refiner_layers=args.sequence_refiner_layers,
        sequence_refiner_kind=args.sequence_refiner_kind,
    ).to(device)
    opt = torch.optim.AdamW(trainable_parameters(model), lr=args.lr, weight_decay=args.weight_decay)
    scaler = make_grad_scaler(device, bool(args.amp))
    rng = np.random.default_rng(args.seed)
    best_metric = math.inf
    best_state = None
    best_pred = pd.DataFrame()
    patience = 0
    history = []
    frozen_transition_done = False
    args._structure_frozen = False
    print(
        (
            f"[dense-aligner] start device={device} train_cases={len(train_cases)} "
            f"val_cases={len(val_cases)} hidden={args.hidden} layers={args.layers} "
            f"loss_mode={args.loss_mode} bigru={bool(args.use_bigru)} "
            f"refiner={args.sequence_refiner_kind}/{args.sequence_refiner_layers}"
        ),
        flush=True,
    )
    append_jsonl(progress_path, {"stage": "start", "train_cases": len(train_cases), "val_cases": len(val_cases), "device": str(device)})
    for epoch in range(1, args.epochs + 1):
        args._current_epoch = int(epoch)
        if (
            str(args.loss_mode) == "structural_residual_frozen"
            and not frozen_transition_done
            and int(epoch) == int(args.structural_warmup_epochs) + 1
        ):
            if best_state is not None:
                model.load_state_dict(best_state)
            set_module_trainable(model.encoder, False)
            set_module_trainable(model.structural_head, False)
            set_module_trainable(model.pair_mlp, False)
            model.temperature.requires_grad_(False)
            set_module_trainable(model.residual_head, True)
            args._structure_frozen = True
            opt = torch.optim.AdamW(trainable_parameters(model), lr=args.residual_lr, weight_decay=args.weight_decay)
            scaler = make_grad_scaler(device, bool(args.amp))
            frozen_transition_done = True
            patience = 0
            print(
                (
                    f"[dense-aligner] freeze_structure epoch={epoch} "
                    f"residual_lr={args.residual_lr:.6g} trainable_params={sum(p.numel() for p in trainable_parameters(model))}"
                ),
                flush=True,
            )
            append_jsonl(
                progress_path,
                {
                    "stage": "freeze_structure",
                    "epoch": int(epoch),
                    "residual_lr": float(args.residual_lr),
                    "best_metric_before_freeze": float(best_metric),
                },
            )
        t0 = time.perf_counter()
        model.train()
        if bool(getattr(args, "_structure_frozen", False)):
            model.encoder.eval()
            model.structural_head.eval()
            model.pair_mlp.eval()
        losses = []
        skipped = 0
        order = rng.permutation(len(train_cases))
        if args.cases_per_epoch > 0:
            order = order[: int(args.cases_per_epoch)]
        opt.zero_grad(set_to_none=True)
        for step, idx in enumerate(order, start=1):
            case = train_cases[int(idx)]
            with autocast_context(device, bool(args.amp)):
                loss = train_case_loss(model, case, args, device, rng)
                loss = loss / max(int(args.grad_accum), 1)
            if not torch.isfinite(loss):
                skipped += 1
                continue
            scaler.scale(loss).backward()
            if step % max(int(args.grad_accum), 1) == 0 or step == len(order):
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()) * max(int(args.grad_accum), 1))

        pred = evaluate_cases(model, val_cases, args, device)
        met = summarize_predictions(pred)
        metric = selection_metric(met, args)
        improved = bool(metric < best_metric)
        if improved:
            best_metric = metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_pred = pred.copy()
            patience = 0
        else:
            patience += 1
        row = {
            "stage": "epoch",
            "epoch": int(epoch),
            "train_loss": float(np.mean(losses)) if losses else np.nan,
            "metric": metric,
            "improved": improved,
            "patience": int(patience),
            "epoch_seconds": float(time.perf_counter() - t0),
            "skipped_nonfinite_cases": int(skipped),
            **met,
        }
        history.append(row)
        append_jsonl(progress_path, row)
        print(
            (
                f"[dense-aligner] epoch={epoch:03d}/{args.epochs:03d} "
                f"loss={row['train_loss']:.5f} "
                f"final_abs={fmt_metric(row.get('mean_final_abs'))} final_rmse={fmt_metric(row.get('rmse_final'))} "
                f"struct_abs={fmt_metric(row.get('mean_struct_abs'))} struct_rmse={fmt_metric(row.get('rmse_struct'))} "
                f"curve_abs={fmt_metric(row.get('mean_curve_abs'))} curve_rmse={fmt_metric(row.get('rmse_curve'))} "
                f"expect_abs={fmt_metric(row.get('mean_expect_abs'))} expect_rmse={fmt_metric(row.get('rmse_expect'))} "
                f"top1_abs={fmt_metric(row.get('mean_top1_abs'))} top1_rmse={fmt_metric(row.get('rmse_top1'))} "
                f"pf_rmse={fmt_metric(row.get('rmse_pf'))} "
                f"best={best_metric:.2f} skipped={skipped} patience={patience}/{args.patience} sec={row['epoch_seconds']:.1f}"
            ),
            flush=True,
        )
        allow_early_stop = str(args.loss_mode) != "structural_residual_frozen" or bool(frozen_transition_done)
        if allow_early_stop and patience >= int(args.patience):
            print(f"[dense-aligner] early_stop epoch={epoch} best_metric={best_metric:.4f}", flush=True)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"best_metric": float(best_metric), "history": history}, best_pred


@torch.no_grad()
def evaluate_cases(model: DenseStratigraphicAligner, cases: list[DenseCase], args: argparse.Namespace, device: torch.device) -> pd.DataFrame:
    frames = []
    model.eval()
    for case in cases:
        rows = np.flatnonzero(case.eval_mask & np.isfinite(case.true_tvt))
        if args.val_stride > 1:
            rows = rows[:: int(args.val_stride)]
        if args.max_val_rows_per_case > 0 and len(rows) > args.max_val_rows_per_case:
            rng = np.random.default_rng(args.seed + hash(case.well_id) % 100000)
            rows = np.sort(rng.choice(rows, size=int(args.max_val_rows_per_case), replace=False))
        frames.append(score_case_rows(model, case, rows.astype(np.int64), device, args.val_row_chunk, args.val_t_chunk, args))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def split_ids(ids: list[str], val_frac: float, seed: int) -> tuple[list[str], list[str]]:
    ids = list(ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * float(val_frac))))
    return sorted(ids[n_val:]), sorted(ids[:n_val])


def run_synthetic(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()
    all_cases = [synthetic_case(args, i) for i in range(int(args.synthetic_cases))]
    train_ids, val_ids = split_ids([c.well_id for c in all_cases], args.val_frac, args.seed)
    by_id = {c.well_id: c for c in all_cases}
    train_cases = [by_id[i] for i in train_ids]
    val_cases = [by_id[i] for i in val_ids]
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, info, best_pred = train_model(train_cases, val_cases, args, device, progress_path)
    final_pred = evaluate_cases(model, val_cases, args, device)
    summary = {
        "mode": "synthetic",
        "device": str(device),
        "n_train_cases": int(len(train_cases)),
        "n_val_cases": int(len(val_cases)),
        "best_eval": summarize_predictions(best_pred),
        "final_eval": summarize_predictions(final_pred),
        "train_info": info,
    }
    np.savez(
        args.out_dir / "synthetic_val_predictions.npz",
        well_id=string_array(final_pred.get("well_id", pd.Series([], dtype=str)).astype(str)),
        row_index=final_pred.get("row_index", pd.Series([], dtype=int)).to_numpy(),
        MD=final_pred.get("MD", pd.Series([], dtype=float)).to_numpy(float),
        TVT_true=final_pred.get("TVT_true", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_top1=final_pred.get("TVT_pred_top1", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_expect=final_pred.get("TVT_pred_expect", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_curve=final_pred.get("TVT_pred_curve", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_struct=final_pred.get("TVT_pred_struct", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_final=final_pred.get("TVT_pred_final", pd.Series([], dtype=float)).to_numpy(float),
        S_true=final_pred.get("S_true", pd.Series([], dtype=float)).to_numpy(float),
        S_pred_struct=final_pred.get("S_pred_struct", pd.Series([], dtype=float)).to_numpy(float),
        residual_pred=final_pred.get("residual_pred", pd.Series([], dtype=float)).to_numpy(float),
        top1_abs=final_pred.get("top1_abs", pd.Series([], dtype=float)).to_numpy(float),
        expect_abs=final_pred.get("expect_abs", pd.Series([], dtype=float)).to_numpy(float),
        curve_abs=final_pred.get("curve_abs", pd.Series([], dtype=float)).to_numpy(float),
        curve_loss=final_pred.get("curve_loss", pd.Series([], dtype=float)).to_numpy(float),
        struct_abs=final_pred.get("struct_abs", pd.Series([], dtype=float)).to_numpy(float),
        final_abs=final_pred.get("final_abs", pd.Series([], dtype=float)).to_numpy(float),
        expected_abs_proxy=final_pred.get("expected_abs_proxy", pd.Series([], dtype=float)).to_numpy(float),
        tvt_expect_std=final_pred.get("tvt_expect_std", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_pf=final_pred.get("TVT_pred_pf", pd.Series([], dtype=float)).to_numpy(float),
        pf_abs=final_pred.get("pf_abs", pd.Series([], dtype=float)).to_numpy(float),
        pf_ess=final_pred.get("pf_ess", pd.Series([], dtype=float)).to_numpy(float),
        pf_spread=final_pred.get("pf_spread", pd.Series([], dtype=float)).to_numpy(float),
    )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def load_real_cases(args: argparse.Namespace) -> list[DenseCase]:
    if args.npz_data_dir is not None:
        index_path = args.npz_data_dir / "train_index.json"
        if not index_path.exists():
            raise FileNotFoundError(f"Missing NPZ cache index: {index_path}")
        records = json.loads(index_path.read_text(encoding="utf-8"))
        if args.max_wells > 0:
            records = records[: int(args.max_wells)]
        cases = []
        t0 = time.perf_counter()
        for i, rec in enumerate(records, start=1):
            case = load_cached_real_case(rec)
            if case is not None:
                cases.append(case)
            if i % 100 == 0:
                print(f"[dense-aligner] loaded NPZ wells checked={i} usable={len(cases)} sec={time.perf_counter() - t0:.1f}", flush=True)
        print(f"[dense-aligner] loaded NPZ real cases usable={len(cases)} sec={time.perf_counter() - t0:.1f}", flush=True)
        return cases

    infos = discover_wells(args.data_root, "train")
    if args.max_wells > 0:
        infos = infos[: int(args.max_wells)]
    cases = []
    t0 = time.perf_counter()
    for i, info in enumerate(infos, start=1):
        case = load_real_case(info, args.data_root)
        if case is not None:
            cases.append(case)
        if i % 100 == 0:
            print(f"[dense-aligner] loaded real wells checked={i} usable={len(cases)} sec={time.perf_counter() - t0:.1f}", flush=True)
    print(f"[dense-aligner] loaded real cases usable={len(cases)} sec={time.perf_counter() - t0:.1f}", flush=True)
    return cases


def run_real_oof(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()
    cases = load_real_cases(args)
    ids = [c.well_id for c in cases]
    n_splits = min(int(args.folds), len(ids))
    if n_splits < 2:
        raise ValueError("Need at least two cases")
    groups = np.asarray(ids)
    all_frames = []
    fold_rows = []
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    for fold, (tr, va) in enumerate(GroupKFold(n_splits=n_splits).split(ids, groups=groups)):
        t0 = time.perf_counter()
        train_cases = [cases[i] for i in tr]
        val_cases = [cases[i] for i in va]
        print(f"[dense-aligner] fold={fold} train_cases={len(train_cases)} val_cases={len(val_cases)}", flush=True)
        model, info, best_pred = train_model(train_cases, val_cases, args, device, progress_path)
        pred = evaluate_cases(model, val_cases, args, device)
        pred["fold"] = int(fold)
        all_frames.append(pred)
        row = {"fold": int(fold), "fold_seconds": float(time.perf_counter() - t0), **summarize_predictions(pred), "best_metric": info["best_metric"]}
        fold_rows.append(row)
        pd.DataFrame(fold_rows).to_csv(args.out_dir / "real_oof_fold_metrics_partial.csv", index=False)
        (args.out_dir / "summary_partial.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        print(
            f"[dense-aligner] fold_done fold={fold} "
            f"final_rmse={fmt_metric(row.get('rmse_final'))} struct_rmse={fmt_metric(row.get('rmse_struct'))} "
            f"top1_rmse={fmt_metric(row.get('rmse_top1'))} "
            f"sec={row['fold_seconds']:.1f}",
            flush=True,
        )
    pred_df = pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()
    summary = {
        "mode": "real-oof",
        "device": str(device),
        "n_cases": int(len(cases)),
        "n_rows": int(len(pred_df)),
        "global": summarize_predictions(pred_df),
        "folds": fold_rows,
    }
    np.savez(
        args.out_dir / "real_oof_dense_predictions.npz",
        well_id=string_array(pred_df.get("well_id", pd.Series([], dtype=str)).astype(str)),
        fold=pred_df.get("fold", pd.Series([], dtype=int)).to_numpy(),
        row_index=pred_df.get("row_index", pd.Series([], dtype=int)).to_numpy(),
        MD=pred_df.get("MD", pd.Series([], dtype=float)).to_numpy(float),
        TVT_true=pred_df.get("TVT_true", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_top1=pred_df.get("TVT_pred_top1", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_expect=pred_df.get("TVT_pred_expect", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_curve=pred_df.get("TVT_pred_curve", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_struct=pred_df.get("TVT_pred_struct", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_final=pred_df.get("TVT_pred_final", pd.Series([], dtype=float)).to_numpy(float),
        S_true=pred_df.get("S_true", pd.Series([], dtype=float)).to_numpy(float),
        S_pred_struct=pred_df.get("S_pred_struct", pd.Series([], dtype=float)).to_numpy(float),
        residual_pred=pred_df.get("residual_pred", pd.Series([], dtype=float)).to_numpy(float),
        top1_abs=pred_df.get("top1_abs", pd.Series([], dtype=float)).to_numpy(float),
        expect_abs=pred_df.get("expect_abs", pd.Series([], dtype=float)).to_numpy(float),
        curve_abs=pred_df.get("curve_abs", pd.Series([], dtype=float)).to_numpy(float),
        curve_loss=pred_df.get("curve_loss", pd.Series([], dtype=float)).to_numpy(float),
        struct_abs=pred_df.get("struct_abs", pd.Series([], dtype=float)).to_numpy(float),
        final_abs=pred_df.get("final_abs", pd.Series([], dtype=float)).to_numpy(float),
        expected_abs_proxy=pred_df.get("expected_abs_proxy", pd.Series([], dtype=float)).to_numpy(float),
        tvt_expect_std=pred_df.get("tvt_expect_std", pd.Series([], dtype=float)).to_numpy(float),
        TVT_pred_pf=pred_df.get("TVT_pred_pf", pd.Series([], dtype=float)).to_numpy(float),
        pf_abs=pred_df.get("pf_abs", pd.Series([], dtype=float)).to_numpy(float),
        pf_ess=pred_df.get("pf_ess", pd.Series([], dtype=float)).to_numpy(float),
        pf_spread=pred_df.get("pf_spread", pd.Series([], dtype=float)).to_numpy(float),
    )
    pd.DataFrame(fold_rows).to_csv(args.out_dir / "real_oof_fold_metrics.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real-oof"], default="synthetic")
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--npz-data-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=CFG.SEED)
    ap.add_argument("--device", default="auto")

    ap.add_argument("--synthetic-cases", type=int, default=96)
    ap.add_argument("--synthetic-h-len", type=int, default=700)
    ap.add_argument("--synthetic-t-len", type=int, default=950)
    ap.add_argument("--synthetic-min-events", type=int, default=8)
    ap.add_argument("--synthetic-max-events", type=int, default=18)
    ap.add_argument("--synthetic-tvt-span-min", type=float, default=180.0)
    ap.add_argument("--synthetic-tvt-span-max", type=float, default=430.0)
    ap.add_argument("--synthetic-noise", type=float, default=7.0)
    ap.add_argument("--synthetic-lowfreq-noise", type=float, default=8.0)
    ap.add_argument("--synthetic-strat-residual-amp", type=float, default=0.0)
    ap.add_argument("--synthetic-gr-scale-min", type=float, default=0.85)
    ap.add_argument("--synthetic-gr-scale-max", type=float, default=1.20)
    ap.add_argument("--synthetic-missing-prob", type=float, default=0.45)
    ap.add_argument("--synthetic-max-missing-gaps", type=int, default=3)
    ap.add_argument("--synthetic-missing-min", type=int, default=25)
    ap.add_argument("--synthetic-missing-max", type=int, default=90)
    ap.add_argument("--synthetic-plateau-prob", type=float, default=0.25)
    ap.add_argument("--val-frac", type=float, default=0.20)
    ap.add_argument("--low-sigma", type=float, default=20.0)

    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--use-bigru", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument(
        "--loss-mode",
        choices=[
            "candidate",
            "dense",
            "direct_sequence",
            "direct_sequence_refined",
            "curve_parametric",
            "structural",
            "structural_residual",
            "structural_residual_frozen",
        ],
        default="candidate",
    )
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--residual-lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--candidates-per-row", type=int, default=48)
    ap.add_argument("--max-train-rows-per-case", type=int, default=256)
    ap.add_argument("--dense-train-row-chunk", type=int, default=32)
    ap.add_argument("--dense-target-tau-ft", type=float, default=8.0)
    ap.add_argument("--hard-negative-sigma", type=float, default=120.0)
    ap.add_argument("--pair-scalar-mode", choices=["anchor", "geometry"], default="anchor")
    ap.add_argument("--expected-abs-weight", type=float, default=0.35)
    ap.add_argument("--expected-abs-scale", type=float, default=60.0)
    ap.add_argument("--direct-expect-weight", type=float, default=1.0)
    ap.add_argument("--direct-slope-weight", type=float, default=0.25)
    ap.add_argument("--direct-curvature-weight", type=float, default=0.05)
    ap.add_argument("--direct-entropy-weight", type=float, default=0.0)
    ap.add_argument("--direct-tvt-scale-ft", type=float, default=40.0)
    ap.add_argument("--sequence-refiner-kind", choices=["conv", "unet"], default="conv")
    ap.add_argument("--sequence-refiner-layers", type=int, default=4)
    ap.add_argument("--structural-weight", type=float, default=0.0)
    ap.add_argument("--structural-smooth-weight", type=float, default=0.0)
    ap.add_argument("--structural-warmup-epochs", type=int, default=0)
    ap.add_argument("--structural-scale-ft", type=float, default=60.0)
    ap.add_argument("--residual-scale-ft", type=float, default=30.0)
    ap.add_argument("--final-scale-ft", type=float, default=30.0)
    ap.add_argument("--residual-smooth-weight", type=float, default=0.0)
    ap.add_argument("--final-smooth-weight", type=float, default=0.0)
    ap.add_argument("--cases-per-epoch", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--val-stride", type=int, default=8)
    ap.add_argument("--max-val-rows-per-case", type=int, default=256)
    ap.add_argument("--val-row-chunk", type=int, default=64)
    ap.add_argument("--val-t-chunk", type=int, default=1024)
    ap.add_argument("--eval-dense", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eval-structural", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--selection-metric", default="auto")

    ap.add_argument("--decode-curve", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--curve-control-points", type=int, default=32)
    ap.add_argument("--curve-iters", type=int, default=120)
    ap.add_argument("--curve-lr", type=float, default=1.5)
    ap.add_argument("--curve-visible-stride", type=int, default=4)
    ap.add_argument("--curve-init-temperature", type=float, default=1.0)
    ap.add_argument("--curve-init-visible-blend", type=float, default=0.65)
    ap.add_argument("--curve-emission-weight", type=float, default=1.0)
    ap.add_argument("--curve-anchor-weight", type=float, default=25.0)
    ap.add_argument("--curve-smooth-weight", type=float, default=0.08)
    ap.add_argument("--curve-curv-weight", type=float, default=0.35)
    ap.add_argument("--curve-bounds-weight", type=float, default=10.0)
    ap.add_argument("--curve-loss-scale-ft", type=float, default=30.0)
    ap.add_argument("--curve-head-residual-scale-ft", type=float, default=450.0)
    ap.add_argument("--curve-use-refiner", action=argparse.BooleanOptionalAction, default=False)

    ap.add_argument("--decode-pf", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--pf-backend", choices=["auto", "torch", "numpy"], default="auto")
    ap.add_argument("--pf-output", choices=["median", "mean", "map"], default="median")
    ap.add_argument("--pf-particles", type=int, default=768)
    ap.add_argument("--pf-score-temperature", type=float, default=1.0)
    ap.add_argument("--pf-init-anchor-weight", type=float, default=0.25)
    ap.add_argument("--pf-init-sigma-ft", type=float, default=90.0)
    ap.add_argument("--pf-stratified-global-init", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pf-step-sigma-ft", type=float, default=16.0)
    ap.add_argument("--pf-reference-md-step", type=float, default=8.0)
    ap.add_argument("--pf-jump-prob", type=float, default=0.015)
    ap.add_argument("--pf-jump-sigma-ft", type=float, default=90.0)
    ap.add_argument("--pf-resample-threshold", type=float, default=0.50)
    ap.add_argument("--pf-resample-jitter-ft", type=float, default=5.0)
    ap.add_argument("--pf-seed-offset", type=int, default=17011)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if str(args.loss_mode) == "structural_residual_frozen" and int(args.structural_warmup_epochs) < 1:
        raise ValueError("--loss-mode structural_residual_frozen requires --structural-warmup-epochs >= 1")
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if args.mode == "synthetic":
        run_synthetic(args)
    else:
        run_real_oof(args)


if __name__ == "__main__":
    main()
