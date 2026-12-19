#!/usr/bin/env python3
"""Synthetic GR-to-typewell denoising and alignment benchmark.

This is a controlled test for the current modeling pivot:

    horizontal GR = noisy / stretched / aliased observation of typewell GR

The target is not direct TVT regression from tabular features.  The model sees a
2D horizontal-vs-typewell matching image and must recover the latent typewell
coordinate for every horizontal MD row.  An auxiliary denoising objective asks
the predicted typewell mixture to reconstruct the clean typewell GR sampled by
the known synthetic TVT path.

The script can use real train typewell curves as clean dictionaries, then apply
synthetic geosteering-style corruptions to generate horizontal GR.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_anisotropic_unet_alignment import (  # noqa: E402
    AnisotropicUNetAligner,
    append_jsonl,
    build_matching_image,
    interp1d,
    make_typewell_signal,
    robust_z,
    smooth1d,
)
from models.probabilistic_typewell_reconstruction import (  # noqa: E402
    ReconstructionLossConfig,
    masked_mean,
    reconstruction_objective,
)
from models.typewell_matching_image import build_matching_image_torch  # noqa: E402
from models.synthetic_typewell_scenarios import (  # noqa: E402
    FAMILY_NAMES,
    ScenarioBank,
    load_scenario_bank,
    render_scenario,
    render_scenario_window,
)


def row_features_from_logits(logits: torch.Tensor, detach: bool = False) -> torch.Tensor:
    """Summarize a row-wise TVT distribution for sequence curve heads."""

    if detach:
        logits = logits.detach()
    b, h, w = logits.shape
    centered = logits - logits.mean(dim=-1, keepdim=True)
    scaled = centered / logits.std(dim=-1, keepdim=True).clamp_min(1e-4)
    probs = torch.softmax(logits, dim=-1)
    grid = torch.arange(w, device=logits.device, dtype=torch.float32)
    grid01 = grid / max(w - 1, 1)
    expected = (probs * grid01[None, None, :]).sum(dim=-1)
    var = (probs * (grid01[None, None, :] - expected[..., None]).pow(2)).sum(dim=-1)
    std = torch.sqrt(var.clamp_min(1e-9))
    top2 = torch.topk(probs, k=2, dim=-1).values
    margin = top2[..., 0] - top2[..., 1]
    entropy = -(probs * torch.log(probs.clamp_min(1e-9))).sum(dim=-1) / math.log(max(w, 2))
    argmax = torch.argmax(logits, dim=-1).float() / max(w - 1, 1)
    exp_slope_raw = expected[:, 1:] - expected[:, :-1]
    exp_slope = torch.cat([exp_slope_raw[:, :1], exp_slope_raw], dim=1) if exp_slope_raw.shape[1] else torch.zeros_like(expected)
    exp_curv_raw = exp_slope[:, 1:] - exp_slope[:, :-1]
    exp_curv = torch.cat([exp_curv_raw[:, :1], exp_curv_raw], dim=1) if exp_curv_raw.shape[1] else torch.zeros_like(expected)
    md01 = torch.linspace(0.0, 1.0, h, device=logits.device, dtype=torch.float32)[None, :].expand(b, -1)
    summary = torch.stack([expected, std, margin, entropy, argmax, exp_slope, exp_curv, md01], dim=-1)
    return torch.cat([scaled, summary], dim=-1)


def path_to_logits(path: torch.Tensor, n_tvt: int, sigma: float) -> torch.Tensor:
    """Convert a continuous TVT curve to row-wise Gaussian logits."""

    grid = torch.arange(int(n_tvt), device=path.device, dtype=path.dtype)
    sigma = max(float(sigma), 1e-3)
    return -0.5 * ((grid[None, None, :] - path[..., None]) / sigma) ** 2


def center_logits(logits: torch.Tensor) -> torch.Tensor:
    z = logits - logits.mean(dim=-1, keepdim=True)
    return z / z.std(dim=-1, keepdim=True).clamp_min(1e-4)


def soft_bound_path(path: torch.Tensor, n_tvt: int) -> torch.Tensor:
    """Keep a free curve inside the typewell grid without hard clipping."""

    span = float(max(int(n_tvt) - 1, 1))
    center = 0.5 * span
    scale = max(0.25 * span, 1.0)
    return span * torch.sigmoid((path - center) / scale)


def bspline_basis(n_md: int, n_ctrl: int, degree: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Clamped uniform B-spline basis [n_md, n_ctrl]."""

    degree = int(degree)
    n_ctrl = int(n_ctrl)
    if n_ctrl <= degree:
        raise ValueError("n_ctrl must be larger than spline degree")
    interior = n_ctrl - degree - 1
    if interior > 0:
        knots = torch.cat(
            [
                torch.zeros(degree + 1, device=device, dtype=dtype),
                torch.linspace(0.0, 1.0, interior + 2, device=device, dtype=dtype)[1:-1],
                torch.ones(degree + 1, device=device, dtype=dtype),
            ]
        )
    else:
        knots = torch.cat(
            [
                torch.zeros(degree + 1, device=device, dtype=dtype),
                torch.ones(degree + 1, device=device, dtype=dtype),
            ]
        )
    x = torch.linspace(0.0, 1.0, int(n_md), device=device, dtype=dtype)
    basis = []
    for i in range(n_ctrl):
        left = knots[i]
        right = knots[i + 1]
        b = ((x >= left) & (x < right)).to(dtype)
        if i == n_ctrl - 1:
            b = torch.where(x >= left, torch.ones_like(b), b)
        basis.append(b)
    n = torch.stack(basis, dim=1)
    for d in range(1, degree + 1):
        cols = []
        for i in range(n_ctrl):
            left_den = knots[i + d] - knots[i]
            right_den = knots[i + d + 1] - knots[i + 1]
            left = torch.zeros_like(x)
            right = torch.zeros_like(x)
            if torch.abs(left_den) > 1e-12:
                left = ((x - knots[i]) / left_den) * n[:, i]
            if i + 1 < n_ctrl and torch.abs(right_den) > 1e-12:
                right = ((knots[i + d + 1] - x) / right_den) * n[:, i + 1]
            cols.append(left + right)
        n = torch.stack(cols, dim=1)
    return n / n.sum(dim=1, keepdim=True).clamp_min(1e-8)


class SequentialLogitRefinedAligner(nn.Module):
    """U-Net local evidence plus a sequence-aware logit reranker.

    The U-Net produces row-wise P(TVT | MD) evidence.  The refiner sees the full
    TVT logit vector for each MD row plus uncertainty/moment features, then a
    bidirectional GRU adds trajectory context before producing a residual logit
    correction.  This is deliberately not an anchor-centered residual TVT model:
    the head can rerank all TVT states, but starts from the U-Net evidence.
    """

    def __init__(
        self,
        in_ch: int,
        n_tvt: int,
        base: int = 8,
        dropout: float = 0.05,
        hidden: int = 96,
        layers: int = 1,
        residual_scale: float = 0.5,
    ):
        super().__init__()
        self.backbone = AnisotropicUNetAligner(in_ch=in_ch, base=base, dropout=dropout)
        self.n_tvt = int(n_tvt)
        self.residual_scale = float(residual_scale)
        summary_dim = 8
        self.pre = nn.Sequential(
            nn.Linear(self.n_tvt + summary_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=int(layers),
            batch_first=True,
            bidirectional=True,
            dropout=dropout if int(layers) > 1 else 0.0,
        )
        self.post = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.n_tvt),
        )

    def forward_base(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def _row_features(self, logits: torch.Tensor) -> torch.Tensor:
        return row_features_from_logits(logits, detach=True)

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        raw_logits, acts = self.backbone(x, return_activations=True)
        feats = self._row_features(raw_logits.detach())
        z = self.pre(feats)
        seq, _ = self.gru(z)
        residual = self.post(seq)
        residual = residual - residual.mean(dim=-1, keepdim=True)
        logits = raw_logits + self.residual_scale * residual
        if return_activations:
            acts = dict(acts)
            acts["raw_logits"] = raw_logits
            acts["seq_residual"] = residual
            acts["logits"] = logits
            return logits, acts
        return logits


class SlopeBiGRUCurveAligner(nn.Module):
    """Local evidence encoder plus BiGRU slope integration.

    The model predicts dTVT/dMD and integrates it into a continuous curve.  The
    returned logits are a Gaussian tube around that curve, lightly reweighted by
    local U-Net evidence.  This makes the competition-style curve RMSE the
    natural validation score while retaining a probabilistic training signal.
    """

    def __init__(
        self,
        in_ch: int,
        n_tvt: int,
        base: int = 8,
        dropout: float = 0.05,
        hidden: int = 128,
        layers: int = 2,
        max_slope: float = 2.0,
        logit_sigma: float = 2.0,
        evidence_weight: float = 0.25,
    ):
        super().__init__()
        self.backbone = AnisotropicUNetAligner(in_ch=in_ch, base=base, dropout=dropout)
        self.n_tvt = int(n_tvt)
        self.max_slope = float(max_slope)
        self.logit_sigma = float(logit_sigma)
        self.evidence_weight = float(evidence_weight)
        summary_dim = self.n_tvt + 8
        self.pre = nn.Sequential(
            nn.Linear(summary_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=int(layers),
            batch_first=True,
            bidirectional=True,
            dropout=dropout if int(layers) > 1 else 0.0,
        )
        self.slope_head = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.start_head = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward_base(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def _curve_from_logits(self, raw_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = row_features_from_logits(raw_logits, detach=False)
        z = self.pre(feats)
        seq, _ = self.gru(z)
        start = (self.n_tvt - 1) * torch.sigmoid(self.start_head(seq.mean(dim=1))).squeeze(-1)
        slope = self.max_slope * torch.tanh(self.slope_head(seq).squeeze(-1))
        path = start[:, None] + torch.cumsum(slope, dim=1)
        path = soft_bound_path(path, self.n_tvt)
        return path, slope

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        raw_logits, acts = self.backbone(x, return_activations=True)
        path, slope = self._curve_from_logits(raw_logits)
        curve_logits = path_to_logits(path, self.n_tvt, self.logit_sigma)
        logits = curve_logits + self.evidence_weight * center_logits(raw_logits)
        if return_activations:
            acts = dict(acts)
            acts["raw_logits"] = raw_logits
            acts["curve_path"] = path
            acts["curve_slope"] = slope
            acts["logits"] = logits
            return logits, acts
        return logits


class BSplineCurveAligner(nn.Module):
    """Predict a clamped cubic B-spline TVT curve from the matching image."""

    def __init__(
        self,
        in_ch: int,
        n_md: int,
        n_tvt: int,
        n_ctrl: int = 32,
        base: int = 8,
        dropout: float = 0.05,
        hidden: int = 128,
        layers: int = 2,
        logit_sigma: float = 2.0,
        evidence_weight: float = 0.25,
    ):
        super().__init__()
        self.backbone = AnisotropicUNetAligner(in_ch=in_ch, base=base, dropout=dropout)
        self.n_md = int(n_md)
        self.n_tvt = int(n_tvt)
        self.n_ctrl = int(n_ctrl)
        self.logit_sigma = float(logit_sigma)
        self.evidence_weight = float(evidence_weight)
        summary_dim = self.n_tvt + 8
        self.pre = nn.Sequential(
            nn.Linear(summary_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=int(layers),
            batch_first=True,
            bidirectional=True,
            dropout=dropout if int(layers) > 1 else 0.0,
        )
        self.ctrl_head = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.n_ctrl),
        )
        basis = bspline_basis(self.n_md, self.n_ctrl, degree=3, device=torch.device("cpu"), dtype=torch.float32)
        self.register_buffer("basis", basis)

    def forward_base(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def _curve_from_logits(self, raw_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feats = row_features_from_logits(raw_logits, detach=False)
        z = self.pre(feats)
        seq, _ = self.gru(z)
        pooled = seq.mean(dim=1)
        ctrl = (self.n_tvt - 1) * torch.sigmoid(self.ctrl_head(pooled))
        path = torch.matmul(self.basis.to(device=ctrl.device, dtype=ctrl.dtype), ctrl.transpose(0, 1)).transpose(0, 1)
        return path, ctrl

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        raw_logits, acts = self.backbone(x, return_activations=True)
        path, ctrl = self._curve_from_logits(raw_logits)
        curve_logits = path_to_logits(path, self.n_tvt, self.logit_sigma)
        logits = curve_logits + self.evidence_weight * center_logits(raw_logits)
        if return_activations:
            acts = dict(acts)
            acts["raw_logits"] = raw_logits
            acts["curve_path"] = path
            acts["spline_ctrl"] = ctrl
            acts["logits"] = logits
            return logits, acts
        return logits


class ResidualSplineCurveAligner(nn.Module):
    """Coarse spline trend plus bounded local residual TVT corrections.

    A pure spline head is intentionally low-frequency and tends to miss local
    slope-regime changes.  This head keeps that stable coarse trend, then lets a
    row-wise sequence model add a small local correction.  The correction is
    bounded so the model cannot fall back to unconstrained per-row argmax noise.
    """

    def __init__(
        self,
        in_ch: int,
        n_md: int,
        n_tvt: int,
        n_ctrl: int = 32,
        base: int = 8,
        dropout: float = 0.05,
        hidden: int = 128,
        layers: int = 2,
        logit_sigma: float = 2.0,
        evidence_weight: float = 0.25,
        residual_max_bins: float = 6.0,
    ):
        super().__init__()
        self.backbone = AnisotropicUNetAligner(in_ch=in_ch, base=base, dropout=dropout)
        self.n_md = int(n_md)
        self.n_tvt = int(n_tvt)
        self.n_ctrl = int(n_ctrl)
        self.logit_sigma = float(logit_sigma)
        self.evidence_weight = float(evidence_weight)
        self.residual_max_bins = float(residual_max_bins)
        summary_dim = self.n_tvt + 8
        self.pre = nn.Sequential(
            nn.Linear(summary_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=int(layers),
            batch_first=True,
            bidirectional=True,
            dropout=dropout if int(layers) > 1 else 0.0,
        )
        self.ctrl_head = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, self.n_ctrl),
        )
        self.residual_head = nn.Sequential(
            nn.LayerNorm(2 * hidden),
            nn.Linear(2 * hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        basis = bspline_basis(self.n_md, self.n_ctrl, degree=3, device=torch.device("cpu"), dtype=torch.float32)
        self.register_buffer("basis", basis)

    def forward_base(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def _curve_from_logits(self, raw_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = row_features_from_logits(raw_logits, detach=False)
        z = self.pre(feats)
        seq, _ = self.gru(z)
        pooled = seq.mean(dim=1)
        ctrl = (self.n_tvt - 1) * torch.sigmoid(self.ctrl_head(pooled))
        coarse = torch.matmul(self.basis.to(device=ctrl.device, dtype=ctrl.dtype), ctrl.transpose(0, 1)).transpose(0, 1)
        residual = self.residual_max_bins * torch.tanh(self.residual_head(seq).squeeze(-1))
        path = soft_bound_path(coarse + residual, self.n_tvt)
        return path, coarse, residual

    def forward(self, x: torch.Tensor, return_activations: bool = False):
        raw_logits, acts = self.backbone(x, return_activations=True)
        path, coarse, residual = self._curve_from_logits(raw_logits)
        curve_logits = path_to_logits(path, self.n_tvt, self.logit_sigma)
        logits = curve_logits + self.evidence_weight * center_logits(raw_logits)
        if return_activations:
            acts = dict(acts)
            acts["raw_logits"] = raw_logits
            acts["curve_path"] = path
            acts["coarse_curve_path"] = coarse
            acts["curve_residual"] = residual
            acts["logits"] = logits
            return logits, acts
        return logits


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill_edges: bool = True) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.zeros(len(x_new), dtype=np.float32)
    order = np.argsort(x[m])
    xp = x[m][order]
    yp = y[m][order]
    out = np.interp(x_new, xp, yp, left=np.nan, right=np.nan)
    if fill_edges:
        left = np.flatnonzero(np.isfinite(out))
        if len(left):
            out[: left[0]] = out[left[0]]
            out[left[-1] + 1 :] = out[left[-1]]
        else:
            out[:] = 0.0
    return out.astype(np.float32)


def load_typewell_pool_from_csv(data_root: Path, split: str, n_tvt: int, max_typewells: int) -> list[np.ndarray]:
    import pandas as pd

    split_dir = data_root / split
    paths = sorted(split_dir.glob("*__typewell.csv"))
    if max_typewells > 0:
        paths = paths[:max_typewells]
    curves: list[np.ndarray] = []
    for path in paths:
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if "TVT" not in df.columns or "GR" not in df.columns:
            continue
        tvt = df["TVT"].to_numpy(dtype=float)
        gr = df["GR"].to_numpy(dtype=float)
        m = np.isfinite(tvt) & np.isfinite(gr)
        if int(m.sum()) < max(16, n_tvt // 12):
            continue
        grid = np.linspace(float(np.nanmin(tvt[m])), float(np.nanmax(tvt[m])), n_tvt)
        curve = robust_z(finite_interp(grid, tvt, gr))
        if np.nanstd(curve) > 1e-6:
            curves.append(curve.astype(np.float32))
    return curves


def load_typewell_pool_from_npz(npz_root: Path, split: str, n_tvt: int, max_typewells: int) -> list[np.ndarray]:
    index_path = npz_root / f"{split}_index.json"
    rows = json.loads(index_path.read_text(encoding="utf-8"))
    if max_typewells > 0:
        rows = rows[:max_typewells]
    curves: list[np.ndarray] = []
    for row in rows:
        try:
            with np.load(row["path"], allow_pickle=False) as z:
                tvt = z["t_TVT"].astype(float)
                gr = z["t_GR"].astype(float)
        except Exception:
            continue
        m = np.isfinite(tvt) & np.isfinite(gr)
        if int(m.sum()) < max(16, n_tvt // 12):
            continue
        grid = np.linspace(float(np.nanmin(tvt[m])), float(np.nanmax(tvt[m])), n_tvt)
        curve = robust_z(finite_interp(grid, tvt, gr))
        if np.nanstd(curve) > 1e-6:
            curves.append(curve.astype(np.float32))
    return curves


def make_piecewise_tvt_path(rng: np.random.Generator, n_md: int, n_tvt: int) -> np.ndarray:
    """Generate a path with explicit regime changes and possible reversals."""

    path = np.empty(n_md, dtype=np.float32)
    path[0] = rng.uniform(0.20 * n_tvt, 0.80 * n_tvt)
    i = 1
    direction = rng.choice([-1.0, 1.0])
    while i < n_md:
        seg = int(rng.integers(max(20, n_md // 18), max(32, n_md // 5)))
        seg = min(seg, n_md - i)
        # A full horizontal section should cover several to several dozen TVT
        # bins in this synthetic benchmark.  Earlier tiny slopes made the task
        # degenerate: a horizontal line solved most cases.
        base = direction * rng.uniform(0.04 * n_tvt / n_md, 0.22 * n_tvt / n_md)
        if rng.random() < 0.28:
            direction *= -1.0
        drift = smooth1d(rng.normal(0.0, abs(base) * 0.75 + 0.004 * n_tvt / n_md, seg), sigma=rng.uniform(5, 25))
        if rng.random() < 0.35:
            drift += rng.choice([-1.0, 1.0]) * rng.uniform(0.02 * n_tvt / n_md, 0.10 * n_tvt / n_md)
        rate = base + drift
        path[i : i + seg] = path[i - 1] + np.cumsum(rate).astype(np.float32)
        i += seg

    lo, hi = 3.0, float(n_tvt - 4)
    for j in range(1, n_md):
        if path[j] < lo:
            path[j:] += 2.0 * (lo - path[j])
        if path[j] > hi:
            path[j:] -= 2.0 * (path[j] - hi)
    return np.clip(path, lo, hi).astype(np.float32)


def corrupt_clean_gr(
    rng: np.random.Generator,
    clean: np.ndarray,
    noise_min: float,
    noise_max: float,
    drift_max: float,
    gap_prob: float,
    event_prob: float,
) -> np.ndarray:
    y = clean.astype(np.float32).copy()
    y = y * rng.uniform(0.65, 1.45) + rng.uniform(-0.65, 0.65)
    if drift_max > 0:
        drift = smooth1d(rng.normal(0, rng.uniform(0.05, drift_max), len(y)), sigma=rng.uniform(25, 120))
        y += drift
    y += rng.normal(0, rng.uniform(noise_min, noise_max), len(y)).astype(np.float32)
    if rng.random() < event_prob:
        for _ in range(int(rng.integers(1, 4))):
            c = int(rng.integers(0, len(y)))
            width = rng.uniform(8, 45)
            amp = rng.uniform(-1.2, 1.2)
            xx = np.arange(len(y), dtype=np.float32)
            y += amp * np.exp(-0.5 * ((xx - c) / width) ** 2)
    if rng.random() < gap_prob:
        for _ in range(int(rng.integers(1, 4))):
            width = int(rng.integers(max(6, len(y) // 90), max(8, len(y) // 18)))
            start = int(rng.integers(0, max(1, len(y) - width)))
            y[start : start + width] = np.nan
        x = np.arange(len(y), dtype=np.float32)
        y = finite_interp(x, x, y)
    return robust_z(y)


class DenoisingAlignmentDataset(Dataset):
    def __init__(
        self,
        n_cases: int,
        n_md: int,
        n_tvt: int,
        visible_frac: float,
        seed: int,
        typewell_pool: list[np.ndarray] | None,
        noise_min: float,
        noise_max: float,
        drift_max: float,
        gap_prob: float,
        event_prob: float,
        resample_each_epoch: bool = False,
        build_matching_image: bool = True,
        scenario_bank: ScenarioBank | None = None,
        scenario_split: str = "train",
        render_step_ft: float = 0.0,
        window_length_ft: float = 0.0,
    ):
        self.n_cases = int(n_cases)
        self.n_md = int(n_md)
        self.n_tvt = int(n_tvt)
        self.visible_frac = float(visible_frac)
        self.seed = int(seed)
        self.epoch = 0
        self.resample_each_epoch = bool(resample_each_epoch)
        self.typewell_pool = typewell_pool or []
        self.noise_min = float(noise_min)
        self.noise_max = float(noise_max)
        self.drift_max = float(drift_max)
        self.gap_prob = float(gap_prob)
        self.event_prob = float(event_prob)
        self.build_matching_image = bool(build_matching_image)
        self.scenario_bank = scenario_bank
        self.render_step_ft = float(render_step_ft)
        self.window_length_ft = float(window_length_ft)
        self.scenario_indices = (
            scenario_bank.indices(scenario_split) if scenario_bank is not None else np.empty(0, dtype=np.int64)
        )
        if scenario_bank is not None and len(self.scenario_indices) == 0:
            raise ValueError(f"scenario bank has no records for split={scenario_split!r}")
        if scenario_bank is not None and scenario_split != "train":
            by_family = [
                self.scenario_indices[scenario_bank.family_id[self.scenario_indices] == family_id]
                for family_id in range(len(FAMILY_NAMES))
            ]
            interleaved = [
                family_indices[position]
                for position in range(max(len(indices) for indices in by_family))
                for family_indices in by_family
                if position < len(family_indices)
            ]
            self.scenario_indices = np.asarray(interleaved, dtype=np.int64)

    def __len__(self) -> int:
        return self.n_cases

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        epoch_offset = 1299721 * int(self.epoch) if self.resample_each_epoch else 0
        rng = np.random.default_rng(self.seed + epoch_offset + 1000003 * int(idx))
        if self.typewell_pool:
            t_gr = self.typewell_pool[int(rng.integers(0, len(self.typewell_pool)))].astype(np.float32)
        else:
            t_gr = make_typewell_signal(rng, self.n_tvt).astype(np.float32)
        if self.scenario_bank is not None:
            scenario_slot = (int(idx) + (self.epoch * self.n_cases if self.resample_each_epoch else 0)) % len(self.scenario_indices)
            scenario_index = int(self.scenario_indices[scenario_slot])
            render_arguments = (
                self.scenario_bank,
                scenario_index,
                t_gr,
            )
            augmentation_seed = self.seed + epoch_offset + 2000003 * int(idx)
            if self.render_step_ft > 0.0 and self.window_length_ft > 0.0:
                rendered = render_scenario_window(
                    *render_arguments,
                    n_md=self.n_md,
                    augmentation_seed=augmentation_seed,
                    render_step_ft=self.render_step_ft,
                    window_length_ft=self.window_length_ft,
                )
            else:
                rendered = render_scenario(
                    *render_arguments,
                    n_md=self.n_md,
                    augmentation_seed=augmentation_seed,
                )
            t_gr = rendered["typewell_gr"].astype(np.float32)
            path = rendered["path"].astype(np.float32)
            clean = rendered["clean_gr"].astype(np.float32)
            h_gr = rendered["horizontal_gr"].astype(np.float32)
            boundary_mask = rendered["boundary_mask"].astype(np.float32)
            family_id = int(rendered["family_id"])
            scenario_id = int(rendered["scenario_id"])
            mcmc_sampled = int(rendered["mcmc_sampled"])
        else:
            path = make_piecewise_tvt_path(rng, self.n_md, self.n_tvt)
            clean = interp1d(t_gr, path)
            h_gr = corrupt_clean_gr(
                rng,
                clean,
                noise_min=self.noise_min,
                noise_max=self.noise_max,
                drift_max=self.drift_max,
                gap_prob=self.gap_prob,
                event_prob=self.event_prob,
            )
            boundary_mask = np.zeros(self.n_md, dtype=np.float32)
            family_id = -1
            scenario_id = -1
            mcmc_sampled = 0
        if self.build_matching_image:
            image, visible = build_matching_image(h_gr, t_gr, path, visible_frac=self.visible_frac)
        else:
            visible = np.zeros(self.n_md, dtype=np.float32)
            visible[: int(round(self.n_md * self.visible_frac))] = 1.0
            image = np.empty((0,), dtype=np.float32)
        target = np.clip(np.rint(path), 0, self.n_tvt - 1).astype(np.int64)
        return {
            "x": torch.from_numpy(image.astype(np.float32)),
            "target": torch.from_numpy(target).long(),
            "visible_mask": torch.from_numpy(visible.astype(np.float32)),
            "h_gr": torch.from_numpy(h_gr.astype(np.float32)),
            "t_gr": torch.from_numpy(t_gr.astype(np.float32)),
            "clean_gr": torch.from_numpy(clean.astype(np.float32)),
            "path": torch.from_numpy(path.astype(np.float32)),
            "boundary_mask": torch.from_numpy(boundary_mask),
            "scenario_family": torch.tensor(family_id, dtype=torch.long),
            "scenario_id": torch.tensor(scenario_id, dtype=torch.long),
            "scenario_mcmc": torch.tensor(mcmc_sampled, dtype=torch.long),
        }


def to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
    channels_last: bool = False,
) -> dict[str, torch.Tensor]:
    moved = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
    if channels_last and "x" in moved and moved["x"].ndim == 4:
        moved["x"] = moved["x"].contiguous(memory_format=torch.channels_last)
    return moved


def prepare_model_input(
    batch: dict[str, torch.Tensor],
    build_on_device: bool,
    channels_last: bool,
) -> torch.Tensor:
    x = (
        build_matching_image_torch(
            batch["h_gr"],
            batch["t_gr"],
            batch["path"],
            batch["visible_mask"],
        )
        if build_on_device
        else batch["x"]
    )
    if channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    return x


def resolve_amp_dtype(mode: str, device: torch.device) -> torch.dtype | None:
    if mode == "off" or device.type != "cuda":
        return None
    if mode == "bf16":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 requested but unsupported by this CUDA device")
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def denoising_losses(
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    position_weight: float,
    mixture_weight: float,
    multiscale_weight: float,
    visible_loss_weight: float,
    position_sigma_bins: float,
    position_radius_bins: int,
    signal_sigma: float,
    mixture_chunk_size: int,
    path_weight: float,
    denoise_weight: float,
    slope_weight: float,
    curvature_weight: float,
    c1_weight: float,
    c1_beta: float,
    c1_temperature: float,
    c1_mode: str,
    c1_keep_fraction: float,
    transition_slope_boost: float,
    entropy_weight: float,
    label_smoothing: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    del label_smoothing  # Kept in the CLI for checkpoint/config compatibility.
    reconstruction, reconstruction_parts, predictions = reconstruction_objective(
        logits=logits,
        typewell_gr=batch["t_gr"],
        clean_signal=batch["clean_gr"],
        target_position=batch["path"],
        visible_mask=batch["visible_mask"],
        config=ReconstructionLossConfig(
            position_weight=position_weight,
            readout_weight=denoise_weight,
            mixture_weight=mixture_weight,
            multiscale_weight=multiscale_weight,
            visible_weight=visible_loss_weight,
            position_sigma_bins=position_sigma_bins,
            position_radius_bins=position_radius_bins,
            signal_sigma=signal_sigma,
            mixture_chunk_size=mixture_chunk_size,
        ),
    )
    probs = predictions["probabilities"]
    supervision = predictions["supervision_weights"]
    grid = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32)
    exp_path = (probs * grid[None, None, :]).sum(dim=-1)
    path_rows = F.smooth_l1_loss(exp_path, batch["path"].float(), beta=2.0, reduction="none")
    path_loss = masked_mean(path_rows, supervision)
    pred_slope = exp_path[:, 1:] - exp_path[:, :-1]
    true_slope = batch["path"][:, 1:].float() - batch["path"][:, :-1].float()
    slope_err = F.smooth_l1_loss(pred_slope, true_slope, beta=0.5, reduction="none")
    slope_supervision = torch.minimum(supervision[:, 1:], supervision[:, :-1])
    true_curv = true_slope[:, 1:] - true_slope[:, :-1]
    pred_curv = pred_slope[:, 1:] - pred_slope[:, :-1]
    if true_curv.numel() > 0 and transition_slope_boost > 0:
        curv_abs = true_curv.abs()
        scale = torch.quantile(curv_abs.detach().reshape(-1), 0.85).clamp_min(1e-4)
        transition = torch.zeros_like(true_slope)
        transition[:, 1:] = torch.maximum(transition[:, 1:], curv_abs)
        transition[:, :-1] = torch.maximum(transition[:, :-1], curv_abs)
        slope_weights = 1.0 + float(transition_slope_boost) * (transition / scale).clamp(max=3.0)
        slope_loss = masked_mean(slope_err, slope_weights * slope_supervision)
    else:
        slope_loss = masked_mean(slope_err, slope_supervision)
    if true_curv.numel() > 0:
        curvature_rows = F.smooth_l1_loss(pred_curv, true_curv, beta=0.5, reduction="none")
        curvature_supervision = torch.minimum(slope_supervision[:, 1:], slope_supervision[:, :-1])
        curvature_loss = masked_mean(curvature_rows, curvature_supervision)
    else:
        curvature_supervision = supervision[:, :0]
        curvature_loss = logits.new_tensor(0.0)
    if pred_curv.numel() > 0 and c1_weight > 0:
        # C1 prior: penalize jumps in dTVT/dMD on the near-decoded path itself.
        # This differs from curvature_loss, which is supervised against the
        # synthetic target curvature.  The C1 term is a geometric prior that can
        # later be used even when only weak anchors are available.
        temp = max(float(c1_temperature), 1e-3)
        c1_probs = torch.softmax(logits / temp, dim=-1)
        c1_path = (c1_probs * grid[None, None, :]).sum(dim=-1)
        c1_slope = c1_path[:, 1:] - c1_path[:, :-1]
        c1_curv = c1_slope[:, 1:] - c1_slope[:, :-1]
        c1_elem = F.smooth_l1_loss(
            c1_curv,
            torch.zeros_like(c1_curv),
            beta=max(float(c1_beta), 1e-6),
            reduction="none",
        )
        mode = str(c1_mode).lower()
        if mode == "piecewise":
            keep = float(np.clip(c1_keep_fraction, 0.05, 1.0))
            flat_abs = c1_curv.detach().abs().reshape(c1_curv.shape[0], -1)
            q = torch.quantile(flat_abs, keep, dim=1).clamp_min(1e-6)
            mask = c1_curv.detach().abs() <= q[:, None]
            c1_loss = masked_mean(c1_elem, mask.float() * curvature_supervision)
        elif mode == "truncated":
            cap = max(float(c1_beta), 1e-6)
            c1_loss = masked_mean(torch.minimum(c1_elem, c1_elem.new_tensor(cap)), curvature_supervision)
        elif mode == "global":
            c1_loss = masked_mean(c1_elem, curvature_supervision)
        else:
            raise ValueError(f"Unknown c1_mode={c1_mode!r}")
    else:
        c1_loss = logits.new_tensor(0.0)
    logp = torch.log_softmax(logits, dim=-1)
    entropy = masked_mean(-(probs * logp).sum(dim=-1), supervision)
    loss = (
        reconstruction
        + path_weight * path_loss
        + slope_weight * slope_loss
        + curvature_weight * curvature_loss
        + c1_weight * c1_loss
    )
    if entropy_weight != 0:
        loss = loss + entropy_weight * entropy
    stats = {
        **reconstruction_parts,
        "reconstruction_loss": reconstruction,
        "path_loss": path_loss,
        "slope_loss": slope_loss,
        "curvature_loss": curvature_loss,
        "c1_loss": c1_loss,
        "entropy": entropy,
        "weighted_readout_loss": reconstruction_parts["readout_loss"] * denoise_weight,
        "weighted_mixture_nll": reconstruction_parts["mixture_nll"] * mixture_weight,
        "weighted_multiscale_loss": reconstruction_parts["multiscale_loss"] * multiscale_weight,
        "weighted_position_loss": reconstruction_parts["soft_position_loss"] * position_weight,
        "weighted_path_loss": path_loss * path_weight,
        "weighted_slope_loss": slope_loss * slope_weight,
        "weighted_curvature_loss": curvature_loss * curvature_weight,
        "weighted_c1_loss": c1_loss * c1_weight,
        "weighted_entropy": entropy * entropy_weight,
    }
    return loss, stats


def loss_from_args(
    logits: torch.Tensor,
    batch: dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return denoising_losses(
        logits,
        batch,
        position_weight=args.position_weight,
        mixture_weight=args.mixture_weight,
        multiscale_weight=args.multiscale_weight,
        visible_loss_weight=args.visible_loss_weight,
        position_sigma_bins=args.position_sigma_bins,
        position_radius_bins=args.position_radius_bins,
        signal_sigma=args.signal_sigma,
        mixture_chunk_size=args.mixture_chunk_size,
        path_weight=args.path_weight,
        denoise_weight=args.denoise_weight,
        slope_weight=args.slope_weight,
        curvature_weight=args.curvature_weight,
        c1_weight=args.c1_weight,
        c1_beta=args.c1_beta,
        c1_temperature=args.c1_temperature,
        c1_mode=args.c1_mode,
        c1_keep_fraction=args.c1_keep_fraction,
        transition_slope_boost=args.transition_slope_boost,
        entropy_weight=args.entropy_weight,
        label_smoothing=args.label_smoothing,
    )


def benchmark_batch_sizes(
    model: nn.Module,
    dataset: Dataset,
    batch_sizes: list[int],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    build_matching_on_device: bool,
    channels_last: bool,
    args: argparse.Namespace,
    progress_path: Path | None = None,
) -> dict[str, object]:
    if device.type != "cuda":
        raise RuntimeError("batch-size benchmarking requires CUDA")
    model.train()
    records: list[dict[str, object]] = []
    total_memory = torch.cuda.get_device_properties(device).total_memory

    def report() -> dict[str, object]:
        candidates = [
            int(record["batch_size"])
            for record in records
            if record["status"] == "ok" and float(record["memory_fraction"]) <= 0.90
        ]
        return {
            "device": torch.cuda.get_device_name(device),
            "total_memory_gb": total_memory / (1024.0**3),
            "recommended_batch_size": max(candidates) if candidates else None,
            "records": records,
        }

    for requested in batch_sizes:
        batch_size = int(requested)
        if batch_size <= 0:
            continue
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        try:
            raw = default_collate([dataset[index % len(dataset)] for index in range(batch_size)])
            batch = to_device(raw, device, channels_last=channels_last)
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            model_input = prepare_model_input(batch, build_matching_on_device, channels_last)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(model_input)
                loss, _ = loss_from_args(logits, batch, args)
            loss.backward()
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated(device)
            records.append(
                {
                    "batch_size": batch_size,
                    "status": "ok",
                    "seconds": elapsed,
                    "samples_per_second": batch_size / max(elapsed, 1.0e-9),
                    "peak_memory_gb": peak / (1024.0**3),
                    "memory_fraction": peak / max(total_memory, 1),
                }
            )
            del raw, batch, model_input, logits, loss
        except torch.OutOfMemoryError:
            records.append({"batch_size": batch_size, "status": "oom"})
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            records.append({"batch_size": batch_size, "status": "oom"})
        finally:
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        if progress_path is not None:
            progress_path.write_text(json.dumps(report(), indent=2), encoding="utf-8")
        if records[-1]["status"] == "oom":
            break
    return report()


@torch.no_grad()
def metrics_from_logits(logits: torch.Tensor, batch: dict[str, torch.Tensor], prefix: str = "") -> dict[str, torch.Tensor]:
    logits = logits.float()
    probs = torch.softmax(logits, dim=-1)
    pred = torch.argmax(logits, dim=-1).float()
    grid = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32)
    exp_path = (probs * grid[None, None, :]).sum(dim=-1)
    sharp_probs = torch.softmax(logits / 0.5, dim=-1)
    sharp = (sharp_probs * grid[None, None, :]).sum(dim=-1)
    target = batch["path"].float()
    pred_slope = sharp[:, 1:] - sharp[:, :-1]
    true_slope = target[:, 1:] - target[:, :-1]
    pred_curv = pred_slope[:, 1:] - pred_slope[:, :-1]
    true_curv = true_slope[:, 1:] - true_slope[:, :-1]
    sharp_abs_err = torch.abs(sharp - target)
    if true_curv.numel() > 0:
        curv_abs = true_curv.abs()
        threshold = torch.quantile(curv_abs.reshape(-1), 0.80).clamp_min(1e-6)
        transition_rows = torch.zeros_like(target, dtype=torch.bool)
        transition_rows[:, 1:-1] = curv_abs >= threshold
        stable_rows = ~transition_rows
        transition_mae = sharp_abs_err[transition_rows].mean() if transition_rows.any() else sharp_abs_err.mean()
        stable_mae = sharp_abs_err[stable_rows].mean() if stable_rows.any() else sharp_abs_err.mean()
        slope_rmse = torch.sqrt(torch.mean((pred_slope - true_slope) ** 2))
        curv_mae = torch.mean(torch.abs(pred_curv - true_curv))
        pred_curv_abs = torch.abs(pred_curv)
        pred_curv_mae = torch.mean(pred_curv_abs)
        pred_curv_p95 = torch.quantile(pred_curv_abs.reshape(-1), 0.95)
    else:
        transition_mae = sharp_abs_err.mean()
        stable_mae = sharp_abs_err.mean()
        slope_rmse = torch.zeros((), device=logits.device)
        curv_mae = torch.zeros((), device=logits.device)
        pred_curv_mae = torch.zeros((), device=logits.device)
        pred_curv_p95 = torch.zeros((), device=logits.device)
    pred_clean = torch.einsum("btw,bw->bt", probs, batch["t_gr"].float())
    sharp_clean = torch.einsum("btw,bw->bt", sharp_probs, batch["t_gr"].float())
    clean = batch["clean_gr"].float()
    noisy = batch["h_gr"].float()
    future = batch["visible_mask"] < 0.5
    if not future.any():
        future = torch.ones_like(future, dtype=torch.bool)

    def future_rmse(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.mean((value[future] - reference[future]) ** 2))

    def future_mse(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        return torch.mean((value[future] - reference[future]) ** 2)

    boundary_future = (batch.get("boundary_mask", torch.zeros_like(batch["visible_mask"])) > 0.5) & future

    def boundary_rmse(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        if not boundary_future.any():
            return value.new_tensor(float("nan"))
        return torch.sqrt(torch.mean((value[boundary_future] - reference[boundary_future]) ** 2))

    return {
        f"{prefix}argmax_mae_bins": torch.mean(torch.abs(pred - target)),
        f"{prefix}argmax_rmse_bins": torch.sqrt(torch.mean((pred - target) ** 2)),
        f"{prefix}expect_rmse_bins": torch.sqrt(torch.mean((exp_path - target) ** 2)),
        f"{prefix}sharp_rmse_bins": torch.sqrt(torch.mean((sharp - target) ** 2)),
        f"{prefix}curve_rmse_bins": torch.sqrt(torch.mean((sharp - target) ** 2)),
        f"{prefix}sharp_mae_transition_bins": transition_mae,
        f"{prefix}sharp_mae_stable_bins": stable_mae,
        f"{prefix}slope_rmse_bins": slope_rmse,
        f"{prefix}curvature_mae_bins": curv_mae,
        f"{prefix}pred_c1_curvature_mae_bins": pred_curv_mae,
        f"{prefix}pred_c1_curvature_p95_bins": pred_curv_p95,
        f"{prefix}denoise_rmse": torch.sqrt(torch.mean((pred_clean - clean) ** 2)),
        f"{prefix}sharp_denoise_rmse": torch.sqrt(torch.mean((sharp_clean - clean) ** 2)),
        f"{prefix}noisy_to_clean_rmse": torch.sqrt(torch.mean((noisy - clean) ** 2)),
        f"{prefix}future_argmax_rmse_bins": future_rmse(pred, target),
        f"{prefix}future_expect_rmse_bins": future_rmse(exp_path, target),
        f"{prefix}future_expect_mse_bins": future_mse(exp_path, target),
        f"{prefix}future_sharp_rmse_bins": future_rmse(sharp, target),
        f"{prefix}future_denoise_rmse": future_rmse(pred_clean, clean),
        f"{prefix}future_sharp_denoise_rmse": future_rmse(sharp_clean, clean),
        f"{prefix}future_noisy_to_clean_rmse": future_rmse(noisy, clean),
        f"{prefix}boundary_future_expect_rmse_bins": boundary_rmse(exp_path, target),
        f"{prefix}boundary_future_denoise_rmse": boundary_rmse(pred_clean, clean),
    }


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
    channels_last: bool = False,
    build_matching_on_device: bool = False,
) -> dict[str, float]:
    model.eval()
    sums: dict[str, torch.Tensor] = {}
    sum_counts: dict[str, int] = {}
    family_sums: dict[int, dict[str, torch.Tensor]] = {}
    family_counts: dict[int, int] = {}
    family_metric_counts: dict[int, dict[str, int]] = {}
    stratified_keys = (
        "future_denoise_rmse",
        "future_sharp_denoise_rmse",
        "future_expect_rmse_bins",
        "future_sharp_rmse_bins",
        "future_noisy_to_clean_rmse",
        "boundary_future_expect_rmse_bins",
        "boundary_future_denoise_rmse",
    )
    n = 0
    for batch in loader:
        batch = to_device(batch, device, channels_last=channels_last)
        model_input = prepare_model_input(batch, build_matching_on_device, channels_last)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(model_input)
            rec = metrics_from_logits(logits, batch)
            if hasattr(model, "forward_base"):
                raw_logits = model.forward_base(model_input)
                rec.update(metrics_from_logits(raw_logits, batch, prefix="raw_"))
        bs = int(batch["h_gr"].shape[0])
        for k, v in rec.items():
            if torch.isfinite(v):
                value = v.detach().float() * bs
                sums[k] = sums.get(k, torch.zeros((), device=device)) + value
                sum_counts[k] = sum_counts.get(k, 0) + bs
        if "scenario_family" in batch:
            for family_id in batch["scenario_family"].unique().tolist():
                family_id = int(family_id)
                if family_id < 0:
                    continue
                selected = batch["scenario_family"] == family_id
                count = int(selected.sum())
                family_batch = {
                    key: value[selected] if value.ndim > 0 and value.shape[0] == bs else value
                    for key, value in batch.items()
                }
                family_metrics = metrics_from_logits(logits[selected], family_batch)
                record = family_sums.setdefault(family_id, {})
                record_counts = family_metric_counts.setdefault(family_id, {})
                for key in stratified_keys:
                    value = family_metrics[key]
                    if torch.isfinite(value):
                        record[key] = record.get(key, torch.zeros((), device=device)) + value.detach().float() * count
                        record_counts[key] = record_counts.get(key, 0) + count
                family_counts[family_id] = family_counts.get(family_id, 0) + count
        n += bs
    names = tuple(sums)
    values = torch.stack([sums[k] / max(sum_counts[k], 1) for k in names]).cpu().tolist()
    result = {k: float(v) for k, v in zip(names, values)}
    if "future_expect_mse_bins" in result:
        result["future_expect_pooled_rmse_bins"] = math.sqrt(
            max(result["future_expect_mse_bins"], 0.0)
        )
    for family_id, record in family_sums.items():
        family_name = FAMILY_NAMES[family_id]
        count = family_counts[family_id]
        result[f"family/{family_name}/count"] = float(count)
        for key, value in record.items():
            metric_count = family_metric_counts[family_id][key]
            result[f"family/{family_name}/{key}"] = float((value / max(metric_count, 1)).cpu())
    return result


def activation_image(t: torch.Tensor) -> np.ndarray:
    x = t.detach().float().cpu()
    if x.ndim == 3:
        x = x.abs().mean(dim=0)
    arr = x.numpy()
    lo, hi = np.nanpercentile(arr, [2, 98])
    if hi <= lo:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0, 1)


@torch.no_grad()
def export_figures(model: torch.nn.Module, ds: Dataset, out_dir: Path, device: torch.device, n_cases: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    for i in range(min(n_cases, len(ds))):
        raw = ds[i]
        batch = {k: v.unsqueeze(0).to(device) for k, v in raw.items()}
        build_on_device = batch["x"].numel() == 0
        model_input = prepare_model_input(batch, build_on_device, channels_last=device.type == "cuda")
        logits, acts = model(model_input, return_activations=True)
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        sharp_probs = torch.softmax(logits / 0.5, dim=-1)
        grid = torch.arange(logits.shape[-1], device=device, dtype=torch.float32)
        expect = (torch.softmax(logits, dim=-1) * grid[None, None, :]).sum(dim=-1)[0].detach().cpu().numpy()
        sharp = (sharp_probs * grid[None, None, :]).sum(dim=-1)[0].detach().cpu().numpy()
        pred_clean = torch.einsum("btw,bw->bt", torch.softmax(logits, dim=-1), batch["t_gr"].float())[0].detach().cpu().numpy()
        target = raw["path"].numpy()
        true_slope = np.diff(target)
        true_curv = np.diff(true_slope)
        transition_rows = np.array([], dtype=int)
        if len(true_curv):
            thr = float(np.quantile(np.abs(true_curv), 0.80))
            transition_rows = np.flatnonzero(np.abs(true_curv) >= max(thr, 1e-6)) + 1
        x = model_input[0].float().cpu().numpy()
        h_gr = raw["h_gr"].numpy()
        clean = raw["clean_gr"].numpy()
        t_gr = raw["t_gr"].numpy()
        md_axis = np.arange(len(h_gr))
        family_id = int(raw.get("scenario_family", torch.tensor(-1)).item())
        family_name = FAMILY_NAMES[family_id] if 0 <= family_id < len(FAMILY_NAMES) else "simple"

        fig, axes = plt.subplots(3, 3, figsize=(17, 12), constrained_layout=True)
        fig.suptitle(f"scenario family: {family_name}", fontsize=13)
        panels = [
            ("z similarity", x[0]),
            ("d1 similarity", x[2]),
            ("P(TVT|MD)", probs),
            ("stem mean|act|", activation_image(acts["stem"][0])),
            ("bottleneck mean|act|", activation_image(acts["bottleneck"][0])),
            ("dec1 mean|act|", activation_image(acts["dec1"][0])),
        ]
        for ax, (title, img) in zip(axes.ravel()[:6], panels):
            ax.imshow(img.T, origin="lower", aspect="auto", cmap="viridis")
            ax.plot(target, color="white", lw=1.3, label="true path")
            ax.plot(expect, color="#fbbf24", lw=1.0, label="expect")
            ax.plot(sharp, color="#ef4444", lw=0.9, label="sharp")
            ax.set_title(title)
            ax.set_xlabel("MD row")
            ax.set_ylabel("TVT bin")
        axes.ravel()[2].legend(loc="upper right", fontsize=8)

        ax = axes.ravel()[6]
        ax.plot(md_axis, h_gr, color="0.45", lw=0.9, label="noisy horizontal GR")
        ax.plot(md_axis, clean, color="#2563eb", lw=1.1, label="clean typewell sampled by true path")
        ax.plot(md_axis, pred_clean, color="#ef4444", lw=0.9, label="predicted denoised GR")
        ax.set_title("denoising view along horizontal MD")
        ax.legend(fontsize=8)

        ax = axes.ravel()[7]
        ax.plot(np.arange(len(t_gr)), t_gr, color="#2563eb", lw=1.0, label="typewell GR")
        ax.scatter(target[:: max(1, len(target) // 250)], clean[:: max(1, len(clean) // 250)], s=4, color="#111827", alpha=0.5, label="true samples")
        ax.set_title("typewell dictionary")
        ax.set_xlabel("TVT bin")
        ax.legend(fontsize=8)

        ax = axes.ravel()[8]
        ax.plot(target, color="#111827", lw=1.2, label="true TVT bin")
        ax.plot(expect, color="#f59e0b", lw=1.0, label="expect")
        ax.plot(sharp, color="#dc2626", lw=0.9, label="sharp")
        for tr in transition_rows[:: max(1, len(transition_rows) // 20)]:
            ax.axvline(int(tr), color="0.75", lw=0.5, alpha=0.55)
        ax.set_title("decoded path")
        ax.set_xlabel("MD row")
        ax.set_ylabel("TVT bin")
        ax.legend(fontsize=8)

        fig.savefig(out_dir / f"case_{i:03d}_{family_name}_denoise_alignment.png", dpi=150)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=ROOT / "data/raw/rogii-wellbore-geology-prediction")
    ap.add_argument("--npz-root", type=Path, default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--generator", choices=["rich", "simple"], default="rich")
    ap.add_argument(
        "--scenario-bank",
        type=Path,
        default=ROOT / "data/scenarios/typewell_pretrain_scenarios_v4.npz",
    )
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/synthetic_gr_typewell_denoising_alignment")
    ap.add_argument("--init-from", type=Path, default=None)
    ap.add_argument("--max-typewells", type=int, default=256)
    ap.add_argument("--train-cases", type=int, default=512)
    ap.add_argument("--val-cases", type=int, default=96)
    ap.add_argument("--n-md", type=int, default=384)
    ap.add_argument("--n-tvt", type=int, default=384)
    ap.add_argument("--visible-frac", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=-1, help="-1 selects workers automatically.")
    ap.add_argument("--prefetch-factor", type=int, default=4)
    ap.add_argument("--amp", choices=["auto", "off", "fp16", "bf16"], default="auto")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--channels-last", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument(
        "--build-matching-on-device",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Build the dense MDxTVT image after transfer instead of in each DataLoader worker.",
    )
    ap.add_argument("--benchmark-batch-sizes", nargs="+", type=int, default=None)
    ap.add_argument(
        "--model-kind",
        choices=["unet", "seq_logit", "slope_bigru", "spline_head", "spline_residual"],
        default="unet",
    )
    ap.add_argument("--base", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument(
        "--resample-train-each-epoch",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    ap.add_argument("--refine-hidden", type=int, default=96)
    ap.add_argument("--refine-layers", type=int, default=1)
    ap.add_argument("--refine-residual-scale", type=float, default=0.5)
    ap.add_argument("--curve-hidden", type=int, default=128)
    ap.add_argument("--curve-layers", type=int, default=2)
    ap.add_argument("--curve-logit-sigma", type=float, default=2.0)
    ap.add_argument("--curve-evidence-weight", type=float, default=0.25)
    ap.add_argument("--slope-max-bins", type=float, default=2.0)
    ap.add_argument("--spline-control-points", type=int, default=32)
    ap.add_argument("--spline-residual-max-bins", type=float, default=6.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--scheduler", choices=["warmup_cosine", "plateau"], default="warmup_cosine")
    ap.add_argument("--warmup-epochs", type=float, default=3.0)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--lr-patience", type=int, default=6)
    ap.add_argument("--position-weight", type=float, default=1.0)
    ap.add_argument("--mixture-weight", type=float, default=0.5)
    ap.add_argument("--multiscale-weight", type=float, default=0.1)
    ap.add_argument("--visible-loss-weight", type=float, default=0.1)
    ap.add_argument("--position-sigma-bins", type=float, default=1.5)
    ap.add_argument("--position-radius-bins", type=int, default=4)
    ap.add_argument("--signal-sigma", type=float, default=0.25)
    ap.add_argument("--mixture-chunk-size", type=int, default=0)
    ap.add_argument("--path-weight", type=float, default=0.25)
    ap.add_argument("--denoise-weight", type=float, default=0.5)
    ap.add_argument("--slope-weight", type=float, default=0.1)
    ap.add_argument("--curvature-weight", type=float, default=0.05)
    ap.add_argument("--c1-weight", type=float, default=0.01)
    ap.add_argument("--c1-beta", type=float, default=0.25)
    ap.add_argument("--c1-temperature", type=float, default=0.50)
    ap.add_argument("--c1-mode", choices=["global", "piecewise", "truncated"], default="piecewise")
    ap.add_argument(
        "--c1-keep-fraction",
        type=float,
        default=0.85,
        help="For --c1-mode piecewise, fraction of lowest-curvature rows regularized.",
    )
    ap.add_argument(
        "--score-metric",
        choices=[
            "future_denoise_rmse",
            "future_sharp_denoise_rmse",
            "future_sharp_rmse_bins",
            "future_expect_rmse_bins",
            "future_expect_pooled_rmse_bins",
            "curve_rmse_bins",
            "sharp_rmse_bins",
            "expect_rmse_bins",
            "argmax_rmse_bins",
        ],
        default="future_expect_pooled_rmse_bins",
    )
    ap.add_argument("--transition-slope-boost", type=float, default=1.0)
    ap.add_argument("--entropy-weight", type=float, default=0.001)
    ap.add_argument("--noise-min", type=float, default=0.08)
    ap.add_argument("--noise-max", type=float, default=0.35)
    ap.add_argument("--drift-max", type=float, default=0.55)
    ap.add_argument("--gap-prob", type=float, default=0.35)
    ap.add_argument("--event-prob", type=float, default=0.65)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--early-patience", type=int, default=0)
    ap.add_argument("--early-min-epochs", type=int, default=0)
    ap.add_argument("--early-min-delta", type=float, default=1e-4)
    ap.add_argument("--debug-cases", type=int, default=len(FAMILY_NAMES))
    ap.add_argument("--activation-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")
    amp_dtype = resolve_amp_dtype(args.amp, device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    build_matching_on_device = bool(args.build_matching_on_device and device.type == "cuda")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.npz_root is not None:
        typewell_pool = load_typewell_pool_from_npz(args.npz_root, args.split, args.n_tvt, args.max_typewells)
        source = str(args.npz_root)
    else:
        typewell_pool = load_typewell_pool_from_csv(args.data_root, args.split, args.n_tvt, args.max_typewells)
        source = str(args.data_root)
    if not typewell_pool:
        print("[denoise-align] no real typewell pool loaded; using procedural synthetic typewells", flush=True)
    scenario_bank = None
    if args.generator == "rich":
        if not args.scenario_bank.exists():
            raise FileNotFoundError(
                f"scenario bank not found: {args.scenario_bank}; run experiments/build_typewell_scenario_bank.py"
            )
        scenario_bank = load_scenario_bank(args.scenario_bank)
        print(
            f"[denoise-align] loaded scenario bank={args.scenario_bank} "
            f"train={len(scenario_bank.indices('train'))} validation={len(scenario_bank.indices('validation'))}",
            flush=True,
        )

    train_ds = DenoisingAlignmentDataset(
        n_cases=args.train_cases,
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        seed=args.seed,
        typewell_pool=typewell_pool,
        noise_min=args.noise_min,
        noise_max=args.noise_max,
        drift_max=args.drift_max,
        gap_prob=args.gap_prob,
        event_prob=args.event_prob,
        resample_each_epoch=args.resample_train_each_epoch,
        build_matching_image=not build_matching_on_device,
        scenario_bank=scenario_bank,
        scenario_split="train",
    )
    val_ds = DenoisingAlignmentDataset(
        n_cases=args.val_cases,
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        seed=args.seed + 424242,
        typewell_pool=typewell_pool,
        noise_min=args.noise_min,
        noise_max=args.noise_max,
        drift_max=args.drift_max,
        gap_prob=args.gap_prob,
        event_prob=args.event_prob,
        resample_each_epoch=False,
        build_matching_image=not build_matching_on_device,
        scenario_bank=scenario_bank,
        scenario_split="validation",
    )
    num_workers = int(args.num_workers)
    if num_workers < 0:
        num_workers = min(8, max(1, (os.cpu_count() or 2) // 2))
    loader_options = {
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        loader_options["prefetch_factor"] = max(1, int(args.prefetch_factor))
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        **loader_options,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_options,
    )

    in_ch = 16 if build_matching_on_device else int(train_ds[0]["x"].shape[0])
    if args.model_kind == "seq_logit":
        model = SequentialLogitRefinedAligner(
            in_ch=in_ch,
            n_tvt=args.n_tvt,
            base=args.base,
            dropout=args.dropout,
            hidden=args.refine_hidden,
            layers=args.refine_layers,
            residual_scale=args.refine_residual_scale,
        ).to(device)
    elif args.model_kind == "slope_bigru":
        model = SlopeBiGRUCurveAligner(
            in_ch=in_ch,
            n_tvt=args.n_tvt,
            base=args.base,
            dropout=args.dropout,
            hidden=args.curve_hidden,
            layers=args.curve_layers,
            max_slope=args.slope_max_bins,
            logit_sigma=args.curve_logit_sigma,
            evidence_weight=args.curve_evidence_weight,
        ).to(device)
    elif args.model_kind == "spline_head":
        model = BSplineCurveAligner(
            in_ch=in_ch,
            n_md=args.n_md,
            n_tvt=args.n_tvt,
            n_ctrl=args.spline_control_points,
            base=args.base,
            dropout=args.dropout,
            hidden=args.curve_hidden,
            layers=args.curve_layers,
            logit_sigma=args.curve_logit_sigma,
            evidence_weight=args.curve_evidence_weight,
        ).to(device)
    elif args.model_kind == "spline_residual":
        model = ResidualSplineCurveAligner(
            in_ch=in_ch,
            n_md=args.n_md,
            n_tvt=args.n_tvt,
            n_ctrl=args.spline_control_points,
            base=args.base,
            dropout=args.dropout,
            hidden=args.curve_hidden,
            layers=args.curve_layers,
            logit_sigma=args.curve_logit_sigma,
            evidence_weight=args.curve_evidence_weight,
            residual_max_bins=args.spline_residual_max_bins,
        ).to(device)
    else:
        model = AnisotropicUNetAligner(in_ch=in_ch, base=args.base, dropout=args.dropout).to(device)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    init_info = None
    if args.init_from is not None:
        init_path = Path(args.init_from)
        state = torch.load(init_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        current = model.state_dict()
        matched = {}
        skipped = []
        for key, value in state.items():
            if key in current and tuple(current[key].shape) == tuple(value.shape):
                matched[key] = value
            else:
                skipped.append(key)
        current.update(matched)
        model.load_state_dict(current)
        init_info = {
            "path": str(init_path),
            "matched_tensors": len(matched),
            "skipped_tensors": len(skipped),
        }
        print(f"[denoise-align] loaded init {json.dumps(init_info)}", flush=True)
    if args.compile:
        model = torch.compile(model, mode="max-autotune")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=float(args.weight_decay))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    total_optimizer_steps = max(1, int(args.epochs) * len(train_loader))
    warmup_steps = max(0, int(round(float(args.warmup_epochs) * len(train_loader))))
    if args.scheduler == "warmup_cosine":
        if not 0.0 <= float(args.min_lr) <= float(args.lr):
            raise ValueError("min_lr must satisfy 0 <= min_lr <= lr")
        warmup_steps = min(warmup_steps, max(0, total_optimizer_steps - 1))
        min_ratio = float(args.min_lr) / max(float(args.lr), 1.0e-12)

        def lr_multiplier(step: int) -> float:
            if warmup_steps > 0 and step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            cosine_steps = max(1, total_optimizer_steps - warmup_steps)
            progress = min(max((step - warmup_steps) / cosine_steps, 0.0), 1.0)
            return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_multiplier)
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt,
            mode="min",
            factor=float(args.lr_factor),
            patience=int(args.lr_patience),
        )
    config = {
        **vars(args),
        "data_source": source,
        "typewell_pool_size": len(typewell_pool),
        "scenario_bank_size": len(scenario_bank) if scenario_bank is not None else 0,
        "scenario_train_size": len(scenario_bank.indices("train")) if scenario_bank is not None else 0,
        "scenario_validation_size": len(scenario_bank.indices("validation")) if scenario_bank is not None else 0,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "off",
        "resolved_num_workers": num_workers,
        "resolved_build_matching_on_device": build_matching_on_device,
        "in_ch": in_ch,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "init": init_info,
        "total_optimizer_steps": total_optimizer_steps,
        "warmup_steps": warmup_steps if args.scheduler == "warmup_cosine" else 0,
    }
    config = {k: str(v) if isinstance(v, Path) else v for k, v in config.items()}
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2), flush=True)

    if args.benchmark_batch_sizes:
        benchmark = benchmark_batch_sizes(
            model,
            train_ds,
            list(args.benchmark_batch_sizes),
            device,
            amp_dtype,
            build_matching_on_device,
            args.channels_last,
            args,
            args.out_dir / "batch_benchmark.json",
        )
        (args.out_dir / "batch_benchmark.json").write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
        print(json.dumps(benchmark, indent=2), flush=True)
        return

    progress = args.out_dir / "training_progress.jsonl"
    readable_progress = args.out_dir / "progress.log"
    if progress.exists():
        progress.unlink()
    if readable_progress.exists():
        readable_progress.unlink()
    best = math.inf
    best_state = None
    bad_epochs = 0
    stopped_epoch = 0
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_ds.epoch = epoch
        model.train()
        train_loss = torch.zeros((), device=device)
        train_count = 0
        grad_values: list[torch.Tensor] = []
        loss_sums: dict[str, torch.Tensor] = {}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        train_epoch_start = time.perf_counter()
        for batch in train_loader:
            batch = to_device(batch, device, channels_last=args.channels_last)
            model_input = prepare_model_input(batch, build_matching_on_device, args.channels_last)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(model_input)
                loss, loss_parts = loss_from_args(logits, batch, args)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()
            if args.scheduler == "warmup_cosine":
                scheduler.step()
            bs = int(batch["h_gr"].shape[0])
            train_loss += loss.detach().float() * bs
            train_count += bs
            grad_values.append(grad.detach().float())
            for k, v in loss_parts.items():
                loss_sums[k] = loss_sums.get(k, torch.zeros((), device=device)) + v.detach().float() * bs
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_epoch_seconds = time.perf_counter() - train_epoch_start
        peak_gpu_memory_gb = (
            torch.cuda.max_memory_allocated(device) / (1024.0**3) if device.type == "cuda" else 0.0
        )
        metrics = evaluate(
            model,
            val_loader,
            device,
            amp_dtype=amp_dtype,
            channels_last=args.channels_last,
            build_matching_on_device=build_matching_on_device,
        )
        if args.score_metric not in metrics:
            raise KeyError(f"score metric {args.score_metric!r} not found in validation metrics")
        score = metrics[args.score_metric]
        if args.scheduler == "plateau":
            scheduler.step(float(score))
        improved = score < best - float(args.early_min_delta)
        if improved:
            best = score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(best_state, args.out_dir / "best_model.pt")
            bad_epochs = 0
        else:
            bad_epochs += 1
        epoch_names = ("train_loss", *loss_sums.keys(), "grad_p50", "grad_p95", "grad_max")
        grad_stack = torch.stack(grad_values) if grad_values else torch.zeros(1, device=device)
        epoch_tensors = (
            train_loss / max(1, train_count),
            *[loss_sums[k] / max(1, train_count) for k in loss_sums],
            torch.quantile(grad_stack, 0.50),
            torch.quantile(grad_stack, 0.95),
            grad_stack.max(),
        )
        epoch_values = torch.stack(epoch_tensors).cpu().tolist()
        epoch_stats = dict(zip(epoch_names, epoch_values))
        rec = {
            "epoch": epoch,
            "train_loss": float(epoch_stats["train_loss"]),
            **{f"train_{k}": float(epoch_stats[k]) for k in loss_sums},
            **metrics,
            "score": score,
            "score_metric": args.score_metric,
            "best_score": best,
            "bad_epochs": int(bad_epochs),
            "lr": float(opt.param_groups[0]["lr"]),
            "grad_norm_p50": float(epoch_stats["grad_p50"]),
            "grad_norm_p95": float(epoch_stats["grad_p95"]),
            "grad_norm_max": float(epoch_stats["grad_max"]),
            "train_samples_per_sec": train_count / max(train_epoch_seconds, 1.0e-9),
            "train_epoch_sec": train_epoch_seconds,
            "peak_gpu_memory_gb": peak_gpu_memory_gb,
            "sec": time.perf_counter() - t0,
            "improved": bool(improved),
        }
        append_jsonl(progress, rec)
        elapsed = float(rec["sec"])
        mean_epoch_sec = elapsed / epoch
        eta_sec = mean_epoch_sec * max(0, args.epochs - epoch)
        readable_line = (
            f"epoch {epoch:03d}/{args.epochs:03d} | "
            f"loss {rec['train_loss']:.5f} | "
            f"future_rmse {float(score):.5f} | "
            f"best {float(best):.5f} | "
            f"lr {rec['lr']:.2e} | "
            f"{rec['train_samples_per_sec']:.1f} samples/s | "
            f"gpu {rec['peak_gpu_memory_gb']:.1f} GB | "
            f"epoch {train_epoch_seconds:.1f}s | "
            f"ETA {eta_sec / 3600.0:.2f}h"
            + (" | BEST" if improved else "")
        )
        with readable_progress.open("a", encoding="utf-8") as f:
            f.write(readable_line + "\n")
        print(readable_line, flush=True)
        if args.activation_every > 0 and (epoch == 1 or improved or epoch % args.activation_every == 0):
            export_figures(model, val_ds, args.out_dir / "debug" / f"epoch_{epoch:03d}", device, args.debug_cases)
        if (
            args.early_patience > 0
            and epoch >= max(1, int(args.early_min_epochs))
            and bad_epochs >= int(args.early_patience)
        ):
            stopped_epoch = epoch
            print(
                json.dumps(
                    {
                        "event": "early_stop",
                        "epoch": epoch,
                        "best_score": best,
                        "bad_epochs": bad_epochs,
                        "patience": int(args.early_patience),
                    }
                ),
                flush=True,
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_metrics = evaluate(
        model,
        val_loader,
        device,
        amp_dtype=amp_dtype,
        channels_last=args.channels_last,
        build_matching_on_device=build_matching_on_device,
    )
    summary = {
        **config,
        **{f"final_{k}": v for k, v in final_metrics.items()},
        "best_score": best,
        "stopped_epoch": int(stopped_epoch),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    stratified = {
        key.removeprefix("final_family/"): value
        for key, value in summary.items()
        if key.startswith("final_family/")
    }
    (args.out_dir / "validation_by_family.json").write_text(
        json.dumps(stratified, indent=2), encoding="utf-8"
    )
    export_figures(model, val_ds, args.out_dir / "debug" / "best", device, args.debug_cases)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
