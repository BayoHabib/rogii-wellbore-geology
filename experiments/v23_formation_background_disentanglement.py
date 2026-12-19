#!/usr/bin/env python3
"""Formation/background disentanglement encoder for ROGII.

This is an experimental PyTorch expert.  It predicts TVT as

    TVT_pred = TVT_prior + delta_TVT

where the correction is informed by local horizontal GR morphology, local
typewell candidates around the prior, and a geometry/background branch.

The script is intentionally self-contained and Kaggle-compatible: it reads raw
CSV well bundles, uses group-by-well folds, simulates pseudo Prediction Start
during training, and exports OOF predictions plus diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rogii.config import CFG as PROJECT_CFG  # noqa: E402
from rogii.io import discover_wells, load_horizontal_well, load_typewell  # noqa: E402


SURFACE_COLS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


@dataclass
class CFG:
    data_dir: str = str(PROJECT_CFG.DATA_ROOT)
    out_dir: str = str(PROJECT_CFG.OUTPUT_DIR / "v23_formation_background_disentanglement")
    seed: int = 42
    n_folds: int = 5
    folds: str = "0"
    max_wells: int = 0
    window: int = 256
    typewell_patch: int = 64
    typewell_patch_ft: float = 24.0
    typewell_window_ft: float = 120.0
    k_candidates: int = 121
    block_size: int = 32
    samples_per_well: int = 8
    batch_size: int = 4
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 128
    emb_dim: int = 64
    dropout: float = 0.10
    huber_beta: float = 2.0
    pos_weight: float = 0.5
    smooth_weight: float = 0.1
    match_weight: float = 0.3
    grad_clip: float = 1.0
    num_workers: int = 0
    min_known_ratio: float = 0.25
    max_known_ratio: float = 0.75
    pseudo_ps_mode: str = "random_tail"
    save_models: bool = False
    diagnostic_plots: int = 3
    max_val_blocks: int = 0
    max_train_batches: int = 0
    log_every_batches: int = 20
    use_surfaces: bool = False
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def numeric_array(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float32)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = np.nan) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x_new = np.asarray(x_new, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return np.full(len(x_new), fill, dtype=np.float32)
    order = np.argsort(x[ok])
    xp = x[ok][order]
    fp = y[ok][order]
    keep = np.r_[True, np.diff(xp) > 1e-9]
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full(len(x_new), fill, dtype=np.float32)
    out = np.interp(x_new, xp, fp, left=np.nan, right=np.nan).astype(np.float32)
    if np.isfinite(fill):
        out[~np.isfinite(out)] = fill
    return out


def fill_nan_1d(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    idx = np.arange(len(x), dtype=np.float64)
    out = finite_interp(idx, idx, x)
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(x), dtype=np.float32)
    out[: finite[0]] = out[finite[0]]
    out[finite[-1] + 1 :] = out[finite[-1]]
    return out.astype(np.float32)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    med = np.nanmedian(x)
    q25, q75 = np.nanpercentile(x, [25, 75])
    scale = (q75 - q25) / 1.349
    if not np.isfinite(scale) or scale < 1e-8:
        scale = np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return ((x - med) / scale).astype(np.float32)


def smooth1d(x: np.ndarray, window: int) -> np.ndarray:
    x = fill_nan_1d(x)
    window = max(int(window), 1)
    if window <= 1:
        return x.astype(np.float32)
    if window % 2 == 0:
        window += 1
    kernel = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(x, kernel, mode="same").astype(np.float32)


def derivative(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = fill_nan_1d(y).astype(np.float64)
    x = np.asarray(x, dtype=np.float64)
    if len(y) < 2:
        return np.zeros_like(y, dtype=np.float32)
    dx = np.gradient(x)
    dx = np.where(np.abs(dx) < 1e-6, 1.0, dx)
    return (np.gradient(y) / dx).astype(np.float32)


def pad_take(mat: np.ndarray, center: int, width: int) -> np.ndarray:
    half = width // 2
    idx = np.arange(center - half, center - half + width)
    idx = np.clip(idx, 0, len(mat) - 1)
    return mat[idx]


@dataclass
class WellData:
    well_id: str
    row_index: np.ndarray
    md: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    gr: np.ndarray
    tvt: np.ndarray
    tvt_input: np.ndarray
    surfaces: dict[str, np.ndarray]
    t_tvt: np.ndarray
    t_gr: np.ndarray
    t_geology: np.ndarray | None


@dataclass
class WellContext:
    known_mask: np.ndarray
    target_mask: np.ndarray
    tvt_input_filled: np.ndarray
    anchor_prior: np.ndarray
    surface_prior: np.ndarray
    tvt_prior: np.ndarray
    known_pos_filled: np.ndarray
    c_surface: float


def load_wells(data_dir: Path, split: str, max_wells: int = 0) -> list[WellData]:
    paths = discover_wells(data_dir, split)
    if max_wells > 0:
        paths = paths[: int(max_wells)]
    wells: list[WellData] = []
    for wp in paths:
        h = load_horizontal_well(wp.horizontal_path)
        t = load_typewell(wp.typewell_path)
        surfaces = {c: numeric_array(h, c) for c in SURFACE_COLS if c in h.columns}
        wells.append(
            WellData(
                well_id=wp.well_id,
                row_index=h["row_index"].to_numpy(np.int64),
                md=numeric_array(h, "MD"),
                x=numeric_array(h, "X"),
                y=numeric_array(h, "Y"),
                z=numeric_array(h, "Z"),
                gr=numeric_array(h, "GR"),
                tvt=numeric_array(h, "TVT"),
                tvt_input=numeric_array(h, "TVT_input"),
                surfaces=surfaces,
                t_tvt=numeric_array(t, "TVT"),
                t_gr=numeric_array(t, "GR"),
                t_geology=t["Geology"].astype(str).to_numpy() if "Geology" in t.columns else None,
            )
        )
    return wells


def make_group_folds(wells: list[WellData], n_folds: int, seed: int) -> np.ndarray:
    try:
        from sklearn.model_selection import GroupKFold

        groups = np.asarray([w.well_id for w in wells])
        dummy = np.zeros(len(wells))
        folds = np.zeros(len(wells), dtype=np.int64)
        for fold, (_, va) in enumerate(GroupKFold(n_splits=min(n_folds, len(wells))).split(dummy, groups=groups)):
            folds[va] = fold
        return folds
    except Exception:
        rng = np.random.default_rng(seed)
        order = np.arange(len(wells))
        rng.shuffle(order)
        folds = np.zeros(len(wells), dtype=np.int64)
        folds[order] = np.arange(len(wells)) % int(n_folds)
        return folds


def linear_anchor_prior(md: np.ndarray, tvt_known: np.ndarray, known_mask: np.ndarray) -> np.ndarray:
    prior = np.full(len(md), np.nan, dtype=np.float32)
    idx = np.flatnonzero(known_mask & np.isfinite(tvt_known) & np.isfinite(md))
    if len(idx) == 0:
        return prior
    prior[: idx[-1] + 1] = fill_nan_1d(np.where(known_mask, tvt_known, np.nan))[: idx[-1] + 1]
    if len(idx) >= 8:
        tail = idx[-min(64, len(idx)) :]
        slope, intercept = np.polyfit(md[tail], tvt_known[tail], deg=1)
    elif len(idx) >= 2:
        slope = (tvt_known[idx[-1]] - tvt_known[idx[0]]) / max(float(md[idx[-1]] - md[idx[0]]), 1e-6)
        intercept = tvt_known[idx[-1]] - slope * md[idx[-1]]
    else:
        slope = 0.0
        intercept = tvt_known[idx[-1]]
    ext = slope * md + intercept
    prior[idx[-1] + 1 :] = ext[idx[-1] + 1 :]
    prior[: idx[0]] = tvt_known[idx[0]]
    prior = fill_nan_1d(prior)
    return prior.astype(np.float32)


def make_context(w: WellData, known_mask: np.ndarray, target_mask: np.ndarray, use_surfaces: bool) -> WellContext:
    known_mask = known_mask & np.isfinite(w.tvt) & np.isfinite(w.md)
    tvt_known = np.where(known_mask, w.tvt, np.nan).astype(np.float32)
    tvt_input_filled = fill_nan_1d(tvt_known)
    anchor_prior = linear_anchor_prior(w.md, tvt_known, known_mask)

    c_surface = float("nan")
    surface_prior = np.full(len(w.md), np.nan, dtype=np.float32)
    if use_surfaces and "ANCC" in w.surfaces:
        ancc = w.surfaces["ANCC"].astype(np.float64)
        ok = known_mask & np.isfinite(ancc) & np.isfinite(w.z)
        if ok.sum() >= 8:
            c_surface = float(np.nanmedian((w.tvt[ok] + w.z[ok]) - ancc[ok]))
            surface_prior = (ancc + c_surface - w.z).astype(np.float32)
    tvt_prior = np.where(np.isfinite(surface_prior), surface_prior, anchor_prior).astype(np.float32)
    tvt_prior = fill_nan_1d(tvt_prior)
    known_pos = np.where(known_mask, w.tvt + w.z, np.nan)
    known_pos_filled = fill_nan_1d(known_pos)
    return WellContext(
        known_mask=known_mask.astype(bool),
        target_mask=target_mask.astype(bool),
        tvt_input_filled=tvt_input_filled,
        anchor_prior=anchor_prior,
        surface_prior=surface_prior,
        tvt_prior=tvt_prior,
        known_pos_filled=known_pos_filled,
        c_surface=c_surface,
    )


def actual_context(w: WellData, use_surfaces: bool) -> WellContext:
    known = np.isfinite(w.tvt_input) & np.isfinite(w.tvt)
    target = (~known) & np.isfinite(w.tvt)
    tvt_known = np.where(known, w.tvt_input, np.nan).astype(np.float32)
    ctx = make_context(w, known, target, use_surfaces=use_surfaces)
    # Preserve the actual public TVT_input, not train TVT, for the known segment.
    ctx.tvt_input_filled[:] = fill_nan_1d(tvt_known)
    ctx.anchor_prior[:] = linear_anchor_prior(w.md, tvt_known, known)
    if use_surfaces and "ANCC" in w.surfaces:
        ancc = w.surfaces["ANCC"].astype(np.float64)
        ok = known & np.isfinite(ancc) & np.isfinite(w.z)
        if ok.sum() >= 8:
            ctx.c_surface = float(np.nanmedian((w.tvt_input[ok] + w.z[ok]) - ancc[ok]))
            ctx.surface_prior[:] = (ancc + ctx.c_surface - w.z).astype(np.float32)
    ctx.tvt_prior[:] = np.where(np.isfinite(ctx.surface_prior), ctx.surface_prior, ctx.anchor_prior).astype(np.float32)
    ctx.tvt_prior[:] = fill_nan_1d(ctx.tvt_prior)
    ctx.known_pos_filled[:] = fill_nan_1d(np.where(known, w.tvt_input + w.z, np.nan))
    return ctx


def random_pseudo_context(
    w: WellData,
    rng: np.random.Generator,
    min_ratio: float,
    max_ratio: float,
    use_surfaces: bool,
) -> WellContext:
    valid = np.flatnonzero(np.isfinite(w.tvt) & np.isfinite(w.md))
    if len(valid) < 16:
        known = np.zeros(len(w.md), dtype=bool)
        target = np.isfinite(w.tvt)
        return make_context(w, known, target, use_surfaces=use_surfaces)
    ratio = float(rng.uniform(min_ratio, max_ratio))
    cut_pos = int(np.clip(round(ratio * (len(valid) - 1)), 1, len(valid) - 2))
    cut_idx = int(valid[cut_pos])
    known = np.zeros(len(w.md), dtype=bool)
    known[: cut_idx + 1] = np.isfinite(w.tvt[: cut_idx + 1])
    target = np.zeros(len(w.md), dtype=bool)
    target[cut_idx + 1 :] = np.isfinite(w.tvt[cut_idx + 1 :])
    return make_context(w, known, target, use_surfaces=use_surfaces)


def build_horizontal_base_features(w: WellData, ctx: WellContext, use_surfaces: bool) -> tuple[np.ndarray, list[str]]:
    gr_filled = fill_nan_1d(w.gr)
    gr_s5 = smooth1d(gr_filled, 5)
    gr_s25 = smooth1d(gr_filled, 25)
    features: list[np.ndarray] = []
    names: list[str] = []

    def add(name: str, arr: np.ndarray, standardize: bool = True) -> None:
        arr = np.asarray(arr, dtype=np.float32)
        if standardize:
            arr = robust_z(fill_nan_1d(arr))
        else:
            arr = np.asarray(arr, dtype=np.float32)
            arr[~np.isfinite(arr)] = 0.0
        features.append(arr)
        names.append(name)

    add("MD", w.md)
    add("X", w.x)
    add("Y", w.y)
    add("Z", w.z)
    add("GR", gr_filled)
    add("TVT_input_known_mask", ctx.known_mask.astype(np.float32), standardize=False)
    add("TVT_input_filled", ctx.tvt_input_filled)
    for c in SURFACE_COLS:
        if use_surfaces and c in w.surfaces:
            add(c, w.surfaces[c])
    add("dMD", derivative(w.md, np.arange(len(w.md), dtype=np.float32)))
    add("dX", derivative(w.x, w.md))
    add("dY", derivative(w.y, w.md))
    add("dZ", derivative(w.z, w.md))
    add("local_slope_Z", smooth1d(derivative(w.z, w.md), 25))
    add("GR_smooth_5", gr_s5)
    add("GR_smooth_25", gr_s25)
    add("GR_residual_5", gr_filled - gr_s5)
    add("GR_residual_25", gr_filled - gr_s25)
    add("known_tvt_anchor", ctx.tvt_input_filled)
    add("known_pos_anchor", ctx.known_pos_filled)
    return np.stack(features, axis=1).astype(np.float32), names


def build_typewell_base_channels(t_tvt: np.ndarray, t_gr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(t_tvt)
    tvt = np.asarray(t_tvt, dtype=np.float32)[order]
    gr_raw = np.asarray(t_gr, dtype=np.float32)[order]
    finite = np.isfinite(tvt) & np.isfinite(gr_raw)
    tvt = tvt[finite]
    gr_raw = gr_raw[finite]
    if len(tvt) < 2:
        tvt = np.asarray([0.0, 1.0], dtype=np.float32)
        gr_raw = np.asarray([0.0, 0.0], dtype=np.float32)
    keep = np.r_[True, np.diff(tvt) > 1e-6]
    tvt = tvt[keep]
    gr_raw = gr_raw[keep]
    z = robust_z(gr_raw)
    s5 = smooth1d(z, 5)
    s15 = smooth1d(z, 15)
    d1 = derivative(z, tvt)
    d2 = derivative(d1, tvt)
    valid = np.ones_like(z, dtype=np.float32)
    channels = np.stack([z, s5, s15, z - s5, z - s15, d1, d2, valid], axis=0).astype(np.float32)
    return tvt.astype(np.float32), channels


def typewell_patch_from_base(
    t_tvt: np.ndarray,
    t_channels: np.ndarray,
    center_tvt: float,
    n: int,
    width_ft: float,
) -> tuple[np.ndarray, bool]:
    grid = float(center_tvt) + np.linspace(-0.5 * width_ft, 0.5 * width_ft, int(n), dtype=np.float32)
    patches = [finite_interp(grid, t_tvt, ch, fill=0.0) for ch in t_channels]
    valid = finite_interp(grid, t_tvt, t_channels[7], fill=0.0)
    rel = np.linspace(-1.0, 1.0, int(n), dtype=np.float32)
    channels = np.vstack([patches, rel[None, :]]).astype(np.float32)
    return channels, bool(valid.mean() > 0.4)


class WellWindowDataset(Dataset):
    def __init__(self, wells: list[WellData], cfg: CFG, mode: str, seed: int):
        self.wells = wells
        self.cfg = cfg
        self.mode = mode
        self.seed = int(seed)
        self.epoch = 0
        self.typewell_cache = {i: build_typewell_base_channels(w.t_tvt, w.t_gr) for i, w in enumerate(wells)}
        self.fixed_blocks: list[tuple[int, np.ndarray]] = []
        if mode != "train":
            for wi, w in enumerate(wells):
                ctx = actual_context(w, use_surfaces=cfg.use_surfaces)
                idx = np.flatnonzero(ctx.target_mask & np.isfinite(w.tvt))
                for start in range(0, len(idx), cfg.block_size):
                    block = idx[start : start + cfg.block_size]
                    if len(block):
                        self.fixed_blocks.append((wi, block.astype(np.int64)))
            if cfg.max_val_blocks > 0 and len(self.fixed_blocks) > cfg.max_val_blocks:
                keep = np.linspace(0, len(self.fixed_blocks) - 1, int(cfg.max_val_blocks)).round().astype(int)
                self.fixed_blocks = [self.fixed_blocks[int(i)] for i in keep]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        if self.mode == "train":
            return max(1, len(self.wells) * int(self.cfg.samples_per_well))
        return len(self.fixed_blocks)

    def _make_train_block(self, idx: int) -> tuple[int, WellContext, np.ndarray]:
        wi = idx % len(self.wells)
        rng = np.random.default_rng(self.seed + 1_000_003 * self.epoch + idx)
        w = self.wells[wi]
        ctx = random_pseudo_context(
            w,
            rng,
            self.cfg.min_known_ratio,
            self.cfg.max_known_ratio,
            use_surfaces=self.cfg.use_surfaces,
        )
        target_idx = np.flatnonzero(ctx.target_mask & np.isfinite(w.tvt))
        if len(target_idx) == 0:
            target_idx = np.flatnonzero(np.isfinite(w.tvt))
        if len(target_idx) == 0:
            target_idx = np.arange(len(w.md), dtype=np.int64)
        center_pos = int(rng.integers(0, max(1, len(target_idx))))
        half = self.cfg.block_size // 2
        start = int(np.clip(center_pos - half, 0, max(0, len(target_idx) - self.cfg.block_size)))
        block = target_idx[start : start + self.cfg.block_size]
        return wi, ctx, block.astype(np.int64)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | list[str]]:
        if self.mode == "train":
            wi, ctx, block = self._make_train_block(idx)
        else:
            wi, block = self.fixed_blocks[idx]
            ctx = actual_context(self.wells[wi], use_surfaces=self.cfg.use_surfaces)
        w = self.wells[wi]
        if len(block) < self.cfg.block_size:
            pad = np.full(self.cfg.block_size - len(block), int(block[-1]), dtype=np.int64)
            block = np.r_[block, pad]
        base, names = build_horizontal_base_features(w, ctx, use_surfaces=self.cfg.use_surfaces)
        md_z = robust_z(w.md)
        x_z = robust_z(w.x)
        y_z = robust_z(w.y)
        z_z = robust_z(w.z)
        gr_z = robust_z(fill_nan_1d(w.gr))
        pos_ref = float(np.nanmedian(w.z + ctx.tvt_prior))
        t_tvt_base, t_channels = self.typewell_cache[wi]
        candidate_offsets = np.linspace(-self.cfg.typewell_window_ft, self.cfg.typewell_window_ft, self.cfg.k_candidates, dtype=np.float32)

        h_windows = []
        geo_feats = []
        t_patches = []
        candidate_tvt = []
        candidate_valid = []
        for center in block:
            h_windows.append(pad_take(base, int(center), self.cfg.window).T)
            prior = float(ctx.tvt_prior[int(center)])
            cands = prior + candidate_offsets
            candidate_tvt.append(cands.astype(np.float32))
            patches = []
            valids = []
            for c in cands:
                patch, valid = typewell_patch_from_base(
                    t_tvt_base,
                    t_channels,
                    float(c),
                    self.cfg.typewell_patch,
                    self.cfg.typewell_patch_ft,
                )
                patches.append(patch)
                valids.append(valid)
            t_patches.append(np.stack(patches, axis=0))
            candidate_valid.append(np.asarray(valids, dtype=np.float32))
            surface_prior = float(ctx.surface_prior[int(center)]) if np.isfinite(ctx.surface_prior[int(center)]) else prior
            anchor_prior = float(ctx.anchor_prior[int(center)]) if np.isfinite(ctx.anchor_prior[int(center)]) else prior
            geo_feats.append(
                np.asarray(
                    [
                        md_z[int(center)],
                        x_z[int(center)],
                        y_z[int(center)],
                        z_z[int(center)],
                        gr_z[int(center)],
                        float(ctx.known_mask[int(center)]),
                        (prior - anchor_prior) / 50.0,
                        (prior - surface_prior) / 50.0,
                        (w.z[int(center)] + prior - pos_ref) / 50.0,
                    ],
                    dtype=np.float32,
                )
            )

        block = block.astype(np.int64)
        target = w.tvt[block].astype(np.float32)
        z = w.z[block].astype(np.float32)
        prior = ctx.tvt_prior[block].astype(np.float32)
        surface_prior = ctx.surface_prior[block].astype(np.float32)
        anchor_prior = ctx.anchor_prior[block].astype(np.float32)
        valid = (ctx.target_mask[block] & np.isfinite(target) & np.isfinite(prior)).astype(np.float32)
        return {
            "well_id": w.well_id,
            "row_index": torch.from_numpy(w.row_index[block].astype(np.int64)),
            "center_idx": torch.from_numpy(block.astype(np.int64)),
            "md": torch.from_numpy(w.md[block].astype(np.float32)),
            "z": torch.from_numpy(z),
            "h_window": torch.from_numpy(np.stack(h_windows, axis=0).astype(np.float32)),
            "geo": torch.from_numpy(np.stack(geo_feats, axis=0).astype(np.float32)),
            "t_patch": torch.from_numpy(np.stack(t_patches, axis=0).astype(np.float32)),
            "candidate_tvt": torch.from_numpy(np.stack(candidate_tvt, axis=0).astype(np.float32)),
            "candidate_valid": torch.from_numpy(np.stack(candidate_valid, axis=0).astype(np.float32)),
            "tvt_prior": torch.from_numpy(prior),
            "anchor_prior": torch.from_numpy(anchor_prior),
            "surface_prior": torch.from_numpy(surface_prior),
            "target_tvt": torch.from_numpy(target),
            "valid": torch.from_numpy(valid),
        }


class TCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float):
        super().__init__()
        pad = int(dilation)
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SequenceEncoder(nn.Module):
    def __init__(self, in_ch: int, hidden: int, emb_dim: int, dropout: float):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*(TCNBlock(hidden, d, dropout) for d in [1, 2, 4, 8]))
        self.proj = nn.Sequential(nn.Linear(hidden * 2, emb_dim), nn.GELU(), nn.LayerNorm(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.blocks(self.stem(x))
        center = y[..., y.shape[-1] // 2]
        pooled = y.mean(dim=-1)
        return self.proj(torch.cat([center, pooled], dim=-1))


class FormationBackgroundEncoder(nn.Module):
    def __init__(self, h_ch: int, t_ch: int, geo_dim: int, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        self.h_encoder = SequenceEncoder(h_ch, cfg.hidden, cfg.emb_dim, cfg.dropout)
        self.t_encoder = SequenceEncoder(t_ch, cfg.hidden, cfg.emb_dim, cfg.dropout)
        self.geo_encoder = nn.Sequential(
            nn.Linear(geo_dim, cfg.hidden),
            nn.GELU(),
            nn.LayerNorm(cfg.hidden),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.emb_dim),
            nn.GELU(),
            nn.LayerNorm(cfg.emb_dim),
        )
        head_in = cfg.emb_dim * 3 + 4
        self.head = nn.Sequential(
            nn.Linear(head_in, cfg.hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, cfg.hidden // 2),
            nn.GELU(),
        )
        self.delta = nn.Linear(cfg.hidden // 2, 1)
        self.conf = nn.Linear(cfg.hidden // 2, 1)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h = batch["h_window"]
        t = batch["t_patch"]
        geo = batch["geo"]
        prior = batch["tvt_prior"]
        cands = batch["candidate_tvt"]
        cand_valid = batch["candidate_valid"]
        b, l, h_ch, w_len = h.shape
        k = cands.shape[-1]
        t_ch = t.shape[-2]
        t_len = t.shape[-1]

        h_emb = self.h_encoder(h.reshape(b * l, h_ch, w_len))
        t_emb = self.t_encoder(t.reshape(b * l * k, t_ch, t_len)).reshape(b * l, k, -1)
        h_norm = F.normalize(h_emb, dim=-1)
        t_norm = F.normalize(t_emb, dim=-1)
        temp = torch.clamp(self.temperature.exp(), 0.25, 4.0)
        logits = (t_norm * h_norm[:, None, :]).sum(dim=-1) * temp
        logits = logits.masked_fill(cand_valid.reshape(b * l, k) < 0.5, -1e4)
        weights = F.softmax(logits, dim=-1)
        z_form = torch.sum(weights[..., None] * t_emb, dim=1)
        z_bg = self.geo_encoder(geo.reshape(b * l, -1))
        prior_flat = prior.reshape(b * l)
        cands_flat = cands.reshape(b * l, k)
        weighted_candidate = torch.sum(weights * cands_flat, dim=-1)
        best_idx = torch.argmax(weights, dim=-1)
        best_candidate = cands_flat.gather(1, best_idx[:, None]).squeeze(1)
        prior_feats = torch.stack(
            [
                prior_flat / 10000.0,
                (weighted_candidate - prior_flat) / max(self.cfg.typewell_window_ft, 1.0),
                (best_candidate - prior_flat) / max(self.cfg.typewell_window_ft, 1.0),
                weights.max(dim=-1).values,
            ],
            dim=-1,
        )
        z = torch.cat([h_emb, z_form, z_bg, prior_feats], dim=-1)
        hidden = self.head(z)
        delta = torch.tanh(self.delta(hidden).squeeze(-1)) * float(self.cfg.typewell_window_ft)
        pred = prior_flat + delta
        confidence = torch.sigmoid(self.conf(hidden).squeeze(-1))
        return {
            "pred_tvt": pred.reshape(b, l),
            "delta_tvt": delta.reshape(b, l),
            "confidence": confidence.reshape(b, l),
            "similarity_logits": logits.reshape(b, l, k),
            "candidate_weights": weights.reshape(b, l, k),
            "best_candidate_tvt": best_candidate.reshape(b, l),
            "best_candidate_weight": weights.max(dim=-1).values.reshape(b, l),
        }


def move_batch(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device) if torch.is_tensor(v) else v
    return out


def loss_fn(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], cfg: CFG) -> tuple[torch.Tensor, dict[str, float]]:
    pred = out["pred_tvt"]
    target = batch["target_tvt"]
    valid = batch["valid"] > 0.5
    if valid.sum() == 0:
        return pred.sum() * 0.0, {"loss": 0.0, "tvt": 0.0, "pos": 0.0, "smooth": 0.0, "match": 0.0}
    l_tvt = F.smooth_l1_loss(pred[valid], target[valid], beta=cfg.huber_beta)
    l_pos = F.smooth_l1_loss((pred + batch["z"])[valid], (target + batch["z"])[valid], beta=cfg.huber_beta)
    pair_valid = valid[:, 1:] & valid[:, :-1]
    if pair_valid.any():
        dp = pred[:, 1:] - pred[:, :-1]
        dprior = batch["tvt_prior"][:, 1:] - batch["tvt_prior"][:, :-1]
        l_smooth = torch.mean(torch.abs((dp - dprior)[pair_valid]))
    else:
        l_smooth = pred.sum() * 0.0
    logits = out["similarity_logits"]
    candidate_tvt = batch["candidate_tvt"]
    oracle = torch.argmin(torch.abs(candidate_tvt - target[..., None]), dim=-1)
    l_match = F.cross_entropy(logits[valid], oracle[valid])
    loss = l_tvt + cfg.pos_weight * l_pos + cfg.smooth_weight * l_smooth + cfg.match_weight * l_match
    return loss, {
        "loss": float(loss.detach().cpu()),
        "tvt": float(l_tvt.detach().cpu()),
        "pos": float(l_pos.detach().cpu()),
        "smooth": float(l_smooth.detach().cpu()),
        "match": float(l_match.detach().cpu()),
    }


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() == 0:
        return float("nan")
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


@torch.no_grad()
def predict_dataset(model: nn.Module, loader: DataLoader, device: torch.device) -> pd.DataFrame:
    rows = []
    model.eval()
    for batch in loader:
        raw = batch
        batch = move_batch(batch, device)
        out = model(batch)
        b, l = batch["target_tvt"].shape
        for bi in range(b):
            if isinstance(raw["well_id"], (list, tuple)):
                well_id = str(raw["well_id"][bi])
            else:
                well_id = str(raw["well_id"])
            for j in range(l):
                if float(batch["valid"][bi, j].detach().cpu()) < 0.5:
                    continue
                rows.append(
                    {
                        "well": well_id,
                        "row_id": int(raw["row_index"][bi, j]),
                        "center_idx": int(raw["center_idx"][bi, j]),
                        "MD": float(raw["md"][bi, j]),
                        "Z": float(raw["z"][bi, j]),
                        "TVT_true": float(raw["target_tvt"][bi, j]),
                        "TVT_prior": float(raw["tvt_prior"][bi, j]),
                        "TVT_anchor_prior": float(raw["anchor_prior"][bi, j]),
                        "TVT_surface_prior": float(raw["surface_prior"][bi, j]),
                        "TVT_pred": float(out["pred_tvt"][bi, j].detach().cpu()),
                        "pos_true": float(raw["target_tvt"][bi, j] + raw["z"][bi, j]),
                        "pos_pred": float(out["pred_tvt"][bi, j].detach().cpu() + raw["z"][bi, j]),
                        "confidence": float(out["confidence"][bi, j].detach().cpu()),
                        "best_candidate_tvt": float(out["best_candidate_tvt"][bi, j].detach().cpu()),
                        "best_candidate_weight": float(out["best_candidate_weight"][bi, j].detach().cpu()),
                    }
                )
    return pd.DataFrame(rows)


def metrics_from_predictions(pred: pd.DataFrame, fold: int) -> tuple[dict, pd.DataFrame]:
    if pred.empty:
        return {"fold": fold, "line_rmse": float("nan")}, pd.DataFrame()
    pred = pred.copy()
    pred["err"] = pred["TVT_pred"] - pred["TVT_true"]
    pred["prior_err"] = pred["TVT_prior"] - pred["TVT_true"]
    pred["anchor_err"] = pred["TVT_anchor_prior"] - pred["TVT_true"]
    pred["surface_err"] = pred["TVT_surface_prior"] - pred["TVT_true"]
    well_rows = []
    for well, g in pred.groupby("well"):
        well_rows.append(
            {
                "fold": fold,
                "well": well,
                "n": int(len(g)),
                "rmse": rmse(g["TVT_pred"].to_numpy(), g["TVT_true"].to_numpy()),
                "prior_rmse": rmse(g["TVT_prior"].to_numpy(), g["TVT_true"].to_numpy()),
                "anchor_rmse": rmse(g["TVT_anchor_prior"].to_numpy(), g["TVT_true"].to_numpy()),
                "surface_rmse": rmse(g["TVT_surface_prior"].to_numpy(), g["TVT_true"].to_numpy()),
            }
        )
    per_well = pd.DataFrame(well_rows)
    row = {
        "fold": fold,
        "line_rmse": rmse(pred["TVT_pred"].to_numpy(), pred["TVT_true"].to_numpy()),
        "prior_line_rmse": rmse(pred["TVT_prior"].to_numpy(), pred["TVT_true"].to_numpy()),
        "anchor_line_rmse": rmse(pred["TVT_anchor_prior"].to_numpy(), pred["TVT_true"].to_numpy()),
        "surface_line_rmse": rmse(pred["TVT_surface_prior"].to_numpy(), pred["TVT_true"].to_numpy()),
        "mean_well_rmse": float(per_well["rmse"].mean()),
        "median_well_rmse": float(per_well["rmse"].median()),
        "p90_well_rmse": float(per_well["rmse"].quantile(0.90)),
        "catastrophe_count_5ft": int((per_well["rmse"] > 5.0).sum()),
        "catastrophe_count_10ft": int((per_well["rmse"] > 10.0).sum()),
        "gain_vs_anchor": float(per_well["anchor_rmse"].mean() - per_well["rmse"].mean()),
        "gain_vs_surface_prior": float(per_well["surface_rmse"].mean() - per_well["rmse"].mean()),
        "n_lines": int(len(pred)),
        "n_wells": int(per_well["well"].nunique()),
    }
    return row, per_well


def train_fold(fold: int, train_wells: list[WellData], val_wells: list[WellData], cfg: CFG, out_dir: Path) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    train_ds = WellWindowDataset(train_wells, cfg, mode="train", seed=cfg.seed + fold * 101)
    val_ds = WellWindowDataset(val_wells, cfg, mode="val", seed=cfg.seed + fold * 101)
    probe = train_ds[0]
    h_ch = int(probe["h_window"].shape[1])
    t_ch = int(probe["t_patch"].shape[2])
    geo_dim = int(probe["geo"].shape[1])
    device = torch.device(cfg.device if cfg.device == "cpu" or torch.cuda.is_available() else "cpu")
    model = FormationBackgroundEncoder(h_ch, t_ch, geo_dim, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    best_rmse = float("inf")
    best_pred = pd.DataFrame()
    best_metrics = {}
    t0 = time.perf_counter()
    for epoch in range(1, cfg.epochs + 1):
        train_ds.set_epoch(epoch)
        model.train()
        sums: dict[str, float] = {}
        n_batches = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            loss, parts = loss_fn(out, batch, cfg)
            loss.backward()
            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n_batches += 1
            if cfg.log_every_batches > 0 and n_batches % int(cfg.log_every_batches) == 0:
                loss_now = sums.get("loss", 0.0) / max(n_batches, 1)
                print(
                    f"[v23] fold={fold} ep={epoch:03d}/{cfg.epochs} "
                    f"batch={n_batches}/{len(train_loader)} loss={loss_now:.4f} "
                    f"sec={time.perf_counter() - t0:.1f}",
                    flush=True,
                )
            if cfg.max_train_batches > 0 and n_batches >= int(cfg.max_train_batches):
                break
        pred = predict_dataset(model, val_loader, device)
        pred["fold"] = fold
        metric, _ = metrics_from_predictions(pred, fold)
        if metric.get("line_rmse", float("inf")) < best_rmse:
            best_rmse = metric["line_rmse"]
            best_pred = pred.copy()
            best_metrics = metric.copy()
            if cfg.save_models:
                torch.save(model.state_dict(), out_dir / f"model_fold{fold}.pt")
        loss_txt = " ".join(f"{k}={sums[k] / max(n_batches, 1):.4f}" for k in ["loss", "tvt", "pos", "smooth", "match"])
        print(
            f"[v23] fold={fold} ep={epoch:03d}/{cfg.epochs} {loss_txt} "
            f"val_rmse={metric['line_rmse']:.3f} prior={metric['prior_line_rmse']:.3f} "
            f"best={best_rmse:.3f} sec={time.perf_counter() - t0:.1f}",
            flush=True,
        )
    _, per_well = metrics_from_predictions(best_pred, fold)
    return best_pred, best_metrics, per_well


def plot_diagnostics(oof: pd.DataFrame, out_dir: Path, max_wells: int) -> None:
    if oof.empty:
        return
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    ranked = (
        oof.assign(abs_err=lambda d: np.abs(d["TVT_pred"] - d["TVT_true"]))
        .groupby("well")["abs_err"]
        .mean()
        .sort_values(ascending=False)
    )
    wells = list(ranked.index[: max_wells])
    for well in wells:
        g = oof[oof["well"] == well].sort_values("MD")
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        axes[0].plot(g["MD"], g["TVT_true"], color="black", lw=1.4, label="TVT true")
        axes[0].plot(g["MD"], g["TVT_prior"], color="#fdae61", lw=1.0, label="prior")
        axes[0].plot(g["MD"], g["TVT_pred"], color="#2c7bb6", lw=1.0, label="pred")
        axes[0].set_ylabel("TVT")
        axes[0].set_title(f"{well} | RMSE={rmse(g['TVT_pred'].to_numpy(), g['TVT_true'].to_numpy()):.2f} ft")
        axes[0].legend()
        axes[0].grid(alpha=0.22)
        axes[1].plot(g["MD"], g["TVT_pred"] - g["TVT_true"], color="#d7191c", lw=1.0)
        axes[1].axhline(0, color="black", lw=0.8)
        axes[1].set_ylabel("residual")
        axes[1].set_xlabel("MD")
        axes[1].grid(alpha=0.22)
        fig.tight_layout()
        fig.savefig(diag_dir / f"{well}_tvt_prediction.png", dpi=160)
        plt.close(fig)


def parse_args() -> CFG:
    base = CFG()
    ap = argparse.ArgumentParser()
    for field, value in asdict(base).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true" if not value else "store_false")
        else:
            ap.add_argument(arg, type=type(value), default=value)
    ns = ap.parse_args()
    return CFG(**vars(ns))


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    wells = load_wells(Path(cfg.data_dir), "train", cfg.max_wells)
    if len(wells) < 2:
        raise RuntimeError("need at least two train wells")
    folds_all = make_group_folds(wells, cfg.n_folds, cfg.seed)
    folds_to_run = [int(x) for x in str(cfg.folds).split(",") if x.strip()]
    print(
        f"[v23] wells={len(wells)} folds={folds_to_run} device={cfg.device} "
        f"window={cfg.window} K={cfg.k_candidates}",
        flush=True,
    )
    all_oof = []
    fold_rows = []
    all_per_well = []
    for fold in folds_to_run:
        train_wells = [w for i, w in enumerate(wells) if folds_all[i] != fold]
        val_wells = [w for i, w in enumerate(wells) if folds_all[i] == fold]
        if not val_wells:
            print(f"[v23] fold={fold} skipped empty validation set", flush=True)
            continue
        pred, metric, per_well = train_fold(fold, train_wells, val_wells, cfg, out_dir)
        all_oof.append(pred)
        fold_rows.append(metric)
        all_per_well.append(per_well)
        pd.DataFrame(fold_rows).to_csv(out_dir / "fold_metrics.csv", index=False)
        pd.concat(all_oof, ignore_index=True).to_csv(out_dir / "oof_predictions.csv", index=False)
        pd.concat(all_per_well, ignore_index=True).to_csv(out_dir / "per_well_metrics.csv", index=False)
    oof = pd.concat(all_oof, ignore_index=True) if all_oof else pd.DataFrame()
    if not oof.empty:
        plot_diagnostics(oof, out_dir, cfg.diagnostic_plots)
    print(f"[v23] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
