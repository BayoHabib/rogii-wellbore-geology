#!/usr/bin/env python3
"""OOF BiGRU/LSTM baseline for geometry-driven dTVT prediction.

The model predicts local delta TVT from horizontal trajectory features and then
integrates those deltas from the last visible TVT_input anchor:

    TVT_i = TVT_anchor + sum_k delta_TVT_k

This is the sequence-model counterpart to ``run_geometry_delta_tvt_baseline.py``.
It keeps the same OOF evaluation surface so results are directly comparable to
the constant-anchor and Ridge baselines.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from scipy.spatial import cKDTree


LOCAL_ALIGN_H_HALF_WINDOW = 64
LOCAL_ALIGN_T_WINDOW_FT = 8.0
LOCAL_ALIGN_RANGE_FT = 160.0
LOCAL_ALIGN_CACHE: dict[tuple[str, int, float, float], np.ndarray] = {}


@dataclass
class Well:
    well_id: str
    path: Path
    md: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    gr: np.ndarray
    tvt: np.ndarray
    tvt_input: np.ndarray
    eval_mask: np.ndarray
    t_tvt: np.ndarray
    t_gr: np.ndarray


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    paths: list[Path] = []
    for row in rows:
        p = Path(row["path"])
        paths.append(p if p.is_absolute() or p.exists() else npz_root / p)
    return paths


def load_well(path: Path) -> Well:
    with np.load(path, allow_pickle=False) as z:
        md = z["h_MD"].astype(float)
        order = np.argsort(md)
        well_id = str(z["well_id"].item() if z["well_id"].shape == () else path.stem)
        return Well(
            well_id=well_id,
            path=path,
            md=md[order],
            x=z["h_X"].astype(float)[order],
            y=z["h_Y"].astype(float)[order],
            z=z["h_Z"].astype(float)[order],
            gr=z["h_GR"].astype(float)[order],
            tvt=z["h_TVT"].astype(float)[order],
            tvt_input=z["h_TVT_input"].astype(float)[order],
            eval_mask=z["h_eval_mask"].astype(bool)[order],
            t_tvt=z["t_TVT"].astype(float),
            t_gr=z["t_GR"].astype(float),
        )


def fold_ids(n: int, n_folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = np.arange(n)
    rng.shuffle(order)
    folds = np.empty(n, dtype=int)
    folds[order] = np.arange(n) % n_folds
    return folds


def anchor_index(w: Well) -> int | None:
    finite_anchor = np.flatnonzero(np.isfinite(w.tvt_input) & np.isfinite(w.tvt))
    if len(finite_anchor) == 0:
        return None
    return int(finite_anchor[np.argmax(w.md[finite_anchor])])


def interp_nan_1d(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return linearly filled values and original finite mask."""
    x = np.asarray(x, dtype=np.float64)
    finite = np.isfinite(x)
    if finite.all():
        return x, finite.astype(np.float32)
    if not finite.any():
        return np.zeros_like(x), finite.astype(np.float32)
    idx = np.arange(len(x), dtype=np.float64)
    filled = np.interp(idx, idx[finite], x[finite])
    return filled, finite.astype(np.float32)


def interp_typewell_gr(w: Well, query_tvt: np.ndarray) -> np.ndarray:
    valid = np.isfinite(w.t_tvt) & np.isfinite(w.t_gr)
    if valid.sum() < 2:
        return np.full_like(query_tvt, np.nan, dtype=np.float64)
    t = w.t_tvt[valid]
    g = w.t_gr[valid]
    order = np.argsort(t)
    return np.interp(query_tvt, t[order], g[order], left=np.nan, right=np.nan)


def visible_alignment_summary(w: Well) -> dict[str, float]:
    """GR/typewell calibration using only visible TVT_input points."""
    mask = np.isfinite(w.tvt_input) & np.isfinite(w.gr)
    if mask.sum() < 8:
        return {
            "align_corr": 0.0,
            "align_bias": 0.0,
            "align_mae": 0.0,
            "align_rmse": 0.0,
            "align_std": 0.0,
            "align_visible_frac": 0.0,
            "anchor_typewell_gr": 0.0,
            "anchor_gr_diff": 0.0,
        }
    tw_gr = interp_typewell_gr(w, w.tvt_input[mask])
    ok = np.isfinite(tw_gr)
    if ok.sum() < 8:
        corr = 0.0
        diff = np.array([0.0], dtype=np.float64)
    else:
        hg = w.gr[mask][ok]
        tg = tw_gr[ok]
        if np.nanstd(hg) > 1e-9 and np.nanstd(tg) > 1e-9:
            corr = float(np.corrcoef(hg, tg)[0, 1])
        else:
            corr = 0.0
        diff = hg - tg

    aidx = anchor_index(w)
    anchor_typewell_gr = 0.0
    anchor_gr_diff = 0.0
    if aidx is not None and np.isfinite(w.tvt_input[aidx]):
        anchor_typewell_gr_arr = interp_typewell_gr(w, np.array([w.tvt_input[aidx]], dtype=np.float64))
        if np.isfinite(anchor_typewell_gr_arr[0]):
            anchor_typewell_gr = float(anchor_typewell_gr_arr[0])
            if np.isfinite(w.gr[aidx]):
                anchor_gr_diff = float(w.gr[aidx] - anchor_typewell_gr)

    return {
        "align_corr": corr,
        "align_bias": float(np.nanmean(diff)),
        "align_mae": float(np.nanmean(np.abs(diff))),
        "align_rmse": float(np.sqrt(np.nanmean(diff * diff))),
        "align_std": float(np.nanstd(diff)),
        "align_visible_frac": float(mask.mean()),
        "anchor_typewell_gr": anchor_typewell_gr,
        "anchor_gr_diff": anchor_gr_diff,
    }


def visible_gr_calibration(w: Well) -> tuple[float, float]:
    """Fit typewell_GR(TVT_input) ~= scale * GR_h + offset on visible points."""
    mask = np.isfinite(w.tvt_input) & np.isfinite(w.gr)
    if mask.sum() < 16:
        return 1.0, 0.0
    tw_gr = interp_typewell_gr(w, w.tvt_input[mask])
    hg = w.gr[mask]
    ok = np.isfinite(tw_gr) & np.isfinite(hg)
    if ok.sum() < 16 or np.nanstd(hg[ok]) < 1e-6:
        return 1.0, 0.0
    a, b = np.polyfit(hg[ok], tw_gr[ok], deg=1)
    if not np.isfinite(a) or not np.isfinite(b):
        return 1.0, 0.0
    return float(a), float(b)


def rolling_gr_descriptors(values: np.ndarray, coord: np.ndarray, half_points: int) -> np.ndarray:
    """Window descriptors: mean, std, slope, roughness."""
    values, _ = interp_nan_1d(values)
    coord = np.asarray(coord, dtype=np.float64)
    n = len(values)
    if n == 0:
        return np.zeros((0, 4), dtype=np.float64)
    half_points = max(int(half_points), 1)
    kernel = np.ones(2 * half_points + 1, dtype=np.float64)
    valid = np.isfinite(values).astype(np.float64)
    v = np.where(np.isfinite(values), values, 0.0)
    count = np.convolve(valid, kernel, mode="same").clip(min=1.0)
    mean = np.convolve(v, kernel, mode="same") / count
    mean2 = np.convolve(v * v, kernel, mode="same") / count
    std = np.sqrt(np.maximum(mean2 - mean * mean, 0.0))
    dcoord = np.gradient(coord)
    dcoord = np.where(np.abs(dcoord) < 1e-9, 1.0, dcoord)
    slope = np.gradient(mean) / dcoord
    rough_signal = np.r_[0.0, np.abs(np.diff(v))]
    rough = np.convolve(rough_signal, kernel, mode="same") / count
    return np.column_stack([mean, std, slope, rough])


def local_gr_typewell_alignment_features(w: Well) -> np.ndarray:
    """Approximate local GR/typewell alignment features for each MD transition.

    Each horizontal GR window is represented by descriptors.  We calibrate GR_h
    to typewell scale using only visible TVT_input points, then find the nearest
    typewell descriptor window around the visible anchor.
    """
    key = (w.well_id, LOCAL_ALIGN_H_HALF_WINDOW, LOCAL_ALIGN_T_WINDOW_FT, LOCAL_ALIGN_RANGE_FT)
    cached = LOCAL_ALIGN_CACHE.get(key)
    if cached is not None:
        return cached
    n_steps = max(len(w.md) - 1, 0)
    out = np.zeros((n_steps, 6), dtype=np.float32)
    if n_steps == 0:
        LOCAL_ALIGN_CACHE[key] = out
        return out
    aidx = anchor_index(w)
    if aidx is None or len(w.t_tvt) < 8:
        LOCAL_ALIGN_CACHE[key] = out
        return out
    anchor_tvt = float(w.tvt_input[aidx])
    scale, offset = visible_gr_calibration(w)
    h_gr_filled, _ = interp_nan_1d(w.gr)
    h_gr_cal = scale * h_gr_filled + offset
    h_desc_point = rolling_gr_descriptors(h_gr_cal, w.md, LOCAL_ALIGN_H_HALF_WINDOW)
    h_desc = 0.5 * (h_desc_point[:-1] + h_desc_point[1:])

    valid_t = np.isfinite(w.t_tvt) & np.isfinite(w.t_gr)
    if valid_t.sum() < 8:
        LOCAL_ALIGN_CACHE[key] = out
        return out
    t_tvt = w.t_tvt[valid_t]
    t_gr = w.t_gr[valid_t]
    order = np.argsort(t_tvt)
    t_tvt = t_tvt[order]
    t_gr = t_gr[order]
    dt = np.nanmedian(np.diff(t_tvt))
    if not np.isfinite(dt) or dt <= 0:
        dt = 0.5
    t_half_points = max(1, int(round((LOCAL_ALIGN_T_WINDOW_FT / dt) / 2.0)))
    t_desc = rolling_gr_descriptors(t_gr, t_tvt, t_half_points)
    cand = np.isfinite(t_tvt) & np.all(np.isfinite(t_desc), axis=1)
    cand &= (t_tvt >= anchor_tvt - LOCAL_ALIGN_RANGE_FT) & (t_tvt <= anchor_tvt + LOCAL_ALIGN_RANGE_FT)
    if cand.sum() < 8:
        cand = np.isfinite(t_tvt) & np.all(np.isfinite(t_desc), axis=1)
    if cand.sum() < 8:
        LOCAL_ALIGN_CACHE[key] = out
        return out
    cand_desc = t_desc[cand]
    cand_tvt = t_tvt[cand]
    center = np.nanmean(cand_desc, axis=0)
    scale_desc = np.nanstd(cand_desc, axis=0)
    scale_desc = np.where(scale_desc < 1e-6, 1.0, scale_desc)
    tree = cKDTree((cand_desc - center) / scale_desc)
    q = (h_desc - center) / scale_desc
    q = np.where(np.isfinite(q), q, 0.0)
    k = 2 if len(cand_desc) >= 2 else 1
    dist, idx = tree.query(q, k=k)
    if k == 1:
        best_dist = np.asarray(dist, dtype=np.float64)
        best_idx = np.asarray(idx, dtype=int)
        margin = np.zeros_like(best_dist)
    else:
        best_dist = dist[:, 0]
        best_idx = idx[:, 0]
        margin = dist[:, 1] - dist[:, 0]
    best_tvt = cand_tvt[best_idx]
    offset_tvt = best_tvt - anchor_tvt
    best_gr_mean = cand_desc[best_idx, 0]
    out[:, 0] = (offset_tvt / max(LOCAL_ALIGN_RANGE_FT, 1.0)).astype(np.float32)
    out[:, 1] = best_dist.astype(np.float32)
    out[:, 2] = margin.astype(np.float32)
    out[:, 3] = (best_tvt - anchor_tvt).astype(np.float32)
    out[:, 4] = (h_desc[:, 0] - best_gr_mean).astype(np.float32)
    out[:, 5] = 1.0
    LOCAL_ALIGN_CACHE[key] = out
    return out


def step_features(
    w: Well,
    train_scope: str = "eval",
    include_gr: bool = False,
    include_gr_amp: bool = False,
    include_spatial_pe: bool = False,
    include_spatial_rbf: bool = False,
    include_align: bool = False,
    include_local_align: bool = False,
    include_visible_dtvt: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return transition features, dTVT target, and valid transition mask.

    Features at index i predict TVT[i+1] - TVT[i].
    """
    md = w.md
    dmd = np.diff(md)
    dx = np.diff(w.x) / dmd
    dy = np.diff(w.y) / dmd
    dz = np.diff(w.z) / dmd
    dtvt = np.diff(w.tvt) / dmd
    speed_xy = np.sqrt(dx * dx + dy * dy)
    speed_xyz = np.sqrt(dx * dx + dy * dy + dz * dz)
    sin_incl = dz / np.maximum(speed_xyz, 1e-9)
    cos_incl = speed_xy / np.maximum(speed_xyz, 1e-9)
    x_mid = 0.5 * (w.x[:-1] + w.x[1:])
    y_mid = 0.5 * (w.y[:-1] + w.y[1:])
    z_mid = 0.5 * (w.z[:-1] + w.z[1:])
    md_mid = 0.5 * (w.md[:-1] + w.md[1:])
    gr_filled, gr_valid = interp_nan_1d(w.gr)
    gr_mid = 0.5 * (gr_filled[:-1] + gr_filled[1:])
    dgr = np.diff(gr_filled) / dmd
    gr_pair_valid = gr_valid[:-1] * gr_valid[1:]

    aidx = anchor_index(w)
    if aidx is None:
        md_rel = np.zeros_like(md_mid)
        x_rel = np.zeros_like(x_mid)
        y_rel = np.zeros_like(y_mid)
        z_rel = np.zeros_like(z_mid)
    else:
        md_rel = md_mid - w.md[aidx]
        x_rel = x_mid - w.x[aidx]
        y_rel = y_mid - w.y[aidx]
        z_rel = z_mid - w.z[aidx]

    features = [
        dx,
        dy,
        dz,
        np.abs(dz),
        dz * dz,
        speed_xy,
        speed_xyz,
        sin_incl,
        cos_incl,
        md_rel,
        x_rel,
        y_rel,
        z_rel,
    ]
    if include_spatial_pe:
        r_rel = np.sqrt(x_rel * x_rel + y_rel * y_rel)
        theta = np.arctan2(y_rel, x_rel)
        dr_dmd = np.gradient(r_rel, md_mid) if len(r_rel) >= 3 else np.zeros_like(r_rel)
        dtheta_dmd = np.gradient(np.unwrap(theta), md_mid) if len(theta) >= 3 else np.zeros_like(theta)
        traj_dot_radial = (x_rel * dx + y_rel * dy) / np.maximum(r_rel, 1.0)
        features.extend(
            [
                r_rel,
                np.log1p(np.maximum(r_rel, 0.0)),
                np.sin(theta),
                np.cos(theta),
                dr_dmd,
                dtheta_dmd,
                traj_dot_radial,
                md_rel / np.maximum(np.nanmax(np.abs(md_rel)), 1.0),
                x_rel / np.maximum(np.nanmax(np.abs(x_rel)), 1.0),
                y_rel / np.maximum(np.nanmax(np.abs(y_rel)), 1.0),
                z_rel / np.maximum(np.nanmax(np.abs(z_rel)), 1.0),
            ]
        )
        for scale in (250.0, 500.0, 1000.0, 2500.0, 5000.0):
            features.extend(
                [
                    np.sin(x_rel / scale),
                    np.cos(x_rel / scale),
                    np.sin(y_rel / scale),
                    np.cos(y_rel / scale),
                    np.sin(r_rel / scale),
                    np.cos(r_rel / scale),
                ]
            )
    if include_spatial_rbf:
        # Deterministic RBF expansion in the anchor-relative XY frame.  This is
        # the DL analogue of the smooth A_rel=f(X-Xa,Y-Ya) experiment: features
        # are local Gaussian bumps rather than purely periodic positional codes.
        r_rel = np.sqrt(x_rel * x_rel + y_rel * y_rel)
        features.append(np.exp(-(r_rel * r_rel) / (2.0 * 500.0 * 500.0)))
        for radius, sigma in ((500.0, 500.0), (1500.0, 900.0), (3000.0, 1400.0), (6000.0, 2200.0)):
            for angle in np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False):
                cx = radius * np.cos(angle)
                cy = radius * np.sin(angle)
                d2 = (x_rel - cx) * (x_rel - cx) + (y_rel - cy) * (y_rel - cy)
                features.append(np.exp(-d2 / (2.0 * sigma * sigma)))
        for sigma in (500.0, 1000.0, 2000.0, 4000.0):
            features.append(np.exp(-(x_rel * x_rel) / (2.0 * sigma * sigma)))
            features.append(np.exp(-(y_rel * y_rel) / (2.0 * sigma * sigma)))
            features.append(np.exp(-(r_rel * r_rel) / (2.0 * sigma * sigma)))
    if include_gr:
        # Naive GR addition: only horizontal GR is used. Missing GR is linearly
        # filled inside the well, and gr_pair_valid tells the model whether the
        # original two endpoints were actually observed.
        features.extend(
            [
                gr_mid,
                dgr,
                np.abs(dgr),
                gr_pair_valid,
            ]
        )
    if include_gr_amp:
        # Local amplitude context: explicit GR envelope strength around each MD
        # transition.  This is deliberately horizontal-only and uses no hidden TVT.
        desc_short = rolling_gr_descriptors(gr_filled, md, half_points=16)
        desc_long = rolling_gr_descriptors(gr_filled, md, half_points=64)
        short_mid = 0.5 * (desc_short[:-1] + desc_short[1:])
        long_mid = 0.5 * (desc_long[:-1] + desc_long[1:])
        features.extend(
            [
                short_mid[:, 1],  # local GR amplitude/std
                long_mid[:, 1],  # broader GR amplitude/std
                short_mid[:, 1] - long_mid[:, 1],
                short_mid[:, 3],  # local roughness
                long_mid[:, 3],
                np.abs(short_mid[:, 2]),  # local envelope slope magnitude
            ]
        )
    if include_align:
        align = visible_alignment_summary(w)
        n = len(md_mid)
        features.extend(
            [
                np.full(n, align["align_corr"], dtype=np.float64),
                np.full(n, align["align_bias"], dtype=np.float64),
                np.full(n, align["align_mae"], dtype=np.float64),
                np.full(n, align["align_rmse"], dtype=np.float64),
                np.full(n, align["align_std"], dtype=np.float64),
                np.full(n, align["align_visible_frac"], dtype=np.float64),
                np.full(n, align["anchor_typewell_gr"], dtype=np.float64),
                np.full(n, align["anchor_gr_diff"], dtype=np.float64),
                gr_mid - align["anchor_typewell_gr"],
                gr_mid - align["align_bias"] - align["anchor_typewell_gr"],
            ]
        )
    if include_local_align:
        local_align = local_gr_typewell_alignment_features(w)
        features.extend([local_align[:, j] for j in range(local_align.shape[1])])
    if include_visible_dtvt:
        visible_pair = np.isfinite(w.tvt_input[:-1]) & np.isfinite(w.tvt_input[1:]) & np.isfinite(dmd) & (dmd > 0)
        tvt_slope = np.zeros_like(dmd, dtype=np.float64)
        tvt_slope[visible_pair] = np.diff(w.tvt_input)[visible_pair] / dmd[visible_pair]
        if np.any(visible_pair):
            idx = np.arange(len(dmd))
            src = np.flatnonzero(visible_pair)
            prev_src = np.searchsorted(src, idx, side="right") - 1
            has_prev = prev_src >= 0
            carried = np.zeros_like(tvt_slope)
            carried[has_prev] = tvt_slope[src[prev_src[has_prev]]]
            dist_since = np.full_like(dmd, 1e6, dtype=np.float64)
            dist_since[has_prev] = np.maximum(md_mid[has_prev] - md_mid[src[prev_src[has_prev]]], 0.0)
        else:
            carried = np.zeros_like(tvt_slope)
            dist_since = np.full_like(dmd, 1e6, dtype=np.float64)
        tail = np.flatnonzero(visible_pair)
        tail_slope = np.zeros_like(dmd, dtype=np.float64)
        if len(tail):
            tail_n = tail[-min(64, len(tail)) :]
            tail_slope[:] = float(np.nanmedian(tvt_slope[tail_n]))
        features.extend(
            [
                carried,
                tail_slope,
                np.abs(carried),
                visible_pair.astype(np.float64),
                np.log1p(np.maximum(dist_since, 0.0)),
            ]
        )
    xfeat = np.column_stack(features)
    valid = (
        np.isfinite(dmd)
        & (dmd > 0)
        & np.isfinite(dtvt)
        & np.all(np.isfinite(xfeat), axis=1)
    )
    if train_scope == "eval":
        valid &= w.eval_mask[1:]
    elif train_scope == "all":
        pass
    else:
        raise ValueError(f"unknown train_scope={train_scope!r}")
    return xfeat.astype(np.float32), dtvt.astype(np.float32), valid


def compute_stats(
    wells: list[Well],
    train_scope: str,
    include_gr: bool,
    include_gr_amp: bool,
    include_spatial_pe: bool,
    include_spatial_rbf: bool,
    include_align: bool,
    include_local_align: bool,
    include_visible_dtvt: bool,
) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, float]]:
    n = 0
    sx = None
    ssx = None
    y_chunks: list[np.ndarray] = []
    for w in wells:
        x, y, valid = step_features(
            w,
            train_scope,
            include_gr,
            include_gr_amp,
            include_spatial_pe,
            include_spatial_rbf,
            include_align,
            include_local_align,
            include_visible_dtvt,
        )
        x = x[valid]
        y = y[valid]
        if len(y) == 0:
            continue
        if sx is None:
            sx = np.zeros(x.shape[1], dtype=np.float64)
            ssx = np.zeros(x.shape[1], dtype=np.float64)
        n += len(y)
        sx += x.sum(axis=0)
        ssx += (x.astype(np.float64) * x.astype(np.float64)).sum(axis=0)
        y_chunks.append(y)
    if n == 0 or sx is None or ssx is None:
        raise RuntimeError("no valid sequence steps")
    mean = sx / n
    std = np.sqrt(np.maximum(ssx / n - mean * mean, 1e-12))
    y_all = np.concatenate(y_chunks).astype(np.float32)
    y_mean = float(np.mean(y_all))
    y_std = float(max(np.std(y_all), 1e-6))
    stats = {
        "n_steps": int(n),
        "y_mean": y_mean,
        "y_std": y_std,
        "y_p005": float(np.percentile(y_all, 0.5)),
        "y_p995": float(np.percentile(y_all, 99.5)),
        "y_abs_p95": float(np.percentile(np.abs(y_all), 95.0)),
    }
    return mean.astype(np.float32), std.astype(np.float32), y_mean, y_std, stats


class GeometryChunkDataset(Dataset):
    def __init__(
        self,
        wells: list[Well],
        train_scope: str,
        x_mean: np.ndarray,
        x_std: np.ndarray,
        y_mean: float,
        y_std: float,
        chunk_len: int,
        steps_per_epoch: int,
        seed: int,
        include_gr: bool,
        include_gr_amp: bool,
        include_spatial_pe: bool,
        include_spatial_rbf: bool,
        include_align: bool,
        include_local_align: bool,
        include_visible_dtvt: bool,
    ) -> None:
        self.items = []
        for w in wells:
            x, y, valid = step_features(
                w,
                train_scope,
                include_gr,
                include_gr_amp,
                include_spatial_pe,
                include_spatial_rbf,
                include_align,
                include_local_align,
                include_visible_dtvt,
            )
            if valid.sum() < 8:
                continue
            self.items.append((w.well_id, x, y, valid))
        if not self.items:
            raise RuntimeError("empty GeometryChunkDataset")
        self.x_mean = x_mean.astype(np.float32)
        self.x_std = x_std.astype(np.float32)
        self.y_mean = float(y_mean)
        self.y_std = float(y_std)
        self.chunk_len = int(chunk_len)
        self.steps_per_epoch = int(steps_per_epoch)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, x, y, valid = self.rng.choice(self.items)
        valid_idx = np.flatnonzero(valid)
        center = int(self.rng.choice(valid_idx))
        lo = max(0, center - self.chunk_len // 2)
        hi = min(len(y), lo + self.chunk_len)
        lo = max(0, hi - self.chunk_len)
        xs = (x[lo:hi] - self.x_mean) / self.x_std
        ys = (y[lo:hi] - self.y_mean) / self.y_std
        mask = valid[lo:hi].astype(np.float32)
        if len(ys) < self.chunk_len:
            pad = self.chunk_len - len(ys)
            xs = np.pad(xs, ((0, pad), (0, 0)), constant_values=0.0)
            ys = np.pad(ys, (0, pad), constant_values=0.0)
            mask = np.pad(mask, (0, pad), constant_values=0.0)
        return torch.from_numpy(xs.astype(np.float32)), torch.from_numpy(ys.astype(np.float32)), torch.from_numpy(mask)


class DeltaRNN(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden: int,
        layers: int,
        model: str,
        dropout: float,
        bidirectional: bool,
    ) -> None:
        super().__init__()
        self.input = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        rnn_cls = nn.GRU if model in {"gru", "bigru"} else nn.LSTM
        self.bidirectional = bool(bidirectional or model == "bigru")
        self.rnn = rnn_cls(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
            bidirectional=self.bidirectional,
        )
        out_dim = hidden * (2 if self.bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input(x)
        h, _ = self.rnn(h)
        return self.head(h).squeeze(-1)


def masked_losses(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    curve_weight: float,
    huber_beta: float,
    delta_l2_weight: float,
    slope_smooth_weight: float,
    slope_huber_beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mask_bool = mask > 0.5
    if not mask_bool.any():
        z = pred.sum() * 0.0
        return z, z, z, z
    local = nn.functional.smooth_l1_loss(pred[mask_bool], target[mask_bool], beta=huber_beta)
    cum_mask = torch.cumsum(mask, dim=1).clamp_min(1.0)
    curve_error = torch.cumsum((pred - target) * mask, dim=1) / torch.sqrt(cum_mask)
    curve = nn.functional.smooth_l1_loss(
        curve_error[mask_bool],
        torch.zeros_like(curve_error[mask_bool]),
        beta=max(huber_beta, 0.05),
    )
    delta_l2 = torch.mean(pred[mask_bool] * pred[mask_bool])
    pair_mask = (mask[:, 1:] > 0.5) & (mask[:, :-1] > 0.5)
    if pair_mask.any():
        slope_jump = pred[:, 1:] - pred[:, :-1]
        smooth = nn.functional.smooth_l1_loss(
            slope_jump[pair_mask],
            torch.zeros_like(slope_jump[pair_mask]),
            beta=slope_huber_beta,
        )
    else:
        smooth = pred.sum() * 0.0
    total = local + curve_weight * curve + delta_l2_weight * delta_l2 + slope_smooth_weight * smooth
    return total, local, curve, smooth


def baseline_constant_anchor(w: Well) -> np.ndarray:
    aidx = anchor_index(w)
    pred = np.full(len(w.md), np.nan, dtype=np.float64)
    if aidx is not None:
        pred[aidx:] = float(w.tvt_input[aidx])
    return pred


def rmse(pred: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    ok = mask & np.isfinite(pred) & np.isfinite(y)
    if not np.any(ok):
        return float("nan")
    return float(np.sqrt(np.mean((pred[ok] - y[ok]) ** 2)))


@torch.no_grad()
def predict_well(
    model: DeltaRNN,
    w: Well,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    y_mean: float,
    y_std: float,
    device: torch.device,
    clip_delta: tuple[float, float] | None,
    include_gr: bool,
    include_gr_amp: bool,
    include_spatial_pe: bool,
    include_spatial_rbf: bool,
    include_align: bool,
    include_local_align: bool,
    include_visible_dtvt: bool,
) -> np.ndarray:
    x, _, valid = step_features(w, "all", include_gr, include_gr_amp, include_spatial_pe, include_spatial_rbf, include_align, include_local_align, include_visible_dtvt)
    xs = (x - x_mean) / x_std
    inp = torch.from_numpy(xs.astype(np.float32)).unsqueeze(0).to(device)
    model.eval()
    pred_norm = model(inp).squeeze(0).detach().cpu().numpy()
    delta = pred_norm * y_std + y_mean
    delta[~valid] = 0.0
    if clip_delta is not None:
        delta = np.clip(delta, clip_delta[0], clip_delta[1])
    out = np.full(len(w.md), np.nan, dtype=np.float64)
    aidx = anchor_index(w)
    if aidx is None:
        return out
    out[aidx] = float(w.tvt_input[aidx])
    for i in range(aidx, len(w.md) - 1):
        out[i + 1] = out[i] + delta[i] * (w.md[i + 1] - w.md[i])
    return out


def evaluate(
    model: DeltaRNN,
    wells: list[Well],
    x_mean: np.ndarray,
    x_std: np.ndarray,
    y_mean: float,
    y_std: float,
    device: torch.device,
    clip_delta: tuple[float, float] | None,
    include_gr: bool,
    include_gr_amp: bool,
    include_spatial_pe: bool,
    include_spatial_rbf: bool,
    include_align: bool,
    include_local_align: bool,
    include_visible_dtvt: bool,
) -> pd.DataFrame:
    rows = []
    for w in wells:
        anchor_pred = baseline_constant_anchor(w)
        rnn_pred = predict_well(
            model,
            w,
            x_mean,
            x_std,
            y_mean,
            y_std,
            device,
            clip_delta,
            include_gr,
            include_gr_amp,
            include_spatial_pe,
            include_spatial_rbf,
            include_align,
            include_local_align,
            include_visible_dtvt,
        )
        rows.append(
            {
                "well_id": w.well_id,
                "n": int(len(w.md)),
                "n_eval": int(np.sum(w.eval_mask)),
                "anchor_rmse": rmse(anchor_pred, w.tvt, w.eval_mask),
                "rnn_rmse": rmse(rnn_pred, w.tvt, w.eval_mask),
            }
        )
    return pd.DataFrame(rows)


def plot_examples(
    model: DeltaRNN,
    wells: list[Well],
    rows: pd.DataFrame,
    x_mean: np.ndarray,
    x_std: np.ndarray,
    y_mean: float,
    y_std: float,
    device: torch.device,
    clip_delta: tuple[float, float] | None,
    include_gr: bool,
    include_gr_amp: bool,
    include_spatial_pe: bool,
    include_spatial_rbf: bool,
    include_align: bool,
    include_local_align: bool,
    include_visible_dtvt: bool,
    out_dir: Path,
) -> None:
    if rows.empty:
        return
    chosen = []
    rows = rows.copy()
    rows["gain"] = rows["anchor_rmse"] - rows["rnn_rmse"]
    for q in [0.15, 0.5, 0.85]:
        target = rows["gain"].quantile(q)
        chosen.append(str(rows.loc[(rows["gain"] - target).abs().idxmin(), "well_id"]))
    by_id = {w.well_id: w for w in wells}
    fig, axes = plt.subplots(len(chosen), 1, figsize=(12, 3.6 * len(chosen)))
    if len(chosen) == 1:
        axes = [axes]
    for ax, well_id in zip(axes, chosen):
        w = by_id[well_id]
        anchor_pred = baseline_constant_anchor(w)
        rnn_pred = predict_well(
            model,
            w,
            x_mean,
            x_std,
            y_mean,
            y_std,
            device,
            clip_delta,
            include_gr,
            include_gr_amp,
            include_spatial_pe,
            include_spatial_rbf,
            include_align,
            include_local_align,
            include_visible_dtvt,
        )
        visible = np.isfinite(w.tvt_input)
        row = rows[rows["well_id"] == well_id].iloc[0]
        ax.plot(w.md, w.tvt, color="black", lw=1.2, label="true TVT")
        ax.plot(w.md, anchor_pred, color="#9e9e9e", lw=1.0, label="anchor")
        ax.plot(w.md, rnn_pred, color="#d7191c", lw=1.0, label="RNN")
        ax.scatter(w.md[visible], w.tvt_input[visible], s=4, color="#2ca25f", label="TVT_input")
        ax.axvline(w.md[np.flatnonzero(visible)[-1]], color="gray", ls="--", lw=1)
        ax.set_title(
            f"{well_id} | anchor={row['anchor_rmse']:.2f} ft | RNN={row['rnn_rmse']:.2f} ft | gain={row['gain']:.2f}"
        )
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("MD")
    fig.tight_layout()
    fig.savefig(out_dir / "geometry_delta_tvt_rnn_examples.png", dpi=160)
    plt.close(fig)


def run_fold(args: argparse.Namespace, fold: int, wells: list[Well], fold_assign: np.ndarray, device: torch.device) -> pd.DataFrame:
    train_wells = [w for i, w in enumerate(wells) if fold_assign[i] != fold]
    val_wells = [w for i, w in enumerate(wells) if fold_assign[i] == fold]
    x_mean, x_std, y_mean, y_std, stats = compute_stats(
        train_wells,
        args.train_scope,
        args.include_gr,
        args.include_gr_amp,
        args.include_spatial_pe,
        args.include_spatial_rbf,
        args.include_align,
        args.include_local_align,
        args.include_visible_dtvt,
    )
    if args.target_center == "zero":
        y_mean = 0.0
    clip = (stats["y_p005"], stats["y_p995"]) if args.clip_delta else None
    dataset = GeometryChunkDataset(
        train_wells,
        args.train_scope,
        x_mean,
        x_std,
        y_mean,
        y_std,
        args.chunk_len,
        args.steps_per_epoch,
        args.seed + fold * 1009,
        args.include_gr,
        args.include_gr_amp,
        args.include_spatial_pe,
        args.include_spatial_rbf,
        args.include_align,
        args.include_local_align,
        args.include_visible_dtvt,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    model = DeltaRNN(
        in_features=len(x_mean),
        hidden=args.hidden,
        layers=args.layers,
        model=args.model,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_score = math.inf
    best_state = None
    bad = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        locals_ = []
        curves = []
        smooths = []
        grad_norms = []
        for xb, yb, mb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            mb = mb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss, local, curve, smooth = masked_losses(
                pred,
                yb,
                mb,
                args.curve_loss_weight,
                args.huber_beta,
                args.delta_l2_weight,
                args.slope_smooth_weight,
                args.slope_huber_beta,
            )
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).detach().cpu())
            opt.step()
            losses.append(float(loss.detach().cpu()))
            locals_.append(float(local.detach().cpu()))
            curves.append(float(curve.detach().cpu()))
            smooths.append(float(smooth.detach().cpu()))
            grad_norms.append(grad)
        val = evaluate(
            model,
            val_wells,
            x_mean,
            x_std,
            y_mean,
            y_std,
            device,
            clip,
            args.include_gr,
            args.include_gr_amp,
            args.include_spatial_pe,
            args.include_spatial_rbf,
            args.include_align,
            args.include_local_align,
            args.include_visible_dtvt,
        )
        score = float(np.average(val["rnn_rmse"], weights=val["n_eval"]))
        anchor = float(np.average(val["anchor_rmse"], weights=val["n_eval"]))
        improved = score < best_score - args.min_delta
        if improved:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        print(
            f"[geom-rnn] fold={fold} ep={epoch:03d}/{args.epochs:03d} "
            f"loss={np.mean(losses):.5f} local={np.mean(locals_):.5f} "
            f"curve={np.mean(curves):.5f} c1={np.mean(smooths):.5f} "
            f"anchor={anchor:.2f} rnn={score:.2f} best={best_score:.2f} bad={bad}/{args.patience} "
            f"grad95={np.percentile(grad_norms,95):.2f}"
        )
        if bad >= args.patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    val = evaluate(
        model,
        val_wells,
        x_mean,
        x_std,
        y_mean,
        y_std,
        device,
        clip,
        args.include_gr,
        args.include_gr_amp,
        args.include_spatial_pe,
        args.include_spatial_rbf,
        args.include_align,
        args.include_local_align,
        args.include_visible_dtvt,
    )
    val["fold"] = fold
    fold_dir = Path(args.out_dir) / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "stats": stats,
            "args": vars(args),
        },
        fold_dir / "best.pt",
    )
    if args.plot_examples:
        plot_examples(
            model,
            val_wells,
            val,
            x_mean,
            x_std,
            y_mean,
            y_std,
            device,
            clip,
            args.include_gr,
            args.include_gr_amp,
            args.include_spatial_pe,
            args.include_spatial_rbf,
            args.include_align,
            args.include_local_align,
            args.include_visible_dtvt,
            fold_dir,
        )
    return val


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", default="data/npz/rogii")
    ap.add_argument("--out-dir", default="outputs/geometry_delta_tvt_rnn")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-wells", type=int, default=None)
    ap.add_argument("--model", choices=["bigru", "gru", "lstm"], default="bigru")
    ap.add_argument("--bidirectional", action="store_true")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--chunk-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=400)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--curve-loss-weight", type=float, default=0.35)
    ap.add_argument("--delta-l2-weight", type=float, default=0.01)
    ap.add_argument("--slope-smooth-weight", type=float, default=0.0)
    ap.add_argument("--slope-huber-beta", type=float, default=0.05)
    ap.add_argument("--huber-beta", type=float, default=0.05)
    ap.add_argument("--target-center", choices=["zero", "mean"], default="zero")
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-delta", type=float, default=0.01)
    ap.add_argument("--train-scope", choices=["all", "eval"], default="eval")
    ap.add_argument("--clip-delta", action="store_true")
    ap.add_argument("--include-gr", action="store_true")
    ap.add_argument("--include-gr-amp", action="store_true")
    ap.add_argument("--include-spatial-pe", action="store_true")
    ap.add_argument("--include-spatial-rbf", action="store_true")
    ap.add_argument("--include-align", action="store_true")
    ap.add_argument("--include-local-align", action="store_true")
    ap.add_argument("--include-visible-dtvt", action="store_true")
    ap.add_argument("--local-align-h-half-window", type=int, default=64)
    ap.add_argument("--local-align-t-window-ft", type=float, default=8.0)
    ap.add_argument("--local-align-range-ft", type=float, default=160.0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--plot-examples", action="store_true")
    args = ap.parse_args()

    global LOCAL_ALIGN_H_HALF_WINDOW, LOCAL_ALIGN_T_WINDOW_FT, LOCAL_ALIGN_RANGE_FT
    LOCAL_ALIGN_H_HALF_WINDOW = int(args.local_align_h_half_window)
    LOCAL_ALIGN_T_WINDOW_FT = float(args.local_align_t_window_ft)
    LOCAL_ALIGN_RANGE_FT = float(args.local_align_range_ft)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    paths = load_index(Path(args.npz_root), "train")
    if args.max_wells:
        paths = paths[: args.max_wells]
    wells = [load_well(p) for p in paths]
    assign = fold_ids(len(wells), args.n_folds, args.seed)
    folds = [args.fold] if args.fold is not None else list(range(args.n_folds))
    print(f"[geom-rnn] device={device} wells={len(wells)} folds={folds} model={args.model}")
    rows = []
    for fold in folds:
        rows.append(run_fold(args, fold, wells, assign, device))
    result = pd.concat(rows, ignore_index=True)
    result.to_csv(out_dir / "geometry_delta_tvt_rnn_oof_by_well.csv", index=False)
    summary = {
        "n_wells": int(len(result)),
        "n_folds_run": int(len(folds)),
        "anchor_rmse_weighted": float(np.average(result["anchor_rmse"], weights=result["n_eval"])),
        "rnn_rmse_weighted": float(np.average(result["rnn_rmse"], weights=result["n_eval"])),
        "anchor_rmse_mean": float(result["anchor_rmse"].mean()),
        "rnn_rmse_mean": float(result["rnn_rmse"].mean()),
        "anchor_rmse_median": float(result["anchor_rmse"].median()),
        "rnn_rmse_median": float(result["rnn_rmse"].median()),
        "frac_rnn_better": float(np.mean(result["rnn_rmse"] < result["anchor_rmse"])),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.Series(summary).to_string())
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
