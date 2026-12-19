#!/usr/bin/env python3
"""Structural kriging baselines for hidden TVT prediction.

This script explores kriging by increasing difficulty while keeping the first
formulation interpretable:

    A(MD) = TVT(MD) + Z(MD)
    A(MD) = drift(MD) + residual(MD)

The drift is fitted on visible TVT_input samples before the last anchor. The
residual is kriged forward from the same visible samples. Predictions are then:

    TVT_hat = A_hat - Z

Stage 1: 1D MD covariance.
Stage 2: optional anisotropic coordinates, e.g. MD+Z or X+Y+Z.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"
DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


@dataclass
class KrigingConfig:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/structural_kriging_oof"
    jobs: int = 8
    stride: int = 4
    max_wells: int = 0
    max_visible: int = 256
    tail_ft: float = 800.0
    drift_kind: str = "tail_dip"
    drift_decay_ft: float = 1200.0
    drift_rate_clip: float = 0.0
    blend_ft: float = 1200.0
    blend_power: float = 1.0
    drift_order: int = 1
    coord_mode: str = "md"
    kriging_mode: str = "simple"
    kernel: str = "exp"
    range_md: float = 800.0
    range_z: float = 120.0
    range_xy: float = 1500.0
    nugget: float = 1.0
    residual_scale_floor: float = 1.0
    residual_mean: str = "zero"
    residual_gain: float = 1.0
    residual_decay_ft: float = 0.0
    fit_variogram: bool = False
    variogram_range_mults: str = "0.25,0.5,1.0,1.5,2.0,3.0"
    ridge: float = 1e-6
    seed: int = 0
    plot_examples: int = 8


def rmse(e: np.ndarray) -> float:
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e * e))) if len(e) else float("nan")


def finite_tail_indices(md: np.ndarray, visible: np.ndarray, anchor_idx: int, tail_ft: float, max_visible: int) -> np.ndarray:
    idx = np.flatnonzero(visible & (np.arange(len(md)) <= anchor_idx))
    if len(idx) == 0:
        return idx
    tail = idx[md[idx] >= md[anchor_idx] - float(tail_ft)]
    if len(tail) >= max(8, min(32, max_visible // 2)):
        idx = tail
    if max_visible > 0 and len(idx) > max_visible:
        idx = idx[-max_visible:]
    return idx


def drift_design(
    md: np.ndarray,
    z: np.ndarray,
    anchor_md: float,
    anchor_z: float,
    order: int,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    anchor_x: float | None = None,
    anchor_y: float | None = None,
    range_xy: float = 1500.0,
) -> np.ndarray:
    md_norm = (np.asarray(md, dtype=float) - float(anchor_md)) / 1000.0
    cols = [np.ones_like(md_norm)]
    for p in range(1, int(order) + 1):
        cols.append(md_norm**p)
    # A=TVT+Z is already a structural coordinate, but adding relative Z gives
    # the drift enough freedom to absorb simple dip/inclination effects.
    cols.append((np.asarray(z, dtype=float) - float(anchor_z)) / 1000.0)
    if x is not None and y is not None and anchor_x is not None and anchor_y is not None:
        xy_scale = max(float(range_xy), 1e-6)
        cols.append((np.asarray(x, dtype=float) - float(anchor_x)) / xy_scale)
        cols.append((np.asarray(y, dtype=float) - float(anchor_y)) / xy_scale)
    return np.column_stack(cols)


def fit_drift(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    x = x[ok]
    y = y[ok]
    if len(y) == 0:
        return np.zeros(x.shape[1] if x.ndim == 2 else 1, dtype=float)
    xtx = x.T @ x
    reg = np.eye(xtx.shape[0], dtype=float) * float(ridge)
    reg[0, 0] = 0.0
    return np.linalg.solve(xtx + reg, x.T @ y)


def anchored_tail_dip_rate(md: np.ndarray, z: np.ndarray, tvt_input: np.ndarray, obs_idx: np.ndarray, anchor_md: float) -> float:
    if len(obs_idx) < 2:
        return 0.0
    a_obs = tvt_input[obs_idx] + z[obs_idx]
    x = md[obs_idx] - anchor_md
    ok = np.isfinite(x) & np.isfinite(a_obs)
    if ok.sum() < 2:
        return 0.0
    return float(np.polyfit(x[ok], a_obs[ok], 1)[0])


def clipped_rate(rate: float, clip: float) -> float:
    if not np.isfinite(rate):
        return 0.0
    if clip and clip > 0:
        return float(np.clip(rate, -float(clip), float(clip)))
    return float(rate)


def drift_a_values(
    kind: str,
    md_query: np.ndarray,
    z_query: np.ndarray,
    md_obs: np.ndarray,
    z_obs: np.ndarray,
    a_obs: np.ndarray,
    anchor_md: float,
    anchor_z: float,
    anchor_tvt: float,
    obs_idx: np.ndarray,
    md_all: np.ndarray,
    z_all: np.ndarray,
    tvt_input_all: np.ndarray,
    order: int,
    ridge: float,
    drift_decay_ft: float,
    drift_rate_clip: float,
    blend_ft: float,
    blend_power: float,
    x_query: np.ndarray | None = None,
    y_query: np.ndarray | None = None,
    x_obs: np.ndarray | None = None,
    y_obs: np.ndarray | None = None,
    anchor_x: float | None = None,
    anchor_y: float | None = None,
    range_xy: float = 1500.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    anchor_a = float(anchor_tvt + anchor_z)
    if kind == "hold":
        # Holding TVT constant means A follows Z.
        return (anchor_tvt + z_query).astype(float), None
    if kind == "tail_dip":
        rate_a = anchored_tail_dip_rate(md_all, z_all, tvt_input_all, obs_idx, anchor_md)
        return (anchor_a + rate_a * (md_query - anchor_md)).astype(float), np.asarray([anchor_a, rate_a])
    if kind == "tail_dip_clip":
        raw_rate = anchored_tail_dip_rate(md_all, z_all, tvt_input_all, obs_idx, anchor_md)
        rate_a = clipped_rate(raw_rate, drift_rate_clip)
        return (anchor_a + rate_a * (md_query - anchor_md)).astype(float), np.asarray([anchor_a, rate_a, raw_rate])
    if kind == "tail_dip_decay":
        rate_a = anchored_tail_dip_rate(md_all, z_all, tvt_input_all, obs_idx, anchor_md)
        dt = np.asarray(md_query, dtype=float) - anchor_md
        h = max(float(drift_decay_ft), 1e-6)
        forward = dt > 0
        a = anchor_a + rate_a * dt
        a[forward] = anchor_a + rate_a * h * (1.0 - np.exp(-dt[forward] / h))
        return a.astype(float), np.asarray([anchor_a, rate_a, h])
    if kind == "blend_hold_taildip":
        rate_a = anchored_tail_dip_rate(md_all, z_all, tvt_input_all, obs_idx, anchor_md)
        hold_a = anchor_tvt + np.asarray(z_query, dtype=float)
        dip_a = anchor_a + rate_a * (np.asarray(md_query, dtype=float) - anchor_md)
        dt = np.maximum(np.asarray(md_query, dtype=float) - anchor_md, 0.0)
        w = np.exp(-np.power(dt / max(float(blend_ft), 1e-6), max(float(blend_power), 1e-6)))
        return (hold_a + w * (dip_a - hold_a)).astype(float), np.asarray([anchor_a, rate_a, blend_ft])
    if kind == "blend_hold_taildip_clip":
        raw_rate = anchored_tail_dip_rate(md_all, z_all, tvt_input_all, obs_idx, anchor_md)
        rate_a = clipped_rate(raw_rate, drift_rate_clip)
        hold_a = anchor_tvt + np.asarray(z_query, dtype=float)
        dip_a = anchor_a + rate_a * (np.asarray(md_query, dtype=float) - anchor_md)
        dt = np.maximum(np.asarray(md_query, dtype=float) - anchor_md, 0.0)
        w = np.exp(-np.power(dt / max(float(blend_ft), 1e-6), max(float(blend_power), 1e-6)))
        return (hold_a + w * (dip_a - hold_a)).astype(float), np.asarray([anchor_a, rate_a, raw_rate, blend_ft])
    if kind == "blend_hold_taildip_tvt":
        rate_a = anchored_tail_dip_rate(md_all, z_all, tvt_input_all, obs_idx, anchor_md)
        dip_tvt = (anchor_a + rate_a * (np.asarray(md_query, dtype=float) - anchor_md)) - np.asarray(z_query, dtype=float)
        hold_tvt = np.full_like(dip_tvt, anchor_tvt, dtype=float)
        dt = np.maximum(np.asarray(md_query, dtype=float) - anchor_md, 0.0)
        w = np.exp(-np.power(dt / max(float(blend_ft), 1e-6), max(float(blend_power), 1e-6)))
        return (hold_tvt + w * (dip_tvt - hold_tvt) + np.asarray(z_query, dtype=float)).astype(float), np.asarray(
            [anchor_a, rate_a, blend_ft]
        )
    if kind == "blend_hold_taildip_tvt_clip":
        raw_rate = anchored_tail_dip_rate(md_all, z_all, tvt_input_all, obs_idx, anchor_md)
        rate_a = clipped_rate(raw_rate, drift_rate_clip)
        dip_tvt = (anchor_a + rate_a * (np.asarray(md_query, dtype=float) - anchor_md)) - np.asarray(z_query, dtype=float)
        hold_tvt = np.full_like(dip_tvt, anchor_tvt, dtype=float)
        dt = np.maximum(np.asarray(md_query, dtype=float) - anchor_md, 0.0)
        w = np.exp(-np.power(dt / max(float(blend_ft), 1e-6), max(float(blend_power), 1e-6)))
        return (hold_tvt + w * (dip_tvt - hold_tvt) + np.asarray(z_query, dtype=float)).astype(float), np.asarray(
            [anchor_a, rate_a, raw_rate, blend_ft]
        )
    if kind in {"poly", "poly_xy"}:
        use_xy = kind == "poly_xy"
        design_obs = drift_design(
            md_obs,
            z_obs,
            anchor_md,
            anchor_z,
            order,
            x=x_obs if use_xy else None,
            y=y_obs if use_xy else None,
            anchor_x=anchor_x if use_xy else None,
            anchor_y=anchor_y if use_xy else None,
            range_xy=range_xy,
        )
        coef = fit_drift(design_obs, a_obs, ridge)
        design_query = drift_design(
            md_query,
            z_query,
            anchor_md,
            anchor_z,
            order,
            x=x_query if use_xy else None,
            y=y_query if use_xy else None,
            anchor_x=anchor_x if use_xy else None,
            anchor_y=anchor_y if use_xy else None,
            range_xy=range_xy,
        )
        return (design_query @ coef).astype(float), coef
    raise ValueError(f"unknown drift_kind={kind!r}")


def scaled_coords(
    mode: str,
    md: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    anchor_md: float,
    anchor_x: float,
    anchor_y: float,
    anchor_z: float,
    cfg: KrigingConfig,
) -> np.ndarray:
    md_c = (md - anchor_md) / max(float(cfg.range_md), 1e-6)
    if mode == "md":
        return md_c[:, None]
    z_c = (z - anchor_z) / max(float(cfg.range_z), 1e-6)
    if mode == "mdz":
        return np.column_stack([md_c, z_c])
    if mode == "xyz":
        return np.column_stack(
            [
                (x - anchor_x) / max(float(cfg.range_xy), 1e-6),
                (y - anchor_y) / max(float(cfg.range_xy), 1e-6),
                z_c,
            ]
        )
    if mode == "mdxyz":
        return np.column_stack(
            [
                md_c,
                (x - anchor_x) / max(float(cfg.range_xy), 1e-6),
                (y - anchor_y) / max(float(cfg.range_xy), 1e-6),
                z_c,
            ]
        )
    raise ValueError(f"unknown coord_mode={mode!r}")


def kernel_from_distance(d: np.ndarray, kernel: str) -> np.ndarray:
    d = np.maximum(np.asarray(d, dtype=float), 0.0)
    if kernel == "exp":
        return np.exp(-d)
    if kernel == "matern32":
        r = np.sqrt(3.0) * d
        return (1.0 + r) * np.exp(-r)
    if kernel == "matern52":
        r = np.sqrt(5.0) * d
        return (1.0 + r + r * r / 3.0) * np.exp(-r)
    raise ValueError(f"unknown kernel={kernel!r}")


def pairwise_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def parse_float_list(text: str) -> list[float]:
    vals = []
    for part in str(text).split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    return vals or [1.0]


def fit_variogram_scale(
    obs_coord: np.ndarray,
    obs_resid: np.ndarray,
    cfg: KrigingConfig,
) -> tuple[float, float]:
    """Fit sill and an effective range multiplier by least squares.

    Coordinates are already scaled by configured ranges. The fitted multiplier
    changes the effective range without mutating the coordinates.
    """
    n = len(obs_resid)
    if n < 4:
        centered = obs_resid - np.nanmean(obs_resid)
        return max(float(np.nanvar(centered)), float(cfg.residual_scale_floor) ** 2), 1.0
    d = pairwise_distance(obs_coord, obs_coord)
    iu = np.triu_indices(n, k=1)
    h = d[iu]
    g = 0.5 * (obs_resid[iu[0]] - obs_resid[iu[1]]) ** 2
    ok = np.isfinite(h) & np.isfinite(g) & (h > 0)
    h = h[ok]
    g = g[ok]
    if len(g) < 8:
        centered = obs_resid - np.nanmean(obs_resid)
        return max(float(np.nanvar(centered)), float(cfg.residual_scale_floor) ** 2), 1.0
    nug = max(float(cfg.nugget), 1e-6) ** 2
    best = None
    for mult in parse_float_list(cfg.variogram_range_mults):
        mult = max(float(mult), 1e-6)
        corr = kernel_from_distance(h / mult, cfg.kernel)
        x = 1.0 - corr
        denom = float(np.sum(x * x))
        if denom <= 1e-12:
            continue
        sill = float(np.sum(np.maximum(g - nug, 0.0) * x) / denom)
        sill = max(sill, float(cfg.residual_scale_floor) ** 2)
        pred_g = nug + sill * x
        loss = float(np.mean((pred_g - g) ** 2))
        if best is None or loss < best[0]:
            best = (loss, sill, mult)
    if best is None:
        centered = obs_resid - np.nanmean(obs_resid)
        return max(float(np.nanvar(centered)), float(cfg.residual_scale_floor) ** 2), 1.0
    return float(best[1]), float(best[2])


def trend_basis(coord: np.ndarray, mode: str) -> np.ndarray:
    ones = np.ones((coord.shape[0], 1), dtype=float)
    if mode == "ordinary":
        return ones
    if mode == "universal":
        return np.column_stack([ones, coord])
    raise ValueError(f"trend basis not defined for kriging_mode={mode!r}")


def solve_ordinary_or_universal_kriging(
    obs_coord: np.ndarray,
    pred_coord: np.ndarray,
    obs_resid: np.ndarray,
    cfg: KrigingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(obs_resid) & np.all(np.isfinite(obs_coord), axis=1)
    obs_coord = obs_coord[ok]
    obs_resid = obs_resid[ok]
    pred = np.zeros(len(pred_coord), dtype=float)
    var = np.full(len(pred_coord), np.nan, dtype=float)
    n = len(obs_resid)
    if n < 3:
        return pred, var
    if cfg.fit_variogram:
        sill, range_mult = fit_variogram_scale(obs_coord, obs_resid, cfg)
    else:
        centered = obs_resid - float(np.mean(obs_resid))
        sill = max(float(np.var(centered)), float(cfg.residual_scale_floor) ** 2)
        range_mult = 1.0
    d_oo = pairwise_distance(obs_coord, obs_coord) / max(range_mult, 1e-6)
    k_oo = sill * kernel_from_distance(d_oo, cfg.kernel)
    nug = max(float(cfg.nugget), 1e-6) ** 2
    k_oo[np.diag_indices_from(k_oo)] += nug
    d_po = pairwise_distance(pred_coord, obs_coord) / max(range_mult, 1e-6)
    k_po = sill * kernel_from_distance(d_po, cfg.kernel)
    f_obs = trend_basis(obs_coord, cfg.kriging_mode)
    f_pred = trend_basis(pred_coord, cfg.kriging_mode)
    p = f_obs.shape[1]
    lhs = np.zeros((n + p, n + p), dtype=float)
    lhs[:n, :n] = k_oo
    lhs[:n, n:] = f_obs
    lhs[n:, :n] = f_obs.T
    rhs = np.vstack([k_po.T, f_pred.T])
    try:
        sol = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        lhs[:n, :n] += np.eye(n) * 1e-5
        sol = np.linalg.solve(lhs, rhs)
    weights = sol[:n, :]
    lagrange = sol[n:, :]
    pred = weights.T @ obs_resid
    var = sill - np.sum(weights * k_po.T, axis=0) - np.sum(lagrange * f_pred.T, axis=0)
    return pred, np.maximum(var, 0.0)


def krige_residual(
    obs_coord: np.ndarray,
    pred_coord: np.ndarray,
    obs_resid: np.ndarray,
    cfg: KrigingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if cfg.kriging_mode in {"ordinary", "universal"}:
        return solve_ordinary_or_universal_kriging(obs_coord, pred_coord, obs_resid, cfg)
    if cfg.kriging_mode != "simple":
        raise ValueError(f"unknown kriging_mode={cfg.kriging_mode!r}")
    ok = np.isfinite(obs_resid) & np.all(np.isfinite(obs_coord), axis=1)
    obs_coord = obs_coord[ok]
    obs_resid = obs_resid[ok]
    pred = np.zeros(len(pred_coord), dtype=float)
    var = np.full(len(pred_coord), np.nan, dtype=float)
    if len(obs_resid) < 3:
        return pred, var
    if cfg.residual_mean == "obs_mean":
        mean_resid = float(np.mean(obs_resid))
    elif cfg.residual_mean == "zero":
        mean_resid = 0.0
    else:
        raise ValueError(f"unknown residual_mean={cfg.residual_mean!r}")
    centered = obs_resid - mean_resid
    sill = max(float(np.var(centered)), float(cfg.residual_scale_floor) ** 2)
    d_oo = pairwise_distance(obs_coord, obs_coord)
    k_oo = sill * kernel_from_distance(d_oo, cfg.kernel)
    nug = max(float(cfg.nugget), 1e-6) ** 2
    k_oo[np.diag_indices_from(k_oo)] += nug
    d_po = pairwise_distance(pred_coord, obs_coord)
    k_po = sill * kernel_from_distance(d_po, cfg.kernel)
    try:
        chol = np.linalg.cholesky(k_oo)
        alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, centered))
        pred = mean_resid + k_po @ alpha
        v = np.linalg.solve(chol, k_po.T)
        var = np.maximum(sill - np.sum(v * v, axis=0), 0.0)
    except np.linalg.LinAlgError:
        alpha = np.linalg.solve(k_oo + np.eye(len(k_oo)) * 1e-5, centered)
        pred = mean_resid + k_po @ alpha
    return pred, var


def decay_forward(values: np.ndarray, md: np.ndarray, anchor_md: float, decay_ft: float, gain: float) -> np.ndarray:
    out = np.asarray(values, dtype=float) * float(gain)
    if decay_ft and decay_ft > 0:
        d = np.maximum(np.asarray(md, dtype=float) - float(anchor_md), 0.0)
        out = out * np.exp(-d / float(decay_ft))
    return out


def load_horizontal(path: str) -> pd.DataFrame:
    h = pd.read_csv(path).sort_values("MD").reset_index(drop=True)
    required = {"MD", "X", "Y", "Z", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        missing = ", ".join(sorted(required - set(h.columns)))
        raise ValueError(f"missing columns: {missing}")
    return h


def predict_well(well: str, cfg_dict: dict) -> dict | None:
    cfg = KrigingConfig(**cfg_dict)
    hfp = os.path.join(cfg.data_dir, f"{well}__horizontal_well.csv")
    if not os.path.exists(hfp):
        return None
    h = load_horizontal(hfp)
    md = h["MD"].to_numpy(float)
    x = h["X"].to_numpy(float)
    y = h["Y"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    eval_mask = (~visible) & np.isfinite(tvt)
    if visible.sum() < 20 or eval_mask.sum() < 50:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_idx = np.flatnonzero(eval_mask & (np.arange(len(md)) > anchor_idx))[:: max(1, int(cfg.stride))]
    if len(eval_idx) < 20:
        return None

    obs_idx = finite_tail_indices(md, visible, anchor_idx, cfg.tail_ft, cfg.max_visible)
    if len(obs_idx) < 8:
        return None

    anchor_md = float(md[anchor_idx])
    anchor_x = float(x[anchor_idx])
    anchor_y = float(y[anchor_idx])
    anchor_z = float(z[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    a_obs = tvt_input[obs_idx] + z[obs_idx]
    a_eval_true = tvt[eval_idx] + z[eval_idx]

    drift_obs, coef = drift_a_values(
        cfg.drift_kind,
        md[obs_idx],
        z[obs_idx],
        md[obs_idx],
        z[obs_idx],
        a_obs,
        anchor_md,
        anchor_z,
        anchor_tvt,
        obs_idx,
        md,
        z,
        tvt_input,
        cfg.drift_order,
        cfg.ridge,
        cfg.drift_decay_ft,
        cfg.drift_rate_clip,
        cfg.blend_ft,
        cfg.blend_power,
        x_query=x[obs_idx],
        y_query=y[obs_idx],
        x_obs=x[obs_idx],
        y_obs=y[obs_idx],
        anchor_x=anchor_x,
        anchor_y=anchor_y,
        range_xy=cfg.range_xy,
    )
    drift_eval, _ = drift_a_values(
        cfg.drift_kind,
        md[eval_idx],
        z[eval_idx],
        md[obs_idx],
        z[obs_idx],
        a_obs,
        anchor_md,
        anchor_z,
        anchor_tvt,
        obs_idx,
        md,
        z,
        tvt_input,
        cfg.drift_order,
        cfg.ridge,
        cfg.drift_decay_ft,
        cfg.drift_rate_clip,
        cfg.blend_ft,
        cfg.blend_power,
        x_query=x[eval_idx],
        y_query=y[eval_idx],
        x_obs=x[obs_idx],
        y_obs=y[obs_idx],
        anchor_x=anchor_x,
        anchor_y=anchor_y,
        range_xy=cfg.range_xy,
    )
    resid_obs = a_obs - drift_obs

    obs_coord = scaled_coords(
        cfg.coord_mode, md[obs_idx], x[obs_idx], y[obs_idx], z[obs_idx],
        anchor_md, anchor_x, anchor_y, anchor_z, cfg,
    )
    eval_coord = scaled_coords(
        cfg.coord_mode, md[eval_idx], x[eval_idx], y[eval_idx], z[eval_idx],
        anchor_md, anchor_x, anchor_y, anchor_z, cfg,
    )
    krig_resid, krig_var = krige_residual(obs_coord, eval_coord, resid_obs, cfg)
    krig_resid = decay_forward(krig_resid, md[eval_idx], anchor_md, cfg.residual_decay_ft, cfg.residual_gain)
    a_pred = drift_eval + krig_resid
    tvt_pred = a_pred - z[eval_idx]

    # Baselines on the same eval rows.
    hold = np.full(len(eval_idx), anchor_tvt, dtype=float)
    tail = obs_idx
    if len(tail) >= 2:
        rate_a = float(np.polyfit(md[tail] - anchor_md, (tvt_input + z)[tail], 1)[0])
    else:
        rate_a = 0.0
    dip = (anchor_tvt + z[anchor_idx] + rate_a * (md[eval_idx] - anchor_md)) - z[eval_idx]
    drift_only = drift_eval - z[eval_idx]

    err_krig = tvt_pred - tvt[eval_idx]
    err_drift = drift_only - tvt[eval_idx]
    err_hold = hold - tvt[eval_idx]
    err_dip = dip - tvt[eval_idx]
    dist = md[eval_idx] - anchor_md
    return {
        "well": well,
        "n_eval": int(len(eval_idx)),
        "n_obs": int(len(obs_idx)),
        "anchor_md": anchor_md,
        "anchor_tvt": anchor_tvt,
        "obs_span_ft": float(md[obs_idx[-1]] - md[obs_idx[0]]) if len(obs_idx) else 0.0,
        "eval_span_ft": float(md[eval_idx[-1]] - md[eval_idx[0]]) if len(eval_idx) else 0.0,
        "rmse_hold": rmse(err_hold),
        "rmse_dip": rmse(err_dip),
        "rmse_drift": rmse(err_drift),
        "rmse_krig": rmse(err_krig),
        "mean_krig_sigma": float(np.nanmean(np.sqrt(krig_var))) if np.any(np.isfinite(krig_var)) else float("nan"),
        "_md": md[eval_idx].astype(np.float32),
        "_true": tvt[eval_idx].astype(np.float32),
        "_hold": hold.astype(np.float32),
        "_dip": dip.astype(np.float32),
        "_drift": drift_only.astype(np.float32),
        "_krig": tvt_pred.astype(np.float32),
        "_krig_sigma": np.sqrt(krig_var).astype(np.float32),
        "_dist": dist.astype(np.float32),
        "_err_hold": err_hold.astype(np.float32),
        "_err_dip": err_dip.astype(np.float32),
        "_err_drift": err_drift.astype(np.float32),
        "_err_krig": err_krig.astype(np.float32),
    }


def _safe_predict(well: str, cfg_dict: dict):
    try:
        return well, predict_well(well, cfg_dict), None
    except Exception:
        return well, None, traceback.format_exc()


def write_report(results: list[dict], errors: dict[str, str], cfg: KrigingConfig, out_dir: Path) -> None:
    names = ["hold", "dip", "drift", "krig"]
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    dist = np.concatenate([r["_dist"] for r in results]) if results else np.array([])
    errs = {n: np.concatenate([r[f"_err_{n}"] for r in results]) if results else np.array([]) for n in names}
    lines = [
        f"# Structural Kriging OOF - {len(results)} wells",
        "",
        "```",
        f"{'dist(ft)':14}{'n':>9}" + "".join(f"{n:>10}" for n in names),
    ]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if int(m.sum()) == 0:
            continue
        lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>9}" + "".join(f"{rmse(errs[n][m]):>10.2f}" for n in names))
    if len(dist):
        lines.append(f"{'GLOBAL':14}{len(dist):>9}" + "".join(f"{rmse(errs[n]):>10.2f}" for n in names))
    lines += ["```", ""]
    if not meta.empty:
        lines.append("per-well median: " + "  ".join(f"{n}={meta[f'rmse_{n}'].median():.2f}" for n in names))
        lines.append("per-well mean: " + "  ".join(f"{n}={meta[f'rmse_{n}'].mean():.2f}" for n in names))
        lines.append(f"krig<dip: {int((meta['rmse_krig'] < meta['rmse_dip']).sum())}/{len(meta)}")
        lines.append(f"krig<hold: {int((meta['rmse_krig'] < meta['rmse_hold']).sum())}/{len(meta)}")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {
        **asdict(cfg),
        "n_wells": int(len(results)),
        "n_errors": int(len(errors)),
    }
    if not meta.empty:
        for n in names:
            summary[f"median_rmse_{n}"] = float(meta[f"rmse_{n}"].median())
            summary[f"mean_rmse_{n}"] = float(meta[f"rmse_{n}"].mean())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines))


def plot_examples(results: list[dict], out_dir: Path, n: int, seed: int) -> None:
    if n <= 0 or not results:
        return
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ranked = sorted(results, key=lambda r: r["rmse_krig"])
    picks = []
    for q in [0.1, 0.35, 0.65, 0.9]:
        picks.append(ranked[min(len(ranked) - 1, int(round(q * (len(ranked) - 1))))])
    if len(results) > len(picks):
        picks += list(rng.choice(results, size=max(0, n - len(picks)), replace=False))
    seen = set()
    for r in picks[:n]:
        if r["well"] in seen:
            continue
        seen.add(r["well"])
        fig, ax = plt.subplots(figsize=(13, 4.5))
        ax.plot(r["_md"], r["_true"], color="black", lw=1.3, label="true TVT")
        ax.plot(r["_md"], r["_hold"], color="0.5", lw=0.9, label="hold")
        ax.plot(r["_md"], r["_dip"], color="tab:blue", lw=1.0, label="dip")
        ax.plot(r["_md"], r["_drift"], color="tab:orange", lw=1.0, label="drift")
        ax.plot(r["_md"], r["_krig"], color="tab:red", lw=1.1, label="kriging")
        sig = r["_krig_sigma"]
        ax.fill_between(r["_md"], r["_krig"] - sig, r["_krig"] + sig, color="tab:red", alpha=0.12, label="krig +/-1 sigma")
        ax.set_title(
            f"{r['well']} | krig={r['rmse_krig']:.2f} dip={r['rmse_dip']:.2f} hold={r['rmse_hold']:.2f}"
        )
        ax.set_xlabel("MD")
        ax.set_ylabel("TVT")
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{r['well']}_structural_kriging.png", dpi=150)
        plt.close(fig)


def run(cfg: KrigingConfig) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    wells = sorted(os.path.basename(f).split("__")[0] for f in os.listdir(cfg.data_dir) if f.endswith("__horizontal_well.csv"))
    if cfg.max_wells > 0:
        wells = wells[: cfg.max_wells]
    results: list[dict] = []
    errors: dict[str, str] = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(_safe_predict, w, cfg_dict): w for w in wells}
        for i, fut in enumerate(as_completed(futs), 1):
            w, r, err = fut.result()
            if err:
                errors[w] = err
            elif r is not None:
                results.append(r)
            if i % 100 == 0:
                print(f"[struct-krig] {i}/{len(wells)} done results={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)
    plot_examples(results, out_dir, cfg.plot_examples, cfg.seed)
    print(f"[struct-krig] wrote {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=KrigingConfig.data_dir)
    ap.add_argument("--out-dir", default=KrigingConfig.out_dir)
    ap.add_argument("--jobs", type=int, default=KrigingConfig.jobs)
    ap.add_argument("--stride", type=int, default=KrigingConfig.stride)
    ap.add_argument("--max-wells", type=int, default=KrigingConfig.max_wells)
    ap.add_argument("--max-visible", type=int, default=KrigingConfig.max_visible)
    ap.add_argument("--tail-ft", type=float, default=KrigingConfig.tail_ft)
    ap.add_argument(
        "--drift-kind",
        choices=[
            "hold",
            "tail_dip",
            "tail_dip_clip",
            "tail_dip_decay",
            "blend_hold_taildip",
            "blend_hold_taildip_clip",
            "blend_hold_taildip_tvt",
            "blend_hold_taildip_tvt_clip",
            "poly",
            "poly_xy",
        ],
        default=KrigingConfig.drift_kind,
    )
    ap.add_argument("--drift-decay-ft", type=float, default=KrigingConfig.drift_decay_ft)
    ap.add_argument("--drift-rate-clip", type=float, default=KrigingConfig.drift_rate_clip)
    ap.add_argument("--blend-ft", type=float, default=KrigingConfig.blend_ft)
    ap.add_argument("--blend-power", type=float, default=KrigingConfig.blend_power)
    ap.add_argument("--drift-order", type=int, default=KrigingConfig.drift_order)
    ap.add_argument("--coord-mode", choices=["md", "mdz", "xyz", "mdxyz"], default=KrigingConfig.coord_mode)
    ap.add_argument("--kriging-mode", choices=["simple", "ordinary", "universal"], default=KrigingConfig.kriging_mode)
    ap.add_argument("--kernel", choices=["exp", "matern32", "matern52"], default=KrigingConfig.kernel)
    ap.add_argument("--range-md", type=float, default=KrigingConfig.range_md)
    ap.add_argument("--range-z", type=float, default=KrigingConfig.range_z)
    ap.add_argument("--range-xy", type=float, default=KrigingConfig.range_xy)
    ap.add_argument("--nugget", type=float, default=KrigingConfig.nugget)
    ap.add_argument("--residual-scale-floor", type=float, default=KrigingConfig.residual_scale_floor)
    ap.add_argument("--residual-mean", choices=["zero", "obs_mean"], default=KrigingConfig.residual_mean)
    ap.add_argument("--residual-gain", type=float, default=KrigingConfig.residual_gain)
    ap.add_argument("--residual-decay-ft", type=float, default=KrigingConfig.residual_decay_ft)
    ap.add_argument("--fit-variogram", action="store_true", default=KrigingConfig.fit_variogram)
    ap.add_argument("--variogram-range-mults", default=KrigingConfig.variogram_range_mults)
    ap.add_argument("--ridge", type=float, default=KrigingConfig.ridge)
    ap.add_argument("--seed", type=int, default=KrigingConfig.seed)
    ap.add_argument("--plot-examples", type=int, default=KrigingConfig.plot_examples)
    args = ap.parse_args()
    run(KrigingConfig(**vars(args)))


if __name__ == "__main__":
    main()
