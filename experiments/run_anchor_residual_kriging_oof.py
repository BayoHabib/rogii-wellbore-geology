#!/usr/bin/env python3
"""Anchor-residual kriging baselines for hidden TVT prediction.

This experiment treats the anchor baseline as the central prior and kriges only
the residual:

    r(MD) = TVT(MD) - TVT_anchor
    TVT_hat(MD) = TVT_anchor + r_hat(MD)

The script uses only the visible prefix of each target well to predict its
hidden suffix. Wells are independent and evaluated in parallel.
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
class AnchorResidualKrigingConfig:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/anchor_residual_kriging_oof"
    jobs: int = 8
    stride: int = 4
    max_wells: int = 0
    max_visible: int = 256
    tail_ft: float = 1200.0
    coord_mode: str = "mdz"
    kriging_mode: str = "ordinary"
    kernel: str = "matern32"
    range_md: float = 900.0
    range_z: float = 140.0
    range_xy: float = 1800.0
    nugget: float = 1.5
    residual_scale_floor: float = 1.0
    trend_mode: str = "none"
    ridge: float = 1e-4
    residual_gain: float = 1.0
    residual_decay_ft: float = 0.0
    search_radius: float = 0.0
    max_neighbors: int = 0
    min_neighbors: int = 8
    loo_visible: int = 0
    shrink_mode: str = "variance"
    shrink_sigma: float = 12.0
    sweep_shrink_sigmas: str = ""
    shrink_dist_ft: float = 1800.0
    seed: int = 0
    plot_examples: int = 12


def rmse(e: np.ndarray) -> float:
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e * e))) if len(e) else float("nan")


def parse_float_list(text: str) -> list[float]:
    values: list[float] = []
    for part in str(text).split(","):
        part = part.strip()
        if part:
            values.append(float(part))
    return values


def sigma_name(sigma: float) -> str:
    text = f"{float(sigma):g}".replace(".", "p").replace("-", "m")
    return f"shrink_s{text}"


def load_horizontal(path: str) -> pd.DataFrame:
    h = pd.read_csv(path).sort_values("MD").reset_index(drop=True)
    required = {"MD", "X", "Y", "Z", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        missing = ", ".join(sorted(required - set(h.columns)))
        raise ValueError(f"missing columns: {missing}")
    return h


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
    cfg: AnchorResidualKrigingConfig,
) -> np.ndarray:
    md_c = (np.asarray(md, dtype=float) - float(anchor_md)) / max(float(cfg.range_md), 1e-6)
    if mode == "md":
        return md_c[:, None]
    z_c = (np.asarray(z, dtype=float) - float(anchor_z)) / max(float(cfg.range_z), 1e-6)
    if mode == "mdz":
        return np.column_stack([md_c, z_c])
    x_c = (np.asarray(x, dtype=float) - float(anchor_x)) / max(float(cfg.range_xy), 1e-6)
    y_c = (np.asarray(y, dtype=float) - float(anchor_y)) / max(float(cfg.range_xy), 1e-6)
    if mode == "xyz":
        return np.column_stack([x_c, y_c, z_c])
    if mode == "mdxyz":
        return np.column_stack([md_c, x_c, y_c, z_c])
    raise ValueError(f"unknown coord_mode={mode!r}")


def trend_design(coord: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return np.zeros((coord.shape[0], 0), dtype=float)
    if mode == "linear":
        return np.column_stack([np.ones(len(coord), dtype=float), coord])
    raise ValueError(f"unknown trend_mode={mode!r}")


def fit_trend(obs_coord: np.ndarray, y: np.ndarray, mode: str, ridge: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = trend_design(obs_coord, mode)
    if x.shape[1] == 0:
        return np.zeros(0, dtype=float), np.zeros_like(y, dtype=float), y.astype(float)
    ok = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    xtx = x[ok].T @ x[ok]
    reg = np.eye(xtx.shape[0], dtype=float) * float(ridge)
    reg[0, 0] = 0.0
    coef = np.linalg.solve(xtx + reg, x[ok].T @ y[ok])
    drift = x @ coef
    return coef, drift, y - drift


def predict_trend(pred_coord: np.ndarray, mode: str, coef: np.ndarray) -> np.ndarray:
    x = trend_design(pred_coord, mode)
    if x.shape[1] == 0:
        return np.zeros(len(pred_coord), dtype=float)
    return x @ coef


def solve_kriging_system(
    obs_coord: np.ndarray,
    pred_coord: np.ndarray,
    obs_resid: np.ndarray,
    cfg: AnchorResidualKrigingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(obs_resid) & np.all(np.isfinite(obs_coord), axis=1)
    obs_coord = obs_coord[ok]
    obs_resid = obs_resid[ok]
    n = len(obs_resid)
    pred = np.zeros(len(pred_coord), dtype=float)
    var = np.full(len(pred_coord), np.nan, dtype=float)
    if n < 3:
        return pred, var

    centered = obs_resid - (0.0 if cfg.kriging_mode == "simple" else float(np.mean(obs_resid)))
    sill = max(float(np.var(centered)), float(cfg.residual_scale_floor) ** 2)
    d_oo = pairwise_distance(obs_coord, obs_coord)
    k_oo = sill * kernel_from_distance(d_oo, cfg.kernel)
    nug = max(float(cfg.nugget), 1e-6) ** 2
    k_oo[np.diag_indices_from(k_oo)] += nug
    d_po = pairwise_distance(pred_coord, obs_coord)
    k_po = sill * kernel_from_distance(d_po, cfg.kernel)

    if cfg.kriging_mode == "simple":
        mean_resid = 0.0
        try:
            chol = np.linalg.cholesky(k_oo)
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, obs_resid - mean_resid))
            pred = mean_resid + k_po @ alpha
            v = np.linalg.solve(chol, k_po.T)
            var = np.maximum(sill - np.sum(v * v, axis=0), 0.0)
        except np.linalg.LinAlgError:
            alpha = np.linalg.solve(k_oo + np.eye(n) * 1e-5, obs_resid - mean_resid)
            pred = mean_resid + k_po @ alpha
        return pred, var

    if cfg.kriging_mode != "ordinary":
        raise ValueError(f"unknown kriging_mode={cfg.kriging_mode!r}")

    lhs = np.zeros((n + 1, n + 1), dtype=float)
    lhs[:n, :n] = k_oo
    lhs[:n, n] = 1.0
    lhs[n, :n] = 1.0
    rhs = np.vstack([k_po.T, np.ones((1, len(pred_coord)), dtype=float)])
    try:
        sol = np.linalg.solve(lhs, rhs)
    except np.linalg.LinAlgError:
        lhs[:n, :n] += np.eye(n) * 1e-5
        sol = np.linalg.solve(lhs, rhs)
    weights = sol[:n, :]
    lagrange = sol[n, :]
    pred = weights.T @ obs_resid
    var = np.maximum(sill - np.sum(weights * k_po.T, axis=0) - lagrange, 0.0)
    return pred, var


def local_neighbor_indices(dist: np.ndarray, cfg: AnchorResidualKrigingConfig) -> np.ndarray:
    finite = np.flatnonzero(np.isfinite(dist))
    if len(finite) == 0:
        return finite
    idx = finite
    if cfg.search_radius and cfg.search_radius > 0:
        idx = idx[dist[idx] <= float(cfg.search_radius)]
    if len(idx) < max(3, int(cfg.min_neighbors)):
        idx = finite
    order = idx[np.argsort(dist[idx])]
    if cfg.max_neighbors and cfg.max_neighbors > 0 and len(order) > int(cfg.max_neighbors):
        order = order[: int(cfg.max_neighbors)]
    return order


def solve_kriging(
    obs_coord: np.ndarray,
    pred_coord: np.ndarray,
    obs_resid: np.ndarray,
    cfg: AnchorResidualKrigingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if not (cfg.search_radius and cfg.search_radius > 0) and not (cfg.max_neighbors and cfg.max_neighbors > 0):
        return solve_kriging_system(obs_coord, pred_coord, obs_resid, cfg)

    pred = np.zeros(len(pred_coord), dtype=float)
    var = np.full(len(pred_coord), np.nan, dtype=float)
    d_po = pairwise_distance(pred_coord, obs_coord)
    for i in range(len(pred_coord)):
        nn = local_neighbor_indices(d_po[i], cfg)
        if len(nn) < 3:
            continue
        p, v = solve_kriging_system(obs_coord[nn], pred_coord[i : i + 1], obs_resid[nn], cfg)
        pred[i] = float(p[0])
        var[i] = float(v[0])
    return pred, var


def loo_visible_rmse(
    obs_coord: np.ndarray,
    obs_resid: np.ndarray,
    cfg: AnchorResidualKrigingConfig,
) -> float:
    n = len(obs_resid)
    limit = min(int(cfg.loo_visible), n)
    if limit <= 1 or n < 4:
        return float("nan")
    # Use evenly spaced points so the diagnostic covers the whole visible tail.
    test_idx = np.unique(np.linspace(0, n - 1, limit).round().astype(int))
    err: list[float] = []
    for i in test_idx:
        train = np.ones(n, dtype=bool)
        train[int(i)] = False
        p, _ = solve_kriging(obs_coord[train], obs_coord[int(i) : int(i) + 1], obs_resid[train], cfg)
        err.append(float(p[0] - obs_resid[int(i)]))
    return rmse(np.asarray(err, dtype=float))


def shrink_residual(
    pred: np.ndarray,
    var: np.ndarray,
    dist: np.ndarray,
    cfg: AnchorResidualKrigingConfig,
) -> tuple[np.ndarray, np.ndarray]:
    if cfg.shrink_mode == "none":
        alpha = np.ones_like(pred, dtype=float)
    elif cfg.shrink_mode == "variance":
        sigma2 = np.asarray(var, dtype=float)
        sigma2 = np.where(np.isfinite(sigma2), sigma2, np.inf)
        prior2 = max(float(cfg.shrink_sigma), 1e-6) ** 2
        alpha = prior2 / (prior2 + sigma2)
    elif cfg.shrink_mode == "distance":
        alpha = np.exp(-np.maximum(np.asarray(dist, dtype=float), 0.0) / max(float(cfg.shrink_dist_ft), 1e-6))
    elif cfg.shrink_mode == "variance_distance":
        sigma2 = np.asarray(var, dtype=float)
        sigma2 = np.where(np.isfinite(sigma2), sigma2, np.inf)
        prior2 = max(float(cfg.shrink_sigma), 1e-6) ** 2
        alpha_v = prior2 / (prior2 + sigma2)
        alpha_d = np.exp(-np.maximum(np.asarray(dist, dtype=float), 0.0) / max(float(cfg.shrink_dist_ft), 1e-6))
        alpha = alpha_v * alpha_d
    else:
        raise ValueError(f"unknown shrink_mode={cfg.shrink_mode!r}")
    return pred * alpha, alpha


def variance_shrink_alpha(var: np.ndarray, sigma: float) -> np.ndarray:
    sigma2 = np.asarray(var, dtype=float)
    sigma2 = np.where(np.isfinite(sigma2), sigma2, np.inf)
    prior2 = max(float(sigma), 1e-6) ** 2
    return prior2 / (prior2 + sigma2)


def classify_regime(true_tvt: np.ndarray, anchor_tvt: float) -> str:
    delta = np.asarray(true_tvt, dtype=float) - float(anchor_tvt)
    delta = delta[np.isfinite(delta)]
    if len(delta) == 0:
        return "unknown"
    abs_p95 = float(np.percentile(np.abs(delta), 95))
    d_range = float(np.max(delta) - np.min(delta))
    grad = np.diff(delta)
    grad = grad[np.abs(grad) > 0.25]
    turns = int(np.sum(np.sign(grad[1:]) != np.sign(grad[:-1]))) if len(grad) > 1 else 0
    slope = float(delta[-1] - delta[0])
    if abs_p95 <= 8.0:
        return "anchor_safe"
    if turns >= 3 and d_range >= 18.0:
        return "oscillating"
    if slope >= 12.0:
        return "drift_up"
    if slope <= -12.0:
        return "drift_down"
    return "dynamic_mixed"


def predict_well(well: str, cfg_dict: dict) -> dict | None:
    cfg = AnchorResidualKrigingConfig(**cfg_dict)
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
    obs_coord = scaled_coords(cfg.coord_mode, md[obs_idx], x[obs_idx], y[obs_idx], z[obs_idx], anchor_md, anchor_x, anchor_y, anchor_z, cfg)
    eval_coord = scaled_coords(cfg.coord_mode, md[eval_idx], x[eval_idx], y[eval_idx], z[eval_idx], anchor_md, anchor_x, anchor_y, anchor_z, cfg)

    obs_residual = tvt_input[obs_idx] - anchor_tvt
    coef, trend_obs, resid_for_krig = fit_trend(obs_coord, obs_residual, cfg.trend_mode, cfg.ridge)
    trend_eval = predict_trend(eval_coord, cfg.trend_mode, coef)
    krig_local, krig_var = solve_kriging(obs_coord, eval_coord, resid_for_krig, cfg)
    loo_rmse = loo_visible_rmse(obs_coord, resid_for_krig, cfg)
    pred_resid = trend_eval + float(cfg.residual_gain) * krig_local
    if cfg.residual_decay_ft and cfg.residual_decay_ft > 0:
        pred_resid *= np.exp(-np.maximum(md[eval_idx] - anchor_md, 0.0) / float(cfg.residual_decay_ft))
    pred_resid_shrunk, alpha = shrink_residual(pred_resid, krig_var, md[eval_idx] - anchor_md, cfg)
    sigma = np.sqrt(np.maximum(krig_var, 0.0))
    sigma_shrunk = sigma * alpha

    hold = np.full(len(eval_idx), anchor_tvt, dtype=float)
    if len(obs_idx) >= 2:
        rate_tvt = float(np.polyfit(md[obs_idx] - anchor_md, obs_residual, 1)[0])
    else:
        rate_tvt = 0.0
    tail_tvt = anchor_tvt + rate_tvt * (md[eval_idx] - anchor_md)
    krig = anchor_tvt + pred_resid
    krig_shrunk = anchor_tvt + pred_resid_shrunk

    err_hold = hold - tvt[eval_idx]
    err_tail = tail_tvt - tvt[eval_idx]
    err_krig = krig - tvt[eval_idx]
    err_shrunk = krig_shrunk - tvt[eval_idx]
    dist = md[eval_idx] - anchor_md
    true_delta = tvt[eval_idx] - anchor_tvt
    pred_delta = krig_shrunk - anchor_tvt
    out = {
        "well": well,
        "regime": classify_regime(tvt[eval_idx], anchor_tvt),
        "n_eval": int(len(eval_idx)),
        "n_obs": int(len(obs_idx)),
        "anchor_md": anchor_md,
        "anchor_tvt": anchor_tvt,
        "obs_span_ft": float(md[obs_idx[-1]] - md[obs_idx[0]]) if len(obs_idx) else 0.0,
        "eval_span_ft": float(md[eval_idx[-1]] - md[eval_idx[0]]) if len(eval_idx) else 0.0,
        "delta_abs_p95": float(np.percentile(np.abs(true_delta), 95)),
        "delta_range": float(np.nanmax(true_delta) - np.nanmin(true_delta)),
        "rmse_hold": rmse(err_hold),
        "rmse_tail_tvt": rmse(err_tail),
        "rmse_krig": rmse(err_krig),
        "rmse_krig_shrunk": rmse(err_shrunk),
        "mean_alpha": float(np.nanmean(alpha)),
        "mean_krig_sigma": float(np.nanmean(sigma)) if np.any(np.isfinite(krig_var)) else float("nan"),
        "mean_sigma_shrunk": float(np.nanmean(sigma_shrunk)) if np.any(np.isfinite(sigma_shrunk)) else float("nan"),
        "loo_visible_rmse": loo_rmse,
        "_md": md[eval_idx].astype(np.float32),
        "_true": tvt[eval_idx].astype(np.float32),
        "_hold": hold.astype(np.float32),
        "_tail_tvt": tail_tvt.astype(np.float32),
        "_krig": krig.astype(np.float32),
        "_krig_shrunk": krig_shrunk.astype(np.float32),
        "_true_delta": true_delta.astype(np.float32),
        "_pred_delta": pred_delta.astype(np.float32),
        "_alpha": alpha.astype(np.float32),
        "_sigma_shrunk": sigma_shrunk.astype(np.float32),
        "_dist": dist.astype(np.float32),
        "_err_hold": err_hold.astype(np.float32),
        "_err_tail_tvt": err_tail.astype(np.float32),
        "_err_krig": err_krig.astype(np.float32),
        "_err_krig_shrunk": err_shrunk.astype(np.float32),
    }
    for sigma in parse_float_list(cfg.sweep_shrink_sigmas):
        name = sigma_name(sigma)
        alpha_s = variance_shrink_alpha(krig_var, sigma)
        pred_s = anchor_tvt + pred_resid * alpha_s
        err_s = pred_s - tvt[eval_idx]
        out[f"rmse_{name}"] = rmse(err_s)
        out[f"mean_alpha_{name}"] = float(np.nanmean(alpha_s))
        out[f"_err_{name}"] = err_s.astype(np.float32)
    return out


def _safe_predict(well: str, cfg_dict: dict):
    try:
        return well, predict_well(well, cfg_dict), None
    except Exception:
        return well, None, traceback.format_exc()


def write_report(results: list[dict], errors: dict[str, str], cfg: AnchorResidualKrigingConfig, out_dir: Path) -> None:
    names = ["hold", "tail_tvt", "krig", "krig_shrunk"]
    for sigma in parse_float_list(cfg.sweep_shrink_sigmas):
        name = sigma_name(sigma)
        if results and f"_err_{name}" in results[0]:
            names.append(name)
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")

    dist = np.concatenate([r["_dist"] for r in results]) if results else np.array([])
    errs = {n: np.concatenate([r[f"_err_{n}"] for r in results]) if results else np.array([]) for n in names}
    sigma_shrunk = np.concatenate([r["_sigma_shrunk"] for r in results]) if results else np.array([])
    lines = [
        f"# Anchor Residual Kriging OOF - {len(results)} wells",
        "",
        "Prediction form: `TVT_hat = TVT_anchor + krige(TVT_input - TVT_anchor)`.",
        "",
        "```",
        f"{'dist(ft)':14}{'n':>9}" + "".join(f"{n:>14}" for n in names),
    ]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if int(m.sum()) == 0:
            continue
        lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>9}" + "".join(f"{rmse(errs[n][m]):>14.2f}" for n in names))
    if len(dist):
        lines.append(f"{'GLOBAL':14}{len(dist):>9}" + "".join(f"{rmse(errs[n]):>14.2f}" for n in names))
    lines += ["```", ""]
    if not meta.empty:
        lines.append("## Per-well")
        lines.append("median: " + "  ".join(f"{n}={meta[f'rmse_{n}'].median():.2f}" for n in names))
        lines.append("mean: " + "  ".join(f"{n}={meta[f'rmse_{n}'].mean():.2f}" for n in names))
        lines.append(f"krig_shrunk<hold: {int((meta['rmse_krig_shrunk'] < meta['rmse_hold']).sum())}/{len(meta)}")
        lines.append(f"krig<hold: {int((meta['rmse_krig'] < meta['rmse_hold']).sum())}/{len(meta)}")
        if "loo_visible_rmse" in meta:
            loo = meta["loo_visible_rmse"].to_numpy(float)
            if np.isfinite(loo).any():
                lines.append(f"visible LOO median={np.nanmedian(loo):.2f} mean={np.nanmean(loo):.2f}")
        if len(sigma_shrunk) and "krig_shrunk" in errs:
            e = errs["krig_shrunk"]
            ok = np.isfinite(e) & np.isfinite(sigma_shrunk) & (sigma_shrunk > 1e-9)
            if int(ok.sum()):
                z = np.abs(e[ok]) / sigma_shrunk[ok]
                lines.append(
                    "sigma calibration: "
                    f"n={int(ok.sum())} "
                    f"|err|<=1s={np.mean(z <= 1.0):.3f} "
                    f"<=2s={np.mean(z <= 2.0):.3f} "
                    f"median_abs_z={np.median(z):.2f}"
                )
        lines.append("")
        lines.append("## Regimes")
        for regime, g in meta.groupby("regime"):
            lines.append(
                f"- {regime}: n={len(g)} "
                + " ".join(f"{n}={g[f'rmse_{n}'].median():.2f}" for n in names)
                + f" win_shrunk={int((g['rmse_krig_shrunk'] < g['rmse_hold']).sum())}/{len(g)}"
            )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {**asdict(cfg), "n_wells": int(len(results)), "n_errors": int(len(errors))}
    if not meta.empty:
        for n in names:
            summary[f"median_rmse_{n}"] = float(meta[f"rmse_{n}"].median())
            summary[f"mean_rmse_{n}"] = float(meta[f"rmse_{n}"].mean())
        summary["win_krig_shrunk_vs_hold"] = int((meta["rmse_krig_shrunk"] < meta["rmse_hold"]).sum())
        if "loo_visible_rmse" in meta:
            loo = meta["loo_visible_rmse"].to_numpy(float)
            if np.isfinite(loo).any():
                summary["median_loo_visible_rmse"] = float(np.nanmedian(loo))
        if len(sigma_shrunk) and "krig_shrunk" in errs:
            e = errs["krig_shrunk"]
            ok = np.isfinite(e) & np.isfinite(sigma_shrunk) & (sigma_shrunk > 1e-9)
            if int(ok.sum()):
                z = np.abs(e[ok]) / sigma_shrunk[ok]
                summary["sigma_coverage_1"] = float(np.mean(z <= 1.0))
                summary["sigma_coverage_2"] = float(np.mean(z <= 2.0))
                summary["median_abs_z"] = float(np.median(z))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def plot_examples(results: list[dict], out_dir: Path, n: int, seed: int) -> None:
    if n <= 0 or not results:
        return
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    picks: list[dict] = []
    for regime in ["anchor_safe", "drift_up", "drift_down", "oscillating", "dynamic_mixed"]:
        sub = [r for r in results if r["regime"] == regime]
        if not sub:
            continue
        sub = sorted(sub, key=lambda r: r["rmse_hold"] - r["rmse_krig_shrunk"], reverse=True)
        picks.extend(sub[: max(1, n // 5)])
        picks.extend(sub[-1:])
    if len(picks) < n:
        remaining = [r for r in results if r["well"] not in {p["well"] for p in picks}]
        if remaining:
            picks.extend(list(rng.choice(remaining, size=min(len(remaining), n - len(picks)), replace=False)))
    seen = set()
    for r in picks[:n]:
        if r["well"] in seen:
            continue
        seen.add(r["well"])
        fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
        ax[0].plot(r["_md"], r["_true"], color="black", lw=1.3, label="true TVT")
        ax[0].plot(r["_md"], r["_hold"], color="0.5", lw=0.9, ls="--", label="anchor/H0")
        ax[0].plot(r["_md"], r["_tail_tvt"], color="tab:blue", lw=0.9, label="tail TVT slope")
        ax[0].plot(r["_md"], r["_krig"], color="tab:orange", lw=0.9, alpha=0.8, label="residual krig")
        ax[0].plot(r["_md"], r["_krig_shrunk"], color="tab:red", lw=1.2, label="shrunk residual krig")
        ax[0].set_ylabel("TVT")
        ax[0].grid(alpha=0.2)
        ax[0].legend(loc="best", fontsize=8)
        ax[0].set_title(
            f"{r['well']} | {r['regime']} | hold={r['rmse_hold']:.2f} "
            f"shrunk={r['rmse_krig_shrunk']:.2f} raw={r['rmse_krig']:.2f}"
        )
        ax[1].plot(r["_md"], r["_true_delta"], color="black", lw=1.2, label="true TVT-anchor")
        ax[1].plot(r["_md"], r["_pred_delta"], color="tab:red", lw=1.1, label="pred residual")
        ax[1].plot(r["_md"], r["_alpha"] * np.nanmax(np.abs(r["_true_delta"])), color="tab:purple", lw=0.8, alpha=0.8, label="alpha scaled")
        ax[1].axhline(0.0, color="0.5", lw=0.8)
        ax[1].set_xlabel("MD")
        ax[1].set_ylabel("residual")
        ax[1].grid(alpha=0.2)
        ax[1].legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{r['well']}_{r['regime']}_anchor_residual_kriging.png", dpi=150)
        plt.close(fig)


def run(cfg: AnchorResidualKrigingConfig) -> None:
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
                print(f"[anchor-resid-krig] {i}/{len(wells)} done results={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)
    plot_examples(results, out_dir, cfg.plot_examples, cfg.seed)
    print(f"[anchor-resid-krig] wrote {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=AnchorResidualKrigingConfig.data_dir)
    ap.add_argument("--out-dir", default=AnchorResidualKrigingConfig.out_dir)
    ap.add_argument("--jobs", type=int, default=AnchorResidualKrigingConfig.jobs)
    ap.add_argument("--stride", type=int, default=AnchorResidualKrigingConfig.stride)
    ap.add_argument("--max-wells", type=int, default=AnchorResidualKrigingConfig.max_wells)
    ap.add_argument("--max-visible", type=int, default=AnchorResidualKrigingConfig.max_visible)
    ap.add_argument("--tail-ft", type=float, default=AnchorResidualKrigingConfig.tail_ft)
    ap.add_argument("--coord-mode", choices=["md", "mdz", "xyz", "mdxyz"], default=AnchorResidualKrigingConfig.coord_mode)
    ap.add_argument("--kriging-mode", choices=["simple", "ordinary"], default=AnchorResidualKrigingConfig.kriging_mode)
    ap.add_argument("--kernel", choices=["exp", "matern32", "matern52"], default=AnchorResidualKrigingConfig.kernel)
    ap.add_argument("--range-md", type=float, default=AnchorResidualKrigingConfig.range_md)
    ap.add_argument("--range-z", type=float, default=AnchorResidualKrigingConfig.range_z)
    ap.add_argument("--range-xy", type=float, default=AnchorResidualKrigingConfig.range_xy)
    ap.add_argument("--nugget", type=float, default=AnchorResidualKrigingConfig.nugget)
    ap.add_argument("--residual-scale-floor", type=float, default=AnchorResidualKrigingConfig.residual_scale_floor)
    ap.add_argument("--trend-mode", choices=["none", "linear"], default=AnchorResidualKrigingConfig.trend_mode)
    ap.add_argument("--ridge", type=float, default=AnchorResidualKrigingConfig.ridge)
    ap.add_argument("--residual-gain", type=float, default=AnchorResidualKrigingConfig.residual_gain)
    ap.add_argument("--residual-decay-ft", type=float, default=AnchorResidualKrigingConfig.residual_decay_ft)
    ap.add_argument("--search-radius", type=float, default=AnchorResidualKrigingConfig.search_radius)
    ap.add_argument("--max-neighbors", type=int, default=AnchorResidualKrigingConfig.max_neighbors)
    ap.add_argument("--min-neighbors", type=int, default=AnchorResidualKrigingConfig.min_neighbors)
    ap.add_argument("--loo-visible", type=int, default=AnchorResidualKrigingConfig.loo_visible)
    ap.add_argument("--shrink-mode", choices=["none", "variance", "distance", "variance_distance"], default=AnchorResidualKrigingConfig.shrink_mode)
    ap.add_argument("--shrink-sigma", type=float, default=AnchorResidualKrigingConfig.shrink_sigma)
    ap.add_argument("--sweep-shrink-sigmas", default=AnchorResidualKrigingConfig.sweep_shrink_sigmas)
    ap.add_argument("--shrink-dist-ft", type=float, default=AnchorResidualKrigingConfig.shrink_dist_ft)
    ap.add_argument("--seed", type=int, default=AnchorResidualKrigingConfig.seed)
    ap.add_argument("--plot-examples", type=int, default=AnchorResidualKrigingConfig.plot_examples)
    args = ap.parse_args()
    run(AnchorResidualKrigingConfig(**vars(args)))


if __name__ == "__main__":
    main()
