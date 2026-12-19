#!/usr/bin/env python3
"""Audit apparent GR_h deformation induced by well trajectory.

The working hypothesis is that horizontal GR is not only a stratigraphic signal:
the borehole trajectory changes how the typewell GR is traversed, which appears
as translations or tilted bands in MD x TVT similarity matrices.

This script builds raw local GR patch correspondence matrices, decodes the best
local TVT match, then asks whether that decoded translation is explained by
trajectory quantities such as dX, dY, dZ, inclination proxies and dogleg.

This is an audit only. TVT_true is used to label/diagnose failures, not to build
the score matrix.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_raw_gr_correspondence_matrix import finite_interp, patch_corr_matrix, robust_z, stable_softmax  # noqa: E402


@dataclass
class Config:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/grh_trajectory_deformation_audit"
    jobs: int = 8
    max_wells: int = 0
    n_md: int = 384
    n_tvt: int = 384
    patch_points: int = 65
    md_window_ft: float = 180.0
    tvt_window_ft: float = 80.0
    min_patch_valid: float = 0.65
    use_derivative: bool = True
    derivative_weight: float = 0.35
    softmax_temperature: float = 0.20
    smooth_rows: int = 17
    plot_examples: int = 18
    seed: int = 0


def fill_nan_1d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y), dtype=float)
    out = finite_interp(x, x, y)
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(y), dtype=np.float32)
    out[: int(finite[0])] = out[int(finite[0])]
    out[int(finite[-1]) + 1 :] = out[int(finite[-1])]
    return out.astype(np.float32)


def nearest_bool(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return finite_interp(x_new, x, np.asarray(y, dtype=np.float32), fill=0.0).astype(np.float32) > 0.5


def rolling_median(x: np.ndarray, rows: int) -> np.ndarray:
    rows = max(3, int(rows))
    if rows % 2 == 0:
        rows += 1
    return (
        pd.Series(np.asarray(x, dtype=float))
        .rolling(rows, center=True, min_periods=max(2, rows // 4))
        .median()
        .bfill()
        .ffill()
        .to_numpy(float)
    )


def safe_gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x)
    out = np.full(len(y), np.nan, dtype=np.float32)
    if int(ok.sum()) < 3:
        return np.nan_to_num(out, nan=0.0)
    idx = np.flatnonzero(ok)
    out[idx] = np.gradient(y[idx], x[idx]).astype(np.float32)
    return np.nan_to_num(out, nan=0.0)


def corr(x: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if mask is not None:
        m &= np.asarray(mask, dtype=bool)
    if int(m.sum()) < 8:
        return float("nan")
    xs = x[m]
    ys = y[m]
    if float(np.std(xs)) < 1e-10 or float(np.std(ys)) < 1e-10:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def rmse(y: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    m = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(pred)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((pred[m] - y[m]) ** 2)))


def linear_r2(X: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[float, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if int(m.sum()) < X.shape[1] + 8:
        return float("nan"), np.full(len(y), np.nan, dtype=np.float32)
    Xm = X[m]
    ym = y[m]
    mu = Xm.mean(axis=0, keepdims=True)
    sd = Xm.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-9, sd, 1.0)
    A = np.c_[np.ones(len(Xm)), (Xm - mu) / sd]
    beta, *_ = np.linalg.lstsq(A, ym, rcond=None)
    pred_m = A @ beta
    sst = float(np.sum((ym - ym.mean()) ** 2))
    sse = float(np.sum((ym - pred_m) ** 2))
    r2 = 1.0 - sse / max(sst, 1e-12)
    pred = np.full(len(y), np.nan, dtype=np.float32)
    pred[m] = pred_m.astype(np.float32)
    return float(r2), pred


def finite_unique_typewell(tvt: np.ndarray, gr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tvt = np.asarray(tvt, dtype=float)
    gr = np.asarray(gr, dtype=float)
    ok = np.isfinite(tvt) & np.isfinite(gr)
    tvt = tvt[ok]
    gr = gr[ok]
    if len(tvt) < 3:
        raise ValueError("not enough finite typewell samples")
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    keep = np.r_[True, np.diff(tvt) > 1e-9]
    return tvt[keep], gr[keep]


def load_case(path: Path, cfg: Config) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        well_id = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_md = z["h_MD"].astype(float)
        h_x = z["h_X"].astype(float)
        h_y = z["h_Y"].astype(float)
        h_z = z["h_Z"].astype(float)
        h_gr = z["h_GR"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        h_visible = z["h_visible_mask"].astype(bool) if "h_visible_mask" in z.files else np.isfinite(h_tvt_input)
        t_tvt, t_gr = finite_unique_typewell(z["t_TVT"], z["t_GR"])

    src = np.arange(len(h_md), dtype=float)
    row_pos = np.linspace(0, len(h_md) - 1, int(cfg.n_md), dtype=np.float32)
    md = finite_interp(row_pos, src, h_md)
    x = finite_interp(row_pos, src, h_x)
    y = finite_interp(row_pos, src, h_y)
    z = finite_interp(row_pos, src, h_z)
    gr = finite_interp(row_pos, src, h_gr)
    tvt_true = finite_interp(row_pos, src, h_tvt)
    tvt_input = finite_interp(row_pos, src, h_tvt_input)
    eval_mask = nearest_bool(row_pos, src, h_eval_mask)
    visible = nearest_bool(row_pos, src, h_visible) & np.isfinite(tvt_input)

    tvt_grid = np.linspace(float(t_tvt[0]), float(t_tvt[-1]), int(cfg.n_tvt), dtype=np.float32)
    t_gr_s = finite_interp(tvt_grid, t_tvt, t_gr)

    return {
        "well_id": well_id,
        "md": md.astype(np.float32),
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "z": z.astype(np.float32),
        "h_gr": fill_nan_1d(gr),
        "h_valid": np.isfinite(gr).astype(np.float32),
        "tvt_true": tvt_true.astype(np.float32),
        "tvt_input": tvt_input.astype(np.float32),
        "eval_mask": eval_mask.astype(bool),
        "visible_mask": visible.astype(bool),
        "tvt_grid": tvt_grid.astype(np.float32),
        "t_gr": fill_nan_1d(t_gr_s),
        "t_valid": np.isfinite(t_gr_s).astype(np.float32),
    }


def decode_score(score: np.ndarray, tvt_grid: np.ndarray, cfg: Config) -> dict[str, np.ndarray]:
    prob = stable_softmax(score, cfg.softmax_temperature)
    argmax_idx = np.argmax(prob, axis=1).astype(np.int32)
    expected = prob @ tvt_grid.astype(np.float32)
    top = np.partition(prob, -2, axis=1)[:, -2:]
    max_prob = top[:, 1]
    margin = top[:, 1] - top[:, 0]
    entropy = -(prob * np.log(np.maximum(prob, 1e-12))).sum(axis=1) / math.log(max(prob.shape[1], 2))
    return {
        "argmax_idx": argmax_idx,
        "argmax_tvt": tvt_grid[argmax_idx].astype(np.float32),
        "expected_tvt": expected.astype(np.float32),
        "max_prob": max_prob.astype(np.float32),
        "margin": margin.astype(np.float32),
        "entropy": entropy.astype(np.float32),
    }


def anchor_values(case: dict[str, Any]) -> tuple[float, float, int]:
    visible = np.asarray(case["visible_mask"], dtype=bool) & np.isfinite(case["tvt_input"])
    if not np.any(visible):
        idx = 0
    else:
        idx = int(np.flatnonzero(visible)[-1])
    return float(case["md"][idx]), float(case["tvt_input"][idx]), idx


def process_file(path_str: str, cfg_dict: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    cfg = Config(**cfg_dict)
    path = Path(path_str)
    try:
        case = load_case(path, cfg)
        score, _, _ = patch_corr_matrix(case, cfg)  # type: ignore[arg-type]
        decoded = decode_score(score, case["tvt_grid"], cfg)
        md = np.asarray(case["md"], dtype=float)
        x = np.asarray(case["x"], dtype=float)
        y = np.asarray(case["y"], dtype=float)
        z = np.asarray(case["z"], dtype=float)
        eval_mask = np.asarray(case["eval_mask"], dtype=bool) & np.isfinite(case["tvt_true"])
        anchor_md, anchor_tvt, anchor_idx = anchor_values(case)

        best_tvt = rolling_median(decoded["argmax_tvt"], cfg.smooth_rows)
        expected_tvt = rolling_median(decoded["expected_tvt"], cfg.smooth_rows)
        true_tvt = np.asarray(case["tvt_true"], dtype=float)
        delta_best = best_tvt - anchor_tvt
        delta_expected = expected_tvt - anchor_tvt
        delta_true = true_tvt - anchor_tvt

        dmd = md - anchor_md
        dx = x - float(x[anchor_idx])
        dy = y - float(y[anchor_idx])
        dz = z - float(z[anchor_idx])
        xy_dist = np.sqrt(dx**2 + dy**2)
        dx_dmd = safe_gradient(x, md)
        dy_dmd = safe_gradient(y, md)
        dz_dmd = safe_gradient(z, md)
        xy_speed = np.sqrt(dx_dmd**2 + dy_dmd**2)
        inc_proxy = np.abs(dz_dmd) / np.maximum(np.sqrt(dx_dmd**2 + dy_dmd**2 + dz_dmd**2), 1e-6)
        azimuth = np.unwrap(np.arctan2(dy_dmd, dx_dmd))
        dogleg_proxy = np.abs(safe_gradient(azimuth, md))
        v_best = safe_gradient(best_tvt, md)
        v_true = safe_gradient(true_tvt, md)

        X_geom = np.column_stack([dmd, dx, dy, dz, xy_dist])
        X_traj = np.column_stack([dmd, dx, dy, dz, xy_dist, dz_dmd, xy_speed, inc_proxy, dogleg_proxy])
        r2_geom, geom_pred = linear_r2(X_geom, delta_best, eval_mask)
        r2_traj, traj_pred = linear_r2(X_traj, delta_best, eval_mask)

        row = {
            "well": case["well_id"],
            "n_samples": int(len(md)),
            "anchor_md": anchor_md,
            "anchor_tvt": anchor_tvt,
            "eval_rows": int(eval_mask.sum()),
            "rmse_best_vs_true": rmse(true_tvt, best_tvt, eval_mask),
            "rmse_expected_vs_true": rmse(true_tvt, expected_tvt, eval_mask),
            "rmse_anchor_vs_true": rmse(true_tvt, np.full_like(true_tvt, anchor_tvt), eval_mask),
            "delta_best_range": float(np.nanpercentile(delta_best[eval_mask], 95) - np.nanpercentile(delta_best[eval_mask], 5))
            if np.any(eval_mask)
            else float("nan"),
            "delta_true_range": float(np.nanpercentile(delta_true[eval_mask], 95) - np.nanpercentile(delta_true[eval_mask], 5))
            if np.any(eval_mask)
            else float("nan"),
            "corr_best_true_delta": corr(delta_best, delta_true, eval_mask),
            "corr_vbest_vtrue": corr(v_best, v_true, eval_mask),
            "corr_delta_best_dmd": corr(delta_best, dmd, eval_mask),
            "corr_delta_best_dx": corr(delta_best, dx, eval_mask),
            "corr_delta_best_dy": corr(delta_best, dy, eval_mask),
            "corr_delta_best_dz": corr(delta_best, dz, eval_mask),
            "corr_delta_best_xy_dist": corr(delta_best, xy_dist, eval_mask),
            "corr_vbest_dz_dmd": corr(v_best, dz_dmd, eval_mask),
            "corr_vbest_xy_speed": corr(v_best, xy_speed, eval_mask),
            "corr_vbest_dogleg": corr(v_best, dogleg_proxy, eval_mask),
            "r2_delta_best_geometry": r2_geom,
            "r2_delta_best_trajectory": r2_traj,
            "median_entropy": float(np.nanmedian(decoded["entropy"][eval_mask])) if np.any(eval_mask) else float("nan"),
            "median_max_prob": float(np.nanmedian(decoded["max_prob"][eval_mask])) if np.any(eval_mask) else float("nan"),
            "median_margin": float(np.nanmedian(decoded["margin"][eval_mask])) if np.any(eval_mask) else float("nan"),
        }

        case_out = {
            "case": case,
            "score": score.astype(np.float32),
            "best_tvt": best_tvt.astype(np.float32),
            "expected_tvt": expected_tvt.astype(np.float32),
            "geom_pred": geom_pred.astype(np.float32),
            "traj_pred": traj_pred.astype(np.float32),
            "delta_best": delta_best.astype(np.float32),
            "delta_true": delta_true.astype(np.float32),
            "dmd": dmd.astype(np.float32),
            "dx": dx.astype(np.float32),
            "dy": dy.astype(np.float32),
            "dz": dz.astype(np.float32),
            "xy_dist": xy_dist.astype(np.float32),
            "dz_dmd": dz_dmd.astype(np.float32),
            "xy_speed": xy_speed.astype(np.float32),
            "dogleg_proxy": dogleg_proxy.astype(np.float32),
            "eval_mask": eval_mask.astype(bool),
        }
        return row, case_out, None
    except Exception:
        return {"well": path.stem, "error": traceback.format_exc()}, None, traceback.format_exc()


def plot_case(case_out: dict[str, Any], out_dir: Path) -> Path:
    case = case_out["case"]
    well = str(case["well_id"])
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in well)
    md = np.asarray(case["md"], dtype=float)
    tvt_grid = np.asarray(case["tvt_grid"], dtype=float)
    score = np.asarray(case_out["score"], dtype=float)
    eval_mask = np.asarray(case_out["eval_mask"], dtype=bool)
    true_tvt = np.asarray(case["tvt_true"], dtype=float)
    anchor_md, anchor_tvt, _ = anchor_values(case)

    finite_score = score[np.isfinite(score) & (score > -1e5)]
    if finite_score.size:
        vmin, vmax = np.percentile(finite_score, [2, 98])
    else:
        vmin, vmax = -1.0, 1.0

    fig, axes = plt.subplots(5, 1, figsize=(16, 16), sharex=False, constrained_layout=True)
    ax = axes[0]
    ax.imshow(
        score.T,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=float(vmin),
        vmax=float(vmax),
        extent=[float(md[0]), float(md[-1]), float(tvt_grid[0]), float(tvt_grid[-1])],
    )
    ax.plot(md, true_tvt, color="white", lw=1.2, label="TVT true")
    ax.plot(md, case_out["best_tvt"], color="#ff7f0e", lw=0.9, label="best local GR match")
    ax.axhline(anchor_tvt, color="#2ca02c", lw=1.0, ls="--", label="anchor")
    ax.axvline(anchor_md, color="white", lw=0.7, ls=":")
    ax.set_title(f"{well} | raw patch GR similarity: observed translation band")
    ax.set_ylabel("TVT")
    ax.legend(loc="best", ncol=3)

    ax = axes[1]
    ax.axhline(0, color="0.2", lw=0.8)
    ax.plot(md, case_out["delta_true"], color="black", lw=1.1, label="true TVT - anchor")
    ax.plot(md, case_out["delta_best"], color="#ff7f0e", lw=0.9, label="best GR translation")
    ax.plot(md, np.asarray(case_out["expected_tvt"]) - anchor_tvt, color="#1f77b4", lw=0.8, alpha=0.8, label="expected GR translation")
    ax.plot(md, np.asarray(case_out["traj_pred"]), color="#9467bd", lw=0.9, alpha=0.8, label="trajectory linear fit to best")
    if np.any(eval_mask):
        idx = np.flatnonzero(eval_mask)
        ax.axvspan(float(md[idx[0]]), float(md[idx[-1]]), color="0.9", zorder=-2)
    ax.set_ylabel("delta TVT")
    ax.legend(loc="best", ncol=4)

    ax = axes[2]
    ax.plot(md, robust_z(case["h_gr"]), color="0.15", lw=0.8, label="GR_h z")
    ax.plot(md, robust_z(np.asarray(case_out["delta_best"])), color="#ff7f0e", lw=0.8, alpha=0.8, label="z(best translation)")
    ax.set_ylabel("GR / translation")
    ax.legend(loc="best", ncol=2)

    ax = axes[3]
    for name, color in [("dx", "#1f77b4"), ("dy", "#2ca02c"), ("dz", "#d62728"), ("xy_dist", "#9467bd")]:
        ax.plot(md, robust_z(np.asarray(case_out[name])), lw=0.8, color=color, label=f"z({name})")
    ax.set_ylabel("trajectory displacement")
    ax.legend(loc="best", ncol=4)

    ax = axes[4]
    for name, color in [("dz_dmd", "#d62728"), ("xy_speed", "#9467bd"), ("dogleg_proxy", "#8c564b")]:
        ax.plot(md, robust_z(np.asarray(case_out[name])), lw=0.8, color=color, label=f"z({name})")
    ax.set_ylabel("local trajectory")
    ax.set_xlabel("MD")
    ax.legend(loc="best", ncol=3)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{safe}_grh_trajectory_deformation.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def summarize(rows: pd.DataFrame, out_dir: Path, cfg: Config, errors: list[str], figures: list[Path]) -> None:
    good = rows[~rows.get("error", pd.Series(False, index=rows.index)).notna()].copy() if "error" in rows else rows.copy()
    numeric_cols = [c for c in good.columns if c != "well" and pd.api.types.is_numeric_dtype(good[c])]
    summary = {}
    for col in numeric_cols:
        vals = good[col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            summary[col] = {
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "p10": float(np.percentile(vals, 10)),
                "p90": float(np.percentile(vals, 90)),
            }
    payload = {
        "config": asdict(cfg),
        "n_rows": int(len(rows)),
        "n_good": int(len(good)),
        "n_errors": int(len(errors)),
        "summary": summary,
        "figures": [p.as_posix() for p in figures],
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# GR_h Trajectory Deformation Audit",
        "",
        "This audit decodes the best local GR patch match from a raw MD x TVT similarity matrix,",
        "then measures whether the resulting apparent TVT translation is explained by the well trajectory.",
        "",
        "## Key Aggregates",
        "",
    ]
    key_cols = [
        "rmse_best_vs_true",
        "rmse_anchor_vs_true",
        "corr_best_true_delta",
        "corr_vbest_vtrue",
        "corr_delta_best_dz",
        "corr_delta_best_xy_dist",
        "corr_vbest_dz_dmd",
        "r2_delta_best_geometry",
        "r2_delta_best_trajectory",
        "median_entropy",
        "median_max_prob",
    ]
    table_rows = []
    for col in key_cols:
        if col in summary:
            s = summary[col]
            table_rows.append({"metric": col, "median": s["median"], "p10": s["p10"], "p90": s["p90"]})
    if table_rows:
        lines.append(pd.DataFrame(table_rows).to_csv(index=False))
    lines.extend(["", "## Strongest Trajectory-Explained Cases", ""])
    if "r2_delta_best_trajectory" in good:
        top = good.sort_values("r2_delta_best_trajectory", ascending=False).head(20)
        cols = [
            "well",
            "r2_delta_best_trajectory",
            "r2_delta_best_geometry",
            "corr_delta_best_dz",
            "corr_delta_best_xy_dist",
            "corr_best_true_delta",
            "rmse_best_vs_true",
            "rmse_anchor_vs_true",
        ]
        lines.append(top[[c for c in cols if c in top.columns]].to_csv(index=False))
    lines.extend(["", "## Figures", ""])
    for p in figures:
        lines.append(f"- `{p.as_posix()}`")
    if errors:
        lines.extend(["", "## Errors", ""])
        lines.extend(errors[:10])
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted((Path(cfg.npz_root) / cfg.split).glob("*.npz"))
    if int(cfg.max_wells) > 0:
        paths = paths[: int(cfg.max_wells)]
    if not paths:
        raise FileNotFoundError(f"No NPZ files found under {Path(cfg.npz_root) / cfg.split}")

    rows: list[dict[str, Any]] = []
    case_outputs: list[dict[str, Any]] = []
    errors: list[str] = []
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_file, str(p), asdict(cfg)): p for p in paths}
        for n, fut in enumerate(as_completed(futs), start=1):
            row, case_out, err = fut.result()
            rows.append(row)
            if case_out is not None:
                case_outputs.append(case_out)
            if err is not None:
                errors.append(err)
            if n == 1 or n % 25 == 0 or n == len(paths):
                print(f"[grh-deform] {n}/{len(paths)} rows={len(rows)} errors={len(errors)}", flush=True)

    per_well = pd.DataFrame(rows).sort_values("well")
    per_well.to_csv(out_dir / "grh_trajectory_deformation_per_well.csv", index=False)

    # Plot a small set that covers trajectory-explained, good and bad cases.
    figures: list[Path] = []
    good_rows = per_well[~per_well.get("error", pd.Series(False, index=per_well.index)).notna()].copy() if "error" in per_well else per_well.copy()
    selected: list[str] = []
    if not good_rows.empty:
        for col, asc in [
            ("r2_delta_best_trajectory", False),
            ("corr_best_true_delta", False),
            ("corr_best_true_delta", True),
            ("rmse_anchor_vs_true", False),
        ]:
            if col in good_rows:
                selected.extend(good_rows.sort_values(col, ascending=asc)["well"].head(max(3, int(cfg.plot_examples) // 4)).astype(str).tolist())
    selected = list(dict.fromkeys(selected))[: int(cfg.plot_examples)]
    case_by_well = {str(c["case"]["well_id"]): c for c in case_outputs}
    for well in selected:
        case_out = case_by_well.get(well)
        if case_out is not None:
            figures.append(plot_case(case_out, out_dir / "examples"))

    summarize(per_well, out_dir, cfg, errors, figures)
    print((out_dir / "report.md").read_text(encoding="utf-8").split("## Figures")[0], flush=True)
    print(f"[grh-deform] wrote {out_dir}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    defaults = Config()
    for field, value in asdict(defaults).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true" if not value else "store_false", default=value)
        else:
            ap.add_argument(arg, type=type(value), default=value)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    run(Config(**vars(args)))


if __name__ == "__main__":
    main()
