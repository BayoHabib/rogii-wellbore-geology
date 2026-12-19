"""Audit visual resemblance between horizontal GR and typewell GR at true TVT.

The previous pointwise audit answered: "is GR_h equal to GR_t(TVT_h)?".
This script answers a more visual question:

    Along MD, if we sample the typewell at the true horizontal TVT trajectory,
    do GR_h(MD) and GR_t(TVT_h(MD)) have similar shape?

It reports robust-z correlations, smoothed correlations, and residuals after a
per-well affine calibration.  This is train-target diagnostic only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/audit_projected_gr_visual_resemblance"
    max_wells: int = 0
    diagnostic_wells: int = 12
    smooth_windows: str = "5,25,101"


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    out: list[Path] = []
    for row in rows:
        p = Path(row["path"])
        out.append(p if p.is_absolute() or p.exists() else npz_root / p)
    return out


def robust_z(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    med = np.nanmedian(y)
    mad = np.nanmedian(np.abs(y - med))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < eps:
        scale = np.nanstd(y)
    if not np.isfinite(scale) or scale < eps:
        return np.zeros_like(y, dtype=np.float32)
    return ((y - med) / scale).astype(np.float32)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full(len(x_new), np.nan, dtype=np.float32)
    xp = x[m]
    fp = y[m]
    order = np.argsort(xp)
    xp = xp[order]
    fp = fp[order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full(len(x_new), np.nan, dtype=np.float32)
    return np.interp(x_new, xp, fp, left=np.nan, right=np.nan).astype(np.float32)


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    w = int(max(1, window))
    y = np.asarray(x, dtype=float)
    if w <= 1:
        return y.astype(np.float32)
    valid = np.isfinite(y).astype(float)
    yf = np.nan_to_num(y, nan=0.0)
    k = np.ones(w, dtype=float)
    num = np.convolve(yf, k, mode="same")
    den = np.convolve(valid, k, mode="same")
    out = num / np.maximum(den, 1e-9)
    out[den <= 0] = np.nan
    return out.astype(np.float32)


def corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 3:
        return float("nan")
    x = np.asarray(a[m], dtype=float)
    y = np.asarray(b[m], dtype=float)
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx < 1e-9 or sy < 1e-9:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def affine_fit_predict(source: np.ndarray, target: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    m = np.asarray(mask, dtype=bool) & np.isfinite(source) & np.isfinite(target)
    pred = np.full(len(source), np.nan, dtype=np.float32)
    if int(m.sum()) < 3:
        return pred, float("nan"), float("nan")
    x = np.asarray(source[m], dtype=float)
    y = np.asarray(target[m], dtype=float)
    a, b = np.polyfit(x, y, deg=1)
    pred = (a * np.asarray(source, dtype=float) + b).astype(np.float32)
    return pred, float(a), float(b)


def rmse(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((np.asarray(a[m], dtype=float) - np.asarray(b[m], dtype=float)) ** 2)))


def mae(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(a[m], dtype=float) - np.asarray(b[m], dtype=float))))


def analyze_well(path: Path, cfg: CFG, smooth_windows: list[int], out_dir: Path, diagnostic: bool) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(float)
        h_gr = z["h_GR"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt = z["t_TVT"].astype(float)
        t_gr = z["t_GR"].astype(float)

    projected_t_gr = finite_interp(h_tvt, t_tvt, t_gr)
    base = np.isfinite(md) & np.isfinite(h_gr) & np.isfinite(h_tvt) & np.isfinite(projected_t_gr)
    visible = base & np.isfinite(h_tvt_input)
    hidden = base & eval_mask
    h_z = robust_z(h_gr)
    p_z = robust_z(projected_t_gr)

    affine_pred_all, affine_a, affine_b = affine_fit_predict(projected_t_gr, h_gr, base)
    affine_pred_visible, affine_visible_a, affine_visible_b = affine_fit_predict(projected_t_gr, h_gr, visible)

    row: dict[str, Any] = {
        "well": well,
        "n_base": int(base.sum()),
        "n_visible": int(visible.sum()),
        "n_eval": int(hidden.sum()),
        "raw_corr_all": corr(h_gr, projected_t_gr, base),
        "raw_corr_eval": corr(h_gr, projected_t_gr, hidden),
        "z_corr_all": corr(h_z, p_z, base),
        "z_corr_eval": corr(h_z, p_z, hidden),
        "raw_mae_eval": mae(h_gr, projected_t_gr, hidden),
        "z_mae_eval": mae(h_z, p_z, hidden),
        "affine_all_a": affine_a,
        "affine_all_b": affine_b,
        "affine_all_mae_eval": mae(h_gr, affine_pred_all, hidden),
        "affine_all_rmse_eval": rmse(h_gr, affine_pred_all, hidden),
        "affine_visible_a": affine_visible_a,
        "affine_visible_b": affine_visible_b,
        "affine_visible_mae_eval": mae(h_gr, affine_pred_visible, hidden),
        "affine_visible_rmse_eval": rmse(h_gr, affine_pred_visible, hidden),
    }

    for w in smooth_windows:
        hz_s = rolling_mean(h_z, w)
        pz_s = rolling_mean(p_z, w)
        row[f"z_smooth{w}_corr_eval"] = corr(hz_s, pz_s, hidden)
        row[f"z_smooth{w}_mae_eval"] = mae(hz_s, pz_s, hidden)

    if diagnostic:
        diag = out_dir / "diagnostics"
        diag.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in well)
        fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
        axes[0].plot(md, h_gr, color="black", lw=0.8, label="GR_h")
        axes[0].plot(md, projected_t_gr, color="tab:green", lw=0.8, alpha=0.8, label="GR_typewell(TVT_h)")
        axes[0].plot(md, affine_pred_visible, color="tab:orange", lw=0.8, alpha=0.8, label="affine from visible")
        axes[0].legend(loc="best")
        axes[0].set_ylabel("GR raw")
        axes[0].set_title(f"{well} projected typewell GR along true TVT")

        axes[1].plot(md, h_z, color="black", lw=0.8, label="z GR_h")
        axes[1].plot(md, p_z, color="tab:green", lw=0.8, alpha=0.8, label="z projected")
        for w in smooth_windows[:2]:
            axes[1].plot(md, rolling_mean(h_z, w), lw=0.9, alpha=0.7, label=f"h smooth{w}")
            axes[1].plot(md, rolling_mean(p_z, w), lw=0.9, alpha=0.7, label=f"t smooth{w}")
        axes[1].legend(loc="best", ncol=2)
        axes[1].set_ylabel("robust z")

        residual = h_gr - affine_pred_visible
        axes[2].plot(md, residual, color="tab:red", lw=0.8, label="GR_h - affine_visible(projected)")
        axes[2].axhline(0.0, color="0.4", lw=0.8)
        if np.any(hidden):
            idx = np.flatnonzero(hidden)
            axes[2].axvspan(float(md[idx[0]]), float(md[idx[-1]]), color="0.9", zorder=-1)
        axes[2].legend(loc="best")
        axes[2].set_ylabel("residual")
        axes[2].set_xlabel("MD")
        fig.savefig(diag / f"{safe}_projected_gr.png", dpi=140)
        plt.close(fig)

    return row


def summarize(df: pd.DataFrame, smooth_windows: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {"n_wells": int(len(df)), "total_eval": int(df["n_eval"].sum())}
    weight = df["n_eval"].to_numpy(dtype=float)
    for col in [
        "raw_corr_eval",
        "z_corr_eval",
        "raw_mae_eval",
        "z_mae_eval",
        "affine_all_mae_eval",
        "affine_visible_mae_eval",
        "affine_all_rmse_eval",
        "affine_visible_rmse_eval",
    ] + [f"z_smooth{w}_corr_eval" for w in smooth_windows] + [f"z_smooth{w}_mae_eval" for w in smooth_windows]:
        vals = df[col].to_numpy(dtype=float)
        m = np.isfinite(vals) & np.isfinite(weight) & (weight > 0)
        if not np.any(m):
            out[f"{col}_weighted_mean"] = float("nan")
            out[f"{col}_median_well"] = float("nan")
        else:
            out[f"{col}_weighted_mean"] = float(np.average(vals[m], weights=weight[m]))
            out[f"{col}_median_well"] = float(np.median(vals[m]))
    return out


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    smooth_windows = [int(x) for x in cfg.smooth_windows.split(",") if x.strip()]
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: int(cfg.max_wells)]
    rows = []
    for i, path in enumerate(paths, start=1):
        rows.append(analyze_well(path, cfg, smooth_windows, out_dir, i <= int(cfg.diagnostic_wells)))
        if i % 100 == 0 or i == len(paths):
            print(f"[visual-gr] {i}/{len(paths)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_well_projected_gr_visual_resemblance.csv", index=False)
    summary = summarize(df, smooth_windows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap


def main() -> None:
    run(CFG(**vars(build_argparser().parse_args())))


if __name__ == "__main__":
    main()
