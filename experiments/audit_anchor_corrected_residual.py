#!/usr/bin/env python3
"""Audit what explains the invisible residual after anchor calibration."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 8 or np.nanstd(a[ok]) < 1e-9 or np.nanstd(b[ok]) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.gradient(y, x).astype(float)


def process(path: Path, sigma_ft: float) -> dict[str, float | str] | None:
    with np.load(path, allow_pickle=False) as z:
        md = z["h_MD"].astype(float)
        x = z["h_X"].astype(float)
        y = z["h_Y"].astype(float)
        zcoord = z["h_Z"].astype(float)
        tvt = z["h_TVT"].astype(float)
        gr = z["h_GR"].astype(float)
        visible = np.isfinite(z["h_TVT_input"].astype(float))
        tt = z["t_TVT"].astype(float)
        tg = z["t_GR"].astype(float)

    ok_type = np.isfinite(tt) & np.isfinite(tg)
    if int(ok_type.sum()) < 3:
        return None
    order = np.argsort(tt[ok_type])
    tt, tg = tt[ok_type][order], tg[ok_type][order]
    ref = np.interp(tvt, tt, tg, left=np.nan, right=np.nan)
    ok = np.isfinite(md) & np.isfinite(tvt) & np.isfinite(gr) & np.isfinite(ref)
    if int(ok.sum()) < 50 or int((ok & visible).sum()) < 20:
        return None
    finite = np.isfinite(ref)
    first, last = np.flatnonzero(finite)[[0, -1]]
    ref_filled = ref.copy()
    ref_filled[:first] = ref_filled[first]
    ref_filled[last + 1 :] = ref_filled[last]
    ref_filtered = gaussian_filter1d(ref_filled, float(sigma_ft), mode="nearest")

    fit = ok & visible
    end = int(np.flatnonzero(fit)[-1])
    hidden = ok & (~visible) & (np.arange(len(ok)) > end)
    if int(hidden.sum()) < 20:
        return None

    x0, xscale = np.nanmedian(ref_filtered[fit]), np.nanpercentile(ref_filtered[fit], 75) - np.nanpercentile(ref_filtered[fit], 25)
    y0, yscale = np.nanmedian(gr[fit]), np.nanpercentile(gr[fit], 75) - np.nanpercentile(gr[fit], 25)
    gain = float(yscale / max(xscale, 1e-6))
    offset = float(y0 - gain * x0)
    anchor_corr = gain * ref_filtered + offset
    residual = gr - anchor_corr

    anchor_tvt = float(np.nanmedian(tvt[fit]))
    delta_tvt = tvt - anchor_tvt
    dx, dy, dz = x - x[end], y - y[end], zcoord - zcoord[end]
    dtvt_dmd = gradient(tvt, md)
    dz_dmd = gradient(zcoord, md)
    xy_speed = np.sqrt(gradient(x, md) ** 2 + gradient(y, md) ** 2)
    gr_var = float(np.nanvar(gr[hidden]))
    residual_var = float(np.nanvar(residual[hidden]))
    return {
        "well": path.stem,
        "n_visible": int(fit.sum()),
        "n_hidden": int(hidden.sum()),
        "residual_var_frac": residual_var / max(gr_var, 1e-9),
        "corr_residual_delta_tvt": corr(residual[hidden], delta_tvt[hidden]),
        "corr_residual_dtvt_dmd": corr(gradient(residual, md)[hidden], dtvt_dmd[hidden]),
        "corr_residual_dz": corr(residual[hidden], dz[hidden]),
        "corr_residual_xy_dist": corr(residual[hidden], np.sqrt(dx[hidden] ** 2 + dy[hidden] ** 2)),
        "corr_residual_xy_speed": corr(residual[hidden], xy_speed[hidden]),
        "corr_residual_dz_dmd": corr(gradient(residual, md)[hidden], dz_dmd[hidden]),
        "corr_residual_gr": corr(residual[hidden], gr[hidden]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/npz/rogii/train")
    parser.add_argument("--metrics-csv", default="outputs/anchor_residual_kriging_local24_full_codex/well_metrics.csv")
    parser.add_argument("--out-dir", default="outputs/anchor_corrected_residual_audit")
    parser.add_argument("--sigma-ft", type=float, default=2.0)
    args = parser.parse_args()

    metrics = pd.read_csv(args.metrics_csv, usecols=["well", "regime"])
    alias = {"anchor_safe": "stable", "dynamic_mixed": "mixed", "oscillating": "oscillating"}
    metrics["label"] = metrics["regime"].map(alias).fillna(metrics["regime"])
    rows = []
    for _, row in metrics.iterrows():
        result = process(Path(args.data_dir) / f"{row.well}.npz", args.sigma_ft)
        if result is not None:
            result["regime"] = row.label
            rows.append(result)
    df = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_well.csv", index=False)
    cols = [c for c in df.columns if c.startswith("corr_") or c == "residual_var_frac"]
    summary = df.groupby("regime")[cols].agg(["median", "mean", "count"]).round(4)
    summary.to_csv(out / "by_regime.csv")
    print(summary.to_string())
    print(f"wells={len(df)} sigma_ft={args.sigma_ft:g} out={out}")


if __name__ == "__main__":
    main()
