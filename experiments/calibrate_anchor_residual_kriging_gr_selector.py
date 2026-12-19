#!/usr/bin/env python3
"""OOF GR-conditioned selector for anchor-residual kriging shrinkage.

Input is a completed `run_anchor_residual_kriging_oof.py` sweep.  This script
extracts per-well GR/trajectory features available at inference time and tests
whether they can select the shrinkage level of the kriged residual:

    TVT_hat = TVT_anchor + alpha_sigma * krige(TVT - TVT_anchor)

The selector is intentionally simple and transparent: k-nearest neighbors in
feature space, evaluated out-of-fold by well.  It is a calibration diagnostic,
not a final model.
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


@dataclass
class Config:
    kriging_dir: str = "outputs/anchor_residual_kriging_oof_sigma_sweep"
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/anchor_residual_kriging_gr_selector"
    jobs: int = 24
    folds: int = 5
    knn_k: int = 41
    seed: int = 0
    plot: bool = True


def rmse_cols(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("rmse_shrink_s")]
    return sorted(cols, key=lambda c: float(c.split("rmse_shrink_s", 1)[1].replace("p", ".")))


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 8:
        return float("nan")
    xs = x[m]
    ys = y[m]
    if np.std(xs) < 1e-9 or np.std(ys) < 1e-9:
        return float("nan")
    return float(np.corrcoef(xs, ys)[0, 1])


def rolling_stat(x: np.ndarray, rows: int, kind: str) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=float))
    rows = max(3, int(rows))
    if rows % 2 == 0:
        rows += 1
    if kind == "mean":
        return s.rolling(rows, center=True, min_periods=max(2, rows // 5)).mean().bfill().ffill().to_numpy(float)
    if kind == "std":
        return s.rolling(rows, center=True, min_periods=max(2, rows // 5)).std().bfill().ffill().fillna(0).to_numpy(float)
    raise ValueError(kind)


def median_step(md: np.ndarray) -> float:
    d = np.diff(np.asarray(md, dtype=float))
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if len(d) else 1.0


def rows_for(md: np.ndarray, width_ft: float) -> int:
    return max(3, int(round(float(width_ft) / max(median_step(md), 1e-6))))


def sign_changes(x: np.ndarray, eps: float = 1e-6) -> int:
    x = np.asarray(x, dtype=float)
    s = np.where(x > eps, 1, np.where(x < -eps, -1, 0))
    s = s[s != 0]
    return int(np.sum(s[1:] != s[:-1])) if len(s) > 1 else 0


def process_well(well: str, data_dir: str) -> tuple[str, dict[str, float] | None, str | None]:
    try:
        path = Path(data_dir) / f"{well}__horizontal_well.csv"
        h = pd.read_csv(path).sort_values("MD").reset_index(drop=True)
        md = h["MD"].to_numpy(float)
        x = h["X"].to_numpy(float)
        y = h["Y"].to_numpy(float)
        z = h["Z"].to_numpy(float)
        gr = h["GR"].to_numpy(float)
        tvt_input = h["TVT_input"].to_numpy(float)
        visible = np.isfinite(tvt_input)
        if visible.sum() < 20:
            return well, None, "not enough visible"
        anchor_idx = int(np.flatnonzero(visible)[-1])
        hidden = (~visible) & (np.arange(len(md)) > anchor_idx)
        if hidden.sum() < 20:
            return well, None, "not enough hidden"
        anchor_md = float(md[anchor_idx])
        dt = md - anchor_md
        dt_h = dt[hidden]
        gr_filled = pd.Series(gr).interpolate().bfill().ffill().to_numpy(float)
        local = rows_for(md, 96.0)
        long = rows_for(md, 384.0)
        gr_local = rolling_stat(gr_filled, local, "mean")
        gr_long = rolling_stat(gr_filled, long, "mean")
        gr_amp = rolling_stat(gr_filled, local, "std")
        dgr = np.gradient(gr_local, md)
        dlong = np.gradient(gr_long, md)
        prefix = visible & (np.arange(len(md)) <= anchor_idx)
        tail_prefix = prefix & (md >= anchor_md - 800.0)
        if tail_prefix.sum() < 8:
            tail_prefix = prefix
        gr_anchor = float(gr_local[anchor_idx])
        amp_anchor = float(gr_amp[anchor_idx])
        feats = {
            "anchor_tvt": float(tvt_input[anchor_idx]),
            "anchor_z": float(z[anchor_idx]),
            "hidden_len": float(hidden.sum()),
            "hidden_md_span": float(np.nanmax(dt_h) - np.nanmin(dt_h)),
            "hidden_z_span": float(np.nanmax(z[hidden]) - np.nanmin(z[hidden])),
            "xy_span": float(np.hypot(np.nanmax(x[hidden]) - np.nanmin(x[hidden]), np.nanmax(y[hidden]) - np.nanmin(y[hidden]))),
            "gr_hidden_mean": float(np.nanmean(gr_filled[hidden])),
            "gr_hidden_std": float(np.nanstd(gr_filled[hidden])),
            "gr_hidden_p10": float(np.nanpercentile(gr_filled[hidden], 10)),
            "gr_hidden_p90": float(np.nanpercentile(gr_filled[hidden], 90)),
            "gr_amp_mean": float(np.nanmean(gr_amp[hidden])),
            "gr_amp_p90": float(np.nanpercentile(gr_amp[hidden], 90)),
            "gr_amp_anchor": amp_anchor,
            "gr_amp_ratio": float(np.nanmean(gr_amp[hidden]) / max(abs(amp_anchor), 1e-6)),
            "gr_local_shift_abs_mean": float(np.nanmean(np.abs(gr_local[hidden] - gr_anchor))),
            "gr_local_shift_p90": float(np.nanpercentile(np.abs(gr_local[hidden] - gr_anchor), 90)),
            "gr_grad_abs_mean": float(np.nanmean(np.abs(dgr[hidden]))),
            "gr_grad_abs_p90": float(np.nanpercentile(np.abs(dgr[hidden]), 90)),
            "gr_long_grad_abs_mean": float(np.nanmean(np.abs(dlong[hidden]))),
            "gr_grad_sign_changes": float(sign_changes(dgr[hidden], eps=1e-3)),
            "gr_amp_grad_sign_changes": float(sign_changes(np.gradient(gr_amp, md)[hidden], eps=1e-3)),
            "prefix_gr_std": float(np.nanstd(gr_filled[tail_prefix])),
            "prefix_gr_amp_mean": float(np.nanmean(gr_amp[tail_prefix])),
            "prefix_to_hidden_amp_ratio": float(np.nanmean(gr_amp[hidden]) / max(np.nanmean(gr_amp[tail_prefix]), 1e-6)),
            "prefix_hidden_gr_corr": safe_corr(
                np.interp(np.linspace(0, 1, min(256, int(hidden.sum()))), np.linspace(0, 1, int(tail_prefix.sum())), gr_filled[tail_prefix]),
                np.interp(np.linspace(0, 1, min(256, int(hidden.sum()))), np.linspace(0, 1, int(hidden.sum())), gr_filled[hidden]),
            ),
        }
        return well, feats, None
    except Exception:
        return well, None, traceback.format_exc()


def extract_features(wells: list[str], cfg: Config) -> tuple[pd.DataFrame, dict[str, str]]:
    rows: list[dict[str, float | str]] = []
    errors: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_well, w, cfg.data_dir): w for w in wells}
        for i, fut in enumerate(as_completed(futs), 1):
            well, feats, err = fut.result()
            if err:
                errors[well] = err
            elif feats is not None:
                rows.append({"well": well, **feats})
            if i % 100 == 0:
                print(f"[gr-selector] features {i}/{len(wells)} rows={len(rows)} errors={len(errors)}", flush=True)
    return pd.DataFrame(rows), errors


def assign_folds(wells: pd.Series, folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = np.arange(len(wells))
    rng.shuffle(order)
    out = np.zeros(len(wells), dtype=int)
    out[order] = np.arange(len(wells)) % int(folds)
    return out


def zscore(train_x: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(train_x, axis=0)
    scale = np.nanpercentile(train_x, 75, axis=0) - np.nanpercentile(train_x, 25, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, 1.0)
    train_z = np.where(np.isfinite(train_x), train_x, med)
    x_z = np.where(np.isfinite(x), x, med)
    return (train_z - med) / scale, (x_z - med) / scale, scale


def knn_select(train_x: np.ndarray, train_losses: np.ndarray, x: np.ndarray, k: int) -> np.ndarray:
    pred = np.zeros(len(x), dtype=int)
    k = max(1, min(int(k), len(train_x)))
    for i in range(len(x)):
        d = np.sum((train_x - x[i]) ** 2, axis=1)
        nn = np.argpartition(d, k - 1)[:k]
        score = np.nanmean(train_losses[nn], axis=0)
        pred[i] = int(np.nanargmin(score))
    return pred


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    metrics = pd.read_csv(Path(cfg.kriging_dir) / "well_metrics.csv")
    cols = rmse_cols(metrics)
    if not cols:
        raise ValueError("No rmse_shrink_s* columns found. Run kriging with --sweep-shrink-sigmas first.")
    feats, errors = extract_features(metrics["well"].astype(str).tolist(), cfg)
    feats = feats.rename(columns={c: f"grf_{c}" for c in feats.columns if c != "well"})
    df = metrics.merge(feats, on="well", how="inner")
    if errors:
        (out_dir / "feature_errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    feature_cols = [c for c in feats.columns if c != "well"]
    df["fold"] = assign_folds(df["well"], cfg.folds, cfg.seed)
    selected_col = np.empty(len(df), dtype=object)
    selected_rmse = np.full(len(df), np.nan, dtype=float)
    losses = df[cols].to_numpy(float)
    x_all = df[feature_cols].to_numpy(float)
    for fold in range(int(cfg.folds)):
        train = df["fold"].to_numpy(int) != fold
        val = ~train
        train_z, val_z, _ = zscore(x_all[train], x_all[val])
        chosen = knn_select(train_z, losses[train], val_z, cfg.knn_k)
        val_idx = np.flatnonzero(val)
        for row_i, choice in zip(val_idx, chosen):
            selected_col[row_i] = cols[int(choice)]
            selected_rmse[row_i] = losses[row_i, int(choice)]
    df["selected_rmse"] = selected_rmse
    df["selected_col"] = selected_col
    oracle_idx = np.nanargmin(losses, axis=1)
    df["oracle_rmse"] = losses[np.arange(len(df)), oracle_idx]
    df["oracle_col"] = [cols[i] for i in oracle_idx]
    global_best = min(cols, key=lambda c: float(df[c].mean()))
    median_best = min(cols, key=lambda c: float(df[c].median()))
    df["global_best_rmse"] = df[global_best]
    df["median_best_rmse"] = df[median_best]
    df.to_csv(out_dir / "gr_selector_metrics.csv", index=False)

    lines = [
        f"# GR-conditioned shrink selector - {len(df)} wells",
        "",
        f"features: {len(feature_cols)}  folds: {cfg.folds}  k: {cfg.knn_k}",
        f"candidate columns: {', '.join(cols)}",
        "",
        "```",
        f"{'model':20}{'median':>10}{'mean':>10}{'win_vs_H0':>12}",
    ]
    models = {
        "H0": df["rmse_hold"],
        "global_best": df["global_best_rmse"],
        "median_best": df["median_best_rmse"],
        "GR_knn_oof": df["selected_rmse"],
        "oracle": df["oracle_rmse"],
    }
    h0 = df["rmse_hold"].to_numpy(float)
    for name, vals in models.items():
        v = vals.to_numpy(float)
        lines.append(f"{name:20}{np.nanmedian(v):>10.3f}{np.nanmean(v):>10.3f}{int(np.sum(v < h0)):>12}/{len(v)}")
    lines.append("```")
    lines.append("")
    lines.append(f"global_best={global_best}; median_best={median_best}")
    lines.append("")
    lines.append("## Regimes")
    for regime, g in df.groupby("regime"):
        lines.append(
            f"- {regime}: n={len(g)} "
            f"H0={g['rmse_hold'].median():.2f} "
            f"GR_knn={g['selected_rmse'].median():.2f} "
            f"oracle={g['oracle_rmse'].median():.2f} "
            f"win={int((g['selected_rmse'] < g['rmse_hold']).sum())}/{len(g)}"
        )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)

    if cfg.plot:
        counts = df["selected_col"].value_counts().sort_index()
        fig, ax = plt.subplots(figsize=(10, 4))
        counts.plot.bar(ax=ax, color="tab:blue")
        ax.set_title("OOF selected shrinkage levels from GR features")
        ax.set_ylabel("well count")
        fig.tight_layout()
        fig.savefig(out_dir / "selected_shrinkage_counts.png", dpi=150)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--kriging-dir", default=Config.kriging_dir)
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--jobs", type=int, default=Config.jobs)
    p.add_argument("--folds", type=int, default=Config.folds)
    p.add_argument("--knn-k", type=int, default=Config.knn_k)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--no-plot", action="store_true")
    a = p.parse_args()
    run(Config(kriging_dir=a.kriging_dir, data_dir=a.data_dir, out_dir=a.out_dir, jobs=a.jobs, folds=a.folds, knn_k=a.knn_k, seed=a.seed, plot=not a.no_plot))


if __name__ == "__main__":
    main()
