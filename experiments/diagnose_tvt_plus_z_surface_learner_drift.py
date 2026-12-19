#!/usr/bin/env python3
"""Diagnose drift modes of the anchor-relative TVT+Z surface learner."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_tvt_plus_z_surface_learner_oof import (
    Config as LearnerConfig,
    assign_folds,
    fit_models,
    load_train_points,
    predict_models,
    rmse,
)


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    metrics_csv: str = "outputs/anchor_residual_kriging_local24_full_codex/well_metrics.csv"
    out_dir: str = "outputs/tvt_plus_z_surface_learner_drift_diagnosis_codex"
    mode: str = "anchor_relative"
    model_name: str = "rbf_g0.03"
    folds: int = 5
    row_stride: int = 64
    max_points_per_fold: int = 10000
    n_components: int = 64
    gammas: str = "0.03"
    ridge_alpha: float = 10.0
    poly_degree: int = 2
    seed: int = 0


def learner_cfg(cfg: Config) -> LearnerConfig:
    return LearnerConfig(
        data_dir=cfg.data_dir,
        out_dir=cfg.out_dir,
        folds=cfg.folds,
        row_stride=cfg.row_stride,
        max_points_per_fold=cfg.max_points_per_fold,
        n_components=cfg.n_components,
        gammas=cfg.gammas,
        ridge_alpha=cfg.ridge_alpha,
        poly_degree=cfg.poly_degree,
        mode=cfg.mode,
        seed=cfg.seed,
    )


def gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 3:
        return np.full_like(y, np.nan)
    filled = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
    return np.gradient(filled, x)


def sign_acc(pred: np.ndarray, true: np.ndarray, eps: float = 0.002) -> float:
    ps = np.where(pred > eps, 1, np.where(pred < -eps, -1, 0))
    ts = np.where(true > eps, 1, np.where(true < -eps, -1, 0))
    ok = (ps != 0) & (ts != 0)
    return float(np.mean(ps[ok] == ts[ok])) if ok.any() else float("nan")


def diagnose_well(path: Path, models: dict[str, object], cfg: Config) -> dict | None:
    h = pd.read_csv(path).sort_values("MD").reset_index(drop=True)
    required = {"MD", "X", "Y", "Z", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        return None
    md = h["MD"].to_numpy(float)
    x = h["X"].to_numpy(float)
    y = h["Y"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    eval_mask = (~visible) & np.isfinite(tvt) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if visible.sum() < 8 or eval_mask.sum() < 20:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    query = np.c_[x - float(x[anchor_idx]), y - float(y[anchor_idx])]
    a0 = float(tvt_input[anchor_idx] + z[anchor_idx])
    preds = predict_models(models, query)
    name = cfg.model_name if cfg.model_name in preds else sorted(preds)[0]
    ahat = preds[name] + a0
    direct = ahat - z
    hold = np.full(len(h), float(tvt_input[anchor_idx]))
    e_direct = direct[eval_mask] - tvt[eval_mask]
    e_hold = hold[eval_mask] - tvt[eval_mask]
    dist = md[eval_mask] - float(md[anchor_idx])
    xy_rel = query
    xy_dist = np.sqrt(np.sum(xy_rel * xy_rel, axis=1))
    pred_slope = gradient(direct, md)
    true_slope = gradient(tvt, md)
    rec = {
        "well": path.name.split("__", 1)[0],
        "n_eval": int(eval_mask.sum()),
        "anchor_md": float(md[anchor_idx]),
        "anchor_tvt": float(tvt_input[anchor_idx]),
        "eval_span_ft": float(np.nanmax(dist) - np.nanmin(dist)),
        "max_dist_ft": float(np.nanmax(dist)),
        "xy_span_ft": float(np.nanmax(xy_dist[eval_mask]) - np.nanmin(xy_dist[eval_mask])),
        "xy_max_from_anchor_ft": float(np.nanmax(xy_dist[eval_mask])),
        "z_span_eval": float(np.nanmax(z[eval_mask]) - np.nanmin(z[eval_mask])),
        "true_tvt_span_eval": float(np.nanmax(tvt[eval_mask]) - np.nanmin(tvt[eval_mask])),
        "pred_tvt_span_eval": float(np.nanmax(direct[eval_mask]) - np.nanmin(direct[eval_mask])),
        "rmse_hold": rmse(e_hold),
        "rmse_direct": rmse(e_direct),
        "gain_direct": rmse(e_hold) - rmse(e_direct),
        "bias_direct": float(np.nanmean(e_direct)),
        "mae_direct": float(np.nanmean(np.abs(e_direct))),
        "err_p95_abs": float(np.nanpercentile(np.abs(e_direct), 95)),
        "pred_slope_abs_p95": float(np.nanpercentile(np.abs(pred_slope[eval_mask]), 95)),
        "true_slope_abs_p95": float(np.nanpercentile(np.abs(true_slope[eval_mask]), 95)),
        "slope_sign_acc": sign_acc(pred_slope[eval_mask], true_slope[eval_mask]),
        "model_name": name,
    }
    return rec


def scatter(df: pd.DataFrame, x: str, y: str, out: Path, color: str = "gain_direct") -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    c = df[color] if color in df else None
    sc = ax.scatter(df[x], df[y], c=c, cmap="coolwarm", s=18, alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.grid(alpha=0.25)
    if c is not None:
        fig.colorbar(sc, ax=ax, label=color)
    fig.tight_layout()
    fig.savefig(out, dpi=170)
    plt.close(fig)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.folds, cfg.seed)
    lcfg = learner_cfg(cfg)
    rows = []
    for fold in range(int(cfg.folds)):
        train_paths = [by_well[w] for w in wells if folds[w] != fold]
        val_wells = [w for w in wells if folds[w] == fold]
        train_pts = load_train_points(train_paths, lcfg)
        models = fit_models(train_pts, lcfg, fold)
        print(f"[drift-diagnosis] fold={fold} train_pts={len(train_pts)} val={len(val_wells)}", flush=True)
        for w in val_wells:
            rec = diagnose_well(by_well[w], models, cfg)
            if rec is not None:
                rec["fold"] = fold
                rows.append(rec)
    df = pd.DataFrame(rows)
    if Path(cfg.metrics_csv).exists():
        reg = pd.read_csv(cfg.metrics_csv)
        if {"well", "regime"}.issubset(reg.columns):
            df = df.merge(reg[["well", "regime", "delta_abs_p95", "delta_range"]], on="well", how="left")
    df.to_csv(out_dir / "drift_diagnosis_by_well.csv", index=False)
    for x in ["max_dist_ft", "xy_max_from_anchor_ft", "true_tvt_span_eval", "pred_tvt_span_eval", "pred_slope_abs_p95", "slope_sign_acc"]:
        if x in df:
            scatter(df, x, "gain_direct", out_dir / f"gain_vs_{x}.png")
            scatter(df, x, "rmse_direct", out_dir / f"rmse_direct_vs_{x}.png")
    grouped = []
    if "regime" in df.columns:
        grouped = (
            df.groupby("regime")
            .agg(
                n=("well", "count"),
                hold_median=("rmse_hold", "median"),
                direct_median=("rmse_direct", "median"),
                gain_median=("gain_direct", "median"),
                win_rate=("gain_direct", lambda x: float(np.mean(np.asarray(x) > 0))),
                slope_sign_acc_median=("slope_sign_acc", "median"),
                max_dist_median=("max_dist_ft", "median"),
            )
            .reset_index()
            .sort_values("gain_median", ascending=False)
        )
        grouped.to_csv(out_dir / "drift_diagnosis_by_regime.csv", index=False)
    corr_cols = [
        "gain_direct",
        "rmse_direct",
        "max_dist_ft",
        "xy_max_from_anchor_ft",
        "z_span_eval",
        "true_tvt_span_eval",
        "pred_tvt_span_eval",
        "pred_slope_abs_p95",
        "slope_sign_acc",
        "delta_abs_p95",
        "delta_range",
    ]
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr = df[corr_cols].corr(numeric_only=True)
    corr.to_csv(out_dir / "drift_diagnosis_correlations.csv")
    lines = ["# TVT+Z Surface Learner Drift Diagnosis", ""]
    lines.append("## Regime summary")
    lines.append("")
    lines.append(grouped.round(3).to_string(index=False) if isinstance(grouped, pd.DataFrame) and len(grouped) else "No regime column.")
    lines.append("")
    lines.append("## Strongest correlations with gain_direct")
    if "gain_direct" in corr:
        s = corr["gain_direct"].drop("gain_direct", errors="ignore").sort_values(key=lambda x: x.abs(), ascending=False)
        lines.append(s.round(3).to_string())
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[drift-diagnosis] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--metrics-csv", default=Config.metrics_csv)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--mode", choices=["anchor_relative"], default=Config.mode)
    p.add_argument("--model-name", default=Config.model_name)
    p.add_argument("--folds", type=int, default=Config.folds)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--max-points-per-fold", type=int, default=Config.max_points_per_fold)
    p.add_argument("--n-components", type=int, default=Config.n_components)
    p.add_argument("--gammas", default=Config.gammas)
    p.add_argument("--ridge-alpha", type=float, default=Config.ridge_alpha)
    p.add_argument("--poly-degree", type=int, default=Config.poly_degree)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
