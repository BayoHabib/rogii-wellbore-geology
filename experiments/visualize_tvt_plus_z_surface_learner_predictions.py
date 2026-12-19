#!/usr/bin/env python3
"""Plot example TVT+Z surface learner OOF predictions for selected wells."""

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
    metrics_csv: str = "outputs/tvt_plus_z_surface_learner_anchorrel_smoke_codex/well_metrics.csv"
    out_dir: str = "outputs/tvt_plus_z_surface_learner_prediction_examples_codex"
    mode: str = "anchor_relative"
    model_name: str = "rbf_g0.03"
    folds: int = 5
    row_stride: int = 64
    max_points_per_fold: int = 10000
    n_components: int = 64
    gammas: str = "0.03"
    ridge_alpha: float = 10.0
    poly_degree: int = 2
    wells_per_bucket: int = 4
    seed: int = 0


def pick_examples(metrics: pd.DataFrame, cfg: Config) -> list[str]:
    model_col = f"rmse_{cfg.model_name}_direct"
    if model_col not in metrics.columns:
        model_col = [c for c in metrics.columns if c.startswith("rmse_rbf_") and c.endswith("_direct")][0]
    m = metrics.copy()
    m["gain"] = m["rmse_hold"] - m[model_col]
    picks = []
    picks.extend(m.sort_values("gain", ascending=False)["well"].head(cfg.wells_per_bucket).astype(str).tolist())
    picks.extend(m.iloc[(m["gain"].abs()).argsort()]["well"].head(cfg.wells_per_bucket).astype(str).tolist())
    picks.extend(m.sort_values("gain", ascending=True)["well"].head(cfg.wells_per_bucket).astype(str).tolist())
    return list(dict.fromkeys(picks))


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


def predict_well(path: Path, models: dict[str, object], cfg: Config) -> pd.DataFrame | None:
    h = pd.read_csv(path).sort_values("MD").reset_index(drop=True)
    required = {"MD", "X", "Y", "Z", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        return None
    x = h["X"].to_numpy(float)
    y = h["Y"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    if visible.sum() < 8:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    if cfg.mode == "anchor_relative":
        query = np.c_[x - float(x[anchor_idx]), y - float(y[anchor_idx])]
        a0 = float(tvt_input[anchor_idx] + z[anchor_idx])
    else:
        query = np.c_[x, y]
        a0 = 0.0
    preds = predict_models(models, query)
    if cfg.model_name not in preds:
        name = sorted(preds)[0]
    else:
        name = cfg.model_name
    ahat = preds[name] + a0
    direct = ahat - z
    offset = float(np.nanmedian((tvt_input[visible] + z[visible]) - ahat[visible]))
    reanchored = direct + offset
    hold = np.full(len(h), float(tvt_input[anchor_idx]), dtype=float)
    out = h[["MD", "X", "Y", "Z"]].copy()
    out["well"] = path.name.split("__", 1)[0]
    out["TVT_true"] = tvt
    out["TVT_input"] = tvt_input
    out["TVT_hold"] = hold
    out["TVT_pred_direct"] = direct
    out["TVT_pred_reanchored"] = reanchored
    out["visible"] = visible
    out["eval_mask"] = ~visible & np.isfinite(tvt)
    out["model_name"] = name
    return out


def plot_prediction(df: pd.DataFrame, out_dir: Path) -> dict:
    well = str(df["well"].iloc[0])
    eval_mask = df["eval_mask"].to_numpy(bool)
    r_hold = rmse(df.loc[eval_mask, "TVT_hold"].to_numpy() - df.loc[eval_mask, "TVT_true"].to_numpy())
    r_direct = rmse(df.loc[eval_mask, "TVT_pred_direct"].to_numpy() - df.loc[eval_mask, "TVT_true"].to_numpy())
    r_reanch = rmse(df.loc[eval_mask, "TVT_pred_reanchored"].to_numpy() - df.loc[eval_mask, "TVT_true"].to_numpy())
    gain = r_hold - r_direct

    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2, 1.0]})
    md = df["MD"].to_numpy(float)
    axes[0].plot(md, df["TVT_true"], color="black", linewidth=1.6, label="TVT vrai")
    axes[0].plot(md, df["TVT_hold"], color="#777777", linestyle="--", linewidth=1.2, label=f"hold RMSE={r_hold:.2f}")
    axes[0].plot(md, df["TVT_pred_direct"], color="#1f77b4", linewidth=1.4, label=f"surface direct RMSE={r_direct:.2f}")
    axes[0].plot(md, df["TVT_pred_reanchored"], color="#ff7f0e", linewidth=1.1, alpha=0.8, label=f"reanchored RMSE={r_reanch:.2f}")
    vis = df["visible"].to_numpy(bool)
    axes[0].scatter(md[vis], df.loc[vis, "TVT_input"], s=8, color="#d62728", label="TVT_input visible")
    axes[0].set_ylabel("TVT")
    axes[0].set_title(f"{well} - TVT+Z surface learner ({df['model_name'].iloc[0]}), gain direct={gain:.2f}")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(md, df["TVT_pred_direct"] - df["TVT_true"], color="#1f77b4", label="direct - true")
    axes[1].plot(md, df["TVT_hold"] - df["TVT_true"], color="#777777", linestyle="--", label="hold - true")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Erreur")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.25)

    z = df["Z"].to_numpy(float)
    a_true = df["TVT_true"].to_numpy(float) + z
    a_pred = df["TVT_pred_direct"].to_numpy(float) + z
    anchor_idx = int(np.flatnonzero(vis)[-1])
    axes[2].plot(md, a_true - a_true[anchor_idx], color="black", linewidth=1.3, label="(TVT+Z) relatif vrai")
    axes[2].plot(md, a_pred - a_pred[anchor_idx], color="#1f77b4", linewidth=1.3, label="surface relative prédite")
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_ylabel("A relatif")
    axes[2].set_xlabel("MD")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    path = out_dir / f"{well}_tvt_plus_z_surface_prediction.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return {"well": well, "rmse_hold": r_hold, "rmse_direct": r_direct, "rmse_reanchored": r_reanch, "gain_direct": gain, "path": str(path)}


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    metrics = pd.read_csv(cfg.metrics_csv)
    examples = pick_examples(metrics, cfg)
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.folds, cfg.seed)
    lcfg = learner_cfg(cfg)
    rows = []
    pred_rows = []
    for fold in sorted({folds[w] for w in examples if w in folds}):
        train_paths = [by_well[w] for w in wells if folds[w] != fold]
        train_pts = load_train_points(train_paths, lcfg)
        models = fit_models(train_pts, lcfg, fold)
        for w in examples:
            if folds.get(w) != fold:
                continue
            pred = predict_well(by_well[w], models, cfg)
            if pred is None:
                continue
            pred_rows.append(pred)
            rows.append(plot_prediction(pred, out_dir))
    if pred_rows:
        pd.concat(pred_rows, ignore_index=True).to_csv(out_dir / "example_predictions.csv", index=False)
    summary = pd.DataFrame(rows).sort_values("gain_direct", ascending=False)
    summary.to_csv(out_dir / "example_summary.csv", index=False)
    lines = ["# TVT+Z Surface Learner Prediction Examples", "", summary.round(3).to_string(index=False)]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[A-learner-viz] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--metrics-csv", default=Config.metrics_csv)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--mode", choices=["absolute", "anchor_relative"], default=Config.mode)
    p.add_argument("--model-name", default=Config.model_name)
    p.add_argument("--folds", type=int, default=Config.folds)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--max-points-per-fold", type=int, default=Config.max_points_per_fold)
    p.add_argument("--n-components", type=int, default=Config.n_components)
    p.add_argument("--gammas", default=Config.gammas)
    p.add_argument("--ridge-alpha", type=float, default=Config.ridge_alpha)
    p.add_argument("--poly-degree", type=int, default=Config.poly_degree)
    p.add_argument("--wells-per-bucket", type=int, default=Config.wells_per_bucket)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
