#!/usr/bin/env python3
"""Diagnose interpolation errors for the anchor-relative TVT+Z learner.

Focus: is the error caused by interpolation support mismatch in relative
coordinates (X-X_anchor, Y-Y_anchor), rather than target amplitude alone?
"""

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
from scipy.spatial import cKDTree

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
    out_dir: str = "outputs/tvt_plus_z_interpolation_error_diagnosis_codex"
    model_name: str = "rbf_g0.03"
    folds: int = 5
    row_stride: int = 64
    max_points_per_fold: int = 10000
    n_components: int = 64
    gammas: str = "0.03"
    ridge_alpha: float = 10.0
    poly_degree: int = 2
    k_neighbors: int = 32
    seed: int = 0
    example_wells: str = "86454a6f,1b1eba53,35b30c7f,2fd68f7b"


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
        mode="anchor_relative",
        seed=cfg.seed,
    )


def local_knn_predict(train_pts: pd.DataFrame, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_xy = train_pts[["U", "V"]].to_numpy(float)
    train_y = train_pts["target"].to_numpy(float)
    tree = cKDTree(train_xy)
    dist, idx = tree.query(query, k=min(int(k), len(train_xy)), workers=-1)
    if dist.ndim == 1:
        dist = dist[:, None]
        idx = idx[:, None]
    weights = 1.0 / np.maximum(dist, 1.0)
    weights = weights / weights.sum(axis=1, keepdims=True)
    pred = np.sum(weights * train_y[idx], axis=1)
    local_std = np.sqrt(np.sum(weights * (train_y[idx] - pred[:, None]) ** 2, axis=1))
    return pred, dist[:, 0], local_std


def diagnose_well(path: Path, train_pts: pd.DataFrame, models: dict[str, object], cfg: Config) -> tuple[pd.DataFrame, dict] | tuple[None, None]:
    h = pd.read_csv(path).sort_values("MD").reset_index(drop=True)
    required = {"MD", "X", "Y", "Z", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        return None, None
    md = h["MD"].to_numpy(float)
    x = h["X"].to_numpy(float)
    y = h["Y"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    if visible.sum() < 8:
        return None, None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    a0 = float(tvt_input[anchor_idx] + z[anchor_idx])
    query = np.c_[x - float(x[anchor_idx]), y - float(y[anchor_idx])]
    rbf = predict_models(models, query)[cfg.model_name] + a0
    knn_rel, nn_dist, local_std = local_knn_predict(train_pts, query, cfg.k_neighbors)
    knn = knn_rel + a0
    eval_mask = (~visible) & np.isfinite(tvt) & np.isfinite(z)
    out = pd.DataFrame(
        {
            "well": path.name.split("__", 1)[0],
            "row_id": np.arange(len(h)),
            "MD": md,
            "dist_from_anchor": md - float(md[anchor_idx]),
            "U": query[:, 0],
            "V": query[:, 1],
            "R": np.sqrt(np.sum(query * query, axis=1)),
            "Z": z,
            "TVT_true": tvt,
            "TVT_input": tvt_input,
            "Arel_true": tvt + z - a0,
            "Arel_rbf": rbf - a0,
            "Arel_knn": knn - a0,
            "TVT_rbf": rbf - z,
            "TVT_knn": knn - z,
            "nn_dist": nn_dist,
            "knn_local_std": local_std,
            "visible": visible,
            "eval_mask": eval_mask,
        }
    )
    e_rbf = out.loc[eval_mask, "TVT_rbf"].to_numpy() - out.loc[eval_mask, "TVT_true"].to_numpy()
    e_knn = out.loc[eval_mask, "TVT_knn"].to_numpy() - out.loc[eval_mask, "TVT_true"].to_numpy()
    diag = {
        "well": path.name.split("__", 1)[0],
        "n_eval": int(eval_mask.sum()),
        "rmse_rbf": rmse(e_rbf),
        "rmse_knn": rmse(e_knn),
        "mean_nn_dist": float(out.loc[eval_mask, "nn_dist"].mean()),
        "p95_nn_dist": float(out.loc[eval_mask, "nn_dist"].quantile(0.95)),
        "mean_local_std": float(out.loc[eval_mask, "knn_local_std"].mean()),
        "p95_local_std": float(out.loc[eval_mask, "knn_local_std"].quantile(0.95)),
        "mean_r": float(out.loc[eval_mask, "R"].mean()),
        "max_r": float(out.loc[eval_mask, "R"].max()),
        "corr_abs_err_nn_dist": float(np.corrcoef(np.abs(e_rbf), out.loc[eval_mask, "nn_dist"].to_numpy())[0, 1])
        if len(e_rbf) > 3 and np.std(out.loc[eval_mask, "nn_dist"]) > 1e-9
        else float("nan"),
        "corr_abs_err_local_std": float(np.corrcoef(np.abs(e_rbf), out.loc[eval_mask, "knn_local_std"].to_numpy())[0, 1])
        if len(e_rbf) > 3 and np.std(out.loc[eval_mask, "knn_local_std"]) > 1e-9
        else float("nan"),
    }
    return out, diag


def plot_well(df: pd.DataFrame, train_pts: pd.DataFrame, out_dir: Path) -> None:
    well = str(df["well"].iloc[0])
    eval_mask = df["eval_mask"].to_numpy(bool)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    ax = axes[0, 0]
    sample = train_pts.sample(n=min(5000, len(train_pts)), random_state=0)
    ax.scatter(sample["U"], sample["V"], c=sample["target"], s=3, alpha=0.18, cmap="viridis", label="train A_rel")
    sc = ax.scatter(df.loc[eval_mask, "U"], df.loc[eval_mask, "V"], c=df.loc[eval_mask, "nn_dist"], s=8, cmap="magma", label="target eval")
    ax.scatter(df.loc[df["visible"], "U"], df.loc[df["visible"], "V"], s=10, color="cyan", label="visible")
    ax.set_title(f"{well}: support in relative XY")
    ax.set_xlabel("X - X_anchor")
    ax.set_ylabel("Y - Y_anchor")
    ax.legend(loc="best", fontsize=8)
    fig.colorbar(sc, ax=ax, label="nearest train distance")

    ax = axes[0, 1]
    md = df["MD"].to_numpy(float)
    ax.plot(md, df["TVT_true"], color="black", label="TVT true")
    ax.plot(md, df["TVT_rbf"], color="#1f77b4", label="RBF surface")
    ax.plot(md, df["TVT_knn"], color="#2ca02c", alpha=0.85, label="local kNN surface")
    ax.scatter(df.loc[df["visible"], "MD"], df.loc[df["visible"], "TVT_input"], s=8, color="red", label="TVT_input")
    ax.set_title("TVT prediction")
    ax.set_xlabel("MD")
    ax.set_ylabel("TVT")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    err = df["TVT_rbf"] - df["TVT_true"]
    ax.scatter(df["nn_dist"], err, c=df["dist_from_anchor"], s=7, cmap="plasma", alpha=0.75)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("RBF error vs nearest support distance")
    ax.set_xlabel("nearest train distance in relative XY")
    ax.set_ylabel("TVT_rbf - TVT_true")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.plot(md, df["Arel_true"], color="black", label="true A_rel")
    ax.plot(md, df["Arel_rbf"], color="#1f77b4", label="RBF A_rel")
    ax.plot(md, df["Arel_knn"], color="#2ca02c", alpha=0.85, label="kNN A_rel")
    ax2 = ax.twinx()
    ax2.plot(md, df["nn_dist"], color="#d62728", alpha=0.35, label="nn_dist")
    ax.set_title("Learned surface target and support distance")
    ax.set_xlabel("MD")
    ax.set_ylabel("A_rel")
    ax2.set_ylabel("nearest distance")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / f"{well}_interpolation_error_diagnosis.png", dpi=170)
    plt.close(fig)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.folds, cfg.seed)
    examples = [w.strip() for w in cfg.example_wells.split(",") if w.strip()]
    lcfg = learner_cfg(cfg)
    all_rows = []
    summary = []
    for fold in sorted({folds[w] for w in examples if w in folds}):
        train_paths = [by_well[w] for w in wells if folds[w] != fold]
        train_pts = load_train_points(train_paths, lcfg)
        models = fit_models(train_pts, lcfg, fold)
        for w in examples:
            if folds.get(w) != fold:
                continue
            df, diag = diagnose_well(by_well[w], train_pts, models, cfg)
            if df is None:
                continue
            plot_well(df, train_pts, out_dir)
            all_rows.append(df)
            summary.append(diag)
    if all_rows:
        pd.concat(all_rows, ignore_index=True).to_csv(out_dir / "interpolation_rows.csv", index=False)
    s = pd.DataFrame(summary).sort_values("rmse_rbf", ascending=False)
    s.to_csv(out_dir / "interpolation_summary.csv", index=False)
    lines = ["# TVT+Z Interpolation Error Diagnosis", "", s.round(3).to_string(index=False)]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[interp-diagnosis] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--model-name", default=Config.model_name)
    p.add_argument("--folds", type=int, default=Config.folds)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--max-points-per-fold", type=int, default=Config.max_points_per_fold)
    p.add_argument("--n-components", type=int, default=Config.n_components)
    p.add_argument("--gammas", default=Config.gammas)
    p.add_argument("--ridge-alpha", type=float, default=Config.ridge_alpha)
    p.add_argument("--poly-degree", type=int, default=Config.poly_degree)
    p.add_argument("--k-neighbors", type=int, default=Config.k_neighbors)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--example-wells", default=Config.example_wells)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
