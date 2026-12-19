#!/usr/bin/env python3
"""Analyze exported top-K candidate features with PCA and simple classifiers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {
        "well_id",
        "row",
        "md",
        "candidate_idx",
        "candidate_tvt_ft",
        "candidate_error_ft",
        "abs_error_ft",
        "is_oracle",
        "hit_radius",
        "label",
    }
    return [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]


def plot_embedding(df: pd.DataFrame, out_path: Path, x_col: str, y_col: str, color_col: str, continuous: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    if continuous:
        vals = df[color_col].to_numpy(float)
        vmax = float(np.nanpercentile(vals, 95)) if np.isfinite(vals).any() else 1.0
        sc = ax.scatter(df[x_col], df[y_col], c=vals, s=5, alpha=0.55, cmap="viridis", vmin=0, vmax=vmax)
        fig.colorbar(sc, ax=ax, label=color_col)
    else:
        good = df[color_col].to_numpy(int) > 0
        ax.scatter(df.loc[~good, x_col], df.loc[~good, y_col], s=5, alpha=0.25, color="#64748b", label="bad")
        ax.scatter(df.loc[good, x_col], df.loc[good, y_col], s=5, alpha=0.55, color="#dc2626", label="hit")
        ax.legend(loc="best")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.grid(alpha=0.2)
    ax.set_title(out_path.stem)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_feature_histograms(df: pd.DataFrame, out_dir: Path, label_col: str) -> None:
    cols = [
        "rank",
        "prob",
        "logit_gap_top1",
        "abs_dist_to_sharp_ft",
        "abs_dist_to_anchor_line_ft",
        "entropy",
        "margin",
        "slope_top1_disagreement",
    ]
    cols = [c for c in cols if c in df.columns]
    fig, axes = plt.subplots(len(cols), 1, figsize=(9, 2.5 * len(cols)), constrained_layout=True)
    if len(cols) == 1:
        axes = [axes]
    good = df[label_col].to_numpy(int) > 0
    for ax, col in zip(axes, cols):
        vals = df[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
        if len(vals) == 0:
            continue
        lo, hi = np.nanpercentile(vals, [1, 99])
        bins = np.linspace(lo, hi, 50) if np.isfinite(lo) and np.isfinite(hi) and hi > lo else 30
        ax.hist(df.loc[~good, col], bins=bins, alpha=0.5, density=True, label="bad", color="#64748b")
        ax.hist(df.loc[good, col], bins=bins, alpha=0.5, density=True, label="hit", color="#dc2626")
        ax.set_title(col)
        ax.legend(loc="best")
    fig.savefig(out_dir / "feature_histograms_hit_vs_bad.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--label-radius-ft", type=float, default=5.0)
    ap.add_argument("--max-points", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    df = pd.read_csv(args.features_csv)
    df["label"] = (df["abs_error_ft"].to_numpy(float) <= float(args.label_radius_ft)).astype(int)
    cols = feature_columns(df)
    X = df[cols].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    y = df["label"].to_numpy(int)
    groups = df["well_id"].astype(str).to_numpy()

    summary: dict[str, object] = {
        "features_csv": str(args.features_csv),
        "n_candidates": int(len(df)),
        "n_wells": int(df["well_id"].nunique()),
        "label_radius_ft": float(args.label_radius_ft),
        "positive_rate": float(np.mean(y)),
        "feature_count": int(len(cols)),
        "features": cols,
    }

    if len(np.unique(y)) >= 2 and len(np.unique(groups)) >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=int(args.seed))
        train_idx, test_idx = next(splitter.split(X, y, groups))
        clf = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs"),
        )
        clf.fit(X[train_idx], y[train_idx])
        pred = clf.predict_proba(X[test_idx])[:, 1]
        summary["group_holdout_auc"] = float(roc_auc_score(y[test_idx], pred))
        summary["group_holdout_ap"] = float(average_precision_score(y[test_idx], pred))
        lr = clf.named_steps["logisticregression"]
        coefs = lr.coef_[0]
        order = np.argsort(-np.abs(coefs))[:25]
        pd.DataFrame({"feature": np.array(cols)[order], "coef": coefs[order]}).to_csv(
            args.out_dir / "logistic_top_coefficients.csv", index=False
        )

    rng = np.random.default_rng(int(args.seed))
    if len(df) > int(args.max_points):
        parts = []
        per = max(1, int(args.max_points) // 2)
        for value in (0, 1):
            g = df[df["label"] == value]
            n = min(len(g), per)
            parts.append(g.iloc[rng.choice(len(g), size=n, replace=False)])
        emb_df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=int(args.seed)).reset_index(drop=True)
    else:
        emb_df = df.copy()
    Xe = emb_df[cols].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    Xe = SimpleImputer(strategy="median").fit_transform(Xe)
    Xe = StandardScaler().fit_transform(Xe)
    pca = PCA(n_components=2, random_state=int(args.seed))
    xy = pca.fit_transform(Xe)
    emb_df["pca1"] = xy[:, 0]
    emb_df["pca2"] = xy[:, 1]
    emb_df.to_csv(args.out_dir / "embedding_points.csv", index=False)
    summary["pca_explained_variance"] = [float(v) for v in pca.explained_variance_ratio_]
    plot_embedding(emb_df, args.out_dir / "pca_hit_radius.png", "pca1", "pca2", "label")
    plot_embedding(emb_df, args.out_dir / "pca_abs_error.png", "pca1", "pca2", "abs_error_ft", continuous=True)
    plot_embedding(emb_df, args.out_dir / "pca_rank.png", "pca1", "pca2", "rank", continuous=True)
    plot_feature_histograms(df, args.out_dir, "label")
    (args.out_dir / "separability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
