#!/usr/bin/env python3
"""Analyze separability of top-K TVT candidates from anisotropic U-Net logits.

The U-Net often places the true TVT among its top candidates but not at rank 1.
This script builds per-candidate features that a sequential/ranking head could
use, then projects them with PCA/UMAP/t-SNE and fits simple classifiers to test
whether "good" candidates are geometrically separable from bad ones.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from run_anisotropic_unet_alignment import AnisotropicUNetAligner  # noqa: E402
from run_real_anisotropic_unet_training import RealNPZAlignmentDataset, load_index, split_fold  # noqa: E402


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64)
    z -= np.max(z, axis=1, keepdims=True)
    p = np.exp(z)
    p /= np.sum(p, axis=1, keepdims=True)
    return p.astype(np.float32)


def robust_z_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-8 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return ((x - med) / scale).astype(np.float32)


def rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    win = max(3, int(win) | 1)
    if len(x) < win:
        return np.full(len(x), float(np.nanmean(x)), dtype=np.float32)
    pad = win // 2
    y = np.pad(x.astype(float), (pad, pad), mode="edge")
    k = np.ones(win, dtype=float) / float(win)
    return np.convolve(y, k, mode="valid")[: len(x)].astype(np.float32)


def linear_anchor_reference(md: np.ndarray, target_ft: np.ndarray, visible: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return anchor interpolation plus distance to previous/next visible anchors."""
    md = np.asarray(md, dtype=float)
    target_ft = np.asarray(target_ft, dtype=float)
    visible = np.asarray(visible, dtype=bool) & np.isfinite(target_ft) & np.isfinite(md)
    n = len(md)
    if int(visible.sum()) < 2:
        ref = np.full(n, np.nanmedian(target_ft), dtype=np.float32)
        inf = np.full(n, np.nan, dtype=np.float32)
        return ref, inf, inf, np.zeros(n, dtype=np.float32)

    v_idx = np.flatnonzero(visible)
    v_md = md[v_idx]
    v_tvt = target_ft[v_idx]
    order = np.argsort(v_md)
    v_md = v_md[order]
    v_tvt = v_tvt[order]
    ref = np.interp(md, v_md, v_tvt, left=v_tvt[0], right=v_tvt[-1]).astype(np.float32)

    prev_pos = np.searchsorted(v_md, md, side="right") - 1
    next_pos = np.searchsorted(v_md, md, side="left")
    prev_pos = np.clip(prev_pos, 0, len(v_md) - 1)
    next_pos = np.clip(next_pos, 0, len(v_md) - 1)
    prev_dist = (md - v_md[prev_pos]).astype(np.float32)
    next_dist = (v_md[next_pos] - md).astype(np.float32)
    prev_dist[prev_dist < 0] = np.nan
    next_dist[next_dist < 0] = np.nan

    # Anchor trend is local slope of the visible interpolation.
    dmd = np.gradient(md)
    dmd[np.abs(dmd) < 1e-6] = np.nan
    ref_slope = (np.gradient(ref) / dmd).astype(np.float32)
    ref_slope = np.nan_to_num(ref_slope, nan=0.0, posinf=0.0, neginf=0.0)
    return ref, prev_dist, next_dist, ref_slope


def build_candidate_rows(
    logits: np.ndarray,
    md: np.ndarray,
    tvt_grid: np.ndarray,
    target_ft: np.ndarray,
    visible: np.ndarray,
    loss_mask: np.ndarray,
    well_id: str,
    top_k: int,
    hit_radius_ft: float,
    sample_rows: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    h, w = logits.shape
    probs = softmax_np(logits)
    top_k = min(int(top_k), w)
    top_idx = np.argpartition(-probs, kth=top_k - 1, axis=1)[:, :top_k]
    top_prob_unsorted = np.take_along_axis(probs, top_idx, axis=1)
    order = np.argsort(-top_prob_unsorted, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1)
    top_prob = np.take_along_axis(probs, top_idx, axis=1)
    top_logits = np.take_along_axis(logits, top_idx, axis=1)
    top_ft = tvt_grid[top_idx]

    grid = np.arange(w, dtype=float)
    expect_idx = (probs * grid[None, :]).sum(axis=1)
    sharp_probs = softmax_np(logits / 0.5)
    sharp_idx = (sharp_probs * grid[None, :]).sum(axis=1)
    expect_ft = np.interp(expect_idx, grid, tvt_grid)
    sharp_ft = np.interp(sharp_idx, grid, tvt_grid)
    sharp_smooth_ft = rolling_mean(sharp_ft.astype(np.float32), 21)

    top2 = np.partition(probs, -2, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1) / np.log(float(w))
    ref_ft, prev_anchor_md, next_anchor_md, ref_slope = linear_anchor_reference(md, target_ft, visible)

    hidden = (~visible) & loss_mask & np.isfinite(target_ft)
    hidden_rows = np.flatnonzero(hidden)
    if len(hidden_rows) == 0:
        return pd.DataFrame()
    if sample_rows > 0 and len(hidden_rows) > sample_rows:
        hidden_rows = np.sort(rng.choice(hidden_rows, size=int(sample_rows), replace=False))

    rows = []
    bin_width = float(np.nanmedian(np.diff(tvt_grid))) if len(tvt_grid) > 1 else 1.0
    for i in hidden_rows:
        cand_ft = top_ft[i].astype(float)
        err = np.abs(cand_ft - float(target_ft[i]))
        oracle_pos = int(np.argmin(err))
        prev_i = max(0, i - 1)
        next_i = min(h - 1, i + 1)
        dmd_prev = max(float(md[i] - md[prev_i]), 1e-6)
        dmd_next = max(float(md[next_i] - md[i]), 1e-6)
        left_top1_ft = float(top_ft[prev_i, 0])
        right_top1_ft = float(top_ft[next_i, 0])
        for rank in range(top_k):
            ft = float(cand_ft[rank])
            slope_from_prev_top1 = (ft - left_top1_ft) / dmd_prev
            slope_to_next_top1 = (right_top1_ft - ft) / dmd_next
            rows.append(
                {
                    "well_id": well_id,
                    "row": int(i),
                    "md": float(md[i]),
                    "rank": rank + 1,
                    "rank_norm": float(rank) / max(top_k - 1, 1),
                    "candidate_idx": int(top_idx[i, rank]),
                    "candidate_tvt_ft": ft,
                    "candidate_tvt_norm": float(top_idx[i, rank]) / max(w - 1, 1),
                    "candidate_error_ft": float(cand_ft[rank] - float(target_ft[i])),
                    "abs_error_ft": float(err[rank]),
                    "is_oracle": int(rank == oracle_pos),
                    "hit_radius": int(err[rank] <= hit_radius_ft),
                    "prob": float(top_prob[i, rank]),
                    "log_prob": float(np.log(max(top_prob[i, rank], 1e-12))),
                    "logit": float(top_logits[i, rank]),
                    "logit_gap_top1": float(top_logits[i, rank] - top_logits[i, 0]),
                    "prob_gap_top1": float(top_prob[i, 0] - top_prob[i, rank]),
                    "entropy": float(entropy[i]),
                    "margin": float(margin[i]),
                    "dist_to_expect_ft": float(ft - expect_ft[i]),
                    "abs_dist_to_expect_ft": float(abs(ft - expect_ft[i])),
                    "dist_to_sharp_ft": float(ft - sharp_ft[i]),
                    "abs_dist_to_sharp_ft": float(abs(ft - sharp_ft[i])),
                    "dist_to_sharp_smooth_ft": float(ft - sharp_smooth_ft[i]),
                    "abs_dist_to_sharp_smooth_ft": float(abs(ft - sharp_smooth_ft[i])),
                    "dist_to_anchor_line_ft": float(ft - ref_ft[i]),
                    "abs_dist_to_anchor_line_ft": float(abs(ft - ref_ft[i])),
                    "prev_anchor_md_dist": float(prev_anchor_md[i]),
                    "next_anchor_md_dist": float(next_anchor_md[i]),
                    "min_anchor_md_dist": float(np.nanmin([prev_anchor_md[i], next_anchor_md[i]])),
                    "ref_slope": float(ref_slope[i]),
                    "slope_from_prev_top1": float(slope_from_prev_top1),
                    "slope_to_next_top1": float(slope_to_next_top1),
                    "slope_top1_disagreement": float(abs(slope_to_next_top1 - slope_from_prev_top1)),
                    "bin_width_ft": bin_width,
                }
            )
    return pd.DataFrame(rows)


@torch.no_grad()
def extract_candidates(model, loader, device: torch.device, args: argparse.Namespace) -> pd.DataFrame:
    model.eval()
    rng = np.random.default_rng(int(args.seed))
    frames: list[pd.DataFrame] = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        logits = model(x).detach().cpu().numpy()
        md = batch["md"].numpy()
        tvt_grid = batch["tvt_grid"].numpy()
        target_ft = batch["target_tvt_ft"].numpy()
        visible = batch["visible_mask"].numpy() > 0.5
        loss_mask = batch["loss_mask"].numpy() > 0.5
        for b in range(int(x.shape[0])):
            df = build_candidate_rows(
                logits=logits[b].astype(np.float32),
                md=md[b].astype(float),
                tvt_grid=tvt_grid[b].astype(float),
                target_ft=target_ft[b].astype(float),
                visible=visible[b],
                loss_mask=loss_mask[b],
                well_id=str(batch["well_id"][b]),
                top_k=int(args.top_k),
                hit_radius_ft=float(args.hit_radius_ft),
                sample_rows=int(args.sample_rows_per_well),
                rng=rng,
            )
            if len(df):
                frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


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
    }
    return [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]


def stratified_sample(df: pd.DataFrame, label_col: str, max_points: int, seed: int) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df.copy()
    rng = np.random.default_rng(seed)
    out = []
    per_class = max(1, max_points // max(2, df[label_col].nunique()))
    for _, g in df.groupby(label_col):
        n = min(len(g), per_class)
        out.append(g.iloc[rng.choice(len(g), size=n, replace=False)])
    sampled = pd.concat(out, ignore_index=True)
    if len(sampled) < max_points:
        remaining = df.drop(index=sampled.index, errors="ignore")
        if len(remaining):
            n = min(len(remaining), max_points - len(sampled))
            sampled = pd.concat([sampled, remaining.sample(n=n, random_state=seed)], ignore_index=True)
    return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def run_embeddings(df: pd.DataFrame, out_dir: Path, args: argparse.Namespace) -> dict:
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    cols = feature_columns(df)
    X = df[cols].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    y = df["hit_radius"].to_numpy(int)
    groups = df["well_id"].astype(str).to_numpy()

    summary: dict[str, float | int | str | list] = {
        "n_candidates": int(len(df)),
        "n_wells": int(df["well_id"].nunique()),
        "top_k": int(args.top_k),
        "hit_radius_ft": float(args.hit_radius_ft),
        "positive_rate": float(np.mean(y)) if len(y) else float("nan"),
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
        score = clf.predict_proba(X[test_idx])[:, 1]
        summary["group_holdout_auc"] = float(roc_auc_score(y[test_idx], score))
        summary["group_holdout_ap"] = float(average_precision_score(y[test_idx], score))

        lr = clf.named_steps["logisticregression"]
        coefs = lr.coef_[0]
        order = np.argsort(-np.abs(coefs))[:20]
        pd.DataFrame({"feature": np.array(cols)[order], "coef": coefs[order]}).to_csv(out_dir / "logistic_top_coefficients.csv", index=False)

    emb_df = stratified_sample(df, "hit_radius", int(args.max_embed_points), int(args.seed))
    Xs = emb_df[cols].replace([np.inf, -np.inf], np.nan).to_numpy(float)
    Xs = SimpleImputer(strategy="median").fit_transform(Xs)
    Xs = StandardScaler().fit_transform(Xs)
    pca = PCA(n_components=2, random_state=int(args.seed))
    xy = pca.fit_transform(Xs)
    emb_df = emb_df.copy()
    emb_df["pca1"] = xy[:, 0]
    emb_df["pca2"] = xy[:, 1]
    summary["pca_explained_variance"] = [float(v) for v in pca.explained_variance_ratio_]
    emb_df.to_csv(out_dir / "embedding_points.csv", index=False)
    plot_embedding(emb_df, out_dir / "pca_hit_radius.png", "pca1", "pca2", color_col="hit_radius")
    plot_embedding(emb_df, out_dir / "pca_abs_error.png", "pca1", "pca2", color_col="abs_error_ft", continuous=True)
    plot_embedding(emb_df, out_dir / "pca_rank.png", "pca1", "pca2", color_col="rank", continuous=True)

    if bool(args.umap):
        try:
            import umap  # type: ignore

            reducer = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.08, metric="euclidean", random_state=int(args.seed))
            uv = reducer.fit_transform(Xs)
            emb_df["umap1"] = uv[:, 0]
            emb_df["umap2"] = uv[:, 1]
            plot_embedding(emb_df, out_dir / "umap_hit_radius.png", "umap1", "umap2", color_col="hit_radius")
            plot_embedding(emb_df, out_dir / "umap_abs_error.png", "umap1", "umap2", color_col="abs_error_ft", continuous=True)
            summary["umap_status"] = "ok"
        except Exception as exc:
            summary["umap_status"] = repr(exc)

    return summary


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


def plot_feature_histograms(df: pd.DataFrame, out_dir: Path) -> None:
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
    good = df["hit_radius"].to_numpy(int) > 0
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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-wells", type=int, default=40)
    ap.add_argument("--n-md", type=int, default=512)
    ap.add_argument("--n-tvt", type=int, default=512)
    ap.add_argument("--tvt-margin", type=float, default=128.0)
    ap.add_argument("--base", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--hit-radius-ft", type=float, default=5.0)
    ap.add_argument("--sample-rows-per-well", type=int, default=256)
    ap.add_argument("--max-embed-points", type=int, default=50000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--umap", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)

    paths = load_index(args.npz_root, "train")
    _, val_paths = split_fold(paths, int(args.fold), int(args.n_folds))
    if int(args.max_wells) > 0:
        val_paths = val_paths[: int(args.max_wells)]
    ds = RealNPZAlignmentDataset(
        val_paths,
        int(args.n_md),
        int(args.n_tvt),
        float(args.tvt_margin),
        min_visible=64,
        min_eval=64,
        return_meta=True,
    )
    loader = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=(device.type == "cuda"),
        persistent_workers=int(args.num_workers) > 0,
    )
    in_ch = int(ds[0]["x"].shape[0])
    base = int(args.base if args.base is not None else run_cfg["base"])
    model = AnisotropicUNetAligner(in_ch=in_ch, base=base, dropout=0.0).to(device)
    model.load_state_dict(torch.load(args.run_dir / "best_model.pt", map_location=device))

    df = extract_candidates(model, loader, device, args)
    # CSV is intentionally used here because the RunPod image does not always
    # include optional parquet engines.  The sample size is bounded by the CLI.
    df.to_csv(args.out_dir / "topk_candidate_features.csv", index=False)
    plot_feature_histograms(df, args.out_dir)
    summary = run_embeddings(df, args.out_dir, args)
    summary.update(
        {
            "run_dir": str(args.run_dir),
            "npz_root": str(args.npz_root),
            "fold": int(args.fold),
            "max_wells": int(args.max_wells),
        }
    )
    (args.out_dir / "separability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
