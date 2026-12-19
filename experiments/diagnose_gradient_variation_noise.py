#!/usr/bin/env python3
"""Diagnose prediction instability as a function of local TVT gradient variation.

The target failure mode is not only high slope or high curvature.  In several
ROGII wells, argmax becomes noisy whenever the local TVT gradient is not
stationary.  This script computes a continuous local slope-variation score and
measures how it relates to argmax error, probability entropy, top1/top2 margin,
and path jumps.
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


def finite_rmse(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(x * x)))


def finite_mae(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(np.mean(np.abs(x)))


def robust_scale(x: np.ndarray, eps: float = 1e-9) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 1.0
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < eps:
        scale = np.std(x)
    if not np.isfinite(scale) or scale < eps:
        scale = 1.0
    return float(scale)


def rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    win = max(3, int(win) | 1)
    if len(x) < win:
        return np.full_like(x, np.nanmean(x), dtype=float)
    pad = win // 2
    y = np.pad(x, (pad, pad), mode="edge")
    k = np.ones(win, dtype=float) / float(win)
    return np.convolve(y, k, mode="valid")[: len(x)]


def rolling_std(x: np.ndarray, win: int) -> np.ndarray:
    mu = rolling_mean(x, win)
    return np.sqrt(np.maximum(rolling_mean((np.asarray(x, dtype=float) - mu) ** 2, win), 0.0))


def gradients(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(y) < 3 or np.nanmax(x) <= np.nanmin(x):
        z = np.zeros_like(y, dtype=float)
        return z, z
    if np.any(~np.isfinite(x)) or np.any(np.diff(x) <= 0):
        x = np.arange(len(y), dtype=float)
    slope = np.gradient(y, x)
    curvature = np.gradient(slope, x)
    return slope, curvature


def slope_variation_score(target_ft: np.ndarray, md: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    slope, curvature = gradients(target_ft, md)
    local_slope_std = rolling_std(slope, window)
    smooth_slope = rolling_mean(slope, window)
    _, smooth_curvature = gradients(smooth_slope, md)
    slope_scale = robust_scale(slope)
    curv_scale = robust_scale(smooth_curvature)
    score = (local_slope_std / slope_scale) + (np.abs(smooth_curvature) / curv_scale)
    return score.astype(float), slope.astype(float), smooth_curvature.astype(float)


@torch.no_grad()
def collect_points(model, loader, device: torch.device, temperature: float, variation_window: int) -> tuple[pd.DataFrame, list[dict]]:
    point_rows: list[dict] = []
    payloads: list[dict] = []
    model.eval()
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        logits = model(x)
        probs_t = torch.softmax(logits, dim=-1)
        sharp_probs_t = torch.softmax(logits / float(temperature), dim=-1)
        grid_idx_t = torch.arange(logits.shape[-1], device=device, dtype=torch.float32)
        exp_idx_t = (probs_t * grid_idx_t[None, None, :]).sum(dim=-1)
        sharp_idx_t = (sharp_probs_t * grid_idx_t[None, None, :]).sum(dim=-1)
        pred_idx_t = logits.argmax(dim=-1)
        top2_t = torch.topk(probs_t, k=2, dim=-1).values
        entropy_t = -(probs_t * torch.log(torch.clamp(probs_t, min=1e-12))).sum(dim=-1) / np.log(logits.shape[-1])

        pred_idx = pred_idx_t.cpu().numpy()
        exp_idx = exp_idx_t.cpu().numpy()
        sharp_idx = sharp_idx_t.cpu().numpy()
        top2 = top2_t.cpu().numpy()
        entropy = entropy_t.cpu().numpy()
        target_ft = batch["target_tvt_ft"].numpy()
        tvt_grid = batch["tvt_grid"].numpy()
        visible = batch["visible_mask"].numpy() > 0.5
        md = batch["md"].numpy()

        for b in range(int(x.shape[0])):
            grid = tvt_grid[b].astype(float)
            hidden = (~visible[b]) & np.isfinite(target_ft[b])
            if int(hidden.sum()) < max(16, variation_window // 2):
                continue
            pred_ft = grid[np.clip(pred_idx[b], 0, len(grid) - 1)]
            exp_ft = np.interp(exp_idx[b], np.arange(len(grid), dtype=float), grid)
            sharp_ft = np.interp(sharp_idx[b], np.arange(len(grid), dtype=float), grid)
            margin = top2[b, :, 0] - top2[b, :, 1]
            argmax_jump_ft = np.r_[0.0, np.abs(np.diff(pred_ft))]
            variation, slope, smooth_curvature = slope_variation_score(target_ft[b], md[b], variation_window)
            hidden_var = variation[hidden]
            if np.isfinite(hidden_var).sum() < 8:
                continue
            lo, hi = np.nanpercentile(hidden_var, [1, 99])
            denom = max(hi - lo, 1e-9)
            variation_pct = np.clip((variation - lo) / denom, 0.0, 1.0)
            well_id = str(batch["well_id"][b])
            idxs = np.flatnonzero(hidden)
            for i in idxs:
                point_rows.append(
                    {
                        "well_id": well_id,
                        "i": int(i),
                        "md": float(md[b][i]),
                        "variation_score": float(variation[i]),
                        "variation_pct": float(variation_pct[i]),
                        "slope": float(slope[i]),
                        "smooth_curvature": float(smooth_curvature[i]),
                        "abs_argmax_err_ft": float(abs(pred_ft[i] - target_ft[b][i])),
                        "abs_expect_err_ft": float(abs(exp_ft[i] - target_ft[b][i])),
                        "abs_sharp_err_ft": float(abs(sharp_ft[i] - target_ft[b][i])),
                        "entropy": float(entropy[b][i]),
                        "margin": float(margin[i]),
                        "argmax_jump_ft": float(argmax_jump_ft[i]),
                    }
                )
            payloads.append(
                {
                    "well_id": well_id,
                    "md": md[b].astype(float),
                    "target_ft": target_ft[b].astype(float),
                    "pred_ft": pred_ft,
                    "exp_ft": exp_ft,
                    "sharp_ft": sharp_ft,
                    "hidden": hidden,
                    "variation_pct": variation_pct,
                    "slope": slope,
                    "smooth_curvature": smooth_curvature,
                    "entropy": entropy[b],
                    "margin": margin,
                    "argmax_jump_ft": argmax_jump_ft,
                    "abs_argmax_err_ft": np.abs(pred_ft - target_ft[b]),
                    "abs_sharp_err_ft": np.abs(sharp_ft - target_ft[b]),
                }
            )
    return pd.DataFrame(point_rows), payloads


def summarize(points: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    if len(points) == 0:
        return {"n_points": 0, "n_wells": 0}, pd.DataFrame(), pd.DataFrame()
    df = points.copy()
    df["variation_decile"] = np.minimum(9, np.floor(df["variation_pct"].to_numpy(float) * 10).astype(int))
    bin_rows = []
    for d, g in df.groupby("variation_decile"):
        bin_rows.append(
            {
                "variation_decile": int(d),
                "n": int(len(g)),
                "argmax_mae_ft": finite_mae(g["abs_argmax_err_ft"]),
                "sharp_mae_ft": finite_mae(g["abs_sharp_err_ft"]),
                "expect_mae_ft": finite_mae(g["abs_expect_err_ft"]),
                "argmax_jump_p95_ft": float(np.nanpercentile(g["argmax_jump_ft"], 95)),
                "entropy_mean": float(np.nanmean(g["entropy"])),
                "margin_mean": float(np.nanmean(g["margin"])),
            }
        )
    bins = pd.DataFrame(bin_rows).sort_values("variation_decile")
    well_rows = []
    for wid, g in df.groupby("well_id"):
        corr = g[["variation_pct", "abs_argmax_err_ft", "abs_sharp_err_ft", "entropy", "margin", "argmax_jump_ft"]].corr(
            method="spearman"
        )
        low = g[g["variation_pct"] <= 0.3]
        high = g[g["variation_pct"] >= 0.7]
        well_rows.append(
            {
                "well_id": wid,
                "n": int(len(g)),
                "spearman_var_argmax_err": float(corr.loc["variation_pct", "abs_argmax_err_ft"]),
                "spearman_var_sharp_err": float(corr.loc["variation_pct", "abs_sharp_err_ft"]),
                "spearman_var_entropy": float(corr.loc["variation_pct", "entropy"]),
                "spearman_var_margin": float(corr.loc["variation_pct", "margin"]),
                "spearman_var_jump": float(corr.loc["variation_pct", "argmax_jump_ft"]),
                "low_var_argmax_mae_ft": finite_mae(low["abs_argmax_err_ft"]),
                "high_var_argmax_mae_ft": finite_mae(high["abs_argmax_err_ft"]),
                "high_minus_low_argmax_mae_ft": finite_mae(high["abs_argmax_err_ft"]) - finite_mae(low["abs_argmax_err_ft"]),
            }
        )
    wells = pd.DataFrame(well_rows).sort_values("high_minus_low_argmax_mae_ft", ascending=False)
    summary = {
        "n_points": int(len(df)),
        "n_wells": int(df["well_id"].nunique()),
        "global_spearman_var_argmax_err": float(
            df[["variation_pct", "abs_argmax_err_ft"]].corr(method="spearman").iloc[0, 1]
        ),
        "global_spearman_var_entropy": float(df[["variation_pct", "entropy"]].corr(method="spearman").iloc[0, 1]),
        "global_spearman_var_margin": float(df[["variation_pct", "margin"]].corr(method="spearman").iloc[0, 1]),
        "global_spearman_var_jump": float(df[["variation_pct", "argmax_jump_ft"]].corr(method="spearman").iloc[0, 1]),
        "low_decile_argmax_mae_ft": float(bins.loc[bins["variation_decile"].isin([0, 1, 2]), "argmax_mae_ft"].mean()),
        "high_decile_argmax_mae_ft": float(bins.loc[bins["variation_decile"].isin([7, 8, 9]), "argmax_mae_ft"].mean()),
    }
    summary["high_minus_low_decile_argmax_mae_ft"] = (
        summary["high_decile_argmax_mae_ft"] - summary["low_decile_argmax_mae_ft"]
    )
    return summary, bins, wells


def plot_payload(payload: dict, out_path: Path) -> None:
    md = payload["md"]
    hidden = payload["hidden"]
    fig, axes = plt.subplots(4, 1, figsize=(16, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, payload["target_ft"], color="black", lw=1.3, label="true TVT")
    axes[0].plot(md, payload["pred_ft"], color="#ef4444", lw=0.8, alpha=0.9, label="argmax")
    axes[0].plot(md, payload["sharp_ft"], color="#16a34a", lw=0.9, alpha=0.9, label="sharp expect")
    axes[0].set_title(payload["well_id"])
    axes[0].set_ylabel("TVT ft")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(md, payload["slope"], color="black", lw=0.9, label="true slope")
    axes[1].plot(md, payload["variation_pct"], color="#f97316", lw=0.9, label="local slope variation pct")
    axes[1].set_ylabel("slope / variation")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].plot(md, payload["abs_argmax_err_ft"], color="#ef4444", lw=0.8, label="|argmax error|")
    axes[2].plot(md, payload["abs_sharp_err_ft"], color="#16a34a", lw=0.8, label="|sharp error|")
    axes[2].plot(md, payload["argmax_jump_ft"], color="#7c3aed", lw=0.75, alpha=0.8, label="argmax jump")
    axes[2].set_ylabel("ft")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].grid(alpha=0.25)

    axes[3].plot(md, payload["entropy"], color="#0f766e", lw=0.8, label="entropy")
    axes[3].plot(md, payload["margin"], color="#0284c7", lw=0.8, label="top1-top2 margin")
    axes[3].fill_between(md, 0, 1, where=hidden & (payload["variation_pct"] >= 0.7), color="#f97316", alpha=0.15)
    axes[3].set_xlabel("MD")
    axes[3].set_ylabel("probability scale")
    axes[3].legend(loc="best", fontsize=8)
    axes[3].grid(alpha=0.25)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def export_figures(payloads: list[dict], wells: pd.DataFrame, out_dir: Path, n_cases: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {p["well_id"]: p for p in payloads}
    for rank, row in enumerate(wells.head(n_cases).itertuples(), start=1):
        payload = by_id.get(row.well_id)
        if payload is None:
            continue
        plot_payload(payload, out_dir / f"rank_{rank:02d}__{row.well_id}.png")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--n-md", type=int, default=512)
    ap.add_argument("--n-tvt", type=int, default=512)
    ap.add_argument("--tvt-margin", type=float, default=128.0)
    ap.add_argument("--base", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--variation-window", type=int, default=31)
    ap.add_argument("--plot-cases", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_cfg = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    out_dir = args.out_dir or (args.run_dir / "gradient_variation_diagnostics")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)

    paths = load_index(args.npz_root, "train")
    _, val_paths = split_fold(paths, args.fold, args.n_folds)
    if args.max_wells > 0:
        val_paths = val_paths[: args.max_wells]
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
    state = torch.load(args.run_dir / "best_model.pt", map_location=device)
    model.load_state_dict(state)

    points, payloads = collect_points(model, loader, device, float(args.temperature), int(args.variation_window))
    points.to_csv(out_dir / "gradient_variation_points.csv", index=False)
    summary, bins, wells = summarize(points)
    bins.to_csv(out_dir / "gradient_variation_deciles.csv", index=False)
    wells.to_csv(out_dir / "gradient_variation_per_well.csv", index=False)
    summary = {
        "run_dir": str(args.run_dir),
        "npz_root": str(args.npz_root),
        "fold": int(args.fold),
        "n_md": int(args.n_md),
        "n_tvt": int(args.n_tvt),
        "variation_window": int(args.variation_window),
        "temperature": float(args.temperature),
        **summary,
    }
    (out_dir / "gradient_variation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export_figures(payloads, wells, out_dir / "figures", int(args.plot_cases))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
