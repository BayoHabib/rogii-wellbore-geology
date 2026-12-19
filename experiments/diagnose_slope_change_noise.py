#!/usr/bin/env python3
"""Diagnose noisy predictions around high TVT slope-change zones.

This post-hoc diagnostic focuses on a recurrent failure mode of the 2D
anisotropic aligner: argmax path jitter where the true TVT trajectory changes
slope.  It compares calm versus high-curvature intervals and exports figures
with prediction paths, uncertainty, top-mode margins, and argmax jumps.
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


def robust_threshold(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("inf")
    return float(np.percentile(np.abs(x), q))


def gradients(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(y) < 3 or np.nanmax(x) <= np.nanmin(x):
        z = np.zeros_like(y, dtype=float)
        return z, z
    # Use sample index when MD contains duplicate or irregular pathological values.
    if np.any(~np.isfinite(x)) or np.any(np.diff(x) <= 0):
        x = np.arange(len(y), dtype=float)
    slope = np.gradient(y, x)
    curvature = np.gradient(slope, x)
    return slope, curvature


def contiguous_regions(mask: np.ndarray, min_len: int = 3) -> list[tuple[int, int]]:
    mask = np.asarray(mask, dtype=bool)
    if len(mask) == 0:
        return []
    padded = np.r_[False, mask, False]
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    regions = []
    for start, end in zip(edges[::2], edges[1::2]):
        if end - start >= min_len:
            regions.append((int(start), int(end)))
    return regions


def zone_stats(name: str, zone: np.ndarray, err_argmax: np.ndarray, err_expect: np.ndarray, err_sharp: np.ndarray,
               entropy: np.ndarray, margin: np.ndarray, argmax_jump_ft: np.ndarray) -> dict:
    zone = np.asarray(zone, dtype=bool)
    jump_zone = zone.copy()
    if len(jump_zone) > 0:
        jump_zone[0] = False
    return {
        f"{name}_n": int(zone.sum()),
        f"{name}_argmax_rmse_ft": finite_rmse(err_argmax[zone]),
        f"{name}_expect_rmse_ft": finite_rmse(err_expect[zone]),
        f"{name}_sharp_rmse_ft": finite_rmse(err_sharp[zone]),
        f"{name}_argmax_mae_ft": finite_mae(err_argmax[zone]),
        f"{name}_expect_mae_ft": finite_mae(err_expect[zone]),
        f"{name}_sharp_mae_ft": finite_mae(err_sharp[zone]),
        f"{name}_entropy_mean": float(np.nanmean(entropy[zone])) if zone.any() else float("nan"),
        f"{name}_margin_mean": float(np.nanmean(margin[zone])) if zone.any() else float("nan"),
        f"{name}_argmax_jump_ft_p95": float(np.nanpercentile(argmax_jump_ft[jump_zone], 95)) if jump_zone.any() else float("nan"),
    }


@torch.no_grad()
def evaluate_cases(model, loader, device: torch.device, temperature: float, curvature_q: float, slope_q: float) -> tuple[pd.DataFrame, list[dict]]:
    rows: list[dict] = []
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

        probs = probs_t.cpu().numpy()
        pred_idx = pred_idx_t.cpu().numpy()
        exp_idx = exp_idx_t.cpu().numpy()
        sharp_idx = sharp_idx_t.cpu().numpy()
        top2 = top2_t.cpu().numpy()
        entropy = entropy_t.cpu().numpy()
        target_ft = batch["target_tvt_ft"].numpy()
        tvt_grid = batch["tvt_grid"].numpy()
        visible = batch["visible_mask"].numpy() > 0.5
        md = batch["md"].numpy()
        h_gr = batch["h_gr"].numpy()
        t_gr = batch["t_gr"].numpy()

        for b in range(int(x.shape[0])):
            grid = tvt_grid[b].astype(float)
            hidden = (~visible[b]) & np.isfinite(target_ft[b])
            if int(hidden.sum()) < 16:
                continue
            pred_ft = grid[np.clip(pred_idx[b], 0, len(grid) - 1)]
            exp_ft = np.interp(exp_idx[b], np.arange(len(grid), dtype=float), grid)
            sharp_ft = np.interp(sharp_idx[b], np.arange(len(grid), dtype=float), grid)
            err_argmax = pred_ft - target_ft[b]
            err_expect = exp_ft - target_ft[b]
            err_sharp = sharp_ft - target_ft[b]
            margin = top2[b, :, 0] - top2[b, :, 1]
            argmax_jump_ft = np.r_[0.0, np.abs(np.diff(pred_ft))]

            true_slope, true_curv = gradients(target_ft[b], md[b])
            pred_slope, pred_curv = gradients(pred_ft, md[b])
            curv_thr = robust_threshold(true_curv[hidden], curvature_q)
            slope_thr = robust_threshold(true_slope[hidden], slope_q)
            high_curv = hidden & (np.abs(true_curv) >= curv_thr)
            high_slope = hidden & (np.abs(true_slope) >= slope_thr)
            high_variation = hidden & (high_curv | high_slope)
            calm = hidden & (~high_variation)

            well_id = str(batch["well_id"][b])
            row = {
                "well_id": well_id,
                "n_hidden": int(hidden.sum()),
                "n_high_variation": int(high_variation.sum()),
                "high_variation_frac": float(high_variation.sum() / max(hidden.sum(), 1)),
                "curvature_threshold": curv_thr,
                "slope_threshold": slope_thr,
                "all_argmax_rmse_ft": finite_rmse(err_argmax[hidden]),
                "all_expect_rmse_ft": finite_rmse(err_expect[hidden]),
                "all_sharp_rmse_ft": finite_rmse(err_sharp[hidden]),
                "all_entropy_mean": float(np.nanmean(entropy[b][hidden])),
                "all_margin_mean": float(np.nanmean(margin[hidden])),
                "all_argmax_jump_ft_p95": float(np.nanpercentile(argmax_jump_ft[hidden], 95)),
            }
            row.update(zone_stats("highvar", high_variation, err_argmax, err_expect, err_sharp, entropy[b], margin, argmax_jump_ft))
            row.update(zone_stats("calm", calm, err_argmax, err_expect, err_sharp, entropy[b], margin, argmax_jump_ft))
            row["highvar_minus_calm_argmax_mae"] = row["highvar_argmax_mae_ft"] - row["calm_argmax_mae_ft"]
            row["highvar_minus_calm_entropy"] = row["highvar_entropy_mean"] - row["calm_entropy_mean"]
            row["highvar_minus_calm_margin"] = row["highvar_margin_mean"] - row["calm_margin_mean"]
            rows.append(row)

            payloads.append(
                {
                    "well_id": well_id,
                    "md": md[b].astype(float),
                    "tvt_grid": grid,
                    "h_gr": h_gr[b].astype(float),
                    "t_gr": t_gr[b].astype(float),
                    "target_ft": target_ft[b].astype(float),
                    "pred_ft": pred_ft,
                    "exp_ft": exp_ft,
                    "sharp_ft": sharp_ft,
                    "visible": visible[b],
                    "hidden": hidden,
                    "high_variation": high_variation,
                    "true_slope": true_slope,
                    "true_curv": true_curv,
                    "pred_slope": pred_slope,
                    "pred_curv": pred_curv,
                    "entropy": entropy[b],
                    "margin": margin,
                    "argmax_jump_ft": argmax_jump_ft,
                    "err_argmax": err_argmax,
                    "err_sharp": err_sharp,
                    "highvar_argmax_mae": row["highvar_argmax_mae_ft"],
                    "all_argmax_rmse": row["all_argmax_rmse_ft"],
                }
            )
    return pd.DataFrame(rows), payloads


def plot_case(payload: dict, out_path: Path) -> None:
    md = payload["md"]
    high = payload["high_variation"]
    regions = contiguous_regions(high, min_len=2)
    fig, axes = plt.subplots(5, 1, figsize=(16, 13), sharex=False, constrained_layout=True)

    axes[0].plot(payload["tvt_grid"], payload["t_gr"], color="black", lw=0.8)
    axes[0].set_title(f"{payload['well_id']} typewell GR")
    axes[0].set_xlabel("TVT ft")
    axes[0].set_ylabel("GR z")
    axes[0].grid(alpha=0.25)

    axes[1].plot(md, payload["h_gr"], color="#475569", lw=0.8)
    axes[1].set_title("horizontal GR")
    axes[1].set_xlabel("MD")
    axes[1].set_ylabel("GR z")
    axes[1].grid(alpha=0.25)

    axes[2].plot(md, payload["target_ft"], color="black", lw=1.4, label="true TVT")
    axes[2].plot(md, payload["pred_ft"], color="#ef4444", lw=0.8, alpha=0.9, label="argmax")
    axes[2].plot(md, payload["exp_ft"], color="#f59e0b", lw=0.9, alpha=0.9, label="expect")
    axes[2].plot(md, payload["sharp_ft"], color="#16a34a", lw=0.9, alpha=0.9, label="sharp expect")
    axes[2].scatter(md[payload["visible"]], payload["target_ft"][payload["visible"]], s=5, color="#2563eb", label="visible")
    for a, b in regions:
        axes[2].axvspan(md[a], md[b - 1], color="#f97316", alpha=0.14)
    axes[2].set_title(
        f"path | all argmax RMSE={payload['all_argmax_rmse']:.2f} ft | high-var argmax MAE={payload['highvar_argmax_mae']:.2f} ft"
    )
    axes[2].set_ylabel("TVT ft")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].grid(alpha=0.25)

    axes[3].plot(md, payload["true_slope"], color="black", lw=1.0, label="true slope")
    axes[3].plot(md, payload["pred_slope"], color="#ef4444", lw=0.8, alpha=0.75, label="argmax slope")
    for a, b in regions:
        axes[3].axvspan(md[a], md[b - 1], color="#f97316", alpha=0.14)
    axes[3].set_title("TVT slope and high-variation regions")
    axes[3].set_ylabel("dTVT/dMD")
    axes[3].legend(loc="best", fontsize=8)
    axes[3].grid(alpha=0.25)

    ax4 = axes[4]
    ax4.plot(md, np.abs(payload["err_argmax"]), color="#ef4444", lw=0.85, label="|argmax error| ft")
    ax4.plot(md, np.abs(payload["err_sharp"]), color="#16a34a", lw=0.85, label="|sharp error| ft")
    ax4.plot(md, payload["argmax_jump_ft"], color="#7c3aed", lw=0.75, alpha=0.85, label="argmax jump ft")
    ax4b = ax4.twinx()
    ax4b.plot(md, payload["entropy"], color="#0f766e", lw=0.75, alpha=0.65, label="entropy")
    ax4b.plot(md, payload["margin"], color="#0284c7", lw=0.75, alpha=0.65, label="top1-top2 margin")
    for a, b in regions:
        ax4.axvspan(md[a], md[b - 1], color="#f97316", alpha=0.14)
    ax4.set_title("error, argmax jumps, entropy, and mode margin")
    ax4.set_xlabel("MD")
    ax4.set_ylabel("ft")
    ax4b.set_ylabel("probability scale")
    lines, labels = ax4.get_legend_handles_labels()
    lines2, labels2 = ax4b.get_legend_handles_labels()
    ax4.legend(lines + lines2, labels + labels2, loc="best", fontsize=8)
    ax4.grid(alpha=0.25)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def export_plots(df: pd.DataFrame, payloads: list[dict], out_dir: Path, n_cases: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {p["well_id"]: p for p in payloads}
    candidates = df.sort_values(["highvar_minus_calm_argmax_mae", "highvar_argmax_mae_ft"], ascending=False)
    for rank, row in enumerate(candidates.head(n_cases).itertuples(), start=1):
        payload = by_id.get(row.well_id)
        if payload is None:
            continue
        plot_case(payload, out_dir / f"rank_{rank:02d}__{row.well_id}.png")


def summarize(df: pd.DataFrame) -> dict:
    out: dict[str, float | int] = {"n_wells": int(len(df))}
    for col in [
        "all_argmax_rmse_ft",
        "all_expect_rmse_ft",
        "all_sharp_rmse_ft",
        "highvar_argmax_mae_ft",
        "calm_argmax_mae_ft",
        "highvar_entropy_mean",
        "calm_entropy_mean",
        "highvar_margin_mean",
        "calm_margin_mean",
        "highvar_argmax_jump_ft_p95",
        "calm_argmax_jump_ft_p95",
        "highvar_minus_calm_argmax_mae",
        "highvar_minus_calm_entropy",
        "highvar_minus_calm_margin",
    ]:
        vals = df[col].to_numpy(float)
        out[f"{col}_mean"] = float(np.nanmean(vals))
        out[f"{col}_median"] = float(np.nanmedian(vals))
    return out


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
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--curvature-q", type=float, default=85.0)
    ap.add_argument("--slope-q", type=float, default=85.0)
    ap.add_argument("--plot-cases", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_cfg = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    out_dir = args.out_dir or (args.run_dir / "slope_change_diagnostics")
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

    df, payloads = evaluate_cases(
        model,
        loader,
        device=device,
        temperature=float(args.temperature),
        curvature_q=float(args.curvature_q),
        slope_q=float(args.slope_q),
    )
    df = df.sort_values("highvar_minus_calm_argmax_mae", ascending=False).reset_index(drop=True)
    df.to_csv(out_dir / "slope_change_per_well.csv", index=False)
    summary = {
        "run_dir": str(args.run_dir),
        "npz_root": str(args.npz_root),
        "fold": int(args.fold),
        "n_wells_evaluated": int(len(df)),
        "n_md": int(args.n_md),
        "n_tvt": int(args.n_tvt),
        "curvature_q": float(args.curvature_q),
        "slope_q": float(args.slope_q),
        "temperature": float(args.temperature),
        **summarize(df),
    }
    (out_dir / "slope_change_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export_plots(df, payloads, out_dir / "figures", n_cases=int(args.plot_cases))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
