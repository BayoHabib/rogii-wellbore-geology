#!/usr/bin/env python3
"""Post-run diagnostics for the real anisotropic aligner.

This script evaluates a saved fold checkpoint in real TVT feet, not only in
discretized TVT bins.  It also creates per-well plots for the best, median, and
worst validation cases so failure modes can be inspected visually.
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


def rmse(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(x * x)))


def mae(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(np.mean(np.abs(x)))


def pctl(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(np.percentile(x, q))


@torch.no_grad()
def evaluate_dataset(model, loader, device, temperature: float) -> tuple[pd.DataFrame, list[dict]]:
    model.eval()
    rows: list[dict] = []
    plot_payloads: list[dict] = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        sharp_probs = torch.softmax(logits / float(temperature), dim=-1).cpu().numpy()
        pred_idx = logits.argmax(dim=-1).cpu().numpy()
        exp_idx = (torch.softmax(logits, dim=-1) * torch.arange(logits.shape[-1], device=device)[None, None, :]).sum(dim=-1)
        exp_idx_np = exp_idx.cpu().numpy()
        target_idx = batch["target"].numpy()
        visible = batch["visible_mask"].numpy() > 0.5
        target_ft = batch["target_tvt_ft"].numpy()
        tvt_grid = batch["tvt_grid"].numpy()

        bs = int(x.shape[0])
        for b in range(bs):
            hidden = (~visible[b]) & np.isfinite(target_ft[b])
            if int(hidden.sum()) == 0:
                continue
            grid = tvt_grid[b].astype(float)
            pred_ft = grid[np.clip(pred_idx[b], 0, len(grid) - 1)]
            exp_ft = (probs[b] * grid[None, :]).sum(axis=1)
            sharp_ft = (sharp_probs[b] * grid[None, :]).sum(axis=1)
            sharp_idx = (sharp_probs[b] * np.arange(len(grid), dtype=float)[None, :]).sum(axis=1)
            bin_width = float(np.nanmedian(np.diff(grid))) if len(grid) > 1 else float("nan")

            err_argmax_ft = pred_ft[hidden] - target_ft[b][hidden]
            err_expect_ft = exp_ft[hidden] - target_ft[b][hidden]
            err_sharp_ft = sharp_ft[hidden] - target_ft[b][hidden]
            err_argmax_bin = pred_idx[b][hidden].astype(float) - target_idx[b][hidden].astype(float)
            err_expect_bin = exp_idx_np[b][hidden].astype(float) - target_idx[b][hidden].astype(float)
            err_sharp_bin = sharp_idx[hidden].astype(float) - target_idx[b][hidden].astype(float)
            well_id = str(batch["well_id"][b])

            row = {
                "well_id": well_id,
                "n_hidden": int(hidden.sum()),
                "n_visible": int(visible[b].sum()),
                "bin_width_ft": bin_width,
                "target_span_ft_hidden": float(np.nanmax(target_ft[b][hidden]) - np.nanmin(target_ft[b][hidden])),
                "argmax_rmse_ft_hidden": rmse(err_argmax_ft),
                "expect_rmse_ft_hidden": rmse(err_expect_ft),
                "sharp_rmse_ft_hidden": rmse(err_sharp_ft),
                "argmax_mae_ft_hidden": mae(err_argmax_ft),
                "expect_mae_ft_hidden": mae(err_expect_ft),
                "sharp_mae_ft_hidden": mae(err_sharp_ft),
                "argmax_rmse_bin_hidden": rmse(err_argmax_bin),
                "expect_rmse_bin_hidden": rmse(err_expect_bin),
                "sharp_rmse_bin_hidden": rmse(err_sharp_bin),
                "argmax_p95_abs_ft_hidden": pctl(np.abs(err_argmax_ft), 95),
                "expect_p95_abs_ft_hidden": pctl(np.abs(err_expect_ft), 95),
                "sharp_p95_abs_ft_hidden": pctl(np.abs(err_sharp_ft), 95),
            }
            rows.append(row)
            plot_payloads.append(
                {
                    "well_id": well_id,
                    "md": batch["md"][b].numpy(),
                    "h_gr": batch["h_gr"][b].numpy(),
                    "t_gr": batch["t_gr"][b].numpy(),
                    "tvt_grid": grid,
                    "target_ft": target_ft[b],
                    "visible": visible[b],
                    "pred_ft": pred_ft,
                    "exp_ft": exp_ft,
                    "sharp_ft": sharp_ft,
                    "score": row["sharp_rmse_ft_hidden"],
                }
            )
    return pd.DataFrame(rows), plot_payloads


def summarize(df: pd.DataFrame) -> dict:
    out: dict[str, float | int] = {"n_wells": int(len(df))}
    weights = df["n_hidden"].to_numpy(float)
    weights = weights / max(float(weights.sum()), 1.0)
    for col in [
        "argmax_rmse_ft_hidden",
        "expect_rmse_ft_hidden",
        "sharp_rmse_ft_hidden",
        "argmax_rmse_bin_hidden",
        "expect_rmse_bin_hidden",
        "sharp_rmse_bin_hidden",
        "bin_width_ft",
    ]:
        vals = df[col].to_numpy(float)
        out[f"{col}_mean"] = float(np.nanmean(vals))
        out[f"{col}_weighted"] = float(np.nansum(vals * weights))
        out[f"{col}_median"] = float(np.nanmedian(vals))
        out[f"{col}_p90"] = float(np.nanpercentile(vals, 90))
    return out


def plot_case(payload: dict, out_path: Path) -> None:
    md = payload["md"]
    tvt_grid = payload["tvt_grid"]
    fig, axes = plt.subplots(3, 1, figsize=(15, 9), constrained_layout=True)
    axes[0].plot(tvt_grid, payload["t_gr"], color="black", lw=0.9)
    axes[0].set_title(f"{payload['well_id']} typewell GR")
    axes[0].set_xlabel("TVT ft")
    axes[0].set_ylabel("GR z")
    axes[0].grid(alpha=0.25)

    axes[1].plot(md, payload["h_gr"], color="#475569", lw=0.8)
    axes[1].set_title("horizontal GR")
    axes[1].set_xlabel("MD")
    axes[1].set_ylabel("GR z")
    axes[1].grid(alpha=0.25)

    visible = payload["visible"]
    axes[2].plot(md, payload["target_ft"], color="black", lw=1.4, label="true TVT")
    axes[2].plot(md, payload["pred_ft"], color="#ef4444", lw=0.9, alpha=0.9, label="argmax")
    axes[2].plot(md, payload["exp_ft"], color="#f59e0b", lw=0.9, alpha=0.9, label="expect")
    axes[2].plot(md, payload["sharp_ft"], color="#16a34a", lw=0.9, alpha=0.9, label="sharp expect")
    axes[2].scatter(md[visible], payload["target_ft"][visible], s=5, color="#2563eb", label="visible")
    axes[2].set_title(f"path | sharp RMSE hidden={payload['score']:.2f} ft")
    axes[2].set_xlabel("MD")
    axes[2].set_ylabel("TVT ft")
    axes[2].grid(alpha=0.25)
    axes[2].legend(loc="best")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def export_selected_plots(df: pd.DataFrame, payloads: list[dict], out_dir: Path, n_each: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {p["well_id"]: p for p in payloads}
    df2 = df.sort_values("sharp_rmse_ft_hidden").reset_index(drop=True)
    selected = []
    selected.extend(("best", r.well_id) for r in df2.head(n_each).itertuples())
    mid = max(0, len(df2) // 2 - n_each // 2)
    selected.extend(("median", r.well_id) for r in df2.iloc[mid : mid + n_each].itertuples())
    selected.extend(("worst", r.well_id) for r in df2.tail(n_each).itertuples())
    seen = set()
    for category, well_id in selected:
        key = (category, well_id)
        if key in seen or well_id not in by_id:
            continue
        seen.add(key)
        plot_case(by_id[well_id], out_dir / f"{category}__{well_id}.png")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--n-md", type=int, default=512)
    ap.add_argument("--n-tvt", type=int, default=512)
    ap.add_argument("--tvt-margin", type=float, default=128.0)
    ap.add_argument("--base", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--plots-per-group", type=int, default=6)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_cfg = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    out_dir = args.out_dir or (args.run_dir / "posthoc_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")
    if args.device != "auto":
        device = torch.device(args.device)

    paths = load_index(args.npz_root, "train")
    _, val_paths = split_fold(paths, args.fold, args.n_folds)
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
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(args.num_workers) > 0,
    )
    in_ch = int(ds[0]["x"].shape[0])
    base = int(args.base if args.base is not None else run_cfg["base"])
    model = AnisotropicUNetAligner(in_ch=in_ch, base=base, dropout=0.0).to(device)
    state = torch.load(args.run_dir / "best_model.pt", map_location=device)
    model.load_state_dict(state)

    df, payloads = evaluate_dataset(model, loader, device, temperature=float(args.temperature))
    df = df.sort_values("sharp_rmse_ft_hidden").reset_index(drop=True)
    df.to_csv(out_dir / "per_well_metrics.csv", index=False)
    summary = {
        "run_dir": str(args.run_dir),
        "npz_root": str(args.npz_root),
        "fold": int(args.fold),
        "n_folds": int(args.n_folds),
        "n_md": int(args.n_md),
        "n_tvt": int(args.n_tvt),
        "tvt_margin": float(args.tvt_margin),
        "temperature": float(args.temperature),
        **summarize(df),
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export_selected_plots(df, payloads, out_dir / "well_plots", n_each=int(args.plots_per_group))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
