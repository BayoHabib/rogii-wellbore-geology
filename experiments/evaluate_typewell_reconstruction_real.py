#!/usr/bin/env python3
"""Evaluate a synthetic-pretrained Typewell matcher on real NPZ wells."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_anisotropic_unet_alignment import AnisotropicUNetAligner, robust_z
from models.typewell_matching_image import build_matching_image_torch


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 2:
        raise ValueError("at least two finite samples are required")
    order = np.argsort(x[mask], kind="stable")
    x_valid = x[mask][order]
    y_valid = y[mask][order]
    x_unique, unique_index = np.unique(x_valid, return_index=True)
    return np.interp(x_new, x_unique, y_valid[unique_index]).astype(np.float32)


def make_real_case(path: Path, n_md: int, n_tvt: int, visible_frac: float) -> dict[str, np.ndarray | str | float]:
    with np.load(path, allow_pickle=False) as z:
        md = z["h_MD"].astype(np.float64)
        h_gr_raw = z["h_GR"].astype(np.float64)
        h_x_raw = z["h_X"].astype(np.float64) if "h_X" in z.files else np.zeros_like(md)
        h_y_raw = z["h_Y"].astype(np.float64) if "h_Y" in z.files else np.zeros_like(md)
        h_tvt_true = z["h_TVT"].astype(np.float64)
        h_tvt_input = z["h_TVT_input"].astype(np.float64)
        visible_raw = z["h_visible_mask"].astype(bool) & np.isfinite(h_tvt_input)
        t_tvt_raw = z["t_TVT"].astype(np.float64)
        t_gr_raw = z["t_GR"].astype(np.float64)
        well_id = str(z["well_id"].item())

    finite_md = np.isfinite(md)
    known = np.flatnonzero(visible_raw & finite_md)
    if len(known) < 2:
        raise ValueError("well has no usable visible TVT prefix")
    anchor_md = float(md[known[-1]])
    end_md = float(np.nanmax(md[finite_md]))
    future_span = end_md - anchor_md
    if not np.isfinite(future_span) or future_span <= 0:
        raise ValueError("well has no future interval after the anchor")

    # Select only the final visible context so its fraction matches pretraining.
    prefix_span = future_span * visible_frac / max(1.0 - visible_frac, 1.0e-6)
    start_md = max(float(np.nanmin(md[finite_md])), anchor_md - prefix_span)
    md_grid = np.linspace(start_md, end_md, n_md, dtype=np.float64)
    h_gr = robust_z(finite_interp(md_grid, md, h_gr_raw)).astype(np.float32)
    h_x = finite_interp(md_grid, md, h_x_raw).astype(np.float32)
    h_y = finite_interp(md_grid, md, h_y_raw).astype(np.float32)
    true_tvt = finite_interp(md_grid, md, h_tvt_true).astype(np.float32)

    t_mask = np.isfinite(t_tvt_raw) & np.isfinite(t_gr_raw)
    if int(t_mask.sum()) < 16:
        raise ValueError("well has no usable Typewell")
    tvt_min = float(np.nanmin(t_tvt_raw[t_mask]))
    tvt_max = float(np.nanmax(t_tvt_raw[t_mask]))
    if tvt_max <= tvt_min:
        raise ValueError("Typewell TVT support is degenerate")
    tvt_grid = np.linspace(tvt_min, tvt_max, n_tvt, dtype=np.float64)
    t_gr = robust_z(finite_interp(tvt_grid, t_tvt_raw, t_gr_raw)).astype(np.float32)

    visible = md_grid <= anchor_md + 1.0e-6
    visible_tvt = finite_interp(md_grid, md[visible_raw], h_tvt_input[visible_raw])
    visible_position = (visible_tvt - tvt_min) / (tvt_max - tvt_min) * (n_tvt - 1)
    visible_position = np.clip(visible_position, 0.0, n_tvt - 1).astype(np.float32)
    visible_position[~visible] = 0.0
    in_support = (true_tvt >= tvt_min) & (true_tvt <= tvt_max)
    future = (~visible) & in_support
    if int(future.sum()) < max(8, n_md // 20):
        raise ValueError("too few future samples lie inside Typewell support")

    target_index = (true_tvt - tvt_min) / (tvt_max - tvt_min) * (n_tvt - 1)
    oracle_gr = np.interp(true_tvt, tvt_grid, t_gr).astype(np.float32)
    return {
        "well_id": well_id,
        "md": md_grid.astype(np.float32),
        "h_gr": h_gr,
        "x": h_x,
        "y": h_y,
        "t_gr": t_gr,
        "tvt_grid": tvt_grid.astype(np.float32),
        "true_tvt": true_tvt,
        "target_index": target_index.astype(np.float32),
        "visible_position": visible_position,
        "visible_mask": visible.astype(np.float32),
        "future_mask": future,
        "support_mask": in_support,
        "oracle_gr": oracle_gr,
        "anchor_md": anchor_md,
    }


def load_model(checkpoint: Path, base: int, dropout: float, device: torch.device) -> torch.nn.Module:
    model = AnisotropicUNetAligner(in_ch=16, base=base, dropout=dropout)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {key.removeprefix("_orig_mod."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    model = model.to(device).eval()
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    return model


def save_case_figure(case: dict[str, object], output: Path, title: str) -> None:
    md = np.asarray(case["md"])
    visible = np.asarray(case["visible_mask"], dtype=bool)
    future = np.asarray(case["future_mask"], dtype=bool)
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, constrained_layout=True)

    axes[0].plot(md, case["true_tvt"], color="black", lw=1.4, label="TVT true (metric only)")
    axes[0].plot(md, case["pred_tvt"], color="#e11d48", lw=1.1, label="TVT expectation")
    axes[0].plot(md, case["argmax_tvt"], color="#f59e0b", lw=0.8, alpha=0.8, label="TVT argmax")
    axes[0].axvline(float(case["anchor_md"]), color="#2563eb", ls="--", lw=1.0, label="anchor")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(ncol=4, fontsize=8)
    axes[0].set_title(title)

    axes[1].plot(md, case["h_gr"], color="0.55", lw=0.8, label="GR_h real")
    axes[1].plot(md, case["oracle_gr"], color="#2563eb", lw=1.0, label="Typewell read at true TVT")
    axes[1].plot(md, case["pred_gr"], color="#e11d48", lw=0.9, label="Typewell reconstructed")
    axes[1].set_ylabel("robust z GR")
    axes[1].legend(ncol=3, fontsize=8)

    axes[2].plot(md, case["entropy"], color="#7c3aed", lw=1.0, label="normalized entropy")
    axes[2].fill_between(md, 0, 1, where=visible, color="#2563eb", alpha=0.12, label="visible")
    axes[2].fill_between(md, 0, 1, where=future, color="#16a34a", alpha=0.08, label="evaluated future")
    axes[2].set_ylim(0, 1.02)
    axes[2].set_ylabel("uncertainty")
    axes[2].set_xlabel("MD (ft)")
    axes[2].legend(ncol=3, fontsize=8)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-wells", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--figure-count", type=int, default=6)
    parser.add_argument("--fold", type=int, default=-1, help="Evaluate only this sorted modulo fold; -1 evaluates all wells.")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    n_md = int(config["n_md"])
    n_tvt = int(config["n_tvt"])
    visible_frac = float(config["visible_frac"])
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, int(config["base"]), float(config["dropout"]), device)
    paths = sorted(args.npz_root.glob("*.npz"))
    if args.fold >= 0:
        if args.n_folds < 2 or not 0 <= args.fold < args.n_folds:
            raise ValueError(f"Invalid fold={args.fold} for n_folds={args.n_folds}")
        paths = [path for index, path in enumerate(paths) if index % args.n_folds == args.fold]
    if args.max_wells > 0:
        paths = paths[: args.max_wells]
    cases: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for path in paths:
        try:
            cases.append(make_real_case(path, n_md, n_tvt, visible_frac))
        except Exception as exc:
            failures.append({"path": str(path), "error": str(exc)})

    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    rows: list[dict[str, float | str | int]] = []
    prediction_dir = args.out_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for start in range(0, len(cases), args.batch_size):
            batch = cases[start : start + args.batch_size]
            h_gr = torch.from_numpy(np.stack([np.asarray(c["h_gr"]) for c in batch])).to(device)
            t_gr = torch.from_numpy(np.stack([np.asarray(c["t_gr"]) for c in batch])).to(device)
            visible_position = torch.from_numpy(
                np.stack([np.asarray(c["visible_position"]) for c in batch])
            ).to(device)
            visible_mask = torch.from_numpy(np.stack([np.asarray(c["visible_mask"]) for c in batch])).to(device)
            image = build_matching_image_torch(h_gr, t_gr, visible_position, visible_mask)
            if device.type == "cuda":
                image = image.contiguous(memory_format=torch.channels_last)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(image)
            probs = torch.softmax(logits.float(), dim=-1)
            index = torch.arange(n_tvt, device=device, dtype=torch.float32)
            expected_index = torch.sum(probs * index[None, None], dim=-1)
            argmax_index = torch.argmax(probs, dim=-1).float()
            pred_gr = torch.sum(probs * t_gr[:, None, :], dim=-1)
            entropy = -(probs * torch.log(probs.clamp_min(1.0e-9))).sum(dim=-1) / math.log(n_tvt)

            for j, case in enumerate(batch):
                tvt_grid = np.asarray(case["tvt_grid"])
                pred_idx = expected_index[j].cpu().numpy()
                arg_idx = argmax_index[j].cpu().numpy()
                pred_tvt = np.interp(pred_idx, np.arange(n_tvt), tvt_grid)
                argmax_tvt = np.interp(arg_idx, np.arange(n_tvt), tvt_grid)
                future = np.asarray(case["future_mask"], dtype=bool)
                true_tvt = np.asarray(case["true_tvt"])
                error = pred_tvt[future] - true_tvt[future]
                argmax_error = argmax_tvt[future] - true_tvt[future]
                pred_gr_np = pred_gr[j].cpu().numpy()
                oracle_gr = np.asarray(case["oracle_gr"])
                gr_error = pred_gr_np[future] - oracle_gr[future]
                row = {
                    "well_id": str(case["well_id"]),
                    "future_samples": int(future.sum()),
                    "typewell_support_fraction": float(np.mean(case["support_mask"])),
                    "tvt_rmse": float(np.sqrt(np.mean(error**2))),
                    "tvt_mae": float(np.mean(np.abs(error))),
                    "tvt_bias": float(np.mean(error)),
                    "argmax_tvt_rmse": float(np.sqrt(np.mean(argmax_error**2))),
                    "reconstruction_rmse": float(np.sqrt(np.mean(gr_error**2))),
                    "entropy_mean": float(np.mean(entropy[j].cpu().numpy()[future])),
                }
                rows.append(row)
                case.update(
                    pred_tvt=pred_tvt.astype(np.float32),
                    argmax_tvt=argmax_tvt.astype(np.float32),
                    pred_gr=pred_gr_np.astype(np.float32),
                    entropy=entropy[j].cpu().numpy().astype(np.float32),
                )
                np.savez_compressed(
                    prediction_dir / f"{case['well_id']}.npz",
                    md=case["md"],
                    true_tvt=true_tvt,
                    pred_tvt=case["pred_tvt"],
                    argmax_tvt=case["argmax_tvt"],
                    h_gr=case["h_gr"],
                    oracle_gr=oracle_gr,
                    pred_gr=case["pred_gr"],
                    entropy=case["entropy"],
                    visible_mask=case["visible_mask"],
                    future_mask=future,
                )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "per_well_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["well_id"])
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")

    ordered = sorted(zip(rows, cases), key=lambda item: float(item[0]["tvt_rmse"]))
    count = min(args.figure_count, len(ordered) // 2)
    figure_dir = args.out_dir / "figures"
    figure_dir.mkdir(exist_ok=True)
    for rank, (row, case) in enumerate(ordered[:count]):
        save_case_figure(case, figure_dir / f"best_{rank + 1:02d}_{row['well_id']}.png", f"Best #{rank + 1} | {row['well_id']} | TVT RMSE={row['tvt_rmse']:.2f} ft")
    for rank, (row, case) in enumerate(reversed(ordered[-count:])):
        save_case_figure(case, figure_dir / f"worst_{rank + 1:02d}_{row['well_id']}.png", f"Worst #{rank + 1} | {row['well_id']} | TVT RMSE={row['tvt_rmse']:.2f} ft")

    if rows:
        weights = np.asarray([int(row["future_samples"]) for row in rows], dtype=np.float64)
        summary = {
            "checkpoint": str(args.checkpoint),
            "n_wells": len(rows),
            "n_failures": len(failures),
            "weighted_tvt_rmse": float(np.sqrt(np.average(np.asarray([float(r["tvt_rmse"]) ** 2 for r in rows]), weights=weights))),
            "median_well_tvt_rmse": float(np.median([float(r["tvt_rmse"]) for r in rows])),
            "weighted_reconstruction_rmse": float(np.sqrt(np.average(np.asarray([float(r["reconstruction_rmse"]) ** 2 for r in rows]), weights=weights))),
            "mean_typewell_support_fraction": float(np.mean([float(r["typewell_support_fraction"]) for r in rows])),
        }
    else:
        summary = {"checkpoint": str(args.checkpoint), "n_wells": 0, "n_failures": len(failures)}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
