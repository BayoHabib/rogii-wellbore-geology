#!/usr/bin/env python3
"""Audit whether the true TVT branch remains available in matcher logits."""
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

from experiments.evaluate_typewell_reconstruction_real import load_model, make_real_case
from models.typewell_matching_image import build_matching_image_torch


TOP_K = (1, 3, 5, 10, 20)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quantiles", default="0,0.1,0.25,0.5,0.75,0.9,0.95,1")
    return parser.parse_args()


def numeric_batch(cases: list[dict[str, object]], name: str, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.stack([np.asarray(case[name]) for case in cases])).to(
        device, non_blocking=True
    )


def evaluate_batch(
    model: torch.nn.Module,
    cases: list[dict[str, object]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[list[dict[str, float | int | str]], dict[str, dict[str, np.ndarray]]]:
    h_gr = numeric_batch(cases, "h_gr", device)
    t_gr = numeric_batch(cases, "t_gr", device)
    visible_position = numeric_batch(cases, "visible_position", device)
    visible_mask = numeric_batch(cases, "visible_mask", device)
    image = build_matching_image_torch(h_gr, t_gr, visible_position, visible_mask)
    if device.type == "cuda":
        image = image.contiguous(memory_format=torch.channels_last)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
        logits = model(image)
    logits = logits.float()
    probabilities = torch.softmax(logits, dim=-1)
    n_tvt = logits.shape[-1]
    index = torch.arange(n_tvt, device=device, dtype=torch.float32)
    expected_index = torch.sum(probabilities * index[None, None, :], dim=-1)
    top_values, top_indices = torch.topk(logits, k=max(TOP_K), dim=-1)
    argmax_index = top_indices[..., 0].float()
    entropy = -(probabilities * probabilities.clamp_min(1.0e-9).log()).sum(dim=-1) / math.log(n_tvt)

    rows: list[dict[str, float | int | str]] = []
    plot_data: dict[str, dict[str, np.ndarray]] = {}
    for batch_index, case in enumerate(cases):
        future = np.asarray(case["future_mask"], dtype=bool)
        true_tvt = np.asarray(case["true_tvt"], dtype=np.float64)
        true_index = np.asarray(case["target_index"], dtype=np.float64)
        tvt_grid = np.asarray(case["tvt_grid"], dtype=np.float64)
        nearest_index = np.clip(np.rint(true_index), 0, n_tvt - 1).astype(np.int64)

        logits_np = logits[batch_index].cpu().numpy()
        top_values_np = top_values[batch_index].cpu().numpy()
        top_indices_np = top_indices[batch_index].cpu().numpy()
        expected_np = expected_index[batch_index].cpu().numpy()
        argmax_np = argmax_index[batch_index].cpu().numpy()
        entropy_np = entropy[batch_index].cpu().numpy()
        row_index = np.arange(logits_np.shape[0])
        true_score = logits_np[row_index, nearest_index]
        rank = 1 + np.sum(logits_np > true_score[:, None], axis=-1)
        expected_tvt = np.interp(expected_np, np.arange(n_tvt), tvt_grid)
        argmax_tvt = np.interp(argmax_np, np.arange(n_tvt), tvt_grid)
        top_tvt = tvt_grid[top_indices_np]
        expected_error = expected_tvt[future] - true_tvt[future]
        argmax_error = argmax_tvt[future] - true_tvt[future]
        top_error = np.abs(top_tvt[future] - true_tvt[future, None])
        margin = top_values_np[:, 0] - top_values_np[:, 1]
        top2_separation = np.abs(top_tvt[:, 0] - top_tvt[:, 1])

        row: dict[str, float | int | str] = {
            "well_id": str(case["well_id"]),
            "future_samples": int(future.sum()),
            "expected_rmse_ft": float(np.sqrt(np.mean(expected_error**2))),
            "expected_bias_ft": float(np.mean(expected_error)),
            "argmax_rmse_ft": float(np.sqrt(np.mean(argmax_error**2))),
            "argmax_bias_ft": float(np.mean(argmax_error)),
            "true_rank_median": float(np.median(rank[future])),
            "true_rank_p90": float(np.quantile(rank[future], 0.9)),
            "entropy_mean": float(np.mean(entropy_np[future])),
            "top1_top2_margin_mean": float(np.mean(margin[future])),
            "top1_top2_separation_ft_mean": float(np.mean(top2_separation[future])),
            "ambiguous_far_modes_fraction": float(
                np.mean((margin[future] < 1.0) & (top2_separation[future] > 10.0))
            ),
        }
        for top_k in TOP_K:
            oracle_error = np.min(top_error[:, :top_k], axis=1)
            row[f"top{top_k}_true_bin_recall"] = float(np.mean(rank[future] <= top_k))
            row[f"top{top_k}_oracle_rmse_ft"] = float(np.sqrt(np.mean(oracle_error**2)))
            row[f"top{top_k}_within_5ft"] = float(np.mean(oracle_error <= 5.0))
        rows.append(row)
        plot_data[str(case["well_id"])] = {
            "md": np.asarray(case["md"]),
            "tvt_grid": tvt_grid,
            "true_tvt": true_tvt,
            "expected_tvt": expected_tvt,
            "argmax_tvt": argmax_tvt,
            "visible_mask": np.asarray(case["visible_mask"], dtype=bool),
            "relative_log_probability": np.clip(
                logits_np - np.max(logits_np, axis=-1, keepdims=True), -8.0, 0.0
            ).astype(np.float16),
        }
    return rows, plot_data


def pooled_summary(rows: list[dict[str, float | int | str]]) -> dict[str, float | int]:
    weights = np.asarray([int(row["future_samples"]) for row in rows], dtype=np.float64)
    summary: dict[str, float | int] = {"n_wells": len(rows), "future_samples": int(weights.sum())}
    for metric in ("expected", "argmax"):
        values = np.asarray([float(row[f"{metric}_rmse_ft"]) for row in rows])
        summary[f"pooled_{metric}_rmse_ft"] = float(np.sqrt(np.average(values**2, weights=weights)))
        summary[f"median_well_{metric}_rmse_ft"] = float(np.median(values))
    for top_k in TOP_K:
        for suffix in ("true_bin_recall", "within_5ft"):
            values = np.asarray([float(row[f"top{top_k}_{suffix}"]) for row in rows])
            summary[f"pooled_top{top_k}_{suffix}"] = float(np.average(values, weights=weights))
        oracle = np.asarray([float(row[f"top{top_k}_oracle_rmse_ft"]) for row in rows])
        summary[f"pooled_top{top_k}_oracle_rmse_ft"] = float(
            np.sqrt(np.average(oracle**2, weights=weights))
        )
    for name in (
        "true_rank_median",
        "true_rank_p90",
        "entropy_mean",
        "top1_top2_margin_mean",
        "top1_top2_separation_ft_mean",
        "ambiguous_far_modes_fraction",
    ):
        values = np.asarray([float(row[name]) for row in rows])
        summary[f"weighted_{name}"] = float(np.average(values, weights=weights))
    return summary


def select_quantile_rows(
    rows: list[dict[str, float | int | str]], quantiles: list[float]
) -> list[tuple[float, dict[str, float | int | str]]]:
    rmse = np.asarray([float(row["expected_rmse_ft"]) for row in rows])
    selected: list[tuple[float, dict[str, float | int | str]]] = []
    used: set[int] = set()
    for quantile in quantiles:
        target = float(np.quantile(rmse, quantile))
        order = np.argsort(np.abs(rmse - target), kind="stable")
        index = next((int(item) for item in order if int(item) not in used), int(order[0]))
        used.add(index)
        selected.append((quantile, rows[index]))
    return selected


def save_probability_panel(
    selected: list[tuple[float, dict[str, float | int | str]]],
    plot_data: dict[str, dict[str, np.ndarray]],
    output: Path,
) -> None:
    columns = 2
    rows_count = int(np.ceil(len(selected) / columns))
    fig, axes = plt.subplots(rows_count, columns, figsize=(15, 3.8 * rows_count))
    axes = np.atleast_1d(axes).reshape(-1)
    image = None
    for ax, (quantile, row) in zip(axes, selected):
        data = plot_data[str(row["well_id"])]
        md = data["md"]
        tvt_grid = data["tvt_grid"]
        image = ax.imshow(
            data["relative_log_probability"].T,
            origin="lower",
            aspect="auto",
            extent=(md[0], md[-1], tvt_grid[0], tvt_grid[-1]),
            cmap="magma",
            vmin=-8.0,
            vmax=0.0,
            interpolation="nearest",
        )
        ax.plot(md, data["true_tvt"], color="white", linewidth=1.4, label="TVT vrai")
        ax.plot(md, data["expected_tvt"], color="#20d5e8", linewidth=1.0, label="esperance")
        ax.plot(md, data["argmax_tvt"], color="#55f06f", linewidth=0.8, label="argmax")
        visible = data["visible_mask"]
        if np.any(visible):
            ax.axvline(md[np.flatnonzero(visible)[-1]], color="#5ca8ff", linestyle="--", linewidth=1.0)
        ax.set_title(
            f"Q{quantile:.2f} | {row['well_id']} | RMSE={float(row['expected_rmse_ft']):.2f} ft | "
            f"R@10={float(row['top10_true_bin_recall']):.2f}",
            fontsize=10,
        )
        ax.set_xlabel("MD (ft)")
        ax.set_ylabel("TVT (ft)")
    for ax in axes[len(selected) :]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.47, 0.012), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.06, top=0.95, hspace=0.42, wspace=0.16)
    if image is not None:
        colorbar_axis = fig.add_axes((0.91, 0.12, 0.015, 0.76))
        colorbar = fig.colorbar(image, cax=colorbar_axis)
        colorbar.set_label("log-probabilite relative")
    fig.suptitle("Modes de P(TVT | MD) par quantile d'erreur", fontsize=15, y=0.982)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, int(config["base"]), float(config["dropout"]), device)
    paths = [
        path
        for index, path in enumerate(sorted(args.npz_root.glob("*.npz")))
        if index % args.n_folds == args.fold
    ]
    cases = [
        make_real_case(path, int(config["n_md"]), int(config["n_tvt"]), float(config["visible_frac"]))
        for path in paths
    ]
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    all_rows: list[dict[str, float | int | str]] = []
    all_plot_data: dict[str, dict[str, np.ndarray]] = {}
    with torch.inference_mode():
        for start in range(0, len(cases), args.batch_size):
            rows, plot_data = evaluate_batch(
                model, cases[start : start + args.batch_size], device, amp_dtype
            )
            all_rows.extend(rows)
            all_plot_data.update(plot_data)
    with (args.out_dir / "per_well_decoder_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    summary = pooled_summary(all_rows)
    summary.update({"checkpoint": str(args.checkpoint), "fold": args.fold, "n_folds": args.n_folds})
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    quantiles = [float(value) for value in args.quantiles.split(",")]
    selected = select_quantile_rows(all_rows, quantiles)
    save_probability_panel(selected, all_plot_data, args.out_dir / "probability_modes_by_quantile.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
