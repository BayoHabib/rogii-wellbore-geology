#!/usr/bin/env python3
"""Evaluate branch-aware spline regression on matcher top-k TVT clouds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.evaluate_typewell_reconstruction_real import load_model, make_real_case  # noqa: E402
from models.topk_trajectory_regression import (  # noqa: E402
    TopKTrajectoryRegressionConfig,
    fit_topk_trajectory,
)
from models.typewell_matching_image import build_matching_image_torch  # noqa: E402


def parse_float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-controls", type=int, default=48)
    parser.add_argument("--sigma-grid", type=parse_float_list, default=parse_float_list("1,2,4,8"))
    parser.add_argument(
        "--smoothness-grid", type=parse_float_list, default=parse_float_list("0.1,1,10,100")
    )
    parser.add_argument("--calibration-percent", type=int, default=35)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def numeric_batch(cases: list[dict[str, object]], name: str, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.stack([np.asarray(case[name]) for case in cases])).to(
        device, non_blocking=True
    )


@torch.inference_mode()
def extract_clouds(
    model: torch.nn.Module,
    cases: list[dict[str, object]],
    device: torch.device,
    batch_size: int,
    top_k: int,
) -> list[dict[str, object]]:
    clouds: list[dict[str, object]] = []
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    for start in range(0, len(cases), batch_size):
        batch = cases[start : start + batch_size]
        h_gr = numeric_batch(batch, "h_gr", device)
        t_gr = numeric_batch(batch, "t_gr", device)
        visible_position = numeric_batch(batch, "visible_position", device)
        visible_mask = numeric_batch(batch, "visible_mask", device)
        image = build_matching_image_torch(h_gr, t_gr, visible_position, visible_mask)
        if device.type == "cuda":
            image = image.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(image)
        logits = logits.float()
        probabilities = torch.softmax(logits, dim=-1)
        index = torch.arange(logits.shape[-1], device=device, dtype=torch.float32)
        expected_index = torch.sum(probabilities * index[None, None], dim=-1)
        top_values, top_indices = torch.topk(logits, k=top_k, dim=-1)
        for batch_index, case in enumerate(batch):
            tvt_grid = np.asarray(case["tvt_grid"], dtype=np.float64)
            expected_tvt = np.interp(
                expected_index[batch_index].cpu().numpy(), np.arange(len(tvt_grid)), tvt_grid
            )
            candidate_index = top_indices[batch_index].cpu().numpy()
            candidate_tvt = tvt_grid[candidate_index]
            visible = np.asarray(case["visible_mask"], dtype=bool)
            visible_tvt = np.interp(
                np.asarray(case["visible_position"]), np.arange(len(tvt_grid)), tvt_grid
            )
            clouds.append(
                {
                    "well_id": str(case["well_id"]),
                    "md": np.asarray(case["md"], dtype=np.float64),
                    "true_tvt": np.asarray(case["true_tvt"], dtype=np.float64),
                    "future_mask": np.asarray(case["future_mask"], dtype=bool),
                    "visible_mask": visible,
                    "visible_tvt": visible_tvt,
                    "expected_tvt": expected_tvt,
                    "candidate_tvt": candidate_tvt,
                    "candidate_logits": top_values[batch_index].cpu().numpy(),
                }
            )
    return clouds


def split_name(well_id: str, calibration_percent: int) -> str:
    value = int(hashlib.sha1(well_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "calibration" if value < calibration_percent else "evaluation"


def fit_cloud(
    cloud: dict[str, object], config: TopKTrajectoryRegressionConfig
) -> tuple[np.ndarray, str, float]:
    result = fit_topk_trajectory(
        np.asarray(cloud["md"]),
        np.asarray(cloud["candidate_tvt"]),
        np.asarray(cloud["candidate_logits"]),
        np.asarray(cloud["visible_mask"]),
        np.asarray(cloud["visible_tvt"]),
        config,
    )
    return result.path, result.start, result.objective


def error_metrics(path: np.ndarray, cloud: dict[str, object]) -> tuple[float, float]:
    future = np.asarray(cloud["future_mask"], dtype=bool)
    error = np.asarray(path)[future] - np.asarray(cloud["true_tvt"])[future]
    return float(np.sqrt(np.mean(error**2))), float(np.mean(error))


def pooled_rmse(values: list[tuple[float, int]]) -> float:
    return float(
        np.sqrt(
            sum(rmse**2 * count for rmse, count in values)
            / max(sum(count for _, count in values), 1)
        )
    )


def evaluate_config(
    clouds: list[dict[str, object]], config: TopKTrajectoryRegressionConfig
) -> tuple[float, list[tuple[str, float]]]:
    weighted: list[tuple[float, int]] = []
    per_well: list[tuple[str, float]] = []
    for cloud in clouds:
        path, _, _ = fit_cloud(cloud, config)
        rmse, _ = error_metrics(path, cloud)
        count = int(np.asarray(cloud["future_mask"]).sum())
        weighted.append((rmse, count))
        per_well.append((str(cloud["well_id"]), rmse))
    return pooled_rmse(weighted), per_well


def summarize(rows: list[dict[str, object]], split: str) -> dict[str, float | int]:
    selected = [row for row in rows if row["split"] == split]
    weights = [int(row["future_samples"]) for row in selected]
    result: dict[str, float | int] = {"n_wells": len(selected), "future_samples": sum(weights)}
    for name in ("expected", "regression", "oracle_topk"):
        rmse = [(float(row[f"{name}_rmse_ft"]), int(row["future_samples"])) for row in selected]
        result[f"pooled_{name}_rmse_ft"] = pooled_rmse(rmse)
        result[f"median_well_{name}_rmse_ft"] = float(
            np.median([float(row[f"{name}_rmse_ft"]) for row in selected])
        )
    result["improved_wells_fraction"] = float(
        np.mean(
            [float(row["regression_rmse_ft"]) < float(row["expected_rmse_ft"]) for row in selected]
        )
    )
    return result


def plot_grid_search(rows: list[dict[str, float]], output: Path) -> None:
    sigma = sorted({float(row["sigma_ft"]) for row in rows})
    smoothness = sorted({float(row["smoothness"]) for row in rows})
    matrix = np.full((len(sigma), len(smoothness)), np.nan)
    for row in rows:
        matrix[sigma.index(float(row["sigma_ft"])), smoothness.index(float(row["smoothness"]))] = float(
            row["calibration_rmse_ft"]
        )
    fig, ax = plt.subplots(figsize=(8, 5.5), constrained_layout=True)
    image = ax.imshow(matrix, cmap="viridis_r", aspect="auto")
    for i in range(len(sigma)):
        for j in range(len(smoothness)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white")
    ax.set_xticks(range(len(smoothness)), [f"{value:g}" for value in smoothness])
    ax.set_yticks(range(len(sigma)), [f"{value:g}" for value in sigma])
    ax.set_xlabel("Regularisation de courbure")
    ax.set_ylabel("Sigma d'affectation (ft)")
    ax.set_title("Calibration de la regression sur nuage top-k: RMSE TVT (ft)")
    fig.colorbar(image, ax=ax, label="RMSE pooled calibration (ft)")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_baseline_comparison(rows: list[dict[str, object]], output: Path) -> None:
    evaluation = [row for row in rows if row["split"] == "evaluation"]
    x = np.asarray([float(row["expected_rmse_ft"]) for row in evaluation])
    y = np.asarray([float(row["regression_rmse_ft"]) for row in evaluation])
    limit = max(float(x.max()), float(y.max())) * 1.05
    fig, ax = plt.subplots(figsize=(7, 7), constrained_layout=True)
    ax.scatter(x, y, s=24, color="#1769aa", alpha=0.72)
    ax.plot([0, limit], [0, limit], color="black", linestyle="--", linewidth=1.0)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("RMSE esperance actuelle (ft)")
    ax.set_ylabel("RMSE regression top-k (ft)")
    ax.set_title("Evaluation tenue a l'ecart: regression vs esperance")
    ax.grid(color="0.9", linewidth=0.8)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def select_quantiles(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    evaluation = [row for row in rows if row["split"] == "evaluation"]
    values = np.asarray([float(row["expected_rmse_ft"]) for row in evaluation])
    selected: list[dict[str, object]] = []
    used: set[int] = set()
    for quantile in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0):
        target = float(np.quantile(values, quantile))
        order = np.argsort(np.abs(values - target), kind="stable")
        index = next((int(item) for item in order if int(item) not in used), int(order[0]))
        used.add(index)
        row = dict(evaluation[index])
        row["quantile"] = quantile
        selected.append(row)
    return selected


def plot_quantile_paths(
    selected: list[dict[str, object]], cloud_by_id: dict[str, dict[str, object]], output: Path
) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(15, 15.2))
    axes = axes.reshape(-1)
    scatter = None
    for ax, row in zip(axes, selected):
        cloud = cloud_by_id[str(row["well_id"])]
        md = np.asarray(cloud["md"])
        candidates = np.asarray(cloud["candidate_tvt"])
        logits = np.asarray(cloud["candidate_logits"])
        relative = np.clip(logits - logits.max(axis=1, keepdims=True), -5.0, 0.0)
        future = np.asarray(cloud["future_mask"], dtype=bool)
        visible = np.asarray(cloud["visible_mask"], dtype=bool)
        scatter = ax.scatter(
            np.repeat(md[future], candidates.shape[1]),
            candidates[future].reshape(-1),
            c=relative[future].reshape(-1),
            cmap="magma",
            vmin=-5.0,
            vmax=0.0,
            s=2,
            alpha=0.28,
            rasterized=True,
        )
        ax.plot(md, cloud["true_tvt"], color="black", linewidth=1.5, label="TVT vrai")
        ax.plot(md, cloud["expected_tvt"], color="#2774d8", linewidth=1.0, label="esperance")
        ax.plot(md, row["regression_path"], color="#e32636", linewidth=1.1, label="regression")
        if np.any(visible):
            ax.axvline(md[np.flatnonzero(visible)[-1]], color="0.35", linestyle="--", linewidth=1.0)
        ax.set_title(
            f"Q{float(row['quantile']):.2f} | {row['well_id']} | "
            f"{float(row['expected_rmse_ft']):.1f} -> {float(row['regression_rmse_ft']):.1f} ft"
        )
        ax.set_xlabel("MD (ft)")
        ax.set_ylabel("TVT (ft)")
        ax.grid(color="0.92", linewidth=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.45, 0.01), ncol=3, frameon=False)
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.06, top=0.95, hspace=0.42, wspace=0.16)
    if scatter is not None:
        colorbar_axis = fig.add_axes((0.91, 0.12, 0.015, 0.76))
        colorbar = fig.colorbar(scatter, cax=colorbar_axis)
        colorbar.set_label("logit relatif du candidat")
    fig.suptitle("Regression continue dans le nuage top-20", fontsize=15, y=0.982)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_config = json.loads(args.config.read_text(encoding="utf-8"))
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = load_model(args.checkpoint, int(train_config["base"]), float(train_config["dropout"]), device)
    paths = [
        path
        for index, path in enumerate(sorted(args.npz_root.glob("*.npz")))
        if index % args.n_folds == args.fold
    ]
    cases = [
        make_real_case(
            path,
            int(train_config["n_md"]),
            int(train_config["n_tvt"]),
            float(train_config["visible_frac"]),
        )
        for path in paths
    ]
    clouds = extract_clouds(model, cases, device, args.batch_size, args.top_k)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    calibration = [
        cloud
        for cloud in clouds
        if split_name(str(cloud["well_id"]), args.calibration_percent) == "calibration"
    ]
    evaluation = [
        cloud
        for cloud in clouds
        if split_name(str(cloud["well_id"]), args.calibration_percent) == "evaluation"
    ]
    grid_rows: list[dict[str, float]] = []
    best_config: TopKTrajectoryRegressionConfig | None = None
    best_rmse = float("inf")
    for sigma in args.sigma_grid:
        for smoothness in args.smoothness_grid:
            config = TopKTrajectoryRegressionConfig(
                n_controls=args.n_controls,
                sigma_ft=sigma,
                smoothness=smoothness,
            )
            rmse, _ = evaluate_config(calibration, config)
            grid_rows.append(
                {"sigma_ft": sigma, "smoothness": smoothness, "calibration_rmse_ft": rmse}
            )
            print(f"sigma={sigma:g} smoothness={smoothness:g} calibration_rmse={rmse:.3f}", flush=True)
            if rmse < best_rmse:
                best_rmse = rmse
                best_config = config
    assert best_config is not None

    result_rows: list[dict[str, object]] = []
    cloud_by_id = {str(cloud["well_id"]): cloud for cloud in clouds}
    for cloud in clouds:
        regression_path, start, objective = fit_cloud(cloud, best_config)
        expected_rmse, expected_bias = error_metrics(np.asarray(cloud["expected_tvt"]), cloud)
        regression_rmse, regression_bias = error_metrics(regression_path, cloud)
        future = np.asarray(cloud["future_mask"], dtype=bool)
        oracle_error = np.min(
            np.abs(
                np.asarray(cloud["candidate_tvt"])[future]
                - np.asarray(cloud["true_tvt"])[future, None]
            ),
            axis=1,
        )
        result_rows.append(
            {
                "well_id": str(cloud["well_id"]),
                "split": split_name(str(cloud["well_id"]), args.calibration_percent),
                "future_samples": int(future.sum()),
                "expected_rmse_ft": expected_rmse,
                "expected_bias_ft": expected_bias,
                "regression_rmse_ft": regression_rmse,
                "regression_bias_ft": regression_bias,
                "oracle_topk_rmse_ft": float(np.sqrt(np.mean(oracle_error**2))),
                "delta_rmse_ft": regression_rmse - expected_rmse,
                "selected_start": start,
                "objective": objective,
                "regression_path": regression_path,
            }
        )

    csv_rows = [{key: value for key, value in row.items() if key != "regression_path"} for row in result_rows]
    with (args.out_dir / "per_well_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    with (args.out_dir / "calibration_grid.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(grid_rows[0]))
        writer.writeheader()
        writer.writerows(grid_rows)
    summary = {
        "checkpoint": str(args.checkpoint),
        "fold": args.fold,
        "top_k": args.top_k,
        "calibration_percent": args.calibration_percent,
        "best_config": asdict(best_config),
        "calibration": summarize(result_rows, "calibration"),
        "evaluation": summarize(result_rows, "evaluation"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_grid_search(grid_rows, args.out_dir / "calibration_grid.png")
    plot_baseline_comparison(result_rows, args.out_dir / "baseline_vs_regression.png")
    selected = select_quantiles(result_rows)
    plot_quantile_paths(selected, cloud_by_id, args.out_dir / "regression_by_quantile.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
