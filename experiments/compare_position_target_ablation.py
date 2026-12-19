#!/usr/bin/env python3
"""Compare physical candidate recall for position-target ablation runs."""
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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.evaluate_typewell_reconstruction_real import load_model  # noqa: E402
from experiments.run_real_typewell_reconstruction_finetune import (  # noqa: E402
    RealFineTuneDataset,
    numeric_to_device,
    split_fold,
)
from models.typewell_matching_image import build_matching_image_torch  # noqa: E402


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("runs must use NAME=PATH")
    name, path = value.split("=", 1)
    return name, Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--run", action="append", type=parse_run, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--nms-radius-ft", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def nms_candidates(
    logits: torch.Tensor, tvt_grid: torch.Tensor, top_k: int, radius_ft: float
) -> torch.Tensor:
    scores = logits.float().clone()
    grid = tvt_grid[:, None, :]
    selected: list[torch.Tensor] = []
    for _ in range(top_k):
        index = scores.argmax(dim=-1)
        value = tvt_grid.gather(1, index)
        selected.append(value)
        suppress = (grid - value[..., None]).abs() < float(radius_ft)
        scores.masked_fill_(suppress, -torch.inf)
    return torch.stack(selected, dim=-1)


@torch.inference_mode()
def evaluate_run(
    name: str,
    run_dir: Path,
    npz_root: Path,
    device: torch.device,
    top_k: int,
    nms_radius_ft: float,
    batch_size: int,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    paths = sorted(npz_root.glob("*.npz"))
    _, validation_paths = split_fold(paths, int(config["fold"]), int(config["n_folds"]))
    dataset = RealFineTuneDataset(
        validation_paths,
        n_md=int(config["n_md"]),
        n_tvt=int(config["n_tvt"]),
        visible_frac=float(config["visible_frac"]),
        repeats=1,
        augment=False,
        seed=int(config["seed"]),
        geological_probability=float(config["geological_probability"]),
        layer_gain_std=float(config["layer_gain_std"]),
        layer_offset_std=float(config["layer_offset_std"]),
        tool_probability=float(config["tool_probability"]),
        tool_blur_max=float(config["tool_blur_max"]),
        tool_noise_max=float(config["tool_noise_max"]),
        tool_drift_max=float(config["tool_drift_max"]),
        tool_gap_probability=float(config["tool_gap_probability"]),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=device.type == "cuda")
    model = load_model(run_dir / "best_model.pt", int(config["base"]), float(config["dropout"]), device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    rows: list[dict[str, object]] = []
    total_squared = 0.0
    total_count = 0
    hit_sum = {(k, delta): 0 for k in (1, 3, 5, top_k) for delta in (1.0, 2.0, 5.0)}
    mass_sum = {delta: 0.0 for delta in (1.0, 2.0, 5.0)}
    oracle_squared = {k: 0.0 for k in (1, 3, 5, top_k)}
    for raw_batch in loader:
        batch = numeric_to_device(raw_batch, device)
        image = build_matching_image_torch(
            batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
        )
        if device.type == "cuda":
            image = image.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(image)
        probabilities = torch.softmax(logits.float(), dim=-1)
        fraction = torch.linspace(0.0, 1.0, logits.shape[-1], device=device)[None, :]
        tvt_grid = batch["tvt_min"][:, None] + fraction * (
            batch["tvt_max"] - batch["tvt_min"]
        )[:, None]
        expected = torch.sum(probabilities * tvt_grid[:, None, :], dim=-1)
        candidates = nms_candidates(logits, tvt_grid, top_k, nms_radius_ft)
        future = batch["visible_mask"] < 0.5
        true = batch["true_tvt"].float()
        expected_error = expected - true
        candidate_error = (candidates - true[..., None]).abs()
        total_squared += float(expected_error[future].square().sum())
        total_count += int(future.sum())
        distance = (tvt_grid[:, None, :] - true[..., None]).abs()
        for delta in (1.0, 2.0, 5.0):
            mass_sum[delta] += float((probabilities * (distance <= delta)).sum(dim=-1)[future].sum())
        for k in (1, 3, 5, top_k):
            nearest = candidate_error[..., :k].min(dim=-1).values
            oracle_squared[k] += float(nearest[future].square().sum())
            for delta in (1.0, 2.0, 5.0):
                hit_sum[(k, delta)] += int(((nearest <= delta) & future).sum())
        well_ids = list(raw_batch["well_id"])
        for row_index, well_id in enumerate(well_ids):
            mask = future[row_index]
            nearest = candidate_error[row_index, :, :top_k].min(dim=-1).values
            rows.append(
                {
                    "run": name,
                    "well_id": str(well_id),
                    "future_samples": int(mask.sum()),
                    "expected_rmse_ft": float(torch.sqrt(expected_error[row_index][mask].square().mean())),
                    "coverage_top8_1ft": float((nearest[mask] <= 1.0).float().mean()),
                    "coverage_top8_2ft": float((nearest[mask] <= 2.0).float().mean()),
                    "coverage_top8_5ft": float((nearest[mask] <= 5.0).float().mean()),
                }
            )
    summary: dict[str, object] = {
        "run": name,
        "position_units": config.get("position_units", "bins"),
        "position_sigma_ft": config.get("position_sigma_ft"),
        "position_radius_ft": config.get("position_radius_ft"),
        "n_wells": len(rows),
        "future_samples": total_count,
        "pooled_expected_rmse_ft": math.sqrt(total_squared / max(total_count, 1)),
        "median_well_expected_rmse_ft": float(np.median([float(row["expected_rmse_ft"]) for row in rows])),
    }
    for delta in (1.0, 2.0, 5.0):
        summary[f"probability_mass_within_{delta:g}ft"] = mass_sum[delta] / max(total_count, 1)
    for k in (1, 3, 5, top_k):
        summary[f"oracle_top{k}_rmse_ft"] = math.sqrt(oracle_squared[k] / max(total_count, 1))
        for delta in (1.0, 2.0, 5.0):
            summary[f"recall_top{k}_{delta:g}ft"] = hit_sum[(k, delta)] / max(total_count, 1)
    for delta in (1.0, 2.0, 5.0):
        values = np.asarray([float(row[f"coverage_top8_{delta:g}ft"]) for row in rows])
        summary[f"median_well_coverage_top8_{delta:g}ft"] = float(np.median(values))
        summary[f"p10_well_coverage_top8_{delta:g}ft"] = float(np.quantile(values, 0.1))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary, rows


def plot_summary(summaries: list[dict[str, object]], output: Path) -> None:
    names = [str(item["run"]) for item in summaries]
    metrics = [
        ("pooled_expected_rmse_ft", "Pooled RMSE (ft)", False),
        ("recall_top8_1ft", "Recall top-8 a 1 ft", True),
        ("recall_top8_2ft", "Recall top-8 a 2 ft", True),
        ("recall_top8_5ft", "Recall top-8 a 5 ft", True),
        ("oracle_top8_rmse_ft", "Oracle top-8 RMSE (ft)", False),
        ("probability_mass_within_2ft", "Masse dans +/-2 ft", True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    colors = ["#2463a9", "#20936b", "#cf553f"]
    for ax, (key, title, unit_interval) in zip(axes.reshape(-1), metrics):
        values = [float(item[key]) for item in summaries]
        bars = ax.bar(names, values, color=colors[: len(names)])
        ax.set_title(title)
        if unit_interval:
            ax.set_ylim(0, 1)
        ax.grid(axis="y", color="0.9")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.3f}", ha="center", va="bottom")
    fig.suptitle("Ablation de la cible de position", fontsize=15)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    summaries: list[dict[str, object]] = []
    all_rows: list[dict[str, object]] = []
    for name, run_dir in args.run:
        summary, rows = evaluate_run(
            name, run_dir, args.npz_root, device, args.top_k, args.nms_radius_ft, args.batch_size
        )
        summaries.append(summary)
        all_rows.extend(rows)
        print(json.dumps(summary, indent=2), flush=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    with (args.out_dir / "per_well_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    plot_summary(summaries, args.out_dir / "position_target_comparison.png")


if __name__ == "__main__":
    main()
