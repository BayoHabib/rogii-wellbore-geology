#!/usr/bin/env python3
"""Compare HiFormer similarities from observed GR and reconstructed canonical GR."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import pathlib
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_masked_canonical_denoiser_run import load_model, predict  # noqa: E402
from experiments.inspect_hiformer_v1_similarity_matrices import (  # noqa: E402
    forward_well,
    load_fold_model,
)
from experiments.train_hiformer_gr_typewell_oof import (  # noqa: E402
    fold_wells,
    list_wells,
    load_well,
    robust_z,
)
from models.canonical_signal_data import CanonicalSignalRealWellDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hiformer-checkpoint", type=Path, required=True)
    parser.add_argument("--denoiser-checkpoint", type=Path, required=True)
    parser.add_argument("--denoiser-metrics", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument(
        "--raw-data-dir",
        type=Path,
        default=ROOT / "data/raw/rogii-wellbore-geology-prediction",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quantiles", default="0,0.25,0.5,0.75,0.9,1")
    return parser.parse_args()


def select_common_oof_wells(
    metrics_path: Path, raw_data_dir: Path, quantiles: list[float]
) -> list[dict[str, float | str]]:
    metrics = pd.read_csv(metrics_path).sort_values("best_rmse").reset_index(drop=True)
    _, hiformer_validation = fold_wells(list_wells(raw_data_dir), 5, 0)
    common = metrics[metrics["well_id"].isin(hiformer_validation)].copy()
    if common.empty:
        raise ValueError("no common OOF wells between denoiser and HiFormer fold 0")
    errors = common["best_rmse"].to_numpy(float)
    selected: list[dict[str, float | str]] = []
    used: set[int] = set()
    for quantile in quantiles:
        target = float(np.quantile(errors, quantile))
        candidates = np.argsort(np.abs(errors - target))
        index = next(int(i) for i in candidates if int(i) not in used)
        used.add(index)
        row = common.iloc[index]
        selected.append(
            {
                "quantile": float(quantile),
                "well_id": str(row["well_id"]),
                "denoiser_rmse": float(row["best_rmse"]),
            }
        )
    return selected


def matching_metrics(
    probability: np.ndarray,
    expected: np.ndarray,
    argmax: np.ndarray,
    well: dict,
) -> dict[str, float]:
    true = np.asarray(well["true_tvt"], dtype=float)
    grid = np.asarray(well["tvt_type"], dtype=float)
    mask = np.asarray(well["eval_mask"], dtype=bool) & np.isfinite(true)
    result = {
        "expected_rmse_ft": float(np.sqrt(np.mean(np.square(expected[mask] - true[mask])))),
        "argmax_rmse_ft": float(np.sqrt(np.mean(np.square(argmax[mask] - true[mask])))),
    }
    nearest = np.abs(grid[None] - true[:, None]).argmin(axis=1)
    true_scores = probability[np.arange(len(true)), nearest]
    result["true_rank_median"] = float(
        np.median((probability <= true_scores[:, None]).mean(axis=1)[mask])
    )
    for top_k in (20, 64):
        k = min(top_k, probability.shape[1])
        indices = np.argpartition(probability, -k, axis=1)[:, -k:]
        distance = np.min(np.abs(grid[indices] - true[:, None]), axis=1)
        result[f"recall{top_k}_5ft"] = float(np.mean(distance[mask] <= 5.0))
    return result


def save_figure(rows: list[dict], records: dict[str, dict], destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        len(rows), 4, figsize=(25, 3.8 * len(rows)), squeeze=False,
        gridspec_kw={"width_ratios": [1.15, 1.0, 1.0, 1.0]},
    )
    for row_index, row in enumerate(rows):
        data = records[str(row["well_id"])]
        well = data["well"]
        md = well["md"]
        tvt = well["tvt_type"]
        support = data["support"]

        signal_axis = axes[row_index, 0]
        signal_axis.plot(md, data["raw_gr_channel"], color="0.55", lw=0.65, label="GR_h")
        signal_axis.plot(md[support], data["clean_channel"][support], color="black", lw=0.9, label="GR_clean")
        signal_axis.plot(md[support], data["reconstructed_channel"][support], color="#2563eb", lw=0.85, label="GR_recons")
        signal_axis.set_title(
            f"Q{float(row['quantile']):.2f} | {row['well_id']} | denoiser RMSE={float(row['denoiser_rmse']):.3f}"
        )
        signal_axis.set_xlabel("MD (ft)")
        signal_axis.legend(fontsize=7, ncol=3)

        matrices = (
            (data["raw_scores"], "HiFormer avec GR_h", data["raw_expected"]),
            (data["reconstructed_scores"], "HiFormer avec GR_recons", data["reconstructed_expected"]),
        )
        shared = np.concatenate([item[0].ravel() for item in matrices])
        vmin, vmax = np.percentile(shared[np.isfinite(shared)], [2, 98])
        for column, (matrix, title, expected) in enumerate(matrices, start=1):
            axis = axes[row_index, column]
            axis.imshow(
                matrix.T, origin="lower", aspect="auto",
                extent=[md[0], md[-1], tvt[0], tvt[-1]],
                cmap="magma", vmin=vmin, vmax=vmax, interpolation="nearest",
            )
            axis.plot(md, well["true_tvt"], color="#22d3ee", lw=0.9, label="TVT vrai")
            axis.plot(md, expected, color="white", lw=0.65, alpha=0.85, label="esperance")
            metric = data["raw_metrics"] if column == 1 else data["reconstructed_metrics"]
            axis.set_title(
                f"{title} | R20@5={metric['recall20_5ft']:.3f} | "
                f"R64@5={metric['recall64_5ft']:.3f}"
            )
            axis.set_xlabel("MD (ft)")
            axis.set_ylabel("TVT (ft)")

        difference = data["reconstructed_scores"] - data["raw_scores"]
        bound = max(float(np.percentile(np.abs(difference), 98)), 1.0e-6)
        diff_axis = axes[row_index, 3]
        diff_axis.imshow(
            difference.T, origin="lower", aspect="auto",
            extent=[md[0], md[-1], tvt[0], tvt[-1]],
            cmap="coolwarm", vmin=-bound, vmax=bound, interpolation="nearest",
        )
        diff_axis.plot(md, well["true_tvt"], color="black", lw=0.9)
        diff_axis.set_title("Delta similarite = GR_recons - GR_h")
        diff_axis.set_xlabel("MD (ft)")
        diff_axis.set_ylabel("TVT (ft)")

    figure.suptitle(
        "HiFormer original fold 0: effet du GR reconstruit sur la matrice MD x TVT",
        fontsize=15, y=0.998,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.988))
    figure.savefig(destination, dpi=170)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        # The RunPod checkpoint stores argparse Paths as PosixPath instances.
        pathlib.PosixPath = pathlib.WindowsPath
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    quantiles = [float(value) for value in args.quantiles.split(",")]
    selected = select_common_oof_wells(args.denoiser_metrics, args.raw_data_dir, quantiles)

    denoiser, denoiser_checkpoint = load_model(args.denoiser_checkpoint, device)
    training_args = denoiser_checkpoint["training_args"]
    selected_paths = [args.npz_root / f"{row['well_id']}.npz" for row in selected]
    denoiser_cases = CanonicalSignalRealWellDataset(
        selected_paths,
        int(training_args["n_md"]), int(training_args["n_tvt"]),
        float(training_args["visible_frac"]), 1, False, int(training_args["seed"]),
    )
    denoised = predict(denoiser, denoiser_cases, device, training_args)
    hiformer, _ = load_fold_model(args.hiformer_checkpoint, device)

    records: dict[str, dict] = {}
    output_rows: list[dict] = []
    for row in selected:
        well_id = str(row["well_id"])
        well = load_well(args.raw_data_dir, well_id, "train")
        reconstruction = denoised[well_id]
        support = (
            (well["md"] >= reconstruction["md"][0])
            & (well["md"] <= reconstruction["md"][-1])
        )
        reconstructed = np.interp(
            well["md"], reconstruction["md"], reconstruction["prediction"]
        ).astype(np.float32)
        clean = np.interp(
            well["md"], reconstruction["md"], reconstruction["target"]
        ).astype(np.float32)
        reconstructed_channel = robust_z(reconstructed)
        clean_channel = robust_z(clean)

        reconstructed_well = dict(well)
        reconstructed_well["horizontal_x"] = well["horizontal_x"].copy()
        reconstructed_well["horizontal_x"][0, support] = reconstructed_channel[support]

        raw_result = forward_well(hiformer, well, device)
        reconstructed_result = forward_well(hiformer, reconstructed_well, device)
        raw_metrics = matching_metrics(raw_result[2], raw_result[3], raw_result[4], well)
        reconstructed_metrics = matching_metrics(
            reconstructed_result[2], reconstructed_result[3], reconstructed_result[4], well
        )
        output_row = {
            **row,
            **{f"raw_{key}": value for key, value in raw_metrics.items()},
            **{f"reconstructed_{key}": value for key, value in reconstructed_metrics.items()},
        }
        output_rows.append(output_row)
        records[well_id] = {
            "well": well,
            "support": support,
            "raw_gr_channel": well["horizontal_x"][0],
            "clean_channel": clean_channel,
            "reconstructed_channel": reconstructed_channel,
            "raw_scores": raw_result[1],
            "raw_expected": raw_result[3],
            "raw_metrics": raw_metrics,
            "reconstructed_scores": reconstructed_result[1],
            "reconstructed_expected": reconstructed_result[3],
            "reconstructed_metrics": reconstructed_metrics,
        }

    save_figure(output_rows, records, args.out_dir / "hiformer_grh_vs_grrecons_similarity.png")
    with (args.out_dir / "per_well_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    summary = {
        "hiformer_checkpoint": str(args.hiformer_checkpoint),
        "denoiser_checkpoint": str(args.denoiser_checkpoint),
        "selection": "intersection of denoiser validation and HiFormer fold-0 validation",
        "wells": output_rows,
        "mean": {
            key: float(np.mean([float(row[key]) for row in output_rows]))
            for key in (
                "raw_expected_rmse_ft", "reconstructed_expected_rmse_ft",
                "raw_recall20_5ft", "reconstructed_recall20_5ft",
                "raw_recall64_5ft", "reconstructed_recall64_5ft",
            )
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
