#!/usr/bin/env python3
"""Compare best and late checkpoints of a masked canonical denoiser run."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import (  # noqa: E402
    CanonicalSignalRealWellDataset,
    split_real_well_fold,
    split_real_well_typewell_grouped_fold,
)
from models.masked_canonical_patch_data import (  # noqa: E402
    build_physical_anchor,
    normalize_xy_to_anchor,
)
from models.masked_canonical_typewell_denoiser import (  # noqa: E402
    MaskedCanonicalDenoiserConfig,
    MaskedCanonicalTypewellDenoiser,
    physical_overlapping_canonical_reconstruction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) < 1.0e-8 or np.std(b) < 1.0e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "q10": float(np.quantile(array, 0.10)),
        "median": float(np.median(array)),
        "q90": float(np.quantile(array, 0.90)),
    }


def load_model(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = MaskedCanonicalDenoiserConfig(**checkpoint["model_config"])
    model = MaskedCanonicalTypewellDenoiser(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def predict(model, cases, device, training_args):
    records = {}
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda" else nullcontext()
    )
    for index, case in enumerate(cases.cases):
        sample = cases[index]
        h = sample["h_gr"].to(device)[None]
        target = sample["clean_gr"].to(device)[None]
        typewell = sample["t_gr"].to(device)[None]
        visible = sample["visible_mask"].to(device)[None]
        md = torch.tensor(np.asarray(case["md"], np.float32), device=device)[None]
        normalized_xy = normalize_xy_to_anchor(
            sample["h_xy"].float(), sample["visible_mask"].float(),
            float(training_args.get("xy_scale_ft", training_args["patch_width_ft"])),
        ).to(device)[None]
        anchor = build_physical_anchor(
            sample["h_gr"], sample["clean_gr"], sample["visible_mask"],
            np.asarray(case["md"], np.float32),
            int(training_args["anchor_samples"]), float(training_args["anchor_width_ft"]),
        )
        with amp:
            output = physical_overlapping_canonical_reconstruction(
                model, md, h, typewell, target * visible, visible,
                anchor[0].to(device)[None], anchor[1].to(device)[None], anchor[2].to(device)[None],
                patch_width_ft=float(training_args["patch_width_ft"]),
                core_width_ft=float(training_args["core_width_ft"]),
                stride_ft=float(training_args["inference_stride_ft"]),
                patch_samples=int(training_args["patch_samples"]),
                window_batch_size=int(training_args["validation_window_batch_size"]),
                return_probabilities=True,
                horizontal_xy=(normalized_xy if model.config.use_xy_geometry else None),
            )
        records[str(case["well_id"])] = {
            "md": md[0].cpu().numpy(),
            "observed": h[0].cpu().numpy(),
            "target": target[0].cpu().numpy(),
            "visible": visible[0].bool().cpu().numpy(),
            "prediction": output["predicted_gr"][0].float().cpu().numpy(),
            "entropy": output["entropy"][0].float().cpu().numpy(),
            "probabilities": output["probabilities"][0].float().cpu().numpy(),
            "true_tvt": np.asarray(case["true_tvt"], dtype=np.float32),
            "tvt_grid": np.asarray(case["tvt_grid"], dtype=np.float32),
        }
    return records


def metrics(record, prediction):
    future = ~record["visible"]
    target = record["target"][future]
    predicted = prediction[future]
    observed = record["observed"][future]
    target_std = max(float(np.std(target)), 1.0e-8)
    result = {
        "rmse": float(np.sqrt(np.mean(np.square(predicted - target)))),
        "baseline_rmse": float(np.sqrt(np.mean(np.square(observed - target)))),
        "correlation": correlation(predicted, target),
        "amplitude_ratio": float(np.std(predicted) / target_std),
        "bias": float(np.mean(predicted - target)),
        "roughness_ratio": float(
            np.mean(np.abs(np.diff(predicted)))
            / max(float(np.mean(np.abs(np.diff(target)))), 1.0e-8)
        ),
        "future_count": int(future.sum()),
    }
    probabilities = record["probabilities"]
    for top_k in (20, 32, 64, 128):
        indices = np.argpartition(
            probabilities, -min(top_k, probabilities.shape[-1]), axis=-1
        )[:, -min(top_k, probabilities.shape[-1]):]
        candidates = record["tvt_grid"][indices]
        distance = np.min(np.abs(candidates - record["true_tvt"][:, None]), axis=-1)
        for tolerance in (1, 2, 5):
            result[f"recall{top_k}_{tolerance}_count"] = int(
                np.sum((distance <= tolerance) & future)
            )
    return result


def save_figure(rows, records, out_dir, epochs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort([row["best_rmse"] for row in rows])
    selected = np.unique(order[np.linspace(0, len(order) - 1, 8).round().astype(int)])
    figure, axes = plt.subplots(len(selected), 1, figsize=(18, 3.0 * len(selected)), squeeze=False)
    for axis_index, row_index in enumerate(selected):
        row = rows[int(row_index)]
        record = records[row["well_id"]]
        axis = axes[axis_index, 0]
        axis.plot(record["md"], record["observed"], color="0.78", lw=0.55, label="GR_h")
        axis.plot(record["md"], record["target"], color="black", lw=1.0, label="GR_clean")
        axis.plot(record["md"], record["best_prediction"], color="#2563eb", lw=0.85, label=f"RMSE e{epochs['best']}")
        axis.plot(record["md"], record["support_prediction"], color="#16a34a", lw=0.75, label=f"support e{epochs['support']}")
        axis.plot(record["md"], record["last_prediction"], color="#dc2626", lw=0.75, label=f"last e{epochs['last']}")
        axis.fill_between(record["md"], -6, 6, where=~record["visible"], color="#dc2626", alpha=0.025)
        axis.set_title(
            f"{row['well_id']} | RMSE {row['best_rmse']:.3f} / "
            f"{row['support_rmse']:.3f} / {row['last_rmse']:.3f}"
        )
        axis.legend(fontsize=7, ncol=4)
    figure.tight_layout()
    figure.savefig(out_dir / "checkpoint_comparison_fixed_wells.png", dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    best_model, best_checkpoint = load_model(args.run_dir / "best_rmse_model.pt", device)
    support_model, support_checkpoint = load_model(args.run_dir / "best_support_model.pt", device)
    last_model, last_checkpoint = load_model(args.run_dir / "last_model.pt", device)
    training_args = best_checkpoint["training_args"]
    paths = sorted(args.npz_root.glob("*.npz"))
    if training_args.get("split_mode", "well") == "typewell-exact":
        _, validation_paths = split_real_well_typewell_grouped_fold(
            paths, int(training_args["fold"]), int(training_args["n_folds"]),
            int(training_args.get("split_seed", training_args["seed"])),
        )
    else:
        _, validation_paths = split_real_well_fold(
            paths, int(training_args["fold"]), int(training_args["n_folds"])
        )
    cases = CanonicalSignalRealWellDataset(
        validation_paths, int(training_args["n_md"]), int(training_args["n_tvt"]),
        float(training_args["visible_frac"]), 1, False, int(training_args["seed"]),
    )
    best = predict(best_model, cases, device, training_args)
    support = predict(support_model, cases, device, training_args)
    last = predict(last_model, cases, device, training_args)
    rows = []
    for well_id in sorted(best):
        best_metrics = metrics(best[well_id], best[well_id]["prediction"])
        support_metrics = metrics(support[well_id], support[well_id]["prediction"])
        last_metrics = metrics(last[well_id], last[well_id]["prediction"])
        rows.append({
            "well_id": well_id,
            **{f"best_{key}": value for key, value in best_metrics.items()},
            **{f"support_{key}": value for key, value in support_metrics.items()},
            **{f"last_{key}": value for key, value in last_metrics.items()},
            "rmse_delta": last_metrics["rmse"] - best_metrics["rmse"],
            "support_rmse_delta": support_metrics["rmse"] - best_metrics["rmse"],
        })
        best[well_id]["best_prediction"] = best[well_id]["prediction"]
        best[well_id]["support_prediction"] = support[well_id]["prediction"]
        best[well_id]["last_prediction"] = last[well_id]["prediction"]
    summary = {
        "best_epoch": int(best_checkpoint["epoch"]),
        "support_epoch": int(support_checkpoint["epoch"]),
        "last_epoch": int(last_checkpoint["epoch"]),
        "validation_wells": len(rows),
        "wells_deteriorated": int(sum(row["rmse_delta"] > 0 for row in rows)),
        "wells_improved": int(sum(row["rmse_delta"] < 0 for row in rows)),
        "rmse_delta": quantiles([row["rmse_delta"] for row in rows]),
        "best_amplitude_ratio": quantiles([row["best_amplitude_ratio"] for row in rows]),
        "support_amplitude_ratio": quantiles([row["support_amplitude_ratio"] for row in rows]),
        "last_amplitude_ratio": quantiles([row["last_amplitude_ratio"] for row in rows]),
        "best_correlation": quantiles([row["best_correlation"] for row in rows]),
        "support_correlation": quantiles([row["support_correlation"] for row in rows]),
        "last_correlation": quantiles([row["last_correlation"] for row in rows]),
        "best_roughness_ratio": quantiles([row["best_roughness_ratio"] for row in rows]),
        "support_roughness_ratio": quantiles([row["support_roughness_ratio"] for row in rows]),
        "last_roughness_ratio": quantiles([row["last_roughness_ratio"] for row in rows]),
        "largest_deteriorations": sorted(rows, key=lambda row: row["rmse_delta"], reverse=True)[:10],
    }
    for checkpoint_name in ("best", "support", "last"):
        total = sum(int(row[f"{checkpoint_name}_future_count"]) for row in rows)
        for top_k in (20, 32, 64, 128):
            for tolerance in (1, 2, 5):
                count_key = f"{checkpoint_name}_recall{top_k}_{tolerance}_count"
                summary[f"{checkpoint_name}_recall{top_k}_{tolerance}ft"] = (
                    sum(int(row[count_key]) for row in rows) / max(total, 1)
                )
    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_figure(
        rows,
        best,
        args.out_dir,
        {
            "best": int(best_checkpoint["epoch"]),
            "support": int(support_checkpoint["epoch"]),
            "last": int(last_checkpoint["epoch"]),
        },
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
