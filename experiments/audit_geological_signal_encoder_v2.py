#!/usr/bin/env python3
"""Audit a candidate-conditioned geological encoder checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geological_encoder_debug import _draw_lines  # noqa: E402
from experiments.train_geological_signal_encoder import load_grouped_typewells  # noqa: E402
from models.geological_encoder_hybrid_data import build_cached_geological_batches  # noqa: E402
from models.geological_encoder_pretraining_v2 import (  # noqa: E402
    CandidateConditionedGeologicalPretrainer,
)
from models.geological_encoder_pretraining_v3 import (  # noqa: E402
    SparseIdentityGeologicalPretrainer,
)
from models.geological_signal_encoder import (  # noqa: E402
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.synthetic_typewell_scenarios import (  # noqa: E402
    FAMILY_NAMES,
    load_scenario_bank,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def masked_rmse(error: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(
        (error.square() * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
        + 1.0e-8
    )


def summarize(rows: list[dict[str, float]], label: str) -> dict[str, object]:
    keys = (
        "input_rmse",
        "reconstruction_rmse",
        "gain",
        "event_rmse",
        "quiet_rmse",
        "derivative_rmse",
        "derivative_energy_ratio",
        "segment_correct",
        "local_accuracy",
        "segment_rank",
        "segment_margin",
        "segment_confidence",
        "local_true_probability",
        "local_entropy",
        "identity_fraction",
        "soft_fraction",
        "sparse_fraction",
        "sparse_support",
    )
    result: dict[str, object] = {"label": label, "count": len(rows)}
    for key in keys:
        if key not in rows[0]:
            continue
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        result[key] = {
            "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "p90": float(np.quantile(values, 0.90)),
        }
    return result


def calibration(rows: list[dict[str, float]]) -> dict[str, object]:
    confidence = np.asarray([row["segment_confidence"] for row in rows])
    correct = np.asarray([row["segment_correct"] for row in rows])
    bins: list[dict[str, float]] = []
    expected_error = 0.0
    for index in range(10):
        low, high = index / 10.0, (index + 1) / 10.0
        selected = (confidence >= low) & (
            confidence <= high if index == 9 else confidence < high
        )
        count = int(selected.sum())
        if not count:
            continue
        mean_confidence = float(confidence[selected].mean())
        accuracy = float(correct[selected].mean())
        expected_error += count / max(len(rows), 1) * abs(mean_confidence - accuracy)
        bins.append(
            {
                "low": low,
                "high": high,
                "count": count,
                "confidence": mean_confidence,
                "accuracy": accuracy,
            }
        )
    return {"expected_calibration_error": expected_error, "bins": bins}


def save_quantile_panel(
    rows: list[dict[str, float]],
    signals: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    path: Path,
) -> None:
    errors = np.asarray([row["reconstruction_rmse"] for row in rows])
    quantiles = (0.05, 0.25, 0.50, 0.75, 0.90, 0.99)
    order = np.argsort(errors)
    indices = [int(order[min(round(q * (len(order) - 1)), len(order) - 1)]) for q in quantiles]
    row_height, width = 230, 1200
    canvas = Image.new("RGB", (width, 30 + row_height * len(indices)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Quantiles de RMSE reconstruction", fill=(20, 22, 26))
    for row_index, (quantile, index) in enumerate(zip(quantiles, indices)):
        top = 30 + row_index * row_height
        observed, target, reconstruction = signals[index]
        item = rows[index]
        title = (
            f"q={quantile:.2f} family={FAMILY_NAMES[int(item['family_id'])]} "
            f"recon={item['reconstruction_rmse']:.3f} input={item['input_rmse']:.3f} "
            f"rank={item['segment_rank']:.0f} local={item['local_accuracy']:.2f}"
        )
        _draw_lines(
            draw,
            (5, top, width - 5, top + row_height - 8),
            [
                (observed, (35, 135, 105), "GR_h"),
                (target, (25, 28, 32), "GR_clean"),
                (reconstruction, (205, 70, 60), "GR_recon"),
            ],
            title,
        )
    canvas.save(path)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    run = checkpoint["run_config"]
    typewell_dir = Path(run["typewell_dir"])
    scenario_path = Path(run["scenario_bank"])
    _, validation_typewells, inventory = load_grouped_typewells(
        typewell_dir,
        float(run["validation_fraction"]),
        run["max_typewells"],
        int(run["seed"]),
    )
    bank = load_scenario_bank(scenario_path)
    batches = build_cached_geological_batches(
        validation_typewells,
        bank,
        batches=args.batches,
        batch_size=args.batch_size,
        window_points=int(run["window_points"]),
        window_length_ft=float(run["window_length_ft"]),
        offset_ft=tuple(run["offset_ft"]),
        offset_count=len(run["offset_ft"]),
        seed=int(run["seed"]) + 99_991,
        pin_memory=device.type == "cuda",
    )
    config = GeologicalSignalEncoderConfig(**checkpoint["encoder_config"])
    if run.get("architecture") == "v3":
        model = SparseIdentityGeologicalPretrainer(
            GeologicalSignalEncoder(config)
        ).to(device)
    else:
        model = CandidateConditionedGeologicalPretrainer(
            GeologicalSignalEncoder(config)
        ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    rows: list[dict[str, float]] = []
    signals: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    predicted_candidates = np.zeros(1 + len(run["offset_ft"]), dtype=np.int64)
    for cpu_batch in batches:
        batch = {name: value.to(device, non_blocking=True) for name, value in cpu_batch.items()}
        output = model(batch)
        mask = batch["horizontal_mask"] & batch["canonical_mask"]
        observed = batch["horizontal"][:, 0].float()
        target = batch["canonical"][:, 0].float()
        reconstruction = output["reconstruction"].float()
        input_rmse = masked_rmse(observed - target, mask)
        reconstruction_rmse = masked_rmse(reconstruction - target, mask)

        derivative_mask = mask[:, 1:] & mask[:, :-1]
        target_derivative = target[:, 1:] - target[:, :-1]
        reconstruction_derivative = reconstruction[:, 1:] - reconstruction[:, :-1]
        derivative_rmse = masked_rmse(
            reconstruction_derivative - target_derivative, derivative_mask
        )
        derivative_scale = torch.nanquantile(
            target_derivative.abs().masked_fill(~derivative_mask, torch.nan),
            0.75,
            dim=-1,
            keepdim=True,
        )
        event_d = derivative_mask & (target_derivative.abs() >= derivative_scale)
        quiet_d = derivative_mask & (target_derivative.abs() <= torch.nanmedian(
            target_derivative.abs().masked_fill(~derivative_mask, torch.nan),
            dim=-1,
            keepdim=True,
        ).values)
        event_mask = torch.zeros_like(mask)
        quiet_mask = torch.zeros_like(mask)
        event_mask[:, 1:] = event_d
        quiet_mask[:, 1:] = quiet_d
        event_rmse = masked_rmse(reconstruction - target, event_mask)
        quiet_rmse = masked_rmse(reconstruction - target, quiet_mask)
        derivative_energy_ratio = (
            (reconstruction_derivative.square() * derivative_mask).sum(dim=-1)
            / (target_derivative.square() * derivative_mask).sum(dim=-1).clamp_min(1.0e-8)
        )

        segment_probability = torch.softmax(output["segment_logits"].float(), dim=1)
        segment_prediction = segment_probability.argmax(dim=1)
        predicted_candidates += torch.bincount(
            segment_prediction.cpu(), minlength=len(predicted_candidates)
        ).numpy()
        segment_rank = 1 + (
            output["segment_logits"][:, 1:] > output["segment_logits"][:, :1]
        ).sum(dim=1)
        segment_margin = output["segment_logits"][:, 0] - output["segment_logits"][:, 1:].max(dim=1).values
        local_probability = output["local_probabilities"].float()
        local_prediction = local_probability.argmax(dim=1)
        local_accuracy = ((local_prediction == 0) & mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
        local_true_probability = (
            local_probability[:, 0] * mask
        ).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
        entropy = -(local_probability.clamp_min(1.0e-8).log() * local_probability).sum(dim=1)
        entropy = (entropy * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
        if "candidate_gate" in output:
            identity_fraction = (
                (1.0 - output["candidate_gate"].float()) * mask
            ).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
            sparse_support = (
                (output["local_probabilities"] > 1.0e-6).sum(dim=1).float() * mask
            ).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
            if "readout_weights" in output:
                soft_fraction = (
                    output["readout_weights"][:, 1].float() * mask
                ).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
                sparse_fraction = (
                    output["readout_weights"][:, 2].float() * mask
                ).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)
            else:
                soft_fraction = None
                sparse_fraction = None
        else:
            identity_fraction = None
            sparse_support = None
            soft_fraction = None
            sparse_fraction = None

        for index in range(target.shape[0]):
            row = {
                    "family_id": float(batch["family_id"][index]),
                    "input_rmse": float(input_rmse[index]),
                    "reconstruction_rmse": float(reconstruction_rmse[index]),
                    "gain": float(input_rmse[index] - reconstruction_rmse[index]),
                    "event_rmse": float(event_rmse[index]),
                    "quiet_rmse": float(quiet_rmse[index]),
                    "derivative_rmse": float(derivative_rmse[index]),
                    "derivative_energy_ratio": float(derivative_energy_ratio[index]),
                    "segment_correct": float(segment_prediction[index] == 0),
                    "local_accuracy": float(local_accuracy[index]),
                    "segment_rank": float(segment_rank[index]),
                    "segment_margin": float(segment_margin[index]),
                    "segment_confidence": float(segment_probability[index].max()),
                    "local_true_probability": float(local_true_probability[index]),
                    "local_entropy": float(entropy[index]),
                }
            if identity_fraction is not None:
                row["identity_fraction"] = float(identity_fraction[index])
                row["sparse_support"] = float(sparse_support[index])
                if soft_fraction is not None:
                    row["soft_fraction"] = float(soft_fraction[index])
                    row["sparse_fraction"] = float(sparse_fraction[index])
            rows.append(row)
            signals.append(
                (
                    observed[index].cpu().numpy(),
                    target[index].cpu().numpy(),
                    reconstruction[index].cpu().numpy(),
                )
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0])
    with (args.out_dir / "per_example.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    by_family = {}
    for family_id, family_name in enumerate(FAMILY_NAMES):
        selected = [row for row in rows if int(row["family_id"]) == family_id]
        if selected:
            by_family[family_name] = summarize(selected, family_name)
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_validation": checkpoint["validation"],
        "inventory": inventory,
        "overall": summarize(rows, "overall"),
        "by_family": by_family,
        "calibration": calibration(rows),
        "predicted_candidate_counts": {
            "true": int(predicted_candidates[0]),
            **{
                f"offset_{float(offset):g}": int(predicted_candidates[index + 1])
                for index, offset in enumerate(run["offset_ft"])
            },
        },
    }
    (args.out_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    save_quantile_panel(rows, signals, args.out_dir / "reconstruction_quantiles.png")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
