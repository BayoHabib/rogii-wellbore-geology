#!/usr/bin/env python3
"""Visual diagnostics for whole-well global PF curve ranking."""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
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

from models.geological_signal_encoder import (  # noqa: E402
    GeologicalSignalEncoder,
    GeologicalSignalEncoderConfig,
)
from models.global_pf_curve_data import (  # noqa: E402
    CachedGlobalCurveBankDataset,
    collate_global_curve_banks,
)
from models.global_pf_curve_ranker import (  # noqa: E402
    GlobalCurveRankerConfig,
    GlobalPFCurveRanker,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--examples", type=int, default=6)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--angle-tiebreak-shortlist",
        type=int,
        help="override checkpoint selection config for a v3 ablation",
    )
    return parser.parse_args()


def _load_model(
    path: Path,
    device: torch.device,
    angle_tiebreak_shortlist: int | None = None,
) -> tuple[GlobalPFCurveRanker, dict]:
    if sys.platform == "win32":
        pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc,assignment]
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    encoder = GeologicalSignalEncoder(
        GeologicalSignalEncoderConfig(**checkpoint["encoder_config"])
    )
    model_payload = dict(checkpoint["model_config"])
    if angle_tiebreak_shortlist is not None:
        model_payload["angle_tiebreak_shortlist"] = angle_tiebreak_shortlist
    model = GlobalPFCurveRanker(encoder, GlobalCurveRankerConfig(**model_payload))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval(), checkpoint


def _move(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(
            device=device,
            dtype=torch.float32 if value.is_floating_point() else value.dtype,
        )
        for key, value in batch.items()
    }


def _example_indices(rows: list[dict[str, object]], count: int) -> list[int]:
    if not rows:
        return []
    order = np.argsort([float(row["selected_error_ft"]) for row in rows])
    positions = np.linspace(0, len(order) - 1, min(max(count, 1), len(order))).round().astype(int)
    return [int(order[position]) for position in positions]


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    model, checkpoint = _load_model(
        args.checkpoint, device, args.angle_tiebreak_shortlist
    )
    dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", args.split, shuffle_candidates=False, cache_wells=2
    )
    rows: list[dict[str, object]] = []
    examples: list[dict[str, np.ndarray | str | int | float]] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        batch = _move(collate_global_curve_banks([sample]), device)
        with torch.inference_mode():
            output = model(batch)
        score = output["score"][0].float().cpu().numpy()
        selection_score = output["selection_score"][0].float().cpu().numpy()
        probability = output["probability"][0].float().cpu().numpy()
        error = sample["candidate_error_ft"].float().numpy()
        raw_selected = int(np.argmax(score))
        selected = int(np.argmax(selection_score))
        oracle = int(np.argmin(error))
        top5 = np.argsort(score)[-min(5, len(score)):][::-1]
        top64 = np.argsort(score)[-min(64, len(score)):][::-1]
        candidate_tvt = sample["candidate_tvt"].float().numpy()
        path_spread = np.ptp(candidate_tvt, axis=0)
        changed = np.flatnonzero(path_spread > 1.0e-4)
        anchor_index = max(int(changed[0]) - 1, 0) if len(changed) else len(path_spread) - 1
        anchor_path = candidate_tvt[0].copy()
        anchor_path[anchor_index + 1:] = anchor_path[anchor_index]
        truth = sample["true_tvt"].float().numpy()
        anchor_error = float(np.sqrt(np.mean((anchor_path - truth) ** 2)))
        diameter = 0.0
        for left in top5:
            for right in top5:
                diameter = max(
                    diameter,
                    float(np.sqrt(np.mean((candidate_tvt[left] - candidate_tvt[right]) ** 2))),
                )
        record = dataset.records[index]
        row = {
            "well_id": str(record.get("well_id", Path(record["file"]).stem)),
            "selected_index": selected,
            "raw_selected_index": raw_selected,
            "oracle_index": oracle,
            "selected_error_ft": float(error[selected]),
            "raw_selected_error_ft": float(error[raw_selected]),
            "oracle_error_ft": float(error[oracle]),
            "anchor_error_ft": anchor_error,
            "kriging_error_ft": float(error[0]),
            "selected_probability": float(probability[selected]),
            "confidence": float(output["confidence"][0]),
            "top5_diameter_rmse_ft": diameter,
            "truth_injected": bool(record.get("truth_injected", False)),
        }
        rows.append(row)
        examples.append(
            {
                **row,
                "md": sample["md"].float().numpy(),
                "truth": truth,
                "paths": candidate_tvt,
                "anchor_path": anchor_path,
                "horizontal": sample["horizontal"][0].float().numpy(),
                "projected": sample["candidates"][:, 0].float().numpy(),
                "score": score,
                "error": error,
                "top5": top5,
                "top64": top64,
                "attention": output["token_attention"][0, selected].float().cpu().numpy(),
                "evidence": output["local_evidence"][0, selected].float().cpu().numpy(),
            }
        )

    selected_indices = _example_indices(rows, args.examples)
    if selected_indices:
        figure, axes = plt.subplots(len(selected_indices), 4, figsize=(22, 4.2 * len(selected_indices)))
        axes = np.asarray(axes).reshape(len(selected_indices), 4)
        for plot_row, example_index in enumerate(selected_indices):
            item = examples[example_index]
            md = np.asarray(item["md"])
            paths = np.asarray(item["paths"])
            selected = int(item["selected_index"])
            oracle = int(item["oracle_index"])
            top64 = np.asarray(item["top64"], dtype=int)
            top64_paths = paths[top64]
            lower, median, upper = np.quantile(top64_paths, (0.10, 0.50, 0.90), axis=0)
            ax = axes[plot_row, 0]
            ax.fill_between(
                md, lower, upper, color="#93c5fd", alpha=0.25, label="top-64 q10-q90"
            )
            ax.plot(md, median, color="#2563eb", lw=0.75, alpha=0.9, label="top-64 median")
            ax.plot(md, np.asarray(item["truth"]), color="black", lw=1.5, label="TVT true")
            ax.plot(
                md, np.asarray(item["anchor_path"]), color="#7c3aed", lw=0.8,
                ls="--", label="anchor hold",
            )
            ax.plot(md, paths[0], color="#f59e0b", lw=0.8, label="kriging")
            ax.plot(md, paths[oracle], color="#16a34a", lw=1.0, label="bank oracle")
            ax.plot(md, paths[selected], color="#dc2626", lw=1.1, label="selected")
            ax.set_ylabel("TVT (ft)")
            ax.set_title(
                f"{item['well_id']} | selected={float(item['selected_error_ft']):.2f} ft | "
                f"oracle={float(item['oracle_error_ft']):.2f} ft | "
                f"anchor={float(item['anchor_error_ft']):.2f} ft"
            )
            ax.legend(fontsize=6.5, ncol=4)

            ax = axes[plot_row, 1]
            ax.plot(md, np.asarray(item["horizontal"]), color="#2563eb", lw=0.8, label="GR_h")
            ax.plot(md, np.asarray(item["projected"])[selected], color="#dc2626", lw=0.8, label="selected projection")
            ax.plot(md, np.asarray(item["projected"])[oracle], color="#16a34a", lw=0.7, label="oracle projection")
            ax.set_ylabel("shared normalized GR")
            ax.legend(fontsize=7)

            ax = axes[plot_row, 2]
            token_md = np.linspace(md[0], md[-1], len(np.asarray(item["attention"])))
            ax.plot(token_md, np.asarray(item["attention"]), color="#7c3aed", label="attention")
            twin = ax.twinx()
            twin.plot(token_md, np.asarray(item["evidence"]), color="#f59e0b", alpha=0.75, label="evidence")
            ax.set_ylabel("attention")
            twin.set_ylabel("local evidence")
            ax.set_title(
                f"confidence={float(item['confidence']):.3f} | top5 diameter="
                f"{float(item['top5_diameter_rmse_ft']):.2f} ft"
            )

            ax = axes[plot_row, 3]
            ax.scatter(np.asarray(item["error"]), np.asarray(item["score"]), s=13, alpha=0.6)
            ax.scatter(
                [float(item["error"][selected])], [float(item["score"][selected])],
                color="#dc2626", s=45, label="selected",
            )
            ax.scatter(
                [float(item["error"][oracle])], [float(item["score"][oracle])],
                color="#16a34a", s=45, label="oracle",
            )
            ax.set_xlabel("candidate TVT RMSE (ft)")
            ax.set_ylabel("global score")
            ax.legend(fontsize=7)
        figure.tight_layout()
        figure.savefig(args.out_dir / "global_curve_ranker_debug.png", dpi=150)
        plt.close(figure)

    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys() if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "wells": len(rows),
        "pooled_selected_rmse_ft": float(
            np.sqrt(np.mean(np.square([row["selected_error_ft"] for row in rows])))
        ) if rows else None,
        "pooled_raw_selected_rmse_ft": float(
            np.sqrt(np.mean(np.square([row["raw_selected_error_ft"] for row in rows])))
        ) if rows else None,
        "pooled_oracle_rmse_ft": float(
            np.sqrt(np.mean(np.square([row["oracle_error_ft"] for row in rows])))
        ) if rows else None,
        "mean_confidence": float(np.mean([row["confidence"] for row in rows])) if rows else None,
        "median_top5_diameter_rmse_ft": float(
            np.median([row["top5_diameter_rmse_ft"] for row in rows])
        ) if rows else None,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
