#!/usr/bin/env python3
"""Evaluate pointwise Typewell candidate readout from a canonical GR denoiser."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import (  # noqa: E402
    CanonicalSignalRealWellDataset,
    split_real_well_fold,
)
from models.canonical_signal_denoiser import (  # noqa: E402
    CanonicalSignalDenoiser,
    CanonicalSignalDenoiserConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--report-k", type=int, nargs="+", default=[1, 5, 20])
    parser.add_argument("--figure-count", type=int, default=6)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def make_dataset(paths: list[Path], args: argparse.Namespace) -> CanonicalSignalRealWellDataset:
    return CanonicalSignalRealWellDataset(
        paths=paths,
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        repeats=1,
        generate_synthetic_variants=False,
        seed=9917,
    )


def candidate_readout(
    signal: torch.Tensor, typewell: torch.Tensor, tvt_grid: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return top-k TVT candidates and their absolute GR mismatch."""
    cost = (signal[:, :, None].float() - typewell[:, None, :].float()).abs()
    mismatch, indices = torch.topk(cost, k=min(top_k, cost.shape[-1]), dim=-1, largest=False)
    candidates = torch.gather(tvt_grid[:, None, :].expand(-1, signal.shape[1], -1), 2, indices)
    return candidates, mismatch


def readout_metrics(
    candidates: np.ndarray,
    true_tvt: np.ndarray,
    future: np.ndarray,
    report_k: list[int],
) -> dict[str, float]:
    distance = np.abs(candidates - true_tvt[:, None])
    selected = candidates[:, 0]
    selected_error = selected[future] - true_tvt[future]
    result = {
        "top1_rmse_ft": float(np.sqrt(np.mean(selected_error**2))),
        "top1_mae_ft": float(np.mean(np.abs(selected_error))),
    }
    for top_k in sorted(set(int(value) for value in report_k)):
        count = min(top_k, candidates.shape[1])
        oracle_distance = distance[:, :count].min(axis=1)[future]
        result[f"oracle_top{top_k}_rmse_ft"] = float(np.sqrt(np.mean(oracle_distance**2)))
        for tolerance in (1.0, 2.0, 5.0):
            result[f"recall_top{top_k}_{int(tolerance)}ft"] = float(np.mean(oracle_distance <= tolerance))
    return result


def pooled_summary(rows: list[dict[str, object]], report_k: list[int]) -> dict[str, object]:
    families = ("raw", "predicted", "clear")
    metrics = ["top1_rmse_ft"]
    for top_k in sorted(set(int(value) for value in report_k)):
        metrics.extend(
            [
                f"oracle_top{top_k}_rmse_ft",
                f"recall_top{top_k}_2ft",
                f"recall_top{top_k}_5ft",
            ]
        )
    summary: dict[str, object] = {"validation_wells": len(rows)}
    for family in families:
        summary[family] = {
            metric: {
                "median": float(np.median([row[f"{family}_{metric}"] for row in rows])),
                "mean": float(np.mean([row[f"{family}_{metric}"] for row in rows])),
            }
            for metric in metrics
        }
    summary["median_typewell_grid_step_ft"] = float(
        np.median([row["typewell_grid_step_ft"] for row in rows])
    )
    return summary


def save_figures(records: list[dict[str, object]], out_dir: Path, count: int) -> None:
    if not records or count <= 0:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort([record["row"]["predicted_oracle_top20_rmse_ft"] for record in records])
    selected = np.unique(order[np.linspace(0, len(order) - 1, min(count, len(order))).round().astype(int)])
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for index in selected:
        record = records[int(index)]
        row = record["row"]
        md = record["md"]
        future = record["future"]
        figure, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
        for axis, family, title in zip(
            axes,
            ("raw", "predicted", "clear"),
            ("GR_h", "GR predit", "GR clair oracle"),
        ):
            candidates = record[f"{family}_candidates"]
            mismatch = record[f"{family}_mismatch"]
            for rank in range(min(10, candidates.shape[1])):
                axis.scatter(
                    md[future], candidates[future, rank], c=mismatch[future, rank],
                    cmap="viridis_r", vmin=0.0, vmax=0.5, s=4, alpha=0.45,
                )
            axis.plot(md, record["true_tvt"], color="black", lw=1.2, label="TVT vrai")
            axis.axvline(md[np.flatnonzero(record["visible"])[-1]], color="#d1495b", ls="--", lw=0.8)
            axis.set_ylabel("TVT (ft)")
            axis.set_title(
                f"{title}: top1 RMSE={row[f'{family}_top1_rmse_ft']:.1f} ft, "
                f"oracle top20={row[f'{family}_oracle_top20_rmse_ft']:.1f} ft"
            )
        axes[-1].set_xlabel("MD (ft)")
        figure.suptitle(f"{row['well_id']} | readout pointwise, 10 meilleurs candidats")
        figure.tight_layout()
        figure.savefig(figure_dir / f"{row['well_id']}_readout.png", dpi=150)
        plt.close(figure)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_fold(paths, args.fold, args.n_folds)
    dataset = make_dataset(validation_paths, args)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config_values = dict(checkpoint["model_config"])
    config_values["channels"] = tuple(config_values["channels"])
    model = CanonicalSignalDenoiser(CanonicalSignalDenoiserConfig(**config_values)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    rows: list[dict[str, object]] = []
    records: list[dict[str, object]] = []
    case_offset = 0
    for raw_batch in loader:
        batch = {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in raw_batch.items()
        }
        output = model(
            batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
        )
        signals = {
            "raw": batch["h_gr"],
            "predicted": output["predicted_gr"],
            "clear": batch["clean_gr"],
        }
        batch_size = batch["h_gr"].shape[0]
        cases = dataset.cases[case_offset : case_offset + batch_size]
        tvt_grid = torch.from_numpy(np.stack([np.asarray(case["tvt_grid"]) for case in cases])).to(device)
        readouts = {
            family: candidate_readout(
                signal, batch["t_gr"], tvt_grid, max([args.top_k, *args.report_k])
            )
            for family, signal in signals.items()
        }
        for index, case in enumerate(cases):
            future = np.asarray(case["future_mask"], dtype=bool)
            true_tvt = np.asarray(case["true_tvt"], dtype=np.float32)
            row: dict[str, object] = {
                "well_id": str(case["well_id"]),
                "future_samples": int(future.sum()),
                "typewell_grid_step_ft": float(np.median(np.diff(case["tvt_grid"]))),
            }
            record: dict[str, object] = {
                "row": row,
                "md": np.asarray(case["md"]),
                "future": future,
                "visible": np.asarray(case["visible_mask"], dtype=bool),
                "true_tvt": true_tvt,
            }
            for family, (candidate_tensor, mismatch_tensor) in readouts.items():
                candidates = candidate_tensor[index].cpu().numpy()
                mismatch = mismatch_tensor[index].cpu().numpy()
                row.update(
                    {
                        f"{family}_{key}": value
                        for key, value in readout_metrics(
                            candidates, true_tvt, future, args.report_k
                        ).items()
                    }
                )
                record[f"{family}_candidates"] = candidates
                record[f"{family}_mismatch"] = mismatch
            rows.append(row)
            records.append(record)
        case_offset += batch_size

    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "report_k": sorted(set(args.report_k)),
        **pooled_summary(rows, args.report_k),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_figures(records, args.out_dir, args.figure_count)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
