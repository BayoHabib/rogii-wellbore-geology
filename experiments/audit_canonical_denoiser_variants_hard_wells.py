#!/usr/bin/env python3
"""Compare canonical GR denoisers on a fixed set of difficult wells."""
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

from experiments.evaluate_canonical_denoiser_readout import (  # noqa: E402
    candidate_readout,
    readout_metrics,
)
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
    parser.add_argument("--hard-wells", type=Path, required=True)
    parser.add_argument("--checkpoint", action="append", required=True, metavar="NAME=PATH")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--report-k", type=int, nargs="+", default=[20, 64, 96, 128])
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def parse_checkpoints(values: list[str]) -> list[tuple[str, Path]]:
    checkpoints = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Checkpoint attendu sous la forme NAME=PATH: {value}")
        name, path = value.split("=", 1)
        if not name:
            raise ValueError(f"Nom de checkpoint vide: {value}")
        checkpoints.append((name, Path(path)))
    if len({name for name, _ in checkpoints}) != len(checkpoints):
        raise ValueError("Les noms de checkpoints doivent etre uniques")
    return checkpoints


def load_hard_wells(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {str(row["well_id"]): str(row.get("failure_type", "unknown")) for row in rows}


def make_dataset(args: argparse.Namespace, well_ids: set[str]) -> CanonicalSignalRealWellDataset:
    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_fold(paths, args.fold, args.n_folds)
    dataset = CanonicalSignalRealWellDataset(
        paths=validation_paths,
        n_md=args.n_md,
        n_tvt=args.n_tvt,
        visible_frac=args.visible_frac,
        repeats=1,
        generate_synthetic_variants=False,
        seed=424365,
    )
    dataset.cases = [case for case in dataset.cases if str(case["well_id"]) in well_ids]
    missing = well_ids - {str(case["well_id"]) for case in dataset.cases}
    if missing:
        raise ValueError(f"Puits absents du fold {args.fold}: {sorted(missing)}")
    return dataset


def load_model(path: Path, device: torch.device) -> tuple[CanonicalSignalDenoiser, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config_values = dict(checkpoint["model_config"])
    config_values["channels"] = tuple(config_values["channels"])
    model = CanonicalSignalDenoiser(CanonicalSignalDenoiserConfig(**config_values)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint


def safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    if left.size < 2 or np.std(left) < 1.0e-8 or np.std(right) < 1.0e-8:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def signal_metrics(prediction: np.ndarray, target: np.ndarray, future: np.ndarray) -> dict[str, float]:
    pred = prediction[future]
    truth = target[future]
    error = pred - truth
    target_std = max(float(np.std(truth)), 1.0e-8)
    target_roughness = max(float(np.mean(np.abs(np.diff(truth)))), 1.0e-8)
    return {
        "signal_rmse": float(np.sqrt(np.mean(error**2))),
        "signal_mae": float(np.mean(np.abs(error))),
        "signal_correlation": safe_correlation(pred, truth),
        "amplitude_ratio": float(np.std(pred) / target_std),
        "roughness_ratio": float(np.mean(np.abs(np.diff(pred))) / target_roughness),
    }


@torch.inference_mode()
def evaluate_variant(
    name: str,
    checkpoint_path: Path,
    loader: DataLoader,
    dataset: CanonicalSignalRealWellDataset,
    device: torch.device,
    report_k: list[int],
) -> tuple[list[dict[str, object]], dict[str, np.ndarray], dict]:
    model, checkpoint = load_model(checkpoint_path, device)
    rows: list[dict[str, object]] = []
    curves: dict[str, np.ndarray] = {}
    case_offset = 0
    max_k = max(report_k)
    for raw in loader:
        batch = {
            key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in raw.items()
        }
        prediction = model(
            batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
        )["predicted_gr"].float()
        batch_size = prediction.shape[0]
        cases = dataset.cases[case_offset : case_offset + batch_size]
        tvt_grid = torch.from_numpy(
            np.stack([np.asarray(case["tvt_grid"], dtype=np.float32) for case in cases])
        ).to(device)
        candidates, _ = candidate_readout(prediction, batch["t_gr"], tvt_grid, max_k)
        prediction_np = prediction.cpu().numpy()
        observed_np = batch["h_gr"].float().cpu().numpy()
        target_np = batch["clean_gr"].float().cpu().numpy()
        candidates_np = candidates.cpu().numpy()
        for index, case in enumerate(cases):
            well_id = str(case["well_id"])
            future = np.asarray(case["future_mask"], dtype=bool)
            true_tvt = np.asarray(case["true_tvt"], dtype=np.float32)
            row: dict[str, object] = {"variant": name, "well_id": well_id}
            row.update(signal_metrics(prediction_np[index], target_np[index], future))
            raw_metrics = signal_metrics(observed_np[index], target_np[index], future)
            row["observed_rmse"] = raw_metrics["signal_rmse"]
            row["rmse_gain"] = raw_metrics["signal_rmse"] - row["signal_rmse"]
            row.update(readout_metrics(candidates_np[index], true_tvt, future, report_k))
            rows.append(row)
            curves[well_id] = prediction_np[index]
        case_offset += batch_size
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return rows, curves, checkpoint


def aggregate(rows: list[dict[str, object]], failure_types: dict[str, str]) -> dict[str, object]:
    metric_names = [
        "signal_rmse", "signal_mae", "signal_correlation", "amplitude_ratio",
        "roughness_ratio", "rmse_gain", "top1_rmse_ft",
    ]
    metric_names.extend(
        key for key in rows[0]
        if key.startswith("oracle_top") or key.startswith("recall_top")
    )

    def summarize(selected: list[dict[str, object]]) -> dict[str, object]:
        result = {"wells": len(selected)}
        for key in metric_names:
            values = np.asarray([float(row[key]) for row in selected], dtype=float)
            result[key] = {
                "mean": float(np.nanmean(values)),
                "median": float(np.nanmedian(values)),
            }
        result["wells_improved"] = int(sum(float(row["rmse_gain"]) > 0 for row in selected))
        result["wells_degraded"] = int(sum(float(row["rmse_gain"]) < 0 for row in selected))
        return result

    summary = {"all": summarize(rows)}
    for label in sorted(set(failure_types.values())):
        selected = [row for row in rows if failure_types[str(row["well_id"])] == label]
        if selected:
            summary[label] = summarize(selected)
    return summary


def save_figures(
    dataset: CanonicalSignalRealWellDataset,
    failure_types: dict[str, str],
    rows: list[dict[str, object]],
    curves: dict[str, dict[str, np.ndarray]],
    out_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_map = {(str(row["variant"]), str(row["well_id"])): row for row in rows}
    variants = list(curves)
    figure_dir = out_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    for case in dataset.cases:
        well_id = str(case["well_id"])
        md = np.asarray(case["md"])
        observed = np.asarray(case["h_gr"])
        target = np.asarray(case["oracle_gr"])
        visible = np.asarray(case["visible_mask"], dtype=bool)
        figure, axes = plt.subplots(2, 1, figsize=(17, 8), sharex=True)
        axes[0].plot(md, observed, color="0.72", lw=0.7, label="GR_h observe")
        axes[0].plot(md, target, color="black", lw=1.2, label="Typewell(TVT vrai)")
        for variant in variants:
            metric = row_map[(variant, well_id)]["signal_rmse"]
            axes[0].plot(md, curves[variant][well_id], lw=0.8, label=f"{variant} ({metric:.3f})")
        axes[0].axvspan(md[0], md[np.flatnonzero(visible)[-1]], color="tab:green", alpha=0.08)
        axes[0].set_ylabel("GR normalise")
        axes[0].legend(fontsize=7, ncol=4)
        for variant in variants:
            axes[1].plot(md, curves[variant][well_id] - target, lw=0.8, label=variant)
        axes[1].axhline(0.0, color="black", lw=0.7)
        axes[1].set_ylabel("Erreur GR")
        axes[1].set_xlabel("MD (ft)")
        axes[1].legend(fontsize=7, ncol=5)
        figure.suptitle(f"{well_id} | {failure_types[well_id]}")
        figure.tight_layout()
        figure.savefig(figure_dir / f"{well_id}_{failure_types[well_id]}.png", dpi=150)
        plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = parse_checkpoints(args.checkpoint)
    failure_types = load_hard_wells(args.hard_wells)
    dataset = make_dataset(args, set(failure_types))
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    all_rows: list[dict[str, object]] = []
    all_curves: dict[str, dict[str, np.ndarray]] = {}
    summary: dict[str, object] = {
        "hard_wells": len(dataset),
        "failure_counts": {
            label: sum(value == label for value in failure_types.values())
            for label in sorted(set(failure_types.values()))
        },
        "variants": {},
    }
    for name, path in checkpoints:
        rows, curves, checkpoint = evaluate_variant(
            name, path, loader, dataset, device, sorted(set(args.report_k))
        )
        all_rows.extend(rows)
        all_curves[name] = curves
        summary["variants"][name] = {
            "checkpoint": str(path),
            "epoch": int(checkpoint.get("epoch", -1)),
            "checkpoint_metrics": checkpoint.get("metrics", {}),
            **aggregate(rows, failure_types),
        }
    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_figures(dataset, failure_types, all_rows, all_curves, args.out_dir)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
