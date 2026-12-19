#!/usr/bin/env python3
"""OOF test of anchor-relative angle information for PF curve ranking."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.visualize_global_pf_curve_ranker import _load_model, _move  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    CachedGlobalCurveBankDataset,
    PF_CANDIDATE,
    collate_global_curve_banks,
)


@dataclass
class FeatureBank:
    well_id: str
    angle: Tensor
    base_score: Tensor
    error: Tensor
    regime: str


class AngleOnlyScorer(nn.Module):
    def __init__(self, features: int, hidden: int = 48) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(features, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, angle: Tensor, base_score: Tensor) -> Tensor:
        del base_score
        return self.network(angle).squeeze(-1)


class AngleResidualScorer(nn.Module):
    def __init__(self, features: int, hidden: int = 48) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            nn.Linear(features, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, angle: Tensor, base_score: Tensor) -> Tensor:
        return base_score + self.residual_scale * self.residual(angle).squeeze(-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29, 43, 71, 101))
    parser.add_argument("--learning-rate", type=float, default=2.0e-3)
    parser.add_argument("--target-tau-ft", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _subset_pf_candidates(sample: dict[str, Tensor]) -> dict[str, Tensor]:
    if "candidate_kind" not in sample:
        return sample
    indices = torch.nonzero(sample["candidate_kind"] == PF_CANDIDATE, as_tuple=True)[0]
    candidate_keys = {
        "candidates", "candidate_mask", "candidate_tvt", "candidate_valid",
        "candidate_error_ft", "candidate_prior_score", "candidate_kind",
    }
    return {
        key: value[indices] if key in candidate_keys else value
        for key, value in sample.items()
    }


def _regime(truth: np.ndarray, anchor: float) -> str:
    delta = truth - float(anchor)
    rmse = float(np.sqrt(np.mean(delta**2)))
    sign = np.zeros(len(delta), dtype=np.int8)
    sign[delta > 2.0] = 1
    sign[delta < -2.0] = -1
    sign = sign[sign != 0]
    changes = int(np.sum(sign[1:] != sign[:-1])) if len(sign) > 1 else 0
    span = float(np.quantile(delta, 0.95) - np.quantile(delta, 0.05))
    if rmse <= 5.0:
        return "stable"
    if changes >= 2 and span >= 10.0:
        return "oscillating"
    return "mixed"


def _gr_noise_ratio(md: np.ndarray, gr: np.ndarray) -> float:
    if md[-1] <= md[0]:
        return 0.0
    grid = np.arange(float(md[0]), float(md[-1]) + 1.0, 1.0)
    signal = np.interp(grid, md, gr)
    smooth = np.convolve(
        np.pad(signal, (2, 2), mode="edge"), np.ones(5) / 5.0, mode="valid"
    )
    robust = lambda value: 1.4826 * float(np.median(np.abs(value - np.median(value))))
    return robust(signal - smooth) / max(robust(smooth), 1.0e-6)


def _angle_features(paths: np.ndarray, md: np.ndarray, noise_ratio: float) -> np.ndarray:
    paths = np.asarray(paths, dtype=np.float64)
    md = np.asarray(md, dtype=np.float64)
    columns: list[np.ndarray] = []
    for scale in (32.0, 64.0, 128.0, 256.0):
        previous = np.searchsorted(md, md - scale, side="left")
        current = np.arange(len(md))
        valid = current > previous
        denominator = md[current[valid]] - md[previous[valid]]
        delta = paths[:, current[valid]] - paths[:, previous[valid]]
        angle = np.degrees(np.arctan2(delta, denominator[None]))
        columns.extend(
            [
                np.mean(angle, axis=1),
                np.mean(np.abs(angle), axis=1),
                np.std(angle, axis=1),
                np.quantile(np.abs(angle), 0.90, axis=1),
            ]
        )
    span = max(float(md[-1] - md[0]), 1.0e-6)
    departure = paths - paths[:, :1]
    global_angle = np.degrees(np.arctan2(paths[:, -1] - paths[:, 0], span))
    columns.extend(
        [
            global_angle,
            np.sqrt(np.mean(departure**2, axis=1)) / span * 100.0,
            np.quantile(np.abs(departure), 0.95, axis=1) / span * 100.0,
            np.full(len(paths), float(noise_ratio)),
        ]
    )
    base = np.stack(columns, axis=1).astype(np.float32)
    # The interaction lets the calibrator learn that identical angles have a
    # different meaning when GR quality is poor.
    return np.concatenate([base, base[:, :-1] * float(noise_ratio)], axis=1)


def _extract_banks(
    dataset: CachedGlobalCurveBankDataset,
    model: nn.Module,
    device: torch.device,
) -> list[FeatureBank]:
    banks: list[FeatureBank] = []
    for index in range(len(dataset)):
        sample = _subset_pf_candidates(dataset[index])
        batch = _move(collate_global_curve_banks([sample]), device)
        with torch.inference_mode():
            output = model(batch)
        score = output["score"][0].float().cpu()
        score = (score - score.mean()) / score.std().clamp_min(1.0e-6)
        md = sample["md"].float().numpy()
        paths = sample["candidate_tvt"].float().numpy()
        noise = _gr_noise_ratio(md, sample["horizontal"][0].float().numpy())
        angle = torch.from_numpy(_angle_features(paths, md, noise))
        truth = sample["true_tvt"].float().numpy()
        record = dataset.records[index]
        banks.append(
            FeatureBank(
                well_id=str(record.get("well_id", Path(record["file"]).stem)),
                angle=angle,
                base_score=score,
                error=sample["candidate_error_ft"].float(),
                regime=_regime(truth, float(paths[0, 0])),
            )
        )
        if (index + 1) % 25 == 0 or index + 1 == len(dataset):
            print(f"features [{index + 1}/{len(dataset)}] split bank", flush=True)
    return banks


def _standardize(train: list[FeatureBank], validation: list[FeatureBank]) -> None:
    matrix = torch.cat([bank.angle for bank in train], dim=0)
    center = matrix.mean(dim=0)
    scale = matrix.std(dim=0).clamp_min(1.0e-4)
    for bank in (*train, *validation):
        bank.angle = (bank.angle - center) / scale


def _pad(banks: list[FeatureBank], device: torch.device) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    maximum = max(len(bank.error) for bank in banks)
    features = banks[0].angle.shape[1]
    angle = torch.zeros(len(banks), maximum, features, device=device)
    base = torch.full((len(banks), maximum), -1.0e4, device=device)
    error = torch.full((len(banks), maximum), float("inf"), device=device)
    mask = torch.zeros(len(banks), maximum, dtype=torch.bool, device=device)
    for row, bank in enumerate(banks):
        count = len(bank.error)
        angle[row, :count] = bank.angle.to(device)
        base[row, :count] = bank.base_score.to(device)
        error[row, :count] = bank.error.to(device)
        mask[row, :count] = True
    return angle, base, error, mask


def _train(
    model: nn.Module,
    train: tuple[Tensor, Tensor, Tensor, Tensor],
    *,
    epochs: int,
    learning_rate: float,
    tau: float,
) -> None:
    angle, base, error, mask = train
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1.0e-3)
    target = torch.softmax((-error / tau).masked_fill(~mask, -1.0e4), dim=1)
    for _ in range(epochs):
        score = model(angle, base).masked_fill(~mask, -1.0e4)
        loss = -(target * torch.log_softmax(score, dim=1)).sum(dim=1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()


def _evaluate(
    model: nn.Module | None,
    data: tuple[Tensor, Tensor, Tensor, Tensor],
) -> tuple[np.ndarray, np.ndarray]:
    angle, base, error, mask = data
    with torch.inference_mode():
        score = base if model is None else model(angle, base)
        score = score.masked_fill(~mask, -1.0e4)
        selected = score.argmax(dim=1)
        selected_error = error.gather(1, selected[:, None])[:, 0]
        oracle = error.min(dim=1).values
    return selected_error.cpu().numpy(), oracle.cpu().numpy()


def _pooled(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def _rank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def _angle_diagnostics(banks: list[FeatureBank]) -> dict[str, float]:
    correlations: list[float] = []
    minimum_angle_errors: list[float] = []
    top8_angle_errors: list[float] = []
    # Mean absolute candidate slope relative to the horizontal anchor at the
    # four physical supports (32, 64, 128 and 256 ft).
    mean_abs_columns = (1, 5, 9, 13)
    for bank in banks:
        energy = bank.angle[:, mean_abs_columns].mean(dim=1).numpy()
        error = bank.error.numpy()
        if np.std(energy) > 1.0e-8 and np.std(error) > 1.0e-8:
            correlations.append(float(np.corrcoef(_rank(energy), _rank(error))[0, 1]))
        minimum_angle_errors.append(float(error[int(np.argmin(energy))]))
        top = torch.topk(bank.base_score, k=min(8, len(error))).indices.numpy()
        top8_angle_errors.append(float(error[top[int(np.argmin(energy[top]))]]))
    correlation = np.asarray(correlations, dtype=np.float64)
    return {
        "median_within_well_spearman_angle_error": float(np.median(correlation)),
        "positive_within_well_correlation_fraction": float(np.mean(correlation > 0.0)),
        "minimum_angle_rmse_ft": _pooled(np.asarray(minimum_angle_errors)),
        "top8_then_minimum_angle_rmse_ft": _pooled(np.asarray(top8_angle_errors)),
    }


def _angle_shortlist_grid(banks: list[FeatureBank]) -> dict[str, float]:
    result: dict[str, float] = {}
    mean_abs_columns = (1, 5, 9, 13)
    for shortlist in (2, 4, 8, 16, 32):
        selected_errors: list[float] = []
        for bank in banks:
            energy = bank.angle[:, mean_abs_columns].mean(dim=1)
            top = torch.topk(bank.base_score, k=min(shortlist, len(bank.error))).indices
            selected = top[energy[top].argmin()]
            selected_errors.append(float(bank.error[selected]))
        result[f"top{shortlist}_then_angle_rmse_ft"] = _pooled(
            np.asarray(selected_errors, dtype=np.float64)
        )
    return result


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    ranker, checkpoint = _load_model(args.checkpoint, device)
    train_dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", "train", shuffle_candidates=False, cache_wells=2
    )
    validation_dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", "validation", shuffle_candidates=False, cache_wells=2
    )
    train_banks = _extract_banks(train_dataset, ranker, device)
    validation_banks = _extract_banks(validation_dataset, ranker, device)
    angle_diagnostics = _angle_diagnostics(validation_banks)
    train_shortlist_grid = _angle_shortlist_grid(train_banks)
    validation_shortlist_grid = _angle_shortlist_grid(validation_banks)
    _standardize(train_banks, validation_banks)
    train_tensors = _pad(train_banks, device)
    validation_tensors = _pad(validation_banks, device)
    base_error, oracle_error = _evaluate(None, validation_tensors)
    rows: list[dict[str, object]] = []
    feature_count = train_tensors[0].shape[-1]
    for seed in args.seeds:
        torch.manual_seed(seed)
        angle_model = AngleOnlyScorer(feature_count).to(device)
        _train(
            angle_model, train_tensors, epochs=args.epochs,
            learning_rate=args.learning_rate, tau=args.target_tau_ft,
        )
        angle_error, _ = _evaluate(angle_model, validation_tensors)
        torch.manual_seed(seed)
        residual_model = AngleResidualScorer(feature_count).to(device)
        _train(
            residual_model, train_tensors, epochs=args.epochs,
            learning_rate=args.learning_rate, tau=args.target_tau_ft,
        )
        residual_error, _ = _evaluate(residual_model, validation_tensors)
        rows.append(
            {
                "seed": seed,
                "base_rmse_ft": _pooled(base_error),
                "angle_only_rmse_ft": _pooled(angle_error),
                "angle_residual_rmse_ft": _pooled(residual_error),
                "oracle_rmse_ft": _pooled(oracle_error),
                "residual_improved_wells": int(np.sum(residual_error < base_error)),
                "residual_degraded_wells": int(np.sum(residual_error > base_error)),
            }
        )
    with (args.out_dir / "seed_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "train_wells": len(train_banks),
        "validation_wells": len(validation_banks),
        "angle_features": feature_count,
        "base_rmse_ft": _pooled(base_error),
        "oracle_rmse_ft": _pooled(oracle_error),
        "angle_only_mean_rmse_ft": float(np.mean([row["angle_only_rmse_ft"] for row in rows])),
        "angle_only_std_rmse_ft": float(np.std([row["angle_only_rmse_ft"] for row in rows])),
        "angle_residual_mean_rmse_ft": float(np.mean([row["angle_residual_rmse_ft"] for row in rows])),
        "angle_residual_std_rmse_ft": float(np.std([row["angle_residual_rmse_ft"] for row in rows])),
        "mean_improved_wells": float(np.mean([row["residual_improved_wells"] for row in rows])),
        "mean_degraded_wells": float(np.mean([row["residual_degraded_wells"] for row in rows])),
        **angle_diagnostics,
        "train_shortlist_grid": train_shortlist_grid,
        "validation_shortlist_grid": validation_shortlist_grid,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figure, ax = plt.subplots(figsize=(8, 5))
    labels = ["v2", "angle only", "v2 + angle", "oracle"]
    values = [
        summary["base_rmse_ft"], summary["angle_only_mean_rmse_ft"],
        summary["angle_residual_mean_rmse_ft"], summary["oracle_rmse_ft"],
    ]
    errors = [0.0, summary["angle_only_std_rmse_ft"], summary["angle_residual_std_rmse_ft"], 0.0]
    ax.bar(labels, values, yerr=errors, color=("#2563eb", "#f59e0b", "#7c3aed", "#16a34a"), capsize=4)
    ax.set_ylabel("pooled RMSE TVT (ft)")
    ax.set_title("OOF information carried by anchor-relative angles")
    ax.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.out_dir / "angle_information_oof.png", dpi=170)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
