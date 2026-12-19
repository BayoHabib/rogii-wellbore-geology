#!/usr/bin/env python3
"""Measure desirable properties of candidate stratigraphic observation energies.

The audit uses only each well's common, known prefix to build a fixed affine
instrument calibration.  The held-out suffix is never used to fit a score.
Known TVT is used only to create the positive control and shifted Typewell
reads for measuring discrimination.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_stratigraphic_energy import _fit_anchor_affine, _huber, _ncc  # noqa: E402
from models.global_pf_curve_data import CachedGlobalCurveBankDataset  # noqa: E402


METHODS = ("residual", "ncc", "event", "combined")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--offsets-ft", default="-10,-5,-2,-1,0,1,2,5,10")
    parser.add_argument("--noise-fraction", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=20260726)
    return parser.parse_args()


def _prediction_start(paths: np.ndarray) -> int:
    spread = np.max(paths, axis=0) - np.min(paths, axis=0)
    diverged = np.flatnonzero(spread > 1.0e-3)
    return int(diverged[0]) if len(diverged) else len(spread)


def _energy_components(observed: np.ndarray, reads: np.ndarray, slope: float, offset: float) -> np.ndarray:
    """Return residual, local-normalized NCC, and signed-event discrepancies."""
    calibrated = slope * reads + offset
    residual = _huber(calibrated - observed[None]).mean(axis=1)
    ncc = np.asarray([1.0 - _ncc(observed, row) for row in calibrated])
    observed_delta = np.diff(observed)
    event = _huber(np.diff(calibrated, axis=1) - observed_delta[None], delta=0.15).mean(axis=1)
    return np.stack([residual, ncc, event], axis=1)


def _scores(components: np.ndarray) -> dict[str, np.ndarray]:
    standard = (components - components.mean(axis=0, keepdims=True)) / np.maximum(
        components.std(axis=0, keepdims=True), 1.0e-6
    )
    return {
        "residual": standard[:, 0],
        "ncc": standard[:, 1],
        "event": standard[:, 2],
        "combined": standard.sum(axis=1),
    }


def _rank(values: np.ndarray, index: int) -> int:
    return int(np.flatnonzero(np.argsort(values) == index)[0]) + 1


def _read_shifted_typewell(
    true_tvt: np.ndarray,
    offsets: np.ndarray,
    typewell_tvt: np.ndarray,
    typewell_gr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    shifted = true_tvt[None] + offsets[:, None]
    valid = np.all(
        (shifted >= typewell_tvt[0]) & (shifted <= typewell_tvt[-1]), axis=1
    )
    shifted = shifted[valid]
    kept = offsets[valid]
    if len(shifted) == 0:
        return np.empty((0, len(true_tvt)), dtype=np.float64), kept
    reads = np.stack([np.interp(path, typewell_tvt, typewell_gr) for path in shifted])
    return reads, kept


def main() -> None:
    args = parse_args()
    offsets = np.asarray([float(value) for value in args.offsets_ft.split(",")], dtype=np.float64)
    if not np.any(offsets == 0.0):
        raise ValueError("offsets must include 0 for the positive control")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", args.split, shuffle_candidates=False, cache_wells=4
    )
    rng = np.random.default_rng(args.seed)
    records: dict[str, list[dict[str, float]]] = {method: [] for method in METHODS}
    examples: list[dict] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        required = {"typewell_tvt", "typewell_gr", "true_tvt"}
        if not required.issubset(sample):
            raise RuntimeError("This audit requires the raw-Typewell enriched cache.")
        paths = sample["candidate_tvt"].numpy()[sample["candidate_valid"].numpy().astype(bool)]
        prefix_end = _prediction_start(paths)
        if prefix_end < 16:
            continue
        observed = sample["horizontal"][0].numpy()[:prefix_end]
        truth = sample["true_tvt"].numpy()[:prefix_end]
        tw_tvt = sample["typewell_tvt"].numpy()
        tw_gr = sample["typewell_gr"].numpy()
        reads, kept_offsets = _read_shifted_typewell(truth, offsets, tw_tvt, tw_gr)
        if len(kept_offsets) < 2 or not np.any(kept_offsets == 0.0):
            continue
        positive = int(np.flatnonzero(kept_offsets == 0.0)[0])
        slope, intercept = _fit_anchor_affine(reads[positive], observed, np.ones(len(observed), dtype=bool))
        clean_scores = _scores(_energy_components(observed, reads, slope, intercept))
        noisy_observed = observed + rng.normal(0.0, args.noise_fraction * max(np.std(observed), 1.0e-3), len(observed))
        noisy_slope, noisy_intercept = _fit_anchor_affine(reads[positive], noisy_observed, np.ones(len(observed), dtype=bool))
        noisy_scores = _scores(_energy_components(noisy_observed, reads, noisy_slope, noisy_intercept))
        affine_observed = 1.25 * observed + 0.5
        affine_slope, affine_intercept = _fit_anchor_affine(reads[positive], affine_observed, np.ones(len(observed), dtype=bool))
        affine_scores = _scores(_energy_components(affine_observed, reads, affine_slope, affine_intercept))
        for method in METHODS:
            values = clean_scores[method]
            best_false = np.min(np.delete(values, positive))
            records[method].append({
                "top1": float(np.argmin(values) == positive),
                "rank": float(_rank(values, positive)),
                "margin": float(best_false - values[positive]),
                "noise_top1": float(np.argmin(noisy_scores[method]) == positive),
                "affine_top1": float(np.argmin(affine_scores[method]) == positive),
            })
        record = dataset.records[index]
        examples.append({
            "well_id": str(record.get("well_id", Path(record["file"]).stem)),
            "offsets": kept_offsets,
            "scores": clean_scores,
            "margin": float(np.min(np.delete(clean_scores["combined"], positive)) - clean_scores["combined"][positive]),
        })
        print(json.dumps({"processed": index + 1, "usable": len(examples)}), flush=True)
    if not examples:
        raise RuntimeError("No well had a sufficiently long common visible prefix.")
    summary = {
        method: {
            "top1_rate": float(np.mean([row["top1"] for row in rows])),
            "median_rank": float(np.median([row["rank"] for row in rows])),
            "mean_margin": float(np.mean([row["margin"] for row in rows])),
            "noise_top1_rate": float(np.mean([row["noise_top1"] for row in rows])),
            "affine_top1_rate": float(np.mean([row["affine_top1"] for row in rows])),
        }
        for method, rows in records.items()
    }
    summary["wells"] = len(examples)
    summary["offsets_ft"] = offsets.tolist()
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # The smallest margins expose the physically relevant failure cases.
    examples.sort(key=lambda item: item["margin"])
    rows = min(6, len(examples))
    figure, axes = plt.subplots(rows, 1, figsize=(12, 2.7 * rows), sharex=True)
    axes = np.atleast_1d(axes)
    for axis, item in zip(axes, examples[:rows]):
        for method, style in zip(METHODS, ("-", "--", ":", "-")):
            width = 2.0 if method == "combined" else 1.0
            axis.plot(item["offsets"], item["scores"][method], style, lw=width, label=method)
        axis.axvline(0.0, color="black", lw=0.7)
        axis.set_ylabel(item["well_id"])
        axis.legend(loc="upper left", ncol=4, fontsize=7)
    axes[-1].set_xlabel("TVT offset from known visible truth (ft)")
    figure.tight_layout()
    figure.savefig(args.out_dir / "visible_prefix_offset_energy.png", dpi=170)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
