#!/usr/bin/env python3
"""Compare structural difficulty across grouped Typewell folds."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import assign_typewell_grouped_folds  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("outputs/anchor_easy_regime_analysis/per_well_easy_regime_metrics.csv"),
    )
    parser.add_argument(
        "--pf-manifest",
        type=Path,
        default=Path("outputs/global_pf_lineage_cache_oof250_v2/manifest.json"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/grouped_fold_difficulty_audit"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1931)
    return parser.parse_args()


def _read_metrics(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["well"]: row for row in csv.DictReader(stream)}


def _number(row: dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _summary(rows: list[dict[str, str]], hard_threshold: float) -> dict[str, float | int]:
    anchor = np.asarray([_number(row, "anchor_rmse") for row in rows])
    amplitude = np.asarray([_number(row, "delta_abs_p95") for row in rows])
    correlation = np.asarray([_number(row, "adjacent_window_corr_mean") for row in rows])
    finite_anchor = anchor[np.isfinite(anchor)]
    regimes = [row.get("regime", "") for row in rows]
    return {
        "wells": len(rows),
        "anchor_pooled_rmse_ft": float(np.sqrt(np.mean(finite_anchor**2))),
        "anchor_median_rmse_ft": float(np.median(finite_anchor)),
        "anchor_p90_rmse_ft": float(np.quantile(finite_anchor, 0.90)),
        "global_hard_quartile_fraction": float(np.mean(anchor >= hard_threshold)),
        "hard_or_oscillating_fraction": float(
            np.mean([regime in {"hard", "oscillating"} for regime in regimes])
        ),
        "stable_fraction": float(
            np.mean([regime in {"easy_strict", "easy_q25"} for regime in regimes])
        ),
        "median_abs_delta_p95_ft": float(np.nanmedian(amplitude)),
        "median_adjacent_gr_correlation": float(np.nanmedian(correlation)),
    }


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.npz_root.glob("*.npz"))
    assignment = assign_typewell_grouped_folds(paths, args.folds, args.seed)
    metrics = _read_metrics(args.metrics)
    all_anchor = np.asarray(
        [_number(row, "anchor_rmse") for row in metrics.values()], dtype=np.float64
    )
    hard_threshold = float(np.nanquantile(all_anchor, 0.75))
    fold_rows: dict[int, list[dict[str, str]]] = {fold: [] for fold in range(args.folds)}
    for path, fold in assignment.items():
        if path.stem in metrics:
            fold_rows[fold].append(metrics[path.stem])

    summaries = []
    for fold, rows in fold_rows.items():
        summaries.append({"set": f"fold{fold}_full", **_summary(rows, hard_threshold)})

    manifest = json.loads(args.pf_manifest.read_text(encoding="utf-8"))
    selected_ids = {
        str(record.get("well_id", Path(record["file"]).stem))
        for record in manifest["wells"]
        if record.get("split") == "validation"
    }
    selected_rows = [metrics[well] for well in sorted(selected_ids) if well in metrics]
    summaries.append({"set": "fold0_pf_subset50", **_summary(selected_rows, hard_threshold)})

    fields = list(summaries[0].keys())
    with (args.out_dir / "fold_difficulty.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summaries)
    payload = {
        "split_seed": args.seed,
        "global_hard_quartile_threshold_ft": hard_threshold,
        "summaries": summaries,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
