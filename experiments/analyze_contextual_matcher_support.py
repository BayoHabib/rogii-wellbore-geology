#!/usr/bin/env python3
"""Measure physical MD support and local dTVT/dMD scales for contextual matching."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.evaluate_typewell_reconstruction_real import make_real_case  # noqa: E402
from models.canonical_signal_data import split_real_well_fold  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--windows-ft", type=float, nargs="+", default=[10.0, 25.0, 50.0, 100.0])
    return parser.parse_args()


def describe(values: list[np.ndarray] | np.ndarray) -> dict[str, float]:
    flat = np.concatenate(values) if isinstance(values, list) else np.asarray(values)
    flat = flat[np.isfinite(flat)]
    levels = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0)
    return {f"q{int(level * 100):02d}": float(np.quantile(flat, level)) for level in levels}


def local_rate(md: np.ndarray, tvt: np.ndarray, window_ft: float) -> tuple[np.ndarray, np.ndarray]:
    half = 0.5 * float(window_ft)
    left = md - half
    right = md + half
    valid = (left >= md[0]) & (right <= md[-1])
    rate = np.full_like(tvt, np.nan, dtype=np.float64)
    if valid.any():
        rate[valid] = (
            np.interp(right[valid], md, tvt) - np.interp(left[valid], md, tvt)
        ) / float(window_ft)
    return rate, valid


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.npz_root.glob("*.npz"))
    training_paths, _ = split_real_well_fold(paths, args.fold, args.n_folds)
    cases = []
    failures = []
    for path in training_paths:
        try:
            cases.append(make_real_case(path, args.n_md, args.n_tvt, args.visible_frac))
        except (KeyError, ValueError) as error:
            failures.append({"path": str(path), "error": str(error)})

    md_steps = []
    tvt_steps = []
    rates: dict[str, list[np.ndarray]] = {f"{window:g}ft": [] for window in args.windows_ft}
    excursions: dict[str, list[np.ndarray]] = {f"{window:g}ft": [] for window in args.windows_ft}
    for case in cases:
        md = np.asarray(case["md"], dtype=np.float64)
        tvt = np.asarray(case["true_tvt"], dtype=np.float64)
        future = np.asarray(case["future_mask"], dtype=bool)
        md_steps.append(np.diff(md))
        tvt_steps.append(np.diff(np.asarray(case["tvt_grid"], dtype=np.float64)))
        for window in args.windows_ft:
            key = f"{window:g}ft"
            rate, valid = local_rate(md, tvt, window)
            selected = valid & future & np.isfinite(rate)
            if selected.any():
                rates[key].append(rate[selected])
                excursions[key].append(np.abs(rate[selected]) * float(window))

    summary: dict[str, object] = {
        "fold": args.fold,
        "training_wells": len(cases),
        "failures": len(failures),
        "md_grid_step_ft": describe(md_steps),
        "typewell_grid_step_ft": describe(tvt_steps),
        "windows": {},
    }
    lines = [
        "# Contextual matcher physical support",
        "",
        f"Training wells: {len(cases)}",
        "",
        "| Window | slope q01 | q05 | q50 | q95 | q99 | |slope| q95 | excursion q95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for window in args.windows_ft:
        key = f"{window:g}ft"
        signed = np.concatenate(rates[key])
        absolute = np.abs(signed)
        excursion = np.concatenate(excursions[key])
        stable = {
            f"abs_rate_le_{threshold:g}": float(np.mean(absolute <= threshold))
            for threshold in (0.01, 0.025, 0.05, 0.10)
        }
        record = {
            "signed_rate": describe(signed),
            "absolute_rate": describe(absolute),
            "absolute_tvt_excursion_ft": describe(excursion),
            "stable_fractions": stable,
        }
        summary["windows"][key] = record
        lines.append(
            f"| {key} | {record['signed_rate']['q01']:.4f} | {record['signed_rate']['q05']:.4f} | "
            f"{record['signed_rate']['q50']:.4f} | {record['signed_rate']['q95']:.4f} | "
            f"{record['signed_rate']['q99']:.4f} | {record['absolute_rate']['q95']:.4f} | "
            f"{record['absolute_tvt_excursion_ft']['q95']:.2f} |"
        )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (args.out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
