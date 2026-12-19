#!/usr/bin/env python3
"""Audit anchor-preserving TVT warps and their derived denoising pairs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import CanonicalSignalRealWellDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/tvt_trajectory_augmentation_audit")
    parser.add_argument("--samples", type=int, default=773)
    parser.add_argument("--seed", type=int, default=1931)
    parser.add_argument("--missing-probability", type=float, default=0.50)
    return parser.parse_args()


def quantiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "min": float(np.min(array)),
        "q10": float(np.quantile(array, 0.10)),
        "median": float(np.median(array)),
        "q90": float(np.quantile(array, 0.90)),
        "max": float(np.max(array)),
    }


def save_figure(records: list[dict[str, object]], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = np.argsort([float(record["warp_p90_ft"]) for record in records])
    selected = np.unique(order[np.linspace(0, len(order) - 1, 6).round().astype(int)])
    figure, axes = plt.subplots(len(selected), 2, figsize=(18, 3.2 * len(selected)), squeeze=False)
    for row, index in enumerate(selected):
        record = records[int(index)]
        md = record["md"]
        visible = record["visible"]
        axes[row, 0].plot(md, record["original_tvt"], color="0.55", lw=0.8, label="TVT reel")
        axes[row, 0].plot(md, record["warped_tvt"], color="#c43c39", lw=1.0, label="Psi[TVT]")
        axes[row, 0].fill_between(md, axes[row, 0].get_ylim()[0], axes[row, 0].get_ylim()[1], where=visible, color="#2563eb", alpha=0.08)
        axes[row, 0].set_title(f"{record['well_id']} | warp p90={record['warp_p90_ft']:.1f} ft")
        axes[row, 0].set_ylabel("TVT (ft)")
        axes[row, 0].legend(fontsize=7, ncol=3)
        axes[row, 1].plot(md, record["clean"], color="black", lw=1.0, label="GR_clean transforme")
        axes[row, 1].plot(md, record["observed"], color="#d97706", lw=0.7, label="GR_h augmente")
        missing = ~record["valid"]
        axes[row, 1].fill_between(md, -4, 4, where=missing, color="#dc2626", alpha=0.08, label="intervalle manquant")
        axes[row, 1].set_ylabel("GR normalise")
        axes[row, 1].legend(fontsize=7, ncol=3)
    axes[-1, 0].set_xlabel("MD (ft)")
    axes[-1, 1].set_xlabel("MD (ft)")
    figure.tight_layout()
    figure.savefig(out_dir / "trajectory_warp_examples.png", dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.npz_root.glob("*.npz"))
    base = CanonicalSignalRealWellDataset(
        paths,
        n_md=384,
        n_tvt=384,
        visible_frac=0.05,
        repeats=2,
        generate_synthetic_variants=True,
        seed=args.seed,
        real_augmented_probability=0.0,
        geological_probability=0.70,
        tool_probability=0.70,
        trajectory_warp_probability=1.0,
        missing_probability=args.missing_probability,
    )
    records: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    count = min(args.samples, len(base.cases))
    for case_index in range(count):
        case = base.cases[case_index]
        sample = base[len(base.cases) + case_index]
        original = np.asarray(case["true_tvt"], dtype=np.float32)
        warped = sample["true_tvt"].numpy()
        visible = np.asarray(case["visible_mask"], dtype=bool)
        future = ~visible
        delta = np.abs(warped - original)
        original_slope = np.diff(original)
        warped_slope = np.diff(warped)
        active = future[1:] & (np.abs(original_slope) > 1.0e-3) & (np.abs(warped_slope) > 1.0e-3)
        sign_change = float(np.mean(np.signbit(original_slope[active]) != np.signbit(warped_slope[active]))) if np.any(active) else 0.0
        valid = sample["h_valid_mask"].numpy() > 0.5
        row = {
            "well_id": sample["well_id"],
            "warp_mean_ft": float(np.mean(delta[future])),
            "warp_p90_ft": float(np.quantile(delta[future], 0.90)),
            "warp_max_ft": float(np.max(delta[future])),
            "slope_sign_change_fraction": sign_change,
            "missing_fraction": float(np.mean(~valid)),
            "visible_max_error_ft": float(np.max(delta[visible])),
            "path_bound_scale": float(sample["path_bound_scale"]),
        }
        rows.append(row)
        records.append({
            **row,
            "md": np.asarray(case["md"]),
            "visible": visible,
            "original_tvt": original,
            "warped_tvt": warped,
            "clean": sample["clean_gr"].numpy(),
            "observed": sample["h_gr"].numpy(),
            "valid": valid,
        })
    summary = {
        "samples": len(rows),
        "visible_anchor_violations": int(sum(float(row["visible_max_error_ft"]) > 1.0e-5 for row in rows)),
        "identity_or_negligible_warps": int(sum(float(row["warp_p90_ft"]) < 0.25 for row in rows)),
        "warp_mean_ft": quantiles([float(row["warp_mean_ft"]) for row in rows]),
        "warp_p90_ft": quantiles([float(row["warp_p90_ft"]) for row in rows]),
        "warp_max_ft": quantiles([float(row["warp_max_ft"]) for row in rows]),
        "path_bound_scale": quantiles([float(row["path_bound_scale"]) for row in rows]),
        "slope_sign_change_fraction": quantiles([float(row["slope_sign_change_fraction"]) for row in rows]),
        "missing_fraction": quantiles([float(row["missing_fraction"]) for row in rows]),
    }
    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_figure(records, args.out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
