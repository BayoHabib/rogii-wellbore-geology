#!/usr/bin/env python3
"""Aggregate the fixed-panel audit of globally scored recalibrated curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_explicit_gr_roof_refinement import load_kriging_config
from audit_kriging_gr_similarity_correction import build_kriging_trajectory


DEFAULT_WELLS = (
    "283269ac,a9c9b150,ed6436d6,fb0904bd,"
    "000d7d20,00bbac68,00e12e8b,028d7b28,"
    "febb4411,4f3eb9e9,272abef3,44a94013"
)
DEFAULT_REGIMES = "stable,stable,stable,stable,intermediate,intermediate,intermediate,intermediate,difficult,difficult,difficult,difficult"


def pooled_rmse(frame: pd.DataFrame, column: str) -> float:
    return float(np.sqrt(np.sum(frame.n_eval * frame[column] ** 2) / np.sum(frame.n_eval)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wells", default=DEFAULT_WELLS)
    parser.add_argument("--regimes", default=DEFAULT_REGIMES)
    parser.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument(
        "--input-root", type=Path, default=Path("outputs/recalibrated_curve_global_scoring")
    )
    parser.add_argument(
        "--kriging-config",
        type=Path,
        default=Path("outputs/structural_kriging_blend_tail_clip003_full/config.json"),
    )
    parser.add_argument(
        "--out-dir", type=Path, default=Path("outputs/recalibrated_curve_global_scoring/panel12")
    )
    args = parser.parse_args()

    wells = [item.strip() for item in args.wells.split(",") if item.strip()]
    regimes = [item.strip() for item in args.regimes.split(",") if item.strip()]
    if len(wells) != len(regimes):
        raise ValueError("--wells and --regimes must have the same number of entries")

    kriging_config = load_kriging_config(args.kriging_config)
    rows = []
    for well, regime in zip(wells, regimes):
        summary_path = args.input_root / well / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        with np.load(args.data_dir / f"{well}.npz", allow_pickle=False) as data:
            baseline = build_kriging_trajectory(data, kriging_config)
        if baseline is None:
            raise RuntimeError(f"Invalid kriging baseline for {well}")
        selected = summary["selected"]["score_regularized"]
        rows.append(
            {
                "well": well,
                "regime": regime,
                "n_eval": len(baseline["eval_idx"]),
                "n_curves": summary["curves"],
                "n_pseudo_anchors": summary["pseudo_anchors"],
                "baseline_rmse": summary["baseline"]["rmse_audit"],
                "selected_rmse": selected["rmse_audit"],
                "oracle_bank_rmse": summary["oracle_bank"]["rmse_audit"],
                "selected_label": selected["label"],
                "selected_max_correction": selected["maximum_abs_correction"],
                "score_rmse_spearman": summary["score_rmse_spearman"]["score_regularized"],
            }
        )

    frame = pd.DataFrame(rows)
    frame["selected_delta"] = frame.selected_rmse - frame.baseline_rmse
    frame["oracle_delta"] = frame.oracle_bank_rmse - frame.baseline_rmse
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out_dir / "per_well.csv", index=False)

    groups = []
    for regime, group in [("all", frame), *frame.groupby("regime", sort=False)]:
        groups.append(
            {
                "regime": regime,
                "wells": len(group),
                "points": int(group.n_eval.sum()),
                "pooled_baseline_rmse": pooled_rmse(group, "baseline_rmse"),
                "pooled_selected_rmse": pooled_rmse(group, "selected_rmse"),
                "pooled_oracle_bank_rmse": pooled_rmse(group, "oracle_bank_rmse"),
                "wells_selected_improved": int((group.selected_delta < 0).sum()),
                "wells_bank_contains_improvement": int((group.oracle_delta < 0).sum()),
                "median_score_rmse_spearman": float(group.score_rmse_spearman.median()),
            }
        )
    aggregate = pd.DataFrame(groups)
    aggregate.to_csv(args.out_dir / "by_regime.csv", index=False)
    (args.out_dir / "summary.json").write_text(
        json.dumps({"panel": rows, "aggregate": groups}, indent=2), encoding="utf-8"
    )

    positions = np.arange(len(frame))
    figure, axes = plt.subplots(2, 1, figsize=(15, 9), constrained_layout=True)
    axes[0].plot(positions, frame.baseline_rmse, "o-", label="Kriging baseline")
    axes[0].plot(positions, frame.selected_rmse, "o-", label="Global score selected")
    axes[0].plot(positions, frame.oracle_bank_rmse, "o--", label="Bank oracle (audit)")
    axes[0].set_ylabel("TVT RMSE (ft)")
    axes[0].set_xticks(positions, frame.well, rotation=45, ha="right")
    axes[0].legend()
    colors = {"stable": "#2563eb", "intermediate": "#ca8a04", "difficult": "#dc2626"}
    axes[1].bar(
        positions,
        frame.selected_delta,
        color=[colors[regime] for regime in frame.regime],
    )
    axes[1].axhline(0.0, color="black", linewidth=1)
    axes[1].set_ylabel("Selected - baseline RMSE (ft)")
    axes[1].set_xticks(positions, frame.well, rotation=45, ha="right")
    figure.savefig(args.out_dir / "panel_audit.png", dpi=170)
    plt.close(figure)

    print(aggregate.to_string(index=False), flush=True)
    print("\nPer well:\n" + frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
