#!/usr/bin/env python3
"""Audit PF scores against TVT error on completed segment-PF outputs.

This is an evaluation-only pass. It never changes the generated path.  It
compares global and per-segment GR evidence with the audited TVT error so the
next PF change can target the score that actually fails.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def signed_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan")
    x = x[mask]
    y = y[mask]
    if np.std(x) <= 1.0e-12 or np.std(y) <= 1.0e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def robust_standardize(x: np.ndarray) -> np.ndarray:
    median = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - median)))
    scale = max(1.4826 * mad, 1.0e-6)
    return (x - median) / scale


def ncc(x: np.ndarray, y: np.ndarray) -> float:
    return signed_corr(robust_standardize(x), robust_standardize(y))


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    return float(np.sqrt(np.mean((x[mask] - y[mask]) ** 2))) if mask.any() else float("nan")


def mae(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    return float(np.mean(np.abs(x[mask] - y[mask]))) if mask.any() else float("nan")


def score_case(path_file: Path, segment_file: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
    path = pd.read_csv(path_file)
    future = ~path["visible"].astype(bool).to_numpy()
    valid = future & np.isfinite(path["GR_h"]) & np.isfinite(path["GR_typewell_at_map"])
    gr_h = path["GR_h"].to_numpy(float)
    gr_map = path["GR_typewell_at_map"].to_numpy(float)
    tvt_error = np.abs(path["PF_map"].to_numpy(float) - path["TVT_true"].to_numpy(float))
    observed = gr_h[valid]
    projected = gr_map[valid]
    d_observed = np.diff(observed)
    d_projected = np.diff(projected)
    global_row: dict[str, object] = {
        "well_id": str(path["well_id"].iloc[0]),
        "n_eval": int(valid.sum()),
        "tvt_rmse": rmse(path.loc[future, "PF_map"].to_numpy(float), path.loc[future, "TVT_true"].to_numpy(float)),
        "tvt_mae": mae(path.loc[future, "PF_map"].to_numpy(float), path.loc[future, "TVT_true"].to_numpy(float)),
        "gr_ncc": ncc(observed, projected) if len(observed) >= 3 else float("nan"),
        "gr_rmse": rmse(observed, projected),
        "gr_mae": mae(observed, projected),
        "gr_derivative_ncc": ncc(d_observed, d_projected) if len(d_observed) >= 3 else float("nan"),
        "gr_signed_corr": signed_corr(observed, projected),
        "gr_error_p95": float(np.nanpercentile(np.abs(observed - projected), 95)) if len(observed) else float("nan"),
        "tvt_error_p95": float(np.nanpercentile(tvt_error[future], 95)) if np.isfinite(tvt_error[future]).any() else float("nan"),
    }

    segments = pd.read_csv(segment_file)
    segment_rows: list[dict[str, object]] = []
    md = path["MD"].to_numpy(float)
    for row in segments.to_dict("records"):
        mask = (
            future
            & (md >= float(row["segment_start_MD"]))
            & (md <= float(row["segment_end_MD"]))
            & np.isfinite(gr_h)
            & np.isfinite(gr_map)
        )
        if int(mask.sum()) < 3:
            continue
        local_h = gr_h[mask]
        local_map = gr_map[mask]
        local_tvt_error = tvt_error[mask]
        segment_rows.append(
            {
                "well_id": global_row["well_id"],
                "segment_start_MD": row["segment_start_MD"],
                "segment_end_MD": row["segment_end_MD"],
                "n_eval": int(mask.sum()),
                "segment_tvt_mae": float(np.nanmean(local_tvt_error)),
                "segment_tvt_rmse": float(np.sqrt(np.nanmean(local_tvt_error**2))),
                "segment_gr_ncc": ncc(local_h, local_map),
                "segment_gr_rmse": rmse(local_h, local_map),
                "segment_gr_derivative_ncc": ncc(np.diff(local_h), np.diff(local_map)) if len(local_h) >= 4 else float("nan"),
                "best_score": row.get("best_score", np.nan),
                "ESS": row.get("ESS", np.nan),
                "self_reverse_correlation": row.get("self_reverse_correlation", np.nan),
                "self_forward_correlation": row.get("self_forward_correlation", np.nan),
                "GR_h_autocorrelation": row.get("GR_h_autocorrelation", np.nan),
            }
        )
    return global_row, segment_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dirs", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    global_rows: list[dict[str, object]] = []
    segment_rows: list[dict[str, object]] = []
    for input_dir in args.input_dirs:
        for path_file in sorted(input_dir.glob("*_path.csv")):
            segment_file = input_dir / path_file.name.replace("_path.csv", "_segments.csv")
            if not segment_file.exists():
                continue
            global_row, local_rows = score_case(path_file, segment_file)
            global_row["run"] = input_dir.name
            for row in local_rows:
                row["run"] = input_dir.name
            global_rows.append(global_row)
            segment_rows.extend(local_rows)

    global_table = pd.DataFrame(global_rows)
    segment_table = pd.DataFrame(segment_rows)
    global_table.to_csv(args.out_dir / "global_scores.csv", index=False)
    segment_table.to_csv(args.out_dir / "segment_scores.csv", index=False)

    correlations: dict[str, float] = {}
    if not segment_table.empty:
        target = segment_table["segment_tvt_rmse"].to_numpy(float)
        for column in [
            "best_score",
            "ESS",
            "self_reverse_correlation",
            "self_forward_correlation",
            "GR_h_autocorrelation",
            "segment_gr_ncc",
            "segment_gr_rmse",
            "segment_gr_derivative_ncc",
        ]:
            correlations[f"corr_{column}_vs_segment_tvt_rmse"] = signed_corr(
                segment_table[column].to_numpy(float), target
            )

    per_run_correlations: dict[str, dict[str, float]] = {}
    if not segment_table.empty:
        for run, group in segment_table.groupby("run", sort=True):
            target = group["segment_tvt_rmse"].to_numpy(float)
            per_run_correlations[str(run)] = {
                f"corr_{column}_vs_segment_tvt_rmse": signed_corr(
                    group[column].to_numpy(float), target
                )
                for column in [
                    "best_score",
                    "ESS",
                    "self_reverse_correlation",
                    "self_forward_correlation",
                    "GR_h_autocorrelation",
                    "segment_gr_ncc",
                    "segment_gr_rmse",
                    "segment_gr_derivative_ncc",
                ]
            }

    report = [
        "# PF score audit",
        "",
        "This audit does not modify any generated path.",
        "",
        f"Global cases: {len(global_table)}; segment cases: {len(segment_table)}.",
        "",
        "## Correlations with segment TVT RMSE",
        "",
    ]
    report.extend(f"- `{key}`: {value:.4f}" for key, value in correlations.items())
    report.extend(["", "## Correlations by run", ""])
    for run, values in per_run_correlations.items():
        report.append(f"### {run}")
        report.extend(f"- `{key}`: {value:.4f}" for key, value in values.items())
    report.extend(["", "## Global scores", "", global_table.to_string(index=False)])
    (args.out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (args.out_dir / "summary.json").write_text(
        json.dumps({"global_cases": len(global_table), "segment_cases": len(segment_table), "correlations": correlations, "per_run_correlations": per_run_correlations}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"global_cases": len(global_table), "segment_cases": len(segment_table), "correlations": correlations, "per_run_correlations": per_run_correlations}, indent=2))


if __name__ == "__main__":
    main()
