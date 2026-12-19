#!/usr/bin/env python3
"""Audit whether TVT after the deepest trajectory point repeats in reverse."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--z-smoothing-ft", type=float, default=101.0)
    parser.add_argument("--direction-window-ft", type=float, default=100.0)
    parser.add_argument("--audit-step-ft", type=float, default=2.0)
    parser.add_argument("--tolerances-ft", type=float, nargs="+", default=(0.5, 1.0, 2.0, 5.0))
    parser.add_argument("--minimum-branch-ft", type=float, default=200.0)
    parser.add_argument("--figures", type=int, default=9)
    return parser.parse_args()


def odd_window(width_ft: float, md: np.ndarray) -> int:
    step = float(np.nanmedian(np.diff(md)))
    value = max(5, int(round(width_ft / max(step, 1.0e-6))) | 1)
    maximum = len(md) if len(md) % 2 == 1 else len(md) - 1
    return min(value, maximum)


def deepest_point(md: np.ndarray, z: np.ndarray, smoothing_ft: float) -> tuple[int, np.ndarray]:
    window = odd_window(smoothing_ft, md)
    smoothed = savgol_filter(z, window, 2, mode="interp") if window >= 5 else z.copy()
    return int(np.nanargmin(smoothed)), smoothed


def physical_subsample(md: np.ndarray, start: int, stop: int, step_ft: float) -> np.ndarray:
    if stop <= start:
        return np.empty(0, dtype=np.int64)
    target = np.arange(md[start], md[stop - 1] + 0.5 * step_ft, step_ft)
    index = np.searchsorted(md, target).clip(start, stop - 1)
    return np.unique(index).astype(np.int64)


def unordered_coverage(reference: np.ndarray, query: np.ndarray, tolerance: float) -> float:
    ordered = np.sort(reference[np.isfinite(reference)])
    query = query[np.isfinite(query)]
    if len(ordered) == 0 or len(query) == 0:
        return float("nan")
    right = np.searchsorted(ordered, query).clip(0, len(ordered) - 1)
    left = np.maximum(right - 1, 0)
    error = np.minimum(np.abs(ordered[right] - query), np.abs(ordered[left] - query))
    return float(np.mean(error <= tolerance))


def monotone_match(
    reference: np.ndarray,
    query: np.ndarray,
    tolerance: float,
    reverse: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Greedily build an order-preserving many-to-one correspondence."""
    reference = np.asarray(reference, dtype=np.float64)
    query = np.asarray(query, dtype=np.float64)
    finite_reference = np.isfinite(reference)
    if int(finite_reference.sum()) == 0 or int(np.isfinite(query).sum()) == 0:
        return float("nan"), np.full(len(query), -1, np.int64), np.full(len(query), np.nan)
    bin_width = max(float(tolerance) / 2.0, 0.05)
    origin = float(np.nanmin(reference)) - tolerance
    bins: dict[int, list[int]] = {}
    for index in np.flatnonzero(finite_reference):
        key = int(math.floor((reference[index] - origin) / bin_width))
        bins.setdefault(key, []).append(int(index))
    assignment = np.full(len(query), -1, dtype=np.int64)
    error = np.full(len(query), np.nan, dtype=np.float64)
    boundary = len(reference) - 1 if reverse else 0
    for query_index, value in enumerate(query):
        if not np.isfinite(value):
            continue
        low = int(math.floor((value - tolerance - origin) / bin_width))
        high = int(math.floor((value + tolerance - origin) / bin_width))
        best_index = -1
        best_error = float("inf")
        for key in range(low, high + 1):
            candidates = bins.get(key)
            if not candidates:
                continue
            values = np.asarray(candidates)
            allowed = values[values <= boundary] if reverse else values[values >= boundary]
            if len(allowed) == 0:
                continue
            # Preserve order first; amplitude error breaks ties locally.
            candidate = int(allowed[-1] if reverse else allowed[0])
            candidate_error = abs(float(reference[candidate] - value))
            if candidate_error <= tolerance and (
                (reverse and candidate > best_index)
                or (not reverse and (best_index < 0 or candidate < best_index))
                or (candidate == best_index and candidate_error < best_error)
            ):
                best_index, best_error = candidate, candidate_error
        if best_index >= 0:
            assignment[query_index] = best_index
            error[query_index] = best_error
            boundary = best_index
    valid_query = np.isfinite(query)
    coverage = float(np.sum(assignment[valid_query] >= 0) / max(int(valid_query.sum()), 1))
    return coverage, assignment, error


def analyze(path: Path, args: argparse.Namespace) -> tuple[dict[str, float | str | bool], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as archive:
        well = str(archive["well_id"].item())
        md = archive["h_MD"].astype(np.float64)
        z = archive["h_Z"].astype(np.float64)
        tvt = archive["h_TVT"].astype(np.float64)
    finite = np.isfinite(md) & np.isfinite(z) & np.isfinite(tvt)
    md, z, tvt = md[finite], z[finite], tvt[finite]
    order = np.argsort(md, kind="stable")
    md, z, tvt = md[order], z[order], tvt[order]
    deepest, z_smooth = deepest_point(md, z, args.z_smoothing_ft)
    pre_index = physical_subsample(md, 0, deepest + 1, args.audit_step_ft)
    post_index = physical_subsample(md, deepest, len(md), args.audit_step_ft)
    pre_tvt, post_tvt = tvt[pre_index], tvt[post_index]
    direction_samples = max(3, int(round(args.direction_window_ft / max(np.median(np.diff(md)), 1.0e-6))))
    left = slice(max(0, deepest - direction_samples), deepest)
    right = slice(deepest + 1, min(len(md), deepest + 1 + direction_samples))
    dz_dmd = np.gradient(z_smooth, md)
    descent_before = float(np.nanmedian(dz_dmd[left])) < 0.0 if deepest > 0 else False
    ascent_after = float(np.nanmedian(dz_dmd[right])) > 0.0 if deepest + 1 < len(md) else False
    branch_valid = (
        deepest > 0
        and deepest + 1 < len(md)
        and md[deepest] - md[0] >= args.minimum_branch_ft
        and md[-1] - md[deepest] >= args.minimum_branch_ft
    )
    row: dict[str, float | str | bool] = {
        "well_id": well,
        "deepest_md": float(md[deepest]),
        "deepest_z": float(z_smooth[deepest]),
        "pre_span_md_ft": float(md[deepest] - md[0]),
        "post_span_md_ft": float(md[-1] - md[deepest]),
        "descent_before": descent_before,
        "ascent_after": ascent_after,
        "valid_two_branches": branch_valid,
        "deepest_tvt": float(tvt[deepest]),
    }
    assignments: dict[float, np.ndarray] = {}
    for tolerance in args.tolerances_ft:
        unordered = unordered_coverage(pre_tvt, post_tvt, tolerance)
        reverse, assignment, error = monotone_match(pre_tvt, post_tvt, tolerance, True)
        forward, _, _ = monotone_match(pre_tvt, post_tvt, tolerance, False)
        valid_match = assignment >= 0
        assigned = assignment[valid_match]
        post_position = np.flatnonzero(valid_match)
        matched_pre_tvt_span = (
            float(np.ptp(pre_tvt[assigned])) if len(assigned) >= 2 else 0.0
        )
        matched_post_tvt_span = (
            float(np.ptp(post_tvt[post_position])) if len(post_position) >= 2 else 0.0
        )
        matched_pre_md_span = (
            float(np.ptp(md[pre_index][assigned])) if len(assigned) >= 2 else 0.0
        )
        rank_correlation = (
            float(pd.Series(post_position).corr(pd.Series(assigned), method="spearman"))
            if len(assigned) >= 3
            else float("nan")
        )
        row.update(
            {
                f"unordered_coverage_{tolerance:g}ft": unordered,
                f"reverse_coverage_{tolerance:g}ft": reverse,
                f"forward_coverage_{tolerance:g}ft": forward,
                f"reverse_advantage_{tolerance:g}ft": reverse - forward,
                f"reverse_match_rmse_{tolerance:g}ft": float(np.sqrt(np.nanmean(error * error))) if np.any(np.isfinite(error)) else float("nan"),
                f"matched_index_spearman_{tolerance:g}ft": rank_correlation,
                f"matched_pre_tvt_span_{tolerance:g}ft": matched_pre_tvt_span,
                f"matched_post_tvt_span_{tolerance:g}ft": matched_post_tvt_span,
                f"matched_pre_md_span_{tolerance:g}ft": matched_pre_md_span,
            }
        )
        assignments[float(tolerance)] = assignment
    record = {
        "md": md,
        "z": z,
        "z_smooth": z_smooth,
        "tvt": tvt,
        "deepest": np.asarray([deepest]),
        "pre_index": pre_index,
        "post_index": post_index,
        "assignment": assignments[float(args.tolerances_ft[min(2, len(args.tolerances_ft) - 1)])],
    }
    return row, record


def plot_case(row: pd.Series, record: dict[str, np.ndarray], destination: Path, tolerance: float) -> None:
    md, z, tvt = record["md"], record["z"], record["tvt"]
    deepest = int(record["deepest"][0])
    pre_index, post_index = record["pre_index"], record["post_index"]
    assignment = record["assignment"]
    matched = assignment >= 0
    figure, axes = plt.subplots(4, 1, figsize=(16, 12), constrained_layout=True)
    axes[0].plot(md, z, color="0.7", lw=0.7, label="Z brut")
    axes[0].plot(md, record["z_smooth"], color="black", lw=1.1, label="Z lisse")
    axes[0].axvline(md[deepest], color="#d1495b", ls="--", label="point le plus profond")
    axes[0].set_ylabel("Z")
    axes[0].legend()
    axes[1].plot(md[: deepest + 1], tvt[: deepest + 1], color="#00798c", label="avant")
    axes[1].plot(md[deepest:], tvt[deepest:], color="#f4a261", label="après")
    axes[1].axvline(md[deepest], color="#d1495b", ls="--")
    axes[1].set_ylabel("TVT vrai")
    axes[1].legend()
    distance_pre = md[deepest] - md[pre_index]
    distance_post = md[post_index] - md[deepest]
    axes[2].plot(distance_pre[::-1], tvt[pre_index][::-1], color="#00798c", label="avant, lu en sens inverse")
    axes[2].plot(distance_post, tvt[post_index], color="#f4a261", label="après")
    axes[2].set_xlabel("distance MD au point profond (ft)")
    axes[2].set_ylabel("TVT")
    axes[2].legend()
    axes[3].scatter(md[post_index][matched], md[pre_index][assignment[matched]], s=5, alpha=0.5)
    axes[3].set_xlabel("MD après")
    axes[3].set_ylabel("MD correspondant avant")
    axes[3].set_title(
        f"Correspondance TVT inversée à {tolerance:g} ft; "
        f"couverture={row[f'reverse_coverage_{tolerance:g}ft']:.3f}"
    )
    figure.suptitle(str(row["well_id"]))
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def summarize(frame: pd.DataFrame, tolerances: list[float]) -> dict[str, object]:
    valid = frame[frame["valid_two_branches"]].copy()
    summary: dict[str, object] = {
        "wells": len(frame),
        "valid_two_branch_wells": len(valid),
        "descent_then_ascent_fraction": float((frame["descent_before"] & frame["ascent_after"]).mean()),
    }
    for tolerance in tolerances:
        keys = [
            f"unordered_coverage_{tolerance:g}ft",
            f"reverse_coverage_{tolerance:g}ft",
            f"forward_coverage_{tolerance:g}ft",
            f"reverse_advantage_{tolerance:g}ft",
            f"matched_index_spearman_{tolerance:g}ft",
        ]
        summary[f"tolerance_{tolerance:g}ft"] = {
            key: {
                "median": float(valid[key].median()),
                "q25": float(valid[key].quantile(0.25)),
                "q75": float(valid[key].quantile(0.75)),
                "mean": float(valid[key].mean()),
            }
            for key in keys
        }
    return summary


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float | str | bool]] = []
    records: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted(args.npz_root.glob("*.npz")):
        row, record = analyze(path, args)
        rows.append(row)
        records[str(row["well_id"])] = record
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir / "per_well_reverse_tvt.csv", index=False)
    summary = summarize(frame, [float(value) for value in args.tolerances_ft])
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tolerance = float(args.tolerances_ft[min(2, len(args.tolerances_ft) - 1)])
    valid = frame[frame["valid_two_branches"]].sort_values(f"reverse_coverage_{tolerance:g}ft")
    if len(valid):
        selected = np.unique(
            np.linspace(0, len(valid) - 1, min(args.figures, len(valid))).round().astype(int)
        )
        figure_dir = args.out_dir / "figures"
        figure_dir.mkdir(exist_ok=True)
        for position in selected:
            row = valid.iloc[int(position)]
            well = str(row["well_id"])
            plot_case(row, records[well], figure_dir / f"{well}.png", tolerance)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
