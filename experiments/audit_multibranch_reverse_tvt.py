#!/usr/bin/env python3
"""Detect persistent trajectory events and audit reverse TVT branch matches."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from audit_deepest_point_reverse_tvt import monotone_match, unordered_coverage


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scales-ft", type=float, nargs="+", default=(25.0, 50.0, 100.0, 200.0))
    parser.add_argument("--direction-window-ft", type=float, default=75.0)
    parser.add_argument("--velocity-threshold", type=float, default=0.002)
    parser.add_argument("--minimum-z-excursion-ft", type=float, default=1.0)
    parser.add_argument("--minimum-velocity-change", type=float, default=0.005)
    parser.add_argument("--merge-radius-ft", type=float, default=50.0)
    parser.add_argument("--minimum-scale-persistence", type=int, default=2)
    parser.add_argument("--minimum-branch-ft", type=float, default=100.0)
    parser.add_argument("--audit-step-ft", type=float, default=2.0)
    parser.add_argument("--tolerance-ft", type=float, default=2.0)
    parser.add_argument("--minimum-matched-tvt-span-ft", type=float, default=10.0)
    parser.add_argument("--minimum-unordered-coverage", type=float, default=0.5)
    parser.add_argument("--max-wells", type=int, default=0)
    parser.add_argument("--figures", type=int, default=12)
    return parser.parse_args()


def odd_window(width_ft: float, md: np.ndarray) -> int:
    step = float(np.nanmedian(np.diff(md)))
    value = max(5, int(round(width_ft / max(step, 1.0e-6))) | 1)
    maximum = len(md) if len(md) % 2 == 1 else len(md) - 1
    return min(value, maximum)


def smooth(md: np.ndarray, values: np.ndarray, width_ft: float) -> np.ndarray:
    window = odd_window(width_ft, md)
    return savgol_filter(values, window, 2, mode="interp") if window >= 5 else values.copy()


def sign_crossings(values: np.ndarray) -> np.ndarray:
    sign = np.sign(values).astype(np.int8)
    nonzero = np.flatnonzero(sign)
    if not len(nonzero):
        return np.empty(0, np.int64)
    sign[: nonzero[0]] = sign[nonzero[0]]
    for index in range(nonzero[0] + 1, len(sign)):
        if sign[index] == 0:
            sign[index] = sign[index - 1]
    return np.flatnonzero(sign[1:] != sign[:-1]) + 1


def candidates_at_scale(
    md: np.ndarray,
    z: np.ndarray,
    scale_ft: float,
    args: argparse.Namespace,
) -> tuple[list[dict[str, float | str]], list[dict[str, float | str]], np.ndarray]:
    z_smooth = smooth(md, z, scale_ft)
    velocity = np.gradient(z_smooth, md)
    acceleration = np.gradient(velocity, md)
    half = max(3, int(round(args.direction_window_ft / max(np.median(np.diff(md)), 1.0e-6))))
    turns: list[dict[str, float | str]] = []
    for index in sign_crossings(velocity):
        if index < half or index + half >= len(md):
            continue
        before = float(np.median(velocity[index - half : index]))
        after = float(np.median(velocity[index : index + half]))
        if before * after >= 0.0 or min(abs(before), abs(after)) < args.velocity_threshold:
            continue
        left_excursion = abs(float(z_smooth[index] - z_smooth[index - half]))
        right_excursion = abs(float(z_smooth[index + half] - z_smooth[index]))
        if min(left_excursion, right_excursion) < args.minimum_z_excursion_ft:
            continue
        turns.append(
            {
                "md": float(md[index]),
                "index": int(index),
                "event_type": "valley" if before < 0.0 < after else "crest",
                "scale_ft": float(scale_ft),
                "before_velocity": before,
                "after_velocity": after,
            }
        )
    inflections: list[dict[str, float | str]] = []
    for index in sign_crossings(acceleration):
        if index < half or index + half >= len(md):
            continue
        before_velocity = float(np.median(velocity[index - half : index]))
        after_velocity = float(np.median(velocity[index : index + half]))
        if abs(after_velocity - before_velocity) < args.minimum_velocity_change:
            continue
        before_acceleration = float(np.median(acceleration[index - half : index]))
        after_acceleration = float(np.median(acceleration[index : index + half]))
        if before_acceleration * after_acceleration >= 0.0:
            continue
        inflections.append(
            {
                "md": float(md[index]),
                "index": int(index),
                "event_type": "inflection",
                "scale_ft": float(scale_ft),
                "before_velocity": before_velocity,
                "after_velocity": after_velocity,
            }
        )
    return turns, inflections, z_smooth


def merge_persistent_events(
    events: list[dict[str, float | str]],
    md: np.ndarray,
    radius_ft: float,
    minimum_persistence: int,
) -> list[dict[str, float | str | int]]:
    merged: list[dict[str, float | str | int]] = []
    for event_type in sorted({str(event["event_type"]) for event in events}):
        selected = sorted(
            (event for event in events if event["event_type"] == event_type),
            key=lambda event: float(event["md"]),
        )
        groups: list[list[dict[str, float | str]]] = []
        for event in selected:
            if not groups or float(event["md"]) - float(groups[-1][-1]["md"]) > radius_ft:
                groups.append([event])
            else:
                groups[-1].append(event)
        for group in groups:
            scales = sorted({float(event["scale_ft"]) for event in group})
            if len(scales) < minimum_persistence:
                continue
            event_md = float(np.median([float(event["md"]) for event in group]))
            index = int(np.argmin(np.abs(md - event_md)))
            merged.append(
                {
                    "md": float(md[index]),
                    "index": index,
                    "event_type": event_type,
                    "scale_persistence": len(scales),
                    "minimum_scale_ft": min(scales),
                    "maximum_scale_ft": max(scales),
                }
            )
    return sorted(merged, key=lambda event: int(event["index"]))


def subsample(md: np.ndarray, start: int, stop: int, step_ft: float) -> np.ndarray:
    target = np.arange(md[start], md[stop - 1] + 0.5 * step_ft, step_ft)
    return np.unique(np.searchsorted(md, target).clip(start, stop - 1)).astype(np.int64)


def build_branches(
    md: np.ndarray,
    z_smooth: np.ndarray,
    turns: list[dict[str, float | str | int]],
    minimum_span_ft: float,
) -> list[dict[str, float | str | int]]:
    boundaries = [0] + [int(event["index"]) for event in turns] + [len(md) - 1]
    velocity = np.gradient(z_smooth, md)
    branches: list[dict[str, float | str | int]] = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        if right <= left or md[right] - md[left] < minimum_span_ft:
            continue
        median_velocity = float(np.median(velocity[left : right + 1]))
        direction = "ascending" if median_velocity > 0.0 else "descending"
        branches.append(
            {
                "branch_id": len(branches),
                "start_index": left,
                "end_index": right,
                "start_md": float(md[left]),
                "end_md": float(md[right]),
                "span_md_ft": float(md[right] - md[left]),
                "direction": direction,
                "median_dz_dmd": median_velocity,
            }
        )
    return branches


def branch_pair_metrics(
    md: np.ndarray,
    tvt: np.ndarray,
    reference: dict[str, float | str | int],
    query: dict[str, float | str | int],
    args: argparse.Namespace,
) -> dict[str, float | int | str]:
    reference_index = subsample(
        md, int(reference["start_index"]), int(reference["end_index"]) + 1, args.audit_step_ft
    )
    query_index = subsample(
        md, int(query["start_index"]), int(query["end_index"]) + 1, args.audit_step_ft
    )
    reference_tvt, query_tvt = tvt[reference_index], tvt[query_index]
    unordered = unordered_coverage(reference_tvt, query_tvt, args.tolerance_ft)
    if not np.isfinite(unordered) or unordered < args.minimum_unordered_coverage:
        return {
            "reference_branch": int(reference["branch_id"]),
            "query_branch": int(query["branch_id"]),
            "reference_direction": str(reference["direction"]),
            "query_direction": str(query["direction"]),
            "unordered_coverage": unordered,
            "reverse_coverage": float("nan"),
            "forward_coverage": float("nan"),
            "reverse_advantage": float("nan"),
            "matched_index_spearman": float("nan"),
            "matched_tvt_span_ft": 0.0,
            "matched_md_span_ft": 0.0,
            "match_rmse_ft": float("nan"),
            "meaningful_reverse": False,
            "exact_match_evaluated": False,
        }
    reverse, assignment, error = monotone_match(
        reference_tvt, query_tvt, args.tolerance_ft, True
    )
    forward, _, _ = monotone_match(reference_tvt, query_tvt, args.tolerance_ft, False)
    matched = assignment >= 0
    assigned = assignment[matched]
    query_position = np.flatnonzero(matched)
    spearman = (
        float(pd.Series(query_position).corr(pd.Series(assigned), method="spearman"))
        if len(assigned) >= 3 and len(np.unique(assigned)) >= 2
        else float("nan")
    )
    matched_tvt_span = float(np.ptp(reference_tvt[assigned])) if len(assigned) >= 2 else 0.0
    matched_md_span = float(np.ptp(md[reference_index][assigned])) if len(assigned) >= 2 else 0.0
    meaningful = bool(
        reverse >= 0.5
        and reverse - forward >= 0.1
        and np.isfinite(spearman)
        and spearman <= -0.8
        and matched_tvt_span >= args.minimum_matched_tvt_span_ft
    )
    return {
        "reference_branch": int(reference["branch_id"]),
        "query_branch": int(query["branch_id"]),
        "reference_direction": str(reference["direction"]),
        "query_direction": str(query["direction"]),
        "unordered_coverage": unordered,
        "reverse_coverage": reverse,
        "forward_coverage": forward,
        "reverse_advantage": reverse - forward,
        "matched_index_spearman": spearman,
        "matched_tvt_span_ft": matched_tvt_span,
        "matched_md_span_ft": matched_md_span,
        "match_rmse_ft": float(np.sqrt(np.nanmean(error * error))) if np.any(np.isfinite(error)) else float("nan"),
        "meaningful_reverse": meaningful,
        "exact_match_evaluated": True,
    }


def analyze_well(path: Path, args: argparse.Namespace):
    with np.load(path, allow_pickle=False) as archive:
        well = str(archive["well_id"].item())
        md = archive["h_MD"].astype(np.float64)
        z = archive["h_Z"].astype(np.float64)
        tvt = archive["h_TVT"].astype(np.float64)
    finite = np.isfinite(md) & np.isfinite(z) & np.isfinite(tvt)
    md, z, tvt = md[finite], z[finite], tvt[finite]
    order = np.argsort(md, kind="stable")
    md, z, tvt = md[order], z[order], tvt[order]
    all_turns, all_inflections = [], []
    smoothed = None
    for scale in args.scales_ft:
        turns, inflections, current_smooth = candidates_at_scale(md, z, scale, args)
        all_turns.extend(turns)
        all_inflections.extend(inflections)
        if scale == min(args.scales_ft, key=lambda value: abs(value - 100.0)):
            smoothed = current_smooth
    if smoothed is None:
        smoothed = smooth(md, z, 100.0)
    turns = merge_persistent_events(
        all_turns, md, args.merge_radius_ft, args.minimum_scale_persistence
    )
    inflections = merge_persistent_events(
        all_inflections, md, args.merge_radius_ft, args.minimum_scale_persistence
    )
    branches = build_branches(md, smoothed, turns, args.minimum_branch_ft)
    pairs = []
    for query_position, query in enumerate(branches):
        candidates = [
            reference
            for reference in branches[:query_position]
            if reference["direction"] != query["direction"]
        ]
        for reference in candidates:
            pairs.append(branch_pair_metrics(md, tvt, reference, query, args))
    for event in turns:
        event["well_id"] = well
    for event in inflections:
        event["well_id"] = well
    for branch in branches:
        branch["well_id"] = well
    for pair in pairs:
        pair["well_id"] = well
    finite_reverse = [
        float(pair["reverse_coverage"])
        for pair in pairs
        if np.isfinite(float(pair["reverse_coverage"]))
    ]
    summary = {
        "well_id": well,
        "turn_count": len(turns),
        "inflection_count": len(inflections),
        "branch_count": len(branches),
        "opposite_branch_pairs": len(pairs),
        "meaningful_reverse_pairs": sum(bool(pair["meaningful_reverse"]) for pair in pairs),
        "has_meaningful_reverse": any(bool(pair["meaningful_reverse"]) for pair in pairs),
        "best_reverse_coverage": max(finite_reverse, default=float("nan")),
        "best_matched_tvt_span_ft": max((float(pair["matched_tvt_span_ft"]) for pair in pairs), default=0.0),
    }
    record = {"md": md, "z": z, "z_smooth": smoothed, "tvt": tvt}
    return summary, turns, inflections, branches, pairs, record


def plot_well(
    summary: pd.Series,
    record: dict[str, np.ndarray],
    turns: pd.DataFrame,
    inflections: pd.DataFrame,
    branches: pd.DataFrame,
    pairs: pd.DataFrame,
    destination: Path,
) -> None:
    md, z, tvt = record["md"], record["z"], record["tvt"]
    figure, axes = plt.subplots(3, 1, figsize=(17, 11), constrained_layout=True)
    axes[0].plot(md, z, color="0.75", lw=0.6)
    axes[0].plot(md, record["z_smooth"], color="black", lw=1.0)
    if len(turns):
        axes[0].scatter(turns["md"], np.interp(turns["md"], md, record["z_smooth"]), marker="v", s=40, color="#d1495b", label="changement vertical")
    if len(inflections):
        axes[0].scatter(inflections["md"], np.interp(inflections["md"], md, record["z_smooth"]), marker="x", s=35, color="#6a4c93", label="inflexion")
    axes[0].set_ylabel("Z")
    axes[0].legend(loc="best")
    colors = {"descending": "#00798c", "ascending": "#f4a261"}
    for branch in branches.itertuples(index=False):
        sl = slice(int(branch.start_index), int(branch.end_index) + 1)
        axes[1].plot(md[sl], tvt[sl], color=colors[str(branch.direction)], lw=1.0)
        axes[1].text(float(branch.start_md), float(tvt[int(branch.start_index)]), f"B{branch.branch_id}", fontsize=8)
    axes[1].set_ylabel("TVT vrai")
    axes[1].set_xlabel("MD")
    if len(pairs):
        matrix_size = int(branches["branch_id"].max()) + 1
        matrix = np.full((matrix_size, matrix_size), np.nan)
        for pair in pairs.itertuples(index=False):
            matrix[int(pair.reference_branch), int(pair.query_branch)] = float(pair.reverse_coverage)
        image = axes[2].imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis", origin="lower", aspect="auto")
        figure.colorbar(image, ax=axes[2], label="couverture TVT inversée")
    axes[2].set_xlabel("branche requête")
    axes[2].set_ylabel("branche antérieure")
    figure.suptitle(
        f"{summary['well_id']} | turns={summary['turn_count']} | "
        f"inflexions={summary['inflection_count']} | reverse={summary['has_meaningful_reverse']}"
    )
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries, turn_rows, inflection_rows, branch_rows, pair_rows = [], [], [], [], []
    records = {}
    paths = sorted(args.npz_root.glob("*.npz"))
    if args.max_wells > 0:
        paths = paths[: args.max_wells]
    for path_index, path in enumerate(paths, start=1):
        summary, turns, inflections, branches, pairs, record = analyze_well(path, args)
        summaries.append(summary)
        turn_rows.extend(turns)
        inflection_rows.extend(inflections)
        branch_rows.extend(branches)
        pair_rows.extend(pairs)
        records[str(summary["well_id"])] = record
        if path_index % 50 == 0:
            print(f"processed {path_index}/{len(paths)} wells", flush=True)
    wells = pd.DataFrame(summaries)
    turns = pd.DataFrame(turn_rows)
    inflections = pd.DataFrame(inflection_rows)
    branches = pd.DataFrame(branch_rows)
    pairs = pd.DataFrame(pair_rows)
    wells.to_csv(args.out_dir / "per_well_events.csv", index=False)
    turns.to_csv(args.out_dir / "turning_points.csv", index=False)
    inflections.to_csv(args.out_dir / "inflection_points.csv", index=False)
    branches.to_csv(args.out_dir / "branches.csv", index=False)
    pairs.to_csv(args.out_dir / "opposite_branch_matches.csv", index=False)
    payload = {
        "wells": len(wells),
        "wells_with_turns": int((wells["turn_count"] > 0).sum()),
        "turning_points": len(turns),
        "inflection_points": len(inflections),
        "branches": len(branches),
        "opposite_branch_pairs": len(pairs),
        "exact_branch_pairs": int(pairs["exact_match_evaluated"].sum()) if len(pairs) else 0,
        "meaningful_reverse_pairs": int(pairs["meaningful_reverse"].sum()) if len(pairs) else 0,
        "wells_with_meaningful_reverse": int(wells["has_meaningful_reverse"].sum()),
        "wells_with_meaningful_reverse_fraction": float(wells["has_meaningful_reverse"].mean()),
        "turn_count_quantiles": wells["turn_count"].quantile([0.25, 0.5, 0.75, 0.9]).to_dict(),
        "inflection_count_quantiles": wells["inflection_count"].quantile([0.25, 0.5, 0.75, 0.9]).to_dict(),
        "best_reverse_coverage_quantiles": wells["best_reverse_coverage"].quantile([0.25, 0.5, 0.75, 0.9]).to_dict(),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    candidates = wells[wells["branch_count"] >= 2].sort_values("best_reverse_coverage")
    if len(candidates):
        selected = np.unique(np.linspace(0, len(candidates) - 1, min(args.figures, len(candidates))).round().astype(int))
        figure_dir = args.out_dir / "figures"
        figure_dir.mkdir(exist_ok=True)
        for position in selected:
            row = candidates.iloc[int(position)]
            well = str(row["well_id"])
            plot_well(
                row,
                records[well],
                turns[turns["well_id"] == well],
                inflections[inflections["well_id"] == well],
                branches[branches["well_id"] == well],
                pairs[pairs["well_id"] == well],
                figure_dir / f"{well}.png",
            )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
