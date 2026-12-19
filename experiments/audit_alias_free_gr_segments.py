#!/usr/bin/env python3
"""Identify contiguous hidden-well segments without stratigraphic aliases.

For audit only, the true local TVT deformation is retained while the segment is
translated across the complete Typewell.  This isolates positional aliases
without confusing them with errors in the candidate trajectory shape.

Two tests are kept separate:

* intrinsic uniqueness: does the oracle Typewell projection have another
  highly correlated occurrence elsewhere in the Typewell?
* observed uniqueness: after calibrating a simple Typewell -> GR_h observation
  operator on the visible anchor, does the true translation beat every remote
  translation when compared with measured GR_h?

Hidden TVT is used only to construct the oracle audit family.  This is not an
inference algorithm.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


@dataclass(frozen=True)
class Config:
    data_dir: str = "data/npz/rogii/train"
    well_id: str = "febb4411"
    out_dir: str = "outputs/alias_free_gr_segments"
    windows_md_ft: str = "64,128,256"
    stride_md_ft: float = 16.0
    offset_step_tvt_ft: float = 1.0
    alias_exclusion_tvt_ft: float = 5.0
    intrinsic_alias_corr_max: float = 0.90
    observed_true_tolerance_tvt_ft: float = 2.0
    observed_margin_min: float = 0.10
    minimum_run_windows: int = 2
    calibration_blurs_md_ft: str = "0,2,4,8"


def parse_floats(text: str) -> tuple[float, ...]:
    return tuple(float(value.strip()) for value in str(text).split(",") if value.strip())


def finite_sorted(axis: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    axis = np.asarray(axis, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(axis) & np.isfinite(values)
    order = np.argsort(axis[valid])
    axis, values = axis[valid][order], values[valid][order]
    keep = np.r_[True, np.diff(axis) > 1.0e-8]
    return axis[keep], values[keep]


def interp_typewell(query: np.ndarray, tvt: np.ndarray, gr: np.ndarray) -> np.ndarray:
    shape = query.shape
    values = np.interp(query.ravel(), tvt, gr, left=np.nan, right=np.nan)
    return values.reshape(shape)


def robust_scale(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 1.0
    scale = float(1.4826 * np.median(np.abs(values - np.median(values))))
    return scale if np.isfinite(scale) and scale > 1.0e-6 else max(float(np.std(values)), 1.0)


def fill_finite(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if finite.sum() < 2:
        return np.nan_to_num(values, nan=0.0)
    indices = np.arange(len(values))
    return np.interp(indices, indices[finite], values[finite])


def huber_mean(residual: np.ndarray, delta: float = 1.5, axis: int = -1) -> np.ndarray:
    absolute = np.abs(residual)
    loss = np.where(absolute <= delta, 0.5 * residual**2, delta * (absolute - 0.5 * delta))
    return np.mean(loss, axis=axis)


def fit_affine(source: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    valid = np.isfinite(source) & np.isfinite(target)
    if valid.sum() < 16 or np.std(source[valid]) < 1.0e-8:
        return 1.0, 0.0
    design = np.column_stack([source[valid], np.ones(valid.sum())])
    coefficient = np.linalg.lstsq(design, target[valid], rcond=None)[0]
    return float(coefficient[0]), float(coefficient[1])


def calibrate_observation_operator(
    md: np.ndarray,
    gr_h: np.ndarray,
    tvt_input: np.ndarray,
    visible: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    blur_scales: tuple[float, ...],
) -> dict[str, float]:
    projected = interp_typewell(tvt_input, tw_tvt, tw_gr)
    step = max(float(np.median(np.diff(md))), 1.0e-6)
    best: dict[str, float] | None = None
    for blur_ft in blur_scales:
        sigma_rows = max(float(blur_ft) / step / 2.355, 0.0)
        filled = fill_finite(projected)
        blurred = gaussian_filter1d(filled, sigma=sigma_rows, mode="nearest") if sigma_rows > 0 else filled
        gain, offset = fit_affine(blurred[visible], gr_h[visible])
        prediction = gain * blurred + offset
        residual = gr_h[visible] - prediction[visible]
        residual = residual[np.isfinite(residual)]
        scale = robust_scale(residual)
        score = float(np.mean(np.minimum((residual / scale) ** 2, 9.0))) if residual.size else float("inf")
        candidate = {
            "blur_md_ft": float(blur_ft),
            "sigma_rows": sigma_rows,
            "gain": gain,
            "offset": offset,
            "residual_scale": scale,
            "calibration_score": score,
        }
        if best is None or score < best["calibration_score"]:
            best = candidate
    if best is None:
        raise RuntimeError("observation operator calibration failed")
    return best


def row_correlation(reference: np.ndarray, candidates: np.ndarray) -> np.ndarray:
    reference = reference - np.nanmean(reference)
    candidates = candidates - np.nanmean(candidates, axis=1, keepdims=True)
    numerator = np.nansum(candidates * reference[None], axis=1)
    denominator = np.sqrt(np.nansum(candidates**2, axis=1) * np.nansum(reference**2))
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 1.0e-10)


def analyze_window(
    start: int,
    stop: int,
    md: np.ndarray,
    tvt_true: np.ndarray,
    gr_h: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    operator: dict[str, float],
    cfg: Config,
) -> dict[str, float | int | bool]:
    segment_tvt = tvt_true[start:stop]
    segment_gr = gr_h[start:stop]
    lower = float(tw_tvt[0] - np.min(segment_tvt))
    upper = float(tw_tvt[-1] - np.max(segment_tvt))
    step = float(cfg.offset_step_tvt_ft)
    offsets = np.arange(np.ceil(lower / step) * step, np.floor(upper / step) * step + 0.5 * step, step)
    if offsets.size < 3:
        raise ValueError("segment has fewer than three feasible translations")
    if not np.any(np.isclose(offsets, 0.0)):
        offsets = np.sort(np.r_[offsets, 0.0])
    candidate_tvt = np.clip(
        segment_tvt[None] + offsets[:, None], float(tw_tvt[0]), float(tw_tvt[-1])
    )
    projected = interp_typewell(candidate_tvt, tw_tvt, tw_gr)
    true_index = int(np.argmin(np.abs(offsets)))
    intrinsic_corr = row_correlation(projected[true_index], projected)

    sigma = float(operator["sigma_rows"])
    transformed = gaussian_filter1d(projected, sigma=sigma, axis=1, mode="nearest") if sigma > 0 else projected
    transformed = float(operator["gain"]) * transformed + float(operator["offset"])
    residual = (segment_gr[None] - transformed) / max(float(operator["residual_scale"]), 1.0e-6)
    observed_energy = huber_mean(residual)

    aliases = np.abs(offsets) > float(cfg.alias_exclusion_tvt_ft)
    if not aliases.any():
        raise ValueError("segment has no remote translation")
    best_alias_local = int(np.argmin(observed_energy[aliases]))
    alias_indices = np.flatnonzero(aliases)
    best_alias_index = int(alias_indices[best_alias_local])
    best_index = int(np.argmin(observed_energy))
    best_intrinsic_alias = float(np.max(intrinsic_corr[aliases]))
    true_energy = float(observed_energy[true_index])
    best_alias_energy = float(observed_energy[best_alias_index])
    observed_margin = best_alias_energy - true_energy
    intrinsic_unique = best_intrinsic_alias < float(cfg.intrinsic_alias_corr_max)
    observed_unique = (
        abs(float(offsets[best_index])) <= float(cfg.observed_true_tolerance_tvt_ft)
        and observed_margin >= float(cfg.observed_margin_min)
    )
    return {
        "start_index": start,
        "stop_index": stop,
        "md_start": float(md[start]),
        "md_end": float(md[stop - 1]),
        "md_center": float(0.5 * (md[start] + md[stop - 1])),
        "tvt_center": float(np.median(segment_tvt)),
        "candidate_count": int(len(offsets)),
        "best_offset_tvt_ft": float(offsets[best_index]),
        "best_alias_offset_tvt_ft": float(offsets[best_alias_index]),
        "true_observed_energy": true_energy,
        "best_alias_observed_energy": best_alias_energy,
        "observed_margin": observed_margin,
        "best_intrinsic_alias_corr": best_intrinsic_alias,
        "intrinsic_margin": 1.0 - best_intrinsic_alias,
        "intrinsic_unique": bool(intrinsic_unique),
        "observed_unique": bool(observed_unique),
        "alias_free": bool(intrinsic_unique and observed_unique),
    }


def merge_runs(rows: pd.DataFrame, cfg: Config, window_ft: float, flag: str) -> pd.DataFrame:
    selected = rows[rows[flag].astype(bool)].sort_values("md_center")
    if selected.empty:
        return pd.DataFrame(columns=["kind", "window_md_ft", "md_start", "md_end", "md_span", "window_count"])
    groups: list[list[pd.Series]] = []
    current: list[pd.Series] = []
    maximum_gap = 1.5 * float(cfg.stride_md_ft)
    previous_center = None
    for _, row in selected.iterrows():
        if previous_center is None or float(row.md_center) - previous_center <= maximum_gap:
            current.append(row)
        else:
            groups.append(current)
            current = [row]
        previous_center = float(row.md_center)
    if current:
        groups.append(current)
    output = []
    for group in groups:
        if len(group) < int(cfg.minimum_run_windows):
            continue
        output.append({
            "kind": flag,
            "window_md_ft": float(window_ft),
            "md_start": float(group[0].md_start),
            "md_end": float(group[-1].md_end),
            "md_span": float(group[-1].md_end - group[0].md_start),
            "window_count": int(len(group)),
            "minimum_observed_margin": float(min(row.observed_margin for row in group)),
            "maximum_intrinsic_alias_corr": float(max(row.best_intrinsic_alias_corr for row in group)),
            "median_best_offset_tvt_ft": float(np.median([row.best_offset_tvt_ft for row in group])),
        })
    return pd.DataFrame(output)


def make_figure(
    md: np.ndarray,
    tvt: np.ndarray,
    gr_h: np.ndarray,
    transformed_true: np.ndarray,
    visible: np.ndarray,
    rows: pd.DataFrame,
    runs: pd.DataFrame,
    out_path: Path,
) -> None:
    windows = sorted(rows["window_md_ft"].unique())
    figure, axes = plt.subplots(3, 1, figsize=(17, 11), sharex=True)
    axes[0].plot(md, tvt, color="black", lw=1.0, label="TVT true (audit)")
    axes[1].plot(md, gr_h, color="black", lw=0.8, label="GR_h")
    axes[1].plot(md, transformed_true, color="#2563eb", lw=0.8, alpha=0.8, label="Typewell(TVT true), operator calibrated")
    for _, run in runs.iterrows():
        color = {"intrinsic_unique": "#f59e0b", "observed_unique": "#0ea5e9", "alias_free": "#22c55e"}.get(run.kind, "#94a3b8")
        alpha = 0.08 if run.kind != "alias_free" else 0.16
        for axis in axes[:2]:
            axis.axvspan(run.md_start, run.md_end, color=color, alpha=alpha)
    for window in windows:
        group = rows[rows["window_md_ft"].eq(window)]
        axes[2].plot(group.md_center, group.observed_margin, lw=0.8, label=f"observed margin {window:g} ft")
        unique = group[group.alias_free.astype(bool)]
        axes[2].scatter(unique.md_center, unique.observed_margin, s=9)
    anchor_md = float(np.max(md[visible]))
    for axis in axes:
        axis.axvline(anchor_md, color="#dc2626", ls="--", lw=0.8, label="anchor")
        axis.grid(alpha=0.15)
    axes[0].set_ylabel("TVT (ft)")
    axes[1].set_ylabel("GR")
    axes[2].set_ylabel("alias margin")
    axes[2].set_xlabel("MD (ft)")
    axes[0].legend(ncol=3)
    axes[1].legend(ncol=3)
    axes[2].legend(ncol=3)
    figure.tight_layout()
    figure.savefig(out_path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    for field in Config.__dataclass_fields__.values():
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)
    cfg = Config(**vars(parser.parse_args()))
    path = Path(cfg.data_dir) / f"{cfg.well_id}.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    out_dir = Path(cfg.out_dir) / cfg.well_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(path, allow_pickle=False) as data:
        md = np.asarray(data["h_MD"], dtype=np.float64)
        tvt = np.asarray(data["h_TVT"], dtype=np.float64)
        tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float64)
        gr_h = np.asarray(data["h_GR"], dtype=np.float64)
        visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
        evaluation = np.asarray(data["h_eval_mask"], dtype=bool) & np.isfinite(tvt)
        tw_tvt, tw_gr = finite_sorted(data["t_TVT"], data["t_GR"])
    gr_h = fill_finite(gr_h)
    operator = calibrate_observation_operator(
        md, gr_h, tvt_input, visible, tw_tvt, tw_gr, parse_floats(cfg.calibration_blurs_md_ft)
    )
    projected_true = interp_typewell(tvt, tw_tvt, tw_gr)
    projected_true_filled = fill_finite(projected_true)
    transformed_true = gaussian_filter1d(projected_true_filled, sigma=operator["sigma_rows"], mode="nearest") if operator["sigma_rows"] > 0 else projected_true_filled
    transformed_true = operator["gain"] * transformed_true + operator["offset"]

    all_rows, all_runs = [], []
    eval_indices = np.flatnonzero(evaluation)
    step_md = max(float(np.median(np.diff(md))), 1.0e-6)
    stride_rows = max(1, int(round(cfg.stride_md_ft / step_md)))
    for window_ft in parse_floats(cfg.windows_md_ft):
        width = max(16, int(round(window_ft / step_md)))
        starts = range(int(eval_indices[0]), int(eval_indices[-1]) - width + 2, stride_rows)
        rows = []
        for start in starts:
            stop = start + width
            if stop > len(md) or not evaluation[start:stop].all():
                continue
            row = analyze_window(start, stop, md, tvt, gr_h, tw_tvt, tw_gr, operator, cfg)
            row["window_md_ft"] = float(window_ft)
            rows.append(row)
        frame = pd.DataFrame(rows)
        all_rows.append(frame)
        all_runs.append(merge_runs(frame, cfg, window_ft, "intrinsic_unique"))
        all_runs.append(merge_runs(frame, cfg, window_ft, "observed_unique"))
        all_runs.append(merge_runs(frame, cfg, window_ft, "alias_free"))
    windows = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    runs = pd.concat(all_runs, ignore_index=True) if all_runs else pd.DataFrame()
    windows.to_csv(out_dir / "window_alias_metrics.csv", index=False)
    windows[windows.alias_free.astype(bool)].to_csv(out_dir / "alias_free_windows.csv", index=False)
    runs.to_csv(out_dir / "all_segment_runs.csv", index=False)
    runs[runs.kind.eq("intrinsic_unique")].to_csv(out_dir / "intrinsic_unique_segments.csv", index=False)
    runs[runs.kind.eq("alias_free")].to_csv(out_dir / "alias_free_segments.csv", index=False)
    summary = {
        "config": asdict(cfg),
        "well": cfg.well_id,
        "operator": operator,
        "windows": int(len(windows)),
        "intrinsic_unique_windows": int(windows.intrinsic_unique.sum()),
        "observed_unique_windows": int(windows.observed_unique.sum()),
        "alias_free_windows": int(windows.alias_free.sum()),
        "intrinsic_unique_runs": int((runs.kind == "intrinsic_unique").sum()) if len(runs) else 0,
        "observed_unique_runs": int((runs.kind == "observed_unique").sum()) if len(runs) else 0,
        "alias_free_runs": int((runs.kind == "alias_free").sum()) if len(runs) else 0,
        "alias_free_md_coverage_ft": float(runs.loc[runs.kind == "alias_free", "md_span"].sum()) if len(runs) else 0.0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_figure(md, tvt, gr_h, transformed_true, visible, windows, runs, out_dir / "alias_free_segments.png")
    print(json.dumps(summary, indent=2), flush=True)
    if len(runs):
        print(runs.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
