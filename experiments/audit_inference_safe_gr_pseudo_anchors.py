#!/usr/bin/env python3
"""Generate GR pseudo-anchors from a kriging-centered local candidate family.

Unlike the oracle feasibility audit, this script never uses hidden TVT to
generate or select candidates.  Hidden TVT is loaded only after selection to
measure pseudo-anchor and corrected-path errors.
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
from scipy.signal import find_peaks

from audit_alias_free_gr_segments import (
    calibrate_observation_operator,
    fill_finite,
    finite_sorted,
    huber_mean,
    interp_typewell,
    parse_floats,
    row_correlation,
)
from audit_explicit_gr_roof_refinement import load_kriging_config
from audit_gr_pseudo_anchor_kriging import Config as CorrectionConfig
from audit_gr_pseudo_anchor_kriging import fit_correction, rmse
from audit_kriging_gr_similarity_correction import build_kriging_trajectory


@dataclass(frozen=True)
class Config:
    data_dir: str = "data/npz/rogii/train"
    kriging_config: str = "outputs/structural_kriging_blend_tail_clip003_full/config.json"
    well_id: str = "febb4411"
    out_dir: str = "outputs/inference_safe_gr_pseudo_anchors"
    windows_md_ft: str = "64,128,256"
    stride_md_ft: float = 16.0
    search_mode: str = "uniform"
    event_smoothing_md_ft: str = "4,16,32"
    event_quantile: float = 0.75
    event_min_spacing_md_ft: float = 24.0
    event_maximum_centers: int = 64
    uniform_control_stride_md_ft: float = 128.0
    shift_min_ft: float = -60.0
    shift_max_ft: float = 60.0
    shift_step_ft: float = 1.0
    slope_values: str = "-0.02,-0.01,0,0.01,0.02"
    curvature_values_ft: str = "-4,0,4"
    alias_exclusion_tvt_ft: float = 5.0
    intrinsic_alias_corr_max: float = 0.995
    observed_relative_margin_min: float = 0.10
    boundary_guard_ft: float = 3.0
    shape_penalty: float = 0.01
    consensus_md_ft: float = 96.0
    consensus_shift_ft: float = 3.0
    minimum_consensus_windows: int = 2
    minimum_consensus_scales: int = 2
    minimum_anchor_spacing_md_ft: float = 128.0
    maximum_pseudo_anchors: int = 12
    correction_controls: int = 5
    correction_smoothness: float = 1.0
    correction_ridge: float = 0.05
    max_correction_ft: float = 60.0
    calibration_blurs_md_ft: str = "0,2,4,8"


def robust_positive_score(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    median = float(np.median(values))
    scale = 1.4826 * float(np.median(np.abs(values - median)))
    if scale <= 1.0e-8:
        scale = max(float(np.std(values)), 1.0e-8)
    return np.maximum((values - median) / scale, 0.0)


def gr_event_centers(
    md: np.ndarray,
    gr_h: np.ndarray,
    first: int,
    last: int,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray, set[int]]:
    """Find persistent GR transitions and add a sparse uniform coverage control."""
    step = max(float(np.median(np.diff(md))), 1.0e-6)
    saliency_parts = []
    for width_ft in parse_floats(cfg.event_smoothing_md_ft):
        sigma_rows = max(float(width_ft) / step / 2.355, 0.5)
        smooth = gaussian_filter1d(gr_h, sigma=sigma_rows, mode="nearest")
        gradient = np.abs(np.gradient(smooth, md))
        curvature = np.abs(np.gradient(np.gradient(smooth, md), md))
        saliency_parts.append(robust_positive_score(gradient))
        saliency_parts.append(0.5 * robust_positive_score(curvature))
    saliency = np.mean(np.stack(saliency_parts, axis=0), axis=0)
    region = saliency[first : last + 1]
    threshold = float(np.quantile(region, cfg.event_quantile))
    distance_rows = max(1, int(round(cfg.event_min_spacing_md_ft / step)))
    peaks, _ = find_peaks(region, height=threshold, distance=distance_rows)
    event_indices = peaks + first
    if len(event_indices) > cfg.event_maximum_centers:
        order = np.argsort(saliency[event_indices])[::-1][: cfg.event_maximum_centers]
        event_indices = np.sort(event_indices[order])

    control_stride = max(1, int(round(cfg.uniform_control_stride_md_ft / step)))
    control_indices = np.arange(first, last + 1, control_stride, dtype=int)
    event_set = set(int(index) for index in event_indices)
    centers = np.unique(np.r_[event_indices, control_indices]).astype(int)
    return centers, saliency, event_set


def candidate_parameters(cfg: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shifts = np.arange(cfg.shift_min_ft, cfg.shift_max_ft + 0.5 * cfg.shift_step_ft, cfg.shift_step_ft)
    slopes = np.asarray(parse_floats(cfg.slope_values), dtype=np.float64)
    curvatures = np.asarray(parse_floats(cfg.curvature_values_ft), dtype=np.float64)
    shift, slope, curvature = np.meshgrid(shifts, slopes, curvatures, indexing="ij")
    return shift.ravel(), slope.ravel(), curvature.ravel()


def score_window(
    start: int,
    stop: int,
    md: np.ndarray,
    gr_h: np.ndarray,
    kriging_full: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    operator: dict[str, float],
    cfg: Config,
) -> dict:
    segment_md = md[start:stop]
    segment_gr = gr_h[start:stop]
    base = kriging_full[start:stop]
    center_md = float(0.5 * (segment_md[0] + segment_md[-1]))
    center_index = len(segment_md) // 2
    half_span = max(float(0.5 * (segment_md[-1] - segment_md[0])), 1.0)
    coordinate = (segment_md - center_md) / half_span
    quadratic = coordinate**2
    shift, slope, curvature = candidate_parameters(cfg)
    candidate_tvt = (
        base[None]
        + shift[:, None]
        + slope[:, None] * (segment_md - center_md)
        + curvature[:, None] * quadratic[None]
    )
    inside = (candidate_tvt.min(axis=1) >= tw_tvt[0]) & (candidate_tvt.max(axis=1) <= tw_tvt[-1])
    projected = interp_typewell(np.clip(candidate_tvt, tw_tvt[0], tw_tvt[-1]), tw_tvt, tw_gr)
    sigma = float(operator["sigma_rows"])
    if sigma > 0:
        projected = gaussian_filter1d(projected, sigma=sigma, axis=1, mode="nearest")
    transformed = float(operator["gain"]) * projected + float(operator["offset"])
    residual = (segment_gr[None] - transformed) / max(float(operator["residual_scale"]), 1.0e-6)
    energy = huber_mean(residual)
    energy += cfg.shape_penalty * (
        (slope / max(np.max(np.abs(parse_floats(cfg.slope_values))), 1.0e-6)) ** 2
        + (curvature / max(np.max(np.abs(parse_floats(cfg.curvature_values_ft))), 1.0e-6)) ** 2
    )
    energy[~inside] = np.inf

    shifts_unique = np.arange(cfg.shift_min_ft, cfg.shift_max_ft + 0.5 * cfg.shift_step_ft, cfg.shift_step_ft)
    profile = np.full(len(shifts_unique), np.inf, dtype=np.float64)
    best_shape_index = np.full(len(shifts_unique), -1, dtype=int)
    for index, value in enumerate(shifts_unique):
        members = np.flatnonzero(np.isclose(shift, value))
        local = members[int(np.argmin(energy[members]))]
        profile[index] = energy[local]
        best_shape_index[index] = local
    best_shift_index = int(np.argmin(profile))
    best_index = int(best_shape_index[best_shift_index])
    best_shift = float(shifts_unique[best_shift_index])
    aliases = np.abs(shifts_unique - best_shift) > cfg.alias_exclusion_tvt_ft
    best_alias_profile_index = int(np.flatnonzero(aliases)[np.argmin(profile[aliases])])
    observed_margin = float(profile[best_alias_profile_index] - profile[best_shift_index])
    observed_relative_margin = observed_margin / max(float(profile[best_shift_index]), 1.0e-6)

    selected_projection = projected[best_index]
    profile_projections = projected[best_shape_index]
    intrinsic_corr = row_correlation(selected_projection, profile_projections)
    best_intrinsic_alias_corr = float(np.max(intrinsic_corr[aliases]))
    boundary_distance = min(best_shift - cfg.shift_min_ft, cfg.shift_max_ft - best_shift)
    unique = bool(
        observed_relative_margin >= cfg.observed_relative_margin_min
        and best_intrinsic_alias_corr < cfg.intrinsic_alias_corr_max
        and boundary_distance >= cfg.boundary_guard_ft
    )
    selected_center_tvt = float(candidate_tvt[best_index, center_index])
    return {
        "start_index": start,
        "stop_index": stop,
        "md_start": float(segment_md[0]),
        "md_end": float(segment_md[-1]),
        "md_center": center_md,
        "window_md_ft": float(segment_md[-1] - segment_md[0] + np.median(np.diff(segment_md))),
        "estimated_tvt": selected_center_tvt,
        "kriging_tvt": float(base[center_index]),
        "selected_shift_ft": best_shift,
        "selected_slope": float(slope[best_index]),
        "selected_curvature_ft": float(curvature[best_index]),
        "energy": float(profile[best_shift_index]),
        "observed_margin": observed_margin,
        "observed_relative_margin": observed_relative_margin,
        "best_alias_shift_ft": float(shifts_unique[best_alias_profile_index]),
        "best_intrinsic_alias_corr": best_intrinsic_alias_corr,
        "boundary_distance_ft": float(boundary_distance),
        "unique": unique,
    }


def consensus_anchors(windows: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    candidates = windows[windows.unique.astype(bool)].sort_values("observed_margin", ascending=False)
    groups: list[list[pd.Series]] = []
    used: set[int] = set()
    for index, row in candidates.iterrows():
        if int(index) in used:
            continue
        compatible = candidates[
            (np.abs(candidates.md_center - row.md_center) <= cfg.consensus_md_ft)
            & (np.abs(candidates.selected_shift_ft - row.selected_shift_ft) <= cfg.consensus_shift_ft)
        ]
        if len(compatible) < cfg.minimum_consensus_windows:
            continue
        if compatible.window_md_ft.nunique() < cfg.minimum_consensus_scales:
            continue
        groups.append([member for _, member in compatible.iterrows()])
        used.update(int(item) for item in compatible.index)
    anchors = []
    for group in groups:
        weights = np.asarray([max(float(row.observed_margin), 1.0e-6) for row in group])
        anchors.append({
            "md": float(np.average([row.md_center for row in group], weights=weights)),
            "estimated_tvt": float(np.average([row.estimated_tvt for row in group], weights=weights)),
            "selected_shift_ft": float(np.average([row.selected_shift_ft for row in group], weights=weights)),
            "margin": float(np.min([row.observed_margin for row in group])),
            "window_count": int(len(group)),
            "scale_count": int(len(set(float(row.window_md_ft) for row in group))),
        })
    anchors.sort(key=lambda row: row["margin"], reverse=True)
    selected = []
    for anchor in anchors:
        if all(abs(anchor["md"] - other["md"]) >= cfg.minimum_anchor_spacing_md_ft for other in selected):
            selected.append(anchor)
        if len(selected) >= cfg.maximum_pseudo_anchors:
            break
    return pd.DataFrame(sorted(selected, key=lambda row: row["md"]))


def main() -> None:
    parser = argparse.ArgumentParser()
    for field in Config.__dataclass_fields__.values():
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)
    cfg = Config(**vars(parser.parse_args()))
    path = Path(cfg.data_dir) / f"{cfg.well_id}.npz"
    out_dir = Path(cfg.out_dir) / cfg.well_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(path, allow_pickle=False) as data:
        md = np.asarray(data["h_MD"], dtype=np.float64)
        gr_h = fill_finite(data["h_GR"])
        tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float64)
        visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
        tw_tvt, tw_gr = finite_sorted(data["t_TVT"], data["t_GR"])
        baseline = build_kriging_trajectory(data, load_kriging_config(Path(cfg.kriging_config)))
        tvt_true_audit = np.asarray(data["h_TVT"], dtype=np.float64)
    if baseline is None:
        raise RuntimeError("invalid kriging baseline")
    operator = calibrate_observation_operator(
        md, gr_h, tvt_input, visible, tw_tvt, tw_gr, parse_floats(cfg.calibration_blurs_md_ft)
    )
    eval_idx = np.asarray(baseline["eval_idx"], dtype=int)
    eval_md = md[eval_idx]
    kriging_eval = np.asarray(baseline["tvt_krig"], dtype=np.float64)
    kriging_full = np.interp(md, eval_md, kriging_eval, left=baseline["anchor_tvt"], right=kriging_eval[-1])
    step_md = max(float(np.median(np.diff(md))), 1.0e-6)
    stride_rows = max(1, int(round(cfg.stride_md_ft / step_md)))
    if cfg.search_mode == "event_guided":
        centers, event_saliency, event_indices = gr_event_centers(
            md, gr_h, int(eval_idx[0]), int(eval_idx[-1]), cfg
        )
    elif cfg.search_mode == "uniform":
        centers = np.empty(0, dtype=int)
        event_saliency = np.zeros(len(md), dtype=np.float64)
        event_indices = set()
    else:
        raise ValueError(f"Unsupported search mode: {cfg.search_mode}")
    rows = []
    for window_ft in parse_floats(cfg.windows_md_ft):
        width = max(16, int(round(window_ft / step_md)))
        if cfg.search_mode == "uniform":
            starts = range(int(eval_idx[0]), int(eval_idx[-1]) - width + 2, stride_rows)
        else:
            starts = sorted(
                {
                    int(np.clip(center - width // 2, int(eval_idx[0]), int(eval_idx[-1]) - width + 1))
                    for center in centers
                    if int(eval_idx[-1]) - width + 1 >= int(eval_idx[0])
                }
            )
        for start in starts:
            stop = start + width
            if stop > len(md):
                continue
            row = score_window(start, stop, md, gr_h, kriging_full, tw_tvt, tw_gr, operator, cfg)
            row["requested_window_md_ft"] = float(window_ft)
            center_index = int(np.argmin(np.abs(md - row["md_center"])))
            row["event_saliency"] = float(event_saliency[center_index])
            row["search_source"] = "event" if center_index in event_indices else "coverage"
            rows.append(row)
    windows = pd.DataFrame(rows)
    anchors = consensus_anchors(windows, cfg)

    correction_cfg = CorrectionConfig(
        correction_controls=cfg.correction_controls,
        smoothness=cfg.correction_smoothness,
        ridge=cfg.correction_ridge,
        max_correction_ft=cfg.max_correction_ft,
    )
    if len(anchors):
        pseudo_md = anchors.md.to_numpy(float)
        pseudo_tvt = anchors.estimated_tvt.to_numpy(float)
        pseudo_kriging = np.interp(pseudo_md, eval_md, kriging_eval)
        correction, coefficients = fit_correction(
            eval_md,
            baseline["anchor_md"],
            pseudo_md,
            pseudo_tvt - pseudo_kriging,
            anchors.margin.to_numpy(float),
            correction_cfg,
        )
    else:
        correction = np.zeros_like(kriging_eval)
        coefficients = np.zeros(cfg.correction_controls)
    corrected = kriging_eval + correction
    truth = tvt_true_audit[eval_idx]
    if len(anchors):
        anchors["true_tvt_audit"] = np.interp(anchors.md, md, tvt_true_audit)
        anchors["pseudo_error_audit"] = anchors.estimated_tvt - anchors.true_tvt_audit
    windows.to_csv(out_dir / "window_candidates.csv", index=False)
    anchors.to_csv(out_dir / "pseudo_anchors.csv", index=False)
    summary = {
        "config": asdict(cfg),
        "operator": operator,
        "windows": len(windows),
        "unique_windows": int(windows.unique.sum()),
        "pseudo_anchors": len(anchors),
        "coefficients": coefficients.tolist(),
        "rmse_kriging": rmse(kriging_eval, truth),
        "rmse_corrected": rmse(corrected, truth),
        "pseudo_anchor_rmse_audit": rmse(anchors.estimated_tvt.to_numpy(float), anchors.true_tvt_audit.to_numpy(float)) if len(anchors) else np.nan,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    axes[0].plot(eval_md, truth, color="black", lw=1.4, label="TVT true (audit)")
    axes[0].plot(eval_md, kriging_eval, color="#dc2626", lw=1.0, label="kriging")
    axes[0].plot(eval_md, corrected, color="#2563eb", lw=1.1, label="corrected")
    if len(anchors):
        axes[0].scatter(anchors.md, anchors.estimated_tvt, color="#16a34a", s=38, label="inference-safe pseudo-anchor")
    axes[0].legend(ncol=4)
    axes[0].set_ylabel("TVT (ft)")
    axes[1].scatter(windows.md_center, windows.selected_shift_ft, c=windows.observed_margin, s=8, cmap="viridis")
    if len(anchors):
        axes[1].scatter(anchors.md, anchors.selected_shift_ft, color="#dc2626", s=45)
    axes[1].set_ylabel("selected local shift (ft)")
    axes[1].set_xlabel("MD (ft)")
    figure.tight_layout()
    figure.savefig(out_dir / "diagnostic.png", dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)
    if len(anchors):
        print(anchors.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
