#!/usr/bin/env python3
"""Score a compact bank of pseudo-anchor-recalibrated kriging curves globally."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr

from audit_alias_free_gr_segments import (
    calibrate_observation_operator,
    fill_finite,
    finite_sorted,
    huber_mean,
    interp_typewell,
    parse_floats,
)
from audit_explicit_gr_roof_refinement import linear_basis, load_kriging_config, ncc, standardized
from audit_gr_pseudo_anchor_kriging import Config as CorrectionConfig
from audit_gr_pseudo_anchor_kriging import fit_correction, rmse
from audit_kriging_gr_similarity_correction import build_kriging_trajectory


@dataclass(frozen=True)
class Config:
    data_dir: str = "data/npz/rogii/train"
    kriging_config: str = "outputs/structural_kriging_blend_tail_clip003_full/config.json"
    pseudo_root: str = "outputs/inference_safe_gr_pseudo_anchors"
    well_id: str = "febb4411"
    out_dir: str = "outputs/recalibrated_curve_global_scoring"
    maximum_pairs: int = 80
    score_scales_md_ft: str = "0,4,16,64"
    correction_controls: int = 5
    correction_smoothness: float = 1.0
    correction_ridge: float = 0.05
    max_correction_ft: float = 60.0
    kriging_guard_tolerance_ft: float = 1.0
    amplitude_penalty: float = 0.002
    curvature_penalty: float = 0.02


def fit_guarded_correction(
    eval_md: np.ndarray,
    anchor_md: float,
    pseudo_md: np.ndarray,
    pseudo_residual: np.ndarray,
    pseudo_margin: np.ndarray,
    guard_md: np.ndarray,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit the smooth correction while forcing zero correction at kriging guards."""
    if len(pseudo_md) == 0:
        return np.zeros_like(eval_md), np.zeros(cfg.correction_controls)
    if len(guard_md) == 0:
        correction_cfg = CorrectionConfig(
            correction_controls=cfg.correction_controls,
            smoothness=cfg.correction_smoothness,
            ridge=cfg.correction_ridge,
            max_correction_ft=cfg.max_correction_ft,
        )
        return fit_correction(
            eval_md, anchor_md, pseudo_md, pseudo_residual, pseudo_margin, correction_cfg
        )

    basis = linear_basis(eval_md, anchor_md, cfg.correction_controls)
    columns = basis[:, 1:]
    sampled = np.column_stack(
        [np.interp(pseudo_md, eval_md, columns[:, column]) for column in range(columns.shape[1])]
    )
    weights = np.clip(pseudo_margin / 0.10, 1.0, 10.0)
    weighted = sampled * np.sqrt(weights[:, None])
    target = pseudo_residual * np.sqrt(weights)
    difference = np.diff(np.eye(cfg.correction_controls), n=2, axis=0)[:, 1:]
    system = weighted.T @ weighted
    system += float(cfg.correction_smoothness) * (difference.T @ difference)
    system += float(cfg.correction_ridge) * np.eye(columns.shape[1])
    rhs = weighted.T @ target

    constraints = np.column_stack(
        [np.interp(guard_md, eval_md, columns[:, column]) for column in range(columns.shape[1])]
    )
    # KKT solve: the lower block imposes correction(guard_md) == 0 exactly.
    kkt = np.block(
        [
            [system, constraints.T],
            [constraints, np.zeros((len(guard_md), len(guard_md)), dtype=np.float64)],
        ]
    )
    kkt_rhs = np.r_[rhs, np.zeros(len(guard_md), dtype=np.float64)]
    solution = np.linalg.lstsq(kkt, kkt_rhs, rcond=None)[0]
    coefficients = np.r_[0.0, solution[: columns.shape[1]]]
    maximum = float(np.max(np.abs(coefficients)))
    if maximum > cfg.max_correction_ft:
        coefficients *= cfg.max_correction_ft / maximum
    return basis @ coefficients, coefficients


def build_bank(
    eval_md: np.ndarray,
    kriging: np.ndarray,
    anchor_md: float,
    anchors: pd.DataFrame,
    cfg: Config,
) -> list[dict]:
    anchors = anchors.copy()
    anchors["kriging_residual"] = anchors.estimated_tvt.to_numpy(float) - np.interp(
        anchors.md.to_numpy(float), eval_md, kriging
    )
    guard_mask = anchors.kriging_residual.abs() <= cfg.kriging_guard_tolerance_ft
    guard_md = anchors.loc[guard_mask, "md"].to_numpy(float)
    movable_indices = np.flatnonzero(~guard_mask.to_numpy())
    subsets: list[tuple[int, ...]] = [tuple()]
    subsets.extend((int(index),) for index in movable_indices)
    pairs = list(itertools.combinations((int(index) for index in movable_indices), 2))
    pairs.sort(key=lambda pair: -(float(anchors.iloc[pair[0]].margin) + float(anchors.iloc[pair[1]].margin)))
    subsets.extend(pairs[: cfg.maximum_pairs])
    if len(movable_indices) > 1:
        subsets.append(tuple(int(index) for index in movable_indices))
    records = []
    seen = set()
    for subset in subsets:
        if subset in seen:
            continue
        seen.add(subset)
        if not subset:
            correction = np.zeros_like(kriging)
            coefficients = np.zeros(cfg.correction_controls)
            label = "baseline"
        else:
            selected = anchors.iloc[list(subset)]
            pseudo_md = selected.md.to_numpy(float)
            residual = selected.estimated_tvt.to_numpy(float) - np.interp(pseudo_md, eval_md, kriging)
            correction, coefficients = fit_guarded_correction(
                eval_md,
                anchor_md,
                pseudo_md,
                residual,
                selected.margin.to_numpy(float),
                guard_md,
                cfg,
            )
            label = "anchors_" + "_".join(str(index) for index in subset)
        records.append({
            "label": label,
            "subset": subset,
            "curve": kriging + correction,
            "correction": correction,
            "coefficients": coefficients,
            "guard_count": len(guard_md),
        })
    return records


def curve_scores(
    curve: np.ndarray,
    correction: np.ndarray,
    md: np.ndarray,
    gr_h: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    operator: dict,
    cfg: Config,
) -> dict[str, float]:
    projected = interp_typewell(np.clip(curve, tw_tvt[0], tw_tvt[-1]), tw_tvt, tw_gr)
    sigma = float(operator["sigma_rows"])
    if sigma > 0:
        projected = gaussian_filter1d(projected, sigma=sigma, mode="nearest")
    transformed = float(operator["gain"]) * projected + float(operator["offset"])
    scale = max(float(operator["residual_scale"]), 1.0e-6)
    step = max(float(np.median(np.diff(md))), 1.0e-6)
    huber_parts, ncc_parts = [], []
    for width_ft in parse_floats(cfg.score_scales_md_ft):
        sigma_rows = max(float(width_ft) / step / 2.355, 0.0)
        observed = gaussian_filter1d(gr_h, sigma=sigma_rows, mode="nearest") if sigma_rows > 0 else gr_h
        candidate = gaussian_filter1d(transformed, sigma=sigma_rows, mode="nearest") if sigma_rows > 0 else transformed
        huber_parts.append(float(huber_mean((observed - candidate) / scale)))
        ncc_parts.append(float(ncc(standardized(observed), standardized(candidate))))
    amplitude = float(np.mean(correction**2))
    curvature = float(np.mean(np.diff(correction, n=2) ** 2)) if len(correction) > 2 else 0.0
    multiscale_huber = float(np.mean(huber_parts))
    multiscale_ncc = float(np.mean(ncc_parts))
    return {
        "score_huber": multiscale_huber,
        "score_negative_ncc": -multiscale_ncc,
        "score_regularized": multiscale_huber + cfg.amplitude_penalty * amplitude + cfg.curvature_penalty * curvature,
        "projected_gr": transformed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for field in Config.__dataclass_fields__.values():
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)
    cfg = Config(**vars(parser.parse_args()))
    path = Path(cfg.data_dir) / f"{cfg.well_id}.npz"
    anchor_path = Path(cfg.pseudo_root) / cfg.well_id / "pseudo_anchors.csv"
    if not anchor_path.exists():
        raise FileNotFoundError(anchor_path)
    anchors = pd.read_csv(anchor_path)
    out_dir = Path(cfg.out_dir) / cfg.well_id
    out_dir.mkdir(parents=True, exist_ok=True)
    with np.load(path, allow_pickle=False) as data:
        md_all = np.asarray(data["h_MD"], dtype=np.float64)
        gr_all = fill_finite(data["h_GR"])
        tvt_true = np.asarray(data["h_TVT"], dtype=np.float64)
        tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float64)
        visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
        tw_tvt, tw_gr = finite_sorted(data["t_TVT"], data["t_GR"])
        baseline = build_kriging_trajectory(data, load_kriging_config(Path(cfg.kriging_config)))
    if baseline is None:
        raise RuntimeError("invalid kriging baseline")
    operator = calibrate_observation_operator(md_all, gr_all, tvt_input, visible, tw_tvt, tw_gr, (0.0, 2.0, 4.0, 8.0))
    eval_idx = np.asarray(baseline["eval_idx"], dtype=int)
    md = md_all[eval_idx]
    gr_h = gr_all[eval_idx]
    truth = tvt_true[eval_idx]
    kriging = np.asarray(baseline["tvt_krig"], dtype=np.float64)
    bank = build_bank(md, kriging, baseline["anchor_md"], anchors, cfg)
    rows = []
    for record in bank:
        scores = curve_scores(record["curve"], record["correction"], md, gr_h, tw_tvt, tw_gr, operator, cfg)
        record.update(scores)
        rows.append({
            "label": record["label"],
            "anchor_count": len(record["subset"]),
            "anchor_indices": json.dumps(list(record["subset"])),
            "rmse_audit": rmse(record["curve"], truth),
            "score_huber": scores["score_huber"],
            "score_negative_ncc": scores["score_negative_ncc"],
            "score_regularized": scores["score_regularized"],
            "maximum_abs_correction": float(np.max(np.abs(record["correction"]))),
            "kriging_guard_count": record["guard_count"],
        })
    table = pd.DataFrame(rows)
    table.to_csv(out_dir / "curve_bank_scores.csv", index=False)
    score_names = ["score_huber", "score_negative_ncc", "score_regularized"]
    selected = {name: table.loc[table[name].idxmin()].to_dict() for name in score_names}
    oracle = table.loc[table.rmse_audit.idxmin()].to_dict()
    baseline_row = table[table.label.eq("baseline")].iloc[0].to_dict()
    correlations = {
        name: float(spearmanr(table[name], table.rmse_audit).statistic) for name in score_names
    }
    summary = {
        "config": asdict(cfg),
        "well": cfg.well_id,
        "curves": len(table),
        "pseudo_anchors": len(anchors),
        "kriging_guards": int(bank[0]["guard_count"]),
        "baseline": baseline_row,
        "oracle_bank": oracle,
        "selected": selected,
        "score_rmse_spearman": correlations,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    best_labels = {"baseline", str(oracle["label"])} | {str(row["label"]) for row in selected.values()}
    figure, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
    axes[0].plot(md, truth, color="black", lw=1.5, label="TVT true (audit)")
    colors = ["#dc2626", "#2563eb", "#16a34a", "#9333ea", "#ea580c"]
    for color, label in zip(colors, sorted(best_labels)):
        record = next(item for item in bank if item["label"] == label)
        row = table[table.label.eq(label)].iloc[0]
        axes[0].plot(md, record["curve"], color=color, lw=1.0, label=f"{label} | {row.rmse_audit:.2f} ft")
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].set_ylabel("TVT (ft)")
    axes[1].scatter(table.score_huber, table.rmse_audit, c=table.anchor_count, cmap="viridis", s=22)
    axes[1].set_xlabel("global multiscale Huber score")
    axes[1].set_ylabel("TVT RMSE audit (ft)")
    figure.tight_layout()
    figure.savefig(out_dir / "global_scoring_audit.png", dpi=160)
    plt.close(figure)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
