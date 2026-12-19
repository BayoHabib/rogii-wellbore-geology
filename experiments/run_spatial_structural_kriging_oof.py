#!/usr/bin/env python3
"""Fold-safe inter-well spatial kriging of A=TVT+Z with anchor conditioning."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.spatial_structural_kriging import fit_anisotropic_variogram, universal_kriging, zero_mean_kriging
from models.typewell_grouped_split import assign_typewell_grouped_folds, typewell_content_signature


@dataclass(frozen=True)
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/spatial_structural_kriging_oof"
    folds: int = 5
    fold: int = 0
    split_mode: str = "well"
    seed: int = 0
    controls_per_well: int = 12
    neighbor_wells: int = 16
    same_typewell_quota: int = 8
    evaluation_stride: int = 4
    trend_order: int = 1
    mean_mode: str = "relative_zero"
    typewell_rho: float = 0.25
    anchor_noise: float = 1.0e-6
    maximum_variogram_pairs: int = 50_000
    max_train_wells: int = 0
    max_validation_wells: int = 0
    validation_offset: int = 0
    validation_wells: str = ""
    plot_examples: int = 0
    absolute_shortlist_wells: int = 0
    regional_range_ft: float = 0.0
    trajectory_distance_mode: str = "minimum"
    source_control_scope: str = "all"
    variogram_control_scope: str = "all"
    structural_target: str = "delta_a"
    confidence_regularization: str = "none"
    consensus_tau_ft: float = 16.0
    export_neighbor_ensemble: int = 0
    export_neighbor_contributions: int = 0


def eligible_control_indices(
    valid: np.ndarray,
    visible: np.ndarray,
    evaluation: np.ndarray,
    scope: str,
) -> np.ndarray:
    if scope == "all":
        return np.flatnonzero(valid)
    if scope == "post_anchor":
        anchor = int(np.flatnonzero(visible)[-1])
        homologous = evaluation & (np.arange(len(valid)) > anchor)
        return np.flatnonzero(valid & homologous)
    raise ValueError(f"Unsupported source control scope: {scope}")


def structural_control_values(
    tvt: np.ndarray,
    z: np.ndarray,
    indices: np.ndarray,
    anchor: int,
    tvt_input: np.ndarray,
    target: str,
) -> np.ndarray:
    if target == "delta_a":
        return tvt[indices] + z[indices] - (tvt_input[anchor] + z[anchor])
    if target == "delta_tvt":
        return tvt[indices] - tvt_input[anchor]
    raise ValueError(f"Unsupported structural target: {target}")


def sampled_controls(
    path: Path,
    count: int,
    scope: str = "all",
    structural_target: str = "delta_a",
) -> dict:
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data["h_X"], dtype=np.float64)
        y = np.asarray(data["h_Y"], dtype=np.float64)
        z = np.asarray(data["h_Z"], dtype=np.float64)
        tvt = np.asarray(data["h_TVT"], dtype=np.float64)
        tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float64)
        visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
        evaluation = np.asarray(data["h_eval_mask"], dtype=bool)
        t_tvt = np.asarray(data["t_TVT"], dtype=np.float64)
        t_gr = np.asarray(data["t_GR"], dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & np.isfinite(tvt)
    indices = eligible_control_indices(valid, visible, evaluation, scope)
    if len(indices) < 2:
        raise ValueError(f"No structural controls in {path}")
    xy_all = np.column_stack([x[indices], y[indices]])
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy_all, axis=0), axis=1))]
    targets = np.linspace(0.0, max(float(distance[-1]), 1.0), min(count, len(indices)))
    chosen = np.unique([int(np.argmin(np.abs(distance - target))) for target in targets])
    idx = indices[chosen]
    anchor = int(np.flatnonzero(visible)[-1])
    anchor_xy = np.asarray([x[anchor], y[anchor]])
    anchor_a = float(tvt_input[anchor] + z[anchor])
    return {
        "well": path.stem,
        "typewell": typewell_content_signature(path),
        "xy": np.column_stack([x[idx], y[idx]]) - anchor_xy,
        "anchor_xy_absolute": anchor_xy,
        "a": structural_control_values(tvt, z, idx, anchor, tvt_input, structural_target),
        "descriptor": typewell_descriptor(t_tvt, t_gr),
    }


def typewell_descriptor(tvt: np.ndarray, gr: np.ndarray, size: int = 128) -> np.ndarray:
    valid = np.isfinite(tvt) & np.isfinite(gr)
    order = np.argsort(tvt[valid], kind="stable")
    coordinate, values = tvt[valid][order], gr[valid][order]
    coordinate, unique = np.unique(coordinate, return_index=True)
    values = values[unique]
    grid = np.linspace(coordinate[0], coordinate[-1], size)
    descriptor = np.interp(grid, coordinate, values)
    descriptor -= np.median(descriptor)
    scale = 1.4826 * np.median(np.abs(descriptor))
    return descriptor / max(float(scale), 1.0e-6)


def descriptor_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(abs(np.dot(left, right)) / denominator) if denominator > 1.0e-12 else 0.0


def fold_assignment(paths: list[Path], cfg: Config) -> dict[Path, int]:
    if cfg.split_mode == "typewell_grouped":
        return assign_typewell_grouped_folds(paths, cfg.folds, cfg.seed)
    if cfg.split_mode != "well":
        raise ValueError(f"Unsupported split mode: {cfg.split_mode}")
    ordered = sorted(paths)
    return {path: index % cfg.folds for index, path in enumerate(ordered)}


def select_neighbors(target: dict, controls: list[dict], cfg: Config) -> list[dict]:
    if cfg.absolute_shortlist_wells > 0:
        controls = sorted(
            controls,
            key=lambda record: float(np.linalg.norm(record["anchor_xy_absolute"] - target["anchor_xy_absolute"])),
        )[: cfg.absolute_shortlist_wells]
    query_sample = target["query_xy"][:: max(1, len(target["query_xy"]) // 32)]
    ranked, typewell_ranked = [], []
    for record in controls:
        components = trajectory_distance_components(record["xy"], query_sample)
        distance = trajectory_distance_score(components, cfg.trajectory_distance_mode)
        ranked.append((distance, record))
        typewell_ranked.append((descriptor_similarity(target["descriptor"], record["descriptor"]), record))
    ranked.sort(key=lambda item: item[0])
    typewell_ranked.sort(key=lambda item: item[0], reverse=True)
    selected = [record for _, record in typewell_ranked[: cfg.same_typewell_quota]]
    selected_ids = {record["well"] for record in selected}
    for _, record in ranked:
        if record["well"] not in selected_ids:
            selected.append(record)
            selected_ids.add(record["well"])
        if len(selected) >= cfg.neighbor_wells:
            break
    return selected


def load_target(path: Path, stride: int) -> dict | None:
    with np.load(path, allow_pickle=False) as data:
        md = np.asarray(data["h_MD"], dtype=np.float64)
        x = np.asarray(data["h_X"], dtype=np.float64)
        y = np.asarray(data["h_Y"], dtype=np.float64)
        z = np.asarray(data["h_Z"], dtype=np.float64)
        truth = np.asarray(data["h_TVT"], dtype=np.float64)
        tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float64)
        visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
        evaluation = np.asarray(data["h_eval_mask"], dtype=bool) & np.isfinite(truth)
        t_tvt = np.asarray(data["t_TVT"], dtype=np.float64)
        t_gr = np.asarray(data["t_GR"], dtype=np.float64)
    if visible.sum() < 2 or evaluation.sum() < 20:
        return None
    anchor = int(np.flatnonzero(visible)[-1])
    eval_idx = np.flatnonzero(evaluation & (np.arange(len(md)) > anchor))[:: max(1, stride)]
    if len(eval_idx) < 10:
        return None
    return {
        "well": path.stem,
        "typewell": typewell_content_signature(path),
        "query_xy": np.column_stack([x[eval_idx] - x[anchor], y[eval_idx] - y[anchor]]),
        "truth": truth[eval_idx],
        "md": md[eval_idx],
        "z": z[eval_idx],
        "anchor_xy": np.zeros((1, 2), dtype=np.float64),
        "anchor_xy_absolute": np.asarray([x[anchor], y[anchor]]),
        "anchor_a": float(tvt_input[anchor] + z[anchor]),
        "anchor_tvt": float(tvt_input[anchor]),
        "n_eval": len(eval_idx),
        "descriptor": typewell_descriptor(t_tvt, t_gr),
    }


def pooled(rows: list[dict], column: str) -> float:
    return float(np.sqrt(sum(row["n_eval"] * row[column] ** 2 for row in rows) / sum(row["n_eval"] for row in rows)))


def variance_reliability(variance: np.ndarray, sill: float) -> np.ndarray:
    """Fraction of prior structural variance resolved by the kriging support."""
    return np.clip(1.0 - np.asarray(variance, dtype=np.float64) / max(float(sill), 1.0e-12), 0.0, 1.0)


def consensus_reliability(
    variance: np.ndarray,
    sill: float,
    contribution_mad: np.ndarray,
    tau_ft: float,
) -> np.ndarray:
    support = variance_reliability(variance, sill)
    consensus = np.exp(-np.asarray(contribution_mad, dtype=np.float64) / max(float(tau_ft), 1.0e-12))
    return support * consensus


def directional_agreement(values: np.ndarray) -> np.ndarray:
    """Majority agreement in direction across the first axis."""
    values = np.asarray(values, dtype=np.float64)
    positive = np.mean(values >= 0.0, axis=0)
    return np.maximum(positive, 1.0 - positive)


def contribution_diagnostics(contributions: np.ndarray) -> dict[str, np.ndarray]:
    """Diagnose how signed well-level contributions form the joint prediction."""
    contributions = np.asarray(contributions, dtype=np.float64)
    absolute = np.abs(contributions)
    total_absolute = np.sum(absolute, axis=0)
    squared = np.sum(absolute * absolute, axis=0)
    return {
        "contribution_mad": 1.4826 * np.median(
            np.abs(contributions - np.median(contributions, axis=0, keepdims=True)), axis=0
        ),
        "contribution_cancellation_ratio": np.abs(np.sum(contributions, axis=0))
        / np.maximum(total_absolute, 1.0e-12),
        "contribution_dominance": np.max(absolute, axis=0) / np.maximum(total_absolute, 1.0e-12),
        "contribution_effective_neighbors": total_absolute * total_absolute / np.maximum(squared, 1.0e-12),
        "contribution_sign_agreement": directional_agreement(contributions),
    }


def neighbor_prediction_ensemble(
    target: dict,
    neighbors: list[dict],
    variogram,
    cfg: Config,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    predictions = []
    query_type = np.repeat(target["descriptor"][None], target["n_eval"], axis=0)
    query_anchor = np.repeat(target["anchor_xy_absolute"][None], target["n_eval"], axis=0)
    for record in neighbors:
        obs_xy = np.vstack([record["xy"], target["anchor_xy"]])
        obs_value = np.r_[record["a"], 0.0]
        obs_type = np.vstack([
            np.repeat(record["descriptor"][None], len(record["a"]), axis=0),
            target["descriptor"][None],
        ])
        obs_anchor = np.vstack([
            np.repeat(record["anchor_xy_absolute"][None], len(record["a"]), axis=0),
            target["anchor_xy_absolute"][None],
        ])
        noise = np.full(len(obs_value), variogram.nugget)
        noise[-1] = cfg.anchor_noise
        result = zero_mean_kriging(
            obs_xy, obs_value, obs_type, target["query_xy"], query_type, variogram,
            observation_noise=noise, obs_anchor_xy=obs_anchor, query_anchor_xy=query_anchor,
            regional_range_ft=cfg.regional_range_ft,
        )
        if cfg.structural_target == "delta_a":
            prediction = target["anchor_a"] + result.mean - target["z"]
        elif cfg.structural_target == "delta_tvt":
            prediction = target["anchor_tvt"] + result.mean
        else:
            raise ValueError(f"Unsupported structural target: {cfg.structural_target}")
        predictions.append(prediction)
    ensemble = np.asarray(predictions, dtype=np.float64)
    median = np.median(ensemble, axis=0)
    mad = 1.4826 * np.median(np.abs(ensemble - median[None]), axis=0)
    correction = ensemble - target["anchor_tvt"]
    slope = np.gradient(ensemble, target["md"], axis=1)
    curvature = np.gradient(slope, target["md"], axis=1)
    diagnostics = {
        "neighbor_median_tvt": median,
        "neighbor_mad_tvt": mad,
        "neighbor_correction_agreement": directional_agreement(correction),
        "neighbor_slope_agreement": directional_agreement(slope),
        "neighbor_curvature_agreement": directional_agreement(curvature),
    }
    return ensemble, diagnostics


def trajectory_distance_components(left: np.ndarray, right: np.ndarray) -> dict[str, float]:
    distances = np.linalg.norm(left[:, None] - right[None], axis=2)
    chamfer = float(np.mean(np.min(distances, axis=1)) + np.mean(np.min(distances, axis=0)))
    coverage = float(np.quantile(np.min(distances, axis=0), 0.95))
    left_origin = int(np.argmin(np.linalg.norm(left, axis=1)))
    left_vector = left[-1] - left[left_origin]
    right_vector = right[-1] - right[0]
    endpoint = float(np.linalg.norm(left[-1] - right[-1]))
    denominator = float(np.linalg.norm(left_vector) * np.linalg.norm(right_vector))
    cosine = abs(float(np.dot(left_vector, right_vector) / denominator)) if denominator > 1.0e-8 else 0.0
    angle = 1.0 - np.clip(cosine, 0.0, 1.0)
    target_length = max(float(np.linalg.norm(right_vector)), 1.0)
    return {
        "minimum": float(np.min(distances)), "chamfer": chamfer, "coverage": coverage,
        "endpoint": endpoint, "angle": angle, "target_length": target_length,
    }


def trajectory_distance_score(components: dict[str, float], mode: str) -> float:
    if mode == "minimum":
        return components["minimum"]
    if mode == "chamfer":
        return components["chamfer"]
    if mode == "composite":
        return (
            0.5 * components["chamfer"]
            + 0.5 * components["coverage"]
            + 0.25 * components["endpoint"]
            + 0.5 * components["target_length"] * components["angle"]
        )
    raise ValueError(f"Unsupported trajectory distance mode: {mode}")


def run(cfg: Config) -> None:
    paths = sorted(Path(cfg.data_dir).glob("*.npz"))
    requested = {value.strip() for value in cfg.validation_wells.split(",") if value.strip()}
    if requested:
        validation_paths = [path for path in paths if path.stem in requested]
        missing = requested - {path.stem for path in validation_paths}
        if missing:
            raise FileNotFoundError(f"Unknown validation wells: {sorted(missing)}")
        train_paths = [path for path in paths if path.stem not in requested]
        output_name = "loo_selected"
    else:
        assignment = fold_assignment(paths, cfg)
        train_paths = [path for path in paths if assignment[path] != cfg.fold]
        validation_paths = [path for path in paths if assignment[path] == cfg.fold]
        output_name = f"fold{cfg.fold}"
    if cfg.max_train_wells:
        train_paths = train_paths[: cfg.max_train_wells]
    if cfg.validation_offset:
        validation_paths = validation_paths[cfg.validation_offset :]
    if cfg.max_validation_wells:
        validation_paths = validation_paths[: cfg.max_validation_wells]
    train_controls = [
        sampled_controls(path, cfg.controls_per_well, cfg.source_control_scope, cfg.structural_target)
        for path in train_paths
    ]
    variogram_controls = (
        train_controls
        if cfg.variogram_control_scope == cfg.source_control_scope
        else [
            sampled_controls(path, cfg.controls_per_well, cfg.variogram_control_scope, cfg.structural_target)
            for path in train_paths
        ]
    )
    xy = np.vstack([record["xy"] for record in variogram_controls])
    values = np.concatenate([record["a"] for record in variogram_controls])
    well_codes = np.concatenate([
        np.full(len(record["a"]), index) for index, record in enumerate(variogram_controls)
    ])
    variogram = fit_anisotropic_variogram(
        xy, values, well_codes, seed=cfg.seed + cfg.fold,
        maximum_pairs=cfg.maximum_variogram_pairs, typewell_rho=cfg.typewell_rho,
    )
    print(f"[spatial-kriging] train={len(train_paths)} val={len(validation_paths)} variogram={variogram}", flush=True)
    out = Path(cfg.out_dir) / output_name
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in validation_paths:
        target = load_target(path, cfg.evaluation_stride)
        if target is None:
            continue
        neighbors = select_neighbors(target, train_controls, cfg)
        assert target["well"] not in {record["well"] for record in neighbors}
        obs_xy = np.vstack([record["xy"] for record in neighbors] + [target["anchor_xy"]])
        obs_a = np.r_[np.concatenate([record["a"] for record in neighbors]), 0.0]
        obs_type = np.vstack(
            [np.repeat(record["descriptor"][None], len(record["a"]), axis=0) for record in neighbors]
            + [target["descriptor"][None]]
        )
        obs_anchor_xy = np.vstack(
            [np.repeat(record["anchor_xy_absolute"][None], len(record["a"]), axis=0) for record in neighbors]
            + [target["anchor_xy_absolute"][None]]
        )
        noise = np.full(len(obs_a), variogram.nugget)
        noise[-1] = cfg.anchor_noise
        query_type = np.repeat(target["descriptor"][None], target["n_eval"], axis=0)
        if cfg.mean_mode == "relative_zero":
            result = zero_mean_kriging(
                obs_xy, obs_a, obs_type, target["query_xy"], query_type, variogram,
                observation_noise=noise, obs_anchor_xy=obs_anchor_xy,
                query_anchor_xy=np.repeat(target["anchor_xy_absolute"][None], target["n_eval"], axis=0),
                regional_range_ft=cfg.regional_range_ft,
            )
        elif cfg.mean_mode == "universal":
            result = universal_kriging(
                obs_xy, obs_a, obs_type, target["query_xy"], query_type, variogram,
                trend_order=cfg.trend_order, observation_noise=noise,
            )
        else:
            raise ValueError(f"Unsupported mean mode: {cfg.mean_mode}")
        neighbor_rows = []
        neighbor_contributions = []
        control_start = 0
        for record in neighbors:
            control_stop = control_start + len(record["a"])
            components = trajectory_distance_components(record["xy"], target["query_xy"])
            neighbor_contributions.append(
                result.weights[:, control_start:control_stop] @ obs_a[control_start:control_stop]
            )
            neighbor_rows.append({
                "target_well": target["well"], "source_well": record["well"],
                "anchor_distance_ft": float(np.linalg.norm(record["anchor_xy_absolute"] - target["anchor_xy_absolute"])),
                "trajectory_minimum_ft": components["minimum"],
                "trajectory_chamfer_ft": components["chamfer"],
                "trajectory_coverage_q95_ft": components["coverage"],
                "trajectory_endpoint_ft": components["endpoint"],
                "trajectory_angle_penalty": components["angle"],
                "trajectory_selection_score": trajectory_distance_score(components, cfg.trajectory_distance_mode),
                "typewell_similarity_abs": descriptor_similarity(target["descriptor"], record["descriptor"]),
                "mean_abs_kriging_weight": float(np.mean(np.sum(np.abs(result.weights[:, control_start:control_stop]), axis=1))),
            })
            control_start = control_stop
        pd.DataFrame(neighbor_rows).to_csv(out / f"{target['well']}_neighbor_audit.csv", index=False)
        contributions = np.asarray(neighbor_contributions, dtype=np.float64)
        contribution_stats = contribution_diagnostics(contributions)
        raw_prediction: np.ndarray
        reliability = np.ones(target["n_eval"], dtype=np.float64)
        if cfg.structural_target == "delta_a":
            raw_prediction = target["anchor_a"] + result.mean - target["z"]
            if cfg.confidence_regularization == "variance":
                reliability = variance_reliability(result.variance, variogram.sill)
                prediction = target["anchor_tvt"] + reliability * (raw_prediction - target["anchor_tvt"])
            elif cfg.confidence_regularization == "variance_consensus":
                reliability = consensus_reliability(
                    result.variance, variogram.sill,
                    contribution_stats["contribution_mad"], cfg.consensus_tau_ft,
                )
                prediction = target["anchor_tvt"] + reliability * (raw_prediction - target["anchor_tvt"])
            elif cfg.confidence_regularization == "none":
                prediction = raw_prediction
            else:
                raise ValueError(
                    f"Unsupported confidence regularization: {cfg.confidence_regularization}"
                )
        elif cfg.structural_target == "delta_tvt":
            raw_prediction = target["anchor_tvt"] + result.mean
            if cfg.confidence_regularization != "none":
                raise ValueError("confidence regularization is currently defined only for delta_a")
            prediction = raw_prediction
        else:
            raise ValueError(f"Unsupported structural target: {cfg.structural_target}")
        error = prediction - target["truth"]
        hold_error = target["anchor_tvt"] - target["truth"]
        rows.append({
            "well": target["well"], "n_eval": target["n_eval"],
            "rmse_spatial": float(np.sqrt(np.mean(error**2))),
            "rmse_hold": float(np.sqrt(np.mean(hold_error**2))),
            "bias_spatial": float(np.mean(error)),
            "mean_sigma_a": float(np.mean(np.sqrt(result.variance))),
            "mean_reliability": float(np.mean(reliability)),
            "neighbors": len(neighbors),
            "mean_typewell_similarity": float(np.mean([
                descriptor_similarity(target["descriptor"], record["descriptor"]) for record in neighbors
            ])),
        })
        prediction_columns = {
            "MD": target["md"], "TVT_true_audit": target["truth"], "TVT_spatial_kriging": prediction,
            "TVT_spatial_raw": raw_prediction, "reliability": reliability,
            "sigma_A": np.sqrt(result.variance), "TVT_anchor": target["anchor_tvt"],
        }
        if cfg.export_neighbor_ensemble:
            ensemble, diagnostics = neighbor_prediction_ensemble(target, neighbors, variogram, cfg)
            prediction_columns.update(diagnostics)
        if cfg.export_neighbor_ensemble or cfg.export_neighbor_contributions:
            prediction_columns.update(contribution_stats)
            np.savez_compressed(
                out / f"{target['well']}_neighbor_contributions.npz",
                contributions=contributions,
                source_wells=np.asarray([record["well"] for record in neighbors]),
                md=target["md"],
            )
        if cfg.export_neighbor_ensemble:
            np.savez_compressed(
                out / f"{target['well']}_neighbor_ensemble.npz",
                predictions=ensemble,
                source_wells=np.asarray([record["well"] for record in neighbors]),
                md=target["md"],
            )
        pd.DataFrame(prediction_columns).to_csv(out / f"{target['well']}_predictions.csv", index=False)
        if len(rows) <= cfg.plot_examples:
            figure, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
            sigma = np.sqrt(result.variance)
            axes[0].plot(target["md"], target["truth"], color="black", lw=1.2, label="TVT true (audit)")
            axes[0].plot(target["md"], prediction, color="#2563eb", lw=1.3, label="Spatial kriging")
            axes[0].plot(target["md"], np.full(target["n_eval"], target["anchor_tvt"]), "--", color="#64748b", label="Anchor")
            axes[0].fill_between(target["md"], prediction - 1.96 * sigma, prediction + 1.96 * sigma, color="#2563eb", alpha=0.15, label="95% kriging interval")
            axes[0].set_ylabel("TVT (ft)")
            axes[0].legend(ncol=4, fontsize=8)
            axes[0].set_title(f"{target['well']} | spatial RMSE={rows[-1]['rmse_spatial']:.2f} ft | anchor RMSE={rows[-1]['rmse_hold']:.2f} ft")
            axes[1].plot(target["md"], prediction - target["truth"], color="#dc2626", lw=1.0)
            axes[1].axhline(0.0, color="black", lw=0.8)
            axes[1].set_ylabel("TVT error (ft)")
            axes[1].set_xlabel("MD (ft)")
            figure.tight_layout()
            figure.savefig(out / f"{target['well']}_spatial_kriging.png", dpi=170)
            plt.close(figure)
        print(f"[spatial-kriging] {target['well']} rmse={rows[-1]['rmse_spatial']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "well_metrics.csv", index=False)
    summary = {
        "config": asdict(cfg), "variogram": asdict(variogram), "wells": len(rows),
        "pooled_spatial_rmse": pooled(rows, "rmse_spatial"), "pooled_hold_rmse": pooled(rows, "rmse_hold"),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    for field in Config.__dataclass_fields__.values():
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)
    run(Config(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
