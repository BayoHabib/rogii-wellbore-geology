#!/usr/bin/env python3
"""Audit inference-safe inter-well relations before training another GNN."""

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

from run_tvt_hierarchical_well_attention_oof import WellRecord, evenly_spaced_indices, load_dataset, rmse


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/audit_tvt_monotonic_trajectory_graph_fold0"
    fold: int = 0
    n_folds: int = 5
    seed: int = 0
    context_tokens: int = 64
    support_tokens: int = 32
    query_stride: int = 8
    candidate_wells: int = 16
    geometry_xy_scale: float = 2000.0
    geometry_z_scale: float = 250.0
    candidate_geometry_weight: float = 1.0
    candidate_tangent_weight: float = 0.5
    candidate_anchor_weight: float = 0.25
    candidate_prefix_weight: float = 1.0
    alignment_geometry_weight: float = 1.0
    alignment_tangent_weight: float = 0.5
    alignment_progress_weight: float = 4.0
    relation_temperature: float = 1.0
    slope_sign_deadzone: float = 0.25
    max_wells: int = 0


def normalized_geometry_delta(a: np.ndarray, b: np.ndarray, cfg: Config) -> np.ndarray:
    delta = a - b
    return (
        (delta[..., 0] / cfg.geometry_xy_scale) ** 2
        + (delta[..., 1] / cfg.geometry_xy_scale) ** 2
        + (delta[..., 2] / cfg.geometry_z_scale) ** 2
    )


def select_candidate_wells(
    target: WellRecord,
    support_xyz: np.ndarray,
    support_tangent: np.ndarray,
    support_context: np.ndarray,
    support_anchors: np.ndarray,
    cfg: Config,
) -> tuple[np.ndarray, np.ndarray]:
    target_indices = evenly_spaced_indices(np.arange(len(target.query_xyz)), cfg.support_tokens)
    target_xyz = target.query_xyz[target_indices]
    target_tangent = target.query_tangent[target_indices]
    geometry = normalized_geometry_delta(support_xyz, target_xyz[None, :, :], cfg).mean(axis=1)
    tangent = (1.0 - np.sum(support_tangent * target_tangent[None, :, :], axis=-1).clip(-1.0, 1.0)).mean(axis=1)
    anchor = normalized_geometry_delta(support_anchors, target.anchor_xyz[None, :], cfg)
    prefix = np.mean((support_context[:, :, 4] - target.context[None, :, 4]) ** 2, axis=1)
    score = (
        cfg.candidate_geometry_weight * geometry
        + cfg.candidate_tangent_weight * tangent
        + cfg.candidate_anchor_weight * anchor
        + cfg.candidate_prefix_weight * prefix
    )
    count = min(int(cfg.candidate_wells), len(score))
    candidates = np.argpartition(score, count - 1)[:count]
    candidates = candidates[np.argsort(score[candidates])]
    return candidates, score[candidates]


def alignment_cost(target: WellRecord, support: WellRecord, cfg: Config) -> np.ndarray:
    target_progress = target.query[:, 4] / max(float(target.query[:, 4].max()), 1e-8)
    support_progress = support.support[:, 6]
    geometry = normalized_geometry_delta(
        target.query_xyz[:, None, :],
        support.support_xyz[None, :, :],
        cfg,
    )
    tangent = 1.0 - np.einsum(
        "qh,lh->ql", target.query_tangent, support.support_tangent
    ).clip(-1.0, 1.0)
    progress = (target_progress[:, None] - support_progress[None, :]) ** 2
    return (
        cfg.alignment_geometry_weight * geometry
        + cfg.alignment_tangent_weight * tangent
        + cfg.alignment_progress_weight * progress
    ).astype(np.float64)


def monotone_alignment(cost: np.ndarray) -> np.ndarray:
    """Map every target node to an ordered support node using stay/advance DP."""
    target_count, support_count = cost.shape
    if target_count < support_count:
        return np.rint(np.linspace(0, support_count - 1, target_count)).astype(np.int64)
    backtrack = np.zeros((target_count, support_count), dtype=np.bool_)
    previous = np.full(support_count, np.inf, dtype=np.float64)
    previous[0] = cost[0, 0]
    for index in range(1, target_count):
        advance = np.concatenate(([np.inf], previous[:-1]))
        use_advance = advance < previous
        current = cost[index] + np.minimum(previous, advance)
        current[index + 1 :] = np.inf
        remaining = target_count - index - 1
        if remaining < support_count - 1:
            current[: support_count - 1 - remaining] = np.inf
        backtrack[index] = use_advance
        previous = current
    mapping = np.empty(target_count, dtype=np.int64)
    support_index = support_count - 1
    for index in range(target_count - 1, -1, -1):
        mapping[index] = support_index
        if index > 0 and support_index > 0 and backtrack[index, support_index]:
            support_index -= 1
    return mapping


def weighted_average(values: np.ndarray, costs: np.ndarray, temperature: float) -> np.ndarray:
    logits = -costs / max(float(temperature), 1e-6)
    logits -= logits.max(axis=0, keepdims=True)
    weights = np.exp(logits)
    weights /= np.maximum(weights.sum(axis=0, keepdims=True), 1e-12)
    return np.sum(weights * values, axis=0)


def integrate_slope(slope: np.ndarray, query_md: np.ndarray, anchor_md: float) -> np.ndarray:
    delta = np.empty(len(slope), dtype=np.float64)
    delta[0] = slope[0] * (query_md[0] - anchor_md) / 100.0
    if len(slope) > 1:
        increments = 0.5 * (slope[1:] + slope[:-1]) * np.diff(query_md) / 100.0
        delta[1:] = delta[0] + np.cumsum(increments)
    return delta


def slope_metrics(true_slope: np.ndarray, predicted: np.ndarray, deadzone: float) -> tuple[float, float, float]:
    active = np.abs(true_slope) >= deadzone
    sign_accuracy = float(np.mean(np.sign(true_slope[active]) == np.sign(predicted[active]))) if active.any() else float("nan")
    correlation = float(np.corrcoef(true_slope, predicted)[0, 1]) if np.std(predicted) > 1e-8 else 0.0
    slope_rmse = rmse(predicted - true_slope)
    return sign_accuracy, correlation, slope_rmse


def audit(cfg: Config) -> None:
    records, folds = load_dataset(cfg)
    support_records = [record for record in records if folds[record.well] != cfg.fold]
    target_records = [record for record in records if folds[record.well] == cfg.fold]
    support_xyz = np.stack([record.support_xyz for record in support_records])
    support_tangent = np.stack([record.support_tangent for record in support_records])
    support_context = np.stack([record.context for record in support_records])
    support_anchors = np.stack([record.anchor_xyz for record in support_records])
    names = np.array([record.well for record in support_records])
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    summaries = []
    predictions = []
    relations: dict[str, list[dict[str, float | str]]] = {}
    methods = ["phase_mean", "phase_weighted", "monotone_mean", "monotone_weighted"]
    for target_number, target in enumerate(target_records, 1):
        candidates, candidate_scores = select_candidate_wells(
            target,
            support_xyz,
            support_tangent,
            support_context,
            support_anchors,
            cfg,
        )
        query_progress = target.query[:, 4] / max(float(target.query[:, 4].max()), 1e-8)
        phase_mapping = np.rint(query_progress * (cfg.support_tokens - 1)).astype(np.int64).clip(0, cfg.support_tokens - 1)
        phase_slopes = []
        phase_costs = []
        monotone_slopes = []
        monotone_costs = []
        relation_rows = []
        for candidate, candidate_score in zip(candidates, candidate_scores):
            support = support_records[int(candidate)]
            cost = alignment_cost(target, support, cfg)
            mapping = monotone_alignment(cost)
            phase_slopes.append(support.support[phase_mapping, 5])
            phase_costs.append(cost[np.arange(len(target.query)), phase_mapping] + candidate_score)
            monotone_slopes.append(support.support[mapping, 5])
            monotone_costs.append(cost[np.arange(len(target.query)), mapping] + candidate_score)
            relation_rows.append(
                {
                    "well": support.well,
                    "candidate_score": float(candidate_score),
                    "alignment_cost": float(cost[np.arange(len(target.query)), mapping].mean()),
                }
            )
        relations[target.well] = relation_rows
        phase_slopes = np.asarray(phase_slopes)
        phase_costs = np.asarray(phase_costs)
        monotone_slopes = np.asarray(monotone_slopes)
        monotone_costs = np.asarray(monotone_costs)
        slope_predictions = {
            "phase_mean": phase_slopes.mean(axis=0),
            "phase_weighted": weighted_average(phase_slopes, phase_costs, cfg.relation_temperature),
            "monotone_mean": monotone_slopes.mean(axis=0),
            "monotone_weighted": weighted_average(monotone_slopes, monotone_costs, cfg.relation_temperature),
        }
        true_slope = np.gradient(target.target, target.query_md, edge_order=1) * 100.0
        row: dict[str, float | int | str] = {
            "well": target.well,
            "n_eval": len(target.target),
            "rmse_hold": rmse(target.target),
        }
        prediction_frame = pd.DataFrame(
            {
                "well": target.well,
                "MD": target.query_md,
                "DeltaTVT": target.target,
                "TrueSlope": true_slope,
            }
        )
        for method in methods:
            predicted_slope = slope_predictions[method]
            sign_accuracy, correlation, slope_error = slope_metrics(
                true_slope, predicted_slope, cfg.slope_sign_deadzone
            )
            predicted_delta = integrate_slope(predicted_slope, target.query_md, float(target.visible_md[-1]))
            row[f"{method}_sign"] = sign_accuracy
            row[f"{method}_corr"] = correlation
            row[f"{method}_slope_rmse"] = slope_error
            row[f"{method}_tvt_rmse"] = rmse(predicted_delta - target.target)
            prediction_frame[f"Slope_{method}"] = predicted_slope
            prediction_frame[f"DeltaTVT_{method}"] = predicted_delta
        summaries.append(row)
        predictions.append(prediction_frame)
        if target_number % 20 == 0:
            print(f"[monotone-audit] evaluated {target_number}/{len(target_records)} wells", flush=True)

    summary = pd.DataFrame(summaries)
    prediction_table = pd.concat(predictions, ignore_index=True)
    summary.to_csv(out_dir / "summary.csv", index=False)
    prediction_table.to_csv(out_dir / "predictions.csv", index=False)
    (out_dir / "relations.json").write_text(json.dumps(relations, indent=2), encoding="utf-8")

    best_method = max(methods, key=lambda method: float(summary[f"{method}_sign"].mean()))
    chosen = pd.concat(
        [summary.nlargest(3, f"{best_method}_sign"), summary.nsmallest(3, f"{best_method}_sign")]
    ).drop_duplicates("well")
    for row in chosen.itertuples():
        data = prediction_table[prediction_table["well"].eq(row.well)].sort_values("MD")
        fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
        axes[0].plot(data["MD"], data["TrueSlope"], color="black", label="true dTVT/dMD")
        axes[0].plot(data["MD"], data[f"Slope_{best_method}"], color="#2166ac", label=best_method)
        axes[0].axhline(0.0, color="gray", linewidth=1)
        axes[0].legend(fontsize=8)
        axes[0].set_title(f"{row.well} sign={getattr(row, best_method + '_sign'):.3f}")
        axes[1].plot(data["MD"], data["DeltaTVT"], color="black", label="true delta TVT")
        axes[1].plot(data["MD"], data[f"DeltaTVT_{best_method}"], color="#2166ac", label="integrated proxy")
        axes[1].axhline(0.0, color="gray", linewidth=1)
        axes[1].legend(fontsize=8)
        axes[1].set_xlabel("MD")
        for axis in axes:
            axis.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / f"{row.well}_{best_method}.png", dpi=170)
        plt.close(fig)

    report = [
        f"# Monotonic trajectory relation audit fold {cfg.fold}",
        "",
        f"support_wells={len(support_records)} target_wells={len(target_records)} candidates={cfg.candidate_wells}",
        f"best_method={best_method}",
        "",
        "method, slope_sign_accuracy, slope_correlation, slope_rmse, integrated_tvt_rmse",
    ]
    for method in methods:
        report.append(
            f"{method}, {summary[f'{method}_sign'].mean():.4f}, "
            f"{summary[f'{method}_corr'].mean():.4f}, "
            f"{summary[f'{method}_slope_rmse'].mean():.4f}, "
            f"{summary[f'{method}_tvt_rmse'].mean():.4f}"
        )
    report.extend(["", "reference_static_model_slope_sign_accuracy=0.7779"])
    (out_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report), flush=True)
    print(f"[monotone-audit] wrote {out_dir}", flush=True)


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    for field in Config.__dataclass_fields__.values():
        name = f"--{field.name.replace('_', '-')}"
        default = field.default
        if isinstance(default, int):
            parser.add_argument(name, type=int, default=default)
        elif isinstance(default, float):
            parser.add_argument(name, type=float, default=default)
        else:
            parser.add_argument(name, default=default)
    return Config(**vars(parser.parse_args()))


if __name__ == "__main__":
    audit(parse_args())
