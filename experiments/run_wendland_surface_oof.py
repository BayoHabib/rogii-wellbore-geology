#!/usr/bin/env python3
"""Fold-safe smooth S=TVT+Z interpolation with cKDTree and Wendland C2 kernels."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))

import run_hiformer_tvt_plus_z_oof as data_runner  # noqa: E402


@dataclass(frozen=True)
class KernelConfig:
    neighbors: int
    radius_ft: float
    regularization: float

    @property
    def name(self) -> str:
        return f"k{self.neighbors}_r{self.radius_ft:g}_l{self.regularization:g}"


@dataclass
class RunConfig:
    out_dir: str = "outputs/wendland_surface_oof_v1"
    fold: int = 0
    support_stride: int = 32
    candidate_pool: int = 768
    query_batch: int = 2048
    inner_val_wells: int = 48
    inner_eval_stride: int = 16
    neighbors: str = "12,16,24"
    radii_ft: str = "2000,4000,8000"
    regularizations: str = "0.05,0.2,0.8"
    anisotropy_x: float = 1.0
    anisotropy_y: float = 1.0
    trend_degree: int = 2
    trend_ridge: float = 1e-3
    output_scale_ft: float = 100.0
    seed: int = 42


DISTANCE_BINS = (0.0, 500.0, 1000.0, 2000.0, 4000.0, 10000.0, np.inf)


def parse_ints(value: str) -> list[int]:
    return [int(item) for item in value.split(",") if item.strip()]


def parse_floats(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def rmse(error: np.ndarray) -> float:
    error = np.asarray(error, float); error = error[np.isfinite(error)]
    return float(np.sqrt(np.mean(error * error))) if len(error) else float("nan")


def wendland_c2(distance: np.ndarray, radius: np.ndarray) -> np.ndarray:
    u = np.clip(distance / np.maximum(radius, 1e-6), 0.0, 1.0)
    return np.where(u < 1.0, (1.0 - u) ** 4 * (4.0 * u + 1.0), 0.0)


class PolynomialTrend:
    def __init__(self, degree: int, ridge: float) -> None:
        self.degree = int(degree); self.ridge = float(ridge)
        self.center = np.zeros(2); self.scale = np.ones(2); self.coef = np.zeros(1)

    def features(self, xy: np.ndarray) -> np.ndarray:
        q = (np.asarray(xy, float) - self.center) / self.scale
        x, y = q[:, 0], q[:, 1]
        columns = [np.ones(len(q)), x, y]
        if self.degree >= 2:
            columns.extend([x * x, x * y, y * y])
        return np.column_stack(columns)

    def fit(self, xy: np.ndarray, target: np.ndarray, owner: np.ndarray) -> "PolynomialTrend":
        self.center = np.mean(xy, axis=0); self.scale = np.maximum(np.std(xy, axis=0), 1.0)
        design = self.features(xy)
        counts = np.bincount(owner); sample_weight = 1.0 / np.maximum(counts[owner], 1)
        root = np.sqrt(sample_weight / np.mean(sample_weight))
        weighted_x = design * root[:, None]; weighted_y = target * root
        penalty = np.eye(design.shape[1]) * self.ridge; penalty[0, 0] = 0.0
        self.coef = np.linalg.solve(weighted_x.T @ weighted_x + penalty, weighted_x.T @ weighted_y)
        return self

    def predict(self, xy: np.ndarray) -> np.ndarray:
        return self.features(xy) @ self.coef


class SupportCloud:
    def __init__(self, wells: list[str], store: data_runner.Store, cfg: RunConfig) -> None:
        xy, surface, owner = [], [], []
        self.well_names = list(wells)
        for well_index, well in enumerate(wells):
            w = store.get(well)
            valid = np.flatnonzero(
                np.isfinite(w["x"]) & np.isfinite(w["y"]) &
                np.isfinite(w["z"]) & np.isfinite(w["tvt"])
            )
            ids = valid[::max(int(cfg.support_stride), 1)]
            if len(valid) and (not len(ids) or ids[-1] != valid[-1]):
                ids = np.r_[ids, valid[-1]]
            xy.append(np.c_[w["x"][ids], w["y"][ids]])
            surface.append(w["tvt"][ids] + w["z"][ids])
            owner.append(np.full(len(ids), well_index, np.int32))
        self.xy = np.concatenate(xy).astype(np.float64)
        self.surface = np.concatenate(surface).astype(np.float64)
        self.owner = np.concatenate(owner)
        self.metric_xy = self.xy / np.array([cfg.anisotropy_x, cfg.anisotropy_y])[None]
        self.tree = cKDTree(self.metric_xy)
        self.trend = PolynomialTrend(cfg.trend_degree, cfg.trend_ridge).fit(
            self.xy, self.surface, self.owner
        )
        self.residual = self.surface - self.trend.predict(self.xy)
        self.pool = min(int(cfg.candidate_pool), len(self.xy))
        self.batch = int(cfg.query_batch)
        self.metric_scale = np.array([cfg.anisotropy_x, cfg.anisotropy_y], float)
        print(f"[wendland] cloud wells={len(wells)} points={len(self.xy)}", flush=True)

    def distinct_neighbors(self, query_xy: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
        all_indices, all_distances = [], []
        for lo in range(0, len(query_xy), self.batch):
            query = query_xy[lo:lo + self.batch] / self.metric_scale[None]
            distance, raw = self.tree.query(query, k=self.pool, workers=-1)
            if raw.ndim == 1:
                raw, distance = raw[:, None], distance[:, None]
            selected = np.empty((len(query), count), np.int64)
            selected_distance = np.empty((len(query), count), np.float64)
            for row in range(len(query)):
                seen: set[int] = set(); chosen, chosen_distance = [], []
                for point, dist in zip(raw[row], distance[row]):
                    support_owner = int(self.owner[point])
                    if support_owner not in seen:
                        seen.add(support_owner); chosen.append(int(point)); chosen_distance.append(float(dist))
                    if len(chosen) == count:
                        break
                if not chosen:
                    raise RuntimeError("No support well found")
                while len(chosen) < count:
                    chosen.append(chosen[-1]); chosen_distance.append(chosen_distance[-1])
                selected[row], selected_distance[row] = chosen, chosen_distance
            all_indices.append(selected); all_distances.append(selected_distance)
        return np.vstack(all_indices), np.vstack(all_distances)

    def predict_from_neighbors(self, query_xy: np.ndarray, indices: np.ndarray,
                               distances: np.ndarray, kernel: KernelConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = min(kernel.neighbors, indices.shape[1]); idx, dist = indices[:, :k], distances[:, :k]
        # Fixed support radius in dense regions; C2 adaptive fallback only outside coverage.
        radius = np.maximum(float(kernel.radius_ft), dist[:, -1] * 1.001)
        weights = wendland_c2(dist, radius[:, None])
        denominator = weights.sum(axis=1) + float(kernel.regularization)
        local_residual = np.sum(weights * self.residual[idx], axis=1) / denominator
        prediction = self.trend.predict(query_xy) + local_residual
        centered = self.residual[idx] - local_residual[:, None]
        uncertainty = np.sqrt(np.sum(weights * centered * centered, axis=1) / np.maximum(weights.sum(axis=1), 1e-8))
        effective = weights.sum(axis=1) ** 2 / np.maximum(np.sum(weights * weights, axis=1), 1e-8)
        return prediction, uncertainty, effective


def kernel_grid(cfg: RunConfig) -> list[KernelConfig]:
    return [KernelConfig(k, radius, regularization) for k, radius, regularization in itertools.product(
        parse_ints(cfg.neighbors), parse_floats(cfg.radii_ft), parse_floats(cfg.regularizations)
    )]


def sampled_ids(well: dict, stride: int) -> np.ndarray:
    visible = np.flatnonzero(well["h_x"][10] > 0.5)
    evaluation = np.flatnonzero(well["eval_mask"])[::max(int(stride), 1)]
    return np.unique(np.r_[visible[::max(int(stride), 1)], visible[-1:] if len(visible) else [], evaluation])


def tune(cloud: SupportCloud, wells: list[str], store: data_runner.Store,
         candidates: list[KernelConfig], cfg: RunConfig) -> tuple[KernelConfig, pd.DataFrame]:
    max_neighbors = max(candidate.neighbors for candidate in candidates)
    errors: dict[str, list[float]] = {candidate.name: [] for candidate in candidates}
    for index, well_name in enumerate(wells):
        well = store.get(well_name); ids = sampled_ids(well, cfg.inner_eval_stride)
        query = np.c_[well["x"][ids], well["y"][ids]]
        neighbors, distances = cloud.distinct_neighbors(query, max_neighbors)
        visible_local = well["h_x"][10, ids] > 0.5
        eval_local = well["eval_mask"][ids]
        known_surface = well["anchor_s"] + well["h_x"][11, ids] * cfg.output_scale_ft
        for candidate in candidates:
            surface, _, _ = cloud.predict_from_neighbors(query, neighbors, distances, candidate)
            offset = float(np.nanmedian(known_surface[visible_local] - surface[visible_local]))
            tvt = surface + offset - well["z"][ids]
            errors[candidate.name].append(rmse(tvt[eval_local] - well["tvt"][ids][eval_local]))
        if (index + 1) % 12 == 0:
            print(f"[wendland] tuning {index + 1}/{len(wells)}", flush=True)
    rows = []
    for candidate in candidates:
        values = np.asarray(errors[candidate.name], float)
        rows.append({"name": candidate.name, **asdict(candidate), "mean_rmse": float(np.nanmean(values)),
                     "median_rmse": float(np.nanmedian(values)), "n_wells": int(np.isfinite(values).sum())})
    frame = pd.DataFrame(rows).sort_values(["mean_rmse", "median_rmse"]).reset_index(drop=True)
    best_row = frame.iloc[0]
    best = KernelConfig(int(best_row.neighbors), float(best_row.radius_ft), float(best_row.regularization))
    return best, frame


def smoothness(values: np.ndarray, md: np.ndarray, mask: np.ndarray) -> float:
    if mask.sum() < 5:
        return float("nan")
    slope = np.gradient(values, md)
    curvature = np.gradient(slope, md)
    return float(np.nanpercentile(np.abs(curvature[mask]), 95))


def evaluate(cloud: SupportCloud, wells: list[str], store: data_runner.Store,
             kernel: KernelConfig, cfg: RunConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, frames = [], []
    for index, well_name in enumerate(wells):
        well = store.get(well_name); query = np.c_[well["x"], well["y"]]
        neighbor_idx, distance = cloud.distinct_neighbors(query, kernel.neighbors)
        surface, uncertainty, effective = cloud.predict_from_neighbors(query, neighbor_idx, distance, kernel)
        visible = well["h_x"][10] > 0.5
        known_surface = well["anchor_s"] + well["h_x"][11] * cfg.output_scale_ft
        offset = float(np.nanmedian(known_surface[visible] - surface[visible]))
        surface += offset; prediction = surface - well["z"]
        mask = well["eval_mask"] & np.isfinite(prediction)
        anchor = np.full(len(prediction), well["anchor_tvt"])
        rows.append({
            "well": well_name, "n_eval": int(mask.sum()),
            "rmse_wendland": rmse(prediction[mask] - well["tvt"][mask]),
            "rmse_anchor": rmse(anchor[mask] - well["tvt"][mask]),
            "offset": offset, "mean_support_distance": float(np.mean(distance[mask, 0])),
            "mean_effective_wells": float(np.mean(effective[mask])),
            "mean_uncertainty": float(np.mean(uncertainty[mask])),
            "curvature_p95_pred": smoothness(surface, well["md"], mask),
            "curvature_p95_true": smoothness(well["tvt"] + well["z"], well["md"], mask),
        })
        frames.append(pd.DataFrame({
            "well": well_name, "MD": well["md"], "distance_from_input": well["md"] - well["md"][well["anchor_idx"]],
            "TVT_true": well["tvt"], "TVT_wendland": prediction, "TVT_anchor": anchor,
            "S_wendland": surface, "uncertainty": uncertainty, "effective_wells": effective,
            "nearest_support_distance": distance[:, 0], "eval_mask": mask.astype(np.int8),
        }))
        if (index + 1) % 20 == 0:
            print(f"[wendland] evaluated {index + 1}/{len(wells)}", flush=True)
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True)


def report(metrics: pd.DataFrame, predictions: pd.DataFrame, selected: KernelConfig) -> str:
    evaluation = predictions[predictions.eval_mask.eq(1)].copy()
    evaluation["bucket"] = pd.cut(evaluation.distance_from_input, DISTANCE_BINS, right=False)
    lines = ["# Wendland C2 surface OOF - fold 0", "", f"Selected: `{selected.name}`", "",
             "## Aggregate", "",
             f"- mean RMSE per well: {metrics.rmse_wendland.mean():.3f}",
             f"- median RMSE per well: {metrics.rmse_wendland.median():.3f}",
             f"- point RMSE: {rmse(evaluation.TVT_wendland - evaluation.TVT_true):.3f}",
             f"- anchor mean RMSE: {metrics.rmse_anchor.mean():.3f}",
             f"- wins vs anchor: {int((metrics.rmse_wendland < metrics.rmse_anchor).sum())}/{len(metrics)}", "",
             "## Distance", "", "| distance (ft) | n | Wendland | Anchor |", "|---|---:|---:|---:|"]
    for bucket, group in evaluation.groupby("bucket", observed=True):
        lines.append(f"| {bucket.left:.0f}-{bucket.right:.0f} | {len(group)} | {rmse(group.TVT_wendland-group.TVT_true):.3f} | {rmse(group.TVT_anchor-group.TVT_true):.3f} |")
    lines += ["", "## Smoothness", "",
              f"- predicted curvature p95 median: {metrics.curvature_p95_pred.median():.6f}",
              f"- true curvature p95 median: {metrics.curvature_p95_true.median():.6f}"]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> None:
    cfg = RunConfig(**{name: getattr(args, name) for name in RunConfig.__dataclass_fields__})
    out = Path(cfg.out_dir) / f"fold{cfg.fold}"; out.mkdir(parents=True, exist_ok=True)
    store = data_runner.Store(args); wells = data_runner.available_wells(args)
    folds = data_runner.load_fold_map(args, wells)
    train = [well for well in wells if folds.get(well) != cfg.fold]
    validation = [well for well in wells if folds.get(well) == cfg.fold]
    if args.limit_wells:
        train = train[:args.limit_wells]
        validation = validation[:max(2, args.limit_wells // 4)]
    rng = np.random.default_rng(cfg.seed + cfg.fold * 1009); shuffled = np.asarray(train, object)
    rng.shuffle(shuffled); inner_validation = shuffled[:min(cfg.inner_val_wells, len(shuffled) // 4)].tolist()
    inner_train = shuffled[len(inner_validation):].tolist()
    print(f"[wendland] fold={cfg.fold} train={len(train)} inner_train={len(inner_train)} inner_val={len(inner_validation)} val={len(validation)}", flush=True)
    inner_cloud = SupportCloud(inner_train, store, cfg)
    selected, tuning = tune(inner_cloud, inner_validation, store, kernel_grid(cfg), cfg)
    tuning.to_csv(out / "inner_tuning.csv", index=False)
    print(f"[wendland] selected {selected.name}\n{tuning.head(8).to_string(index=False)}", flush=True)
    cloud = SupportCloud(train, store, cfg)
    metrics, predictions = evaluate(cloud, validation, store, selected, cfg)
    metrics.to_csv(out / "per_well_metrics.csv", index=False); predictions.to_csv(out / "oof_predictions.csv", index=False)
    summary = {**asdict(cfg), "selected": asdict(selected), "n_wells": len(metrics),
               "mean_rmse": float(metrics.rmse_wendland.mean()), "median_rmse": float(metrics.rmse_wendland.median()),
               "mean_anchor_rmse": float(metrics.rmse_anchor.mean()),
               "wins_vs_anchor": int((metrics.rmse_wendland < metrics.rmse_anchor).sum())}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = report(metrics, predictions, selected); (out / "report.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


def parser() -> argparse.ArgumentParser:
    parser = data_runner.parser()
    parser.set_defaults(out_dir=RunConfig.out_dir, fold=RunConfig.fold, seed=RunConfig.seed)
    parser.add_argument("--support-stride", type=int, default=RunConfig.support_stride)
    parser.add_argument("--candidate-pool", type=int, default=RunConfig.candidate_pool)
    parser.add_argument("--query-batch", type=int, default=RunConfig.query_batch)
    parser.add_argument("--inner-val-wells", type=int, default=RunConfig.inner_val_wells)
    parser.add_argument("--inner-eval-stride", type=int, default=RunConfig.inner_eval_stride)
    parser.add_argument("--neighbors", default=RunConfig.neighbors)
    parser.add_argument("--radii-ft", default=RunConfig.radii_ft)
    parser.add_argument("--regularizations", default=RunConfig.regularizations)
    parser.add_argument("--anisotropy-x", type=float, default=RunConfig.anisotropy_x)
    parser.add_argument("--anisotropy-y", type=float, default=RunConfig.anisotropy_y)
    parser.add_argument("--trend-degree", type=int, default=RunConfig.trend_degree)
    parser.add_argument("--trend-ridge", type=float, default=RunConfig.trend_ridge)
    return parser


if __name__ == "__main__":
    run(parser().parse_args())
