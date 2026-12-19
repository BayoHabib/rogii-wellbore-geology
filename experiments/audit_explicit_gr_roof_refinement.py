#!/usr/bin/env python3
"""Refine a kriged roof with an explicit segment-wise GR matching energy.

This is the corrected ablation of ``audit_kriging_similarity_continuous_deformation``:

* optimize the roof R = TVT + Z;
* use only 3 or 5 piecewise-linear roof controls;
* compare measured GR_h against Typewell(R - Z) on overlapping physical segments;
* include visible history before the anchor;
* downweight locally uninformative GR segments;
* never use hidden TVT during optimization.
"""

from __future__ import annotations

import argparse
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.optimize import minimize

from audit_kriging_gr_similarity_correction import (
    AuditConfig,
    build_kriging_trajectory,
)


@dataclass(frozen=True)
class Config:
    data_dir: str = "data/npz/rogii/train"
    kriging_config: str = "outputs/structural_kriging_blend_tail_clip003_full/config.json"
    out_dir: str = "outputs/explicit_gr_roof_refinement"
    jobs: int = 12
    max_wells: int = 0
    sample_seed: int = 20260727
    controls: str = "3,5"
    visible_history_ft: float = 256.0
    segment_ft: float = 256.0
    overlap_ft: float = 128.0
    scales_ft: str = "8,24,64"
    max_displacement_ft: float = 40.0
    amplitude_penalty: float = 0.025
    curvature_penalty: float = 0.12
    global_weight: float = 0.15
    derivative_weight: float = 0.15
    restarts: int = 4
    max_iterations: int = 100
    seed: int = 20260727
    plot_wells: int = 16


def parse_numbers(text: str, cast=float) -> tuple:
    return tuple(cast(value.strip()) for value in str(text).split(",") if value.strip())


def load_kriging_config(path: Path) -> AuditConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    fields = AuditConfig.__dataclass_fields__
    return AuditConfig(**{key: value for key, value in payload.items() if key in fields})


def robust_location_scale(values: np.ndarray) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 1.0
    center = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - center)))
    if not np.isfinite(scale) or scale < 1.0e-5:
        scale = max(float(np.std(values)), 1.0)
    return center, scale


def standardized(values: np.ndarray) -> np.ndarray:
    center, scale = robust_location_scale(values)
    return (np.asarray(values, dtype=np.float64) - center) / scale


def ncc(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=np.float64) - float(np.mean(left))
    right = np.asarray(right, dtype=np.float64) - float(np.mean(right))
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 1.0e-10 else 0.0


def smooth(values: np.ndarray, width_rows: int) -> np.ndarray:
    width_rows = max(1, int(width_rows))
    return uniform_filter1d(values, size=width_rows, mode="nearest") if width_rows > 1 else values


def linear_basis(md: np.ndarray, anchor_md: float, count: int) -> np.ndarray:
    """Piecewise-linear basis; all deformation is zero at and before anchor."""
    future = np.maximum(np.asarray(md, dtype=np.float64) - float(anchor_md), 0.0)
    span = max(float(future[-1]), 1.0)
    controls = np.linspace(0.0, span, int(count))
    basis = np.zeros((len(md), int(count)), dtype=np.float64)
    for column in range(int(count)):
        if column == 0:
            left, center, right = 0.0, 0.0, controls[1]
        elif column == count - 1:
            left, center, right = controls[-2], controls[-1], controls[-1]
        else:
            left, center, right = controls[column - 1], controls[column], controls[column + 1]
        if center > left:
            mask = (future >= left) & (future <= center)
            basis[mask, column] = (future[mask] - left) / (center - left)
        if right > center:
            mask = (future >= center) & (future <= right)
            basis[mask, column] = np.maximum(basis[mask, column], (right - future[mask]) / (right - center))
    basis[future <= 0.0] = 0.0
    return basis


def interpolate_typewell(tvt: np.ndarray, tw_tvt: np.ndarray, tw_gr: np.ndarray) -> np.ndarray:
    order = np.argsort(tw_tvt)
    xp, fp = np.asarray(tw_tvt)[order], np.asarray(tw_gr)[order]
    keep = np.r_[True, np.diff(xp) > 1.0e-8]
    return np.interp(tvt, xp[keep], fp[keep], left=np.nan, right=np.nan)


def segment_slices(md: np.ndarray, segment_ft: float, overlap_ft: float) -> list[slice]:
    step = max(float(np.median(np.diff(md))), 1.0e-6)
    width = max(8, int(round(segment_ft / step)))
    stride = max(1, int(round((segment_ft - overlap_ft) / step)))
    starts = list(range(0, max(1, len(md) - width + 1), stride))
    final = max(0, len(md) - width)
    if not starts or starts[-1] != final:
        starts.append(final)
    return [slice(start, min(len(md), start + width)) for start in sorted(set(starts))]


def signal_loss(observed: np.ndarray, projected: np.ndarray, md_step: float, scales: tuple[float, ...], derivative_weight: float) -> float:
    valid = np.isfinite(observed) & np.isfinite(projected)
    if valid.mean() < 0.75 or valid.sum() < 16:
        return 8.0
    observed, projected = observed[valid], projected[valid]
    losses = []
    for scale in scales:
        width = max(1, int(round(float(scale) / md_step)))
        h = smooth(observed, width)
        g = smooth(projected, width)
        hz, gz = standardized(h), standardized(g)
        value = 0.65 * (1.0 - ncc(hz, gz)) + 0.35 * np.mean(np.abs(hz - gz))
        if derivative_weight > 0 and len(h) > 8:
            value += float(derivative_weight) * (1.0 - ncc(np.diff(hz), np.diff(gz)))
        losses.append(value)
    return float(np.mean(losses))


class RoofObjective:
    def __init__(self, md, z, gr, base_roof, tw_tvt, tw_gr, anchor_md, controls, cfg):
        self.md = md
        self.z = z
        self.gr = gr
        self.base_roof = base_roof
        self.tw_tvt = tw_tvt
        self.tw_gr = tw_gr
        self.basis = linear_basis(md, anchor_md, controls)
        self.cfg = cfg
        self.scales = parse_numbers(cfg.scales_ft, float)
        self.md_step = max(float(np.median(np.diff(md))), 1.0e-6)
        self.segments = segment_slices(md, cfg.segment_ft, cfg.overlap_ft)
        segment_scales = np.asarray([robust_location_scale(gr[item])[1] for item in self.segments])
        reference = max(float(np.median(segment_scales[segment_scales > 1.0e-6])), 1.0e-6)
        # Stable segments retain 15% weight: geometry dominates but GR is not discarded.
        self.weights = 0.15 + 0.85 * np.clip(segment_scales / reference, 0.0, 1.0)

    def curve(self, free_controls: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        coefficients = np.r_[0.0, np.asarray(free_controls, dtype=np.float64)]
        delta = self.basis @ coefficients
        roof = self.base_roof + delta
        tvt = roof - self.z
        projected = interpolate_typewell(tvt, self.tw_tvt, self.tw_gr)
        return roof, tvt, projected

    def __call__(self, free_controls: np.ndarray) -> float:
        _, _, projected = self.curve(free_controls)
        losses = np.asarray([
            signal_loss(self.gr[item], projected[item], self.md_step, self.scales, self.cfg.derivative_weight)
            for item in self.segments
        ])
        match = float(np.average(losses, weights=self.weights))
        global_loss = signal_loss(self.gr, projected, self.md_step, self.scales, 0.0)
        coefficients = np.r_[0.0, np.asarray(free_controls, dtype=np.float64)]
        amplitude = float(np.mean(np.square(coefficients / self.cfg.max_displacement_ft)))
        curvature = float(np.mean(np.diff(coefficients, n=2) ** 2) / max(self.cfg.max_displacement_ft**2, 1.0)) if len(coefficients) > 2 else 0.0
        return match + self.cfg.global_weight * global_loss + self.cfg.amplitude_penalty * amplitude + self.cfg.curvature_penalty * curvature


def optimize_objective(objective: RoofObjective, controls: int, cfg: Config, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    starts = [np.zeros(controls - 1, dtype=np.float64)]
    for _ in range(max(0, cfg.restarts - 1)):
        starts.append(rng.normal(0.0, 0.15 * cfg.max_displacement_ft, controls - 1))
    bounds = [(-cfg.max_displacement_ft, cfg.max_displacement_ft)] * (controls - 1)
    best = None
    for start in starts:
        result = minimize(
            objective,
            np.clip(start, -cfg.max_displacement_ft, cfg.max_displacement_ft),
            method="Powell",
            bounds=bounds,
            options={"maxiter": cfg.max_iterations, "xtol": 0.05, "ftol": 1.0e-4},
        )
        if best is None or float(result.fun) < float(best.fun):
            best = result
    roof, tvt, projected = objective.curve(best.x)
    return {
        "objective": float(best.fun),
        "controls": np.r_[0.0, best.x],
        "roof": roof,
        "tvt": tvt,
        "projected_gr": projected,
        "success": bool(best.success),
        "evaluations": int(best.nfev),
    }


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    valid = np.isfinite(prediction) & np.isfinite(target)
    return float(np.sqrt(np.mean((prediction[valid] - target[valid]) ** 2)))


def process_file(path_string: str, cfg_dict: dict, kriging_dict: dict) -> tuple[dict | None, str | None]:
    cfg = Config(**cfg_dict)
    kriging = AuditConfig(**kriging_dict)
    path = Path(path_string)
    try:
        with np.load(path, allow_pickle=False) as data:
            base = build_kriging_trajectory(data, kriging)
            if base is None:
                return None, None
            eval_idx = np.asarray(base["eval_idx"], dtype=int)
            stride = max(1, int(kriging.stride))
            visible_idx = np.flatnonzero(
                np.asarray(data["h_visible_mask"], dtype=bool)
                & np.isfinite(np.asarray(data["h_TVT_input"], dtype=float))
                & (np.asarray(data["h_MD"], dtype=float) >= base["anchor_md"] - cfg.visible_history_ft)
            )[::stride]
            support = np.r_[visible_idx, eval_idx]
            md = np.asarray(data["h_MD"], dtype=float)[support]
            z = np.asarray(data["h_Z"], dtype=float)[support]
            gr = np.asarray(data["h_GR"], dtype=float)[support]
            visible_tvt = np.asarray(data["h_TVT_input"], dtype=float)[visible_idx]
            base_tvt = np.r_[visible_tvt, np.asarray(base["tvt_krig"], dtype=float)]
            base_roof = base_tvt + z
            true_eval = np.asarray(data["h_TVT"], dtype=float)[eval_idx]
            tw_tvt = np.asarray(data["t_TVT"], dtype=float)
            tw_gr = np.asarray(data["t_GR"], dtype=float)

        row = {
            "well": path.stem,
            "points": int(len(eval_idx)),
            "rmse_kriging": rmse(base["tvt_krig"], true_eval),
        }
        detail = {"md": md, "eval_start": len(visible_idx), "truth": true_eval, "base_tvt": base_tvt, "gr": gr}
        for controls in parse_numbers(cfg.controls, int):
            objective = RoofObjective(md, z, gr, base_roof, tw_tvt, tw_gr, base["anchor_md"], controls, cfg)
            initial_energy = float(objective(np.zeros(controls - 1)))
            fit = optimize_objective(objective, controls, cfg, cfg.seed + int(path.stem, 16) + controls)
            pred = fit["tvt"][len(visible_idx):]
            row[f"energy_initial_k{controls}"] = initial_energy
            row[f"energy_refined_k{controls}"] = fit["objective"]
            row[f"rmse_refined_k{controls}"] = rmse(pred, true_eval)
            row[f"rmse_delta_k{controls}"] = row[f"rmse_refined_k{controls}"] - row["rmse_kriging"]
            row[f"max_displacement_k{controls}"] = float(np.max(np.abs(fit["tvt"] - base_tvt)))
            row[f"controls_k{controls}"] = json.dumps(fit["controls"].tolist())
            detail[f"tvt_k{controls}"] = fit["tvt"]
            detail[f"gr_k{controls}"] = fit["projected_gr"]
        row["_detail"] = detail
        return row, None
    except Exception:
        return None, traceback.format_exc()


def pooled(records: list[dict], prediction: str) -> float:
    pred, truth = [], []
    for record in records:
        detail = record["_detail"]
        start = detail["eval_start"]
        pred.append(detail[prediction][start:] if prediction != "base_tvt" else detail["base_tvt"][start:])
        truth.append(detail["truth"])
    return rmse(np.concatenate(pred), np.concatenate(truth))


def save_figures(records: list[dict], out_dir: Path, controls: tuple[int, ...], count: int) -> None:
    if count <= 0:
        return
    key = f"rmse_delta_k{controls[-1]}"
    order = np.argsort([record[key] for record in records])
    indices = np.unique(np.r_[order[: max(1, count // 2)], order[-max(1, count // 2):]])
    for rank, index in enumerate(indices):
        record = records[int(index)]
        detail = record["_detail"]
        md, start = detail["md"], detail["eval_start"]
        figure, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
        axes[0].plot(md[start:], detail["truth"], color="black", lw=1.5, label="TVT true (audit)")
        axes[0].plot(md[start:], detail["base_tvt"][start:], color="#dc2626", lw=1.0, label="kriging")
        for control in controls:
            axes[0].plot(md[start:], detail[f"tvt_k{control}"][start:], lw=1.0, label=f"roof k={control}")
        axes[0].legend(ncol=4)
        axes[0].set_ylabel("TVT (ft)")
        axes[0].set_title(f"{record['well']} | kriging {record['rmse_kriging']:.2f} ft")
        axes[1].plot(md, detail["gr"], color="black", lw=0.8, alpha=0.75, label="GR_h")
        for control in controls:
            axes[1].plot(md, detail[f"gr_k{control}"], lw=0.8, label=f"Typewell(R_k{control}-Z)")
        axes[1].axvline(md[start], color="0.3", ls="--", lw=0.8, label="anchor")
        axes[1].legend(ncol=4)
        axes[1].set_xlabel("MD (ft)")
        axes[1].set_ylabel("GR")
        figure.tight_layout()
        figure.savefig(out_dir / f"case_{rank:02d}_{record['well']}.png", dpi=150)
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    for field in Config.__dataclass_fields__.values():
        parser.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default)
    cfg = Config(**vars(parser.parse_args()))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(cfg.data_dir).glob("*.npz"))
    if 0 < cfg.max_wells < len(paths):
        rng = np.random.default_rng(cfg.sample_seed)
        selected = np.sort(rng.choice(len(paths), size=cfg.max_wells, replace=False))
        paths = [paths[int(index)] for index in selected]
    kriging = load_kriging_config(Path(cfg.kriging_config))
    kriging_dict = asdict(kriging)
    records, failures = [], {}
    with ProcessPoolExecutor(max_workers=cfg.jobs) as pool:
        futures = {pool.submit(process_file, str(path), asdict(cfg), kriging_dict): path for path in paths}
        for done, future in enumerate(as_completed(futures), 1):
            record, error = future.result()
            if record is not None:
                records.append(record)
            if error:
                failures[futures[future].stem] = error
            if done % 25 == 0 or done == len(futures):
                print(f"[roof-gr] {done}/{len(futures)}", flush=True)
    if not records:
        raise RuntimeError("no valid wells")
    records.sort(key=lambda item: item["well"])
    controls = parse_numbers(cfg.controls, int)
    metrics = [{key: value for key, value in record.items() if key != "_detail"} for record in records]
    pd.DataFrame(metrics).to_csv(out_dir / "per_well.csv", index=False)
    summary = {
        "config": asdict(cfg),
        "wells": len(records),
        "failures": len(failures),
        "pooled_rmse_kriging": pooled(records, "base_tvt"),
    }
    for control in controls:
        summary[f"pooled_rmse_refined_k{control}"] = pooled(records, f"tvt_k{control}")
        summary[f"wells_improved_k{control}"] = int(sum(record[f"rmse_delta_k{control}"] < 0 for record in records))
        summary[f"median_rmse_delta_k{control}"] = float(np.median([record[f"rmse_delta_k{control}"] for record in records]))
        summary[f"median_energy_gain_k{control}"] = float(np.median([
            record[f"energy_initial_k{control}"] - record[f"energy_refined_k{control}"] for record in records
        ]))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        (out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    save_figures(records, out_dir, controls, cfg.plot_wells)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
