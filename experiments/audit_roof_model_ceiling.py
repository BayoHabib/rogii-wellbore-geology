#!/usr/bin/env python3
"""Measure pooled RMSE ceilings for simple roof parameterizations.

The roof is defined as:

    roof(MD) = TVT(MD) + Z(MD)

and predictions are recovered through:

    TVT_hat(MD) = roof_hat(MD) - Z(MD)

This script measures how far constant, hold-anchor, linear and smooth
piecewise-linear spline roof models can go on the 773 training wells when the
true future TVT is available as an oracle.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/roof_model_ceiling"
    n_controls: str = "3,5,7,9"
    smoothness: float = 10.0
    ridge: float = 1.0e-6
    max_wells: int = 0


def linear_spline_design(x: np.ndarray, n_controls: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2:
        raise ValueError("x must be one-dimensional with at least two samples")
    if not np.all(np.diff(x) >= 0.0):
        raise ValueError("x must be sorted")
    n_controls = int(np.clip(n_controls, 2, len(x)))
    control_x = np.linspace(float(x[0]), float(x[-1]), n_controls)
    right = np.searchsorted(control_x, x, side="right")
    right = np.clip(right, 1, n_controls - 1)
    left = right - 1
    span = np.maximum(control_x[right] - control_x[left], np.finfo(np.float64).eps)
    frac = (x - control_x[left]) / span
    basis = np.zeros((len(x), n_controls), dtype=np.float64)
    rows = np.arange(len(x))
    basis[rows, left] = 1.0 - frac
    basis[rows, right] = frac
    return basis


def second_difference_matrix(n_controls: int) -> np.ndarray:
    if n_controls < 3:
        return np.zeros((0, n_controls), dtype=np.float64)
    d2 = np.zeros((n_controls - 2, n_controls), dtype=np.float64)
    rows = np.arange(n_controls - 2)
    d2[rows, rows] = 1.0
    d2[rows, rows + 1] = -2.0
    d2[rows, rows + 2] = 1.0
    return d2


def solve_penalized(design: np.ndarray, target: np.ndarray, smoothness: float, ridge: float) -> np.ndarray:
    target = np.asarray(target, dtype=np.float64)
    design = np.asarray(design, dtype=np.float64)
    d2 = second_difference_matrix(design.shape[1])
    system = design.T @ design
    rhs = design.T @ target
    if len(d2):
        system += float(smoothness) * (d2.T @ d2)
    system.flat[:: system.shape[0] + 1] += float(ridge)
    return np.linalg.solve(system, rhs)


def rmse(errors: np.ndarray) -> float:
    errors = np.asarray(errors, dtype=np.float64)
    finite = np.isfinite(errors)
    if not finite.any():
        return float("nan")
    return float(np.sqrt(np.mean(np.square(errors[finite]))))


def evaluate_well(path: Path, n_controls_list: list[int], cfg: Config) -> dict[str, float]:
    h = pd.read_csv(path).sort_values("MD").reset_index(drop=True)
    required = {"MD", "Z", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        raise ValueError(f"{path.name}: missing columns {required - set(h.columns)}")

    md = h["MD"].to_numpy(dtype=np.float64)
    z = h["Z"].to_numpy(dtype=np.float64)
    tvt = h["TVT"].to_numpy(dtype=np.float64)
    tvt_input = h["TVT_input"].to_numpy(dtype=np.float64)
    visible = np.isfinite(tvt_input)
    future = np.isfinite(tvt) & ~visible
    if visible.sum() == 0 or future.sum() < 2:
        return {}

    eval_md = md[future]
    eval_tvt = tvt[future]
    eval_z = z[future]
    eval_roof = eval_tvt + eval_z

    anchor_idx = int(np.flatnonzero(visible)[-1])
    anchor_md = float(md[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    anchor_roof = float(anchor_tvt + z[anchor_idx])

    out: dict[str, float] = {}
    out["n_eval"] = float(future.sum())
    out["rmse_hold_anchor"] = rmse(np.full_like(eval_tvt, anchor_tvt) - eval_tvt)

    roof_constant = np.full_like(eval_roof, float(np.mean(eval_roof)))
    out["rmse_roof_constant_free"] = rmse((roof_constant - eval_z) - eval_tvt)

    x_anchor = eval_md - anchor_md
    slope = float(np.dot(x_anchor, eval_roof - anchor_roof) / max(np.dot(x_anchor, x_anchor), 1.0e-12))
    roof_linear_anchor = anchor_roof + slope * x_anchor
    out["rmse_roof_linear_anchor"] = rmse((roof_linear_anchor - eval_z) - eval_tvt)

    design_linear = np.c_[np.ones_like(eval_md), eval_md]
    beta = np.linalg.lstsq(design_linear, eval_roof, rcond=None)[0]
    roof_linear_free = design_linear @ beta
    out["rmse_roof_linear_free"] = rmse((roof_linear_free - eval_z) - eval_tvt)

    for n_controls in n_controls_list:
        n_ctrl = int(np.clip(n_controls, 2, len(eval_md)))

        design_free = linear_spline_design(eval_md, n_ctrl)
        coef_free = solve_penalized(design_free, eval_roof, cfg.smoothness, cfg.ridge)
        roof_spline_free = design_free @ coef_free
        out[f"rmse_roof_spline_free_k{n_ctrl}"] = rmse((roof_spline_free - eval_z) - eval_tvt)

        support = np.r_[anchor_md, eval_md]
        design_pin_full = linear_spline_design(support, n_ctrl)
        design_pin = design_pin_full[1:, 1:]
        residual = eval_roof - anchor_roof
        coef_rest = solve_penalized(design_pin, residual, cfg.smoothness, cfg.ridge)
        roof_spline_anchor = anchor_roof + design_pin @ coef_rest
        out[f"rmse_roof_spline_anchor_k{n_ctrl}"] = rmse((roof_spline_anchor - eval_z) - eval_tvt)

    return out


def pooled_rmse(frame: pd.DataFrame, column: str) -> float:
    values = frame[column].to_numpy(dtype=np.float64)
    weights = frame["n_eval"].to_numpy(dtype=np.float64)
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not finite.any():
        return float("nan")
    return float(np.sqrt(np.average(np.square(values[finite]), weights=weights[finite])))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=Config.data_dir)
    parser.add_argument("--out-dir", default=Config.out_dir)
    parser.add_argument("--n-controls", default=Config.n_controls)
    parser.add_argument("--smoothness", type=float, default=Config.smoothness)
    parser.add_argument("--ridge", type=float, default=Config.ridge)
    parser.add_argument("--max-wells", type=int, default=Config.max_wells)
    args = parser.parse_args()

    cfg = Config(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        n_controls=args.n_controls,
        smoothness=args.smoothness,
        ridge=args.ridge,
        max_wells=args.max_wells,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_controls_list = [int(token) for token in cfg.n_controls.split(",") if token.strip()]
    rows: list[dict[str, float | str]] = []
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]

    for idx, path in enumerate(paths, start=1):
        metrics = evaluate_well(path, n_controls_list, cfg)
        if not metrics:
            continue
        metrics["well"] = path.name.replace("__horizontal_well.csv", "")
        rows.append(metrics)
        if idx % 50 == 0 or idx == len(paths):
            print(f"[roof-ceiling] {idx}/{len(paths)}", flush=True)

    frame = pd.DataFrame(rows).sort_values("well").reset_index(drop=True)
    frame.to_csv(out_dir / "per_well_metrics.csv", index=False)

    summary: dict[str, float | int | list[int]] = {
        "well_count": int(len(frame)),
        "n_controls": n_controls_list,
        "smoothness": float(cfg.smoothness),
        "ridge": float(cfg.ridge),
    }
    metric_cols = [c for c in frame.columns if c.startswith("rmse_")]
    for col in metric_cols:
        summary[col] = pooled_rmse(frame, col)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ordered = [
        "rmse_roof_constant_free",
        "rmse_hold_anchor",
        "rmse_roof_linear_anchor",
        "rmse_roof_linear_free",
    ]
    for n_controls in n_controls_list:
        ordered.append(f"rmse_roof_spline_anchor_k{n_controls}")
        ordered.append(f"rmse_roof_spline_free_k{n_controls}")

    lines = [
        "# Roof Model Ceiling",
        "",
        f"Wells evaluated: {len(frame)}",
        f"Smoothness: {cfg.smoothness}",
        "",
        "| model | pooled RMSE oracle |",
        "|---|---:|",
    ]
    for col in ordered:
        if col in summary:
            lines.append(f"| `{col}` | {float(summary[col]):.4f} ft |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
