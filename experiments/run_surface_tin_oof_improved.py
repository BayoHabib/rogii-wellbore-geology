#!/usr/bin/env python3
"""Improved fold-safe OOF TIN audit for geological horizon surfaces.

This keeps the same train-fold TIN interpolation as run_surface_tin_oof.py, but
uses the visible prefix of the validation well to combine surfaces more
carefully:

  - median ensemble, baseline-compatible
  - visible-MAE weighted ensemble
  - visible linear calibration per surface, then weighted ensemble

Only TVT_input visible rows are used for per-well calibration/weights.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from run_surface_tin_oof import (
    DIST_EDGES,
    SURFACES,
    assign_folds,
    build_interpolators,
    collect_train_points,
    interp_surface,
    parse_surfaces,
    rmse,
)


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/surface_tin_oof_improved_codex"
    surfaces: str = ",".join(SURFACES)
    folds: int = 5
    row_stride: int = 16
    max_points_per_fold: int = 80000
    xy_round_ft: float = 1.0
    seed: int = 0
    weight_power: float = 2.0
    min_visible: int = 16
    clip_linear_slope_min: float = 0.5
    clip_linear_slope_max: float = 1.5


def weighted_nanmean(stack: np.ndarray, weights: np.ndarray) -> np.ndarray:
    ok = np.isfinite(stack)
    w = np.asarray(weights, dtype=float)[:, None] * ok
    num = np.nansum(stack * w, axis=0)
    den = np.sum(w, axis=0)
    out = np.full(stack.shape[1], np.nan, dtype=float)
    good = den > 0
    out[good] = num[good] / den[good]
    return out


def visible_weights(preds: list[np.ndarray], target: np.ndarray, visible: np.ndarray, power: float) -> np.ndarray:
    vals = []
    for p in preds:
        err = np.abs(p[visible] - target[visible])
        mae = float(np.nanmedian(err)) if np.isfinite(err).any() else 1e6
        vals.append(1.0 / max(mae, 1.0) ** float(power))
    w = np.asarray(vals, dtype=float)
    if not np.isfinite(w).any() or float(np.nansum(w)) <= 0:
        return np.ones(len(preds), dtype=float) / max(1, len(preds))
    w = np.where(np.isfinite(w), w, 0.0)
    return w / np.sum(w)


def calibrate_visible(pred: np.ndarray, target: np.ndarray, visible: np.ndarray, cfg: Config) -> tuple[np.ndarray, float, float]:
    p = np.asarray(pred, dtype=float)
    y = np.asarray(target, dtype=float)
    ok = visible & np.isfinite(p) & np.isfinite(y)
    if int(ok.sum()) < int(cfg.min_visible) or float(np.nanstd(p[ok])) < 1e-9:
        bias = float(np.nanmedian(y[ok] - p[ok])) if ok.any() else 0.0
        return p + bias, 1.0, bias
    slope, intercept = np.polyfit(p[ok], y[ok], 1)
    slope = float(np.clip(slope, cfg.clip_linear_slope_min, cfg.clip_linear_slope_max))
    intercept = float(np.nanmedian(y[ok] - slope * p[ok]))
    return slope * p + intercept, slope, intercept


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    surfaces = parse_surfaces(cfg.surfaces)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.folds, cfg.seed)

    model_names = ["median_ens", "weighted_ens", "calibrated_weighted_ens"]
    pooled_dist: list[np.ndarray] = []
    pooled_errs: dict[str, list[np.ndarray]] = {n: [] for n in [*surfaces, *model_names]}
    rows: list[dict] = []
    fold_rows: list[dict] = []

    for fold in range(int(cfg.folds)):
        train_paths = [by_well[w] for w in wells if folds[w] != fold]
        val_wells = [w for w in wells if folds[w] == fold]
        pts = collect_train_points(train_paths, surfaces, cfg)
        interps, center, scale, n_vertices, n_faces = build_interpolators(pts, surfaces)
        print(f"[surface-tin-improved] fold={fold} train_pts={n_vertices} faces={n_faces} val_wells={len(val_wells)}", flush=True)
        fold_eval = 0
        for w in val_wells:
            h = pd.read_csv(by_well[w]).sort_values("MD").reset_index(drop=True)
            required = {"MD", "X", "Y", "Z", "TVT", "TVT_input", *surfaces}
            if not required.issubset(h.columns):
                continue
            x = h["X"].to_numpy(float)
            y = h["Y"].to_numpy(float)
            z = h["Z"].to_numpy(float)
            tvt = h["TVT"].to_numpy(float)
            tvt_input = h["TVT_input"].to_numpy(float)
            visible = np.isfinite(tvt_input)
            eval_mask = (~visible) & np.isfinite(tvt)
            if visible.sum() < int(cfg.min_visible) or eval_mask.sum() < 20:
                continue
            anchor_idx = int(np.flatnonzero(visible)[-1])
            dist = h["MD"].to_numpy(float)[eval_mask] - float(h["MD"].iloc[anchor_idx])
            rec: dict[str, float | int | str] = {
                "well": w,
                "fold": fold,
                "n_eval": int(eval_mask.sum()),
                "rmse_hold": rmse(float(tvt_input[anchor_idx]) - tvt[eval_mask]),
            }

            raw_preds: list[np.ndarray] = []
            cal_preds: list[np.ndarray] = []
            for s in surfaces:
                shat = interp_surface(interps[s], center, scale, x, y)
                offset = float(np.nanmedian((tvt_input[visible] + z[visible]) - shat[visible]))
                raw = shat - z + offset
                cal, slope, intercept = calibrate_visible(raw, tvt_input, visible, cfg)
                raw_preds.append(raw)
                cal_preds.append(cal)
                e = raw[eval_mask] - tvt[eval_mask]
                rec[f"rmse_tvt_{s}"] = rmse(e)
                rec[f"cal_slope_{s}"] = slope
                rec[f"cal_intercept_{s}"] = intercept
                pooled_errs[s].append(e)

            raw_stack = np.vstack(raw_preds)
            cal_stack = np.vstack(cal_preds)
            raw_w = visible_weights(raw_preds, tvt_input, visible, cfg.weight_power)
            cal_w = visible_weights(cal_preds, tvt_input, visible, cfg.weight_power)
            combined = {
                "median_ens": np.nanmedian(raw_stack, axis=0),
                "weighted_ens": weighted_nanmean(raw_stack, raw_w),
                "calibrated_weighted_ens": weighted_nanmean(cal_stack, cal_w),
            }
            for name, pred in combined.items():
                e = pred[eval_mask] - tvt[eval_mask]
                rec[f"rmse_tvt_{name}"] = rmse(e)
                pooled_errs[name].append(e)
            rows.append(rec)
            pooled_dist.append(dist)
            fold_eval += int(eval_mask.sum())
        fold_rows.append({"fold": fold, "n_vertices": n_vertices, "n_faces": n_faces, "n_eval": fold_eval})

    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out_dir / "fold_metrics.csv", index=False)
    dist = np.concatenate(pooled_dist) if pooled_dist else np.array([])
    names = [*surfaces, *model_names]
    pooled = {n: np.concatenate(pooled_errs[n]) if pooled_errs[n] else np.array([]) for n in names}

    lines = [
        f"# Improved Surface TIN OOF - {len(meta)} wells",
        "",
        "## TVT RMSE by distance",
        "",
        "```",
        f"{'dist(ft)':14}{'n':>10}" + "".join(f"{n:>26}" for n in names),
    ]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if int(m.sum()):
            lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>10}" + "".join(f"{rmse(pooled[n][m]):>26.3f}" for n in names))
    if len(dist):
        lines.append(f"{'GLOBAL':14}{len(dist):>10}" + "".join(f"{rmse(pooled[n]):>26.3f}" for n in names))
    lines += ["```", "", "## Per-well"]
    for n in names:
        col = f"rmse_tvt_{n}"
        lines.append(f"- {n}: median={meta[col].median():.3f} mean={meta[col].mean():.3f} wins_vs_hold={int((meta[col] < meta['rmse_hold']).sum())}/{len(meta)}")
    lines.append(f"- hold: median={meta['rmse_hold'].median():.3f} mean={meta['rmse_hold'].mean():.3f}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {**asdict(cfg), "n_wells": int(len(meta)), "hold_median": float(meta["rmse_hold"].median()), "hold_mean": float(meta["rmse_hold"].mean())}
    for n in names:
        col = f"rmse_tvt_{n}"
        summary[f"{n}_global_rmse"] = rmse(pooled[n])
        summary[f"{n}_median_rmse"] = float(meta[col].median())
        summary[f"{n}_mean_rmse"] = float(meta[col].mean())
        summary[f"{n}_wins_vs_hold"] = int((meta[col] < meta["rmse_hold"]).sum())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[surface-tin-improved] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--surfaces", default=Config.surfaces)
    p.add_argument("--folds", type=int, default=Config.folds)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--max-points-per-fold", type=int, default=Config.max_points_per_fold)
    p.add_argument("--xy-round-ft", type=float, default=Config.xy_round_ft)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--weight-power", type=float, default=Config.weight_power)
    p.add_argument("--min-visible", type=int, default=Config.min_visible)
    p.add_argument("--clip-linear-slope-min", type=float, default=Config.clip_linear_slope_min)
    p.add_argument("--clip-linear-slope-max", type=float, default=Config.clip_linear_slope_max)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
