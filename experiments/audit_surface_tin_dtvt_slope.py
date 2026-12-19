#!/usr/bin/env python3
"""Audit whether OOF surface-TIN priors estimate local dTVT/dMD.

This script reuses `outputs/surface_tin_oof_codex/well_metrics.csv` only for
configuration provenance, then rebuilds fold-safe surface TIN predictions and
compares gradient(TVT_surface, MD) with gradient(TVT_true, MD) on hidden rows.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import Delaunay

from run_surface_tin_oof import SURFACES, assign_folds, collect_train_points, interp_surface, parse_surfaces


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/surface_tin_dtvt_slope_audit_codex"
    surfaces: str = ",".join(SURFACES)
    folds: int = 5
    row_stride: int = 16
    max_points_per_fold: int = 80000
    xy_round_ft: float = 1.0
    seed: int = 0


def rmse(e: np.ndarray) -> float:
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e * e))) if len(e) else float("nan")


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return float("nan")
    aa = a[ok]
    bb = b[ok]
    if np.std(aa) < 1e-12 or np.std(bb) < 1e-12:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def gradient_by_md(y: np.ndarray, md: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    md = np.asarray(md, dtype=float)
    ok = np.isfinite(y) & np.isfinite(md)
    if ok.sum() < 3:
        return np.full_like(y, np.nan, dtype=float)
    filled = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
    d = np.gradient(filled, md)
    return np.where(np.isfinite(d), d, np.nan)


def build_interpolators(pts: pd.DataFrame, surfaces: list[str]):
    xy = pts[["X", "Y"]].to_numpy(float)
    center = xy.mean(axis=0)
    scale = np.maximum(xy.std(axis=0), 1e-9)
    tri = Delaunay((xy - center) / scale)
    out = {}
    xy_s = (xy - center) / scale
    for s in surfaces:
        v = pts[s].to_numpy(float)
        out[s] = (LinearNDInterpolator(tri, v, fill_value=np.nan), NearestNDInterpolator(xy_s, v))
    return out, center, scale


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    surfaces = parse_surfaces(cfg.surfaces)
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.folds, cfg.seed)

    rows: list[dict] = []
    pooled: dict[str, list[np.ndarray]] = {s: [] for s in [*surfaces, "surface_median_ens", "anchor_tail_slope"]}
    pooled_true: list[np.ndarray] = []
    for fold in range(int(cfg.folds)):
        train_paths = [by_well[w] for w in wells if folds[w] != fold]
        val_wells = [w for w in wells if folds[w] == fold]
        pts = collect_train_points(train_paths, surfaces, cfg)
        interps, center, scale = build_interpolators(pts, surfaces)
        print(f"[surface-slope] fold={fold} pts={len(pts)} val={len(val_wells)}", flush=True)
        for w in val_wells:
            h = pd.read_csv(by_well[w]).sort_values("MD").reset_index(drop=True)
            required = {"MD", "X", "Y", "Z", "TVT", "TVT_input", *surfaces}
            if not required.issubset(h.columns):
                continue
            md = h["MD"].to_numpy(float)
            x = h["X"].to_numpy(float)
            y = h["Y"].to_numpy(float)
            z = h["Z"].to_numpy(float)
            tvt = h["TVT"].to_numpy(float)
            tvt_input = h["TVT_input"].to_numpy(float)
            visible = np.isfinite(tvt_input)
            eval_mask = (~visible) & np.isfinite(tvt)
            if visible.sum() < 8 or eval_mask.sum() < 20:
                continue
            true_slope = gradient_by_md(tvt, md)
            rec: dict[str, float | str | int] = {"well": w, "fold": fold, "n_eval": int(eval_mask.sum())}
            pred_slopes = []
            for s in surfaces:
                shat = interp_surface(interps[s], center, scale, x, y)
                offset = float(np.nanmedian((tvt_input[visible] + z[visible]) - shat[visible]))
                tvt_s = shat - z + offset
                slope_s = gradient_by_md(tvt_s, md)
                e = slope_s[eval_mask] - true_slope[eval_mask]
                rec[f"rmse_slope_{s}"] = rmse(e)
                rec[f"corr_slope_{s}"] = safe_corr(slope_s[eval_mask], true_slope[eval_mask])
                pred_slopes.append(slope_s)
                pooled[s].append(e)
            ens_tvt = np.nanmedian(
                np.vstack(
                    [
                        interp_surface(interps[s], center, scale, x, y)
                        - z
                        + float(np.nanmedian((tvt_input[visible] + z[visible]) - interp_surface(interps[s], center, scale, x, y)[visible]))
                        for s in surfaces
                    ]
                ),
                axis=0,
            )
            ens_slope = gradient_by_md(ens_tvt, md)
            ens_e = ens_slope[eval_mask] - true_slope[eval_mask]
            rec["rmse_slope_surface_median_ens"] = rmse(ens_e)
            rec["corr_slope_surface_median_ens"] = safe_corr(ens_slope[eval_mask], true_slope[eval_mask])
            pooled["surface_median_ens"].append(ens_e)

            vis_idx = np.flatnonzero(visible)
            tail = vis_idx[-min(64, len(vis_idx)) :]
            if len(tail) >= 3:
                tail_rate = float(np.polyfit(md[tail], tvt_input[tail], 1)[0])
            else:
                tail_rate = 0.0
            tail_e = np.full(int(eval_mask.sum()), tail_rate, dtype=float) - true_slope[eval_mask]
            rec["rmse_slope_anchor_tail_slope"] = rmse(tail_e)
            rec["corr_slope_anchor_tail_slope"] = safe_corr(np.full(int(eval_mask.sum()), tail_rate), true_slope[eval_mask])
            pooled["anchor_tail_slope"].append(tail_e)
            pooled_true.append(true_slope[eval_mask])
            rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "slope_metrics_by_well.csv", index=False)
    names = [*surfaces, "surface_median_ens", "anchor_tail_slope"]
    summary_rows = []
    true_all = np.concatenate(pooled_true) if pooled_true else np.array([])
    for n in names:
        e = np.concatenate(pooled[n]) if pooled[n] else np.array([])
        pred_minus_true_rmse = rmse(e)
        col = f"rmse_slope_{n}"
        corr_col = f"corr_slope_{n}"
        summary_rows.append(
            {
                "model": n,
                "pooled_slope_rmse": pred_minus_true_rmse,
                "per_well_median_slope_rmse": float(df[col].median()) if col in df else float("nan"),
                "per_well_mean_slope_rmse": float(df[col].mean()) if col in df else float("nan"),
                "per_well_median_corr": float(df[corr_col].median()) if corr_col in df else float("nan"),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("pooled_slope_rmse")
    summary.to_csv(out_dir / "slope_summary.csv", index=False)
    lines = [f"# Surface TIN dTVT/dMD audit - {len(df)} wells", "", summary.round(6).to_string(index=False)]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[surface-slope] wrote {out_dir}", flush=True)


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
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
