#!/usr/bin/env python3
"""Fold-safe OOF TIN audit for geological horizon surfaces.

For each fold, build X/Y Delaunay support from train wells only, interpolate
each horizon on validation wells, convert the interpolated horizon to TVT using
a visible-prefix well offset:

    TVT_s = S_hat(X,Y) - Z + median(TVT_input + Z - S_hat)

The script reports both surface-shape RMSE and implied TVT RMSE.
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


SURFACES = ("ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA")
DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/surface_tin_oof_codex"
    surfaces: str = ",".join(SURFACES)
    folds: int = 5
    row_stride: int = 16
    max_points_per_fold: int = 80000
    xy_round_ft: float = 1.0
    seed: int = 0


def parse_surfaces(text: str) -> list[str]:
    out = [s.strip() for s in str(text).split(",") if s.strip()]
    return out or list(SURFACES)


def rmse(e: np.ndarray) -> float:
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e * e))) if len(e) else float("nan")


def assign_folds(wells: list[str], folds: int, seed: int) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    order = np.arange(len(wells))
    rng.shuffle(order)
    f = np.empty(len(wells), dtype=int)
    f[order] = np.arange(len(wells)) % int(folds)
    return {w: int(f[i]) for i, w in enumerate(wells)}


def collect_train_points(paths: list[Path], surfaces: list[str], cfg: Config) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    usecols = ["X", "Y", *surfaces]
    for i, p in enumerate(paths, 1):
        h = pd.read_csv(p, usecols=lambda c: c in usecols)
        if not {"X", "Y", *surfaces}.issubset(h.columns):
            continue
        h = h.iloc[:: max(1, int(cfg.row_stride))].copy()
        ok = np.isfinite(h["X"]) & np.isfinite(h["Y"])
        for s in surfaces:
            ok &= np.isfinite(h[s])
        rows.append(h.loc[ok, usecols])
        if i % 200 == 0:
            print(f"[surface-tin] loaded {i}/{len(paths)} train files rows={sum(len(r) for r in rows)}", flush=True)
    pts = pd.concat(rows, ignore_index=True)
    q = max(float(cfg.xy_round_ft), 1e-9)
    pts["xq"] = np.round(pts["X"].to_numpy(float) / q) * q
    pts["yq"] = np.round(pts["Y"].to_numpy(float) / q) * q
    agg = {"X": "mean", "Y": "mean"}
    for s in surfaces:
        agg[s] = "mean"
    pts = pts.groupby(["xq", "yq"], as_index=False).agg(agg)
    if cfg.max_points_per_fold and len(pts) > int(cfg.max_points_per_fold):
        pts = pts.sample(n=int(cfg.max_points_per_fold), random_state=int(cfg.seed)).sort_index().reset_index(drop=True)
    return pts


def build_interpolators(pts: pd.DataFrame, surfaces: list[str]):
    xy = pts[["X", "Y"]].to_numpy(float)
    center = xy.mean(axis=0)
    scale = np.maximum(xy.std(axis=0), 1e-9)
    xy_s = (xy - center) / scale
    tri = Delaunay(xy_s)
    out = {}
    for s in surfaces:
        v = pts[s].to_numpy(float)
        out[s] = (LinearNDInterpolator(tri, v, fill_value=np.nan), NearestNDInterpolator(xy_s, v))
    return out, center, scale, int(len(pts)), int(len(tri.simplices))


def interp_surface(interps, center: np.ndarray, scale: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    lin, nn = interps
    q = (np.c_[x, y] - center) / scale
    out = np.asarray(lin(q), dtype=float)
    miss = ~np.isfinite(out)
    if miss.any():
        out[miss] = np.asarray(nn(q[miss]), dtype=float)
    return out


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    surfaces = parse_surfaces(cfg.surfaces)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.folds, cfg.seed)

    rows: list[dict] = []
    fold_rows: list[dict] = []
    pooled_dist: list[np.ndarray] = []
    pooled_errs: dict[str, list[np.ndarray]] = {s: [] for s in surfaces}
    pooled_surface_errs: dict[str, list[np.ndarray]] = {s: [] for s in surfaces}
    pooled_ens_err: list[np.ndarray] = []
    for fold in range(int(cfg.folds)):
        train_paths = [by_well[w] for w in wells if folds[w] != fold]
        val_wells = [w for w in wells if folds[w] == fold]
        pts = collect_train_points(train_paths, surfaces, cfg)
        interps, center, scale, n_vertices, n_faces = build_interpolators(pts, surfaces)
        print(f"[surface-tin] fold={fold} train_pts={n_vertices} faces={n_faces} val_wells={len(val_wells)}", flush=True)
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
            if visible.sum() < 8 or eval_mask.sum() < 20:
                continue
            anchor_idx = int(np.flatnonzero(visible)[-1])
            dist = h["MD"].to_numpy(float)[eval_mask] - float(h["MD"].iloc[anchor_idx])
            rec: dict[str, float | int | str] = {
                "well": w,
                "fold": fold,
                "n_eval": int(eval_mask.sum()),
                "rmse_hold": rmse(float(tvt_input[anchor_idx]) - tvt[eval_mask]),
            }
            preds: list[np.ndarray] = []
            surface_pred: dict[str, np.ndarray] = {}
            for s in surfaces:
                shat = interp_surface(interps[s], center, scale, x, y)
                surface_pred[s] = shat
                offset = float(np.nanmedian((tvt_input[visible] + z[visible]) - shat[visible]))
                tvt_s = shat - z + offset
                e = tvt_s[eval_mask] - tvt[eval_mask]
                se = shat[eval_mask] - h[s].to_numpy(float)[eval_mask]
                rec[f"rmse_tvt_{s}"] = rmse(e)
                rec[f"rmse_surface_{s}"] = rmse(se)
                rec[f"offset_{s}"] = offset
                preds.append(tvt_s)
                pooled_errs[s].append(e)
                pooled_surface_errs[s].append(se)
            pred_stack = np.vstack(preds)
            ens_med = np.nanmedian(pred_stack, axis=0)
            ens_mean = np.nanmean(pred_stack, axis=0)
            e_med = ens_med[eval_mask] - tvt[eval_mask]
            e_mean = ens_mean[eval_mask] - tvt[eval_mask]
            rec["rmse_tvt_surface_median_ens"] = rmse(e_med)
            rec["rmse_tvt_surface_mean_ens"] = rmse(e_mean)
            pooled_ens_err.append(e_med)
            pooled_dist.append(dist)
            rows.append(rec)
            fold_eval += int(eval_mask.sum())
        fold_rows.append({"fold": fold, "n_vertices": n_vertices, "n_faces": n_faces, "n_eval": fold_eval})

    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out_dir / "fold_metrics.csv", index=False)

    dist = np.concatenate(pooled_dist) if pooled_dist else np.array([])
    names = [*surfaces, "surface_median_ens"]
    pooled = {s: np.concatenate(pooled_errs[s]) if pooled_errs[s] else np.array([]) for s in surfaces}
    pooled["surface_median_ens"] = np.concatenate(pooled_ens_err) if pooled_ens_err else np.array([])
    lines = [
        f"# Surface TIN OOF - {len(meta)} wells",
        "",
        "## TVT RMSE by distance",
        "",
        "```",
        f"{'dist(ft)':14}{'n':>10}" + "".join(f"{n:>18}" for n in names),
    ]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if int(m.sum()):
            lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>10}" + "".join(f"{rmse(pooled[n][m]):>18.3f}" for n in names))
    if len(dist):
        lines.append(f"{'GLOBAL':14}{len(dist):>10}" + "".join(f"{rmse(pooled[n]):>18.3f}" for n in names))
    lines += ["```", ""]
    lines.append("## Per-well")
    for n in names:
        col = f"rmse_tvt_{n}" if n in surfaces else "rmse_tvt_surface_median_ens"
        lines.append(f"- {n}: median={meta[col].median():.3f} mean={meta[col].mean():.3f} wins_vs_hold={int((meta[col] < meta['rmse_hold']).sum())}/{len(meta)}")
    lines.append(f"- hold: median={meta['rmse_hold'].median():.3f} mean={meta['rmse_hold'].mean():.3f}")
    lines.append("")
    lines.append("## Surface shape RMSE")
    for s in surfaces:
        se = np.concatenate(pooled_surface_errs[s]) if pooled_surface_errs[s] else np.array([])
        lines.append(f"- {s}: pooled={rmse(se):.3f} per-well median={meta[f'rmse_surface_{s}'].median():.3f}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        **asdict(cfg),
        "n_wells": int(len(meta)),
        "hold_median": float(meta["rmse_hold"].median()) if not meta.empty else float("nan"),
        "hold_mean": float(meta["rmse_hold"].mean()) if not meta.empty else float("nan"),
    }
    for n in names:
        col = f"rmse_tvt_{n}" if n in surfaces else "rmse_tvt_surface_median_ens"
        summary[f"{n}_global_rmse"] = rmse(pooled[n])
        summary[f"{n}_median_rmse"] = float(meta[col].median()) if not meta.empty else float("nan")
        summary[f"{n}_mean_rmse"] = float(meta[col].mean()) if not meta.empty else float("nan")
        summary[f"{n}_wins_vs_hold"] = int((meta[col] < meta["rmse_hold"]).sum()) if not meta.empty else 0
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[surface-tin] wrote {out_dir}", flush=True)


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
