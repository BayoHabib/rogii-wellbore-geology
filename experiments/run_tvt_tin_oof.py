#!/usr/bin/env python3
"""Fold-safe OOF TIN baseline for direct TVT(X,Y)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import Delaunay


DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/tvt_tin_oof_codex"
    folds: int = 5
    row_stride: int = 16
    max_points_per_fold: int = 80000
    xy_round_ft: float = 1.0
    seed: int = 0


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


def collect_train_points(paths: list[Path], cfg: Config) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for i, p in enumerate(paths, 1):
        h = pd.read_csv(p, usecols=["X", "Y", "TVT"])
        h = h.iloc[:: max(1, int(cfg.row_stride))].copy()
        ok = np.isfinite(h["X"]) & np.isfinite(h["Y"]) & np.isfinite(h["TVT"])
        rows.append(h.loc[ok, ["X", "Y", "TVT"]])
        if i % 200 == 0:
            print(f"[tvt-tin] loaded {i}/{len(paths)} files rows={sum(len(r) for r in rows)}", flush=True)
    pts = pd.concat(rows, ignore_index=True)
    q = max(float(cfg.xy_round_ft), 1e-9)
    pts["xq"] = np.round(pts["X"].to_numpy(float) / q) * q
    pts["yq"] = np.round(pts["Y"].to_numpy(float) / q) * q
    pts = pts.groupby(["xq", "yq"], as_index=False).agg({"X": "mean", "Y": "mean", "TVT": "mean"})
    if cfg.max_points_per_fold and len(pts) > int(cfg.max_points_per_fold):
        pts = pts.sample(n=int(cfg.max_points_per_fold), random_state=int(cfg.seed)).sort_index().reset_index(drop=True)
    return pts


def build_interpolators(pts: pd.DataFrame):
    xy = pts[["X", "Y"]].to_numpy(float)
    tvt = pts["TVT"].to_numpy(float)
    center = xy.mean(axis=0)
    scale = np.maximum(xy.std(axis=0), 1e-9)
    xy_s = (xy - center) / scale
    tri = Delaunay(xy_s)
    lin = LinearNDInterpolator(tri, tvt, fill_value=np.nan)
    nn = NearestNDInterpolator(xy_s, tvt)
    return lin, nn, center, scale, int(len(pts)), int(len(tri.simplices))


def interp_tvt(lin, nn, center: np.ndarray, scale: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    q = (np.c_[x, y] - center) / scale
    out = np.asarray(lin(q), dtype=float)
    miss = ~np.isfinite(out)
    if miss.any():
        out[miss] = np.asarray(nn(q[miss]), dtype=float)
    return out


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.folds, cfg.seed)
    rows: list[dict] = []
    all_dist: list[np.ndarray] = []
    all_err_direct: list[np.ndarray] = []
    all_err_re: list[np.ndarray] = []
    for fold in range(int(cfg.folds)):
        train_paths = [by_well[w] for w in wells if folds[w] != fold]
        val_wells = [w for w in wells if folds[w] == fold]
        pts = collect_train_points(train_paths, cfg)
        lin, nn, center, scale, n_vertices, n_faces = build_interpolators(pts)
        print(f"[tvt-tin] fold={fold} train_pts={n_vertices} faces={n_faces} val_wells={len(val_wells)}", flush=True)
        for w in val_wells:
            h = pd.read_csv(by_well[w]).sort_values("MD").reset_index(drop=True)
            required = {"MD", "X", "Y", "TVT", "TVT_input"}
            if not required.issubset(h.columns):
                continue
            x = h["X"].to_numpy(float)
            y = h["Y"].to_numpy(float)
            tvt = h["TVT"].to_numpy(float)
            tvt_input = h["TVT_input"].to_numpy(float)
            visible = np.isfinite(tvt_input)
            eval_mask = (~visible) & np.isfinite(tvt)
            if visible.sum() < 8 or eval_mask.sum() < 20:
                continue
            anchor_idx = int(np.flatnonzero(visible)[-1])
            pred = interp_tvt(lin, nn, center, scale, x, y)
            offset = float(np.nanmedian(tvt_input[visible] - pred[visible]))
            pred_re = pred + offset
            err = pred[eval_mask] - tvt[eval_mask]
            err_re = pred_re[eval_mask] - tvt[eval_mask]
            dist = h["MD"].to_numpy(float)[eval_mask] - float(h["MD"].iloc[anchor_idx])
            rows.append(
                {
                    "well": w,
                    "fold": fold,
                    "n_eval": int(eval_mask.sum()),
                    "rmse_hold": rmse(float(tvt_input[anchor_idx]) - tvt[eval_mask]),
                    "rmse_tvt_tin": rmse(err),
                    "rmse_tvt_tin_reanchored": rmse(err_re),
                    "offset": offset,
                }
            )
            all_dist.append(dist)
            all_err_direct.append(err)
            all_err_re.append(err_re)
    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    dist = np.concatenate(all_dist) if all_dist else np.array([])
    err = np.concatenate(all_err_direct) if all_err_direct else np.array([])
    err_re = np.concatenate(all_err_re) if all_err_re else np.array([])
    lines = [f"# TVT TIN OOF - {len(meta)} wells", "", "```", f"{'dist(ft)':14}{'n':>10}{'TVT_TIN':>14}{'TVT_TIN_reanch':>18}"]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if int(m.sum()):
            lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>10}{rmse(err[m]):>14.3f}{rmse(err_re[m]):>18.3f}")
    if len(dist):
        lines.append(f"{'GLOBAL':14}{len(dist):>10}{rmse(err):>14.3f}{rmse(err_re):>18.3f}")
    lines += ["```", ""]
    if not meta.empty:
        lines.append(f"per-well median TVT_TIN RMSE: {meta['rmse_tvt_tin'].median():.3f}")
        lines.append(f"per-well mean TVT_TIN RMSE: {meta['rmse_tvt_tin'].mean():.3f}")
        lines.append(f"per-well median TVT_TIN_reanchored RMSE: {meta['rmse_tvt_tin_reanchored'].median():.3f}")
        lines.append(f"per-well mean TVT_TIN_reanchored RMSE: {meta['rmse_tvt_tin_reanchored'].mean():.3f}")
        lines.append(f"per-well median hold RMSE: {meta['rmse_hold'].median():.3f}")
        lines.append(f"per-well mean hold RMSE: {meta['rmse_hold'].mean():.3f}")
        lines.append(f"TVT_TIN<hold: {int((meta['rmse_tvt_tin'] < meta['rmse_hold']).sum())}/{len(meta)}")
        lines.append(f"TVT_TIN_reanchored<hold: {int((meta['rmse_tvt_tin_reanchored'] < meta['rmse_hold']).sum())}/{len(meta)}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        **asdict(cfg),
        "n_wells": int(len(meta)),
        "global_rmse_tvt_tin": rmse(err),
        "global_rmse_tvt_tin_reanchored": rmse(err_re),
        "median_rmse_tvt_tin": float(meta["rmse_tvt_tin"].median()) if not meta.empty else float("nan"),
        "mean_rmse_tvt_tin": float(meta["rmse_tvt_tin"].mean()) if not meta.empty else float("nan"),
        "median_rmse_tvt_tin_reanchored": float(meta["rmse_tvt_tin_reanchored"].median()) if not meta.empty else float("nan"),
        "mean_rmse_tvt_tin_reanchored": float(meta["rmse_tvt_tin_reanchored"].mean()) if not meta.empty else float("nan"),
        "median_rmse_hold": float(meta["rmse_hold"].median()) if not meta.empty else float("nan"),
        "mean_rmse_hold": float(meta["rmse_hold"].mean()) if not meta.empty else float("nan"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[tvt-tin] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--folds", type=int, default=Config.folds)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--max-points-per-fold", type=int, default=Config.max_points_per_fold)
    p.add_argument("--xy-round-ft", type=float, default=Config.xy_round_ft)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
