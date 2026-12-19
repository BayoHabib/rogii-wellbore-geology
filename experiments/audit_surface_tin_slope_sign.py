#!/usr/bin/env python3
"""Audit whether OOF surface-TIN priors infer the sign of dTVT/dMD."""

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
from audit_surface_tin_dtvt_slope import gradient_by_md


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/surface_tin_slope_sign_audit_codex"
    surfaces: str = ",".join(SURFACES)
    folds: int = 5
    row_stride: int = 16
    max_points_per_fold: int = 80000
    xy_round_ft: float = 1.0
    slope_eps: float = 0.002
    seed: int = 0


def sign3(x: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(x > eps, 1, np.where(x < -eps, -1, 0)).astype(np.int8)


def binary_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float | int]:
    ok = np.isfinite(pred) & np.isfinite(true) & (true != 0) & (pred != 0)
    if ok.sum() == 0:
        return {"n": 0, "acc": float("nan"), "balanced_acc": float("nan"), "pos_acc": float("nan"), "neg_acc": float("nan")}
    p = pred[ok]
    t = true[ok]
    pos = t > 0
    neg = t < 0
    pos_acc = float(np.mean(p[pos] == t[pos])) if pos.any() else float("nan")
    neg_acc = float(np.mean(p[neg] == t[neg])) if neg.any() else float("nan")
    vals = [v for v in [pos_acc, neg_acc] if np.isfinite(v)]
    return {
        "n": int(ok.sum()),
        "acc": float(np.mean(p == t)),
        "balanced_acc": float(np.mean(vals)) if vals else float("nan"),
        "pos_acc": pos_acc,
        "neg_acc": neg_acc,
    }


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
    return out, center, scale


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    surfaces = parse_surfaces(cfg.surfaces)
    names = [*surfaces, "surface_median_ens", "anchor_tail_slope"]
    pred_signs = {n: [] for n in names}
    true_signs = {n: [] for n in names}
    well_rows = []

    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.folds, cfg.seed)

    for fold in range(int(cfg.folds)):
        train_paths = [by_well[w] for w in wells if folds[w] != fold]
        val_wells = [w for w in wells if folds[w] == fold]
        pts = collect_train_points(train_paths, surfaces, cfg)
        interps, center, scale = build_interpolators(pts, surfaces)
        print(f"[surface-sign] fold={fold} pts={len(pts)} val={len(val_wells)}", flush=True)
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
            true_s = sign3(gradient_by_md(tvt, md), cfg.slope_eps)[eval_mask]
            preds = []
            rec = {"well": w, "fold": fold, "n_eval": int(eval_mask.sum())}
            for s in surfaces:
                shat = interp_surface(interps[s], center, scale, x, y)
                offset = float(np.nanmedian((tvt_input[visible] + z[visible]) - shat[visible]))
                tvt_s = shat - z + offset
                ps = sign3(gradient_by_md(tvt_s, md), cfg.slope_eps)[eval_mask]
                m = binary_metrics(ps, true_s)
                rec[f"acc_{s}"] = m["acc"]
                rec[f"balanced_acc_{s}"] = m["balanced_acc"]
                pred_signs[s].append(ps)
                true_signs[s].append(true_s)
                preds.append(gradient_by_md(tvt_s, md))
            ens = np.nanmedian(np.vstack(preds), axis=0)
            ps = sign3(ens, cfg.slope_eps)[eval_mask]
            m = binary_metrics(ps, true_s)
            rec["acc_surface_median_ens"] = m["acc"]
            rec["balanced_acc_surface_median_ens"] = m["balanced_acc"]
            pred_signs["surface_median_ens"].append(ps)
            true_signs["surface_median_ens"].append(true_s)

            vis_idx = np.flatnonzero(visible)
            tail = vis_idx[-min(64, len(vis_idx)) :]
            tail_rate = float(np.polyfit(md[tail], tvt_input[tail], 1)[0]) if len(tail) >= 3 else 0.0
            ps = np.full(int(eval_mask.sum()), sign3(np.array([tail_rate]), cfg.slope_eps)[0], dtype=np.int8)
            m = binary_metrics(ps, true_s)
            rec["acc_anchor_tail_slope"] = m["acc"]
            rec["balanced_acc_anchor_tail_slope"] = m["balanced_acc"]
            pred_signs["anchor_tail_slope"].append(ps)
            true_signs["anchor_tail_slope"].append(true_s)
            well_rows.append(rec)

    rows = []
    for n in names:
        p = np.concatenate(pred_signs[n]) if pred_signs[n] else np.array([], dtype=np.int8)
        t = np.concatenate(true_signs[n]) if true_signs[n] else np.array([], dtype=np.int8)
        m = binary_metrics(p, t)
        rows.append(
            {
                "model": n,
                **m,
                "coverage_nonflat_true_pred": float(m["n"] / max(1, len(t))),
                "true_pos_frac": float(np.mean(t == 1)) if len(t) else float("nan"),
                "true_neg_frac": float(np.mean(t == -1)) if len(t) else float("nan"),
                "true_flat_frac": float(np.mean(t == 0)) if len(t) else float("nan"),
                "pred_flat_frac": float(np.mean(p == 0)) if len(p) else float("nan"),
            }
        )
    summary = pd.DataFrame(rows).sort_values("balanced_acc", ascending=False)
    summary.to_csv(out_dir / "slope_sign_summary.csv", index=False)
    pd.DataFrame(well_rows).to_csv(out_dir / "slope_sign_by_well.csv", index=False)
    lines = [f"# Surface TIN slope sign audit eps={cfg.slope_eps}", "", summary.round(4).to_string(index=False)]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[surface-sign] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--surfaces", default=Config.surfaces)
    p.add_argument("--folds", type=int, default=Config.folds)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--max-points-per-fold", type=int, default=Config.max_points_per_fold)
    p.add_argument("--xy-round-ft", type=float, default=Config.xy_round_ft)
    p.add_argument("--slope-eps", type=float, default=Config.slope_eps)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
