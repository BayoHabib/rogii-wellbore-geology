#!/usr/bin/env python3
"""Fold-safe OOF learner for the smooth surface A(X,Y) = TVT + Z.

The target surface A is not available at inference because it uses TVT, so this
script is an exploration of whether a smooth inter-well learner generalizes
better than a raw TIN for the same proxy.  For every validation well, the well's
own rows are excluded from training.  Prediction is converted back to TVT with:

    TVT_direct = A_hat(X,Y) - Z
    TVT_reanchored = A_hat(X,Y) - Z + median(TVT_input + Z - A_hat) visible
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/tvt_plus_z_surface_learner_oof_codex"
    folds: int = 5
    row_stride: int = 16
    max_points_per_fold: int = 80000
    n_components: int = 384
    gammas: str = "0.03,0.1,0.3"
    ridge_alpha: float = 10.0
    poly_degree: int = 2
    mode: str = "absolute"
    seed: int = 0


def parse_floats(text: str) -> list[float]:
    return [float(x) for x in str(text).split(",") if str(x).strip()]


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


def load_train_points(paths: list[Path], cfg: Config) -> pd.DataFrame:
    rows = []
    for i, p in enumerate(paths, 1):
        try:
            h = pd.read_csv(p, usecols=lambda c: c in {"X", "Y", "Z", "TVT", "TVT_input"})
        except Exception:
            continue
        if not {"X", "Y", "Z", "TVT"}.issubset(h.columns):
            continue
        if cfg.mode == "anchor_relative":
            if "TVT_input" not in h.columns:
                continue
            vis = np.isfinite(h["TVT_input"].to_numpy(float))
            if vis.sum() < 8:
                continue
            anchor_idx = int(np.flatnonzero(vis)[-1])
            x0 = float(h["X"].iloc[anchor_idx])
            y0 = float(h["Y"].iloc[anchor_idx])
            a0 = float(h["TVT_input"].iloc[anchor_idx] + h["Z"].iloc[anchor_idx])
        h = h.iloc[:: max(1, int(cfg.row_stride))].copy()
        h["A"] = h["TVT"].to_numpy(float) + h["Z"].to_numpy(float)
        if cfg.mode == "anchor_relative":
            h["U"] = h["X"].to_numpy(float) - x0
            h["V"] = h["Y"].to_numpy(float) - y0
            h["target"] = h["A"].to_numpy(float) - a0
            cols = ["U", "V", "target"]
            ok = np.isfinite(h["U"]) & np.isfinite(h["V"]) & np.isfinite(h["target"])
        else:
            h["U"] = h["X"].to_numpy(float)
            h["V"] = h["Y"].to_numpy(float)
            h["target"] = h["A"].to_numpy(float)
            cols = ["U", "V", "target"]
            ok = np.isfinite(h["U"]) & np.isfinite(h["V"]) & np.isfinite(h["target"])
        rows.append(h.loc[ok, cols])
        if i % 200 == 0:
            print(f"[A-learner] loaded {i}/{len(paths)} train files rows={sum(len(r) for r in rows)}", flush=True)
    if not rows:
        raise RuntimeError("no train points found")
    pts = pd.concat(rows, ignore_index=True)
    if cfg.max_points_per_fold and len(pts) > int(cfg.max_points_per_fold):
        pts = pts.sample(n=int(cfg.max_points_per_fold), random_state=int(cfg.seed)).reset_index(drop=True)
    return pts


def make_model(cfg: Config, gamma: float, fold: int):
    # StandardScaler before Nystroem means gamma is expressed in normalized XY units.
    return make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree=int(cfg.poly_degree), include_bias=False),
        Nystroem(kernel="rbf", gamma=float(gamma), n_components=int(cfg.n_components), random_state=int(cfg.seed) + fold),
        Ridge(alpha=float(cfg.ridge_alpha), fit_intercept=True),
    )


def fit_models(train_pts: pd.DataFrame, cfg: Config, fold: int) -> dict[str, object]:
    x_train = train_pts[["U", "V"]].to_numpy(float)
    y_train = train_pts["target"].to_numpy(float)
    out = {}
    for gamma in parse_floats(cfg.gammas):
        name = f"rbf_g{gamma:g}"
        model = make_model(cfg, gamma, fold)
        model.fit(x_train, y_train)
        out[name] = model
    return out


def predict_models(models: dict[str, object], query_xy: np.ndarray) -> dict[str, np.ndarray]:
    return {name: model.predict(query_xy).astype(float) for name, model in models.items()}


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.folds, cfg.seed)

    model_names = [f"rbf_g{g:g}" for g in parse_floats(cfg.gammas)]
    pooled_dist: list[np.ndarray] = []
    pooled_err: dict[str, list[np.ndarray]] = {f"{n}_direct": [] for n in model_names}
    pooled_err.update({f"{n}_reanchored": [] for n in model_names})
    pooled_hold: list[np.ndarray] = []
    rows = []
    fold_rows = []

    for fold in range(int(cfg.folds)):
        train_paths = [by_well[w] for w in wells if folds[w] != fold]
        val_wells = [w for w in wells if folds[w] == fold]
        pts = load_train_points(train_paths, cfg)
        print(f"[A-learner] fold={fold} train_pts={len(pts)} val_wells={len(val_wells)}", flush=True)
        models = fit_models(pts, cfg, fold)
        fold_eval = 0
        for w in val_wells:
            h = pd.read_csv(by_well[w]).sort_values("MD").reset_index(drop=True)
            required = {"MD", "X", "Y", "Z", "TVT", "TVT_input"}
            if not required.issubset(h.columns):
                continue
            x = h["X"].to_numpy(float)
            y = h["Y"].to_numpy(float)
            z = h["Z"].to_numpy(float)
            tvt = h["TVT"].to_numpy(float)
            tvt_input = h["TVT_input"].to_numpy(float)
            visible = np.isfinite(tvt_input)
            eval_mask = (~visible) & np.isfinite(tvt) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
            if visible.sum() < 8 or eval_mask.sum() < 20:
                continue
            anchor_idx = int(np.flatnonzero(visible)[-1])
            dist = h["MD"].to_numpy(float)[eval_mask] - float(h["MD"].iloc[anchor_idx])
            if cfg.mode == "anchor_relative":
                x0 = float(x[anchor_idx])
                y0 = float(y[anchor_idx])
                a0 = float(tvt_input[anchor_idx] + z[anchor_idx])
                query_xy = np.c_[x - x0, y - y0]
            else:
                a0 = 0.0
                query_xy = np.c_[x, y]
            preds = predict_models(models, query_xy)
            hold = float(tvt_input[anchor_idx]) - tvt[eval_mask]
            rec: dict[str, float | int | str] = {
                "well": w,
                "fold": fold,
                "n_eval": int(eval_mask.sum()),
                "rmse_hold": rmse(hold),
            }
            for name, ahat in preds.items():
                ahat = ahat + a0
                direct = ahat - z
                offset = float(np.nanmedian((tvt_input[visible] + z[visible]) - ahat[visible]))
                reanch = direct + offset
                e_direct = direct[eval_mask] - tvt[eval_mask]
                e_reanch = reanch[eval_mask] - tvt[eval_mask]
                rec[f"offset_{name}"] = offset
                rec[f"rmse_{name}_direct"] = rmse(e_direct)
                rec[f"rmse_{name}_reanchored"] = rmse(e_reanch)
                pooled_err[f"{name}_direct"].append(e_direct)
                pooled_err[f"{name}_reanchored"].append(e_reanch)
            rows.append(rec)
            pooled_dist.append(dist)
            pooled_hold.append(hold)
            fold_eval += int(eval_mask.sum())
        fold_rows.append({"fold": fold, "train_pts": int(len(pts)), "n_eval": fold_eval})

    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out_dir / "fold_metrics.csv", index=False)
    dist = np.concatenate(pooled_dist) if pooled_dist else np.array([])
    hold_all = np.concatenate(pooled_hold) if pooled_hold else np.array([])
    names = list(pooled_err)
    pooled = {n: np.concatenate(pooled_err[n]) if pooled_err[n] else np.array([]) for n in names}

    lines = [
        f"# TVT+Z smooth surface learner OOF - {len(meta)} wells",
        "",
        "## TVT RMSE by distance",
        "",
        "```",
        f"{'dist(ft)':14}{'n':>10}{'hold':>14}" + "".join(f"{n:>24}" for n in names),
    ]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if int(m.sum()):
            lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>10}{rmse(hold_all[m]):>14.3f}" + "".join(f"{rmse(pooled[n][m]):>24.3f}" for n in names))
    if len(dist):
        lines.append(f"{'GLOBAL':14}{len(dist):>10}{rmse(hold_all):>14.3f}" + "".join(f"{rmse(pooled[n]):>24.3f}" for n in names))
    lines += ["```", "", "## Per-well"]
    lines.append(f"- hold: median={meta['rmse_hold'].median():.3f} mean={meta['rmse_hold'].mean():.3f}")
    for n in names:
        col = f"rmse_{n}"
        lines.append(f"- {n}: median={meta[col].median():.3f} mean={meta[col].mean():.3f} wins_vs_hold={int((meta[col] < meta['rmse_hold']).sum())}/{len(meta)}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = {
        **asdict(cfg),
        "n_wells": int(len(meta)),
        "hold_global": rmse(hold_all),
        "hold_median": float(meta["rmse_hold"].median()) if not meta.empty else float("nan"),
        "hold_mean": float(meta["rmse_hold"].mean()) if not meta.empty else float("nan"),
    }
    for n in names:
        col = f"rmse_{n}"
        summary[f"{n}_global"] = rmse(pooled[n])
        summary[f"{n}_median"] = float(meta[col].median()) if not meta.empty else float("nan")
        summary[f"{n}_mean"] = float(meta[col].mean()) if not meta.empty else float("nan")
        summary[f"{n}_wins_vs_hold"] = int((meta[col] < meta["rmse_hold"]).sum()) if not meta.empty else 0
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[A-learner] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--folds", type=int, default=Config.folds)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--max-points-per-fold", type=int, default=Config.max_points_per_fold)
    p.add_argument("--n-components", type=int, default=Config.n_components)
    p.add_argument("--gammas", default=Config.gammas)
    p.add_argument("--ridge-alpha", type=float, default=Config.ridge_alpha)
    p.add_argument("--poly-degree", type=int, default=Config.poly_degree)
    p.add_argument("--mode", choices=["absolute", "anchor_relative"], default=Config.mode)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
