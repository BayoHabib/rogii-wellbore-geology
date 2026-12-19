"""OOF delta model from Vsh horizontal/typewell texture differences.

This is the next step after `run_vsh_texture_signature_alignment.py`.

The failed formulation was:

    pick TVT directly by global texture top-1 in the typewell

This script uses texture as a *local correction signal* instead:

    delta_i = TVT_i - prior_i
    delta_i = f(texture_h(MD_i), texture_ty(prior_i), local candidate scores)

The anchor/surface prior is allowed to stay dominant when the texture is
ambiguous.  We evaluate by GroupKFold over wells and compare OOF predictions to
the prior baseline.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline

from run_vsh_texture_signature_alignment import (
    CFG as TextureCFG,
    build_texture_signatures,
    calibrate_vsh,
    choose_wells,
    finite_interp,
    find_anchor,
    gr_to_vsh_unclipped,
    make_offsets,
    normalize_signature_spaces,
    pairwise_texture_cost,
    surface_prior,
)


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/vsh_texture_delta_oof"
    wells: str = "auto"
    n_folds: int = 5
    max_wells: int = 0
    max_eval_rows_per_well: int = 0
    prior_mode: str = "anchor"  # anchor | surface
    texture_half_width_ft: float = 16.0
    texture_step_ft: float = 2.0
    typewell_ref_half_width_tvt: float = 80.0
    candidate_radius_ft: float = 80.0
    candidate_step_ft: float = 4.0
    model: str = "spline"  # spline | ridge
    ridge_l2: float = 20.0
    spline_smooth_factor: float = 0.60
    spline_min_unique: int = 8
    spline_feature: str = "texture_soft_offset"
    learn_fold_shrink: bool = True
    clip_delta_ft: float = 120.0
    seed: int = 42
    plot_top: int = 12


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    err = np.asarray(y, dtype=float) - np.asarray(p, dtype=float)
    m = np.isfinite(err)
    return float(np.sqrt(np.mean(err[m] ** 2))) if int(m.sum()) else np.nan


def mae(y: np.ndarray, p: np.ndarray) -> float:
    err = np.abs(np.asarray(y, dtype=float) - np.asarray(p, dtype=float))
    m = np.isfinite(err)
    return float(np.mean(err[m])) if int(m.sum()) else np.nan


def robust_standardize_fit(x: np.ndarray) -> dict[str, np.ndarray]:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x, axis=0)
    q25 = np.nanpercentile(x, 25, axis=0)
    q75 = np.nanpercentile(x, 75, axis=0)
    scale = (q75 - q25) / 1.349
    fallback = np.nanstd(x, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0)
    med = np.where(np.isfinite(med), med, 0.0)
    return {"median": med.astype(np.float32), "scale": scale.astype(np.float32)}


def robust_standardize_apply(x: np.ndarray, fit: dict[str, np.ndarray]) -> np.ndarray:
    out = (np.asarray(x, dtype=float) - fit["median"][None, :]) / fit["scale"][None, :]
    out[~np.isfinite(out)] = 0.0
    return out.astype(np.float32)


def ridge_fit(x: np.ndarray, y: np.ndarray, l2: float) -> dict[str, Any]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    fit = robust_standardize_fit(x)
    xs = robust_standardize_apply(x, fit).astype(float)
    design = np.c_[np.ones(len(xs)), xs]
    reg = np.eye(design.shape[1]) * float(l2)
    reg[0, 0] = 0.0
    beta = np.linalg.solve(design.T @ design + reg, design.T @ y)
    fit["beta"] = beta.astype(np.float32)
    return fit


def ridge_predict(x: np.ndarray, fit: dict[str, Any]) -> np.ndarray:
    xs = robust_standardize_apply(x, fit).astype(float)
    design = np.c_[np.ones(len(xs)), xs]
    return (design @ fit["beta"]).astype(np.float32)


def aggregate_xy_for_spline(x: np.ndarray, y: np.ndarray, decimals: int = 3) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x = x[m]
    y = y[m]
    if len(x) == 0:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    xr = np.round(x, int(decimals))
    rows = []
    for val in np.unique(xr):
        yy = y[xr == val]
        rows.append((float(val), float(np.nanmedian(yy))))
    rows = sorted(rows, key=lambda z: z[0])
    return np.asarray([r[0] for r in rows], dtype=float), np.asarray([r[1] for r in rows], dtype=float)


def spline_fit(x: np.ndarray, y: np.ndarray, smooth_factor: float, min_unique: int) -> dict[str, Any]:
    """Fit a 1D cubic calibration spline delta ~ texture offset.

    The texture offset is a noisy non-linear proxy.  We aggregate duplicate /
    near-duplicate x values by median before fitting, then use a smoothing
    factor proportional to the target variance.
    """

    xx, yy = aggregate_xy_for_spline(x, y)
    if len(xx) < int(min_unique):
        med = float(np.nanmedian(y)) if np.isfinite(y).any() else 0.0
        return {"kind": "constant", "value": med}
    k = min(3, len(xx) - 1)
    variance = float(np.nanvar(yy))
    s = max(0.0, float(smooth_factor)) * len(xx) * variance
    spl = UnivariateSpline(xx, yy, k=k, s=s)
    return {
        "kind": "spline",
        "spline": spl,
        "x_min": float(xx[0]),
        "x_max": float(xx[-1]),
        "n_unique": int(len(xx)),
        "smooth_s": float(s),
    }


def spline_predict(x: np.ndarray, fit: dict[str, Any]) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if fit.get("kind") == "constant":
        return np.full(len(x), float(fit["value"]), dtype=np.float32)
    xx = np.clip(x, float(fit["x_min"]), float(fit["x_max"]))
    return np.asarray(fit["spline"](xx), dtype=np.float32)


def make_candidate_offsets(cfg: CFG) -> np.ndarray:
    step = max(float(cfg.candidate_step_ft), 1e-6)
    return np.arange(-float(cfg.candidate_radius_ft), float(cfg.candidate_radius_ft) + 0.5 * step, step, dtype=np.float32)


def texture_cfg_from_delta_cfg(cfg: CFG) -> TextureCFG:
    return TextureCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=cfg.wells,
        max_eval_rows=cfg.max_eval_rows_per_well,
        texture_half_width_ft=cfg.texture_half_width_ft,
        texture_step_ft=cfg.texture_step_ft,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
        prior_mode=cfg.prior_mode,
    )


def local_cost_features(h_norm: np.ndarray, t_norm_candidates: np.ndarray, candidate_offsets: np.ndarray) -> np.ndarray:
    n, k, d = t_norm_candidates.shape
    feats = np.zeros((n, 9), dtype=np.float32)
    for i in range(n):
        diff = t_norm_candidates[i] - h_norm[i][None, :]
        absdiff = np.abs(diff)
        huber = np.where(absdiff < 1.0, 0.5 * diff * diff, absdiff - 0.5)
        cost = np.nanmean(huber, axis=1)
        finite = np.isfinite(cost)
        if not np.any(finite):
            feats[i, :] = np.nan
            continue
        j = int(np.flatnonzero(finite)[np.argmin(cost[finite])])
        logits = -cost[finite]
        logits = logits - np.nanmax(logits)
        w = np.exp(logits)
        w = w / max(float(w.sum()), 1e-12)
        off_f = candidate_offsets[finite]
        feats[i] = np.asarray(
            [
                candidate_offsets[j],
                cost[j],
                float(np.sum(w * off_f)),
                float(np.sqrt(np.sum(w * (off_f - np.sum(w * off_f)) ** 2))),
                float(np.nanpercentile(cost[finite], 10)),
                float(np.nanpercentile(cost[finite], 50)),
                float(np.nanpercentile(cost[finite], 90)),
                float(cost[np.argmin(np.abs(candidate_offsets))]) if np.any(np.abs(candidate_offsets) < 1e-6) else np.nan,
                float(np.nanmean(cost[finite])),
            ],
            dtype=np.float32,
        )
    return feats


def build_well_table(well: str, cfg: CFG) -> pd.DataFrame:
    data_dir = Path(cfg.data_dir)
    h = pd.read_csv(data_dir / f"{well}__horizontal_well.csv")
    t = pd.read_csv(data_dir / f"{well}__typewell.csv")
    md = h["MD"].to_numpy(float)
    gr_h = finite_interp(md, h["GR"].to_numpy(float))
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    anchor_idx, anchor_tvt, _ = find_anchor(tvt_input, tvt)
    if anchor_idx is None or anchor_tvt is None:
        raise RuntimeError(f"{well}: no anchor")
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(tvt)
    eval_idx = np.flatnonzero(eval_mask & (np.arange(len(h)) > int(anchor_idx)))
    if cfg.max_eval_rows_per_well and len(eval_idx) > int(cfg.max_eval_rows_per_well):
        pick = np.linspace(0, len(eval_idx) - 1, int(cfg.max_eval_rows_per_well)).round().astype(int)
        eval_idx = eval_idx[pick]
    if len(eval_idx) == 0:
        raise RuntimeError(f"{well}: no eval rows")

    t_valid = t[np.isfinite(t["TVT"].to_numpy(float)) & np.isfinite(t["GR"].to_numpy(float))].copy()
    t_valid = t_valid.sort_values("TVT").drop_duplicates("TVT")
    t_tvt = t_valid["TVT"].to_numpy(float)
    t_gr = t_valid["GR"].to_numpy(float)
    tex_cfg = texture_cfg_from_delta_cfg(cfg)
    calib = calibrate_vsh(t_valid, float(anchor_tvt), tex_cfg)
    h_vsh = gr_to_vsh_unclipped(gr_h, calib)
    t_vsh = gr_to_vsh_unclipped(t_gr, calib)
    texture_offsets = make_offsets(tex_cfg)

    if cfg.prior_mode == "surface":
        prior_all = surface_prior(h, float(anchor_tvt))
    elif cfg.prior_mode == "anchor":
        prior_all = np.full(len(h), float(anchor_tvt), dtype=np.float32)
    else:
        raise ValueError(f"unknown prior_mode={cfg.prior_mode}")
    prior = prior_all[eval_idx].astype(float)

    h_sig, h_ok, _ = build_texture_signatures(md, h_vsh, md[eval_idx], texture_offsets, 0.75)
    prior_sig, prior_ok, _ = build_texture_signatures(t_tvt, t_vsh, prior, texture_offsets, 0.75)
    candidate_offsets = make_candidate_offsets(cfg)
    cand_centers = (prior[:, None] + candidate_offsets[None, :]).reshape(-1)
    cand_sig_flat, cand_ok_flat, _ = build_texture_signatures(t_tvt, t_vsh, cand_centers, texture_offsets, 0.75)
    cand_sig = cand_sig_flat.reshape(len(eval_idx), len(candidate_offsets), -1)
    cand_ok = cand_ok_flat.reshape(len(eval_idx), len(candidate_offsets))

    ok = h_ok & prior_ok & np.all(np.isfinite(h_sig), axis=1) & np.all(np.isfinite(prior_sig), axis=1)
    if not np.any(ok):
        raise RuntimeError(f"{well}: no valid texture rows")
    h_sig = h_sig[ok]
    prior_sig = prior_sig[ok]
    cand_sig = cand_sig[ok]
    cand_ok = cand_ok[ok]
    eval_idx = eval_idx[ok]
    prior = prior[ok]
    true = tvt[eval_idx]

    h_norm, prior_norm, _, _ = normalize_signature_spaces(h_sig, prior_sig)
    # Candidate normalization must use the same full local feature scale.
    all_for_norm = np.vstack([h_sig, prior_sig, cand_sig.reshape(-1, cand_sig.shape[-1])])
    norm_fit = robust_standardize_fit(all_for_norm)
    h_norm = robust_standardize_apply(h_sig, norm_fit)
    prior_norm = robust_standardize_apply(prior_sig, norm_fit)
    cand_norm = robust_standardize_apply(cand_sig.reshape(-1, cand_sig.shape[-1]), norm_fit).reshape(cand_sig.shape)
    cand_norm[~cand_ok] = np.nan

    diff = h_norm - prior_norm
    absdiff = np.abs(diff)
    h_summary = np.c_[
        np.nanmean(h_norm, axis=1),
        np.nanstd(h_norm, axis=1),
        np.nanpercentile(h_norm, 10, axis=1),
        np.nanpercentile(h_norm, 90, axis=1),
    ]
    diff_summary = np.c_[
        np.nanmean(diff, axis=1),
        np.nanstd(diff, axis=1),
        np.nanmean(absdiff, axis=1),
        np.nanpercentile(absdiff, 90, axis=1),
    ]
    cand_features = local_cost_features(h_norm, cand_norm, candidate_offsets)
    x = np.c_[diff, diff_summary, h_summary, cand_features].astype(np.float32)
    x[~np.isfinite(x)] = 0.0

    out = pd.DataFrame(
        {
            "well": well,
            "row": eval_idx.astype(int),
            "MD": md[eval_idx],
            "TVT_true": true,
            "TVT_prior": prior,
            "delta_true": true - prior,
            "anchor_tvt": float(anchor_tvt),
        }
    )
    for j in range(x.shape[1]):
        out[f"x{j:03d}"] = x[:, j]
    n_base = x.shape[1] - 9
    out["texture_top_offset"] = x[:, n_base + 0]
    out["texture_top_cost"] = x[:, n_base + 1]
    out["texture_soft_offset"] = x[:, n_base + 2]
    out["texture_offset_std"] = x[:, n_base + 3]
    out["texture_cost_p10"] = x[:, n_base + 4]
    out["texture_cost_p50"] = x[:, n_base + 5]
    out["texture_cost_p90"] = x[:, n_base + 6]
    out["texture_zero_offset_cost"] = x[:, n_base + 7]
    out["texture_cost_mean"] = x[:, n_base + 8]
    return out


def make_group_folds(wells: list[str], n_folds: int, seed: int) -> list[tuple[set[str], set[str]]]:
    rng = np.random.default_rng(int(seed))
    wells = list(wells)
    rng.shuffle(wells)
    n_folds = max(2, min(int(n_folds), len(wells)))
    folds = []
    for f in range(n_folds):
        val = set(wells[f::n_folds])
        train = set(w for w in wells if w not in val)
        folds.append((train, val))
    return folds


def unique_in_order(values: list[str]) -> list[str]:
    out = []
    for v in values:
        if v not in out:
            out.append(v)
    return out


def optimal_nonnegative_shrink(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    m = np.isfinite(y) & np.isfinite(p)
    if int(m.sum()) < 3:
        return 0.0
    denom = float(np.sum(p[m] ** 2))
    if denom <= 1e-12:
        return 0.0
    alpha = float(np.sum(y[m] * p[m]) / denom)
    return float(np.clip(alpha, 0.0, 1.0))


def evaluate_predictions(df: pd.DataFrame) -> dict[str, float]:
    y = df["TVT_true"].to_numpy(float)
    prior = df["TVT_prior"].to_numpy(float)
    pred = df["TVT_pred"].to_numpy(float)
    out = {
        "line_rmse_prior": rmse(y, prior),
        "line_rmse_pred": rmse(y, pred),
        "line_mae_prior": mae(y, prior),
        "line_mae_pred": mae(y, pred),
        "gain_rmse": rmse(y, prior) - rmse(y, pred),
    }
    per = []
    for well, g in df.groupby("well"):
        per.append(
            {
                "well": well,
                "rmse_prior": rmse(g["TVT_true"], g["TVT_prior"]),
                "rmse_pred": rmse(g["TVT_true"], g["TVT_pred"]),
                "mae_prior": mae(g["TVT_true"], g["TVT_prior"]),
                "mae_pred": mae(g["TVT_true"], g["TVT_pred"]),
            }
        )
    per_df = pd.DataFrame(per)
    if len(per_df):
        out["mean_well_rmse_prior"] = float(per_df["rmse_prior"].mean())
        out["mean_well_rmse_pred"] = float(per_df["rmse_pred"].mean())
        out["frac_wells_beat_prior"] = float((per_df["rmse_pred"] < per_df["rmse_prior"]).mean())
    return out


def plot_oof_examples(oof: pd.DataFrame, out_dir: Path, plot_top: int) -> list[Path]:
    figures = []
    per = []
    for well, g in oof.groupby("well"):
        per.append((well, rmse(g["TVT_true"], g["TVT_prior"]), rmse(g["TVT_true"], g["TVT_pred"])))
    per = sorted(per, key=lambda x: x[1], reverse=True)[: int(plot_top)]
    for well, _, _ in per:
        g = oof[oof["well"].eq(well)].sort_values("MD")
        fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
        axes[0].plot(g["MD"], g["TVT_true"], color="black", lw=1.1, label="true")
        axes[0].plot(g["MD"], g["TVT_prior"], color="tab:green", lw=0.9, label="prior")
        axes[0].plot(g["MD"], g["TVT_pred"], color="tab:orange", lw=0.9, label="texture delta")
        axes[0].set_ylabel("TVT")
        axes[0].legend(loc="best")
        axes[1].plot(g["MD"], g["TVT_true"] - g["TVT_prior"], color="0.3", lw=0.9, label="true delta")
        axes[1].plot(g["MD"], g["delta_pred"], color="tab:orange", lw=0.9, label="pred delta")
        axes[1].axhline(0.0, color="0.7", lw=0.7)
        axes[1].set_ylabel("TVT-prior")
        axes[1].set_xlabel("MD")
        axes[1].legend(loc="best")
        fig.suptitle(f"{well}: Vsh texture delta OOF")
        fig.tight_layout()
        path = out_dir / f"{well}_vsh_texture_delta_oof.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        figures.append(path)
    return figures


def self_test() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 6))
    beta = np.array([2.0, -1.0, 0.5, 0.0, 1.5, -0.25])
    y = x @ beta + 0.1 * rng.normal(size=80)
    fit = ridge_fit(x[:60], y[:60], l2=1e-3)
    pred = ridge_predict(x[60:], fit)
    assert rmse(y[60:], pred) < 0.25, "ridge regression failed synthetic linear test"
    offsets = make_candidate_offsets(CFG(candidate_radius_ft=8.0, candidate_step_ft=4.0))
    assert np.allclose(offsets, np.array([-8.0, -4.0, 0.0, 4.0, 8.0], dtype=np.float32)), "candidate offsets wrong"
    h = rng.normal(size=(5, 4)).astype(np.float32)
    cand = np.repeat(h[:, None, :], len(offsets), axis=1)
    feats = local_cost_features(h, cand, offsets)
    assert np.allclose(feats[:, 0], -8.0), "tie-breaking for identical costs should be deterministic"
    assert np.isfinite(feats).all(), "local cost features contain NaN"
    sx = np.linspace(-3.0, 3.0, 80)
    sy = 2.0 * np.tanh(sx) + 0.1 * rng.normal(size=len(sx))
    sfit = spline_fit(sx[:60], sy[:60], smooth_factor=0.2, min_unique=8)
    sp = spline_predict(sx[60:], sfit)
    assert rmse(sy[60:], sp) < 0.5, "spline failed synthetic nonlinear calibration"
    print("[self-test] passed ridge, spline, candidate offsets, local cost features")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--n-folds", type=int, default=CFG.n_folds)
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--max-eval-rows-per-well", type=int, default=CFG.max_eval_rows_per_well)
    parser.add_argument("--prior-mode", choices=["anchor", "surface"], default=CFG.prior_mode)
    parser.add_argument("--texture-half-width-ft", type=float, default=CFG.texture_half_width_ft)
    parser.add_argument("--texture-step-ft", type=float, default=CFG.texture_step_ft)
    parser.add_argument("--candidate-radius-ft", type=float, default=CFG.candidate_radius_ft)
    parser.add_argument("--candidate-step-ft", type=float, default=CFG.candidate_step_ft)
    parser.add_argument("--model", choices=["spline", "ridge"], default=CFG.model)
    parser.add_argument("--ridge-l2", type=float, default=CFG.ridge_l2)
    parser.add_argument("--spline-smooth-factor", type=float, default=CFG.spline_smooth_factor)
    parser.add_argument("--spline-min-unique", type=int, default=CFG.spline_min_unique)
    parser.add_argument("--spline-feature", default=CFG.spline_feature)
    parser.add_argument("--no-learn-fold-shrink", action="store_true")
    parser.add_argument("--clip-delta-ft", type=float, default=CFG.clip_delta_ft)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        wells=args.wells,
        n_folds=args.n_folds,
        max_wells=args.max_wells,
        max_eval_rows_per_well=args.max_eval_rows_per_well,
        prior_mode=args.prior_mode,
        texture_half_width_ft=args.texture_half_width_ft,
        texture_step_ft=args.texture_step_ft,
        candidate_radius_ft=args.candidate_radius_ft,
        candidate_step_ft=args.candidate_step_ft,
        model=args.model,
        ridge_l2=args.ridge_l2,
        spline_smooth_factor=args.spline_smooth_factor,
        spline_min_unique=args.spline_min_unique,
        spline_feature=args.spline_feature,
        learn_fold_shrink=not args.no_learn_fold_shrink,
        clip_delta_ft=args.clip_delta_ft,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    wells = unique_in_order(choose_wells(texture_cfg_from_delta_cfg(cfg)))
    if cfg.max_wells:
        wells = wells[: int(cfg.max_wells)]
    tables = []
    for well in wells:
        print(f"[vsh-delta] build {well}")
        try:
            tables.append(build_well_table(well, cfg))
        except Exception as exc:
            print(f"[vsh-delta] skip {well}: {exc}")
    data = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    if data.empty:
        raise RuntimeError("no training rows")
    feature_cols = [c for c in data.columns if c.startswith("x")]
    folds = make_group_folds(sorted(data["well"].unique()), int(cfg.n_folds), int(cfg.seed))
    oof_frames = []
    fold_rows = []
    for fold, (train_wells, val_wells) in enumerate(folds):
        tr = data["well"].isin(train_wells)
        va = data["well"].isin(val_wells)
        x_train = data.loc[tr, feature_cols].to_numpy(np.float32)
        y_train = np.clip(data.loc[tr, "delta_true"].to_numpy(float), -float(cfg.clip_delta_ft), float(cfg.clip_delta_ft))
        if cfg.model == "ridge":
            fit = ridge_fit(x_train, y_train, float(cfg.ridge_l2))
            train_raw_delta = ridge_predict(x_train, fit)
            val_raw_delta = ridge_predict(data.loc[va, feature_cols].to_numpy(np.float32), fit)
            model_info = "ridge"
        elif cfg.model == "spline":
            if cfg.spline_feature not in data.columns:
                raise ValueError(f"unknown spline_feature={cfg.spline_feature}")
            fit = spline_fit(
                data.loc[tr, cfg.spline_feature].to_numpy(float),
                y_train,
                float(cfg.spline_smooth_factor),
                int(cfg.spline_min_unique),
            )
            train_raw_delta = spline_predict(data.loc[tr, cfg.spline_feature].to_numpy(float), fit)
            val_raw_delta = spline_predict(data.loc[va, cfg.spline_feature].to_numpy(float), fit)
            model_info = f"{fit.get('kind', 'spline')}:{cfg.spline_feature}"
        else:
            raise ValueError(f"unknown model={cfg.model}")
        shrink = optimal_nonnegative_shrink(y_train, train_raw_delta) if cfg.learn_fold_shrink else 1.0
        pred_delta = shrink * val_raw_delta
        pred_delta = np.clip(pred_delta, -float(cfg.clip_delta_ft), float(cfg.clip_delta_ft))
        part = data.loc[va].copy()
        part["fold"] = fold
        part["delta_pred"] = pred_delta
        part["TVT_pred"] = part["TVT_prior"].to_numpy(float) + pred_delta
        oof_frames.append(part)
        fold_metric = evaluate_predictions(part)
        fold_metric["fold"] = fold
        fold_metric["model"] = cfg.model
        fold_metric["model_info"] = model_info
        fold_metric["delta_shrink"] = float(shrink)
        fold_metric["n_train_wells"] = len(train_wells)
        fold_metric["n_val_wells"] = len(val_wells)
        fold_rows.append(fold_metric)
        print(
            f"[vsh-delta] fold={fold} prior={fold_metric['line_rmse_prior']:.3f} "
            f"pred={fold_metric['line_rmse_pred']:.3f} gain={fold_metric['gain_rmse']:.3f} shrink={shrink:.3f}"
        )
    oof = pd.concat(oof_frames, ignore_index=True)
    fold_metrics = pd.DataFrame(fold_rows)
    summary = evaluate_predictions(oof)
    oof.to_csv(out_dir / "oof_predictions.csv", index=False)
    fold_metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    pd.DataFrame([summary]).to_csv(out_dir / "summary.csv", index=False)
    figures = plot_oof_examples(oof, out_dir, int(cfg.plot_top))
    report = [
        "# Vsh Texture Delta OOF",
        "",
        "Target: delta = TVT - prior. Features: horizontal/typewell Vsh texture differences around the prior.",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Fold Metrics",
        "",
        "```csv",
        fold_metrics.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report.extend(f"- `{p.as_posix()}`" for p in figures)
    (out_dir / "vsh_texture_delta_oof_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[vsh-delta] summary prior={summary['line_rmse_prior']:.3f} pred={summary['line_rmse_pred']:.3f} gain={summary['gain_rmse']:.3f}")
    print(f"[vsh-delta] wrote {out_dir}")


if __name__ == "__main__":
    main()
