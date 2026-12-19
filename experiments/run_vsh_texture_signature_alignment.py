"""Vsh texture-signature alignment between horizontal GR and typewell GR.

Hypothesis under test:

    texture(Vsh_h around MD_i) ~= texture(Vsh_typewell around TVT_i)

This script is deliberately diagnostic.  It does not train a model.  It builds
local Vsh signatures, compares horizontal windows to typewell windows, and
checks whether the true TVT is ranked highly by texture alone or by texture
plus a soft anchor prior.

The implementation includes a --self-test mode with synthetic checks for the
core numerical pieces.  Keep these tests passing before changing the feature
definition.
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


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/vsh_texture_signature_alignment"
    wells: str = "543198e8,0a57a29c,283269ac"
    max_eval_rows: int = 0
    texture_half_width_ft: float = 16.0
    texture_step_ft: float = 2.0
    typewell_ref_half_width_tvt: float = 80.0
    clean_q: float = 0.05
    shale_q: float = 0.95
    prior_mode: str = "anchor"  # anchor | surface
    prior_radius_ft: float = 160.0
    prior_sigma_ft: float = 40.0
    prior_weight: float = 0.15
    min_signature_finite_frac: float = 0.75
    plot_top: int = 12


def finite_interp(axis: np.ndarray, values: np.ndarray, target: np.ndarray | None = None) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    if target is None:
        target = axis
    target = np.asarray(target, dtype=float)
    out = np.full(len(target), np.nan, dtype=np.float32)
    m = np.isfinite(axis) & np.isfinite(values)
    if int(m.sum()) == 0:
        out[:] = 0.0
        return out
    if int(m.sum()) == 1:
        out[:] = float(values[m][0])
        return out
    order = np.argsort(axis[m])
    xp = axis[m][order]
    fp = values[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    out[:] = np.interp(target, xp, fp, left=fp[0], right=fp[-1])
    return out.astype(np.float32)


def robust_location_scale(x: np.ndarray, eps: float = 1e-6) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0, 1.0
    med = float(np.nanmedian(x))
    q25, q75 = np.nanpercentile(x, [25, 75])
    scale = float((q75 - q25) / 1.349)
    if not np.isfinite(scale) or scale < eps:
        scale = float(np.nanstd(x))
    if not np.isfinite(scale) or scale < eps:
        scale = 1.0
    return med, scale


def signed_log1p_array(x: np.ndarray, scale: float) -> np.ndarray:
    scale = max(float(scale), 1e-6)
    return np.sign(x) * np.log1p(np.abs(x) / scale)


def find_anchor(tvt_input: np.ndarray, tvt: np.ndarray) -> tuple[int | None, float | None, int | None]:
    tvt_input = np.asarray(tvt_input, dtype=float)
    tvt = np.asarray(tvt, dtype=float)
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(tvt)
    eval_pos = np.flatnonzero(eval_mask)
    if len(eval_pos) == 0:
        known = np.flatnonzero(np.isfinite(tvt_input))
        if len(known) == 0:
            return None, None, None
        idx = int(known[-1])
        return idx, float(tvt_input[idx]), min(idx + 1, len(tvt_input) - 1)
    first_eval = int(eval_pos[0])
    known_before = np.flatnonzero((np.arange(len(tvt_input)) < first_eval) & np.isfinite(tvt_input))
    if len(known_before) == 0:
        return None, None, first_eval
    idx = int(known_before[-1])
    return idx, float(tvt_input[idx]), first_eval


def calibrate_vsh(typewell: pd.DataFrame, anchor_tvt: float, cfg: CFG) -> dict[str, float]:
    tvt = typewell["TVT"].to_numpy(float)
    gr = typewell["GR"].to_numpy(float)
    mask = (
        np.isfinite(tvt)
        & np.isfinite(gr)
        & (tvt >= float(anchor_tvt) - float(cfg.typewell_ref_half_width_tvt))
        & (tvt <= float(anchor_tvt) + float(cfg.typewell_ref_half_width_tvt))
    )
    if int(mask.sum()) < 20:
        mask = np.isfinite(tvt) & np.isfinite(gr)
    vals = gr[mask]
    clean = float(np.nanquantile(vals, float(cfg.clean_q)))
    shale = float(np.nanquantile(vals, float(cfg.shale_q)))
    if not np.isfinite(clean) or not np.isfinite(shale) or shale <= clean + 1e-6:
        clean = float(np.nanmin(vals))
        shale = float(np.nanmax(vals))
    if shale <= clean + 1e-6:
        shale = clean + 1.0
    return {
        "gr_clean": clean,
        "gr_shale": shale,
        "gr_span": float(shale - clean),
        "ref_n": int(mask.sum()),
    }


def gr_to_vsh_unclipped(gr: np.ndarray, calib: dict[str, float]) -> np.ndarray:
    gr = np.asarray(gr, dtype=float)
    return ((gr - float(calib["gr_clean"])) / max(float(calib["gr_span"]), 1e-6)).astype(np.float32)


def surface_prior(df: pd.DataFrame, fallback_anchor: float) -> np.ndarray:
    if "ANCC" not in df.columns or "Z" not in df.columns:
        return np.full(len(df), float(fallback_anchor), dtype=np.float32)
    tvt_input = df["TVT_input"].to_numpy(float)
    z = df["Z"].to_numpy(float)
    ancc = df["ANCC"].to_numpy(float)
    known = np.isfinite(tvt_input) & np.isfinite(z) & np.isfinite(ancc)
    if int(known.sum()) < 5:
        return np.full(len(df), float(fallback_anchor), dtype=np.float32)
    cwell = float(np.nanmedian(tvt_input[known] + z[known] - ancc[known]))
    return (ancc + cwell - z).astype(np.float32)


def make_offsets(cfg: CFG) -> np.ndarray:
    step = max(float(cfg.texture_step_ft), 1e-6)
    hw = float(cfg.texture_half_width_ft)
    return np.arange(-hw, hw + 0.5 * step, step, dtype=np.float32)


def build_texture_signatures(
    axis: np.ndarray,
    vsh: np.ndarray,
    centers: np.ndarray,
    offsets: np.ndarray,
    min_finite_frac: float,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build local signatures at centers.

    Feature groups:
    - local absolute Vsh samples, stabilized with signed log;
    - local centered texture samples, stabilized with signed log;
    - first-difference texture samples;
    - local envelope values p05/p50/p95/width.
    """

    axis = np.asarray(axis, dtype=float)
    vsh = np.asarray(vsh, dtype=float)
    centers = np.asarray(centers, dtype=float)
    offsets = np.asarray(offsets, dtype=float)
    _, global_scale = robust_location_scale(vsh)

    rows: list[np.ndarray] = []
    valid_rows: list[bool] = []
    for c in centers:
        target = c + offsets
        local = finite_interp(axis, vsh, target).astype(float)
        finite = np.isfinite(local)
        valid = bool(finite.mean() >= float(min_finite_frac)) if len(finite) else False
        if not valid:
            rows.append(np.full(3 * len(offsets) - 1 + 4, np.nan, dtype=np.float32))
            valid_rows.append(False)
            continue
        med = float(np.nanmedian(local))
        level = signed_log1p_array(local, global_scale)
        centered = local - med
        shape = signed_log1p_array(centered, global_scale)
        grad = np.diff(shape)
        p05, p50, p95 = np.nanpercentile(local, [5, 50, 95])
        env = np.asarray(
            [
                p05 / global_scale,
                p50 / global_scale,
                p95 / global_scale,
                (p95 - p05) / global_scale,
            ],
            dtype=float,
        )
        rows.append(np.r_[level, shape, grad, env].astype(np.float32))
        valid_rows.append(True)

    names = [f"level_{i}" for i in range(len(offsets))]
    names += [f"shape_{i}" for i in range(len(offsets))]
    names += [f"dshape_{i}" for i in range(len(offsets) - 1)]
    names += ["env_p05", "env_p50", "env_p95", "env_width"]
    return np.vstack(rows).astype(np.float32), np.asarray(valid_rows, dtype=bool), names


def normalize_signature_spaces(h_sig: np.ndarray, t_sig: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    both = np.vstack([h_sig, t_sig]).astype(float)
    med = np.nanmedian(both, axis=0)
    q25 = np.nanpercentile(both, 25, axis=0)
    q75 = np.nanpercentile(both, 75, axis=0)
    scale = (q75 - q25) / 1.349
    fallback = np.nanstd(both, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0)
    return ((h_sig - med) / scale).astype(np.float32), ((t_sig - med) / scale).astype(np.float32), med, scale


def pairwise_texture_cost(h_sig: np.ndarray, t_sig: np.ndarray) -> np.ndarray:
    h = np.asarray(h_sig, dtype=np.float32)
    t = np.asarray(t_sig, dtype=np.float32)
    cost = np.empty((h.shape[0], t.shape[0]), dtype=np.float32)
    for i in range(h.shape[0]):
        diff = t - h[i][None, :]
        absdiff = np.abs(diff)
        huber = np.where(absdiff < 1.0, 0.5 * diff * diff, absdiff - 0.5)
        cost[i] = np.nanmean(huber, axis=1).astype(np.float32)
    return cost


def soft_anchor_cost(candidate_tvt: np.ndarray, prior_tvt: np.ndarray, cfg: CFG) -> np.ndarray:
    dt = candidate_tvt[None, :] - prior_tvt[:, None]
    cost = (dt / max(float(cfg.prior_sigma_ft), 1e-6)) ** 2
    cost[np.abs(dt) > float(cfg.prior_radius_ft)] = np.inf
    return cost.astype(np.float32)


def rank_diagnostics(cost: np.ndarray, t_tvt: np.ndarray, true_tvt: np.ndarray) -> dict[str, float]:
    ranks = []
    top_errs = []
    expected_errs = []
    covered = []
    t_tvt = np.asarray(t_tvt, dtype=float)
    true_tvt = np.asarray(true_tvt, dtype=float)
    for i in range(cost.shape[0]):
        row = cost[i].astype(float)
        finite = np.isfinite(row) & np.isfinite(t_tvt) & np.isfinite(true_tvt[i])
        if not np.any(finite):
            covered.append(False)
            continue
        j_true = int(np.nanargmin(np.abs(t_tvt - true_tvt[i])))
        covered.append(bool(finite[j_true]))
        order = np.flatnonzero(finite)[np.argsort(row[finite])]
        rank_pos = np.flatnonzero(order == j_true)
        if len(rank_pos):
            ranks.append(int(rank_pos[0]) + 1)
        top = int(order[0])
        top_errs.append(float(abs(t_tvt[top] - true_tvt[i])))
        logits = -row[finite]
        logits = logits - np.nanmax(logits)
        w = np.exp(logits)
        w = w / max(float(np.sum(w)), 1e-12)
        expected = float(np.sum(w * t_tvt[finite]))
        expected_errs.append(abs(expected - true_tvt[i]))
    top_errs_arr = np.asarray(top_errs, dtype=float)
    expected_errs_arr = np.asarray(expected_errs, dtype=float)
    ranks_arr = np.asarray(ranks, dtype=float)
    out = {
        "covered_frac": float(np.mean(covered)) if covered else np.nan,
        "rank_median": float(np.nanmedian(ranks_arr)) if len(ranks_arr) else np.nan,
        "rank_p90": float(np.nanpercentile(ranks_arr, 90)) if len(ranks_arr) else np.nan,
        "top1_rmse": float(np.sqrt(np.nanmean(top_errs_arr**2))) if len(top_errs_arr) else np.nan,
        "top1_median_abs_err": float(np.nanmedian(top_errs_arr)) if len(top_errs_arr) else np.nan,
        "expected_rmse": float(np.sqrt(np.nanmean(expected_errs_arr**2))) if len(expected_errs_arr) else np.nan,
        "expected_median_abs_err": float(np.nanmedian(expected_errs_arr)) if len(expected_errs_arr) else np.nan,
    }
    for thr in (2.0, 4.0, 8.0, 16.0, 32.0):
        out[f"top1_recall_{thr:g}ft"] = float(np.nanmean(top_errs_arr <= thr)) if len(top_errs_arr) else np.nan
        out[f"expected_recall_{thr:g}ft"] = float(np.nanmean(expected_errs_arr <= thr)) if len(expected_errs_arr) else np.nan
    return out


def choose_wells(cfg: CFG) -> list[str]:
    if cfg.wells.strip().lower() != "auto":
        return [w.strip() for w in cfg.wells.split(",") if w.strip()]
    metrics = Path(cfg.audit_metrics)
    if not metrics.exists():
        return ["543198e8", "0a57a29c", "283269ac"]
    per = pd.read_csv(metrics).replace([np.inf, -np.inf], np.nan)
    per = per.dropna(subset=["anchor_rmse_eval", "abs_delta_p95"])
    close = str(per.sort_values(["anchor_rmse_eval", "abs_delta_p95"]).iloc[0]["well"])
    hard = str(per.sort_values("abs_delta_p95", ascending=False).iloc[0]["well"])
    out = []
    for w in [close, hard, "543198e8"]:
        if w not in out:
            out.append(w)
    return out


def run_one_well(well: str, cfg: CFG, out_dir: Path) -> tuple[pd.DataFrame, dict[str, Any], list[Path]]:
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
    if cfg.max_eval_rows and len(eval_idx) > int(cfg.max_eval_rows):
        pick = np.linspace(0, len(eval_idx) - 1, int(cfg.max_eval_rows)).round().astype(int)
        eval_idx = eval_idx[pick]
    if len(eval_idx) == 0:
        raise RuntimeError(f"{well}: no eval rows")

    t_valid = t[np.isfinite(t["TVT"].to_numpy(float)) & np.isfinite(t["GR"].to_numpy(float))].copy()
    t_valid = t_valid.sort_values("TVT").drop_duplicates("TVT")
    t_tvt = t_valid["TVT"].to_numpy(float)
    t_gr = t_valid["GR"].to_numpy(float)

    calib = calibrate_vsh(t_valid, float(anchor_tvt), cfg)
    h_vsh = gr_to_vsh_unclipped(gr_h, calib)
    t_vsh = gr_to_vsh_unclipped(t_gr, calib)
    offsets = make_offsets(cfg)
    h_sig, h_valid, feature_names = build_texture_signatures(
        md, h_vsh, md[eval_idx], offsets, float(cfg.min_signature_finite_frac)
    )
    t_sig, t_valid_sig, _ = build_texture_signatures(
        t_tvt, t_vsh, t_tvt, offsets, float(cfg.min_signature_finite_frac)
    )
    t_sig_use = t_sig[t_valid_sig]
    t_tvt_use = t_tvt[t_valid_sig]
    if not np.any(h_valid):
        raise RuntimeError(f"{well}: no valid horizontal signatures")
    h_sig_use = h_sig[h_valid]
    eval_idx_use = eval_idx[h_valid]
    true_tvt = tvt[eval_idx_use]
    h_norm, t_norm, _, _ = normalize_signature_spaces(h_sig_use, t_sig_use)
    texture_cost = pairwise_texture_cost(h_norm, t_norm)

    if cfg.prior_mode == "surface":
        prior_all = surface_prior(h, float(anchor_tvt))
    elif cfg.prior_mode == "anchor":
        prior_all = np.full(len(h), float(anchor_tvt), dtype=np.float32)
    else:
        raise ValueError(f"unknown prior_mode={cfg.prior_mode}")
    prior = prior_all[eval_idx_use].astype(float)
    prior_cost = soft_anchor_cost(t_tvt_use, prior, cfg)
    total_cost = texture_cost + np.float32(cfg.prior_weight) * prior_cost

    texture_diag = rank_diagnostics(texture_cost, t_tvt_use, true_tvt)
    total_diag = rank_diagnostics(total_cost, t_tvt_use, true_tvt)
    anchor_err = np.asarray(prior, dtype=float) - np.asarray(true_tvt, dtype=float)
    pred_rows = []
    for i, row_idx in enumerate(eval_idx_use):
        finite_texture = np.isfinite(texture_cost[i])
        finite_total = np.isfinite(total_cost[i])
        tex_top = int(np.flatnonzero(finite_texture)[np.argmin(texture_cost[i, finite_texture])])
        total_top = int(np.flatnonzero(finite_total)[np.argmin(total_cost[i, finite_total])])
        pred_rows.append(
            {
                "well": well,
                "row": int(row_idx),
                "MD": float(md[row_idx]),
                "TVT_true": float(tvt[row_idx]),
                "TVT_anchor": float(anchor_tvt),
                "TVT_prior": float(prior[i]),
                "TVT_texture_top1": float(t_tvt_use[tex_top]),
                "TVT_total_top1": float(t_tvt_use[total_top]),
                "texture_top1_abs_err": float(abs(t_tvt_use[tex_top] - tvt[row_idx])),
                "total_top1_abs_err": float(abs(t_tvt_use[total_top] - tvt[row_idx])),
            }
        )
    pred = pd.DataFrame(pred_rows)
    pred.to_csv(out_dir / f"{well}_texture_predictions.csv", index=False)

    figs = [
        plot_cost_heatmap(well, md[eval_idx_use], true_tvt, t_tvt_use, texture_cost, total_cost, out_dir),
        plot_prediction(well, pred, out_dir),
    ]
    meta = {
        "well": well,
        "n_eval": int(len(eval_idx)),
        "n_eval_valid_signature": int(len(eval_idx_use)),
        "n_typewell": int(len(t_tvt_use)),
        "anchor_idx": int(anchor_idx),
        "anchor_tvt": float(anchor_tvt),
        "feature_dim": int(h_sig.shape[1]),
        "n_feature_names": int(len(feature_names)),
        "prior_rmse": float(np.sqrt(np.nanmean(anchor_err**2))),
        "prior_median_abs_err": float(np.nanmedian(np.abs(anchor_err))),
        "prior_recall_8ft": float(np.nanmean(np.abs(anchor_err) <= 8.0)),
        **{f"texture_{k}": v for k, v in texture_diag.items()},
        **{f"total_{k}": v for k, v in total_diag.items()},
    }
    return pred, meta, figs


def plot_cost_heatmap(
    well: str,
    md: np.ndarray,
    true_tvt: np.ndarray,
    t_tvt: np.ndarray,
    texture_cost: np.ndarray,
    total_cost: np.ndarray,
    out_dir: Path,
) -> Path:
    n = min(len(md), 350)
    idx = np.linspace(0, len(md) - 1, n).round().astype(int) if len(md) > n else np.arange(len(md))
    fig, axes = plt.subplots(1, 2, figsize=(17, 6), sharey=True)
    for ax, cost, title in zip(axes, [texture_cost, total_cost], ["texture only", "texture + soft prior"]):
        sub = cost[idx].astype(float)
        finite = np.isfinite(sub)
        vmax = float(np.nanpercentile(sub[finite], 95)) if finite.any() else 1.0
        ax.imshow(
            sub.T,
            aspect="auto",
            origin="lower",
            extent=[float(md[idx][0]), float(md[idx][-1]), float(t_tvt[0]), float(t_tvt[-1])],
            cmap="viridis_r",
            vmin=0.0,
            vmax=vmax,
        )
        ax.plot(md[idx], true_tvt[idx], color="white", lw=1.1, label="true")
        ax.set_title(title)
        ax.set_xlabel("MD")
        ax.legend(loc="upper right")
    axes[0].set_ylabel("typewell TVT candidate")
    fig.suptitle(f"{well}: Vsh texture-signature cost")
    fig.tight_layout()
    path = out_dir / f"{well}_texture_cost_heatmap.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_prediction(well: str, pred: pd.DataFrame, out_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
    axes[0].plot(pred["MD"], pred["TVT_true"], color="black", lw=1.1, label="true")
    axes[0].plot(pred["MD"], pred["TVT_anchor"], color="tab:green", lw=0.9, label="anchor")
    axes[0].plot(pred["MD"], pred["TVT_texture_top1"], color="tab:blue", lw=0.8, alpha=0.8, label="texture top1")
    axes[0].plot(pred["MD"], pred["TVT_total_top1"], color="tab:orange", lw=0.8, alpha=0.8, label="texture+prior top1")
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best")
    axes[1].plot(pred["MD"], pred["texture_top1_abs_err"], color="tab:blue", lw=0.8, label="texture abs err")
    axes[1].plot(pred["MD"], pred["total_top1_abs_err"], color="tab:orange", lw=0.8, label="texture+prior abs err")
    axes[1].set_ylabel("abs error ft")
    axes[1].set_xlabel("MD")
    axes[1].legend(loc="best")
    fig.suptitle(f"{well}: Vsh texture alignment decoded by top-1")
    fig.tight_layout()
    path = out_dir / f"{well}_texture_prediction.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def self_test() -> None:
    axis = np.arange(0.0, 101.0)
    y = np.sin(axis / 7.0)
    target = np.array([0.0, 10.5, 100.0])
    interp = finite_interp(axis, y, target)
    assert np.isfinite(interp).all(), "finite_interp returned NaN on valid synthetic input"
    assert abs(float(interp[0]) - float(y[0])) < 1e-6, "finite_interp left endpoint mismatch"

    cfg = CFG(texture_half_width_ft=8.0, texture_step_ft=2.0, min_signature_finite_frac=0.75)
    offsets = make_offsets(cfg)
    centers = np.arange(10.0, 91.0, 5.0)
    sig1, ok1, names = build_texture_signatures(axis, y, centers, offsets, cfg.min_signature_finite_frac)
    sig2, ok2, _ = build_texture_signatures(axis, y, centers, offsets, cfg.min_signature_finite_frac)
    assert ok1.all() and ok2.all(), "synthetic signatures should all be valid"
    assert sig1.shape[1] == len(names), "feature-name count mismatch"
    h, t, _, _ = normalize_signature_spaces(sig1, sig2)
    cost = pairwise_texture_cost(h, t)
    top = np.argmin(cost, axis=1)
    assert np.mean(top == np.arange(len(centers))) > 0.90, "identity texture matching failed"

    shifted = np.sin((axis - 6.0) / 7.0)
    sig_shift, ok_shift, _ = build_texture_signatures(axis, shifted, centers, offsets, cfg.min_signature_finite_frac)
    h2, t2, _, _ = normalize_signature_spaces(sig_shift[ok_shift], sig1[ok1])
    cost2 = pairwise_texture_cost(h2, t2)
    matched_centers = centers[np.argmin(cost2, axis=1)]
    median_shift = float(np.nanmedian(matched_centers - centers[ok_shift]))
    assert -12.0 < median_shift < 0.0, f"shifted texture match has unexpected shift {median_shift}"

    rng = np.random.default_rng(42)
    noisy = y + 0.1 * rng.normal(size=len(y))
    sig_noisy, ok_noisy, _ = build_texture_signatures(axis, noisy, centers, offsets, cfg.min_signature_finite_frac)
    h3, t3, _, _ = normalize_signature_spaces(sig_noisy[ok_noisy], sig1[ok1])
    cost3 = pairwise_texture_cost(h3, t3)
    assert np.isfinite(cost3).all(), "noisy synthetic costs must remain finite"
    print("[self-test] passed finite_interp, signatures, identity matching, shifted matching, noisy cost")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--max-eval-rows", type=int, default=CFG.max_eval_rows)
    parser.add_argument("--texture-half-width-ft", type=float, default=CFG.texture_half_width_ft)
    parser.add_argument("--texture-step-ft", type=float, default=CFG.texture_step_ft)
    parser.add_argument("--typewell-ref-half-width-tvt", type=float, default=CFG.typewell_ref_half_width_tvt)
    parser.add_argument("--prior-mode", choices=["anchor", "surface"], default=CFG.prior_mode)
    parser.add_argument("--prior-radius-ft", type=float, default=CFG.prior_radius_ft)
    parser.add_argument("--prior-sigma-ft", type=float, default=CFG.prior_sigma_ft)
    parser.add_argument("--prior-weight", type=float, default=CFG.prior_weight)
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
        max_eval_rows=args.max_eval_rows,
        texture_half_width_ft=args.texture_half_width_ft,
        texture_step_ft=args.texture_step_ft,
        typewell_ref_half_width_tvt=args.typewell_ref_half_width_tvt,
        prior_mode=args.prior_mode,
        prior_radius_ft=args.prior_radius_ft,
        prior_sigma_ft=args.prior_sigma_ft,
        prior_weight=args.prior_weight,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    rows = []
    pred_frames = []
    figures: list[Path] = []
    for well in choose_wells(cfg):
        print(f"[vsh-texture] {well}")
        pred, meta, figs = run_one_well(well, cfg, out_dir)
        print(
            pd.DataFrame([meta])[
                [
                    "well",
                    "n_eval_valid_signature",
                    "n_typewell",
                    "texture_top1_median_abs_err",
                    "texture_top1_recall_8ft",
                    "prior_median_abs_err",
                    "prior_recall_8ft",
                    "total_top1_median_abs_err",
                    "total_top1_recall_8ft",
                ]
            ].to_string(index=False)
        )
        rows.append(meta)
        pred_frames.append(pred)
        figures.extend(figs)
    summary = pd.DataFrame(rows)
    all_pred = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    summary.to_csv(out_dir / "vsh_texture_alignment_summary.csv", index=False)
    all_pred.to_csv(out_dir / "vsh_texture_alignment_predictions.csv", index=False)
    report = [
        "# Vsh Texture-Signature Alignment",
        "",
        "Hypothesis: local texture(Vsh_h around MD_i) matches texture(Vsh_typewell around TVT_i).",
        "",
        "```csv",
        summary.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report.extend(f"- `{p.as_posix()}`" for p in figures)
    (out_dir / "vsh_texture_alignment_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[vsh-texture] wrote {out_dir}")


if __name__ == "__main__":
    main()
