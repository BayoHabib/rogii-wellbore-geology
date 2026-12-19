#!/usr/bin/env python3
"""Correct raw GR similarity matrices with a trajectory-estimated nuisance bias.

Protocol
--------
1. Build a raw MD x TVT local GR patch similarity matrix.
2. Decode the raw best local match:

       TVT_raw_best(MD_i) = argmax_j C_raw(i, j)

3. On the visible prefix only, estimate the nuisance translation:

       bias_i = TVT_raw_best_i - TVT_input_i

   as a function of trajectory descriptors.
4. Predict this bias on the future/evaluation interval.
5. Shift every row of the score matrix back by the predicted bias:

       C_corr(i, tau) = C_raw(i, tau + bias_hat_i)

This tests whether the trajectory explains and removes the apparent GR_h
translation without using future TVT_true.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_grh_trajectory_deformation import (  # noqa: E402
    Config as DeformConfig,
    anchor_values,
    corr,
    load_case,
    rmse,
    rolling_median,
    safe_gradient,
)
from audit_raw_gr_correspondence_matrix import patch_corr_matrix, robust_z, stable_softmax  # noqa: E402


@dataclass
class Config:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/grh_trajectory_bias_corrected_matrix"
    jobs: int = 8
    max_wells: int = 0
    n_md: int = 256
    n_tvt: int = 256
    patch_points: int = 49
    md_window_ft: float = 180.0
    tvt_window_ft: float = 80.0
    min_patch_valid: float = 0.65
    use_derivative: bool = True
    derivative_weight: float = 0.35
    softmax_temperature: float = 0.20
    smooth_rows: int = 17
    ridge: float = 10.0
    max_bias_ft: float = 500.0
    min_prefix_rows: int = 24
    anchor_prior_weight: float = 0.0
    anchor_prior_sigma_ft: float = 40.0
    plot_examples: int = 18
    seed: int = 0


def as_deform_cfg(cfg: Config) -> DeformConfig:
    return DeformConfig(
        npz_root=cfg.npz_root,
        split=cfg.split,
        out_dir=cfg.out_dir,
        jobs=cfg.jobs,
        max_wells=cfg.max_wells,
        n_md=cfg.n_md,
        n_tvt=cfg.n_tvt,
        patch_points=cfg.patch_points,
        md_window_ft=cfg.md_window_ft,
        tvt_window_ft=cfg.tvt_window_ft,
        min_patch_valid=cfg.min_patch_valid,
        use_derivative=cfg.use_derivative,
        derivative_weight=cfg.derivative_weight,
        softmax_temperature=cfg.softmax_temperature,
        smooth_rows=cfg.smooth_rows,
        plot_examples=cfg.plot_examples,
        seed=cfg.seed,
    )


def decode_score(score: np.ndarray, tvt_grid: np.ndarray, temperature: float) -> dict[str, np.ndarray]:
    prob = stable_softmax(score, temperature)
    argmax_idx = np.argmax(prob, axis=1).astype(np.int32)
    expected = prob @ tvt_grid.astype(np.float32)
    top = np.partition(prob, -2, axis=1)[:, -2:]
    entropy = -(prob * np.log(np.maximum(prob, 1e-12))).sum(axis=1) / math.log(max(prob.shape[1], 2))
    return {
        "argmax_idx": argmax_idx,
        "argmax_tvt": tvt_grid[argmax_idx].astype(np.float32),
        "expected_tvt": expected.astype(np.float32),
        "max_prob": top[:, 1].astype(np.float32),
        "margin": (top[:, 1] - top[:, 0]).astype(np.float32),
        "entropy": entropy.astype(np.float32),
    }


def trajectory_features(case: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    md = np.asarray(case["md"], dtype=float)
    x = np.asarray(case["x"], dtype=float)
    y = np.asarray(case["y"], dtype=float)
    z = np.asarray(case["z"], dtype=float)
    anchor_md, _, anchor_idx = anchor_values(case)
    dx = x - float(x[anchor_idx])
    dy = y - float(y[anchor_idx])
    dz = z - float(z[anchor_idx])
    dmd = md - float(anchor_md)
    xy_dist = np.sqrt(dx**2 + dy**2)
    dx_dmd = safe_gradient(x, md)
    dy_dmd = safe_gradient(y, md)
    dz_dmd = safe_gradient(z, md)
    xy_speed = np.sqrt(dx_dmd**2 + dy_dmd**2)
    speed_3d = np.sqrt(dx_dmd**2 + dy_dmd**2 + dz_dmd**2)
    inc_proxy = np.abs(dz_dmd) / np.maximum(speed_3d, 1e-6)
    azimuth = np.unwrap(np.arctan2(dy_dmd, dx_dmd))
    dogleg_proxy = np.abs(safe_gradient(azimuth, md))
    feats = np.column_stack(
        [
            dmd,
            dx,
            dy,
            dz,
            xy_dist,
            dx_dmd,
            dy_dmd,
            dz_dmd,
            xy_speed,
            inc_proxy,
            dogleg_proxy,
        ]
    ).astype(np.float32)
    names = [
        "dmd",
        "dx",
        "dy",
        "dz",
        "xy_dist",
        "dx_dmd",
        "dy_dmd",
        "dz_dmd",
        "xy_speed",
        "inc_proxy",
        "dogleg_proxy",
    ]
    return feats, names


def fit_ridge_predict(X: np.ndarray, y: np.ndarray, train_mask: np.ndarray, ridge: float) -> tuple[np.ndarray, float]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.asarray(train_mask, dtype=bool) & np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    pred = np.zeros(len(y), dtype=np.float32)
    if int(m.sum()) < X.shape[1] + 4:
        return pred, float("nan")
    Xm = X[m]
    ym = y[m]
    mu = Xm.mean(axis=0, keepdims=True)
    sd = Xm.std(axis=0, keepdims=True)
    sd = np.where(sd > 1e-9, sd, 1.0)
    A = np.c_[np.ones(len(Xm)), (Xm - mu) / sd]
    lam = float(ridge)
    reg = lam * np.eye(A.shape[1])
    reg[0, 0] = 0.0
    beta = np.linalg.solve(A.T @ A + reg, A.T @ ym)
    Xall = np.c_[np.ones(len(X)), (X - mu) / sd]
    pred = (Xall @ beta).astype(np.float32)
    pred_train = A @ beta
    sst = float(np.sum((ym - ym.mean()) ** 2))
    sse = float(np.sum((ym - pred_train) ** 2))
    r2 = 1.0 - sse / max(sst, 1e-12)
    return pred, float(r2)


def shift_score_by_bias(score: np.ndarray, tvt_grid: np.ndarray, bias: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float32)
    tvt_grid = np.asarray(tvt_grid, dtype=np.float32)
    bias = np.asarray(bias, dtype=np.float32)
    out = np.empty_like(score)
    for i in range(score.shape[0]):
        # Candidate true TVT tau corresponds to raw score at tau + bias_i.
        query = tvt_grid + float(bias[i])
        out[i] = np.interp(query, tvt_grid, score[i], left=-1e6, right=-1e6).astype(np.float32)
    return out


def add_anchor_prior(score: np.ndarray, tvt_grid: np.ndarray, anchor_tvt: float, cfg: Config) -> np.ndarray:
    if float(cfg.anchor_prior_weight) <= 0:
        return score
    sigma = max(float(cfg.anchor_prior_sigma_ft), 1e-6)
    prior = -0.5 * ((tvt_grid.astype(np.float32) - float(anchor_tvt)) / sigma) ** 2
    return score + float(cfg.anchor_prior_weight) * prior[None, :].astype(np.float32)


def process_file(path_str: str, cfg_dict: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None, str | None]:
    cfg = Config(**cfg_dict)
    try:
        case = load_case(Path(path_str), as_deform_cfg(cfg))
        score, _, _ = patch_corr_matrix(case, as_deform_cfg(cfg))  # type: ignore[arg-type]
        tvt_grid = np.asarray(case["tvt_grid"], dtype=np.float32)
        md = np.asarray(case["md"], dtype=float)
        true_tvt = np.asarray(case["tvt_true"], dtype=float)
        tvt_input = np.asarray(case["tvt_input"], dtype=float)
        eval_mask = np.asarray(case["eval_mask"], dtype=bool) & np.isfinite(true_tvt)
        visible = np.asarray(case["visible_mask"], dtype=bool) & np.isfinite(tvt_input)
        _, anchor_tvt, _ = anchor_values(case)

        raw = decode_score(score, tvt_grid, cfg.softmax_temperature)
        raw_best = rolling_median(raw["argmax_tvt"], cfg.smooth_rows)
        raw_expected = rolling_median(raw["expected_tvt"], cfg.smooth_rows)

        # Nuisance target available only on prefix: raw best translation error.
        bias_target = raw_best - tvt_input
        bias_target = np.clip(bias_target, -float(cfg.max_bias_ft), float(cfg.max_bias_ft))
        X, feat_names = trajectory_features(case)
        fit_mask = visible & np.isfinite(bias_target)
        if int(fit_mask.sum()) < int(cfg.min_prefix_rows):
            bias_hat = np.zeros(len(md), dtype=np.float32)
            fit_r2 = float("nan")
        else:
            bias_hat, fit_r2 = fit_ridge_predict(X, bias_target, fit_mask, cfg.ridge)
            bias_hat = np.clip(bias_hat, -float(cfg.max_bias_ft), float(cfg.max_bias_ft)).astype(np.float32)

        corrected_score = shift_score_by_bias(score, tvt_grid, bias_hat)
        corrected_score = add_anchor_prior(corrected_score, tvt_grid, anchor_tvt, cfg)
        corr_dec = decode_score(corrected_score, tvt_grid, cfg.softmax_temperature)
        corr_best = rolling_median(corr_dec["argmax_tvt"], cfg.smooth_rows)
        corr_expected = rolling_median(corr_dec["expected_tvt"], cfg.smooth_rows)

        anchor_pred = np.full_like(true_tvt, float(anchor_tvt), dtype=float)
        row = {
            "well": case["well_id"],
            "n_samples": int(len(md)),
            "eval_rows": int(eval_mask.sum()),
            "prefix_rows": int(fit_mask.sum()),
            "prefix_bias_fit_r2": fit_r2,
            "rmse_anchor": rmse(true_tvt, anchor_pred, eval_mask),
            "rmse_raw_argmax": rmse(true_tvt, raw_best, eval_mask),
            "rmse_raw_expected": rmse(true_tvt, raw_expected, eval_mask),
            "rmse_corr_argmax": rmse(true_tvt, corr_best, eval_mask),
            "rmse_corr_expected": rmse(true_tvt, corr_expected, eval_mask),
            "gain_corr_argmax_vs_raw": rmse(true_tvt, raw_best, eval_mask) - rmse(true_tvt, corr_best, eval_mask),
            "gain_corr_expected_vs_raw": rmse(true_tvt, raw_expected, eval_mask) - rmse(true_tvt, corr_expected, eval_mask),
            "gain_corr_argmax_vs_anchor": rmse(true_tvt, anchor_pred, eval_mask) - rmse(true_tvt, corr_best, eval_mask),
            "gain_corr_expected_vs_anchor": rmse(true_tvt, anchor_pred, eval_mask) - rmse(true_tvt, corr_expected, eval_mask),
            "corr_raw_delta_true": corr(raw_best - anchor_tvt, true_tvt - anchor_tvt, eval_mask),
            "corr_corr_delta_true": corr(corr_best - anchor_tvt, true_tvt - anchor_tvt, eval_mask),
            "median_raw_entropy": float(np.nanmedian(raw["entropy"][eval_mask])) if np.any(eval_mask) else float("nan"),
            "median_corr_entropy": float(np.nanmedian(corr_dec["entropy"][eval_mask])) if np.any(eval_mask) else float("nan"),
            "median_bias_hat": float(np.nanmedian(bias_hat[eval_mask])) if np.any(eval_mask) else float("nan"),
            "bias_hat_range": float(np.nanpercentile(bias_hat[eval_mask], 95) - np.nanpercentile(bias_hat[eval_mask], 5))
            if np.any(eval_mask)
            else float("nan"),
        }
        case_out = {
            "case": case,
            "score": score.astype(np.float32),
            "corrected_score": corrected_score.astype(np.float32),
            "raw_best": raw_best.astype(np.float32),
            "raw_expected": raw_expected.astype(np.float32),
            "corr_best": corr_best.astype(np.float32),
            "corr_expected": corr_expected.astype(np.float32),
            "bias_hat": bias_hat.astype(np.float32),
            "bias_target": bias_target.astype(np.float32),
            "eval_mask": eval_mask.astype(bool),
            "fit_mask": fit_mask.astype(bool),
            "feature_names": feat_names,
        }
        return row, case_out, None
    except Exception:
        return {"well": Path(path_str).stem, "error": traceback.format_exc()}, None, traceback.format_exc()


def plot_case(case_out: dict[str, Any], out_dir: Path) -> Path:
    case = case_out["case"]
    well = str(case["well_id"])
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in well)
    md = np.asarray(case["md"], dtype=float)
    tvt_grid = np.asarray(case["tvt_grid"], dtype=float)
    true_tvt = np.asarray(case["tvt_true"], dtype=float)
    tvt_input = np.asarray(case["tvt_input"], dtype=float)
    eval_mask = np.asarray(case_out["eval_mask"], dtype=bool)
    fit_mask = np.asarray(case_out["fit_mask"], dtype=bool)
    _, anchor_tvt, _ = anchor_values(case)

    score = np.asarray(case_out["score"], dtype=float)
    corrected_score = np.asarray(case_out["corrected_score"], dtype=float)
    finite = np.r_[score[np.isfinite(score) & (score > -1e5)], corrected_score[np.isfinite(corrected_score) & (corrected_score > -1e5)]]
    vmin, vmax = (np.percentile(finite, [2, 98]) if finite.size else (-1.0, 1.0))

    fig, axes = plt.subplots(5, 1, figsize=(16, 17), sharex=False, constrained_layout=True)
    for ax, mat, title in [
        (axes[0], score, "raw GR patch score"),
        (axes[1], corrected_score, "trajectory-bias corrected score"),
    ]:
        ax.imshow(
            mat.T,
            origin="lower",
            aspect="auto",
            cmap="viridis",
            vmin=float(vmin),
            vmax=float(vmax),
            extent=[float(md[0]), float(md[-1]), float(tvt_grid[0]), float(tvt_grid[-1])],
        )
        ax.plot(md, true_tvt, color="white", lw=1.2, label="TVT true")
        ax.axhline(anchor_tvt, color="#2ca02c", lw=0.9, ls="--", label="anchor")
        ax.set_title(f"{well} | {title}")
        ax.set_ylabel("TVT")
        ax.legend(loc="best", ncol=2)

    ax = axes[2]
    ax.plot(md, true_tvt - anchor_tvt, color="black", lw=1.1, label="true - anchor")
    ax.plot(md, np.asarray(case_out["raw_best"]) - anchor_tvt, color="#ff7f0e", lw=0.9, label="raw argmax - anchor")
    ax.plot(md, np.asarray(case_out["corr_best"]) - anchor_tvt, color="#1f77b4", lw=0.9, label="corrected argmax - anchor")
    ax.plot(md, np.asarray(case_out["corr_expected"]) - anchor_tvt, color="#9467bd", lw=0.9, alpha=0.8, label="corrected expected - anchor")
    if np.any(eval_mask):
        idx = np.flatnonzero(eval_mask)
        ax.axvspan(float(md[idx[0]]), float(md[idx[-1]]), color="0.9", zorder=-2)
    ax.axhline(0, color="0.2", lw=0.8)
    ax.set_ylabel("delta TVT")
    ax.legend(loc="best", ncol=4)

    ax = axes[3]
    ax.plot(md, case_out["bias_hat"], color="#d62728", lw=0.9, label="predicted trajectory bias")
    ax.scatter(md[fit_mask], np.asarray(case_out["bias_target"])[fit_mask], s=7, color="0.2", alpha=0.5, label="prefix target raw-best - input")
    ax.set_ylabel("bias ft")
    ax.legend(loc="best", ncol=2)

    ax = axes[4]
    ax.plot(md, robust_z(case["h_gr"]), color="0.15", lw=0.8, label="GR_h z")
    ax.plot(md, robust_z(np.asarray(case_out["bias_hat"])), color="#d62728", lw=0.8, label="z(bias_hat)")
    if np.any(np.isfinite(tvt_input)):
        ax.scatter(md[np.isfinite(tvt_input)], robust_z(case["h_gr"])[np.isfinite(tvt_input)], s=5, color="#2ca02c", alpha=0.45, label="visible prefix")
    ax.set_ylabel("GR / bias")
    ax.set_xlabel("MD")
    ax.legend(loc="best", ncol=3)

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{safe}_bias_corrected_matrix.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def summarize(rows: pd.DataFrame, out_dir: Path, cfg: Config, errors: list[str], figures: list[Path]) -> None:
    good = rows[~rows.get("error", pd.Series(False, index=rows.index)).notna()].copy() if "error" in rows else rows.copy()
    metrics = [
        "rmse_anchor",
        "rmse_raw_argmax",
        "rmse_raw_expected",
        "rmse_corr_argmax",
        "rmse_corr_expected",
        "gain_corr_argmax_vs_raw",
        "gain_corr_expected_vs_raw",
        "gain_corr_argmax_vs_anchor",
        "gain_corr_expected_vs_anchor",
        "corr_raw_delta_true",
        "corr_corr_delta_true",
        "prefix_bias_fit_r2",
        "median_bias_hat",
        "bias_hat_range",
    ]
    summary_rows = []
    summary_json: dict[str, Any] = {}
    for col in metrics:
        if col not in good:
            continue
        vals = good[col].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            rec = {
                "metric": col,
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "p10": float(np.percentile(vals, 10)),
                "p90": float(np.percentile(vals, 90)),
            }
            summary_rows.append(rec)
            summary_json[col] = rec
    win_corr_vs_anchor = float(np.mean(good["rmse_corr_argmax"] < good["rmse_anchor"])) if len(good) else float("nan")
    win_corr_vs_raw = float(np.mean(good["rmse_corr_argmax"] < good["rmse_raw_argmax"])) if len(good) else float("nan")
    payload = {
        "config": asdict(cfg),
        "n_rows": int(len(rows)),
        "n_good": int(len(good)),
        "n_errors": int(len(errors)),
        "win_corr_argmax_vs_anchor": win_corr_vs_anchor,
        "win_corr_argmax_vs_raw": win_corr_vs_raw,
        "summary": summary_json,
        "figures": [p.as_posix() for p in figures],
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# GR_h Trajectory Bias-Corrected Matrix Audit",
        "",
        "The nuisance bias is fitted on the visible prefix only:",
        "`raw_best_TVT - TVT_input ~ trajectory_features`.",
        "",
        f"- win corrected argmax vs anchor: {win_corr_vs_anchor:.3f}",
        f"- win corrected argmax vs raw argmax: {win_corr_vs_raw:.3f}",
        "",
        "## Aggregate Metrics",
        "",
    ]
    if summary_rows:
        lines.append(pd.DataFrame(summary_rows).to_csv(index=False))
    if len(good):
        lines.extend(["", "## Best Corrected Improvements vs Raw", ""])
        cols = [
            "well",
            "gain_corr_argmax_vs_raw",
            "gain_corr_argmax_vs_anchor",
            "rmse_anchor",
            "rmse_raw_argmax",
            "rmse_corr_argmax",
            "prefix_bias_fit_r2",
            "corr_corr_delta_true",
        ]
        lines.append(good.sort_values("gain_corr_argmax_vs_raw", ascending=False)[cols].head(20).to_csv(index=False))
        lines.extend(["", "## Worst Corrected Regressions vs Raw", ""])
        lines.append(good.sort_values("gain_corr_argmax_vs_raw", ascending=True)[cols].head(20).to_csv(index=False))
    lines.extend(["", "## Figures", ""])
    for p in figures:
        lines.append(f"- `{p.as_posix()}`")
    if errors:
        lines.extend(["", "## Errors", ""])
        lines.extend(errors[:10])
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted((Path(cfg.npz_root) / cfg.split).glob("*.npz"))
    if int(cfg.max_wells) > 0:
        paths = paths[: int(cfg.max_wells)]
    if not paths:
        raise FileNotFoundError(f"No NPZ files found under {Path(cfg.npz_root) / cfg.split}")

    rows: list[dict[str, Any]] = []
    case_outputs: list[dict[str, Any]] = []
    errors: list[str] = []
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_file, str(p), asdict(cfg)): p for p in paths}
        for n, fut in enumerate(as_completed(futs), start=1):
            row, case_out, err = fut.result()
            rows.append(row)
            if case_out is not None:
                case_outputs.append(case_out)
            if err is not None:
                errors.append(err)
            if n == 1 or n % 25 == 0 or n == len(paths):
                print(f"[grh-bias-corr] {n}/{len(paths)} rows={len(rows)} errors={len(errors)}", flush=True)

    per_well = pd.DataFrame(rows).sort_values("well")
    per_well.to_csv(out_dir / "grh_trajectory_bias_corrected_per_well.csv", index=False)

    good = per_well[~per_well.get("error", pd.Series(False, index=per_well.index)).notna()].copy() if "error" in per_well else per_well.copy()
    selected: list[str] = []
    if len(good):
        for col, asc in [
            ("gain_corr_argmax_vs_raw", False),
            ("gain_corr_argmax_vs_raw", True),
            ("gain_corr_argmax_vs_anchor", False),
            ("rmse_anchor", False),
        ]:
            if col in good:
                selected.extend(good.sort_values(col, ascending=asc)["well"].head(max(3, int(cfg.plot_examples) // 4)).astype(str).tolist())
    selected = list(dict.fromkeys(selected))[: int(cfg.plot_examples)]
    by_well = {str(c["case"]["well_id"]): c for c in case_outputs}
    figures = []
    for well in selected:
        c = by_well.get(well)
        if c is not None:
            figures.append(plot_case(c, out_dir / "examples"))

    summarize(per_well, out_dir, cfg, errors, figures)
    print((out_dir / "report.md").read_text(encoding="utf-8").split("## Figures")[0], flush=True)
    print(f"[grh-bias-corr] wrote {out_dir}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    defaults = Config()
    for field, value in asdict(defaults).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true" if not value else "store_false", default=value)
        else:
            ap.add_argument(arg, type=type(value), default=value)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    run(Config(**vars(args)))


if __name__ == "__main__":
    main()
