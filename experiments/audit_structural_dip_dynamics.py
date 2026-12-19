#!/usr/bin/env python3
"""Audit dynamic structural dip in S=TVT+Z space.

The current "dip" baseline extrapolates a single tail rate:

    S = TVT + Z
    S_hat(MD) = S_anchor + rate_tail * (MD - MD_anchor)

This script asks whether the failure mode is really dip non-stationarity.  It
compares the tail-constant rate against several diagnostic oracles that use
hidden TVT only to measure the possible improvement:

* true_smooth_rate: smooth dS/dMD over the hidden interval and integrate it
  from the anchor.
* piecewise_linear_oracle: piecewise-linear S through sparse true knots.
* rolling_linear_oracle: local linear fits of S_true around each eval row.

These are not deployable predictors.  They measure how much can be recovered if
the local structural dip/rate is estimated correctly.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_structural_kriging_oof import DATA_DEFAULT, anchored_tail_dip_rate, finite_tail_indices, rmse


DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


@dataclass
class DipAuditConfig:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/structural_dip_dynamics_audit"
    jobs: int = 8
    stride: int = 4
    max_wells: int = 0
    tail_ft: float = 800.0
    max_visible: int = 256
    smooth_ft: float = 250.0
    rolling_ft: float = 800.0
    knot_ft: float = 1000.0
    blend_ft: float = 1200.0
    blend_power: float = 1.0
    seed: int = 7
    plot_examples: int = 16


def smooth_by_md(values: np.ndarray, md: np.ndarray, width_ft: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    md = np.asarray(md, dtype=float)
    if len(values) < 3 or width_ft <= 0:
        return values.astype(float)
    step = float(np.nanmedian(np.diff(md))) if len(md) > 1 else 1.0
    win = max(3, int(round(float(width_ft) / max(step, 1e-6))))
    if win % 2 == 0:
        win += 1
    if win > len(values):
        win = len(values) if len(values) % 2 == 1 else len(values) - 1
    if win < 3:
        return values.astype(float)
    pad = win // 2
    kernel = np.ones(win, dtype=float) / float(win)
    return np.convolve(np.pad(values, (pad, pad), mode="edge"), kernel, mode="valid")[: len(values)]


def integrate_rate(anchor_s: float, md_eval: np.ndarray, rate: np.ndarray, anchor_md: float) -> np.ndarray:
    md_eval = np.asarray(md_eval, dtype=float)
    rate = np.asarray(rate, dtype=float)
    out = np.empty(len(md_eval), dtype=float)
    prev_md = float(anchor_md)
    cur = float(anchor_s)
    for i, (m, r) in enumerate(zip(md_eval, rate)):
        cur += float(r) * (float(m) - prev_md)
        out[i] = cur
        prev_md = float(m)
    return out


def local_linear_predict(md: np.ndarray, s: np.ndarray, half_width_ft: float) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    s = np.asarray(s, dtype=float)
    pred = np.empty(len(md), dtype=float)
    for i, m in enumerate(md):
        mask = np.abs(md - m) <= float(half_width_ft)
        if mask.sum() < 3:
            pred[i] = s[i]
            continue
        x = md[mask] - m
        y = s[mask]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 3:
            pred[i] = s[i]
            continue
        b1, b0 = np.polyfit(x[ok], y[ok], 1)
        pred[i] = b0
    return pred


def piecewise_linear_oracle(md_eval: np.ndarray, s_true: np.ndarray, anchor_md: float, anchor_s: float, knot_ft: float) -> np.ndarray:
    md_eval = np.asarray(md_eval, dtype=float)
    s_true = np.asarray(s_true, dtype=float)
    if len(md_eval) < 3:
        return s_true.copy()
    knots_md = [float(anchor_md)]
    knots_s = [float(anchor_s)]
    next_k = float(anchor_md) + float(knot_ft)
    for m, s in zip(md_eval, s_true):
        if float(m) >= next_k:
            knots_md.append(float(m))
            knots_s.append(float(s))
            next_k += float(knot_ft)
    if knots_md[-1] < float(md_eval[-1]):
        knots_md.append(float(md_eval[-1]))
        knots_s.append(float(s_true[-1]))
    return np.interp(md_eval, np.asarray(knots_md), np.asarray(knots_s))


def assign_regime(true_tvt: np.ndarray, anchor_tvt: float) -> str:
    err = np.asarray(true_tvt, dtype=float) - float(anchor_tvt)
    if len(err) < 8:
        return "short"
    if rmse(err) <= 12.0:
        return "anchor_safe"
    centered = err - np.nanmedian(err)
    sign_changes = int(np.sum(np.diff(np.signbit(centered[np.isfinite(centered)])) != 0))
    amp = float(np.nanpercentile(err, 95) - np.nanpercentile(err, 5))
    if sign_changes >= 3 and amp >= 35.0:
        return "strong_oscillation"
    n = max(5, len(err) // 5)
    delta = float(np.nanmedian(err[-n:]) - np.nanmedian(err[:n]))
    if delta >= 20.0:
        return "drift_up"
    if delta <= -20.0:
        return "drift_down"
    return "mixed"


def predict_well(well: str, cfg_dict: dict) -> dict | None:
    cfg = DipAuditConfig(**cfg_dict)
    hfp = os.path.join(cfg.data_dir, f"{well}__horizontal_well.csv")
    if not os.path.exists(hfp):
        return None
    h = pd.read_csv(hfp).sort_values("MD").reset_index(drop=True)
    required = {"MD", "Z", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        return None
    md = h["MD"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    eval_mask = (~visible) & np.isfinite(tvt)
    if visible.sum() < 20 or eval_mask.sum() < 50:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_idx = np.flatnonzero(eval_mask & (np.arange(len(md)) > anchor_idx))[:: max(1, int(cfg.stride))]
    if len(eval_idx) < 20:
        return None
    obs_idx = finite_tail_indices(md, visible, anchor_idx, cfg.tail_ft, cfg.max_visible)
    if len(obs_idx) < 8:
        return None

    anchor_md = float(md[anchor_idx])
    anchor_z = float(z[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    anchor_s = anchor_tvt + anchor_z
    md_eval = md[eval_idx]
    z_eval = z[eval_idx]
    tvt_true = tvt[eval_idx]
    s_true = tvt_true + z_eval
    dist = md_eval - anchor_md

    rate_tail = anchored_tail_dip_rate(md, z, tvt_input, obs_idx, anchor_md)
    s_tail = anchor_s + rate_tail * dist
    tvt_tail = s_tail - z_eval
    tvt_hold = np.full(len(eval_idx), anchor_tvt, dtype=float)
    s_hold = tvt_hold + z_eval
    w = np.exp(-np.power(np.maximum(dist, 0.0) / max(float(cfg.blend_ft), 1e-6), max(float(cfg.blend_power), 1e-6)))
    s_blend = s_hold + w * (s_tail - s_hold)
    tvt_blend = s_blend - z_eval

    raw_rate_true = np.gradient(s_true, md_eval)
    smooth_rate = smooth_by_md(raw_rate_true, md_eval, cfg.smooth_ft)
    s_true_smooth_rate = integrate_rate(anchor_s, md_eval, smooth_rate, anchor_md)
    tvt_true_smooth_rate = s_true_smooth_rate - z_eval

    s_rolling = local_linear_predict(md_eval, s_true, cfg.rolling_ft / 2.0)
    tvt_rolling = s_rolling - z_eval

    s_piecewise = piecewise_linear_oracle(md_eval, s_true, anchor_md, anchor_s, cfg.knot_ft)
    tvt_piecewise = s_piecewise - z_eval

    true_rate_smooth = smooth_by_md(raw_rate_true, md_eval, cfg.smooth_ft)
    tail_rate_arr = np.full_like(true_rate_smooth, rate_tail)
    rate_err_tail = tail_rate_arr - true_rate_smooth

    preds = {
        "hold": tvt_hold,
        "tail_dip": tvt_tail,
        "blend": tvt_blend,
        "oracle_smooth_rate": tvt_true_smooth_rate,
        "oracle_rolling_linear": tvt_rolling,
        "oracle_piecewise": tvt_piecewise,
    }
    row = {
        "well": well,
        "regime": assign_regime(tvt_true, anchor_tvt),
        "n_eval": int(len(eval_idx)),
        "anchor_md": anchor_md,
        "anchor_tvt": anchor_tvt,
        "rate_tail_s_per_ft": float(rate_tail),
        "true_rate_mean": float(np.nanmean(true_rate_smooth)),
        "true_rate_std": float(np.nanstd(true_rate_smooth)),
        "rate_tail_error_rmse": rmse(rate_err_tail),
        "eval_span_ft": float(md_eval[-1] - md_eval[0]),
        "_md": md_eval.astype(np.float32),
        "_z": z_eval.astype(np.float32),
        "_dist": dist.astype(np.float32),
        "_true": tvt_true.astype(np.float32),
        "_true_s": s_true.astype(np.float32),
        "_true_rate": true_rate_smooth.astype(np.float32),
        "_tail_rate": tail_rate_arr.astype(np.float32),
    }
    for name, pred in preds.items():
        err = pred - tvt_true
        row[f"rmse_{name}"] = rmse(err)
        row[f"_pred_{name}"] = pred.astype(np.float32)
        row[f"_err_{name}"] = err.astype(np.float32)
    return row


def _safe_predict(well: str, cfg_dict: dict):
    try:
        return well, predict_well(well, cfg_dict), None
    except Exception:
        return well, None, traceback.format_exc()


def plot_examples(results: list[dict], cfg: DipAuditConfig, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    names = ["hold", "tail_dip", "blend", "oracle_smooth_rate", "oracle_piecewise"]
    ranked = sorted(results, key=lambda r: r["rmse_tail_dip"] - r["rmse_oracle_smooth_rate"], reverse=True)
    picks = ranked[: int(cfg.plot_examples)]
    for r in picks:
        md = r["_md"]
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        axes[0].plot(md, r["_true"], color="black", lw=1.3, label="true TVT")
        for name in names:
            axes[0].plot(md, r[f"_pred_{name}"], lw=0.95, label=f"{name} {r[f'rmse_{name}']:.1f}")
        axes[0].set_ylabel("TVT")
        axes[0].legend(ncol=3, fontsize=8)
        axes[0].set_title(
            f"{r['well']} | {r['regime']} | tail={r['rmse_tail_dip']:.1f} "
            f"smooth_rate={r['rmse_oracle_smooth_rate']:.1f} piecewise={r['rmse_oracle_piecewise']:.1f}"
        )
        axes[1].plot(md, r["_true_s"], color="black", lw=1.1, label="true S")
        for name in ["tail_dip", "blend", "oracle_smooth_rate", "oracle_piecewise"]:
            axes[1].plot(md, r[f"_pred_{name}"] + r["_z"], lw=0.95, label=name)
        axes[1].set_ylabel("S=TVT+Z")
        axes[1].legend(ncol=4, fontsize=8)
        axes[2].plot(md, r["_true_rate"], color="black", lw=1.1, label="true smooth dS/dMD")
        axes[2].plot(md, r["_tail_rate"], color="#f58518", lw=1.0, label="tail rate")
        axes[2].set_ylabel("dS/dMD")
        axes[2].set_xlabel("MD")
        axes[2].legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{r['regime']}__{r['well']}__dip_dynamics.png", dpi=145)
        plt.close(fig)


def write_report(results: list[dict], errors: dict[str, str], cfg: DipAuditConfig, out_dir: Path) -> None:
    names = ["hold", "tail_dip", "blend", "oracle_smooth_rate", "oracle_rolling_linear", "oracle_piecewise"]
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    dist = np.concatenate([r["_dist"] for r in results]) if results else np.array([])
    errs = {n: np.concatenate([r[f"_err_{n}"] for r in results]) if results else np.array([]) for n in names}
    lines = [
        f"# Structural Dip Dynamics Audit - {len(results)} wells",
        "",
        "## Distance bins",
        "",
        "```",
        f"{'dist(ft)':14}{'n':>9}" + "".join(f"{n[:12]:>14}" for n in names),
    ]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if int(m.sum()) == 0:
            continue
        lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>9}" + "".join(f"{rmse(errs[n][m]):>14.2f}" for n in names))
    if len(dist):
        lines.append(f"{'GLOBAL':14}{len(dist):>9}" + "".join(f"{rmse(errs[n]):>14.2f}" for n in names))
    lines += ["```", ""]
    if not meta.empty:
        lines += [
            "## Per-well",
            "",
            "median: " + "  ".join(f"{n}={meta[f'rmse_{n}'].median():.2f}" for n in names),
            "mean: " + "  ".join(f"{n}={meta[f'rmse_{n}'].mean():.2f}" for n in names),
            "",
            "## Regimes",
            "",
            meta.groupby("regime")[[f"rmse_{n}" for n in names] + ["rate_tail_error_rmse", "true_rate_std"]]
            .agg(["count", "mean", "median"])
            .round(3)
            .to_string(),
            "",
            "## Biggest tail-dip failures recoverable by dynamic dip",
            "",
            meta.assign(gain_tail_to_smooth=meta["rmse_tail_dip"] - meta["rmse_oracle_smooth_rate"])
            .sort_values("gain_tail_to_smooth", ascending=False)
            .head(20)[["well", "regime", "rmse_tail_dip", "rmse_oracle_smooth_rate", "rmse_oracle_piecewise", "rate_tail_error_rmse", "true_rate_std"]]
            .round(3)
            .to_string(index=False),
        ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {**asdict(cfg), "n_wells": len(results), "n_errors": len(errors)}
    if len(dist):
        summary["global_rmse"] = {n: rmse(errs[n]) for n in names}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_examples(results, cfg, out_dir)


def load_wells(data_dir: Path, max_wells: int, seed: int) -> list[str]:
    wells = sorted(p.name.replace("__horizontal_well.csv", "") for p in data_dir.glob("*__horizontal_well.csv"))
    if max_wells and len(wells) > max_wells:
        rng = np.random.default_rng(seed)
        wells = sorted(rng.choice(wells, size=max_wells, replace=False).tolist())
    return wells


def main() -> None:
    ap = argparse.ArgumentParser()
    for field, value in asdict(DipAuditConfig()).items():
        ap.add_argument("--" + field.replace("_", "-"), type=type(value), default=value)
    args = ap.parse_args()
    cfg = DipAuditConfig(**vars(args))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    wells = load_wells(Path(cfg.data_dir), cfg.max_wells, cfg.seed)
    results = []
    errors = {}
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(_safe_predict, w, asdict(cfg)): w for w in wells}
        for i, fut in enumerate(as_completed(futs), 1):
            w, res, err = fut.result()
            if err:
                errors[w] = err
            elif res is not None:
                results.append(res)
            if i % 100 == 0:
                print(f"[dip_audit] processed={i}/{len(wells)} usable={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)
    print(f"[dip_audit] wrote {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
