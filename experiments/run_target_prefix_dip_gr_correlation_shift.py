#!/usr/bin/env python3
"""Correct target-prefix-dip TVT by constrained GR correlation shifts.

For each well:
  1. build a target-prefix structural dip trajectory;
  2. test constant TVT shifts around that trajectory;
  3. project typewell GR through each shifted TVT path;
  4. select a conservative shift only when the maximum GR correlation lies in
     a requested confidence band, default [0.5, 0.8].

This is an audit of the idea that GR should correct a plausible krig/dip
trajectory in a local corridor, not read the full typewell directly.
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

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"
DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


@dataclass
class Config:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/target_prefix_dip_gr_corr_shift"
    jobs: int = 24
    stride: int = 4
    max_wells: int = 0
    tail_ft: float = 800.0
    max_visible: int = 256
    rate_clip: float = 0.03
    blend_ft: float = 1200.0
    blend_power: float = 1.0
    shift_min: float = -60.0
    shift_max: float = 60.0
    shift_step: float = 2.0
    corr_low: float = 0.5
    corr_high: float = 0.8
    eps_from_max: float = 0.02
    selection_mode: str = "near_max"
    smooth_md_ft: float = 32.0
    plot_examples: int = 16
    seed: int = 0


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.sum() else float("nan")


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8:
        return float("nan")
    aa = a[m]
    bb = b[m]
    if np.nanstd(aa) < 1e-9 or np.nanstd(bb) < 1e-9:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def median_step(x: np.ndarray) -> float:
    d = np.diff(np.asarray(x, dtype=float))
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.nanmedian(d)) if len(d) else 1.0


def rolling_mean_by_md(md: np.ndarray, y: np.ndarray, width_ft: float) -> np.ndarray:
    rows = max(3, int(round(float(width_ft) / max(median_step(md), 1e-6))))
    if rows % 2 == 0:
        rows += 1
    return (
        pd.Series(np.asarray(y, dtype=float))
        .interpolate()
        .bfill()
        .ffill()
        .rolling(rows, center=True, min_periods=max(2, rows // 5))
        .mean()
        .bfill()
        .ffill()
        .to_numpy(float)
    )


def finite_tail_indices(md: np.ndarray, visible: np.ndarray, anchor_idx: int, tail_ft: float, max_visible: int) -> np.ndarray:
    idx = np.flatnonzero(visible & (np.arange(len(md)) <= anchor_idx))
    if len(idx) == 0:
        return idx
    tail = idx[md[idx] >= md[anchor_idx] - float(tail_ft)]
    if len(tail) >= max(8, min(32, max_visible // 2)):
        idx = tail
    if max_visible > 0 and len(idx) > max_visible:
        idx = idx[-max_visible:]
    return idx


def classify_regime(true_tvt: np.ndarray, anchor_tvt: float) -> str:
    delta = np.asarray(true_tvt, dtype=float) - float(anchor_tvt)
    delta = delta[np.isfinite(delta)]
    if len(delta) == 0:
        return "unknown"
    abs_p95 = float(np.percentile(np.abs(delta), 95))
    d_range = float(np.max(delta) - np.min(delta))
    grad = np.diff(delta)
    grad = grad[np.abs(grad) > 0.25]
    turns = int(np.sum(np.sign(grad[1:]) != np.sign(grad[:-1]))) if len(grad) > 1 else 0
    slope = float(delta[-1] - delta[0])
    if abs_p95 <= 8.0:
        return "anchor_safe"
    if turns >= 3 and d_range >= 18.0:
        return "oscillating"
    if slope >= 12.0:
        return "drift_up"
    if slope <= -12.0:
        return "drift_down"
    return "dynamic_mixed"


def project_typewell_gr(tw: pd.DataFrame, tvt_path: np.ndarray) -> np.ndarray:
    d = tw[["TVT", "GR"]].dropna().sort_values("TVT")
    x = d["TVT"].to_numpy(float)
    y = d["GR"].to_numpy(float)
    keep = np.r_[True, np.diff(x) > 1e-9]
    return np.interp(np.asarray(tvt_path, dtype=float), x[keep], y[keep], left=np.nan, right=np.nan)


def target_prefix_dip_path(h: pd.DataFrame, cfg: Config) -> dict[str, np.ndarray | float | int | str]:
    md = h["MD"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    if visible.sum() < 20:
        raise ValueError("not enough visible")
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_idx = np.flatnonzero((~visible) & np.isfinite(tvt) & (np.arange(len(md)) > anchor_idx))[:: max(1, int(cfg.stride))]
    if len(eval_idx) < 20:
        raise ValueError("not enough eval")
    obs_idx = finite_tail_indices(md, visible, anchor_idx, cfg.tail_ft, cfg.max_visible)
    if len(obs_idx) < 8:
        raise ValueError("not enough obs")

    anchor_md = float(md[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    anchor_a = float(anchor_tvt + z[anchor_idx])
    a_obs = tvt_input[obs_idx] + z[obs_idx]
    raw_rate = float(np.polyfit(md[obs_idx] - anchor_md, a_obs, 1)[0]) if len(obs_idx) >= 2 else 0.0
    rate = float(np.clip(raw_rate, -cfg.rate_clip, cfg.rate_clip)) if cfg.rate_clip > 0 else raw_rate
    dt = md[eval_idx] - anchor_md
    hold = np.full(len(eval_idx), anchor_tvt, dtype=float)
    clip = (anchor_a + rate * dt) - z[eval_idx]
    w = np.exp(-np.power(np.maximum(dt, 0.0) / max(float(cfg.blend_ft), 1e-6), max(float(cfg.blend_power), 1e-6)))
    blend = hold + w * (clip - hold)
    gr_h = np.interp(md[eval_idx], md, gr, left=np.nan, right=np.nan)
    gr_h_smooth_full = rolling_mean_by_md(md, gr, cfg.smooth_md_ft)
    gr_h_smooth = np.interp(md[eval_idx], md, gr_h_smooth_full, left=np.nan, right=np.nan)
    return {
        "md": md[eval_idx],
        "dist": dt,
        "true": tvt[eval_idx],
        "hold": hold,
        "prefix_dip": blend,
        "gr_h": gr_h,
        "gr_h_smooth": gr_h_smooth,
        "anchor_tvt": anchor_tvt,
        "raw_rate": raw_rate,
        "rate": rate,
        "regime": classify_regime(tvt[eval_idx], anchor_tvt),
    }


def choose_conservative_shift(shifts: np.ndarray, scores: np.ndarray, cfg: Config) -> tuple[float, float, bool, str]:
    finite = np.isfinite(scores)
    if not finite.any():
        return 0.0, float("nan"), False, "no_finite_corr"
    rho_max = float(np.nanmax(scores))
    if cfg.selection_mode == "min_shift_in_band":
        in_band = finite & (scores >= float(cfg.corr_low)) & (scores <= float(cfg.corr_high))
        if not in_band.any():
            if rho_max < float(cfg.corr_low):
                return 0.0, rho_max, False, "rho_below_low"
            return 0.0, rho_max, False, "rho_above_high"
        candidates = shifts[in_band]
        best = float(candidates[np.argmin(np.abs(candidates))])
        return best, rho_max, True, "accepted_min_shift_in_band"
    if rho_max < float(cfg.corr_low):
        return 0.0, rho_max, False, "rho_below_low"
    if rho_max > float(cfg.corr_high):
        return 0.0, rho_max, False, "rho_above_high"
    near = finite & (scores >= rho_max - float(cfg.eps_from_max)) & (scores >= float(cfg.corr_low)) & (scores <= float(cfg.corr_high))
    if not near.any():
        return 0.0, rho_max, False, "no_near_band"
    candidates = shifts[near]
    best = float(candidates[np.argmin(np.abs(candidates))])
    return best, rho_max, True, "accepted"


def process_well(well: str, cfg_dict: dict) -> tuple[str, dict | None, str | None]:
    cfg = Config(**cfg_dict)
    try:
        hfp = Path(cfg.data_dir) / f"{well}__horizontal_well.csv"
        tfp = Path(cfg.data_dir) / f"{well}__typewell.csv"
        h = pd.read_csv(hfp).sort_values("MD").reset_index(drop=True)
        tw = pd.read_csv(tfp)
        d = target_prefix_dip_path(h, cfg)
        shifts = np.arange(float(cfg.shift_min), float(cfg.shift_max) + 0.5 * float(cfg.shift_step), float(cfg.shift_step))
        gr_h = np.asarray(d["gr_h_smooth"], dtype=float)
        base = np.asarray(d["prefix_dip"], dtype=float)
        scores = np.array([corr(gr_h, rolling_mean_by_md(np.asarray(d["md"], dtype=float), project_typewell_gr(tw, base + s), cfg.smooth_md_ft)) for s in shifts], dtype=float)
        shift, rho_max, accepted, reason = choose_conservative_shift(shifts, scores, cfg)
        corrected = base + shift if accepted else base
        hold = np.asarray(d["hold"], dtype=float)
        true = np.asarray(d["true"], dtype=float)
        gr_base = project_typewell_gr(tw, base)
        gr_corr = project_typewell_gr(tw, corrected)
        gr_true = project_typewell_gr(tw, true)
        return well, {
            "well": well,
            "regime": d["regime"],
            "n_eval": int(len(true)),
            "anchor_tvt": float(d["anchor_tvt"]),
            "raw_rate": float(d["raw_rate"]),
            "rate": float(d["rate"]),
            "rho_initial": corr(gr_h, rolling_mean_by_md(np.asarray(d["md"], dtype=float), gr_base, cfg.smooth_md_ft)),
            "rho_true": corr(gr_h, rolling_mean_by_md(np.asarray(d["md"], dtype=float), gr_true, cfg.smooth_md_ft)),
            "rho_max": rho_max,
            "selected_shift": shift,
            "accepted": bool(accepted),
            "reject_reason": reason,
            "rmse_hold": rmse(hold, true),
            "rmse_prefix_dip": rmse(base, true),
            "rmse_corrected": rmse(corrected, true),
            "gr_rmse_initial": rmse(gr_h, rolling_mean_by_md(np.asarray(d["md"], dtype=float), gr_base, cfg.smooth_md_ft)),
            "gr_rmse_corrected": rmse(gr_h, rolling_mean_by_md(np.asarray(d["md"], dtype=float), gr_corr, cfg.smooth_md_ft)),
            "_md": np.asarray(d["md"], dtype=np.float32),
            "_true": true.astype(np.float32),
            "_hold": hold.astype(np.float32),
            "_prefix_dip": base.astype(np.float32),
            "_corrected": corrected.astype(np.float32),
            "_gr_h": np.asarray(d["gr_h"], dtype=np.float32),
            "_gr_h_smooth": gr_h.astype(np.float32),
            "_gr_base": gr_base.astype(np.float32),
            "_gr_corr": gr_corr.astype(np.float32),
            "_shifts": shifts.astype(np.float32),
            "_corr_scores": scores.astype(np.float32),
        }, None
    except Exception:
        return well, None, traceback.format_exc()


def discover_wells(data_dir: Path, max_wells: int) -> list[str]:
    wells = sorted(p.name.split("__")[0] for p in data_dir.glob("*__horizontal_well.csv"))
    if max_wells > 0:
        wells = wells[:max_wells]
    return wells


def write_report(results: list[dict], errors: dict[str, str], cfg: Config, out_dir: Path) -> None:
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    names = ["hold", "prefix_dip", "corrected"]
    lines = [
        f"# Target-prefix dip GR-correlation shift - {len(results)} wells",
        "",
        f"Correlation acceptance band: [{cfg.corr_low}, {cfg.corr_high}], eps_from_max={cfg.eps_from_max}",
        "",
        "```",
        f"{'model':14}{'median':>10}{'mean':>10}{'win_vs_prefix':>16}{'win_vs_hold':>14}",
    ]
    if not meta.empty:
        prefix = meta["rmse_prefix_dip"].to_numpy(float)
        hold = meta["rmse_hold"].to_numpy(float)
        for n in names:
            v = meta[f"rmse_{n}"].to_numpy(float)
            lines.append(f"{n:14}{np.nanmedian(v):>10.3f}{np.nanmean(v):>10.3f}{int(np.sum(v < prefix)):>16}/{len(v)}{int(np.sum(v < hold)):>14}/{len(v)}")
        lines.append("```")
        lines += [
            "",
            f"accepted: {int(meta['accepted'].sum())}/{len(meta)}",
            "",
            "## Regimes",
        ]
        for regime, g in meta.groupby("regime"):
            lines.append(
                f"- {regime}: n={len(g)} accepted={int(g['accepted'].sum())}/{len(g)} "
                f"hold={g['rmse_hold'].median():.2f} "
                f"prefix={g['rmse_prefix_dip'].median():.2f} "
                f"corrected={g['rmse_corrected'].median():.2f} "
                f"rho_init={g['rho_initial'].median():.2f} rho_max={g['rho_max'].median():.2f}"
            )
    else:
        lines.append("```")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {**asdict(cfg), "n_wells": len(results), "n_errors": len(errors)}
    if not meta.empty:
        for n in names:
            summary[f"median_rmse_{n}"] = float(meta[f"rmse_{n}"].median())
            summary[f"mean_rmse_{n}"] = float(meta[f"rmse_{n}"].mean())
        summary["accepted"] = int(meta["accepted"].sum())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def plot_examples(results: list[dict], out_dir: Path, n: int, seed: int) -> None:
    if n <= 0 or not results:
        return
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(parents=True, exist_ok=True)
    accepted = [r for r in results if r["accepted"]]
    rejected = [r for r in results if not r["accepted"]]
    accepted = sorted(accepted, key=lambda r: r["rmse_prefix_dip"] - r["rmse_corrected"], reverse=True)
    rejected = sorted(rejected, key=lambda r: r["rho_max"], reverse=True)
    picks = accepted[: max(1, n // 2)] + rejected[: max(1, n - max(1, n // 2))]
    for r in picks[:n]:
        fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=False)
        ax[0].plot(r["_md"], r["_true"], color="black", lw=1.4, label="TVT vrai")
        ax[0].plot(r["_md"], r["_hold"], color="0.5", lw=0.9, ls="--", label="H0")
        ax[0].plot(r["_md"], r["_prefix_dip"], color="tab:orange", lw=1.0, label=f"prefix dip ({r['rmse_prefix_dip']:.2f})")
        ax[0].plot(r["_md"], r["_corrected"], color="tab:red", lw=1.1, label=f"corr shift ({r['rmse_corrected']:.2f})")
        ax[0].set_title(
            f"{r['well']} | {r['regime']} | accepted={r['accepted']} shift={r['selected_shift']:.1f} "
            f"rho0={r['rho_initial']:.2f} rhomax={r['rho_max']:.2f}"
        )
        ax[0].set_ylabel("TVT")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.25)

        ax[1].plot(r["_md"], r["_gr_h_smooth"], color="black", lw=1.2, label="GR_h smooth")
        ax[1].plot(r["_md"], rolling_mean_by_md(r["_md"], r["_gr_base"], 32.0), color="tab:orange", lw=1.0, label="GR_type(prefix dip)")
        ax[1].plot(r["_md"], rolling_mean_by_md(r["_md"], r["_gr_corr"], 32.0), color="tab:red", lw=1.0, label="GR_type(corrected)")
        ax[1].set_ylabel("GR smooth")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.25)

        ax[2].plot(r["_shifts"], r["_corr_scores"], color="tab:blue", lw=1.2)
        ax[2].axhline(0.5, color="0.4", ls="--", lw=0.9)
        ax[2].axhline(0.8, color="0.4", ls="--", lw=0.9)
        ax[2].axvline(r["selected_shift"], color="tab:red", lw=1.1)
        ax[2].set_xlabel("constant TVT shift (ft)")
        ax[2].set_ylabel("corr(GR_h, GR_type)")
        ax[2].grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{r['well']}_{r['regime']}_corr_shift.png", dpi=160)
        plt.close(fig)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    wells = discover_wells(Path(cfg.data_dir), cfg.max_wells)
    results = []
    errors = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_well, w, cfg_dict): w for w in wells}
        for i, fut in enumerate(as_completed(futs), 1):
            well, r, err = fut.result()
            if err:
                errors[well] = err
            elif r is not None:
                results.append(r)
            if i % 100 == 0:
                print(f"[corr-shift] {i}/{len(wells)} done results={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)
    plot_examples(results, out_dir, cfg.plot_examples, cfg.seed)
    print(f"[corr-shift] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--jobs", type=int, default=Config.jobs)
    p.add_argument("--stride", type=int, default=Config.stride)
    p.add_argument("--max-wells", type=int, default=Config.max_wells)
    p.add_argument("--tail-ft", type=float, default=Config.tail_ft)
    p.add_argument("--max-visible", type=int, default=Config.max_visible)
    p.add_argument("--rate-clip", type=float, default=Config.rate_clip)
    p.add_argument("--blend-ft", type=float, default=Config.blend_ft)
    p.add_argument("--blend-power", type=float, default=Config.blend_power)
    p.add_argument("--shift-min", type=float, default=Config.shift_min)
    p.add_argument("--shift-max", type=float, default=Config.shift_max)
    p.add_argument("--shift-step", type=float, default=Config.shift_step)
    p.add_argument("--corr-low", type=float, default=Config.corr_low)
    p.add_argument("--corr-high", type=float, default=Config.corr_high)
    p.add_argument("--eps-from-max", type=float, default=Config.eps_from_max)
    p.add_argument("--selection-mode", choices=["near_max", "min_shift_in_band"], default=Config.selection_mode)
    p.add_argument("--smooth-md-ft", type=float, default=Config.smooth_md_ft)
    p.add_argument("--plot-examples", type=int, default=Config.plot_examples)
    p.add_argument("--seed", type=int, default=Config.seed)
    args = p.parse_args()
    run(Config(**vars(args)))


if __name__ == "__main__":
    main()
