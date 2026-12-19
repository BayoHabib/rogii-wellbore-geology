"""Analyze local GR_min/GR_max band evolution relative to the anchor.

This diagnostic chooses a well close to the anchor, then tracks the local
horizontal GR band:

    band_i = [local_min(GR_h), local_max(GR_h)]

relative to a reference band measured immediately before the anchor:

    band_anchor_ref = [min(GR_h before anchor), max(GR_h before anchor)]

The anchor reference intentionally uses a trailing known window, not a centered
window, so it is deployable. The moving bands shown afterward are descriptive
centered local bands.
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
    out_dir: str = "outputs/gr_band_relative_anchor"
    well: str = "auto"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    plot_known: bool = True


def choose_close_anchor_well(cfg: CFG) -> str:
    metrics_path = Path(cfg.audit_metrics)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing {metrics_path}; run analyze_horizontal_gr_signal.py first or pass --well.")
    per = pd.read_csv(metrics_path)
    per = per.replace([np.inf, -np.inf], np.nan).dropna(subset=["anchor_rmse_eval", "abs_delta_p95"])
    per = per.sort_values(["anchor_rmse_eval", "abs_delta_p95"])
    if per.empty:
        raise RuntimeError("No valid wells in audit metrics")
    return str(per.iloc[0]["well"])


def finite_interp(axis: np.ndarray, y: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.full(len(axis), np.nan, dtype=np.float32)
    m = np.isfinite(axis) & np.isfinite(y)
    if int(m.sum()) < 2:
        out[:] = float(np.nanmedian(y)) if np.isfinite(y).any() else 0.0
        return out
    order = np.argsort(axis[m])
    xp = axis[m][order]
    fp = y[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    out[:] = np.interp(axis, xp, fp, left=fp[0], right=fp[-1])
    return out.astype(np.float32)


def rolling_window_from_md(md: np.ndarray, half_width_md: float) -> int:
    finite = np.asarray(md, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) > 2:
        step = float(np.nanmedian(np.diff(np.sort(finite))))
    else:
        step = 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    win = max(3, int(round((2.0 * float(half_width_md)) / step)) + 1)
    if win % 2 == 0:
        win += 1
    return win


def rolling_min_max(md: np.ndarray, gr: np.ndarray, half_width_md: float) -> tuple[np.ndarray, np.ndarray]:
    win = rolling_window_from_md(md, half_width_md)
    min_periods = max(3, win // 10)
    s = pd.Series(gr)
    gmin = s.rolling(win, center=True, min_periods=min_periods).min().to_numpy(float)
    gmax = s.rolling(win, center=True, min_periods=min_periods).max().to_numpy(float)
    return finite_interp(md, gmin), finite_interp(md, gmax)


def find_anchor(tvt_input: np.ndarray, eval_mask: np.ndarray) -> tuple[int | None, float | None, int | None]:
    eval_pos = np.flatnonzero(eval_mask.astype(bool))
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


def analyze_well(well: str, cfg: CFG) -> tuple[pd.DataFrame, dict[str, Any]]:
    h_path = Path(cfg.data_dir) / f"{well}__horizontal_well.csv"
    if not h_path.exists():
        raise FileNotFoundError(h_path)
    h = pd.read_csv(h_path)
    md = h["MD"].to_numpy(float)
    gr_raw = h["GR"].to_numpy(float)
    gr = finite_interp(md, gr_raw)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(tvt)
    anchor_idx, anchor_tvt, first_eval = find_anchor(tvt_input, eval_mask)
    if anchor_idx is None or anchor_tvt is None:
        raise RuntimeError(f"{well}: no anchor")
    gmin, gmax = rolling_min_max(md, gr, float(cfg.local_half_width_md))
    center = 0.5 * (gmin + gmax)
    width = gmax - gmin

    anchor_md = float(md[anchor_idx])
    ref_mask = (
        np.isfinite(gr_raw)
        & (md <= anchor_md)
        & (md >= anchor_md - float(cfg.anchor_ref_trailing_width_md))
    )
    if int(ref_mask.sum()) < 3:
        ref_mask = np.isfinite(gr_raw) & np.isfinite(tvt_input) & (np.arange(len(h)) <= anchor_idx)
    if int(ref_mask.sum()) < 1:
        raise RuntimeError(f"{well}: no GR in anchor reference window")
    ref_min = float(np.nanmin(gr_raw[ref_mask]))
    ref_max = float(np.nanmax(gr_raw[ref_mask]))
    ref_center = 0.5 * (ref_min + ref_max)
    ref_width = ref_max - ref_min

    band_min_delta = gmin - ref_min
    band_max_delta = gmax - ref_max
    band_center_delta = center - ref_center
    band_width_delta = width - ref_width
    delta_tvt = tvt - float(anchor_tvt)
    known_mask = np.isfinite(tvt_input)

    points = pd.DataFrame(
        {
            "well": well,
            "row": np.arange(len(h), dtype=int),
            "MD": md,
            "GR": gr,
            "GR_raw_missing": ~np.isfinite(gr_raw),
            "TVT": tvt,
            "TVT_input": tvt_input,
            "known_mask": known_mask,
            "eval_mask": eval_mask,
            "anchor_tvt": float(anchor_tvt),
            "delta_tvt_anchor": delta_tvt,
            "GR_min": gmin,
            "GR_max": gmax,
            "GR_center": center,
            "GR_width": width,
            "dGR_min_ref": band_min_delta,
            "dGR_max_ref": band_max_delta,
            "dGR_center_ref": band_center_delta,
            "dGR_width_ref": band_width_delta,
        }
    )
    eval_points = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    summary = {
        "well": well,
        "anchor_idx": int(anchor_idx),
        "first_eval": int(first_eval) if first_eval is not None else -1,
        "anchor_md": anchor_md,
        "anchor_tvt": float(anchor_tvt),
        "anchor_ref_trailing_width_md": float(cfg.anchor_ref_trailing_width_md),
        "anchor_ref_n": int(ref_mask.sum()),
        "anchor_ref_gr_min": ref_min,
        "anchor_ref_gr_max": ref_max,
        "anchor_ref_gr_center": ref_center,
        "anchor_ref_gr_width": ref_width,
        "local_half_width_md": float(cfg.local_half_width_md),
        "eval_n": int(len(eval_points)),
        "eval_tvt_anchor_rmse": float(np.sqrt(np.nanmean(eval_points["delta_tvt_anchor"].to_numpy(float) ** 2))),
        "eval_delta_tvt_p05": float(np.nanpercentile(eval_points["delta_tvt_anchor"], 5)),
        "eval_delta_tvt_p50": float(np.nanmedian(eval_points["delta_tvt_anchor"])),
        "eval_delta_tvt_p95": float(np.nanpercentile(eval_points["delta_tvt_anchor"], 95)),
        "eval_abs_dGR_min_ref_p95": float(np.nanpercentile(np.abs(eval_points["dGR_min_ref"]), 95)),
        "eval_abs_dGR_max_ref_p95": float(np.nanpercentile(np.abs(eval_points["dGR_max_ref"]), 95)),
        "eval_abs_dGR_center_ref_p95": float(np.nanpercentile(np.abs(eval_points["dGR_center_ref"]), 95)),
        "eval_abs_dGR_width_ref_p95": float(np.nanpercentile(np.abs(eval_points["dGR_width_ref"]), 95)),
    }
    return points, summary


def plot(points: pd.DataFrame, summary: dict[str, Any], cfg: CFG, out_dir: Path) -> Path:
    well = str(summary["well"])
    if not cfg.plot_known:
        points = points.loc[points["eval_mask"]].copy()
    md = points["MD"].to_numpy(float)
    anchor_md = float(summary["anchor_md"])
    first_eval_md = float(points.loc[points["row"].eq(summary["first_eval"]), "MD"].iloc[0]) if int(summary["first_eval"]) >= 0 and points["row"].eq(summary["first_eval"]).any() else anchor_md

    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    ax = axes[0]
    ax.plot(md, points["GR"], color="0.35", lw=0.8, label="GR_h")
    ax.fill_between(md, points["GR_min"], points["GR_max"], color="tab:blue", alpha=0.18, label="local [GR_min, GR_max]")
    ax.plot(md, points["GR_min"], color="tab:blue", lw=0.9)
    ax.plot(md, points["GR_max"], color="tab:red", lw=0.9)
    ax.axhline(float(summary["anchor_ref_gr_min"]), color="tab:blue", ls="--", lw=1.0, label="anchor ref min")
    ax.axhline(float(summary["anchor_ref_gr_max"]), color="tab:red", ls="--", lw=1.0, label="anchor ref max")
    ax.axvline(anchor_md, color="0.2", lw=0.9, ls="--", label="anchor MD")
    ax.axvline(first_eval_md, color="0.55", lw=0.8, ls=":", label="first eval")
    ax.set_ylabel("GR")
    ax.set_title(
        f"{well}: local GR band relative to anchor | anchor RMSE={summary['eval_tvt_anchor_rmse']:.2f} ft"
    )
    ax.legend(loc="best", ncol=3, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[1]
    ax.plot(md, points["TVT"], color="black", lw=1.1, label="TVT true")
    ax.plot(md, points["anchor_tvt"], color="tab:green", lw=1.0, label="TVT anchor")
    ax.axvline(anchor_md, color="0.2", lw=0.9, ls="--")
    ax.axvline(first_eval_md, color="0.55", lw=0.8, ls=":")
    ax.set_ylabel("TVT")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[2]
    ax.plot(md, points["delta_tvt_anchor"], color="black", lw=1.0, label="TVT-anchor")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.axhline(2, color="tab:red", lw=0.8, ls="--")
    ax.axhline(-2, color="tab:blue", lw=0.8, ls="--")
    ax.axvline(anchor_md, color="0.2", lw=0.9, ls="--")
    ax.axvline(first_eval_md, color="0.55", lw=0.8, ls=":")
    ax.set_ylabel("TVT-anchor")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[3]
    ax.plot(md, points["dGR_min_ref"], color="tab:blue", lw=0.95, label="GR_min - anchor_ref_min")
    ax.plot(md, points["dGR_max_ref"], color="tab:red", lw=0.95, label="GR_max - anchor_ref_max")
    ax.plot(md, points["dGR_center_ref"], color="tab:purple", lw=0.9, alpha=0.9, label="GR_center - anchor_ref_center")
    ax.plot(md, points["dGR_width_ref"], color="tab:orange", lw=0.9, alpha=0.9, label="GR_width - anchor_ref_width")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.axvline(anchor_md, color="0.2", lw=0.9, ls="--")
    ax.axvline(first_eval_md, color="0.55", lw=0.8, ls=":")
    ax.set_ylabel("GR band relative")
    ax.set_xlabel("MD")
    ax.legend(loc="best", ncol=2, fontsize=8)
    ax.grid(alpha=0.18)
    fig.tight_layout()
    out = out_dir / f"{well}_gr_band_relative_anchor.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--well", default=CFG.well)
    parser.add_argument("--local-half-width-md", type=float, default=CFG.local_half_width_md)
    parser.add_argument("--anchor-ref-trailing-width-md", type=float, default=CFG.anchor_ref_trailing_width_md)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        well=args.well,
        local_half_width_md=args.local_half_width_md,
        anchor_ref_trailing_width_md=args.anchor_ref_trailing_width_md,
        plot_known=not bool(args.eval_only),
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    well = choose_close_anchor_well(cfg) if str(cfg.well).lower() == "auto" else str(cfg.well)
    cfg.well = well
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    points, summary = analyze_well(well, cfg)
    points.to_csv(out_dir / f"{well}_gr_band_points.csv", index=False)
    pd.DataFrame([summary]).to_csv(out_dir / "gr_band_summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig_path = plot(points, summary, cfg, out_dir)
    report = [
        "# GR Band Relative To Anchor",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        f"Figure: `{fig_path.as_posix()}`",
    ]
    (out_dir / "gr_band_relative_anchor_report.md").write_text("\n".join(report), encoding="utf-8")
    print("[gr-band-anchor] summary")
    print(pd.Series(summary).to_string())
    print(f"[gr-band-anchor] wrote {out_dir}")


if __name__ == "__main__":
    main()
