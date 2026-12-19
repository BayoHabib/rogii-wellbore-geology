#!/usr/bin/env python3
"""Visualize wells where the anchor is already a good TVT explanation.

This mirrors the upward/downward drift visual diagnostics, but selects wells
whose eval-zone delta remains close to zero:

    delta(MD) = TVT_true(MD) - TVT_anchor(MD)

The goal is to visually contrast anchor-safe GR texture with upward/downward
drift regimes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class CFG:
    data_dir: Path = Path("data/raw/rogii-wellbore-geology-prediction/train")
    period_rows: Path = Path("outputs/gr_period_motifs/period_rows.csv")
    transition_rows: Path = Path("outputs/gr_period_persistence_rule/period_transition_rows.csv")
    out_dir: Path = Path("outputs/anchor_safe_regime_visuals")
    max_wells: int = 10
    max_abs_delta_ft: float = 5.0
    max_delta_range_ft: float = 8.0
    smooth_rows: int = 21


def load_horizontal(cfg: CFG, well: str) -> pd.DataFrame | None:
    path = cfg.data_dir / f"{well}__horizontal_well.csv"
    if not path.exists():
        return None
    h = pd.read_csv(path)
    if not {"MD", "GR", "TVT", "TVT_input"}.issubset(h.columns):
        return None
    h["TVT_anchor"] = pd.Series(h["TVT_input"]).ffill().bfill().to_numpy(float)
    h["delta_anchor"] = h["TVT"].to_numpy(float) - h["TVT_anchor"].to_numpy(float)
    h["eval_zone"] = ~np.isfinite(h["TVT_input"].to_numpy(float))
    return h


def smooth(y: np.ndarray, window: int) -> np.ndarray:
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    return (
        pd.Series(y)
        .rolling(window, center=True, min_periods=max(2, window // 4))
        .mean()
        .bfill()
        .ffill()
        .to_numpy(float)
    )


def choose_anchor_safe_wells(periods: pd.DataFrame, cfg: CFG) -> list[str]:
    rows = []
    for well, g in periods.groupby("well"):
        h = load_horizontal(cfg, str(well))
        if h is None:
            continue
        hev = h[h["eval_zone"] & np.isfinite(h["delta_anchor"])]
        if len(hev) < 50:
            continue
        raw_delta = hev["delta_anchor"].to_numpy(float)
        raw_max_abs = float(np.nanmax(np.abs(raw_delta)))
        raw_range = float(np.nanmax(raw_delta) - np.nanmin(raw_delta))
        if raw_max_abs > cfg.max_abs_delta_ft or raw_range > cfg.max_delta_range_ft:
            continue
        ev = g[g["in_eval_zone"].astype(bool)].copy()
        vals = pd.to_numeric(ev["delta_median"], errors="coerce").to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 6:
            continue
        max_abs = float(np.nanmax(np.abs(vals)))
        d_range = float(np.nanmax(vals) - np.nanmin(vals))
        med_abs = float(np.nanmedian(np.abs(vals)))
        if max_abs > cfg.max_abs_delta_ft or d_range > cfg.max_delta_range_ft:
            continue
        rows.append(
            {
                "well": well,
                "max_abs_delta": max_abs,
                "delta_range": d_range,
                "median_abs_delta": med_abs,
                "raw_max_abs_delta": raw_max_abs,
                "raw_delta_range": raw_range,
                "n_eval_periods": int(len(vals)),
            }
        )
    s = pd.DataFrame(rows)
    if s.empty:
        return []
    # Prefer non-trivial wells with many periods, while still anchor-safe.
    return (
        s.sort_values(["median_abs_delta", "n_eval_periods"], ascending=[True, False])
        .head(cfg.max_wells)["well"]
        .tolist()
    )


def robust_color_limit(delta: np.ndarray) -> float:
    x = np.abs(delta[np.isfinite(delta)])
    if len(x) == 0:
        return 4.0
    return float(max(np.nanpercentile(x, 95), 2.0))


def plot_well(well: str, h: pd.DataFrame, periods: pd.DataFrame, transitions: pd.DataFrame, cfg: CFG) -> dict:
    out = cfg.out_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    ev = h[h["eval_zone"] & np.isfinite(h["GR"]) & np.isfinite(h["TVT"])].copy()
    if ev.empty:
        return {}
    md = ev["MD"].to_numpy(float)
    gr = ev["GR"].to_numpy(float)
    delta = ev["delta_anchor"].to_numpy(float)
    delta_s = smooth(delta, cfg.smooth_rows)
    ddelta_s = np.gradient(delta_s, md) if len(md) > 2 else np.zeros_like(delta_s)

    pw = periods[(periods["well"].eq(well)) & periods["in_eval_zone"].astype(bool)].copy()
    for c in ["MD_mid", "delta_median", "gr_mean", "gr_range", "period_md", "period_distance_to_prev_same_type"]:
        if c in pw.columns:
            pw[c] = pd.to_numeric(pw[c], errors="coerce")
    tw = transitions[transitions["well"].eq(well)].copy()
    for c in ["MD_mid", "d_delta", "repeat_break_score"]:
        if c in tw.columns:
            tw[c] = pd.to_numeric(tw[c], errors="coerce")
    # Mark small transitions too, but faintly, to see that the stable regime
    # still has internal texture events without meaningful TVT drift.
    stable_events = tw[(tw["abs_d_delta"] <= 0.75) & tw["repeat_bin"].isin(["most_repeated", "repeated", "mid"])]

    clim = robust_color_limit(delta)
    norm = plt.Normalize(vmin=-clim, vmax=clim)
    cmap = "coolwarm"

    fig, axes = plt.subplots(4, 1, figsize=(18, 14), sharex=True, constrained_layout=True)
    fig.suptitle(
        f"{well} | anchor-safe regime: GR texture with TVT remaining near anchor",
        fontsize=15,
    )

    ax = axes[0]
    ax.plot(md, gr, color="0.82", lw=0.6, zorder=1)
    sc = ax.scatter(md, gr, c=delta, cmap=cmap, norm=norm, s=8, zorder=2)
    for x in stable_events["MD_mid"].to_numpy(float):
        ax.axvline(x, color="0.25", lw=0.5, alpha=0.08)
    ax.set_ylabel("GR_h")
    ax.grid(alpha=0.15)

    ax = axes[1]
    ax.plot(md, ev["TVT"].to_numpy(float), color="black", lw=1.6, label="TVT_true")
    ax.plot(md, ev["TVT_anchor"].to_numpy(float), color="green", lw=1.2, label="TVT_anchor")
    ax.fill_between(
        md,
        ev["TVT_anchor"].to_numpy(float),
        ev["TVT"].to_numpy(float),
        where=delta >= 0,
        color="tomato",
        alpha=0.12,
        interpolate=True,
        label="true above anchor",
    )
    ax.fill_between(
        md,
        ev["TVT_anchor"].to_numpy(float),
        ev["TVT"].to_numpy(float),
        where=delta < 0,
        color="royalblue",
        alpha=0.12,
        interpolate=True,
        label="true below anchor",
    )
    ax.set_ylabel("TVT")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[2]
    ax.plot(md, delta, color="0.72", lw=0.7, label="raw delta")
    ax.plot(md, delta_s, color="black", lw=1.5, label="smoothed delta")
    ax.axhline(0, color="green", lw=1.0)
    ax.fill_between(md, -2.0, 2.0, color="green", alpha=0.07, label="+/-2 ft band")
    ax.set_ylabel("TVT_true - anchor")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[3]
    if not pw.empty:
        peak = pw[pw["period_type"].eq("peak_to_peak")]
        trough = pw[pw["period_type"].eq("trough_to_trough")]
        ax.scatter(peak["MD_mid"], peak["delta_median"], s=np.clip(peak["gr_range"], 8, 80), c="darkred", alpha=0.45, label="peak periods")
        ax.scatter(trough["MD_mid"], trough["delta_median"], s=np.clip(trough["gr_range"], 8, 80), c="navy", alpha=0.40, label="trough periods")
    ax.axhline(0, color="green", lw=1.0)
    ax.fill_between([md.min(), md.max()], -2.0, 2.0, color="green", alpha=0.07)
    ax.set_ylabel("period delta\n(size=GR range)")
    ax.set_xlabel("MD")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    cbar = fig.colorbar(sc, ax=axes[:1], label="TVT_true - TVT_anchor (ft)")
    cbar.ax.axhline(norm(0.0), color="black", lw=0.8)
    fig.savefig(out / f"{well}_anchor_safe_visual.png", dpi=170)
    plt.close(fig)

    return {
        "well": well,
        "n_eval_rows": int(len(ev)),
        "delta_min": float(np.nanmin(delta)),
        "delta_max": float(np.nanmax(delta)),
        "delta_range": float(np.nanmax(delta) - np.nanmin(delta)),
        "max_abs_delta": float(np.nanmax(np.abs(delta))),
        "median_abs_delta": float(np.nanmedian(np.abs(delta))),
        "delta_slope_abs_p95": float(np.nanpercentile(np.abs(ddelta_s[np.isfinite(ddelta_s)]), 95)),
        "n_stable_period_transitions": int(len(stable_events)),
    }


def write_report(summary: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# Anchor-Safe Regime Visuals",
        "",
        "These figures mirror the upward/downward diagnostics, but select wells where eval-zone `TVT_true - TVT_anchor` stays close to zero.",
        "",
        "The important contrast is that GR can remain textured and period-rich while the TVT trajectory stays on anchor.",
        "",
        "Generated wells:",
        "",
        "```text",
        summary.to_string(index=False) if not summary.empty else "<none>",
        "```",
    ]
    (cfg.out_dir / "anchor_safe_visual_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wells", type=str, default="")
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    parser.add_argument("--max-abs-delta-ft", type=float, default=CFG.max_abs_delta_ft)
    parser.add_argument("--max-delta-range-ft", type=float, default=CFG.max_delta_range_ft)
    args = parser.parse_args()
    cfg = CFG(
        max_wells=args.max_wells,
        out_dir=args.out_dir,
        max_abs_delta_ft=args.max_abs_delta_ft,
        max_delta_range_ft=args.max_delta_range_ft,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    periods = pd.read_csv(cfg.period_rows, dtype={"well": str})
    transitions = pd.read_csv(cfg.transition_rows, dtype={"well": str})
    wells = [w.strip() for w in args.wells.split(",") if w.strip()] if args.wells else choose_anchor_safe_wells(periods, cfg)
    rows = []
    for well in wells:
        h = load_horizontal(cfg, well)
        if h is None:
            print(f"[skip] {well}")
            continue
        summary = plot_well(well, h, periods, transitions, cfg)
        if summary:
            rows.append(summary)
            print(f"[ok] {well}: delta {summary['delta_min']:.2f}..{summary['delta_max']:.2f}")
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(cfg.out_dir / "anchor_safe_visual_summary.csv", index=False)
    write_report(summary_df, cfg)
    print(f"[anchor-safe-visuals] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
