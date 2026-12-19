#!/usr/bin/env python3
"""Visualize upward TVT drift regimes relative to the anchor.

The purpose is qualitative: isolate wells where

    delta(MD) = TVT_true(MD) - TVT_anchor(MD)

drifts upward, then show how that drift aligns with raw GR and period-level GR
dynamics.  This does not try to predict TVT.  It is a visual diagnostic for the
physical interpretation of upward rupture/drift.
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
    out_dir: Path = Path("outputs/upward_drift_regime_visuals")
    max_wells: int = 10
    min_positive_delta_ft: float = 20.0
    min_delta_range_ft: float = 25.0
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


def choose_upward_wells(periods: pd.DataFrame, cfg: CFG) -> list[str]:
    rows = []
    for well, g in periods.groupby("well"):
        ev = g[g["in_eval_zone"].astype(bool)].copy()
        vals = pd.to_numeric(ev["delta_median"], errors="coerce").to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 6:
            continue
        dmax = float(np.nanmax(vals))
        dmin = float(np.nanmin(vals))
        if dmax < cfg.min_positive_delta_ft or dmax - dmin < cfg.min_delta_range_ft:
            continue
        # Focus on upward drift, not only high positive offset.  A large positive
        # slope in period space is the selection signal.
        idx = np.arange(len(vals), dtype=float)
        slope = float(np.polyfit(idx, vals, 1)[0]) if len(vals) >= 3 else 0.0
        rows.append(
            {
                "well": well,
                "max_delta": dmax,
                "min_delta": dmin,
                "delta_range": dmax - dmin,
                "period_slope": slope,
                "n_eval_periods": len(vals),
            }
        )
    s = pd.DataFrame(rows)
    if s.empty:
        return []
    # Prefer wells with strong upward excursions and meaningful positive trend.
    s["score"] = s["max_delta"] + 0.35 * s["delta_range"] + 8.0 * np.maximum(s["period_slope"], 0)
    return s.sort_values("score", ascending=False).head(cfg.max_wells)["well"].tolist()


def find_upward_runs(periods: pd.DataFrame, transitions: pd.DataFrame, well: str) -> pd.DataFrame:
    p = periods[periods["well"].eq(well)].copy()
    t = transitions[transitions["well"].eq(well)].copy()
    if p.empty or t.empty:
        return pd.DataFrame()
    for c in ["MD_mid", "delta_median"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    for c in ["MD_mid", "d_delta", "repeat_break_score"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    # Upward drift periods: positive period-level change after a nontrivial GR
    # change.  This is intentionally broad for visualization.
    up = t[(t["d_delta"] > 0.75) & t["repeat_bin"].isin(["changed", "most_changed", "mid"])].sort_values("MD_mid")
    return up


def robust_color_limit(delta: np.ndarray) -> float:
    x = np.abs(delta[np.isfinite(delta)])
    if len(x) == 0:
        return 10.0
    return float(max(np.nanpercentile(x, 95), 8.0))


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
    up_mask = ddelta_s > np.nanpercentile(ddelta_s[np.isfinite(ddelta_s)], 70) if np.isfinite(ddelta_s).any() else np.zeros_like(ddelta_s, dtype=bool)

    pw = periods[(periods["well"].eq(well)) & periods["in_eval_zone"].astype(bool)].copy()
    for c in ["MD_mid", "delta_median", "gr_mean", "gr_range", "period_md", "period_distance_to_prev_same_type"]:
        if c in pw.columns:
            pw[c] = pd.to_numeric(pw[c], errors="coerce")
    tw = find_upward_runs(periods, transitions, well)
    clim = robust_color_limit(delta)
    norm = plt.Normalize(vmin=-clim, vmax=clim)
    cmap = "coolwarm"

    fig, axes = plt.subplots(4, 1, figsize=(18, 14), sharex=True, constrained_layout=True)
    fig.suptitle(
        f"{well} | upward drift regimes: GR texture, TVT-anchor delta, and period dynamics",
        fontsize=15,
    )

    ax = axes[0]
    ax.plot(md, gr, color="0.82", lw=0.6, zorder=1)
    sc = ax.scatter(md, gr, c=delta, cmap=cmap, norm=norm, s=8, zorder=2)
    if up_mask.any():
        ax.scatter(md[up_mask], gr[up_mask], facecolors="none", edgecolors="black", s=22, lw=0.5, label="fast upward delta")
    for x in tw["MD_mid"].to_numpy(float):
        ax.axvline(x, color="red", lw=0.7, alpha=0.18)
    ax.set_ylabel("GR_h")
    ax.legend(loc="best")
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
        alpha=0.18,
        interpolate=True,
        label="true above anchor",
    )
    ax.fill_between(
        md,
        ev["TVT_anchor"].to_numpy(float),
        ev["TVT"].to_numpy(float),
        where=delta < 0,
        color="royalblue",
        alpha=0.16,
        interpolate=True,
        label="true below anchor",
    )
    ax.set_ylabel("TVT")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[2]
    ax.plot(md, delta, color="0.7", lw=0.7, label="raw delta")
    ax.plot(md, delta_s, color="black", lw=1.5, label="smoothed delta")
    ax.axhline(0, color="green", lw=1.0)
    if up_mask.any():
        ax.scatter(md[up_mask], delta_s[up_mask], color="red", s=12, label="positive drift rate")
    ax.set_ylabel("TVT_true - anchor")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[3]
    if not pw.empty:
        peak = pw[pw["period_type"].eq("peak_to_peak")]
        trough = pw[pw["period_type"].eq("trough_to_trough")]
        ax.scatter(peak["MD_mid"], peak["delta_median"], s=np.clip(peak["gr_range"], 8, 80), c="darkred", alpha=0.45, label="peak periods")
        ax.scatter(trough["MD_mid"], trough["delta_median"], s=np.clip(trough["gr_range"], 8, 80), c="navy", alpha=0.40, label="trough periods")
    if not tw.empty:
        ax.vlines(tw["MD_mid"], ymin=np.nanmin(delta), ymax=np.nanmax(delta), color="red", alpha=0.15, lw=1)
    ax.axhline(0, color="green", lw=1.0)
    ax.set_ylabel("period delta\n(size=GR range)")
    ax.set_xlabel("MD")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    cbar = fig.colorbar(sc, ax=axes[:1], label="TVT_true - TVT_anchor (ft)")
    cbar.ax.axhline(norm(0.0), color="black", lw=0.8)
    fig.savefig(out / f"{well}_upward_drift_visual.png", dpi=170)
    plt.close(fig)

    return {
        "well": well,
        "n_eval_rows": int(len(ev)),
        "delta_min": float(np.nanmin(delta)),
        "delta_max": float(np.nanmax(delta)),
        "delta_range": float(np.nanmax(delta) - np.nanmin(delta)),
        "n_upward_period_transitions": int(len(tw)),
        "max_smoothed_delta": float(np.nanmax(delta_s)),
        "min_smoothed_delta": float(np.nanmin(delta_s)),
    }


def write_report(summary: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# Upward Drift Regime Visuals",
        "",
        "Each figure aligns four views:",
        "- raw GR_h colored by signed `TVT_true - TVT_anchor`;",
        "- TVT_true vs TVT_anchor with positive/negative fill;",
        "- raw and smoothed delta trajectory;",
        "- period-level delta, with marker size proportional to GR range.",
        "",
        "Red vertical markers indicate period transitions with positive `d_delta` in changed/mid regimes.",
        "",
        "Generated wells:",
        "",
        "```text",
        summary.to_string(index=False) if not summary.empty else "<none>",
        "```",
    ]
    (cfg.out_dir / "upward_drift_visual_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wells", type=str, default="")
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    args = parser.parse_args()
    cfg = CFG(max_wells=args.max_wells, out_dir=args.out_dir)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    periods = pd.read_csv(cfg.period_rows, dtype={"well": str})
    transitions = pd.read_csv(cfg.transition_rows, dtype={"well": str})
    wells = [w.strip() for w in args.wells.split(",") if w.strip()] if args.wells else choose_upward_wells(periods, cfg)
    rows = []
    for well in wells:
        h = load_horizontal(cfg, well)
        if h is None:
            print(f"[skip] {well}")
            continue
        summary = plot_well(well, h, periods, transitions, cfg)
        if summary:
            rows.append(summary)
            print(f"[ok] {well}: delta {summary['delta_min']:.1f}..{summary['delta_max']:.1f}")
    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(cfg.out_dir / "upward_drift_visual_summary.csv", index=False)
    write_report(summary_df, cfg)
    print(f"[upward-drift-visuals] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
