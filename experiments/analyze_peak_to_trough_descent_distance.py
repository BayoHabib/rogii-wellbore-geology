#!/usr/bin/env python3
"""Analyze peak->trough descent distance in GR regimes.

Question:
    In calm regimes, is the peak-to-trough movement shorter/smaller, while in
    oscillatory or drifting regimes the peak descends to the trough over a
    non-negligible MD distance?

This script detects GR turning points from each horizontal well, then builds
half-cycle events:

    peak -> next trough   (descending limb)
    trough -> next peak   (ascending limb, kept for comparison)

For each half-cycle it measures:
    - MD distance
    - GR amplitude change
    - slope = dGR / dMD
    - delta(TVT-anchor) at start/end/mid
    - whether the TVT-anchor regime is calm/up/down/oscillatory

Outputs are aggregate tables and visual examples.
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

from analyze_gr_period_motifs import detect_turning_points, fill_nan_axis, smooth_signal


@dataclass
class CFG:
    data_dir: Path = Path("data/raw/rogii-wellbore-geology-prediction/train")
    out_dir: Path = Path("outputs/peak_to_trough_descent_distance")
    smooth_rows: int = 9
    min_event_sep_md: float = 20.0
    min_halfcycle_md: float = 5.0
    max_halfcycle_md: float = 500.0
    calm_abs_delta_ft: float = 5.0
    drift_abs_delta_ft: float = 15.0
    oscillatory_delta_range_ft: float = 20.0
    max_examples: int = 12


def load_wells(data_dir: Path) -> list[str]:
    return sorted(p.name.split("__")[0] for p in data_dir.glob("*__horizontal_well.csv"))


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


def classify_regime(delta_mid: float, delta_range: float, d_delta: float, cfg: CFG) -> str:
    if abs(delta_mid) <= cfg.calm_abs_delta_ft and delta_range <= cfg.calm_abs_delta_ft * 1.5:
        return "calm_anchor"
    if delta_range >= cfg.oscillatory_delta_range_ft and np.isfinite(delta_mid):
        return "oscillatory"
    if delta_mid >= cfg.drift_abs_delta_ft or d_delta >= cfg.calm_abs_delta_ft:
        return "upward"
    if delta_mid <= -cfg.drift_abs_delta_ft or d_delta <= -cfg.calm_abs_delta_ft:
        return "downward"
    return "mixed"


def halfcycles_for_well(well: str, h: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    md = h["MD"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    delta = h["delta_anchor"].to_numpy(float)
    eval_mask = h["eval_zone"].to_numpy(bool)
    gr_f = fill_nan_axis(md, gr)
    gr_s = smooth_signal(gr_f, cfg.smooth_rows)
    events = detect_turning_points(md, gr_s, cfg.min_event_sep_md)
    if len(events) < 2:
        return pd.DataFrame()
    rows = []
    for k in range(len(events) - 1):
        e0 = events.iloc[k]
        e1 = events.iloc[k + 1]
        i0 = int(e0["event_idx"])
        i1 = int(e1["event_idx"])
        if i1 <= i0:
            continue
        md_dist = float(md[i1] - md[i0])
        if md_dist < cfg.min_halfcycle_md or md_dist > cfg.max_halfcycle_md:
            continue
        in_eval_frac = float(np.mean(eval_mask[i0 : i1 + 1]))
        if in_eval_frac < 0.60:
            continue
        gr0 = float(gr_s[i0])
        gr1 = float(gr_s[i1])
        dgr = gr1 - gr0
        delta_seg = delta[i0 : i1 + 1]
        tvt_seg = tvt[i0 : i1 + 1]
        if np.isfinite(delta_seg).sum() < 3:
            continue
        delta_start = float(delta[i0])
        delta_end = float(delta[i1])
        delta_mid = float(np.nanmedian(delta_seg))
        delta_range = float(np.nanmax(delta_seg) - np.nanmin(delta_seg))
        d_delta = delta_end - delta_start
        limb = f"{e0['event_type']}_to_{e1['event_type']}"
        rows.append(
            {
                "well": well,
                "limb": limb,
                "event0_type": str(e0["event_type"]),
                "event1_type": str(e1["event_type"]),
                "i0": i0,
                "i1": i1,
                "MD0": float(md[i0]),
                "MD1": float(md[i1]),
                "MD_mid": float(0.5 * (md[i0] + md[i1])),
                "md_distance": md_dist,
                "GR0_smooth": gr0,
                "GR1_smooth": gr1,
                "dGR_smooth": float(dgr),
                "abs_dGR_smooth": float(abs(dgr)),
                "gr_slope": float(dgr / md_dist),
                "delta_start": delta_start,
                "delta_end": delta_end,
                "delta_mid": delta_mid,
                "delta_range": delta_range,
                "d_delta": float(d_delta),
                "tvt_start": float(tvt[i0]),
                "tvt_end": float(tvt[i1]),
                "d_tvt": float(tvt[i1] - tvt[i0]),
                "regime": classify_regime(delta_mid, delta_range, d_delta, cfg),
            }
        )
    return pd.DataFrame(rows)


def build_rows(cfg: CFG) -> pd.DataFrame:
    out = []
    for well in load_wells(cfg.data_dir):
        h = load_horizontal(cfg, well)
        if h is None:
            continue
        rows = halfcycles_for_well(well, h, cfg)
        if not rows.empty:
            out.append(rows)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def summarize(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_regime = (
        rows.groupby(["limb", "regime"], observed=True)
        .agg(
            n=("md_distance", "size"),
            median_md_distance=("md_distance", "median"),
            p75_md_distance=("md_distance", lambda s: float(np.nanpercentile(s, 75))),
            p90_md_distance=("md_distance", lambda s: float(np.nanpercentile(s, 90))),
            median_abs_dGR=("abs_dGR_smooth", "median"),
            median_abs_slope=("gr_slope", lambda s: float(np.nanmedian(np.abs(s)))),
            median_delta_range=("delta_range", "median"),
            median_abs_d_delta=("d_delta", lambda s: float(np.nanmedian(np.abs(s)))),
        )
        .reset_index()
    )
    by_well = (
        rows.groupby("well", observed=True)
        .agg(
            n=("md_distance", "size"),
            median_peak_to_trough_md=("md_distance", lambda s: float(np.nanmedian(s))),
            max_peak_to_trough_md=("md_distance", "max"),
            median_delta_range=("delta_range", "median"),
            max_abs_delta_mid=("delta_mid", lambda s: float(np.nanmax(np.abs(s)))),
            frac_oscillatory=("regime", lambda s: float(np.mean(s == "oscillatory"))),
            frac_calm=("regime", lambda s: float(np.mean(s == "calm_anchor"))),
        )
        .reset_index()
        .sort_values(["frac_oscillatory", "max_peak_to_trough_md"], ascending=False)
    )
    return by_regime, by_well


def choose_examples(rows: pd.DataFrame, cfg: CFG) -> list[str]:
    by_well = (
        rows.groupby("well")
        .agg(
            n=("md_distance", "size"),
            max_md=("md_distance", "max"),
            med_md=("md_distance", "median"),
            max_abs_delta=("delta_mid", lambda s: float(np.nanmax(np.abs(s)))),
            frac_calm=("regime", lambda s: float(np.mean(s == "calm_anchor"))),
            frac_osc=("regime", lambda s: float(np.mean(s == "oscillatory"))),
        )
        .reset_index()
    )
    oscillatory = by_well.sort_values(["frac_osc", "max_md"], ascending=False).head(4)["well"].tolist()
    calm = by_well.sort_values(["frac_calm", "med_md"], ascending=[False, True]).head(4)["well"].tolist()
    long = by_well.sort_values("max_md", ascending=False).head(4)["well"].tolist()
    out = []
    for w in oscillatory + calm + long:
        if w not in out:
            out.append(w)
    return out[: cfg.max_examples]


def plot_global(rows: pd.DataFrame, by_regime: pd.DataFrame, cfg: CFG) -> None:
    out = cfg.out_dir / "global"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    focus = rows[rows["limb"].eq("peak_to_trough")]
    order = ["calm_anchor", "mixed", "upward", "downward", "oscillatory"]
    data = [focus.loc[focus["regime"].eq(r), "md_distance"].dropna() for r in order if focus["regime"].eq(r).any()]
    labels = [r for r in order if focus["regime"].eq(r).any()]
    axes[0, 0].boxplot(data, labels=labels, showfliers=False)
    axes[0, 0].tick_params(axis="x", rotation=25)
    axes[0, 0].set_ylabel("peak->trough MD distance")

    for reg, g in focus.groupby("regime"):
        sample = g.sample(min(len(g), 25000), random_state=42)
        axes[0, 1].scatter(sample["md_distance"], sample["abs_dGR_smooth"], s=6, alpha=0.18, label=reg)
    axes[0, 1].set_xlabel("peak->trough MD distance")
    axes[0, 1].set_ylabel("|dGR|")
    axes[0, 1].legend(markerscale=2, fontsize=8)

    b = by_regime[by_regime["limb"].eq("peak_to_trough")].set_index("regime").reindex(order).dropna(how="all")
    axes[1, 0].bar(b.index, b["median_md_distance"])
    axes[1, 0].tick_params(axis="x", rotation=25)
    axes[1, 0].set_ylabel("median peak->trough MD distance")

    axes[1, 1].scatter(focus["md_distance"], focus["delta_range"], s=5, alpha=0.12)
    axes[1, 1].set_xlabel("peak->trough MD distance")
    axes[1, 1].set_ylabel("delta range over limb")
    fig.savefig(out / "peak_to_trough_distance_global.png", dpi=160)
    plt.close(fig)


def plot_well(well: str, rows: pd.DataFrame, cfg: CFG) -> None:
    h = load_horizontal(cfg, well)
    if h is None:
        return
    out = cfg.out_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    hw = h[h["eval_zone"] & np.isfinite(h["GR"]) & np.isfinite(h["TVT"])].copy()
    rw = rows[rows["well"].eq(well)].copy()
    if hw.empty or rw.empty:
        return
    md = hw["MD"].to_numpy(float)
    delta = hw["delta_anchor"].to_numpy(float)
    clim = float(max(np.nanpercentile(np.abs(delta[np.isfinite(delta)]), 95), 4.0))
    norm = plt.Normalize(-clim, clim)
    colors = {
        "calm_anchor": "green",
        "mixed": "0.55",
        "upward": "tomato",
        "downward": "royalblue",
        "oscillatory": "purple",
    }
    fig, axes = plt.subplots(4, 1, figsize=(18, 14), sharex=True, constrained_layout=True)
    fig.suptitle(f"{well} | peak->trough MD distance and GR half-cycle regimes", fontsize=15)

    ax = axes[0]
    sc = ax.scatter(md, hw["GR"], c=delta, cmap="coolwarm", norm=norm, s=6)
    ax.plot(md, hw["GR"], color="0.85", lw=0.4, zorder=0)
    for _, r in rw[rw["limb"].eq("peak_to_trough")].iterrows():
        ax.axvspan(r["MD0"], r["MD1"], color=colors.get(r["regime"], "0.6"), alpha=0.10)
    ax.set_ylabel("GR_h")
    ax.grid(alpha=0.15)

    ax = axes[1]
    ax.plot(md, hw["TVT"], color="black", lw=1.5, label="TVT_true")
    ax.plot(md, hw["TVT_anchor"], color="green", lw=1.1, label="TVT_anchor")
    ax.set_ylabel("TVT")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[2]
    ax.plot(md, delta, color="0.65", lw=0.8, label="delta")
    ax.axhline(0, color="green", lw=1.0)
    for _, r in rw[rw["limb"].eq("peak_to_trough")].iterrows():
        ax.hlines(r["delta_mid"], r["MD0"], r["MD1"], color=colors.get(r["regime"], "0.6"), lw=2.0, alpha=0.65)
    ax.set_ylabel("TVT-anchor")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[3]
    p2t = rw[rw["limb"].eq("peak_to_trough")].copy()
    for reg, g in p2t.groupby("regime"):
        ax.scatter(g["MD_mid"], g["md_distance"], s=np.clip(g["abs_dGR_smooth"] * 2, 12, 120), color=colors.get(reg, "0.6"), alpha=0.55, label=reg)
    ax.set_ylabel("peak->trough MD distance\n(size=|dGR|)")
    ax.set_xlabel("MD")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)
    fig.colorbar(sc, ax=axes[:1], label="TVT_true - TVT_anchor (ft)")
    fig.savefig(out / f"{well}_peak_to_trough_distance.png", dpi=170)
    plt.close(fig)


def write_report(by_regime: pd.DataFrame, by_well: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# Peak-to-Trough Descent Distance",
        "",
        "This tests whether peak->trough GR descents cover larger MD distances in oscillatory/drifting regimes than in calm anchor-safe regimes.",
        "",
        "Summary by limb and regime:",
        "",
        "```text",
        by_regime.to_string(index=False) if not by_regime.empty else "<empty>",
        "```",
        "",
        "Well summary:",
        "",
        "```text",
        by_well.head(30).to_string(index=False) if not by_well.empty else "<empty>",
        "```",
    ]
    (cfg.out_dir / "peak_to_trough_distance_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    parser.add_argument("--max-examples", type=int, default=CFG.max_examples)
    parser.add_argument("--wells", type=str, default="")
    parser.add_argument("--min-event-sep-md", type=float, default=CFG.min_event_sep_md)
    parser.add_argument("--smooth-rows", type=int, default=CFG.smooth_rows)
    args = parser.parse_args()
    cfg = CFG(
        out_dir=args.out_dir,
        max_examples=args.max_examples,
        min_event_sep_md=args.min_event_sep_md,
        smooth_rows=args.smooth_rows,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(cfg)
    by_regime, by_well = summarize(rows)
    rows.to_csv(cfg.out_dir / "peak_to_trough_halfcycle_rows.csv", index=False)
    by_regime.to_csv(cfg.out_dir / "peak_to_trough_by_regime.csv", index=False)
    by_well.to_csv(cfg.out_dir / "peak_to_trough_by_well.csv", index=False)
    plot_global(rows, by_regime, cfg)
    wells = [w.strip() for w in args.wells.split(",") if w.strip()] if args.wells else choose_examples(rows, cfg)
    for well in wells:
        plot_well(well, rows, cfg)
        print(f"[ok] {well}")
    write_report(by_regime, by_well, cfg)
    print(f"[peak-trough-distance] rows={len(rows)} wrote {cfg.out_dir}")
    print(by_regime[by_regime["limb"].eq("peak_to_trough")].to_string(index=False))


if __name__ == "__main__":
    main()
