#!/usr/bin/env python3
"""Test whether step-like GR movement explains TVT-anchor movement.

The hypothesis tested here is about GR first, not TVT:

    GR_h evolves by steps / plateaus.

Then the question is whether the direction and amplitude of those GR steps
carry information about the movement of

    delta = TVT_true - TVT_anchor.

We use period-level GR quantities already extracted in
``outputs/gr_period_motifs/period_rows.csv``:

    peak_to_peak   periods approximate the upper/envelope behavior.
    trough_to_trough periods approximate the lower/envelope behavior.

For consecutive periods of the same family, we measure:

    d_gr_mean, d_gr_min, d_gr_max, d_gr_mid_level, d_gr_range
    d_delta = delta_cur - delta_prev

and produce aggregate statistics plus visual stair-step diagnostics.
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
    out_dir: Path = Path("outputs/gr_step_movement_vs_tvt_delta")
    max_examples: int = 12
    flat_gr_ft: float = 2.0
    flat_delta_ft: float = 0.75
    min_abs_d_delta_for_direction_ft: float = 1.0


def signed_class(x: float, flat: float) -> str:
    if not np.isfinite(x):
        return "nan"
    if x > flat:
        return "up"
    if x < -flat:
        return "down"
    return "flat"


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


def build_step_rows(periods: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    p = periods.copy()
    num_cols = [
        "period_id",
        "MD_mid",
        "MD0",
        "MD1",
        "delta_median",
        "gr_mean",
        "gr_min",
        "gr_max",
        "gr_range",
        "period_md",
    ]
    for c in num_cols:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    p["gr_mid_level"] = 0.5 * (p["gr_min"] + p["gr_max"])
    rows = []
    for (well, ptype), g in p[p["in_eval_zone"].astype(bool)].groupby(["well", "period_type"]):
        g = g.sort_values("MD_mid").reset_index(drop=True)
        for i in range(1, len(g)):
            prev = g.iloc[i - 1]
            cur = g.iloc[i]
            row = {
                "well": str(well),
                "period_type": str(ptype),
                "prev_period_id": int(prev["period_id"]),
                "period_id": int(cur["period_id"]),
                "MD_prev": float(prev["MD_mid"]),
                "MD_mid": float(cur["MD_mid"]),
                "dMD_mid": float(cur["MD_mid"] - prev["MD_mid"]),
                "delta_prev": float(prev["delta_median"]),
                "delta_cur": float(cur["delta_median"]),
                "d_delta": float(cur["delta_median"] - prev["delta_median"]),
            }
            for c in ["gr_mean", "gr_min", "gr_max", "gr_mid_level", "gr_range", "period_md"]:
                row[f"{c}_prev"] = float(prev[c])
                row[f"{c}_cur"] = float(cur[c])
                row[f"d_{c}"] = float(cur[c] - prev[c])
            row["gr_mean_step"] = signed_class(row["d_gr_mean"], cfg.flat_gr_ft)
            row["gr_mid_step"] = signed_class(row["d_gr_mid_level"], cfg.flat_gr_ft)
            row["gr_max_step"] = signed_class(row["d_gr_max"], cfg.flat_gr_ft)
            row["gr_min_step"] = signed_class(row["d_gr_min"], cfg.flat_gr_ft)
            row["delta_step"] = signed_class(row["d_delta"], cfg.flat_delta_ft)
            row["abs_d_delta"] = abs(row["d_delta"])
            row["abs_d_gr_mean"] = abs(row["d_gr_mean"])
            row["abs_d_gr_mid_level"] = abs(row["d_gr_mid_level"])
            rows.append(row)
    return pd.DataFrame(rows)


def corr(a: pd.Series, b: pd.Series) -> float:
    x = pd.to_numeric(a, errors="coerce").to_numpy(float)
    y = pd.to_numeric(b, errors="coerce").to_numpy(float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5 or np.nanstd(x[m]) < 1e-12 or np.nanstd(y[m]) < 1e-12:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def summarize_steps(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics = []
    for ptype, g in rows.groupby("period_type"):
        for gr_col in ["d_gr_mean", "d_gr_mid_level", "d_gr_max", "d_gr_min", "d_gr_range"]:
            metrics.append(
                {
                    "period_type": ptype,
                    "gr_step_feature": gr_col,
                    "n": int(len(g)),
                    "pearson_with_d_delta": corr(g[gr_col], g["d_delta"]),
                    "spearman_with_d_delta": float(g[[gr_col, "d_delta"]].corr(method="spearman").iloc[0, 1]),
                    "median_abs_gr_step": float(g[gr_col].abs().median()),
                    "median_abs_d_delta": float(g["abs_d_delta"].median()),
                }
            )
    metric_df = pd.DataFrame(metrics)

    ct = (
        rows.pivot_table(
            index=["period_type", "gr_mid_step"],
            columns="delta_step",
            values="d_delta",
            aggfunc="size",
            fill_value=0,
            observed=True,
        )
        .reset_index()
    )
    for c in ["down", "flat", "up"]:
        if c not in ct.columns:
            ct[c] = 0
    total = ct[["down", "flat", "up"]].sum(axis=1).replace(0, np.nan)
    ct["frac_delta_up"] = ct["up"] / total
    ct["frac_delta_down"] = ct["down"] / total
    ct["frac_delta_flat"] = ct["flat"] / total

    well_rows = []
    for well, g in rows.groupby("well"):
        well_rows.append(
            {
                "well": well,
                "n_steps": int(len(g)),
                "corr_d_gr_mid_d_delta": corr(g["d_gr_mid_level"], g["d_delta"]),
                "corr_d_gr_mean_d_delta": corr(g["d_gr_mean"], g["d_delta"]),
                "median_abs_d_delta": float(g["abs_d_delta"].median()),
                "max_abs_delta_step": float(g["abs_d_delta"].max()),
                "frac_delta_flat": float((g["delta_step"] == "flat").mean()),
                "frac_gr_mid_flat": float((g["gr_mid_step"] == "flat").mean()),
            }
        )
    well_df = pd.DataFrame(well_rows).sort_values("max_abs_delta_step", ascending=False)
    return metric_df, ct, well_df


def choose_examples(rows: pd.DataFrame, max_examples: int) -> list[str]:
    well = (
        rows.groupby("well")
        .agg(
            n_steps=("d_delta", "size"),
            max_abs_delta_step=("abs_d_delta", "max"),
            median_abs_d_delta=("abs_d_delta", "median"),
        )
        .reset_index()
    )
    # Mix strong upward/downward and anchor-like wells if available.
    up = (
        rows.groupby("well")["d_delta"]
        .max()
        .sort_values(ascending=False)
        .head(max_examples // 3 + 1)
        .index.tolist()
    )
    down = (
        rows.groupby("well")["d_delta"]
        .min()
        .sort_values(ascending=True)
        .head(max_examples // 3 + 1)
        .index.tolist()
    )
    stable = well.sort_values(["median_abs_d_delta", "n_steps"], ascending=[True, False]).head(max_examples // 3 + 1)[
        "well"
    ].tolist()
    out = []
    for w in up + down + stable:
        if w not in out:
            out.append(w)
    return out[:max_examples]


def plot_well(well: str, h: pd.DataFrame, periods: pd.DataFrame, steps: pd.DataFrame, cfg: CFG) -> None:
    out = cfg.out_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    ev = h[h["eval_zone"] & np.isfinite(h["GR"]) & np.isfinite(h["TVT"])].copy()
    if ev.empty:
        return
    pw = periods[(periods["well"].eq(well)) & periods["in_eval_zone"].astype(bool)].copy()
    sw = steps[steps["well"].eq(well)].copy()
    for c in ["MD_mid", "delta_median", "gr_mean", "gr_min", "gr_max", "gr_range"]:
        if c in pw.columns:
            pw[c] = pd.to_numeric(pw[c], errors="coerce")
    md = ev["MD"].to_numpy(float)
    delta = ev["delta_anchor"].to_numpy(float)
    clim = float(max(np.nanpercentile(np.abs(delta[np.isfinite(delta)]), 95), 4.0))
    norm = plt.Normalize(-clim, clim)
    cmap = "coolwarm"

    fig, axes = plt.subplots(5, 1, figsize=(18, 17), sharex=False, constrained_layout=True)
    fig.suptitle(f"{well} | GR step movement vs TVT-anchor movement", fontsize=15)

    ax = axes[0]
    sc = ax.scatter(md, ev["GR"], c=delta, cmap=cmap, norm=norm, s=7)
    ax.plot(md, ev["GR"], color="0.85", lw=0.4, zorder=0)
    ax.set_ylabel("raw GR_h")
    ax.set_xlim(md.min(), md.max())
    ax.grid(alpha=0.15)

    ax = axes[1]
    ax.plot(md, ev["TVT"], color="black", lw=1.5, label="TVT_true")
    ax.plot(md, ev["TVT_anchor"], color="green", lw=1.1, label="TVT_anchor")
    ax.set_ylabel("TVT")
    ax.set_xlim(md.min(), md.max())
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[2]
    ax.plot(md, delta, color="0.65", lw=0.7, label="row delta")
    ax.axhline(0, color="green", lw=1.0)
    for ptype, color in [("peak_to_peak", "darkred"), ("trough_to_trough", "navy")]:
        gp = pw[pw["period_type"].eq(ptype)]
        ax.step(gp["MD_mid"], gp["delta_median"], where="mid", color=color, lw=1.3, label=f"{ptype} delta")
    ax.set_ylabel("TVT-anchor")
    ax.set_xlim(md.min(), md.max())
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[3]
    for ptype, color in [("peak_to_peak", "darkred"), ("trough_to_trough", "navy")]:
        gp = pw[pw["period_type"].eq(ptype)].copy()
        gp["gr_mid_level"] = 0.5 * (gp["gr_min"] + gp["gr_max"])
        ax.step(gp["MD_mid"], gp["gr_mid_level"], where="mid", color=color, lw=1.3, label=f"{ptype} GR mid-level")
        ax.scatter(gp["MD_mid"], gp["gr_mid_level"], s=np.clip(gp["gr_range"], 8, 70), color=color, alpha=0.35)
    ax.set_ylabel("GR stair level\n(size=GR range)")
    ax.set_xlim(md.min(), md.max())
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[4]
    for ptype, color in [("peak_to_peak", "darkred"), ("trough_to_trough", "navy")]:
        gs = sw[sw["period_type"].eq(ptype)]
        ax.scatter(gs["d_gr_mid_level"], gs["d_delta"], color=color, alpha=0.45, s=18, label=ptype)
    ax.axhline(0, color="0.2", lw=0.8)
    ax.axvline(0, color="0.2", lw=0.8)
    ax.set_xlabel("d GR stair level between periods")
    ax.set_ylabel("d(TVT-anchor)")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    cbar = fig.colorbar(sc, ax=axes[:1], label="TVT_true - TVT_anchor (ft)")
    cbar.ax.axhline(norm(0.0), color="black", lw=0.8)
    fig.savefig(out / f"{well}_gr_step_movement_vs_delta.png", dpi=170)
    plt.close(fig)


def plot_global(rows: pd.DataFrame, metrics: pd.DataFrame, ctab: pd.DataFrame, cfg: CFG) -> None:
    out = cfg.out_dir / "global"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    for ptype, g in rows.groupby("period_type"):
        sample = g.sample(min(len(g), 40000), random_state=42)
        axes[0, 0].scatter(sample["d_gr_mid_level"], sample["d_delta"], s=5, alpha=0.12, label=ptype)
    axes[0, 0].axhline(0, color="0.2", lw=0.8)
    axes[0, 0].axvline(0, color="0.2", lw=0.8)
    axes[0, 0].set_xlabel("d GR mid-level")
    axes[0, 0].set_ylabel("d(TVT-anchor)")
    axes[0, 0].legend()

    m = metrics[metrics["gr_step_feature"].eq("d_gr_mid_level")]
    axes[0, 1].bar(m["period_type"], m["pearson_with_d_delta"])
    axes[0, 1].axhline(0, color="0.2", lw=0.8)
    axes[0, 1].set_ylabel("Pearson corr dGRmid vs dDelta")

    cols = ["down", "flat", "up"]
    plot_ct = ctab.set_index(["period_type", "gr_mid_step"])[cols].reset_index()
    labels = plot_ct["period_type"] + " / GR " + plot_ct["gr_mid_step"]
    bottom = np.zeros(len(plot_ct))
    colors = {"down": "royalblue", "flat": "0.75", "up": "tomato"}
    totals = plot_ct[cols].sum(axis=1).replace(0, np.nan)
    for c in cols:
        vals = plot_ct[c].to_numpy(float) / totals.to_numpy(float)
        axes[1, 0].bar(labels, vals, bottom=bottom, color=colors[c], label=f"delta {c}")
        bottom += np.nan_to_num(vals)
    axes[1, 0].tick_params(axis="x", rotation=35, labelsize=8)
    axes[1, 0].set_ylabel("fraction")
    axes[1, 0].legend()

    rows["abs_d_gr_mid_bin"] = pd.qcut(rows["abs_d_gr_mid_level"], q=6, duplicates="drop")
    b = rows.groupby("abs_d_gr_mid_bin", observed=True).agg(
        median_abs_d_delta=("abs_d_delta", "median"),
        n=("abs_d_delta", "size"),
    )
    axes[1, 1].plot(range(len(b)), b["median_abs_d_delta"], marker="o")
    axes[1, 1].set_xticks(range(len(b)))
    axes[1, 1].set_xticklabels([str(x) for x in b.index], rotation=30, ha="right", fontsize=8)
    axes[1, 1].set_ylabel("median |dDelta|")
    axes[1, 1].set_xlabel("|d GR mid-level| bin")
    fig.savefig(out / "gr_step_movement_global.png", dpi=160)
    plt.close(fig)


def write_report(metrics: pd.DataFrame, ctab: pd.DataFrame, well_summary: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# GR Step Movement vs TVT-Anchor Movement",
        "",
        "This tests the hypothesis that the relevant stair movement is in GR first.",
        "",
        "Feature definitions:",
        "- `d_gr_mid_level = d((GR_min + GR_max) / 2)` between consecutive same-type periods.",
        "- `d_delta = d(TVT_true - TVT_anchor)` between the same periods.",
        "",
        "Correlation summary:",
        "",
        "```text",
        metrics.to_string(index=False),
        "```",
        "",
        "GR step class vs delta step class:",
        "",
        "```text",
        ctab.to_string(index=False),
        "```",
        "",
        "Wells with largest period-level delta movement:",
        "",
        "```text",
        well_summary.head(20).to_string(index=False),
        "```",
    ]
    (cfg.out_dir / "gr_step_movement_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    parser.add_argument("--max-examples", type=int, default=CFG.max_examples)
    parser.add_argument("--wells", type=str, default="")
    args = parser.parse_args()
    cfg = CFG(out_dir=args.out_dir, max_examples=args.max_examples)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    periods = pd.read_csv(cfg.period_rows, dtype={"well": str})
    rows = build_step_rows(periods, cfg)
    metrics, ctab, well_summary = summarize_steps(rows)
    rows.to_csv(cfg.out_dir / "gr_step_movement_rows.csv", index=False)
    metrics.to_csv(cfg.out_dir / "gr_step_movement_metrics.csv", index=False)
    ctab.to_csv(cfg.out_dir / "gr_step_class_crosstab.csv", index=False)
    well_summary.to_csv(cfg.out_dir / "gr_step_movement_well_summary.csv", index=False)
    plot_global(rows, metrics, ctab, cfg)
    wells = [w.strip() for w in args.wells.split(",") if w.strip()] if args.wells else choose_examples(rows, cfg.max_examples)
    for well in wells:
        h = load_horizontal(cfg, well)
        if h is None:
            continue
        plot_well(well, h, periods, rows, cfg)
        print(f"[ok] {well}")
    write_report(metrics, ctab, well_summary, cfg)
    print(f"[gr-step-movement] rows={len(rows)} wrote {cfg.out_dir}")
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
