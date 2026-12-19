#!/usr/bin/env python3
"""Visualize and compare upward vs downward TVT-anchor breaks in GR periods.

We start from period transitions:
    - repeat_bin in {changed, most_changed}
    - d_delta = delta_cur - delta_prev

The goal is visual, not predictive: isolate what GR does when the TVT-anchor
trajectory moves up versus down after a period-regime break.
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
    out_dir: Path = Path("outputs/break_direction_gr_behavior")
    direction_eps_ft: float = 1.0
    zoom_pad_md: float = 120.0
    smooth_rows: int = 9
    max_wells: int = 8
    max_pairs: int = 8


def smooth_signal(y: np.ndarray, window: int) -> np.ndarray:
    window = max(3, int(window))
    if window % 2 == 0:
        window += 1
    return pd.Series(y).rolling(window, center=True, min_periods=max(2, window // 3)).mean().bfill().ffill().to_numpy(float)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-9 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-9:
        scale = 1.0
    return (x - med) / scale


def build_break_rows(cfg: CFG) -> pd.DataFrame:
    periods = pd.read_csv(cfg.period_rows)
    transitions = pd.read_csv(cfg.transition_rows)
    for c in ["d_delta", "abs_d_delta", "repeat_break_score", "d_gr_mean", "d_gr_range", "d_period_md"]:
        transitions[c] = pd.to_numeric(transitions[c], errors="coerce")
    transitions = transitions[transitions["repeat_bin"].isin(["changed", "most_changed"])].copy()
    transitions = transitions[np.isfinite(transitions["d_delta"]) & (np.abs(transitions["d_delta"]) >= cfg.direction_eps_ft)].copy()
    transitions["break_direction"] = np.where(transitions["d_delta"] > 0, "up", "down")

    key_cols = ["well", "period_type", "period_id"]
    pidx = periods.set_index(key_cols, drop=False)
    rows = []
    for _, tr in transitions.iterrows():
        key = (str(tr["well"]), str(tr["period_type"]), int(tr["period_id"]))
        prev_key = (str(tr["well"]), str(tr["period_type"]), int(tr["prev_period_id"]))
        if key not in pidx.index or prev_key not in pidx.index:
            continue
        cur = pidx.loc[key]
        prev = pidx.loc[prev_key]
        if isinstance(cur, pd.DataFrame):
            cur = cur.iloc[0]
        if isinstance(prev, pd.DataFrame):
            prev = prev.iloc[0]
        row = tr.to_dict()
        for prefix, p in [("prev", prev), ("cur", cur)]:
            for col in [
                "i0",
                "i1",
                "MD0",
                "MD1",
                "MD_mid",
                "gr_mean",
                "gr_std",
                "gr_range",
                "gr_start",
                "gr_end",
                "gr_end_minus_start",
                "period_md",
                "delta_median",
            ]:
                row[f"{prefix}_{col}"] = p[col]
        row["delta_change_per_100md"] = float(row["d_delta"]) / max(float(row["dMD_mid"]), 1e-6) * 100.0
        row["gr_mean_change_per_100md"] = float(row["d_gr_mean"]) / max(float(row["dMD_mid"]), 1e-6) * 100.0
        row["gr_range_change_per_100md"] = float(row["d_gr_range"]) / max(float(row["dMD_mid"]), 1e-6) * 100.0
        rows.append(row)
    return pd.DataFrame(rows)


def choose_well_pairs(breaks: pd.DataFrame, cfg: CFG) -> list[str]:
    counts = breaks.pivot_table(index="well", columns="break_direction", values="period_id", aggfunc="count", fill_value=0)
    for col in ["up", "down"]:
        if col not in counts:
            counts[col] = 0
    counts["both_score"] = np.minimum(counts["up"], counts["down"])
    counts["total"] = counts["up"] + counts["down"]
    return counts.sort_values(["both_score", "total"], ascending=False).head(cfg.max_wells).index.astype(str).tolist()


def select_transitions_for_well(breaks: pd.DataFrame, well: str) -> tuple[pd.Series | None, pd.Series | None]:
    g = breaks[breaks["well"].eq(well)]
    up = g[g["break_direction"].eq("up")].sort_values("abs_d_delta", ascending=False)
    down = g[g["break_direction"].eq("down")].sort_values("abs_d_delta", ascending=False)
    return (up.iloc[0] if len(up) else None, down.iloc[0] if len(down) else None)


def load_horizontal(data_dir: Path, well: str) -> pd.DataFrame | None:
    path = data_dir / f"{well}__horizontal_well.csv"
    if not path.exists():
        return None
    h = pd.read_csv(path)
    if not {"MD", "GR", "TVT", "TVT_input"}.issubset(h.columns):
        return None
    h["TVT_anchor"] = pd.Series(h["TVT_input"]).ffill().bfill().to_numpy(float)
    h["delta"] = h["TVT"].to_numpy(float) - h["TVT_anchor"].to_numpy(float)
    h["GR_smooth"] = smooth_signal(h["GR"].to_numpy(float), 9)
    return h


def plot_transition_panel(ax_gr, ax_delta, h: pd.DataFrame, tr: pd.Series, title: str, cfg: CFG) -> None:
    md0 = float(min(tr["prev_MD0"], tr["cur_MD0"]) - cfg.zoom_pad_md)
    md1 = float(max(tr["prev_MD1"], tr["cur_MD1"]) + cfg.zoom_pad_md)
    z = h[(h["MD"] >= md0) & (h["MD"] <= md1)].copy()
    if z.empty:
        return
    md = z["MD"].to_numpy(float)
    ax_gr.plot(md, z["GR"], color="0.75", lw=0.65, label="GR raw")
    ax_gr.plot(md, z["GR_smooth"], color="black", lw=1.0, label="GR smooth")
    ax_gr.axvspan(float(tr["prev_MD0"]), float(tr["prev_MD1"]), color="#9ecae1", alpha=0.25, label="prev period")
    ax_gr.axvspan(float(tr["cur_MD0"]), float(tr["cur_MD1"]), color="#fdae6b", alpha=0.28, label="cur period")
    color = "#b2182b" if str(tr["break_direction"]) == "up" else "#2166ac"
    ax_gr.set_title(title, color=color)
    ax_gr.set_ylabel("GR")
    ax_gr.text(
        0.01,
        0.95,
        f"dTVT={float(tr['d_delta']):+.2f} ft\n"
        f"break={float(tr['repeat_break_score']):.2f}\n"
        f"dGRmean={float(tr['d_gr_mean']):+.2f}\n"
        f"dGRrange={float(tr['d_gr_range']):+.2f}",
        transform=ax_gr.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
    )
    ax_delta.plot(md, z["delta"], color="#1f77b4", lw=1.0, label="TVT-anchor")
    ax_delta.axhline(0, color="0.25", lw=0.8)
    ax_delta.axvspan(float(tr["prev_MD0"]), float(tr["prev_MD1"]), color="#9ecae1", alpha=0.25)
    ax_delta.axvspan(float(tr["cur_MD0"]), float(tr["cur_MD1"]), color="#fdae6b", alpha=0.28)
    ax_delta.set_ylabel("TVT-anchor")
    ax_delta.set_xlabel("MD")


def plot_zoom_pairs(breaks: pd.DataFrame, cfg: CFG) -> None:
    out_dir = cfg.out_dir / "zoom_pairs"
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = choose_well_pairs(breaks, cfg)
    for well in wells:
        h = load_horizontal(cfg.data_dir, well)
        if h is None:
            continue
        up, down = select_transitions_for_well(breaks, well)
        if up is None and down is None:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(18, 8), constrained_layout=True)
        fig.suptitle(f"{well} rupture direction zooms", fontsize=15)
        if up is not None:
            plot_transition_panel(axes[0, 0], axes[1, 0], h, up, "UP: TVT-anchor increases", cfg)
        else:
            axes[0, 0].set_title("No UP break")
            axes[1, 0].axis("off")
        if down is not None:
            plot_transition_panel(axes[0, 1], axes[1, 1], h, down, "DOWN: TVT-anchor decreases", cfg)
        else:
            axes[0, 1].set_title("No DOWN break")
            axes[1, 1].axis("off")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles[:4], labels[:4], loc="upper right")
        fig.savefig(out_dir / f"{well}_up_down_break_zoom.png", dpi=160)
        plt.close(fig)


def plot_aggregate(breaks: pd.DataFrame, cfg: CFG) -> None:
    out_dir = cfg.out_dir / "aggregate"
    out_dir.mkdir(parents=True, exist_ok=True)
    features = [
        "d_gr_mean",
        "d_gr_range",
        "d_period_md",
        "cur_gr_end_minus_start",
        "gr_mean_change_per_100md",
        "gr_range_change_per_100md",
        "repeat_break_score",
        "abs_d_delta",
    ]
    fig, axes = plt.subplots(len(features), 1, figsize=(12, 3 * len(features)), constrained_layout=True)
    for ax, feat in zip(axes, features):
        data = [
            breaks.loc[breaks["break_direction"].eq("up"), feat].replace([np.inf, -np.inf], np.nan).dropna(),
            breaks.loc[breaks["break_direction"].eq("down"), feat].replace([np.inf, -np.inf], np.nan).dropna(),
        ]
        ax.boxplot(data, tick_labels=["up", "down"], showfliers=False)
        ax.axhline(0, color="0.3", lw=0.7)
        ax.set_title(feat)
    fig.savefig(out_dir / "up_down_break_feature_boxplots.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)
    sc = ax.scatter(
        breaks["d_gr_mean"],
        breaks["d_gr_range"],
        c=np.where(breaks["break_direction"].eq("up"), 1, -1),
        cmap="coolwarm",
        s=8,
        alpha=0.35,
    )
    ax.axhline(0, color="0.3", lw=0.7)
    ax.axvline(0, color="0.3", lw=0.7)
    ax.set_xlabel("d GR mean")
    ax.set_ylabel("d GR range")
    ax.set_title("GR period change by TVT break direction")
    fig.colorbar(sc, ax=ax, label="up=1, down=-1")
    fig.savefig(out_dir / "up_down_dgr_scatter.png", dpi=160)
    plt.close(fig)


def summarize(breaks: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = [
        "d_gr_mean",
        "d_gr_range",
        "d_period_md",
        "cur_gr_end_minus_start",
        "gr_mean_change_per_100md",
        "gr_range_change_per_100md",
        "repeat_break_score",
        "abs_d_delta",
    ]
    rows = []
    for feat in features:
        up = breaks.loc[breaks["break_direction"].eq("up"), feat].to_numpy(float)
        down = breaks.loc[breaks["break_direction"].eq("down"), feat].to_numpy(float)
        up = up[np.isfinite(up)]
        down = down[np.isfinite(down)]
        pooled = np.sqrt(0.5 * (np.nanvar(up) + np.nanvar(down))) if len(up) and len(down) else np.nan
        rows.append(
            {
                "feature": feat,
                "up_mean": float(np.nanmean(up)) if len(up) else np.nan,
                "down_mean": float(np.nanmean(down)) if len(down) else np.nan,
                "up_median": float(np.nanmedian(up)) if len(up) else np.nan,
                "down_median": float(np.nanmedian(down)) if len(down) else np.nan,
                "up_minus_down_mean": float(np.nanmean(up) - np.nanmean(down)) if len(up) and len(down) else np.nan,
                "cohens_d": float((np.nanmean(up) - np.nanmean(down)) / pooled) if np.isfinite(pooled) and pooled > 1e-12 else np.nan,
                "n_up": int(len(up)),
                "n_down": int(len(down)),
            }
        )
    effect = pd.DataFrame(rows).sort_values("cohens_d", key=lambda s: s.abs(), ascending=False)

    by_well = []
    for well, g in breaks.groupby("well"):
        by_well.append(
            {
                "well": well,
                "n_up": int(g["break_direction"].eq("up").sum()),
                "n_down": int(g["break_direction"].eq("down").sum()),
                "median_up_dgr_mean": float(g.loc[g["break_direction"].eq("up"), "d_gr_mean"].median()),
                "median_down_dgr_mean": float(g.loc[g["break_direction"].eq("down"), "d_gr_mean"].median()),
                "median_up_dgr_range": float(g.loc[g["break_direction"].eq("up"), "d_gr_range"].median()),
                "median_down_dgr_range": float(g.loc[g["break_direction"].eq("down"), "d_gr_range"].median()),
            }
        )
    return effect, pd.DataFrame(by_well)


def write_report(breaks: pd.DataFrame, effect: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# Break Direction GR Behavior",
        "",
        "Definitions:",
        "- rupture = transition with repeat_bin in {changed, most_changed}.",
        f"- up = d(TVT-anchor) >= {cfg.direction_eps_ft:g} ft.",
        f"- down = d(TVT-anchor) <= -{cfg.direction_eps_ft:g} ft.",
        "",
        "Counts:",
        f"- up breaks: {int(breaks['break_direction'].eq('up').sum())}",
        f"- down breaks: {int(breaks['break_direction'].eq('down').sum())}",
        "",
        "Largest aggregate differences between up/down breaks:",
        "",
        "```text",
        effect.to_string(index=False),
        "```",
        "",
        "Files:",
        "- `break_direction_rows.csv`: rupture transitions with period metadata.",
        "- `break_direction_feature_effects.csv`: aggregate up/down differences.",
        "- `break_direction_by_well.csv`: per-well up/down summaries.",
        "- `zoom_pairs/*.png`: same-well zooms with up and down ruptures.",
        "- `aggregate/*.png`: global feature comparisons.",
    ]
    (cfg.out_dir / "break_direction_gr_behavior_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    p.add_argument("--period-rows", type=Path, default=CFG.period_rows)
    p.add_argument("--transition-rows", type=Path, default=CFG.transition_rows)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--direction-eps-ft", type=float, default=CFG.direction_eps_ft)
    p.add_argument("--zoom-pad-md", type=float, default=CFG.zoom_pad_md)
    args = p.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        period_rows=args.period_rows,
        transition_rows=args.transition_rows,
        out_dir=args.out_dir,
        direction_eps_ft=args.direction_eps_ft,
        zoom_pad_md=args.zoom_pad_md,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    breaks = build_break_rows(cfg)
    effect, by_well = summarize(breaks)
    breaks.to_csv(cfg.out_dir / "break_direction_rows.csv", index=False)
    effect.to_csv(cfg.out_dir / "break_direction_feature_effects.csv", index=False)
    by_well.to_csv(cfg.out_dir / "break_direction_by_well.csv", index=False)
    plot_zoom_pairs(breaks, cfg)
    plot_aggregate(breaks, cfg)
    write_report(breaks, effect, cfg)
    print(f"[break-direction] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
