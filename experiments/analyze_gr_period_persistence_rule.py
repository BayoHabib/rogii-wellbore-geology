#!/usr/bin/env python3
"""Test the GR period persistence rule.

Hypothesis:

1. If the same GR period motif repeats over MD, TVT changes weakly.
2. Once TVT-anchor starts moving up/down, the direction tends to persist until
   a signal-regime break provides evidence to change direction.

This script starts from `analyze_gr_period_motifs.py` outputs. It does not build
new motif windows; it analyzes transitions between successive GR periods.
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
    period_rows: Path = Path("outputs/gr_period_motifs/period_rows.csv")
    out_dir: Path = Path("outputs/gr_period_persistence_rule")
    small_tvt_change_ft: float = 2.0
    direction_eps_ft: float = 1.0
    max_example_wells: int = 12


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-9 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-9:
        scale = 1.0
    return (x - med) / scale


def safe_corr(a: pd.Series | np.ndarray, b: pd.Series | np.ndarray) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    if np.nanstd(x[m]) < 1e-12 or np.nanstd(y[m]) < 1e-12:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def sign_nonzero(x: np.ndarray, eps: float) -> np.ndarray:
    out = np.zeros(len(x), dtype=int)
    out[x > eps] = 1
    out[x < -eps] = -1
    return out


def build_transitions(periods: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    rows = []
    numeric_cols = [
        "MD_mid",
        "delta_median",
        "period_distance_to_anchor",
        "period_distance_to_prev_same_type",
        "gr_mean",
        "gr_range",
        "period_md",
        "d_gr_mean_prev",
        "d_gr_range_prev",
        "d_period_md_prev",
    ]
    for c in numeric_cols:
        periods[c] = pd.to_numeric(periods[c], errors="coerce")
    for (well, ptype), g in periods.sort_values(["well", "period_type", "MD_mid"]).groupby(["well", "period_type"], sort=False):
        g = g.reset_index(drop=True)
        if len(g) < 3:
            continue
        for i in range(1, len(g)):
            prev = g.iloc[i - 1]
            cur = g.iloc[i]
            if not bool(cur.get("in_eval_zone", False)):
                continue
            d_delta = float(cur["delta_median"] - prev["delta_median"])
            abs_d_delta = abs(d_delta)
            row = {
                "well": well,
                "period_type": ptype,
                "prev_period_id": int(prev["period_id"]),
                "period_id": int(cur["period_id"]),
                "MD_prev": float(prev["MD_mid"]),
                "MD_mid": float(cur["MD_mid"]),
                "dMD_mid": float(cur["MD_mid"] - prev["MD_mid"]),
                "delta_prev": float(prev["delta_median"]),
                "delta_cur": float(cur["delta_median"]),
                "d_delta": d_delta,
                "abs_d_delta": abs_d_delta,
                "small_tvt_change": bool(abs_d_delta <= cfg.small_tvt_change_ft),
                "distance_to_anchor": float(cur["period_distance_to_anchor"]),
                "distance_to_prev": float(cur["period_distance_to_prev_same_type"]),
                "abs_d_gr_mean": abs(float(cur["gr_mean"] - prev["gr_mean"])),
                "abs_d_gr_range": abs(float(cur["gr_range"] - prev["gr_range"])),
                "abs_d_period_md": abs(float(cur["period_md"] - prev["period_md"])),
                "d_gr_mean": float(cur["gr_mean"] - prev["gr_mean"]),
                "d_gr_range": float(cur["gr_range"] - prev["gr_range"]),
                "d_period_md": float(cur["period_md"] - prev["period_md"]),
                "cur_deviation_period": bool(cur.get("deviation_period", False)),
                "cur_anchor_good_period": bool(cur.get("anchor_good_period", False)),
            }
            rows.append(row)
    tr = pd.DataFrame(rows)
    if tr.empty:
        return tr

    # A conservative repetition score: low only when shape distance and simple
    # physical summaries all change little. Each term is rank-normalized to avoid
    # a single scale dominating.
    components = ["distance_to_prev", "abs_d_gr_mean", "abs_d_gr_range", "abs_d_period_md"]
    for c in components:
        tr[f"{c}_rank"] = tr[c].rank(pct=True)
    tr["repeat_break_score"] = tr[[f"{c}_rank" for c in components]].mean(axis=1)
    tr["repeat_strength"] = 1.0 - tr["repeat_break_score"]
    tr["drift_sign"] = sign_nonzero(tr["d_delta"].to_numpy(float), cfg.direction_eps_ft)
    tr["prev_drift_sign"] = tr.groupby(["well", "period_type"])["drift_sign"].shift(1).fillna(0).astype(int)
    tr["direction_persists"] = (
        (tr["drift_sign"] != 0)
        & (tr["prev_drift_sign"] != 0)
        & (tr["drift_sign"] == tr["prev_drift_sign"])
    )
    tr["direction_reverses"] = (
        (tr["drift_sign"] != 0)
        & (tr["prev_drift_sign"] != 0)
        & (tr["drift_sign"] == -tr["prev_drift_sign"])
    )
    tr["repeat_bin"] = pd.qcut(
        tr["repeat_break_score"].rank(method="first"),
        q=5,
        labels=["most_repeated", "repeated", "mid", "changed", "most_changed"],
    )
    return tr


def summarize_transitions(tr: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_bin = (
        tr.groupby("repeat_bin", observed=True)
        .agg(
            n=("abs_d_delta", "size"),
            mean_abs_d_delta=("abs_d_delta", "mean"),
            median_abs_d_delta=("abs_d_delta", "median"),
            frac_small_change=("small_tvt_change", "mean"),
            frac_deviation_period=("cur_deviation_period", "mean"),
            mean_repeat_break_score=("repeat_break_score", "mean"),
            direction_persistence_rate=("direction_persists", "mean"),
            direction_reversal_rate=("direction_reverses", "mean"),
        )
        .reset_index()
    )
    rows = []
    for well, g in tr.groupby("well"):
        rows.append(
            {
                "well": well,
                "n_transitions": int(len(g)),
                "median_abs_d_delta": float(g["abs_d_delta"].median()),
                "frac_small_change": float(g["small_tvt_change"].mean()),
                "corr_repeatbreak_abs_d_delta": safe_corr(g["repeat_break_score"], g["abs_d_delta"]),
                "corr_repeatstrength_abs_d_delta": safe_corr(g["repeat_strength"], g["abs_d_delta"]),
                "direction_persistence_rate": float(g["direction_persists"].mean()),
                "direction_reversal_rate": float(g["direction_reverses"].mean()),
                "frac_deviation_period": float(g["cur_deviation_period"].mean()),
            }
        )
    return by_bin, pd.DataFrame(rows)


def choose_examples(well_summary: pd.DataFrame, cfg: CFG) -> list[str]:
    stable = well_summary.sort_values(["frac_small_change", "n_transitions"], ascending=[False, False]).head(3)["well"].tolist()
    informative = well_summary[
        np.isfinite(well_summary["corr_repeatbreak_abs_d_delta"])
    ].sort_values("corr_repeatbreak_abs_d_delta", ascending=False).head(5)["well"].tolist()
    hard = well_summary.sort_values("median_abs_d_delta", ascending=False).head(4)["well"].tolist()
    out = []
    for w in stable + informative + hard:
        if w not in out:
            out.append(w)
    return out[: cfg.max_example_wells]


def plot_well(transitions: pd.DataFrame, well: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    g = transitions[transitions["well"].eq(well)].sort_values(["period_type", "MD_mid"]).copy()
    if g.empty:
        return
    fig, axes = plt.subplots(5, 1, figsize=(18, 14), constrained_layout=True)
    fig.suptitle(f"{well} GR period persistence rule", fontsize=15)

    for ptype, gg in g.groupby("period_type"):
        axes[0].plot(gg["MD_mid"], gg["delta_cur"], marker=".", lw=1.0, label=ptype)
    axes[0].axhline(0, color="0.2", lw=0.8)
    axes[0].set_ylabel("TVT-anchor")
    axes[0].legend(loc="upper right", ncol=2)

    sc = axes[1].scatter(g["MD_mid"], g["abs_d_delta"], c=g["repeat_break_score"], cmap="magma", s=18)
    axes[1].set_ylabel("|d(TVT-anchor)|")
    fig.colorbar(sc, ax=axes[1], label="repeat break score")

    axes[2].plot(g["MD_mid"], g["repeat_strength"], color="#2ca02c", marker=".", lw=0.9, label="repeat strength")
    axes[2].plot(g["MD_mid"], g["repeat_break_score"], color="#d62728", marker=".", lw=0.9, label="break score")
    axes[2].set_ylabel("repeat/break")
    axes[2].legend(loc="upper right", ncol=2)

    axes[3].scatter(g["repeat_break_score"], g["abs_d_delta"], c=g["MD_mid"], cmap="viridis", s=22)
    axes[3].set_xlabel("repeat break score")
    axes[3].set_ylabel("|d(TVT-anchor)|")

    axes[4].plot(g["MD_mid"], robust_z(g["abs_d_gr_mean"].to_numpy(float)), label="z(|d GR mean|)", lw=0.9)
    axes[4].plot(g["MD_mid"], robust_z(g["abs_d_gr_range"].to_numpy(float)), label="z(|d GR range|)", lw=0.9)
    axes[4].plot(g["MD_mid"], robust_z(g["abs_d_period_md"].to_numpy(float)), label="z(|d period MD|)", lw=0.9)
    axes[4].set_ylabel("period changes")
    axes[4].set_xlabel("MD")
    axes[4].legend(loc="upper right", ncol=3)

    fig.savefig(out_dir / f"{well}_period_persistence_rule.png", dpi=160)
    plt.close(fig)


def plot_global(transitions: pd.DataFrame, by_bin: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = transitions.sample(min(len(transitions), 100000), random_state=42)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes[0, 0].scatter(sample["repeat_break_score"], sample["abs_d_delta"], s=4, alpha=0.18)
    axes[0, 0].set_xlabel("repeat break score")
    axes[0, 0].set_ylabel("|d(TVT-anchor)|")

    data = [transitions.loc[transitions["repeat_bin"].eq(b), "abs_d_delta"].dropna() for b in by_bin["repeat_bin"]]
    axes[0, 1].boxplot(data, tick_labels=by_bin["repeat_bin"].astype(str).tolist(), showfliers=False)
    axes[0, 1].tick_params(axis="x", rotation=25)
    axes[0, 1].set_ylabel("|d(TVT-anchor)|")

    axes[1, 0].plot(by_bin["repeat_bin"].astype(str), by_bin["frac_small_change"], marker="o")
    axes[1, 0].tick_params(axis="x", rotation=25)
    axes[1, 0].set_ylabel("frac |dTVT| <= threshold")

    axes[1, 1].plot(by_bin["repeat_bin"].astype(str), by_bin["direction_persistence_rate"], marker="o", label="persist")
    axes[1, 1].plot(by_bin["repeat_bin"].astype(str), by_bin["direction_reversal_rate"], marker="o", label="reverse")
    axes[1, 1].tick_params(axis="x", rotation=25)
    axes[1, 1].set_ylabel("direction rate")
    axes[1, 1].legend()
    fig.savefig(out_dir / "global_period_persistence_rule.png", dpi=160)
    plt.close(fig)


def write_report(by_bin: pd.DataFrame, well_summary: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# GR Period Persistence Rule",
        "",
        "Hypothesis:",
        "- repeated GR period motif => weak TVT variation;",
        "- ongoing up/down drift persists until a signal-regime break.",
        "",
        "Aggregate by repetition/break bin:",
        "",
        "```text",
        by_bin.to_string(index=False),
        "```",
        "",
        "Per-well summary:",
        f"- wells: {len(well_summary)}",
        f"- median frac small TVT change: {well_summary['frac_small_change'].median():.3f}",
        f"- median corr(repeat_break_score, |dTVT|): {well_summary['corr_repeatbreak_abs_d_delta'].median():.3f}",
        f"- median direction persistence rate: {well_summary['direction_persistence_rate'].median():.3f}",
        f"- median direction reversal rate: {well_summary['direction_reversal_rate'].median():.3f}",
        "",
        "Top wells where break score explains |dTVT|:",
        "",
        "```text",
        well_summary.sort_values("corr_repeatbreak_abs_d_delta", ascending=False).head(12).to_string(index=False),
        "```",
        "",
        "Files:",
        "- `period_transition_rows.csv`: transition-level rows.",
        "- `period_persistence_by_bin.csv`: global bin summary.",
        "- `period_persistence_well_summary.csv`: per-well summary.",
        "- `examples/*.png`: intra-well transition figures.",
        "- `global/global_period_persistence_rule.png`: global summary figure.",
    ]
    (cfg.out_dir / "period_persistence_rule_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--period-rows", type=Path, default=CFG.period_rows)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--small-tvt-change-ft", type=float, default=CFG.small_tvt_change_ft)
    p.add_argument("--direction-eps-ft", type=float, default=CFG.direction_eps_ft)
    args = p.parse_args()
    cfg = CFG(
        period_rows=args.period_rows,
        out_dir=args.out_dir,
        small_tvt_change_ft=args.small_tvt_change_ft,
        direction_eps_ft=args.direction_eps_ft,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    periods = pd.read_csv(cfg.period_rows)
    transitions = build_transitions(periods, cfg)
    by_bin, well_summary = summarize_transitions(transitions)
    transitions.to_csv(cfg.out_dir / "period_transition_rows.csv", index=False)
    by_bin.to_csv(cfg.out_dir / "period_persistence_by_bin.csv", index=False)
    well_summary.to_csv(cfg.out_dir / "period_persistence_well_summary.csv", index=False)
    for well in choose_examples(well_summary, cfg):
        plot_well(transitions, well, cfg.out_dir / "examples")
    plot_global(transitions, by_bin, cfg.out_dir / "global")
    write_report(by_bin, well_summary, cfg)
    print(f"[period-persistence] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
