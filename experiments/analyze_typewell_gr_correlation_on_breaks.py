#!/usr/bin/env python3
"""Analyze GR_h/typewell correlation when GR period motifs break.

The persistence analysis showed:
    repeated GR period -> small TVT movement
    changed GR period  -> larger TVT movement / drift persistence

This script asks whether the typewell becomes more informative specifically in
the changed regimes. For each current GR period transition, it compares the
horizontal GR segment with typewell GR read at:

1. TVT_true(md): oracle geological position, available only in train.
2. TVT_anchor(md): anchor interpretation.

If typewell should be consulted after a regime break, the oracle typewell
correlation should improve relative to anchor in changed/most_changed bins.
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
    out_dir: Path = Path("outputs/typewell_gr_correlation_on_breaks")
    resample_n: int = 128
    min_points: int = 12
    max_example_wells: int = 12


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-9 else np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-9:
        scale = 1.0
    return (x - med) / scale


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return np.nan
    if np.nanstd(x[m]) < 1e-12 or np.nanstd(y[m]) < 1e-12:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1])


def interp_typewell_gr(tvt_query: np.ndarray, tw: pd.DataFrame) -> np.ndarray:
    tvt = tw["TVT"].to_numpy(float)
    gr = tw["GR"].to_numpy(float)
    m = np.isfinite(tvt) & np.isfinite(gr)
    if m.sum() < 2:
        return np.full_like(tvt_query, np.nan, dtype=float)
    order = np.argsort(tvt[m])
    xp = tvt[m][order]
    fp = gr[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    return np.interp(tvt_query, xp, fp, left=np.nan, right=np.nan)


def resample_by_u(values: np.ndarray, n: int) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.full(n, np.nan, dtype=float)
    x = np.linspace(0.0, 1.0, len(v))
    target = np.linspace(0.0, 1.0, n)
    return np.interp(target, x[ok], v[ok])


def analyze_segment(
    well: str,
    period: pd.Series,
    transition: pd.Series,
    h_cache: dict[str, pd.DataFrame],
    tw_cache: dict[str, pd.DataFrame],
    cfg: CFG,
) -> dict | None:
    h = h_cache.get(well)
    if h is None:
        path = cfg.data_dir / f"{well}__horizontal_well.csv"
        if not path.exists():
            return None
        h = pd.read_csv(path)
        h_cache[well] = h
    tw = tw_cache.get(well)
    if tw is None:
        path = cfg.data_dir / f"{well}__typewell.csv"
        if not path.exists():
            return None
        tw = pd.read_csv(path)
        tw_cache[well] = tw

    i0 = int(period["i0"])
    i1 = int(period["i1"])
    if i1 <= i0 or i0 < 0 or i1 >= len(h):
        return None
    seg = h.iloc[i0 : i1 + 1].copy()
    if len(seg) < cfg.min_points:
        return None
    if not {"GR", "TVT", "TVT_input"}.issubset(seg.columns):
        return None
    gr_h = seg["GR"].to_numpy(float)
    tvt_true = seg["TVT"].to_numpy(float)
    anchor = pd.Series(h["TVT_input"]).ffill().bfill().iloc[i0 : i1 + 1].to_numpy(float)
    if np.isfinite(gr_h).sum() < cfg.min_points or np.isfinite(tvt_true).sum() < cfg.min_points:
        return None

    gr_tw_true = interp_typewell_gr(tvt_true, tw)
    gr_tw_anchor = interp_typewell_gr(anchor, tw)
    h_r = resample_by_u(gr_h, cfg.resample_n)
    true_r = resample_by_u(gr_tw_true, cfg.resample_n)
    anchor_r = resample_by_u(gr_tw_anchor, cfg.resample_n)

    corr_true = safe_corr(robust_z(h_r), robust_z(true_r))
    corr_anchor = safe_corr(robust_z(h_r), robust_z(anchor_r))
    mse_true = float(np.nanmean((robust_z(h_r) - robust_z(true_r)) ** 2)) if np.isfinite(true_r).sum() >= 5 else np.nan
    mse_anchor = float(np.nanmean((robust_z(h_r) - robust_z(anchor_r)) ** 2)) if np.isfinite(anchor_r).sum() >= 5 else np.nan

    return {
        "well": well,
        "period_type": str(period["period_type"]),
        "period_id": int(period["period_id"]),
        "MD0": float(period["MD0"]),
        "MD1": float(period["MD1"]),
        "MD_mid": float(period["MD_mid"]),
        "repeat_bin": str(transition["repeat_bin"]),
        "repeat_break_score": float(transition["repeat_break_score"]),
        "repeat_strength": float(transition["repeat_strength"]),
        "delta_median": float(period["delta_median"]),
        "abs_delta_median": float(period["abs_delta_median"]),
        "d_delta": float(transition["d_delta"]),
        "abs_d_delta": float(transition["abs_d_delta"]),
        "corr_h_typewell_true": corr_true,
        "corr_h_typewell_anchor": corr_anchor,
        "corr_true_minus_anchor": corr_true - corr_anchor if np.isfinite(corr_true) and np.isfinite(corr_anchor) else np.nan,
        "mse_h_typewell_true": mse_true,
        "mse_h_typewell_anchor": mse_anchor,
        "mse_anchor_minus_true": mse_anchor - mse_true if np.isfinite(mse_true) and np.isfinite(mse_anchor) else np.nan,
        "n_points": int(len(seg)),
    }


def build_correlation_rows(cfg: CFG) -> pd.DataFrame:
    periods = pd.read_csv(cfg.period_rows)
    transitions = pd.read_csv(cfg.transition_rows)
    key_cols = ["well", "period_type", "period_id"]
    periods_idx = periods.set_index(key_cols, drop=False)
    h_cache: dict[str, pd.DataFrame] = {}
    tw_cache: dict[str, pd.DataFrame] = {}
    rows = []
    for _, tr in transitions.iterrows():
        key = (str(tr["well"]), str(tr["period_type"]), int(tr["period_id"]))
        if key not in periods_idx.index:
            continue
        period = periods_idx.loc[key]
        if isinstance(period, pd.DataFrame):
            period = period.iloc[0]
        row = analyze_segment(str(tr["well"]), period, tr, h_cache, tw_cache, cfg)
        if row is not None:
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    def finite_frac_positive(x: pd.Series | np.ndarray) -> float:
        arr = np.asarray(x, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            return np.nan
        return float(np.mean(arr > 0))

    by_bin = (
        rows.groupby("repeat_bin", observed=True)
        .agg(
            n=("corr_h_typewell_true", "size"),
            mean_corr_true=("corr_h_typewell_true", "mean"),
            mean_corr_anchor=("corr_h_typewell_anchor", "mean"),
            median_corr_true=("corr_h_typewell_true", "median"),
            median_corr_anchor=("corr_h_typewell_anchor", "median"),
            median_corr_true_minus_anchor=("corr_true_minus_anchor", "median"),
            frac_true_corr_better=("corr_true_minus_anchor", finite_frac_positive),
            median_mse_anchor_minus_true=("mse_anchor_minus_true", "median"),
            frac_true_mse_better=("mse_anchor_minus_true", finite_frac_positive),
            median_abs_delta=("abs_delta_median", "median"),
            median_abs_d_delta=("abs_d_delta", "median"),
        )
        .reset_index()
    )
    well_rows = []
    for well, g in rows.groupby("well"):
        well_rows.append(
            {
                "well": well,
                "n_segments": int(len(g)),
                "median_corr_true": float(g["corr_h_typewell_true"].median()),
                "median_corr_anchor": float(g["corr_h_typewell_anchor"].median()),
                "median_corr_true_minus_anchor": float(g["corr_true_minus_anchor"].median()),
                "frac_true_corr_better": finite_frac_positive(g["corr_true_minus_anchor"]),
                "median_mse_anchor_minus_true": float(g["mse_anchor_minus_true"].median()),
                "frac_changed": float(g["repeat_bin"].isin(["changed", "most_changed"]).mean()),
                "median_abs_delta": float(g["abs_delta_median"].median()),
            }
        )
    return by_bin, pd.DataFrame(well_rows)


def choose_examples(well_summary: pd.DataFrame, cfg: CFG) -> list[str]:
    useful = well_summary.sort_values("median_corr_true_minus_anchor", ascending=False).head(5)["well"].tolist()
    hard = well_summary.sort_values("median_abs_delta", ascending=False).head(4)["well"].tolist()
    neutral = well_summary.iloc[(well_summary["median_corr_true_minus_anchor"].abs()).argsort()].head(3)["well"].tolist()
    out = []
    for w in useful + hard + neutral:
        if w not in out:
            out.append(w)
    return out[: cfg.max_example_wells]


def plot_global(rows: pd.DataFrame, by_bin: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    order = ["most_repeated", "repeated", "mid", "changed", "most_changed"]
    by_bin = by_bin.set_index("repeat_bin").reindex(order).dropna(how="all").reset_index()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    axes[0, 0].plot(by_bin["repeat_bin"], by_bin["median_corr_true"], marker="o", label="typewell@TVT_true")
    axes[0, 0].plot(by_bin["repeat_bin"], by_bin["median_corr_anchor"], marker="o", label="typewell@anchor")
    axes[0, 0].tick_params(axis="x", rotation=25)
    axes[0, 0].set_ylabel("median corr")
    axes[0, 0].legend()

    axes[0, 1].plot(by_bin["repeat_bin"], by_bin["median_corr_true_minus_anchor"], marker="o")
    axes[0, 1].axhline(0, color="0.2", lw=0.8)
    axes[0, 1].tick_params(axis="x", rotation=25)
    axes[0, 1].set_ylabel("median corr true-anchor")

    sample = rows.sample(min(len(rows), 100000), random_state=42)
    axes[1, 0].scatter(sample["repeat_break_score"], sample["corr_true_minus_anchor"], s=5, alpha=0.18)
    axes[1, 0].axhline(0, color="0.2", lw=0.8)
    axes[1, 0].set_xlabel("repeat break score")
    axes[1, 0].set_ylabel("corr true - anchor")

    data = [rows.loc[rows["repeat_bin"].eq(b), "corr_true_minus_anchor"].dropna() for b in order if rows["repeat_bin"].eq(b).any()]
    labels = [b for b in order if rows["repeat_bin"].eq(b).any()]
    axes[1, 1].boxplot(data, tick_labels=labels, showfliers=False)
    axes[1, 1].axhline(0, color="0.2", lw=0.8)
    axes[1, 1].tick_params(axis="x", rotation=25)
    axes[1, 1].set_ylabel("corr true - anchor")
    fig.savefig(out_dir / "global_typewell_gr_correlation_on_breaks.png", dpi=160)
    plt.close(fig)


def plot_well(rows: pd.DataFrame, well: str, out_dir: Path) -> None:
    g = rows[rows["well"].eq(well)].sort_values("MD_mid")
    if g.empty:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(18, 12), sharex=True, constrained_layout=True)
    fig.suptitle(f"{well} typewell correlation on GR period breaks", fontsize=15)
    axes[0].plot(g["MD_mid"], g["delta_median"], marker=".", lw=1.0, label="TVT-anchor")
    axes[0].axhline(0, color="0.2", lw=0.8)
    axes[0].set_ylabel("TVT-anchor")
    axes[0].legend()

    axes[1].plot(g["MD_mid"], g["repeat_break_score"], marker=".", lw=0.9, color="#d62728", label="break score")
    axes[1].plot(g["MD_mid"], g["repeat_strength"], marker=".", lw=0.9, color="#2ca02c", label="repeat strength")
    axes[1].set_ylabel("repeat/break")
    axes[1].legend(ncol=2)

    axes[2].plot(g["MD_mid"], g["corr_h_typewell_true"], marker=".", lw=0.9, label="corr typewell@true")
    axes[2].plot(g["MD_mid"], g["corr_h_typewell_anchor"], marker=".", lw=0.9, label="corr typewell@anchor")
    axes[2].axhline(0, color="0.2", lw=0.8)
    axes[2].set_ylabel("corr")
    axes[2].legend(ncol=2)

    sc = axes[3].scatter(g["repeat_break_score"], g["corr_true_minus_anchor"], c=g["MD_mid"], cmap="viridis", s=24)
    axes[3].axhline(0, color="0.2", lw=0.8)
    axes[3].set_xlabel("repeat break score")
    axes[3].set_ylabel("corr true-anchor")
    fig.colorbar(sc, ax=axes[3], label="MD")
    fig.savefig(out_dir / f"{well}_typewell_gr_correlation_on_breaks.png", dpi=160)
    plt.close(fig)


def write_report(by_bin: pd.DataFrame, well_summary: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# Typewell/Horizontal GR Correlation on Period Breaks",
        "",
        "Comparison:",
        "- `corr_h_typewell_true`: GR_h period vs typewell GR read at train TVT_true.",
        "- `corr_h_typewell_anchor`: GR_h period vs typewell GR read at anchor TVT.",
        "- Positive `corr_true_minus_anchor` means typewell is more coherent at true TVT than at anchor.",
        "",
        "By repetition/break regime:",
        "",
        "```text",
        by_bin.to_string(index=False),
        "```",
        "",
        "Per-well summary:",
        f"- wells: {len(well_summary)}",
        f"- median corr true-anchor: {well_summary['median_corr_true_minus_anchor'].median():.3f}",
        f"- median frac true corr better: {well_summary['frac_true_corr_better'].median():.3f}",
        f"- median mse anchor-true: {well_summary['median_mse_anchor_minus_true'].median():.3f}",
        "",
        "Top wells where typewell@true beats typewell@anchor:",
        "",
        "```text",
        well_summary.sort_values("median_corr_true_minus_anchor", ascending=False).head(12).to_string(index=False),
        "```",
        "",
        "Files:",
        "- `typewell_gr_correlation_rows.csv`: segment-level correlations.",
        "- `typewell_gr_correlation_by_break_bin.csv`: aggregate by repetition/break bin.",
        "- `typewell_gr_correlation_well_summary.csv`: per-well summary.",
        "- `examples/*.png`: intra-well figures.",
        "- `global/global_typewell_gr_correlation_on_breaks.png`: global figure.",
    ]
    (cfg.out_dir / "typewell_gr_correlation_on_breaks_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    p.add_argument("--period-rows", type=Path, default=CFG.period_rows)
    p.add_argument("--transition-rows", type=Path, default=CFG.transition_rows)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--resample-n", type=int, default=CFG.resample_n)
    args = p.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        period_rows=args.period_rows,
        transition_rows=args.transition_rows,
        out_dir=args.out_dir,
        resample_n=args.resample_n,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_correlation_rows(cfg)
    by_bin, well_summary = summarize(rows)
    rows.to_csv(cfg.out_dir / "typewell_gr_correlation_rows.csv", index=False)
    by_bin.to_csv(cfg.out_dir / "typewell_gr_correlation_by_break_bin.csv", index=False)
    well_summary.to_csv(cfg.out_dir / "typewell_gr_correlation_well_summary.csv", index=False)
    plot_global(rows, by_bin, cfg.out_dir / "global")
    for well in choose_examples(well_summary, cfg):
        plot_well(rows, well, cfg.out_dir / "examples")
    write_report(by_bin, well_summary, cfg)
    print(f"[typewell-break-corr] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
