#!/usr/bin/env python3
"""Analyze why anchor-easy wells are easy.

This is a data audit, not a model audit.  It uses the same eval_mask semantics as
the training loader:

    eval_mask = finite(GR) & finite(TVT) & not finite(TVT_input)

If a train file has no hidden/eval interval, the loader falls back to all valid
GR/TVT rows.  The goal is to compare wells where TVT_input/anchor is already
accurate against wells where the anchor fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runpod_stage_hiformer"))
from train_hiformer_gr_typewell_oof import list_wells, load_well  # noqa: E402


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yhat)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y[m] - yhat[m]) ** 2)))


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if np.isfinite(mad) and mad > 1e-9 else np.nanstd(x)
    scale = scale if np.isfinite(scale) and scale > 1e-9 else 1.0
    return (x - med) / scale


def interp_nan(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    idx = np.arange(len(x))
    m = np.isfinite(x)
    if int(m.sum()) == 0:
        return np.zeros_like(x)
    if int(m.sum()) == 1:
        return np.full_like(x, float(x[m][0]))
    return np.interp(idx, idx[m], x[m])


def sign_changes(delta: np.ndarray, eps: float = 2.0) -> int:
    d = np.asarray(delta, dtype=np.float64)
    s = np.zeros_like(d, dtype=np.int8)
    s[d > eps] = 1
    s[d < -eps] = -1
    s = s[s != 0]
    if len(s) < 2:
        return 0
    return int(np.sum(s[1:] != s[:-1]))


def extrema_stats(md: np.ndarray, gr: np.ndarray) -> dict[str, float]:
    if len(gr) < 7:
        return {
            "extrema_density_per_1000ft": float("nan"),
            "mean_peak_trough_md_span": float("nan"),
            "median_peak_trough_amp": float("nan"),
        }
    s = pd.Series(interp_nan(gr)).rolling(9, center=True, min_periods=1).median().to_numpy(np.float64)
    dz = np.diff(s)
    sg = np.sign(dz)
    sg[sg == 0] = np.nan
    sg = pd.Series(sg).ffill().bfill().fillna(0).to_numpy()
    turn = np.flatnonzero(sg[1:] != sg[:-1]) + 1
    length = max(float(np.nanmax(md) - np.nanmin(md)), 1.0)
    if len(turn) < 2:
        return {
            "extrema_density_per_1000ft": float(len(turn) / length * 1000.0),
            "mean_peak_trough_md_span": float("nan"),
            "median_peak_trough_amp": float("nan"),
        }
    spans = np.diff(md[turn])
    amps = np.abs(np.diff(s[turn]))
    return {
        "extrema_density_per_1000ft": float(len(turn) / length * 1000.0),
        "mean_peak_trough_md_span": float(np.nanmean(spans)),
        "median_peak_trough_amp": float(np.nanmedian(amps)),
    }


def motif_repetition_score(gr: np.ndarray, window: int = 64, step: int = 16) -> dict[str, float]:
    x = robust_z(interp_nan(gr))
    if len(x) < 2 * window:
        return {"adjacent_window_corr_mean": float("nan"), "adjacent_window_corr_p25": float("nan")}
    corrs = []
    for a in range(0, len(x) - 2 * window + 1, step):
        u = x[a : a + window]
        v = x[a + window : a + 2 * window]
        us = float(np.std(u))
        vs = float(np.std(v))
        if us < 1e-6 or vs < 1e-6:
            continue
        corrs.append(float(np.corrcoef(u, v)[0, 1]))
    if not corrs:
        return {"adjacent_window_corr_mean": float("nan"), "adjacent_window_corr_p25": float("nan")}
    return {
        "adjacent_window_corr_mean": float(np.nanmean(corrs)),
        "adjacent_window_corr_p25": float(np.nanquantile(corrs, 0.25)),
    }


def well_metrics(w: dict) -> dict[str, float | str | int]:
    m = w["eval_mask"].astype(bool) & np.isfinite(w["true_tvt"]) & np.isfinite(w["anchor_tvt"])
    m &= np.isfinite(w["horizontal_x"][0])
    md = w["md"][m].astype(np.float64)
    tvt = w["true_tvt"][m].astype(np.float64)
    anchor = w["anchor_tvt"][m].astype(np.float64)
    gr = w["horizontal_x"][0][m].astype(np.float64)
    if len(md) < 16:
        return {"well": w["well"], "n": int(len(md)), "valid": 0}
    delta = tvt - anchor
    gr_i = interp_nan(gr)
    gr_z = robust_z(gr_i)
    dmd = np.gradient(md)
    dmd = np.where(np.abs(dmd) < 1e-6, 1.0, dmd)
    gr_grad = np.gradient(gr_z) / dmd
    gr_curv = np.gradient(gr_grad) / dmd
    ext = extrema_stats(md, gr_i)
    rep = motif_repetition_score(gr_i)
    return {
        "well": w["well"],
        "n": int(len(md)),
        "valid": 1,
        "md_len": float(np.nanmax(md) - np.nanmin(md)),
        "anchor_rmse": rmse(tvt, anchor),
        "delta_abs_mean": float(np.nanmean(np.abs(delta))),
        "delta_abs_p95": float(np.nanquantile(np.abs(delta), 0.95)),
        "delta_mean": float(np.nanmean(delta)),
        "delta_p05": float(np.nanquantile(delta, 0.05)),
        "delta_p95": float(np.nanquantile(delta, 0.95)),
        "delta_range": float(np.nanquantile(delta, 0.95) - np.nanquantile(delta, 0.05)),
        "delta_sign_changes": sign_changes(delta, eps=2.0),
        "delta_slope_abs_mean": float(np.nanmean(np.abs(np.gradient(delta) / dmd))),
        "gr_valid_frac": float(np.mean(np.isfinite(gr))),
        "gr_mean": float(np.nanmean(gr_i)),
        "gr_std": float(np.nanstd(gr_i)),
        "gr_iqr": float(np.nanquantile(gr_i, 0.75) - np.nanquantile(gr_i, 0.25)),
        "gr_grad_abs_mean": float(np.nanmean(np.abs(gr_grad))),
        "gr_grad_abs_p95": float(np.nanquantile(np.abs(gr_grad), 0.95)),
        "gr_curv_abs_mean": float(np.nanmean(np.abs(gr_curv))),
        **ext,
        **rep,
    }


def assign_regimes(df: pd.DataFrame, easy_rmse: float, hard_q: float) -> pd.DataFrame:
    out = df.copy()
    q25 = float(out["anchor_rmse"].quantile(0.25))
    hard_thr = float(out["anchor_rmse"].quantile(hard_q))
    osc_thr = float(out["delta_sign_changes"].quantile(0.90))
    out["regime"] = "middle"
    out.loc[out["anchor_rmse"] <= q25, "regime"] = "easy_q25"
    out.loc[out["anchor_rmse"] <= easy_rmse, "regime"] = "easy_strict"
    out.loc[out["anchor_rmse"] >= hard_thr, "regime"] = "hard"
    out.loc[(out["delta_sign_changes"] >= max(2, osc_thr)) & (out["anchor_rmse"] > easy_rmse), "regime"] = "oscillating"
    return out


def plot_distributions(df: pd.DataFrame, out_dir: Path) -> None:
    cols = [
        "anchor_rmse",
        "delta_abs_p95",
        "delta_range",
        "delta_sign_changes",
        "gr_std",
        "gr_grad_abs_p95",
        "extrema_density_per_1000ft",
        "mean_peak_trough_md_span",
        "adjacent_window_corr_mean",
    ]
    regimes = ["easy_strict", "easy_q25", "middle", "hard", "oscillating"]
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)
    axes = axes.ravel()
    for ax, col in zip(axes, cols):
        vals = [df.loc[df["regime"] == r, col].dropna().to_numpy() for r in regimes]
        ax.boxplot(vals, labels=regimes, showfliers=False)
        ax.set_title(col)
        ax.tick_params(axis="x", rotation=35)
    fig.savefig(out_dir / "regime_metric_boxplots.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    sc = axes[0].scatter(df["gr_grad_abs_p95"], df["anchor_rmse"], c=df["delta_sign_changes"], s=18, cmap="viridis")
    fig.colorbar(sc, ax=axes[0], label="delta sign changes")
    axes[0].set_xlabel("GR |gradient| p95")
    axes[0].set_ylabel("anchor RMSE")
    axes[0].set_title("Anchor error vs GR rupture energy")
    axes[1].scatter(df["adjacent_window_corr_mean"], df["anchor_rmse"], c=df["gr_std"], s=18, cmap="magma")
    axes[1].set_xlabel("adjacent motif correlation")
    axes[1].set_ylabel("anchor RMSE")
    axes[1].set_title("Anchor error vs motif repetition")
    axes[2].scatter(df["mean_peak_trough_md_span"], df["anchor_rmse"], c=df["delta_range"], s=18, cmap="coolwarm")
    axes[2].set_xlabel("mean peak-trough MD span")
    axes[2].set_ylabel("anchor RMSE")
    axes[2].set_title("Anchor error vs GR staircase span")
    fig.savefig(out_dir / "scatter_easy_vs_hard.png", dpi=170)
    plt.close(fig)


def plot_examples(data_dir: Path, df: pd.DataFrame, out_dir: Path, cache_dir: Path | None, n_each: int) -> None:
    fig_dir = out_dir / "example_wells"
    fig_dir.mkdir(exist_ok=True)
    picks = []
    for regime in ["easy_strict", "hard", "oscillating"]:
        g = df[df["regime"] == regime].copy()
        if regime == "easy_strict":
            g = g.sort_values("anchor_rmse")
        elif regime == "oscillating":
            g = g.sort_values(["delta_sign_changes", "delta_range"], ascending=False)
        else:
            g = g.sort_values("anchor_rmse", ascending=False)
        picks.extend((regime, w) for w in g["well"].head(n_each).tolist())

    for regime, well in picks:
        w = load_well(data_dir, well, "train", cache_dir)
        m = w["eval_mask"].astype(bool) & np.isfinite(w["true_tvt"]) & np.isfinite(w["anchor_tvt"])
        m &= np.isfinite(w["horizontal_x"][0])
        md = w["md"][m].astype(np.float64)
        if len(md) < 16:
            continue
        tvt = w["true_tvt"][m].astype(np.float64)
        anchor = w["anchor_tvt"][m].astype(np.float64)
        gr = interp_nan(w["horizontal_x"][0][m].astype(np.float64))
        delta = tvt - anchor
        gr_z = robust_z(gr)
        dmd = np.gradient(md)
        dmd = np.where(np.abs(dmd) < 1e-6, 1.0, dmd)
        energy = np.abs(np.gradient(gr_z) / dmd)

        row = df[df["well"] == well].iloc[0]
        fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True, constrained_layout=True)
        sc = axes[0].scatter(md, gr, c=delta, s=4, cmap="coolwarm", vmin=-30, vmax=30)
        axes[0].plot(md, pd.Series(gr).rolling(21, center=True, min_periods=1).median(), color="black", lw=0.8)
        fig.colorbar(sc, ax=axes[0], label="TVT-anchor")
        axes[0].set_ylabel("GR_h")
        axes[0].set_title(
            f"{well} | {regime} | anchor_rmse={row.anchor_rmse:.2f} "
            f"sign_changes={int(row.delta_sign_changes)}"
        )
        axes[1].plot(md, tvt, color="black", lw=1.2, label="TVT true")
        axes[1].plot(md, anchor, color="#4c78a8", lw=1.0, label="anchor")
        axes[1].set_ylabel("TVT")
        axes[1].legend(ncol=2)
        axes[2].axhline(0, color="0.3", lw=0.8)
        axes[2].fill_between(md, -2, 2, color="#72b7b2", alpha=0.18)
        axes[2].plot(md, delta, color="black", lw=1.0)
        axes[2].set_ylabel("TVT-anchor")
        axes[3].plot(md, energy, color="#e45756", lw=0.8)
        axes[3].set_ylabel("|dGR/dMD|")
        axes[3].set_xlabel("MD")
        fig.savefig(fig_dir / f"{regime}_{well}.png", dpi=160)
        plt.close(fig)


def write_report(df: pd.DataFrame, out_dir: Path, easy_rmse: float) -> None:
    metrics = [
        "anchor_rmse",
        "delta_abs_p95",
        "delta_range",
        "delta_sign_changes",
        "gr_std",
        "gr_grad_abs_p95",
        "extrema_density_per_1000ft",
        "mean_peak_trough_md_span",
        "adjacent_window_corr_mean",
    ]
    by = df.groupby("regime")[metrics].agg(["count", "mean", "median"]).round(4)
    easy = df[df["regime"].isin(["easy_strict", "easy_q25"])]
    hard = df[df["regime"].isin(["hard", "oscillating"])]
    lines = [
        "# Anchor-easy Regime Analysis",
        "",
        "## Definition",
        "",
        f"- `easy_strict`: anchor RMSE <= {easy_rmse:g} ft on eval_mask.",
        "- `easy_q25`: anchor RMSE in the lowest quartile, excluding strict wells overridden by strict label.",
        "- `hard`: anchor RMSE in the top quartile range.",
        "- `oscillating`: high sign changes of `TVT-anchor` and not strict easy.",
        "",
        "## High-level finding to inspect",
        "",
        "Anchor-easy wells are not merely low-error wells; they should show a stable relationship between GR_h motifs and anchor TVT. The figures compare whether they also have lower GR rupture energy, fewer TVT-anchor sign changes, shorter/less coherent peak-trough excursions, or stronger repeated motifs.",
        "",
        "## Regime summary",
        "",
        "```text",
        by.to_string(),
        "```",
        "",
        "## Most anchor-safe wells",
        "",
        "```text",
        df.sort_values("anchor_rmse").head(20)[["well", "anchor_rmse", "delta_abs_p95", "delta_sign_changes", "gr_grad_abs_p95", "adjacent_window_corr_mean"]].to_string(index=False),
        "```",
        "",
        "## Hard/oscillating wells",
        "",
        "```text",
        df.sort_values(["anchor_rmse", "delta_sign_changes"], ascending=False).head(20)[["well", "regime", "anchor_rmse", "delta_abs_p95", "delta_sign_changes", "gr_grad_abs_p95", "adjacent_window_corr_mean"]].to_string(index=False),
        "```",
        "",
        "## Files",
        "",
        "- `per_well_easy_regime_metrics.csv`",
        "- `regime_metric_boxplots.png`",
        "- `scatter_easy_vs_hard.png`",
        "- `example_wells/*.png`",
    ]
    (out_dir / "anchor_easy_regime_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/raw/rogii-wellbore-geology-prediction"))
    ap.add_argument("--cache-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/anchor_easy_regime_analysis"))
    ap.add_argument("--easy-rmse", type=float, default=2.0)
    ap.add_argument("--hard-q", type=float, default=0.75)
    ap.add_argument("--n-examples", type=int, default=6)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    wells = list_wells(args.data_dir, "train")
    rows = []
    cache_dir = args.cache_dir if args.cache_dir and str(args.cache_dir) else None
    for i, well in enumerate(wells, 1):
        w = load_well(args.data_dir, well, "train", cache_dir)
        rows.append(well_metrics(w))
        if i % 100 == 0:
            print(f"loaded {i}/{len(wells)}", flush=True)
    df = pd.DataFrame(rows)
    df = df[df["valid"] == 1].copy()
    df = assign_regimes(df, args.easy_rmse, args.hard_q)
    df.to_csv(args.out_dir / "per_well_easy_regime_metrics.csv", index=False)
    summary = {
        "n_wells": int(len(df)),
        "easy_strict": int((df["regime"] == "easy_strict").sum()),
        "easy_q25": int((df["regime"] == "easy_q25").sum()),
        "middle": int((df["regime"] == "middle").sum()),
        "hard": int((df["regime"] == "hard").sum()),
        "oscillating": int((df["regime"] == "oscillating").sum()),
        "anchor_rmse_q25": float(df["anchor_rmse"].quantile(0.25)),
        "anchor_rmse_q50": float(df["anchor_rmse"].quantile(0.50)),
        "anchor_rmse_q75": float(df["anchor_rmse"].quantile(0.75)),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_distributions(df, args.out_dir)
    plot_examples(args.data_dir, df, args.out_dir, cache_dir, args.n_examples)
    write_report(df, args.out_dir, args.easy_rmse)
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
