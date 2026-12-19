#!/usr/bin/env python3
"""Audit anchor-first GR path OOF predictions by geological regimes.

The audit is intentionally diagnostic rather than training-oriented:
- compare anchor and model per well;
- identify anchor-safe, model-helped, model-hurt, oscillating, upward and
  downward regimes;
- plot GR, TVT paths, delta-to-anchor and direction probabilities on the same
  MD axis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yhat)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y[m] - yhat[m]) ** 2)))


def robust_quantile(x: np.ndarray, q: float) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    return float(np.quantile(x, q)) if len(x) else float("nan")


def load_gr(raw_root: Path, well: str) -> pd.DataFrame | None:
    for split in ("train", "test"):
        p = raw_root / split / f"{well}__horizontal_well.csv"
        if p.exists():
            h = pd.read_csv(p)
            cols = [c for c in ["MD", "GR"] if c in h.columns]
            if len(cols) == 2:
                return h[cols].copy()
    return None


def add_gr(oof: pd.DataFrame, raw_root: Path) -> pd.DataFrame:
    frames = []
    for well, g in oof.groupby("well", sort=False):
        h = load_gr(raw_root, str(well))
        gg = g.copy()
        if h is None:
            gg["GR"] = np.nan
        else:
            # Prefer row alignment when lengths match; fallback to MD merge.
            if len(h) == len(gg):
                gg["GR"] = h["GR"].to_numpy()
            else:
                gg = gg.merge(h, on="MD", how="left")
        frames.append(gg)
    return pd.concat(frames, ignore_index=True)


def sign_changes(delta: np.ndarray, eps: float = 2.0) -> int:
    d = np.asarray(delta, dtype=np.float64)
    s = np.zeros_like(d, dtype=np.int8)
    s[d > eps] = 1
    s[d < -eps] = -1
    s = s[s != 0]
    if len(s) < 2:
        return 0
    return int(np.sum(s[1:] != s[:-1]))


def well_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for well, g0 in df.groupby("well", sort=False):
        g = g0[g0["eval_mask"].astype(bool)].copy()
        if len(g) == 0:
            continue
        delta_true = (g["TVT_true"] - g["TVT_anchor"]).to_numpy(np.float64)
        delta_pred = g["delta_pred"].to_numpy(np.float64)
        pred_err = g["TVT_pred"].to_numpy(np.float64) - g["TVT_true"].to_numpy(np.float64)
        anchor_err = g["TVT_anchor"].to_numpy(np.float64) - g["TVT_true"].to_numpy(np.float64)
        rows.append(
            {
                "well": well,
                "n": len(g),
                "rmse_pred": rmse(g["TVT_true"].to_numpy(), g["TVT_pred"].to_numpy()),
                "rmse_anchor": rmse(g["TVT_true"].to_numpy(), g["TVT_anchor"].to_numpy()),
                "improvement": rmse(g["TVT_true"].to_numpy(), g["TVT_anchor"].to_numpy())
                - rmse(g["TVT_true"].to_numpy(), g["TVT_pred"].to_numpy()),
                "delta_true_mean": float(np.nanmean(delta_true)),
                "delta_true_abs_mean": float(np.nanmean(np.abs(delta_true))),
                "delta_true_p05": robust_quantile(delta_true, 0.05),
                "delta_true_p95": robust_quantile(delta_true, 0.95),
                "delta_true_range": robust_quantile(delta_true, 0.95) - robust_quantile(delta_true, 0.05),
                "delta_pred_abs_mean": float(np.nanmean(np.abs(delta_pred))),
                "err_pred_bias": float(np.nanmean(pred_err)),
                "err_anchor_bias": float(np.nanmean(anchor_err)),
                "sign_changes": sign_changes(delta_true),
                "mean_p_down": float(np.nanmean(g["p_down"])),
                "mean_p_stay": float(np.nanmean(g["p_stay"])),
                "mean_p_up": float(np.nanmean(g["p_up"])),
                "state_entropy": float(
                    np.nanmean(
                        -(
                            g[["p_down", "p_stay", "p_up"]].to_numpy(np.float64)
                            * np.log(g[["p_down", "p_stay", "p_up"]].to_numpy(np.float64) + 1e-12)
                        ).sum(axis=1)
                    )
                ),
            }
        )
    return pd.DataFrame(rows)


def select_regimes(stats: pd.DataFrame, n_each: int) -> dict[str, list[str]]:
    q_anchor = stats["rmse_anchor"].quantile(0.25)
    regimes = {
        "anchor_safe": stats.sort_values(["rmse_anchor", "rmse_pred"]).head(n_each)["well"].tolist(),
        "model_helped": stats.sort_values("improvement", ascending=False).head(n_each)["well"].tolist(),
        "model_hurt": stats.sort_values("improvement", ascending=True).head(n_each)["well"].tolist(),
        "oscillating": stats.sort_values(["sign_changes", "delta_true_range"], ascending=False).head(n_each)["well"].tolist(),
        "upward_drift": stats.sort_values("delta_true_mean", ascending=False).head(n_each)["well"].tolist(),
        "downward_drift": stats.sort_values("delta_true_mean", ascending=True).head(n_each)["well"].tolist(),
        "anchor_safe_hurt": stats[(stats["rmse_anchor"] <= q_anchor)]
        .sort_values("improvement", ascending=True)
        .head(n_each)["well"]
        .tolist(),
    }
    return regimes


def plot_well(g0: pd.DataFrame, row: pd.Series, out_path: Path) -> None:
    g = g0.copy()
    m = g["eval_mask"].astype(bool).to_numpy()
    md = g["MD"].to_numpy(np.float64)
    delta_true = g["TVT_true"].to_numpy(np.float64) - g["TVT_anchor"].to_numpy(np.float64)
    delta_pred = g["delta_pred"].to_numpy(np.float64)

    fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True, constrained_layout=True)
    ax = axes[0]
    if "GR" in g.columns and np.isfinite(g["GR"]).any():
        sc = ax.scatter(md, g["GR"], c=delta_true, s=5, cmap="coolwarm", vmin=-30, vmax=30, alpha=0.85)
        fig.colorbar(sc, ax=ax, label="TVT_true - anchor")
        ax.plot(md, pd.Series(g["GR"]).rolling(21, min_periods=1, center=True).median(), color="black", lw=0.8, alpha=0.55)
    ax.set_ylabel("GR_h")
    ax.set_title(
        f"{g['well'].iloc[0]} | pred={row.rmse_pred:.2f} anchor={row.rmse_anchor:.2f} "
        f"impr={row.improvement:+.2f} sign_changes={int(row.sign_changes)}"
    )

    ax = axes[1]
    ax.plot(md, g["TVT_true"], color="black", lw=1.4, label="true")
    ax.plot(md, g["TVT_anchor"], color="#4c78a8", lw=1.0, label="anchor")
    ax.plot(md, g["TVT_pred"], color="#e45756", lw=1.0, label="pred")
    if m.any():
        ax.axvspan(md[m][0], md[m][-1], color="0.9", zorder=-10)
    ax.set_ylabel("TVT")
    ax.legend(loc="best", ncol=3)

    ax = axes[2]
    ax.axhline(0, color="0.3", lw=0.8)
    ax.plot(md, delta_true, color="black", lw=1.2, label="true-anchor")
    ax.plot(md, delta_pred, color="#e45756", lw=1.0, label="pred-anchor")
    ax.fill_between(md, -2, 2, color="#72b7b2", alpha=0.18, label="stay band +/-2ft")
    ax.set_ylabel("delta")
    ax.legend(loc="best", ncol=3)

    ax = axes[3]
    ax.plot(md, g["p_down"], color="#4c78a8", lw=1.0, label="p_down")
    ax.plot(md, g["p_stay"], color="#54a24b", lw=1.0, label="p_stay")
    ax.plot(md, g["p_up"], color="#e45756", lw=1.0, label="p_up")
    ax.set_ylabel("state prob")
    ax.set_xlabel("MD")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="best", ncol=3)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_report(out_dir: Path, summary: dict, regimes: dict[str, list[str]], stats: pd.DataFrame) -> None:
    lines = [
        "# Anchor-First Path OOF Audit",
        "",
        "## Global Metrics",
        "",
    ]
    for k, v in summary.items():
        lines.append(f"- `{k}`: {v}")
    lines += [
        "",
        "## Regime Selection",
        "",
    ]
    for name, wells in regimes.items():
        lines.append(f"- `{name}`: {', '.join(wells)}")
    lines += [
        "",
        "## Findings To Inspect",
        "",
        "- If `p_stay` dominates while `delta_true` leaves the +/-2 ft band, the state head is under-sensitive to rupture.",
        "- If `delta_pred` is smoother and lower amplitude than `delta_true`, the model is learning a conservative anchor correction.",
        "- If helped wells have large `delta_true_range` but hurt wells are anchor-safe, the model needs an explicit preserve-anchor confidence mechanism.",
        "- If helped wells are mostly upward/downward drift and oscillating wells are hurt, recurrent memory is not resolving direction changes.",
        "",
        "## Key Tables",
        "",
        f"- [per_well_audit.csv](per_well_audit.csv)",
        f"- [regime_wells.json](regime_wells.json)",
        f"- Figures are under [figures](figures/).",
    ]
    (out_dir / "audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", type=Path, default=Path("outputs/gr_anchor_path_oof5_f1/fold1/oof_predictions.csv"))
    ap.add_argument("--raw-root", type=Path, default=Path("data/raw/rogii-wellbore-geology-prediction"))
    ap.add_argument("--summary", type=Path, default=Path("outputs/gr_anchor_path_oof5_f1/fold1/best_summary.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gr_anchor_path_oof5_f1/audit_fold1"))
    ap.add_argument("--n-each", type=int, default=5)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    oof = pd.read_csv(args.oof)
    oof = add_gr(oof, args.raw_root)
    stats = well_stats(oof)
    stats = stats.sort_values("improvement", ascending=False)
    stats.to_csv(args.out_dir / "per_well_audit.csv", index=False)

    regimes = select_regimes(stats, args.n_each)
    (args.out_dir / "regime_wells.json").write_text(json.dumps(regimes, indent=2), encoding="utf-8")

    plotted = set()
    for regime, wells in regimes.items():
        rdir = fig_dir / regime
        rdir.mkdir(parents=True, exist_ok=True)
        for well in wells:
            g = oof[oof["well"] == well]
            row = stats[stats["well"] == well].iloc[0]
            plot_well(g, row, rdir / f"{well}_{regime}.png")
            plotted.add(well)

    # Overview plots.
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    axes[0].scatter(stats["rmse_anchor"], stats["rmse_pred"], s=18, alpha=0.8)
    lim = [0, float(max(stats["rmse_anchor"].max(), stats["rmse_pred"].max()) * 1.05)]
    axes[0].plot(lim, lim, color="black", lw=1)
    axes[0].set_xlim(lim)
    axes[0].set_ylim(lim)
    axes[0].set_xlabel("anchor RMSE")
    axes[0].set_ylabel("pred RMSE")
    axes[0].set_title("Per-well RMSE")
    axes[1].scatter(stats["delta_true_range"], stats["improvement"], c=stats["sign_changes"], cmap="viridis", s=22)
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set_xlabel("delta true p95-p05")
    axes[1].set_ylabel("anchor RMSE - pred RMSE")
    axes[1].set_title("Gain vs oscillation amplitude")
    axes[2].scatter(stats["mean_p_stay"], stats["improvement"], c=stats["delta_true_abs_mean"], cmap="magma", s=22)
    axes[2].axhline(0, color="black", lw=1)
    axes[2].set_xlabel("mean p_stay")
    axes[2].set_ylabel("anchor RMSE - pred RMSE")
    axes[2].set_title("Gain vs predicted stay")
    fig.savefig(args.out_dir / "overview_scatter.png", dpi=170)
    plt.close(fig)

    summary = json.loads(args.summary.read_text(encoding="utf-8")) if args.summary.exists() else {}
    summary.update(
        {
            "n_wells": int(len(stats)),
            "mean_improvement": float(stats["improvement"].mean()),
            "median_improvement": float(stats["improvement"].median()),
            "positive_improvement_frac": float((stats["improvement"] > 0).mean()),
            "mean_sign_changes": float(stats["sign_changes"].mean()),
        }
    )
    (args.out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(args.out_dir, summary, regimes, stats)
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
