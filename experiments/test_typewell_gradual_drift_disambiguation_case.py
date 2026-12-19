#!/usr/bin/env python3
"""Single-well gradual-drift test for typewell disambiguation.

The previous continuity test constrained absolute TVT transitions.  That
removes huge typewell false matches, but it tends to keep the path glued to
the anchor.  This diagnostic instead works in the physically relevant variable:

    delta(MD) = TVT(MD) - TVT_anchor(MD)

At rupture, delta is allowed to leave zero gradually.  Typewell emissions score
candidate TVT = anchor(MD) + delta, while the path penalty controls how quickly
delta can drift.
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

from analyze_typewell_search_ambiguity_on_breaks import (
    build_typewell_bank,
    corr_scores,
    resample_by_u,
)
from test_typewell_continuity_disambiguation_case import (
    build_sequence,
    load_horizontal,
    rmse,
)


@dataclass
class CFG:
    data_dir: Path = Path("data/raw/rogii-wellbore-geology-prediction/train")
    period_rows: Path = Path("outputs/gr_period_motifs/period_rows.csv")
    transition_rows: Path = Path("outputs/gr_period_persistence_rule/period_transition_rows.csv")
    out_dir: Path = Path("outputs/typewell_gradual_drift_disambiguation_case")
    well: str = "543198e8"
    resample_n: int = 128
    typewell_half_window_ft: float = 8.0
    candidate_step_ft: float = 0.5
    delta_min_ft: float = -80.0
    delta_max_ft: float = 80.0
    delta_step_ft: float = 0.5
    slope_sigma_ft_per_1000md: float = 12.0
    transition_weight: float = 0.20
    start_sigma_ft: float = 4.0
    start_weight: float = 0.05


def interp_scores_at_tvt(centers: np.ndarray, scores: np.ndarray, tvt_query: np.ndarray) -> np.ndarray:
    ok = np.isfinite(centers) & np.isfinite(scores)
    if ok.sum() < 2:
        return np.full_like(tvt_query, -1e6, dtype=np.float32)
    order = np.argsort(centers[ok])
    x = centers[ok][order]
    y = scores[ok][order]
    return np.interp(tvt_query, x, y, left=-1e6, right=-1e6).astype(np.float32)


def build_delta_emissions(
    cfg: CFG, h: pd.DataFrame, seq: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    tw = pd.read_csv(cfg.data_dir / f"{cfg.well}__typewell.csv")
    centers, bank = build_typewell_bank(tw, cfg)
    delta_grid = np.arange(cfg.delta_min_ft, cfg.delta_max_ft + 1e-6, cfg.delta_step_ft, dtype=float)
    emissions = []
    rows = []
    for _, p in seq.iterrows():
        i0, i1 = int(p["i0"]), int(p["i1"])
        seg = h.iloc[i0 : i1 + 1]
        gr = resample_by_u(seg["GR"].to_numpy(float), cfg.resample_n)
        scores = corr_scores(gr, bank)
        true_tvt = float(np.nanmedian(seg["TVT"].to_numpy(float)))
        anchor_tvt = float(np.nanmedian(seg["TVT_anchor"].to_numpy(float)))
        tvt_candidates = anchor_tvt + delta_grid
        delta_scores = interp_scores_at_tvt(centers, scores, tvt_candidates)
        emissions.append(delta_scores)
        best_idx = int(np.nanargmax(scores))
        best_delta_idx = int(np.nanargmax(delta_scores))
        rows.append(
            {
                "period_id": int(p["period_id"]),
                "MD_mid": float(p["MD_mid"]),
                "TVT_true": true_tvt,
                "TVT_anchor": anchor_tvt,
                "delta_true": true_tvt - anchor_tvt,
                "TVT_top1_global": float(centers[best_idx]),
                "delta_top1_local": float(delta_grid[best_delta_idx]),
                "TVT_top1_local": float(anchor_tvt + delta_grid[best_delta_idx]),
                "local_top1_score": float(delta_scores[best_delta_idx]),
                "global_top1_score": float(scores[best_idx]),
            }
        )
    return delta_grid, np.asarray(emissions, dtype=np.float32), pd.DataFrame(rows)


def viterbi_delta_drift(delta_grid: np.ndarray, emissions: np.ndarray, md: np.ndarray, cfg: CFG) -> np.ndarray:
    e = np.nan_to_num(emissions, nan=-1e6).astype(np.float32)
    n_steps, n_states = e.shape
    dp = np.full((n_steps, n_states), -1e9, dtype=np.float32)
    back = np.full((n_steps, n_states), -1, dtype=np.int32)
    start_cost = (delta_grid / cfg.start_sigma_ft) ** 2
    dp[0] = e[0] - cfg.start_weight * start_cost.astype(np.float32)

    for k in range(1, n_steps):
        dmd = max(float(md[k] - md[k - 1]), 1.0)
        sigma_delta = max(cfg.slope_sigma_ft_per_1000md * dmd / 1000.0, cfg.delta_step_ft)
        for j, dj in enumerate(delta_grid):
            trans = cfg.transition_weight * (((delta_grid - dj) / sigma_delta) ** 2)
            vals = dp[k - 1] - trans.astype(np.float32)
            b = int(np.argmax(vals))
            dp[k, j] = e[k, j] + vals[b]
            back[k, j] = b

    path_idx = np.zeros(n_steps, dtype=np.int32)
    path_idx[-1] = int(np.argmax(dp[-1]))
    for k in range(n_steps - 1, 0, -1):
        path_idx[k - 1] = back[k, path_idx[k]]
    return delta_grid[path_idx]


def plot_case(
    cfg: CFG,
    rows: pd.DataFrame,
    delta_grid: np.ndarray,
    emissions: np.ndarray,
    ptype: str,
    break_md: float,
) -> None:
    out = cfg.out_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    md = rows["MD_mid"].to_numpy(float)
    fig, axes = plt.subplots(4, 1, figsize=(15, 15), constrained_layout=True)
    fig.suptitle(
        f"{cfg.well} {ptype} | gradual delta drift "
        f"(slope sigma={cfg.slope_sigma_ft_per_1000md} ft / 1000 MD)",
        fontsize=14,
    )

    ax = axes[0]
    ax.plot(md, rows["TVT_true"], color="black", lw=2, label="true")
    ax.plot(md, rows["TVT_anchor"], color="green", lw=1.4, label="anchor")
    ax.scatter(md, rows["TVT_top1_global"], color="tab:orange", s=24, label="global typewell top1")
    ax.scatter(md, rows["TVT_top1_local"], color="tab:purple", s=20, label="local delta top1")
    ax.plot(md, rows["TVT_drift"], color="tab:blue", lw=1.8, marker="o", ms=3, label="delta-drift Viterbi")
    ax.axvline(break_md, color="0.2", ls="--", lw=1)
    ax.set_ylabel("TVT")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[1]
    ax.plot(md, rows["delta_true"], color="black", lw=2, label="true delta")
    ax.axhline(0, color="green", lw=1.1, label="anchor delta=0")
    ax.plot(md, rows["delta_drift"], color="tab:blue", lw=1.8, marker="o", ms=3, label="pred delta")
    ax.scatter(md, rows["delta_top1_local"], color="tab:purple", s=20, label="local emission top1 delta")
    ax.set_ylabel("delta = TVT-anchor")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[2]
    ax.plot(md, rows["abs_err_anchor"], color="green", marker="o", ms=3, label="|anchor-true|")
    ax.plot(md, rows["abs_err_local_top1"], color="tab:purple", marker="o", ms=3, label="|local top1-true|")
    ax.plot(md, rows["abs_err_drift"], color="tab:blue", marker="o", ms=3, label="|drift-true|")
    ax.axhline(10, color="0.3", lw=0.8, ls=":")
    ax.set_ylabel("absolute error ft")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    im = axes[3].imshow(
        emissions.T,
        aspect="auto",
        origin="lower",
        extent=[md.min(), md.max(), delta_grid.min(), delta_grid.max()],
        cmap="viridis",
    )
    axes[3].plot(md, rows["delta_true"], color="white", lw=1.8, label="true delta")
    axes[3].plot(md, rows["delta_drift"], color="red", lw=1.3, label="drift path")
    axes[3].axhline(0, color="cyan", lw=1.0, label="anchor")
    axes[3].set_xlabel("MD")
    axes[3].set_ylabel("candidate delta")
    axes[3].legend(loc="best")
    fig.colorbar(im, ax=axes[3], label="emission corr at anchor+delta")
    fig.savefig(out / f"{cfg.well}_{ptype}_gradual_delta_drift.png", dpi=170)
    plt.close(fig)


def run_case(cfg: CFG) -> pd.DataFrame:
    h = load_horizontal(cfg)
    seq, ptype, break_md = build_sequence(cfg, h)
    delta_grid, emissions, rows = build_delta_emissions(cfg, h, seq)
    delta_path = viterbi_delta_drift(delta_grid, emissions, rows["MD_mid"].to_numpy(float), cfg)
    rows["delta_drift"] = delta_path
    rows["TVT_drift"] = rows["TVT_anchor"] + rows["delta_drift"]
    rows["abs_err_anchor"] = (rows["TVT_anchor"] - rows["TVT_true"]).abs()
    rows["abs_err_global_top1"] = (rows["TVT_top1_global"] - rows["TVT_true"]).abs()
    rows["abs_err_local_top1"] = (rows["TVT_top1_local"] - rows["TVT_true"]).abs()
    rows["abs_err_drift"] = (rows["TVT_drift"] - rows["TVT_true"]).abs()
    rows.to_csv(cfg.out_dir / f"{cfg.well}_{ptype}_gradual_delta_drift_rows.csv", index=False)
    summary = {
        "well": cfg.well,
        "period_type": ptype,
        "break_md": break_md,
        "n_periods": int(len(rows)),
        "slope_sigma_ft_per_1000md": cfg.slope_sigma_ft_per_1000md,
        "transition_weight": cfg.transition_weight,
        "rmse_anchor": rmse(rows["TVT_anchor"].to_numpy(float), rows["TVT_true"].to_numpy(float)),
        "rmse_global_top1": rmse(rows["TVT_top1_global"].to_numpy(float), rows["TVT_true"].to_numpy(float)),
        "rmse_local_top1": rmse(rows["TVT_top1_local"].to_numpy(float), rows["TVT_true"].to_numpy(float)),
        "rmse_drift": rmse(rows["TVT_drift"].to_numpy(float), rows["TVT_true"].to_numpy(float)),
        "median_abs_err_drift": float(rows["abs_err_drift"].median()),
        "median_abs_err_anchor": float(rows["abs_err_anchor"].median()),
    }
    pd.DataFrame([summary]).to_csv(cfg.out_dir / f"{cfg.well}_{ptype}_gradual_delta_drift_summary.csv", index=False)
    plot_case(cfg, rows, delta_grid, emissions, ptype, break_md)
    return pd.DataFrame([summary])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--well", type=str, default=CFG.well)
    parser.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    parser.add_argument("--slope-sigma-ft-per-1000md", type=float, default=CFG.slope_sigma_ft_per_1000md)
    parser.add_argument("--transition-weight", type=float, default=CFG.transition_weight)
    parser.add_argument("--delta-min-ft", type=float, default=CFG.delta_min_ft)
    parser.add_argument("--delta-max-ft", type=float, default=CFG.delta_max_ft)
    args = parser.parse_args()
    cfg = CFG(
        well=args.well,
        out_dir=args.out_dir,
        slope_sigma_ft_per_1000md=args.slope_sigma_ft_per_1000md,
        transition_weight=args.transition_weight,
        delta_min_ft=args.delta_min_ft,
        delta_max_ft=args.delta_max_ft,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    summary = run_case(cfg)
    print(summary.to_string(index=False))
    print(f"[gradual-drift-case] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
