#!/usr/bin/env python3
"""Single-well test: can TVT continuity disambiguate typewell GR matches?

This is a diagnostic, not a production model.  For one well and one period
family, it builds:

1. emission[k, tvt] = corr(GR_h period k, GR_typewell window at candidate TVT)
2. a Viterbi path with a local continuity penalty between consecutive periods

The question is whether huge typewell false matches disappear once the path
must evolve continuously from the previous TVT.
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


@dataclass
class CFG:
    data_dir: Path = Path("data/raw/rogii-wellbore-geology-prediction/train")
    period_rows: Path = Path("outputs/gr_period_motifs/period_rows.csv")
    transition_rows: Path = Path("outputs/gr_period_persistence_rule/period_transition_rows.csv")
    out_dir: Path = Path("outputs/typewell_continuity_disambiguation_case")
    well: str = "543198e8"
    resample_n: int = 128
    typewell_half_window_ft: float = 8.0
    candidate_step_ft: float = 0.5
    transition_sigma_ft: float = 1.0
    start_sigma_ft: float = 2.0
    transition_weight: float = 0.25
    start_weight: float = 0.15
    max_jump_ft: float = 8.0


def load_horizontal(cfg: CFG) -> pd.DataFrame:
    h = pd.read_csv(cfg.data_dir / f"{cfg.well}__horizontal_well.csv")
    h["TVT_anchor"] = pd.Series(h["TVT_input"]).ffill().bfill().to_numpy(float)
    h["delta_anchor"] = h["TVT"].to_numpy(float) - h["TVT_anchor"].to_numpy(float)
    return h


def first_break_for_well(transitions: pd.DataFrame) -> pd.Series:
    t = transitions[
        transitions["repeat_bin"].isin(["changed", "most_changed"])
        & (pd.to_numeric(transitions["abs_d_delta"], errors="coerce") >= 1.0)
    ].copy()
    t["priority_ok"] = pd.to_numeric(t["repeat_break_score"], errors="coerce") >= 0.58
    tok = t[t["priority_ok"]].sort_values("MD_mid")
    if not tok.empty:
        return tok.iloc[0]
    return t.sort_values("MD_mid").iloc[0]


def build_sequence(cfg: CFG, h: pd.DataFrame) -> tuple[pd.DataFrame, str, float]:
    periods = pd.read_csv(cfg.period_rows, dtype={"well": str})
    transitions = pd.read_csv(cfg.transition_rows, dtype={"well": str})
    pw = periods[periods["well"].eq(cfg.well)].copy()
    tw = transitions[transitions["well"].eq(cfg.well)].copy()
    for c in ["period_id", "i0", "i1", "MD_mid", "delta_median"]:
        pw[c] = pd.to_numeric(pw[c], errors="coerce")
    for c in ["period_id", "MD_mid"]:
        tw[c] = pd.to_numeric(tw[c], errors="coerce")
    br = first_break_for_well(tw)
    ptype = str(br["period_type"])
    break_md = float(br["MD_mid"])
    seq = (
        pw[
            pw["period_type"].eq(ptype)
            & pw["in_eval_zone"].astype(bool)
            & (pw["MD_mid"] >= break_md)
        ]
        .sort_values("MD_mid")
        .reset_index(drop=True)
    )
    return seq, ptype, break_md


def build_emissions(cfg: CFG, h: pd.DataFrame, seq: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    tw = pd.read_csv(cfg.data_dir / f"{cfg.well}__typewell.csv")
    centers, bank = build_typewell_bank(tw, cfg)
    rows = []
    emissions = []
    for _, p in seq.iterrows():
        i0, i1 = int(p["i0"]), int(p["i1"])
        seg = h.iloc[i0 : i1 + 1]
        gr = resample_by_u(seg["GR"].to_numpy(float), cfg.resample_n)
        scores = corr_scores(gr, bank)
        emissions.append(scores)
        best_idx = int(np.nanargmax(scores))
        true_tvt = float(np.nanmedian(seg["TVT"].to_numpy(float)))
        anchor_tvt = float(np.nanmedian(seg["TVT_anchor"].to_numpy(float)))
        rows.append(
            {
                "period_id": int(p["period_id"]),
                "MD_mid": float(p["MD_mid"]),
                "TVT_true": true_tvt,
                "TVT_anchor": anchor_tvt,
                "TVT_top1": float(centers[best_idx]),
                "top1_score": float(scores[best_idx]),
                "top1_abs_err": float(abs(centers[best_idx] - true_tvt)),
                "delta_anchor": true_tvt - anchor_tvt,
            }
        )
    return centers, np.asarray(emissions, dtype=np.float32), pd.DataFrame(rows)


def viterbi_continuity(
    centers: np.ndarray,
    emissions: np.ndarray,
    anchor0: float,
    cfg: CFG,
) -> tuple[np.ndarray, np.ndarray]:
    e = np.nan_to_num(emissions, nan=-1e6).astype(np.float32)
    n_steps, n_states = e.shape
    dp = np.full((n_steps, n_states), -1e9, dtype=np.float32)
    back = np.full((n_steps, n_states), -1, dtype=np.int32)

    start_cost = ((centers - anchor0) / cfg.start_sigma_ft) ** 2
    dp[0] = e[0] - cfg.start_weight * start_cost.astype(np.float32)

    # Only allow local transitions. This implements the physical "no teleport"
    # constraint while keeping the path able to leave the anchor gradually.
    for k in range(1, n_steps):
        for j, tvt_j in enumerate(centers):
            lo = tvt_j - cfg.max_jump_ft
            hi = tvt_j + cfg.max_jump_ft
            m = (centers >= lo) & (centers <= hi)
            prev_idx = np.where(m)[0]
            if len(prev_idx) == 0:
                continue
            jump = centers[prev_idx] - tvt_j
            trans = cfg.transition_weight * ((jump / cfg.transition_sigma_ft) ** 2)
            vals = dp[k - 1, prev_idx] - trans.astype(np.float32)
            b = int(prev_idx[int(np.argmax(vals))])
            dp[k, j] = e[k, j] + float(np.max(vals))
            back[k, j] = b

    path_idx = np.zeros(n_steps, dtype=np.int32)
    path_idx[-1] = int(np.argmax(dp[-1]))
    for k in range(n_steps - 1, 0, -1):
        path_idx[k - 1] = back[k, path_idx[k]]
    return centers[path_idx], dp


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() == 0:
        return np.nan
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def plot_case(cfg: CFG, rows: pd.DataFrame, centers: np.ndarray, emissions: np.ndarray, path: np.ndarray, ptype: str, break_md: float) -> None:
    out = cfg.out_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    rows = rows.copy()
    rows["TVT_viterbi"] = path
    rows["viterbi_abs_err"] = (rows["TVT_viterbi"] - rows["TVT_true"]).abs()

    fig, axes = plt.subplots(3, 1, figsize=(15, 12), constrained_layout=True)
    fig.suptitle(
        f"{cfg.well} {ptype} | continuity-constrained typewell search "
        f"(sigma={cfg.transition_sigma_ft}ft, max_jump={cfg.max_jump_ft}ft)",
        fontsize=14,
    )

    ax = axes[0]
    ax.plot(rows["MD_mid"], rows["TVT_true"], color="black", lw=2, label="true")
    ax.plot(rows["MD_mid"], rows["TVT_anchor"], color="green", lw=1.4, label="anchor")
    ax.scatter(rows["MD_mid"], rows["TVT_top1"], color="tab:orange", s=24, label="emission top1")
    ax.plot(rows["MD_mid"], rows["TVT_viterbi"], color="tab:blue", lw=1.8, marker="o", ms=3, label="Viterbi continuity")
    ax.axvline(break_md, color="0.2", ls="--", lw=1)
    ax.set_ylabel("TVT")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    ax = axes[1]
    ax.plot(rows["MD_mid"], rows["top1_abs_err"], color="tab:orange", marker="o", ms=3, label="|top1-true|")
    ax.plot(rows["MD_mid"], rows["viterbi_abs_err"], color="tab:blue", marker="o", ms=3, label="|viterbi-true|")
    ax.axhline(10, color="0.3", lw=0.8, ls=":")
    ax.set_ylabel("absolute error ft")
    ax.legend(loc="best")
    ax.grid(alpha=0.15)

    im = axes[2].imshow(
        emissions.T,
        aspect="auto",
        origin="lower",
        extent=[rows["MD_mid"].min(), rows["MD_mid"].max(), centers.min(), centers.max()],
        cmap="viridis",
    )
    axes[2].plot(rows["MD_mid"], rows["TVT_true"], color="white", lw=1.8, label="true")
    axes[2].plot(rows["MD_mid"], rows["TVT_viterbi"], color="red", lw=1.3, label="viterbi")
    axes[2].plot(rows["MD_mid"], rows["TVT_anchor"], color="cyan", lw=1.0, label="anchor")
    axes[2].set_xlabel("MD")
    axes[2].set_ylabel("candidate TVT")
    axes[2].legend(loc="best")
    fig.colorbar(im, ax=axes[2], label="emission corr")

    fig.savefig(out / f"{cfg.well}_{ptype}_continuity_disambiguation.png", dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--well", type=str, default=CFG.well)
    parser.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    parser.add_argument("--transition-sigma-ft", type=float, default=CFG.transition_sigma_ft)
    parser.add_argument("--transition-weight", type=float, default=CFG.transition_weight)
    parser.add_argument("--max-jump-ft", type=float, default=CFG.max_jump_ft)
    args = parser.parse_args()
    cfg = CFG(
        well=args.well,
        out_dir=args.out_dir,
        transition_sigma_ft=args.transition_sigma_ft,
        transition_weight=args.transition_weight,
        max_jump_ft=args.max_jump_ft,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    h = load_horizontal(cfg)
    seq, ptype, break_md = build_sequence(cfg, h)
    centers, emissions, rows = build_emissions(cfg, h, seq)
    path, _ = viterbi_continuity(centers, emissions, float(rows.loc[0, "TVT_anchor"]), cfg)
    rows["TVT_viterbi"] = path
    rows["viterbi_abs_err"] = (rows["TVT_viterbi"] - rows["TVT_true"]).abs()
    rows.to_csv(cfg.out_dir / f"{cfg.well}_{ptype}_continuity_case_rows.csv", index=False)
    summary = {
        "well": cfg.well,
        "period_type": ptype,
        "break_md": break_md,
        "n_periods": int(len(rows)),
        "transition_sigma_ft": cfg.transition_sigma_ft,
        "transition_weight": cfg.transition_weight,
        "max_jump_ft": cfg.max_jump_ft,
        "rmse_anchor": rmse(rows["TVT_anchor"].to_numpy(float), rows["TVT_true"].to_numpy(float)),
        "rmse_top1": rmse(rows["TVT_top1"].to_numpy(float), rows["TVT_true"].to_numpy(float)),
        "rmse_viterbi": rmse(rows["TVT_viterbi"].to_numpy(float), rows["TVT_true"].to_numpy(float)),
        "median_abs_err_top1": float(rows["top1_abs_err"].median()),
        "median_abs_err_viterbi": float(rows["viterbi_abs_err"].median()),
    }
    pd.DataFrame([summary]).to_csv(cfg.out_dir / f"{cfg.well}_{ptype}_continuity_case_summary.csv", index=False)
    plot_case(cfg, rows, centers, emissions, path, ptype, break_md)
    print(pd.DataFrame([summary]).to_string(index=False))
    print(f"[continuity-case] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
