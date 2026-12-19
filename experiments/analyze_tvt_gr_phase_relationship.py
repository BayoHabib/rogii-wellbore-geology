#!/usr/bin/env python3
"""Analyze relationships between TVT episode dynamics and GR behavior."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def rho(x: pd.Series, y: pd.Series) -> float:
    m = np.isfinite(x.to_numpy(float)) & np.isfinite(y.to_numpy(float))
    if m.sum() < 8 or np.std(x.to_numpy(float)[m]) < 1e-9 or np.std(y.to_numpy(float)[m]) < 1e-9:
        return float("nan")
    return float(spearmanr(x.to_numpy(float)[m], y.to_numpy(float)[m]).statistic)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, default=Path("outputs/gr_before_after_tvt_episodes_v2/episodes_before_during_after.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gr_tvt_phase_relationship"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.episodes)
    d["gr_std_change_after"] = d["after_gr_std"] - d["before_gr_std"]
    d["gr_std_change_episode"] = d["episode_gr_std"] - d["before_gr_std"]
    d["residual_change_episode"] = d["episode_gr_residual_rmse"] - d["before_gr_residual_rmse"]
    d["residual_change_after"] = d["after_gr_residual_rmse"] - d["episode_gr_residual_rmse"]
    d["peak_change_episode"] = d["episode_gr_peaks"] - d["before_gr_peaks"]
    d["peak_change_after"] = d["after_gr_peaks"] - d["episode_gr_peaks"]
    d.to_csv(args.out_dir / "episodes_with_changes.csv", index=False)

    rows = []
    groups = [("all", "all", d)]
    groups += [(r, "all", g) for r, g in d.groupby("regime")]
    groups += [(r, p, g) for (r, p), g in d.groupby(["regime", "tvt_phase"])]
    pairs = [
        ("delta_range_vs_gr_std_episode", "episode_delta_tvt_range", "gr_std_change_episode"),
        ("delta_range_vs_residual_episode", "episode_delta_tvt_range", "residual_change_episode"),
        ("entry_change_vs_gr_std", "tvt_entry_change_ft", "gr_std_change_episode"),
        ("exit_change_vs_gr_std_after", "tvt_exit_change_ft", "gr_std_change_after"),
        ("delta_range_vs_peak_change", "episode_delta_tvt_range", "peak_change_episode"),
        ("delta_range_vs_residual_after", "episode_delta_tvt_range", "residual_change_after"),
    ]
    for regime, phase, g in groups:
        row = {"regime": regime, "phase": phase, "episodes": len(g)}
        for name, x, y in pairs:
            row[name] = rho(g[x], g[y])
        for c in ["gr_std_change_episode", "residual_change_episode", "peak_change_episode"]:
            row[c + "_median"] = float(g[c].median()) if len(g) else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(args.out_dir / "phase_relationships.csv", index=False)
    print(out[out.phase.eq("all")].to_string(index=False))


if __name__ == "__main__":
    main()
