#!/usr/bin/env python3
"""Plot the fixed PF path and the local affine Typewell residual correction."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path-file", type=Path, required=True)
    parser.add_argument("--segments-file", type=Path, required=True)
    parser.add_argument("--out-file", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.path_file)
    seg = pd.read_csv(args.segments_file)
    md = df["MD"].to_numpy(float)
    accepted = seg[seg["accepted"].astype(bool)]

    fig, axes = plt.subplots(4, 1, figsize=(16, 13), constrained_layout=True)
    ax = axes[0]
    ax.plot(md, df["TVT_true"], lw=1.0, label="TVT vrai", color="black")
    ax.plot(md, df["PF_map"], lw=0.9, label="TVT PF fixe", color="tab:blue")
    ax.plot(md, df["TVT_affine_reading"], lw=0.9, label="lecture affine locale", color="tab:orange")
    ax.set_ylabel("TVT")
    ax.set_title("Trajectoire PF conservee; seule la lecture du Typewell est affine")
    ax.legend(ncol=3, loc="best")
    ax.grid(alpha=0.2)

    ax = axes[1]
    ax.plot(md, df["GR_h"], lw=0.8, label="GR_h", color="black")
    ax.plot(md, df["GR_typewell_at_map"], lw=0.8, label="Typewell(TVT PF)", color="tab:blue")
    ax.plot(md, df["GR_typewell_affine_refined"], lw=0.8, label="Typewell affine raffine", color="tab:orange")
    ax.set_ylabel("GR")
    ax.set_title("Projection avant/apres raffinement")
    ax.legend(ncol=3, loc="best")
    ax.grid(alpha=0.2)

    ax = axes[2]
    ax.plot(md, df["GR_residual_before"], lw=0.7, label="residu initial", color="tab:blue")
    ax.plot(md, df["GR_residual_after"], lw=0.7, label="residu affine", color="tab:orange")
    ax.axhline(0.0, color="black", lw=0.6)
    ax.set_ylabel("GR_h - projection")
    ax.set_title("Residu optimise directement")
    ax.legend(loc="best")
    ax.grid(alpha=0.2)

    ax = axes[3]
    x = np.arange(len(seg))
    ax.plot(x, seg["rmse_before"], "o-", ms=3, lw=0.8, label="RMSE avant")
    ax.plot(x, seg["rmse_after"], "o-", ms=3, lw=0.8, label="RMSE apres")
    ax.set_xlabel("segment")
    ax.set_ylabel("RMSE GR")
    ax.set_title(f"Segments acceptes: {len(accepted)}/{len(seg)}")
    ax.legend(loc="best")
    ax.grid(alpha=0.2)

    for row in accepted.itertuples():
        for ax in axes[:3]:
            ax.axvspan(row.segment_start_MD, row.segment_end_MD, color="tab:green", alpha=0.05)
    args.out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_file, dpi=160)
    print(args.out_file)


if __name__ == "__main__":
    main()
