#!/usr/bin/env python3
"""Plot before/after matching for a recursive local refinement run."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def interp(query: np.ndarray, tvt: np.ndarray, gr: np.ndarray) -> np.ndarray:
    return np.interp(query, tvt, gr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path-file", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--npz-file", type=Path, required=True)
    parser.add_argument("--out-file", type=Path, required=True)
    args = parser.parse_args()
    path = pd.read_csv(args.path_file)
    refined = pd.read_csv(args.run_dir / f"{args.path_file.stem}_recursive_refined.csv")
    with np.load(args.npz_file, allow_pickle=False) as archive:
        tw_tvt = np.asarray(archive["t_TVT"], dtype=float)
        tw_gr = np.asarray(archive["t_GR"], dtype=float)
    order = np.argsort(tw_tvt)
    tw_tvt, tw_gr = tw_tvt[order], tw_gr[order]
    md = path["MD"].to_numpy(float)
    visible = path["visible"].to_numpy(bool)
    gr_h = path["GR_h"].to_numpy(float)
    tvt_before = path["PF_map"].to_numpy(float)
    tvt_after = refined["PF_recursive_refined"].to_numpy(float)
    gr_before = path["GR_typewell_at_map"].to_numpy(float)
    gr_after = interp(tvt_after, tw_tvt, tw_gr)
    residual_before = gr_h - gr_before
    residual_after = gr_h - gr_after

    figure, axes = plt.subplots(4, 1, figsize=(17, 14), sharex=False, constrained_layout=True)
    axes[0].plot(md, path["TVT_true"], color="black", lw=0.8, alpha=0.65, label="TVT true (audit)")
    axes[0].plot(md, tvt_before, color="#777777", lw=0.9, label="PF map before")
    axes[0].plot(md, tvt_after, color="#d1495b", lw=1.0, label="recursive refined")
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best", ncol=3)

    axes[1].plot(md, gr_h, color="black", lw=0.7, label="GR_h")
    axes[1].plot(md, gr_before, color="#777777", lw=0.8, label="Typewell(TVT PF)")
    axes[1].plot(md, gr_after, color="#00798c", lw=0.8, label="Typewell(TVT refined)")
    axes[1].set_ylabel("GR")
    axes[1].legend(loc="best", ncol=3)

    axes[2].plot(md, residual_before, color="#777777", lw=0.75, label="residual before")
    axes[2].plot(md, residual_after, color="#d1495b", lw=0.75, label="residual after")
    axes[2].axhline(0.0, color="black", lw=0.6)
    axes[2].set_ylabel("GR_h - GR_proj")
    axes[2].legend(loc="best")

    pass_files = sorted(args.run_dir.glob("pass_*_segments.csv"))
    for pass_file in pass_files:
        segments = pd.read_csv(pass_file)
        axes[3].scatter(
            np.full(len(segments), int(pass_file.stem.split("_")[1])),
            segments["base_rmse_gr"], s=7, alpha=0.35, color="#777777",
        )
        axes[3].scatter(
            np.full(len(segments), int(pass_file.stem.split("_")[1])),
            segments["refined_rmse_gr"], s=7, alpha=0.45, color="#00798c",
        )
    axes[3].set_xlabel("recursive pass")
    axes[3].set_ylabel("segment GR RMSE")
    axes[3].set_title("Gray: before segment refinement | teal: after")
    axes[3].set_xticks(range(len(pass_files)))
    axes[3].set_xlim(-0.5, max(len(pass_files) - 0.5, 0.5))
    axes[0].axvline(md[np.flatnonzero(visible)[-1]], color="black", ls="--", lw=0.8)
    axes[1].axvline(md[np.flatnonzero(visible)[-1]], color="black", ls="--", lw=0.8)
    axes[2].axvline(md[np.flatnonzero(visible)[-1]], color="black", ls="--", lw=0.8)
    figure.savefig(args.out_file, dpi=180)
    plt.close(figure)
    print(args.out_file)


if __name__ == "__main__":
    main()
