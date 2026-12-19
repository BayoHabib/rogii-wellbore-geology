#!/usr/bin/env python3
"""Render the observed horizontal GR for the most GR-stable wells."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument(
        "--stability-csv",
        type=Path,
        default=Path("outputs/anchor_baseline_gr_stable_wells/per_well_anchor_gr_stability.csv"),
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/stable_well_gr/native_gr_stable_wells.png"))
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--context-ft", type=float, default=512.0)
    parser.add_argument(
        "--gr-vs-tvt",
        action="store_true",
        help="plot raw GR_h against true TVT instead of colouring TVT by GR",
    )
    parser.add_argument(
        "--gr-on-tvt",
        action="store_true",
        help="draw raw GR_h as a wiggle carried by the TVT(MD) trajectory",
    )
    parser.add_argument("--gr-wiggle-ft", type=float, default=10.0)
    return parser.parse_args()


def _smooth(values: np.ndarray, width: int = 5) -> np.ndarray:
    kernel = np.full(width, 1.0 / width, dtype=np.float64)
    return np.convolve(values, kernel, mode="same")


def _gr_wiggle_on_tvt(md: np.ndarray, tvt: np.ndarray, gr: np.ndarray, width_ft: float) -> tuple[np.ndarray, np.ndarray]:
    """Place a robust-scaled raw GR trace perpendicular to TVT(MD)."""
    dx = np.gradient(md)
    dy = np.gradient(tvt)
    norm = np.hypot(dx, dy).clip(min=1.0e-6)
    normal_x, normal_y = -dy / norm, dx / norm
    median = np.median(gr)
    mad = np.median(np.abs(gr - median))
    amplitude = np.clip((gr - median) / max(1.4826 * mad, 1.0e-3), -3.0, 3.0)
    return md + float(width_ft) * amplitude * normal_x, tvt + float(width_ft) * amplitude * normal_y


def main() -> None:
    args = parse_args()
    summary = pd.read_csv(args.stability_csv).sort_values("gr_state_abs_p95").head(args.count)
    figure, axes = plt.subplots(len(summary), 1, figsize=(15, 2.7 * len(summary)), sharex=False, constrained_layout=True)
    axes = np.atleast_1d(axes)
    color_source = None
    for axis, row in zip(axes, summary.itertuples(index=False)):
        path = args.npz_root / f"{row.well}.npz"
        with np.load(path, allow_pickle=False) as archive:
            md = np.asarray(archive["h_MD"], dtype=np.float64)
            gr = np.asarray(archive["h_GR"], dtype=np.float64)
            tvt = np.asarray(archive["h_TVT"], dtype=np.float64)
            tvt_input = np.asarray(archive["h_TVT_input"], dtype=np.float64)
            visible = np.asarray(archive["h_visible_mask"], dtype=bool)
        valid = np.isfinite(md) & np.isfinite(gr) & np.isfinite(tvt)
        md, gr, tvt, tvt_input, visible = (
            md[valid], gr[valid], tvt[valid], tvt_input[valid], visible[valid]
        )
        anchor = np.flatnonzero(visible)
        anchor_md = md[anchor[-1]] if anchor.size else np.nan
        anchor_tvt = tvt_input[anchor[-1]] if anchor.size else tvt[0]
        window = md >= anchor_md - float(args.context_ft)
        md, gr, tvt, tvt_input, visible = (
            md[window], gr[window], tvt[window], tvt_input[window], visible[window]
        )
        tvt = tvt - anchor_tvt
        tvt_input = tvt_input - anchor_tvt
        if args.gr_on_tvt:
            gr_x, gr_y = _gr_wiggle_on_tvt(md, tvt, gr, args.gr_wiggle_ft)
            axis.plot(md, tvt, color="#111827", lw=0.9, label="TVT vrai", zorder=2)
            axis.plot(gr_x[visible], gr_y[visible], color="#ef4444", lw=0.65, label="GR_h brut visible", zorder=4)
            axis.plot(gr_x[~visible], gr_y[~visible], color="#2563eb", lw=0.65, label="GR_h brut a predire", zorder=4)
            axis.axvline(anchor_md, color="#16a34a", ls="--", lw=1.0, label="ancre")
            axis.axvspan(anchor_md, md[-1], color="#e2e8f0", alpha=0.55)
            axis.set_ylabel("TVT - TVT(ancre) (ft)")
            axis.set_title(
                f"{row.well} | TVT(MD) avec GR_h brut porte par la trajectoire | "
                f"GR-state p95={row.gr_state_abs_p95:.2f}",
                fontsize=10,
            )
            axis.legend(loc="upper right", fontsize=7)
            continue
        if args.gr_vs_tvt:
            axis.plot(tvt[visible], gr[visible], color="#ef4444", lw=0.75, label="GR_h brut visible")
            axis.plot(tvt[~visible], gr[~visible], color="#2563eb", lw=0.75, label="GR_h brut a predire")
            axis.axvline(0.0, color="#16a34a", ls="--", lw=1.0, label="TVT ancre")
            axis.set_xlabel("TVT - TVT(ancre) (ft)")
            axis.set_ylabel("GR_h brut")
            axis.set_title(
                f"{row.well} | GR_h lu dans la coordonnee TVT | GR-state p95={row.gr_state_abs_p95:.2f}",
                fontsize=10,
            )
            axis.legend(loc="upper right", fontsize=7)
            continue
        points = np.stack([md, tvt], axis=1)
        segments = np.stack([points[:-1], points[1:]], axis=1)
        color_source = LineCollection(
            segments,
            array=gr[:-1],
            cmap="viridis",
            norm=plt.Normalize(0.0, 200.0, clip=True),
            linewidth=1.8,
            zorder=3,
        )
        axis.add_collection(color_source)
        axis.plot(md, tvt, color="#111827", lw=0.45, alpha=0.55, zorder=2, label="TVT vrai")
        axis.plot(md[visible], tvt_input[visible], color="#ef4444", lw=1.0, zorder=4, label="TVT visible")
        axis.axvline(anchor_md, color="#16a34a", ls="--", lw=1.0)
        axis.axvspan(anchor_md, md[-1], color="#e2e8f0", alpha=0.55)
        axis.set_xlim(md.min(), md.max())
        margin = max(1.0, 0.05 * np.ptp(tvt))
        axis.set_ylim(tvt.min() - margin, tvt.max() + margin)
        axis.set_ylabel("TVT - TVT(ancre) (ft)")
        axis.set_title(
            f"{row.well} | GR-state p95={row.gr_state_abs_p95:.2f} | "
            f"ancre MD={anchor_md:.0f} ft",
            fontsize=10,
        )
        axis.legend(loc="upper right", fontsize=7)
    if not args.gr_vs_tvt:
        axes[-1].set_xlabel("MD (ft); gris = zone a predire")
    if color_source is not None and not args.gr_vs_tvt:
        colorbar = figure.colorbar(color_source, ax=axes, pad=0.01, shrink=0.92)
        colorbar.set_label("GR_h brut")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=180)
    print(args.out)


if __name__ == "__main__":
    main()
