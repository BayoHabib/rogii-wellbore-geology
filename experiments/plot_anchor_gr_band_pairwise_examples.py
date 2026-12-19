#!/usr/bin/env python3
"""Pairwise overlays between TVT-anchor and GR_h band descriptors.

This is a visualization helper for the stable-anchor GR band audit.  For a few
selected stable wells, it overlays the TVT deviation with one GR-derived curve at
a time so the GR behavior can be inspected without treating it as a matcher.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_anchor_gr_band_stable_npz import Config as BandConfig
from audit_anchor_gr_band_stable_npz import fill_by_axis, gradient, rolling_mean, rolling_quantile, rolling_rows
from run_tvt_hypothesis_bundle_real import Config as BundleConfig
from run_tvt_hypothesis_bundle_real import load_case


@dataclass
class Config:
    data_dir: str = "data/npz/rogii/train"
    metrics_csv: str = "outputs/anchor_gr_band_stable_npz_audit_full/stable_anchor_gr_band_metrics.csv"
    out_dir: str = "outputs/anchor_gr_band_pairwise_examples"
    wells: str = ""
    n_examples: int = 12
    smooth_md_ft: float = 32.0
    local_window_md_ft: float = 160.0
    anchor_half_window_md_ft: float = 160.0
    q_low: float = 0.10
    q_high: float = 0.90
    band_margin_frac: float = 0.15


def discover_npz(data_dir: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(data_dir.glob("*.npz"))}


def choose_wells(cfg: Config) -> list[str]:
    explicit = [w.strip() for w in str(cfg.wells).split(",") if w.strip()]
    if explicit:
        return explicit
    metrics = pd.read_csv(cfg.metrics_csv)
    picks: list[str] = []
    groups = [
        metrics.sort_values("future_vs_around_band_inside_frac"),
        metrics.sort_values("around_band_amp", ascending=False),
        metrics.sort_values("h0_rmse", ascending=False),
        metrics.sort_values("future_slope_abs_p95", ascending=False),
    ]
    per_group = max(1, int(np.ceil(float(cfg.n_examples) / len(groups))))
    for group in groups:
        for well in group["well"].head(per_group):
            well = str(well)
            if well not in picks:
                picks.append(well)
            if len(picks) >= int(cfg.n_examples):
                return picks
    return picks[: int(cfg.n_examples)]


def signed_outside_band(values: np.ndarray, low: float, high: float, margin: float) -> np.ndarray:
    lo = low - margin
    hi = high + margin
    above = np.maximum(values - hi, 0.0)
    below = np.maximum(lo - values, 0.0)
    return above - below


def normalize_for_overlay(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = float(np.nanmedian(x))
    q10 = float(np.nanpercentile(x, 10))
    q90 = float(np.nanpercentile(x, 90))
    scale = max(q90 - q10, 1e-6)
    return (x - med) / scale


def add_pair(ax: plt.Axes, md: np.ndarray, delta: np.ndarray, other: np.ndarray, name: str, color: str, anchor_md: float) -> None:
    ax.plot(md, delta, color="black", lw=1.1, label="TVT - anchor")
    ax.axhline(0.0, color="0.3", lw=0.8)
    ax.axvline(anchor_md, color="tab:green", lw=0.9)
    ax.set_ylabel("Delta TVT", color="black")
    ax.tick_params(axis="y", labelcolor="black")
    ax.grid(alpha=0.18)
    twin = ax.twinx()
    twin.plot(md, other, color=color, lw=0.95, label=name)
    twin.set_ylabel(name, color=color)
    twin.tick_params(axis="y", labelcolor=color)
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = twin.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="best", fontsize=8)


def plot_well(well_name: str, path: Path, cfg: Config, out_dir: Path) -> Path:
    bcfg = BundleConfig(data_dir=cfg.data_dir, md_stride=1, typewell_step_ft=4.0)
    well, _ = load_case(path, bcfg)
    md = np.asarray(well.md, dtype=float)
    gr = fill_by_axis(md, well.gr)
    tvt = fill_by_axis(md, well.tvt_true)
    anchor = int(well.anchor_index)
    anchor_tvt = float(well.tvt_input[anchor])
    hidden = (~well.observed_mask) & (np.arange(len(md)) > anchor)

    smooth = rolling_mean(gr, rolling_rows(md, cfg.smooth_md_ft))
    local_rows = rolling_rows(md, cfg.local_window_md_ft)
    local_low = rolling_quantile(smooth, local_rows, cfg.q_low)
    local_high = rolling_quantile(smooth, local_rows, cfg.q_high)
    local_amp = local_high - local_low
    local_center = 0.5 * (local_low + local_high)
    dgr = gradient(smooth, md)
    around = np.abs(md - md[anchor]) <= float(cfg.anchor_half_window_md_ft)
    band_low = float(np.nanquantile(smooth[around], cfg.q_low))
    band_high = float(np.nanquantile(smooth[around], cfg.q_high))
    band_amp = max(band_high - band_low, 1e-6)
    margin = float(cfg.band_margin_frac) * band_amp
    outside = signed_outside_band(smooth, band_low, band_high, margin)
    delta = tvt - anchor_tvt
    center_shift = local_center - float(local_center[anchor])
    amp_ratio = local_amp / band_amp

    fig, axes = plt.subplots(3, 2, figsize=(17, 12), sharex=True, constrained_layout=True)
    add_pair(axes[0, 0], md, delta, smooth, "GR smooth", "tab:blue", float(md[anchor]))
    axes[0, 0].fill_between(md, band_low - margin, band_high + margin, color="tab:blue", alpha=0.08)
    add_pair(axes[0, 1], md, delta, local_amp, "local GR amplitude", "tab:purple", float(md[anchor]))
    add_pair(axes[1, 0], md, delta, center_shift, "local band center shift", "tab:orange", float(md[anchor]))
    add_pair(axes[1, 1], md, delta, dgr, "dGR smooth / dMD", "tab:red", float(md[anchor]))
    add_pair(axes[2, 0], md, delta, outside, "signed outside anchor band", "tab:brown", float(md[anchor]))

    axes[2, 1].plot(md, normalize_for_overlay(delta), color="black", lw=1.1, label="TVT delta norm")
    axes[2, 1].plot(md, normalize_for_overlay(smooth), color="tab:blue", lw=0.8, label="GR smooth norm")
    axes[2, 1].plot(md, normalize_for_overlay(local_amp), color="tab:purple", lw=0.8, label="amp norm")
    axes[2, 1].plot(md, normalize_for_overlay(center_shift), color="tab:orange", lw=0.8, label="center norm")
    axes[2, 1].axhline(0.0, color="0.3", lw=0.8)
    axes[2, 1].axvline(md[anchor], color="tab:green", lw=0.9)
    axes[2, 1].fill_between(md, -4, 4, where=hidden, color="tab:green", alpha=0.04)
    axes[2, 1].set_ylabel("robust normalized")
    axes[2, 1].legend(loc="best", fontsize=8)
    axes[2, 1].grid(alpha=0.18)

    for ax in axes[-1, :]:
        ax.set_xlabel("MD")
    h0_rmse = float(np.sqrt(np.nanmean((delta[hidden]) ** 2))) if hidden.any() else float("nan")
    inside = float(np.mean(np.abs(outside[hidden]) < 1e-9)) if hidden.any() else float("nan")
    fig.suptitle(
        f"{well_name} | stable pairwise GR_h audit | H0 RMSE={h0_rmse:.2f} | "
        f"anchor band amp={band_amp:.1f} | future inside={inside:.2f}"
    )
    out_path = out_dir / f"{well_name}_pairwise_tvt_gr_band.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = discover_npz(Path(cfg.data_dir))
    wells = choose_wells(cfg)
    paths = []
    missing = []
    for well in wells:
        path = npz.get(well)
        if path is None:
            missing.append(well)
            continue
        paths.append(plot_well(well, path, cfg, out_dir))
    lines = [
        "# Anchor Stable Pairwise TVT/GR_h Figures",
        "",
        "Each figure overlays `TVT - anchor` against one GR-derived curve at a time.",
        "",
        "## Figures",
        "",
    ]
    for p in paths:
        lines.append(f"- `{p.as_posix()}`")
    if missing:
        lines += ["", "## Missing Wells", "", ", ".join(missing)]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[pairwise] wrote {len(paths)} figures to {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    for k, v in Config().__dict__.items():
        arg = "--" + k.replace("_", "-")
        p.add_argument(arg, type=type(v), default=v)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
