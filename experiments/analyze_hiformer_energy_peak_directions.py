#!/usr/bin/env python3
"""Analyze whether HiFormer h.block1 energy peaks encode TVT direction changes.

This is an analysis step before adding new architecture. It loads a trained
HiFormer checkpoint, extracts horizontal block activations, detects robust local
maxima in `h.block1` energy, and labels each event by the local change in
TVT_true - anchor before/after the peak.

The goal is to test the working hypothesis:

    h.block1 energy peaks are local rupture candidates, and the features around
    those peaks contain enough information to decide upward/downward/neutral.

Outputs:
  - event_table.csv
  - per_well_summary.csv
  - figures/<well>_energy_peak_directions.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from inspect_hiformer_conv_blocks_across_checkpoints import (  # noqa: E402
    activation_energy,
    build_model_for_checkpoint,
    forward_with_captures,
    load_modules,
    load_well,
    slice_model_outputs,
)


DEFAULT_CKPT = (
    ROOT
    / "outputs/runpod_hiformer_snapshot_20260707/hiformer_out_gr_causal_xyz_f1/fold1/best.pt"
)
DEFAULT_OUT = ROOT / "outputs/hiformer_energy_peak_direction_analysis"
DEFAULT_WELLS = ["37344c2a", "0dd99dc5", "ff8bb73a", "ed6e6e54", "91b301ce", "0dc5e64d"]


def robust01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0 or not np.isfinite(x).any():
        return np.zeros_like(x)
    lo, hi = np.nanpercentile(x, [2, 98])
    return np.clip((x - lo) / max(float(hi - lo), 1e-6), 0, 1).astype(np.float32)


def moving_average(x: np.ndarray, radius: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if radius <= 0 or len(x) == 0:
        return x.copy()
    k = 2 * radius + 1
    pad = np.pad(x, (radius, radius), mode="edge")
    return np.convolve(pad, np.ones(k, dtype=np.float32) / k, mode="valid")


def detect_local_peaks(
    energy: np.ndarray,
    md: np.ndarray,
    eval_mask: np.ndarray,
    quantile: float,
    min_distance_ft: float,
) -> list[int]:
    e = np.asarray(energy, dtype=np.float32)
    threshold = float(np.nanquantile(e[eval_mask], quantile)) if eval_mask.any() else float(np.nanquantile(e, quantile))
    candidates = []
    for i in range(1, len(e) - 1):
        if not eval_mask[i]:
            continue
        if e[i] >= threshold and e[i] >= e[i - 1] and e[i] >= e[i + 1]:
            candidates.append(i)
    candidates = sorted(candidates, key=lambda i: float(e[i]), reverse=True)
    selected: list[int] = []
    for i in candidates:
        if all(abs(float(md[i] - md[j])) >= min_distance_ft for j in selected):
            selected.append(i)
    return sorted(selected)


def window_mask(md: np.ndarray, center: float, lo: float, hi: float) -> np.ndarray:
    return (md >= center + lo) & (md <= center + hi)


def label_event(
    md: np.ndarray,
    delta: np.ndarray,
    eval_mask: np.ndarray,
    idx: int,
    before_ft: float,
    after_ft: float,
    gap_ft: float,
    direction_threshold_ft: float,
) -> dict[str, Any]:
    center = float(md[idx])
    before = window_mask(md, center, -before_ft, -gap_ft) & eval_mask & np.isfinite(delta)
    after = window_mask(md, center, gap_ft, after_ft) & eval_mask & np.isfinite(delta)
    if before.sum() < 5 or after.sum() < 5:
        return {
            "delta_before": np.nan,
            "delta_after": np.nan,
            "delta_change": np.nan,
            "direction": "insufficient",
            "n_before": int(before.sum()),
            "n_after": int(after.sum()),
        }
    delta_before = float(np.nanmedian(delta[before]))
    delta_after = float(np.nanmedian(delta[after]))
    change = delta_after - delta_before
    if change > direction_threshold_ft:
        direction = "up"
    elif change < -direction_threshold_ft:
        direction = "down"
    else:
        direction = "neutral"
    return {
        "delta_before": delta_before,
        "delta_after": delta_after,
        "delta_change": float(change),
        "direction": direction,
        "n_before": int(before.sum()),
        "n_after": int(after.sum()),
    }


def analyze_well(
    model,
    module,
    checkpoint: str,
    well_id: str,
    data_dir: Path,
    device: torch.device,
    args: argparse.Namespace,
    fig_dir: Path,
) -> list[dict[str, Any]]:
    well = load_well(module, well_id, data_dir)
    out, captures, orig_len = forward_with_captures(model, module, well, device)
    out = slice_model_outputs(out, orig_len)

    md = np.asarray(well["md"], dtype=np.float32)
    tvt = np.asarray(well["true_tvt"], dtype=np.float32)
    anchor = np.asarray(well["anchor_tvt"], dtype=np.float32)
    delta = tvt - anchor
    eval_mask = np.asarray(well["eval_mask"], dtype=bool) & np.isfinite(delta)
    gr = np.asarray(well["horizontal_x"][0], dtype=np.float32)

    layer = captures.get("horizontal_encoder.block1")
    if layer is None:
        raise RuntimeError("missing horizontal_encoder.block1 capture")
    energy_raw = activation_energy(layer, len(md))
    energy = moving_average(energy_raw, args.energy_smooth_radius)
    peaks = detect_local_peaks(energy, md, eval_mask, args.peak_quantile, args.min_peak_distance_ft)

    rows = []
    for rank, idx in enumerate(peaks, 1):
        lab = label_event(
            md,
            delta,
            eval_mask,
            idx,
            args.before_ft,
            args.after_ft,
            args.gap_ft,
            args.direction_threshold_ft,
        )
        rows.append(
            {
                "checkpoint": checkpoint,
                "well": well_id,
                "rank": rank,
                "idx": int(idx),
                "MD": float(md[idx]),
                "energy": float(energy[idx]),
                "GR": float(gr[idx]) if np.isfinite(gr[idx]) else np.nan,
                "TVT_true": float(tvt[idx]) if np.isfinite(tvt[idx]) else np.nan,
                "TVT_anchor": float(anchor[idx]) if np.isfinite(anchor[idx]) else np.nan,
                "delta_at_peak": float(delta[idx]) if np.isfinite(delta[idx]) else np.nan,
                **lab,
            }
        )

    plot_well(fig_dir / f"{well_id}_energy_peak_directions.png", well_id, md, gr, tvt, anchor, delta, eval_mask, energy, rows)
    return rows


def plot_well(
    path: Path,
    well_id: str,
    md: np.ndarray,
    gr: np.ndarray,
    tvt: np.ndarray,
    anchor: np.ndarray,
    delta: np.ndarray,
    eval_mask: np.ndarray,
    energy: np.ndarray,
    events: list[dict[str, Any]],
) -> None:
    colors = {"up": "#d62728", "down": "#1f77b4", "neutral": "#7f7f7f", "insufficient": "#ffbf00"}
    fig, axes = plt.subplots(4, 1, figsize=(18, 14), sharex=True, constrained_layout=True)
    fig.suptitle(f"{well_id} h.block1 energy peaks and TVT-anchor direction labels", fontsize=14)

    ax = axes[0]
    ax.plot(md, gr, color="0.25", lw=0.8, label="GR_h robust_z")
    if eval_mask.any():
        sc = ax.scatter(md[eval_mask], gr[eval_mask], c=delta[eval_mask], s=5, cmap="coolwarm", alpha=0.65)
        fig.colorbar(sc, ax=ax, fraction=0.015, label="TVT_true - anchor")
    for ev in events:
        ax.axvline(ev["MD"], color=colors.get(ev["direction"], "black"), lw=0.9, alpha=0.75)
    ax.set_ylabel("GR_h")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(md, tvt, color="black", lw=1.0, label="TVT true")
    ax.plot(md, anchor, color="#2ca02c", lw=0.9, label="anchor")
    for ev in events:
        ax.axvline(ev["MD"], color=colors.get(ev["direction"], "black"), lw=0.9, alpha=0.75)
    ax.set_ylabel("TVT")
    ax.legend(loc="upper right")

    ax = axes[2]
    ax.plot(md, delta, color="0.2", lw=0.9, label="TVT_true - anchor")
    ax.axhline(0, color="0.5", lw=0.7)
    for ev in events:
        ax.scatter(ev["MD"], ev["delta_at_peak"], color=colors.get(ev["direction"], "black"), s=30, zorder=5)
        if np.isfinite(ev.get("delta_before", np.nan)) and np.isfinite(ev.get("delta_after", np.nan)):
            ax.plot([ev["MD"], ev["MD"]], [ev["delta_before"], ev["delta_after"]], color=colors.get(ev["direction"], "black"), lw=2, alpha=0.65)
    ax.set_ylabel("delta TVT")
    ax.legend(loc="upper right")

    ax = axes[3]
    ax.plot(md, energy, color="#9467bd", lw=1.0, label="h.block1 energy")
    for ev in events:
        ax.scatter(ev["MD"], ev["energy"], color=colors.get(ev["direction"], "black"), s=35, zorder=5, label=ev["direction"])
    handles, labels = ax.get_legend_handles_labels()
    dedup = dict(zip(labels, handles))
    ax.legend(dedup.values(), dedup.keys(), loc="upper right", ncol=5)
    ax.set_ylabel("energy")
    ax.set_xlabel("MD")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def summarize(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return pd.DataFrame()
    rows = []
    for well, g in events.groupby("well"):
        valid = g[g["direction"].isin(["up", "down", "neutral"])]
        rows.append(
            {
                "well": well,
                "n_events": int(len(g)),
                "n_valid": int(len(valid)),
                "n_up": int((valid["direction"] == "up").sum()),
                "n_down": int((valid["direction"] == "down").sum()),
                "n_neutral": int((valid["direction"] == "neutral").sum()),
                "median_abs_change": float(np.nanmedian(np.abs(valid["delta_change"]))) if len(valid) else np.nan,
                "max_abs_change": float(np.nanmax(np.abs(valid["delta_change"]))) if len(valid) else np.nan,
                "mean_peak_energy": float(np.nanmean(valid["energy"])) if len(valid) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    p.add_argument("--data-dir", default=str(ROOT / "data/raw/rogii-wellbore-geology-prediction"))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--well", action="append", default=[])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--peak-quantile", type=float, default=0.96)
    p.add_argument("--min-peak-distance-ft", type=float, default=180.0)
    p.add_argument("--before-ft", type=float, default=220.0)
    p.add_argument("--after-ft", type=float, default=220.0)
    p.add_argument("--gap-ft", type=float, default=30.0)
    p.add_argument("--direction-threshold-ft", type=float, default=3.0)
    p.add_argument("--energy-smooth-radius", type=int, default=2)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    modules = load_modules()
    device = torch.device(args.device)
    model, _margs, _ckpt, module_key = build_model_for_checkpoint(Path(args.checkpoint), modules, device)
    module = modules[module_key]
    wells = args.well or DEFAULT_WELLS
    checkpoint_name = Path(args.checkpoint).as_posix()

    rows: list[dict[str, Any]] = []
    print(f"[energy-peaks] checkpoint={args.checkpoint} module={module_key} wells={wells} device={device}")
    for well in wells:
        print(f"[energy-peaks] {well}")
        rows.extend(analyze_well(model, module, checkpoint_name, well, Path(args.data_dir), device, args, fig_dir))
    events = pd.DataFrame(rows)
    events.to_csv(out_dir / "event_table.csv", index=False)
    summary = summarize(events)
    summary.to_csv(out_dir / "per_well_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"[energy-peaks] wrote {out_dir}")


if __name__ == "__main__":
    main()
