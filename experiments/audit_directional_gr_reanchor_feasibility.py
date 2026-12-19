#!/usr/bin/env python3
"""Audit whether directional GR self-matches provide valid TVT reanchors."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    directional_gr_self_reference,
)


def fill_signal(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if finite.sum() < 2:
        raise ValueError("GR contains fewer than two finite samples")
    index = np.arange(values.size)
    return np.interp(index, index[finite], values[finite])


def physical_segments(md: np.ndarray, anchor: int, length_ft: float) -> list[tuple[int, int]]:
    result = []
    start = int(anchor)
    while start < len(md) - 4:
        end = int(np.searchsorted(md, md[start] + length_ft, side="right") - 1)
        end = min(max(end, start + 4), len(md) - 1)
        result.append((start, end))
        start = end
    return result


def process_well(path_string: str, segment_ft: float, cfg_dict: dict) -> tuple[list[dict], dict]:
    path = Path(path_string)
    with np.load(path, allow_pickle=False) as data:
        md = np.asarray(data["h_MD"], dtype=np.float32)
        z = np.asarray(data["h_Z"], dtype=np.float32)
        gr = fill_signal(data["h_GR"]).astype(np.float32)
        tvt = np.asarray(data["h_TVT"], dtype=np.float32)
        tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float32)
        visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
    anchor = int(np.flatnonzero(visible)[-1])
    md_t, z_t = torch.from_numpy(md), torch.from_numpy(z)
    gr_t, tvt_t = torch.from_numpy(gr), torch.from_numpy(tvt)
    cfg = SegmentParticleFilterConfig(**cfg_dict)
    rows = []
    for segment, (start, end) in enumerate(physical_segments(md, anchor, segment_ft)):
        match = directional_gr_self_reference(md_t, z_t, gr_t, tvt_t, start, end, cfg)
        if match is None:
            continue
        current_index = torch.arange(start + 1, end + 1)
        reference_index = match["reference_indices"].cpu()
        current_tvt = tvt_t[current_index]
        reference_tvt = tvt_t[reference_index]
        residual = reference_tvt - current_tvt
        rows.append({
            "well": path.stem,
            "segment": segment,
            "start_md": float(md[start]),
            "end_md": float(md[end]),
            "reference_start_md": float(md[int(reference_index[-1])]),
            "reference_end_md": float(md[int(reference_index[0])]),
            "reverse_correlation": float(match["reverse_correlation"]),
            "forward_correlation": float(match["forward_correlation"]),
            "confidence": float(match["confidence"]),
            "tvt_rmse_ft": float(torch.sqrt(torch.mean(residual.square()))),
            "tvt_mae_ft": float(torch.mean(residual.abs())),
            "tvt_bias_ft": float(torch.mean(residual)),
            "tvt_max_error_ft": float(torch.max(residual.abs())),
            "current_tvt_span_ft": float(current_tvt.max() - current_tvt.min()),
            "reference_tvt_span_ft": float(reference_tvt.max() - reference_tvt.min()),
        })
    return rows, {"well": path.stem, "segments": len(physical_segments(md, anchor, segment_ft))}


def pooled(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if len(values) else float("nan")


def save_figure(frame: pd.DataFrame, out_path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    axis = axes[0, 0]
    scatter = axis.scatter(frame.reverse_correlation, frame.tvt_rmse_ft,
                           c=frame.confidence, cmap="viridis", s=18, alpha=0.75)
    axis.set_xlabel("Reverse multiscale GR correlation")
    axis.set_ylabel("Reanchor TVT RMSE (ft)")
    axis.set_yscale("log")
    figure.colorbar(scatter, ax=axis, label="Detector confidence")
    axis = axes[0, 1]
    axis.scatter(frame.confidence, frame.tvt_rmse_ft, s=18, alpha=0.7, color="#2563eb")
    axis.set_xlabel("Detector confidence")
    axis.set_ylabel("Reanchor TVT RMSE (ft)")
    axis.set_yscale("log")
    axis = axes[1, 0]
    thresholds = np.linspace(0.0, 0.95, 20)
    precision_2, precision_5, coverage = [], [], []
    for threshold in thresholds:
        selected = frame.confidence >= threshold
        coverage.append(float(selected.mean()))
        precision_2.append(float((frame.loc[selected, "tvt_rmse_ft"] <= 2.0).mean()) if selected.any() else np.nan)
        precision_5.append(float((frame.loc[selected, "tvt_rmse_ft"] <= 5.0).mean()) if selected.any() else np.nan)
    axis.plot(thresholds, precision_2, label="Precision <=2 ft")
    axis.plot(thresholds, precision_5, label="Precision <=5 ft")
    axis.plot(thresholds, coverage, label="Fraction of detected matches")
    axis.set_xlabel("Confidence threshold")
    axis.set_ylim(0.0, 1.02)
    axis.legend()
    axis = axes[1, 1]
    ordered = frame.sort_values("tvt_rmse_ft")
    axis.plot(np.arange(len(ordered)), ordered.tvt_rmse_ft.to_numpy(), color="#334155")
    axis.axhline(2.0, color="#16a34a", ls="--", label="2 ft")
    axis.axhline(5.0, color="#f59e0b", ls="--", label="5 ft")
    axis.set_xlabel("Detected matches ordered by error")
    axis.set_ylabel("Reanchor TVT RMSE (ft)")
    axis.set_yscale("log")
    axis.legend()
    figure.savefig(out_path, dpi=170)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--segment-ft", type=float, default=128.0)
    parser.add_argument("--history-ft", type=float, default=4000.0)
    parser.add_argument("--minimum-gap-ft", type=float, default=64.0)
    parser.add_argument("--stride-ft", type=float, default=8.0)
    parser.add_argument("--minimum-correlation", type=float, default=0.45)
    parser.add_argument("--minimum-margin", type=float, default=0.05)
    parser.add_argument("--minimum-peak-margin", type=float, default=0.05)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--max-wells", type=int, default=0)
    args = parser.parse_args()
    paths = sorted(args.data_dir.glob("*.npz"))
    if args.max_wells > 0:
        indices = np.linspace(0, len(paths) - 1, min(args.max_wells, len(paths))).round().astype(int)
        paths = [paths[int(index)] for index in indices]
    cfg = SegmentParticleFilterConfig(
        matching_scales_ft=(8.0, 24.0, 64.0),
        matching_scale_weights=(0.20, 0.50, 0.30),
        self_correlation_history_ft=args.history_ft,
        self_correlation_minimum_gap_ft=args.minimum_gap_ft,
        self_correlation_stride_ft=args.stride_ft,
        self_correlation_minimum=args.minimum_correlation,
        self_correlation_minimum_margin=args.minimum_margin,
        self_correlation_minimum_peak_margin=args.minimum_peak_margin,
    )
    cfg_dict = {
        key: value for key, value in cfg.__dict__.items()
    }
    all_rows, wells, failures = [], [], {}
    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(paths)))) as pool:
        futures = {
            pool.submit(process_well, str(path), args.segment_ft, cfg_dict): path
            for path in paths
        }
        for number, future in enumerate(as_completed(futures), start=1):
            path = futures[future]
            try:
                rows, well = future.result()
                all_rows.extend(rows)
                wells.append(well)
            except Exception as error:
                failures[path.stem] = repr(error)
            if number % 50 == 0 or number == len(paths):
                print(json.dumps({"processed": number, "wells": len(paths), "matches": len(all_rows)}), flush=True)
    frame = pd.DataFrame(all_rows)
    if frame.empty:
        raise RuntimeError(f"No directional GR matches detected: {failures}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out_dir / "matches.csv", index=False)
    total_segments = int(sum(item["segments"] for item in wells))
    summary = {
        "wells": len(wells), "failures": failures, "segments": total_segments,
        "detected_matches": len(frame), "segment_coverage": len(frame) / max(total_segments, 1),
        "wells_with_matches": int(frame.well.nunique()),
        "pooled_reanchor_rmse_ft": pooled(frame.tvt_rmse_ft.to_numpy()),
        "precision_2ft": float((frame.tvt_rmse_ft <= 2.0).mean()),
        "precision_5ft": float((frame.tvt_rmse_ft <= 5.0).mean()),
        "median_reanchor_rmse_ft": float(frame.tvt_rmse_ft.median()),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    for threshold in (0.25, 0.50, 0.75):
        selected = frame[frame.confidence >= threshold]
        summary[f"confidence_{threshold:.2f}"] = {
            "matches": len(selected),
            "precision_2ft": float((selected.tvt_rmse_ft <= 2.0).mean()) if len(selected) else None,
            "precision_5ft": float((selected.tvt_rmse_ft <= 5.0).mean()) if len(selected) else None,
            "median_rmse_ft": float(selected.tvt_rmse_ft.median()) if len(selected) else None,
        }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_figure(frame, args.out_dir / "directional_reanchor_feasibility.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
