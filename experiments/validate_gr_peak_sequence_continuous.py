"""Validate a continuous mechanism in the GR peak sequence.

This is not a peak-pair sign test.

For each well we:

1. Smooth GR_h and detect retained local maxima.
2. Turn the retained peak sequence into a continuous peak-envelope curve P(MD)
   by smoothing peak heights along event index, then interpolating along MD.
3. Use the anchor as reference:

       dP(MD) = P(MD) - P(anchor)

4. Test whether TVT dynamics are explained by the continuous peak sequence:

       TVT(MD) - TVT(anchor)  vs  -dP(MD)
       TVT(MD2)-TVT(MD1)      vs  -(P(MD2)-P(MD1))

The second relation is the core differential test.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from validate_gr_peak_to_higher_peak_tvt import (  # noqa: E402
    CFG as PeakCFG,
    analyze_well,
    load_index,
)


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/gr_peak_sequence_continuous"
    smooth_half_width_md: float = 2.0
    min_peak_distance_md: float = 20.0
    peak_event_smooth: int = 9
    interval_steps_md: str = "25,50,100,200"
    interval_start_stride_md: float = 25.0
    max_saved_point_rows: int = 500_000
    top_wells: int = 12


def finite_corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 3:
        return np.nan, np.nan, int(m.sum())
    xs = pd.Series(x[m])
    ys = pd.Series(y[m])
    pearson = float(xs.corr(ys, method="pearson"))
    spearman = float(xs.corr(ys, method="spearman"))
    return pearson, spearman, int(m.sum())


def smooth_peak_heights(peak_gr: np.ndarray, event_window: int) -> np.ndarray:
    event_window = max(1, int(event_window))
    if event_window % 2 == 0:
        event_window += 1
    s = pd.Series(np.asarray(peak_gr, dtype=float))
    med = s.rolling(event_window, center=True, min_periods=1).median()
    mean = med.rolling(event_window, center=True, min_periods=1).mean()
    return mean.to_numpy(dtype=np.float32)


def interpolate_peak_curve(md: np.ndarray, peak_idx: np.ndarray, peak_values: np.ndarray) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    peak_idx = np.asarray(peak_idx, dtype=int)
    peak_values = np.asarray(peak_values, dtype=float)
    if len(peak_idx) < 2:
        return np.full(len(md), np.nan, dtype=np.float32)
    xp = md[peak_idx]
    fp = peak_values
    m = np.isfinite(xp) & np.isfinite(fp)
    if int(m.sum()) < 2:
        return np.full(len(md), np.nan, dtype=np.float32)
    xp = xp[m]
    fp = fp[m]
    order = np.argsort(xp)
    xp = xp[order]
    fp = fp[order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full(len(md), np.nan, dtype=np.float32)
    out = np.interp(md, xp, fp, left=fp[0], right=fp[-1])
    return out.astype(np.float32)


def gradient_by_md(md: np.ndarray, values: np.ndarray) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.full(len(md), np.nan, dtype=np.float32)
    m = np.isfinite(md) & np.isfinite(values)
    if int(m.sum()) < 3:
        return out
    idx = np.flatnonzero(m)
    out[idx] = np.gradient(values[idx], md[idx]).astype(np.float32)
    return out


def build_well_continuous_rows(path: Path, cfg: CFG) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any] | None, dict[str, np.ndarray] | None]:
    peak_cfg = PeakCFG(
        npz_root=cfg.npz_root,
        split=cfg.split,
        out_dir=cfg.out_dir,
        smooth_half_width_md=cfg.smooth_half_width_md,
        min_peak_distance_md=cfg.min_peak_distance_md,
        top_wells=cfg.top_wells,
    )
    _, meta, arr = analyze_well(path, peak_cfg)
    if meta is None or arr is None:
        return pd.DataFrame(), pd.DataFrame(), meta, arr

    well = str(meta["well"])
    md = arr["md"]
    gr = arr["gr"]
    gr_smooth = arr["gr_smooth"]
    tvt = arr["tvt"]
    tvt_input = arr["tvt_input"]
    eval_mask = arr["eval_mask"].astype(bool)
    peaks = arr["peaks"]
    if len(peaks) < 3:
        return pd.DataFrame(), pd.DataFrame(), meta, arr

    peak_values = smooth_peak_heights(gr_smooth[peaks], cfg.peak_event_smooth)
    peak_curve = interpolate_peak_curve(md, peaks, peak_values)
    peak_slope = gradient_by_md(md, peak_curve)
    anchor_idx = int(meta["anchor_idx"])
    anchor_tvt = float(meta["anchor_tvt"])
    anchor_md = float(meta["anchor_md"])
    peak_anchor = float(peak_curve[anchor_idx]) if np.isfinite(peak_curve[anchor_idx]) else np.nan
    if not np.isfinite(peak_anchor):
        return pd.DataFrame(), pd.DataFrame(), meta, arr
    dpeak = peak_curve - peak_anchor

    idx = np.flatnonzero(eval_mask & np.isfinite(tvt) & np.isfinite(dpeak) & np.isfinite(peak_slope))
    point_rows = pd.DataFrame(
        {
            "well": well,
            "row_idx": idx,
            "MD": md[idx],
            "TVT": tvt[idx],
            "anchor_idx": anchor_idx,
            "anchor_md": anchor_md,
            "anchor_tvt": anchor_tvt,
            "target_delta_TVT": tvt[idx] - anchor_tvt,
            "peak_curve": peak_curve[idx],
            "peak_anchor": peak_anchor,
            "dpeak": dpeak[idx],
            "neg_dpeak": -dpeak[idx],
            "peak_slope": peak_slope[idx],
            "neg_peak_slope": -peak_slope[idx],
            "md_since_anchor": md[idx] - anchor_md,
        }
    )

    interval_rows: list[dict[str, Any]] = []
    steps = [float(x) for x in str(cfg.interval_steps_md).split(",") if str(x).strip()]
    eval_idx = np.flatnonzero(eval_mask)
    for step_md in steps:
        last_start_md = -np.inf
        for start in eval_idx:
            start = int(start)
            if float(md[start]) < last_start_md + float(cfg.interval_start_stride_md):
                continue
            last_start_md = float(md[start])
            end_md = float(md[start] + step_md)
            end = int(np.searchsorted(md, end_md, side="left"))
            if end >= len(md) or end <= start:
                continue
            if not bool(eval_mask[end]):
                continue
            dmd = float(md[end] - md[start])
            if not np.isfinite(dmd) or dmd <= 0:
                continue
            dtvt = float(tvt[end] - tvt[start])
            dp = float(peak_curve[end] - peak_curve[start])
            if not np.isfinite(dtvt) or not np.isfinite(dp):
                continue
            interval_rows.append(
                {
                    "well": well,
                    "step_md": step_md,
                    "start_idx": start,
                    "end_idx": end,
                    "md_start": float(md[start]),
                    "md_end": float(md[end]),
                    "dmd": dmd,
                    "dtvt": dtvt,
                    "dtvt_per_md": dtvt / dmd,
                    "dpeak": dp,
                    "neg_dpeak": -dp,
                    "dpeak_per_md": dp / dmd,
                    "neg_dpeak_per_md": -dp / dmd,
                    "start_delta_TVT": float(tvt[start] - anchor_tvt),
                    "end_delta_TVT": float(tvt[end] - anchor_tvt),
                    "start_dpeak_anchor": float(dpeak[start]),
                    "end_dpeak_anchor": float(dpeak[end]),
                }
            )

    arr_out = {
        **arr,
        "peak_curve": peak_curve,
        "peak_slope": peak_slope,
        "dpeak": dpeak,
        "peak_event_values": peak_values,
    }
    meta_out = {
        **meta,
        "peak_anchor": peak_anchor,
        "peak_event_smooth": int(cfg.peak_event_smooth),
        "n_retained_peaks": int(len(peaks)),
    }
    return point_rows, pd.DataFrame(interval_rows), meta_out, arr_out


def summarize_points(points: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if points.empty:
        return pd.DataFrame()
    for feature in ["neg_dpeak", "neg_peak_slope", "md_since_anchor"]:
        p, s, n = finite_corr(points[feature].to_numpy(), points["target_delta_TVT"].to_numpy())
        rows.append(
            {
                "level": "point",
                "feature": feature,
                "target": "target_delta_TVT",
                "n": n,
                "pearson": p,
                "spearman": s,
            }
        )
    return pd.DataFrame(rows)


def summarize_intervals(intervals: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if intervals.empty:
        return pd.DataFrame()
    for step, sub in intervals.groupby("step_md"):
        for feature, target in [
            ("neg_dpeak", "dtvt"),
            ("neg_dpeak_per_md", "dtvt_per_md"),
            ("start_dpeak_anchor", "dtvt"),
        ]:
            p, s, n = finite_corr(sub[feature].to_numpy(), sub[target].to_numpy())
            sign_ok = np.sign(sub[feature].to_numpy()) == np.sign(sub[target].to_numpy())
            finite = np.isfinite(sub[feature].to_numpy()) & np.isfinite(sub[target].to_numpy())
            nonzero = finite & (np.sign(sub[feature].to_numpy()) != 0) & (np.sign(sub[target].to_numpy()) != 0)
            rows.append(
                {
                    "level": "interval",
                    "step_md": float(step),
                    "feature": feature,
                    "target": target,
                    "n": int(finite.sum()),
                    "pearson": p,
                    "spearman": s,
                    "sign_match_rate": float(sign_ok[nonzero].mean()) if int(nonzero.sum()) else np.nan,
                    "nonzero_n": int(nonzero.sum()),
                }
            )
    return pd.DataFrame(rows)


def plot_global(points: pd.DataFrame, intervals: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    if not points.empty:
        sample = points.sample(min(len(points), 250_000), random_state=42)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(sample["neg_dpeak"], sample["target_delta_TVT"], s=4, alpha=0.18)
        ax.axhline(0, color="black", lw=1)
        ax.axvline(0, color="black", lw=1)
        ax.set_title("Point relation: TVT-anchor vs -(peak curve-anchor)")
        ax.set_xlabel("-(P(MD) - P(anchor))")
        ax.set_ylabel("TVT(MD) - TVT(anchor)")
        p = out_dir / "point_delta_tvt_vs_neg_dpeak.png"
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)

    if not intervals.empty:
        for step in sorted(intervals["step_md"].unique()):
            sub = intervals[intervals["step_md"] == step]
            sample = sub.sample(min(len(sub), 200_000), random_state=42)
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.scatter(sample["neg_dpeak"], sample["dtvt"], s=5, alpha=0.20)
            ax.axhline(0, color="black", lw=1)
            ax.axvline(0, color="black", lw=1)
            ax.set_title(f"Interval relation, step {step:g} ft: dTVT vs -dP")
            ax.set_xlabel("-(P(MD2) - P(MD1))")
            ax.set_ylabel("TVT(MD2) - TVT(MD1)")
            p = out_dir / f"interval_step_{step:g}_dtvt_vs_neg_dpeak.png"
            fig.tight_layout()
            fig.savefig(p, dpi=160)
            plt.close(fig)
            paths.append(p)
    return paths


def plot_well_examples(
    points: pd.DataFrame,
    arrays: dict[str, dict[str, np.ndarray]],
    out_dir: Path,
    top_wells: int,
) -> list[Path]:
    paths: list[Path] = []
    if points.empty:
        return paths
    ex_dir = out_dir / "well_examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    rank = (
        points.groupby("well")
        .agg(n=("row_idx", "size"), abs_delta=("target_delta_TVT", lambda x: float(np.nanmedian(np.abs(x)))))
        .reset_index()
    )
    selected = rank.sort_values(["abs_delta", "n"], ascending=False)["well"].head(top_wells).tolist()
    for well in selected:
        arr = arrays.get(well)
        sub = points[points["well"] == well]
        if arr is None or sub.empty:
            continue
        md = arr["md"]
        gr = arr["gr"]
        gr_smooth = arr["gr_smooth"]
        tvt = arr["tvt"]
        tvt_input = arr["tvt_input"]
        peaks = arr["peaks"]
        peak_curve = arr["peak_curve"]
        dpeak = arr["dpeak"]
        fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, gridspec_kw={"height_ratios": [1.1, 0.9, 0.9]})

        ax = axes[0]
        ax.plot(md, gr, color="0.78", lw=0.8, label="GR_h")
        ax.plot(md, gr_smooth, color="0.15", lw=1.0, label="GR_h smooth")
        ax.plot(md, peak_curve, color="tab:red", lw=1.7, label="continuous peak curve P(MD)")
        ax.scatter(md[peaks], gr_smooth[peaks], s=14, color="tab:purple", alpha=0.8, label="peaks")
        ax.set_ylabel("GR / P")
        ax.set_title(f"{well}: continuous peak-sequence mechanism")
        ax.legend(loc="upper right")

        ax = axes[1]
        ax.plot(md, tvt, color="black", lw=1.2, label="TVT true")
        ax.plot(md, tvt_input, color="tab:green", lw=1.0, alpha=0.8, label="TVT_input")
        ax.set_ylabel("TVT")
        ax.legend(loc="upper right")

        ax = axes[2]
        ax.plot(md, -dpeak, color="tab:red", lw=1.2, label="-(P-P_anchor)")
        ax.plot(sub["MD"], sub["target_delta_TVT"], color="black", lw=1.1, label="TVT-anchor")
        ax.axhline(0, color="0.3", lw=0.8)
        ax.set_xlabel("MD")
        ax.set_ylabel("relative")
        ax.legend(loc="upper right")
        p = ex_dir / f"{well}_continuous_peak_sequence.png"
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)
    return paths


def write_report(
    cfg: CFG,
    point_summary: pd.DataFrame,
    interval_summary: pd.DataFrame,
    fig_paths: list[Path],
    out_dir: Path,
) -> None:
    lines: list[str] = []
    lines.append("# Continuous GR peak-sequence validation\n")
    lines.append("## Formulation\n")
    lines.append("Retained GR peaks are converted into a continuous curve `P(MD)`.")
    lines.append("The anchor provides `P(anchor)`. The tested relations are:\n")
    lines.append("- cumulative: `TVT-anchor` vs `-(P-P_anchor)`")
    lines.append("- differential: `TVT(MD2)-TVT(MD1)` vs `-(P(MD2)-P(MD1))`\n")
    lines.append("## Configuration\n")
    for k, v in asdict(cfg).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    lines.append("## Point summary\n")
    lines.append("```csv\n" + point_summary.to_csv(index=False) + "```" if not point_summary.empty else "No point rows.")
    lines.append("")
    lines.append("## Interval summary\n")
    lines.append("```csv\n" + interval_summary.to_csv(index=False) + "```" if not interval_summary.empty else "No interval rows.")
    lines.append("")
    lines.append("## Figures\n")
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    (out_dir / "continuous_peak_sequence_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    parser.add_argument("--min-peak-distance-md", type=float, default=CFG.min_peak_distance_md)
    parser.add_argument("--peak-event-smooth", type=int, default=CFG.peak_event_smooth)
    parser.add_argument("--interval-steps-md", default=CFG.interval_steps_md)
    parser.add_argument("--interval-start-stride-md", type=float, default=CFG.interval_start_stride_md)
    parser.add_argument("--max-saved-point-rows", type=int, default=CFG.max_saved_point_rows)
    parser.add_argument("--top-wells", type=int, default=CFG.top_wells)
    args = parser.parse_args()
    cfg = CFG(
        npz_root=args.npz_root,
        split=args.split,
        out_dir=args.out_dir,
        smooth_half_width_md=args.smooth_half_width_md,
        min_peak_distance_md=args.min_peak_distance_md,
        peak_event_smooth=args.peak_event_smooth,
        interval_steps_md=args.interval_steps_md,
        interval_start_stride_md=args.interval_start_stride_md,
        max_saved_point_rows=args.max_saved_point_rows,
        top_wells=args.top_wells,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = load_index(Path(cfg.npz_root), cfg.split)
    point_frames: list[pd.DataFrame] = []
    interval_frames: list[pd.DataFrame] = []
    metas: list[dict[str, Any]] = []
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for path in paths:
        p_rows, i_rows, meta, arr = build_well_continuous_rows(path, cfg)
        if meta is not None:
            metas.append(meta)
        if arr is not None and meta is not None:
            arrays[str(meta["well"])] = arr
        if not p_rows.empty:
            point_frames.append(p_rows)
        if not i_rows.empty:
            interval_frames.append(i_rows)

    points = pd.concat(point_frames, ignore_index=True) if point_frames else pd.DataFrame()
    intervals = pd.concat(interval_frames, ignore_index=True) if interval_frames else pd.DataFrame()
    meta_df = pd.DataFrame(metas)
    point_summary = summarize_points(points)
    interval_summary = summarize_intervals(intervals)

    saved_points = points
    if len(saved_points) > cfg.max_saved_point_rows:
        saved_points = saved_points.sample(cfg.max_saved_point_rows, random_state=42)
    saved_points.to_csv(out_dir / "continuous_peak_sequence_points.csv.gz", index=False)
    intervals.to_csv(out_dir / "continuous_peak_sequence_intervals.csv.gz", index=False)
    meta_df.to_csv(out_dir / "continuous_peak_sequence_well_meta.csv", index=False)
    point_summary.to_csv(out_dir / "continuous_peak_sequence_point_summary.csv", index=False)
    interval_summary.to_csv(out_dir / "continuous_peak_sequence_interval_summary.csv", index=False)

    fig_paths = plot_global(points, intervals, out_dir)
    fig_paths.extend(plot_well_examples(points, arrays, out_dir, cfg.top_wells))
    (out_dir / "figures.txt").write_text("\n".join(str(p) for p in fig_paths), encoding="utf-8")
    write_report(cfg, point_summary, interval_summary, fig_paths, out_dir)

    print(f"[continuous-peak-sequence] wrote {out_dir}")
    print("Point summary")
    print(point_summary.to_string(index=False) if not point_summary.empty else "empty")
    print("Interval summary")
    print(interval_summary.to_string(index=False) if not interval_summary.empty else "empty")
    print(f"[continuous-peak-sequence] report {out_dir / 'continuous_peak_sequence_report.md'}")


if __name__ == "__main__":
    main()
