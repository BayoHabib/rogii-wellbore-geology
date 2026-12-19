"""Audit horizontal-to-typewell interval correspondence.

This deliberately does not compare GR.

The object of study is not a point prediction.  For every consecutive
horizontal segment with known TVT_h:

    [TVT_h[i], TVT_h[i + 1]]

we find the contiguous set of native typewell intervals:

    [TVT_t[j], TVT_t[j + 1]]

that intersects that horizontal TVT interval.  The audit measures whether this
interval correspondence is fine and homogeneous enough to support later
prediction from a typewell interval to a punctual TVT_h.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/audit_typewell_interval_correspondence"
    max_wells: int = 0
    diagnostic_wells: int = 16
    export_segment_level: bool = False


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    out: list[Path] = []
    for row in rows:
        p = Path(row["path"])
        out.append(p if p.is_absolute() or p.exists() else npz_root / p)
    return out


def unique_sorted_tvt(t_tvt: np.ndarray) -> np.ndarray:
    tvt = np.asarray(t_tvt, dtype=float)
    tvt = tvt[np.isfinite(tvt)]
    tvt = np.sort(tvt)
    if len(tvt) == 0:
        return tvt
    keep = np.concatenate([[True], np.diff(tvt) > 1e-9])
    return tvt[keep]


def locate_interval_idx(values: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=float)
    n_intervals = max(len(axis) - 1, 0)
    idx = np.full(len(x), -1, dtype=np.int64)
    alpha = np.full(len(x), np.nan, dtype=np.float32)
    if n_intervals <= 0:
        return idx, np.zeros(len(x), dtype=bool), alpha

    inside = np.isfinite(x) & (x >= axis[0]) & (x <= axis[-1])
    right = np.searchsorted(axis, x[inside], side="right")
    right = np.clip(right, 1, len(axis) - 1)
    left = right - 1
    idx_inside = left.astype(np.int64)
    width = np.maximum(axis[idx_inside + 1] - axis[idx_inside], 1e-9)
    alpha_inside = (x[inside] - axis[idx_inside]) / width
    idx[inside] = idx_inside
    alpha[inside] = np.clip(alpha_inside, 0.0, 1.0).astype(np.float32)
    return idx, inside, alpha


def finite_last_anchor(tvt_input: np.ndarray, anchor_interval_idx: np.ndarray) -> tuple[int | None, float | None, int | None]:
    m = np.isfinite(tvt_input) & (anchor_interval_idx >= 0)
    if not np.any(m):
        return None, None, None
    rows = np.flatnonzero(m)
    r = int(rows[-1])
    return r, float(tvt_input[r]), int(anchor_interval_idx[r])


def safe_stats(x: np.ndarray) -> dict[str, float]:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return {"mean": float("nan"), "median": float("nan"), "p90": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "mean": float(np.mean(y)),
        "median": float(np.median(y)),
        "p90": float(np.percentile(y, 90)),
        "p95": float(np.percentile(y, 95)),
        "max": float(np.max(y)),
    }


def interval_width_stats(axis: np.ndarray, lo_idx: np.ndarray, hi_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    widths = axis[1:] - axis[:-1]
    mean_width = np.full(len(lo_idx), np.nan, dtype=np.float32)
    cv_width = np.full(len(lo_idx), np.nan, dtype=np.float32)
    for i, (lo, hi) in enumerate(zip(lo_idx, hi_idx)):
        if lo < 0 or hi < lo:
            continue
        w = widths[int(lo) : int(hi) + 1]
        mean_width[i] = float(np.mean(w))
        mu = float(np.mean(w))
        cv_width[i] = float(np.std(w) / mu) if mu > 1e-9 else np.nan
    return mean_width, cv_width


def analyze_well(path: Path) -> tuple[dict[str, Any], pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_row = z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(z["h_TVT"]))
        h_md = z["h_MD"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt = z["t_TVT"].astype(float)

    axis = unique_sorted_tvt(t_tvt)
    if len(axis) < 2 or len(h_tvt) < 2:
        return {"well": well, "valid": False, "reason": "insufficient_axis_or_horizontal"}, pd.DataFrame()

    point_idx, point_inside, point_alpha = locate_interval_idx(h_tvt, axis)
    input_idx, input_inside, _ = locate_interval_idx(h_tvt_input, axis)
    last_anchor_row, last_anchor_tvt, last_anchor_interval = finite_last_anchor(h_tvt_input, input_idx)

    left_tvt = h_tvt[:-1]
    right_tvt = h_tvt[1:]
    left_md = h_md[:-1]
    right_md = h_md[1:]
    seg_valid = np.isfinite(left_tvt) & np.isfinite(right_tvt) & np.isfinite(left_md) & np.isfinite(right_md)
    seg_inside = seg_valid & point_inside[:-1] & point_inside[1:]
    visible = np.isfinite(h_tvt_input)
    seg_visible = visible[:-1] & visible[1:] & seg_valid
    seg_eval = h_eval_mask[:-1] & h_eval_mask[1:] & seg_valid
    seg_bridge = ((visible[:-1] & h_eval_mask[1:]) | (h_eval_mask[:-1] & visible[1:])) & seg_valid

    start_idx = point_idx[:-1]
    end_idx = point_idx[1:]
    lo_idx = np.where(seg_inside, np.minimum(start_idx, end_idx), -1).astype(np.int64)
    hi_idx = np.where(seg_inside, np.maximum(start_idx, end_idx), -1).astype(np.int64)
    n_type_intervals = np.where(seg_inside, hi_idx - lo_idx + 1, np.nan).astype(np.float32)

    tvt_min = np.minimum(left_tvt, right_tvt)
    tvt_max = np.maximum(left_tvt, right_tvt)
    abs_dtvt = np.abs(right_tvt - left_tvt)
    dmd = right_md - left_md
    direction = np.sign(right_tvt - left_tvt)

    type_left = np.where(seg_inside, axis[np.clip(lo_idx, 0, len(axis) - 2)], np.nan)
    type_right = np.where(seg_inside, axis[np.clip(hi_idx + 1, 1, len(axis) - 1)], np.nan)
    type_span_ft = type_right - type_left
    overhang_left = np.where(seg_inside, tvt_min - type_left, np.nan)
    overhang_right = np.where(seg_inside, type_right - tvt_max, np.nan)
    overhang_total = overhang_left + overhang_right
    mean_interval_width, cv_interval_width = interval_width_stats(axis, lo_idx, hi_idx)

    if last_anchor_interval is None:
        start_delta_anchor = np.full(len(left_tvt), np.nan, dtype=np.float32)
        end_delta_anchor = np.full(len(left_tvt), np.nan, dtype=np.float32)
        lo_delta_anchor = np.full(len(left_tvt), np.nan, dtype=np.float32)
        hi_delta_anchor = np.full(len(left_tvt), np.nan, dtype=np.float32)
    else:
        start_delta_anchor = np.where(start_idx >= 0, start_idx - last_anchor_interval, np.nan).astype(np.float32)
        end_delta_anchor = np.where(end_idx >= 0, end_idx - last_anchor_interval, np.nan).astype(np.float32)
        lo_delta_anchor = np.where(lo_idx >= 0, lo_idx - last_anchor_interval, np.nan).astype(np.float32)
        hi_delta_anchor = np.where(hi_idx >= 0, hi_idx - last_anchor_interval, np.nan).astype(np.float32)

    segments = pd.DataFrame(
        {
            "well": well,
            "row_id_left": h_row[:-1],
            "row_id_right": h_row[1:],
            "MD_left": left_md,
            "MD_right": right_md,
            "MD_mid": 0.5 * (left_md + right_md),
            "dMD": dmd,
            "TVT_left": left_tvt,
            "TVT_right": right_tvt,
            "tvt_min": tvt_min,
            "tvt_max": tvt_max,
            "abs_dtvt": abs_dtvt,
            "direction": direction,
            "segment_valid": seg_valid.astype(int),
            "segment_inside": seg_inside.astype(int),
            "segment_visible": seg_visible.astype(int),
            "segment_eval": seg_eval.astype(int),
            "segment_bridge": seg_bridge.astype(int),
            "start_interval_idx": start_idx,
            "end_interval_idx": end_idx,
            "lo_interval_idx": lo_idx,
            "hi_interval_idx": hi_idx,
            "n_type_intervals_overlapped": n_type_intervals,
            "type_interval_left_tvt": type_left,
            "type_interval_right_tvt": type_right,
            "type_span_ft": type_span_ft,
            "mean_native_interval_width": mean_interval_width,
            "cv_native_interval_width": cv_interval_width,
            "overhang_left_ft": overhang_left,
            "overhang_right_ft": overhang_right,
            "overhang_total_ft": overhang_total,
            "alpha_left": point_alpha[:-1],
            "alpha_right": point_alpha[1:],
            "start_delta_interval_from_last_anchor": start_delta_anchor,
            "end_delta_interval_from_last_anchor": end_delta_anchor,
            "lo_delta_interval_from_last_anchor": lo_delta_anchor,
            "hi_delta_interval_from_last_anchor": hi_delta_anchor,
        }
    )

    interval_widths = axis[1:] - axis[:-1]
    summary: dict[str, Any] = {
        "well": well,
        "valid": True,
        "n_typewell_points": int(len(axis)),
        "n_typewell_intervals": int(len(axis) - 1),
        "typewell_tvt_min": float(axis[0]),
        "typewell_tvt_max": float(axis[-1]),
        "typewell_interval_width_mean": float(np.mean(interval_widths)),
        "typewell_interval_width_median": float(np.median(interval_widths)),
        "typewell_interval_width_p95": float(np.percentile(interval_widths, 95)),
        "last_anchor_row": last_anchor_row if last_anchor_row is not None else -1,
        "last_anchor_tvt": last_anchor_tvt if last_anchor_tvt is not None else float("nan"),
        "last_anchor_interval": last_anchor_interval if last_anchor_interval is not None else -1,
    }

    def add_group(prefix: str, mask: np.ndarray) -> None:
        m = np.asarray(mask, dtype=bool)
        summary[f"{prefix}_n"] = int(m.sum())
        summary[f"{prefix}_inside_n"] = int((m & seg_inside).sum())
        summary[f"{prefix}_inside_frac"] = float((m & seg_inside).sum() / max(int(m.sum()), 1))
        g = segments[m & seg_inside]
        for col in [
            "abs_dtvt",
            "dMD",
            "n_type_intervals_overlapped",
            "type_span_ft",
            "overhang_total_ft",
            "mean_native_interval_width",
            "cv_native_interval_width",
        ]:
            for k, v in safe_stats(g[col].to_numpy(dtype=float) if len(g) else np.array([])).items():
                summary[f"{prefix}_{col}_{k}"] = v
        same = g["n_type_intervals_overlapped"].to_numpy(dtype=float) <= 1.0 if len(g) else np.array([], dtype=bool)
        summary[f"{prefix}_same_native_interval_frac"] = float(np.mean(same)) if len(g) else float("nan")

    add_group("all", seg_valid)
    add_group("eval", seg_eval)
    add_group("visible", seg_visible)
    add_group("bridge", seg_bridge)
    return summary, segments


def weighted_mean(df: pd.DataFrame, value_col: str, weight_col: str) -> float:
    v = df[value_col].to_numpy(dtype=float)
    w = df[weight_col].to_numpy(dtype=float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not np.any(m):
        return float("nan")
    return float(np.average(v[m], weights=w[m]))


def summarize(per_well: pd.DataFrame) -> dict[str, Any]:
    valid = per_well[per_well["valid"].astype(bool)].copy()
    out: dict[str, Any] = {
        "n_wells": int(len(per_well)),
        "n_valid_wells": int(len(valid)),
    }
    for prefix in ["all", "eval", "visible", "bridge"]:
        n = int(valid[f"{prefix}_n"].sum())
        inside = int(valid[f"{prefix}_inside_n"].sum())
        out[f"total_{prefix}_segments"] = n
        out[f"total_{prefix}_inside_segments"] = inside
        out[f"{prefix}_inside_frac_global"] = float(inside / max(n, 1))
        for col in [
            "abs_dtvt",
            "dMD",
            "n_type_intervals_overlapped",
            "type_span_ft",
            "overhang_total_ft",
            "mean_native_interval_width",
            "cv_native_interval_width",
        ]:
            for stat in ["mean", "median", "p90", "p95"]:
                c = f"{prefix}_{col}_{stat}"
                if c in valid.columns:
                    out[f"{c}_weighted_mean"] = weighted_mean(valid, c, f"{prefix}_inside_n")
                    out[f"{c}_median_well"] = float(np.nanmedian(valid[c].to_numpy(dtype=float)))
        c = f"{prefix}_same_native_interval_frac"
        if c in valid.columns:
            out[f"{c}_median_well"] = float(np.nanmedian(valid[c].to_numpy(dtype=float)))
            out[f"{c}_weighted_mean"] = weighted_mean(valid, c, f"{prefix}_inside_n")
    return out


def plot_global_figures(per_well: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    valid = per_well[per_well["valid"].astype(bool)].copy()
    if valid.empty:
        return

    def finite(col: str) -> np.ndarray:
        if col not in valid.columns:
            return np.array([], dtype=float)
        v = valid[col].to_numpy(dtype=float)
        return v[np.isfinite(v)]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes[0, 0].hist(finite("eval_n_type_intervals_overlapped_median"), bins=50, alpha=0.75, label="median")
    axes[0, 0].hist(finite("eval_n_type_intervals_overlapped_p95"), bins=50, alpha=0.55, label="p95")
    axes[0, 0].set_title("Eval horizontal segments: native intervals overlapped")
    axes[0, 0].set_xlabel("native typewell intervals per horizontal segment")
    axes[0, 0].set_ylabel("wells")
    axes[0, 0].legend()

    axes[0, 1].hist(finite("eval_abs_dtvt_median"), bins=50, alpha=0.75, label="median")
    axes[0, 1].hist(finite("eval_abs_dtvt_p95"), bins=50, alpha=0.55, label="p95")
    axes[0, 1].set_title("Eval horizontal segment TVT span")
    axes[0, 1].set_xlabel("|TVT_h[i+1] - TVT_h[i]|, ft")
    axes[0, 1].legend()

    axes[1, 0].hist(finite("eval_overhang_total_ft_median"), bins=50, alpha=0.75, label="median")
    axes[1, 0].hist(finite("eval_overhang_total_ft_p95"), bins=50, alpha=0.55, label="p95")
    axes[1, 0].set_title("Discretization overhang from native intervals")
    axes[1, 0].set_xlabel("extra TVT span beyond horizontal segment, ft")
    axes[1, 0].legend()

    axes[1, 1].hist(finite("eval_same_native_interval_frac"), bins=np.linspace(0, 1, 41), alpha=0.85)
    axes[1, 1].set_title("Fraction of eval segments contained in one native interval")
    axes[1, 1].set_xlabel("same-native-interval fraction per well")
    fig.savefig(fig_dir / "global_interval_to_interval_fineness.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    x = finite("eval_n_type_intervals_overlapped_median")
    y = finite("eval_n_type_intervals_overlapped_p95")
    if len(x) and len(y):
        ax.scatter(
            valid["eval_n_type_intervals_overlapped_median"].to_numpy(dtype=float),
            valid["eval_n_type_intervals_overlapped_p95"].to_numpy(dtype=float),
            s=18,
            alpha=0.55,
            color="tab:blue",
            edgecolor="none",
        )
        lim = float(np.nanpercentile(valid["eval_n_type_intervals_overlapped_p95"].to_numpy(dtype=float), 99))
        ax.plot([0, lim], [0, lim], color="0.4", lw=1.0)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    ax.set_title("Per-well segment fineness")
    ax.set_xlabel("median native intervals per eval segment")
    ax.set_ylabel("p95 native intervals per eval segment")
    fig.savefig(fig_dir / "per_well_eval_segment_fineness_scatter.png", dpi=150)
    plt.close(fig)


def plot_diagnostic_well(segments: pd.DataFrame, out_dir: Path) -> None:
    if segments.empty:
        return
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    well = str(segments["well"].iloc[0])
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in well)
    inside = segments["segment_inside"].to_numpy(dtype=bool)
    eval_seg = segments["segment_eval"].to_numpy(dtype=bool)
    visible_seg = segments["segment_visible"].to_numpy(dtype=bool)
    md = segments["MD_mid"].to_numpy(dtype=float)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, constrained_layout=True)
    axes[0].plot(md[inside], segments.loc[inside, "start_interval_idx"], color="tab:blue", lw=0.7, label="start interval")
    axes[0].plot(md[inside], segments.loc[inside, "end_interval_idx"], color="tab:orange", lw=0.7, label="end interval")
    if np.any(visible_seg & inside):
        axes[0].scatter(md[visible_seg & inside], segments.loc[visible_seg & inside, "start_interval_idx"], s=4, color="tab:green", alpha=0.7, label="visible")
    if np.any(eval_seg & inside):
        idx = np.flatnonzero(eval_seg & inside)
        axes[0].axvspan(float(md[idx[0]]), float(md[idx[-1]]), color="0.9", zorder=-1)
    axes[0].set_title(f"{well} horizontal-to-typewell interval correspondence")
    axes[0].set_ylabel("native interval idx")
    axes[0].legend(loc="best")

    axes[1].plot(md[inside], segments.loc[inside, "n_type_intervals_overlapped"], color="tab:purple", lw=0.8)
    axes[1].set_ylabel("native intervals\noverlapped")

    axes[2].plot(md[inside], segments.loc[inside, "abs_dtvt"], color="tab:blue", lw=0.8, label="horizontal |dTVT|")
    axes[2].plot(md[inside], segments.loc[inside, "type_span_ft"], color="tab:orange", lw=0.8, label="native type span")
    axes[2].set_ylabel("TVT span, ft")
    axes[2].legend(loc="best")

    axes[3].plot(md[inside], segments.loc[inside, "overhang_total_ft"], color="tab:red", lw=0.8)
    axes[3].set_ylabel("native overhang, ft")
    axes[3].set_xlabel("MD")
    fig.savefig(diag_dir / f"{safe}_interval_correspondence.png", dpi=150)
    plt.close(fig)

    if np.any(eval_seg & inside):
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        ax.hist(segments.loc[eval_seg & inside, "n_type_intervals_overlapped"], bins=60, color="tab:purple", alpha=0.85)
        ax.axvline(
            float(np.nanmedian(segments.loc[eval_seg & inside, "n_type_intervals_overlapped"])),
            color="black",
            lw=1.1,
            label="median",
        )
        ax.set_title(f"{well} eval segment native interval count")
        ax.set_xlabel("native typewell intervals overlapped")
        ax.set_ylabel("segments")
        ax.legend()
        fig.savefig(diag_dir / f"{safe}_eval_segment_interval_count_hist.png", dpi=150)
        plt.close(fig)


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: int(cfg.max_wells)]

    summaries: list[dict[str, Any]] = []
    segment_parts: list[pd.DataFrame] = []
    diagnostic_parts: list[pd.DataFrame] = []
    for i, path in enumerate(paths, start=1):
        summary, segments = analyze_well(path)
        summaries.append(summary)
        if cfg.export_segment_level and not segments.empty:
            segment_parts.append(segments)
        if i <= int(cfg.diagnostic_wells) and not segments.empty:
            diagnostic_parts.append(segments)
        if i % 100 == 0 or i == len(paths):
            print(f"[interval-correspondence] {i}/{len(paths)}", flush=True)

    per_well = pd.DataFrame(summaries)
    per_well.to_csv(out_dir / "per_well_interval_correspondence.csv", index=False)
    if cfg.export_segment_level and segment_parts:
        pd.concat(segment_parts, ignore_index=True).to_csv(
            out_dir / "segment_level_interval_correspondence.csv.gz",
            index=False,
            compression="gzip",
        )
    summary = summarize(per_well)
    plot_global_figures(per_well, summary, out_dir)
    for segments in diagnostic_parts:
        plot_diagnostic_well(segments, out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        arg = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true" if not value else "store_false", default=value)
        else:
            ap.add_argument(arg, type=type(value), default=value)
    return ap


def main() -> None:
    run(CFG(**vars(build_argparser().parse_args())))


if __name__ == "__main__":
    main()
