"""Audit the target as localization in native typewell TVT intervals.

This deliberately ignores GR resemblance.  The question is only:

    Given a horizontal TVT_h, which native typewell interval contains it?

For each horizontal row with known TVT_h, we find j such that:

    TVT_t[j] <= TVT_h <= TVT_t[j + 1]

and record the interval id, interval endpoints, interval width, and fractional
position alpha.  The audit also measures how far hidden/eval intervals are
from the last visible anchor interval.

This is train-target diagnostic only.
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
    out_dir: str = "outputs/audit_typewell_interval_localization"
    max_wells: int = 0
    diagnostic_wells: int = 12
    export_point_level: bool = False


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


def locate_intervals(values: np.ndarray, tvt_axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return interval index, inside mask, and alpha in native intervals."""
    x = np.asarray(values, dtype=float)
    axis = np.asarray(tvt_axis, dtype=float)
    n_intervals = max(len(axis) - 1, 0)
    idx = np.full(len(x), -1, dtype=np.int64)
    alpha = np.full(len(x), np.nan, dtype=np.float32)
    if n_intervals <= 0:
        return idx, np.zeros(len(x), dtype=bool), alpha

    inside = np.isfinite(x) & (x >= axis[0]) & (x <= axis[-1])
    right = np.searchsorted(axis, x[inside], side="right")
    right = np.clip(right, 1, len(axis) - 1)
    left = right - 1
    # Exact final endpoint belongs to the last interval.
    idx_inside = left.astype(np.int64)
    x_inside = x[inside]
    width = np.maximum(axis[idx_inside + 1] - axis[idx_inside], 1e-9)
    alpha_inside = (x_inside - axis[idx_inside]) / width
    idx[inside] = idx_inside
    alpha[inside] = np.clip(alpha_inside, 0.0, 1.0).astype(np.float32)
    return idx, inside, alpha


def finite_last_anchor_interval(tvt_input: np.ndarray, interval_idx: np.ndarray) -> tuple[int | None, float | None, int | None]:
    m = np.isfinite(tvt_input) & (interval_idx >= 0)
    if not np.any(m):
        return None, None, None
    rows = np.flatnonzero(m)
    r = int(rows[-1])
    return r, float(tvt_input[r]), int(interval_idx[r])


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
    if len(axis) < 2:
        return {"well": well, "valid": False, "reason": "typewell_lt_2"}, pd.DataFrame()

    interval_idx, inside, alpha = locate_intervals(h_tvt, axis)
    input_interval_idx, input_inside, input_alpha = locate_intervals(h_tvt_input, axis)
    valid_target = np.isfinite(h_tvt)
    visible = np.isfinite(h_tvt_input)
    eval_mask = h_eval_mask & valid_target
    eval_inside = eval_mask & inside
    visible_inside = visible & input_inside
    interval_widths = axis[1:] - axis[:-1]

    last_anchor_row, last_anchor_tvt, last_anchor_interval = finite_last_anchor_interval(h_tvt_input, input_interval_idx)
    if last_anchor_interval is None:
        delta_from_anchor = np.full(len(h_tvt), np.nan, dtype=np.float32)
        tvt_delta_from_anchor = np.full(len(h_tvt), np.nan, dtype=np.float32)
    else:
        delta_from_anchor = (interval_idx.astype(float) - float(last_anchor_interval)).astype(np.float32)
        delta_from_anchor[interval_idx < 0] = np.nan
        tvt_delta_from_anchor = (h_tvt - float(last_anchor_tvt)).astype(np.float32)

    def group_stats(mask: np.ndarray, prefix: str) -> dict[str, Any]:
        m = np.asarray(mask, dtype=bool)
        idx = interval_idx[m & (interval_idx >= 0)]
        out: dict[str, Any] = {
            f"{prefix}_n": int(m.sum()),
            f"{prefix}_inside_n": int((m & inside).sum()),
            f"{prefix}_inside_frac": float((m & inside).sum() / max(int(m.sum()), 1)),
        }
        if len(idx) == 0:
            for name in [
                "interval_idx",
                "interval_width",
                "alpha",
                "abs_delta_interval_from_last_anchor",
                "delta_tvt_from_last_anchor",
            ]:
                for k, v in safe_stats(np.array([])).items():
                    out[f"{prefix}_{name}_{k}"] = v
            return out
        widths = interval_widths[idx]
        abs_delta = np.abs(delta_from_anchor[m & (interval_idx >= 0)])
        tvt_delta = tvt_delta_from_anchor[m & (interval_idx >= 0)]
        for name, arr in [
            ("interval_idx", idx.astype(float)),
            ("interval_width", widths.astype(float)),
            ("alpha", alpha[m & (interval_idx >= 0)].astype(float)),
            ("abs_delta_interval_from_last_anchor", abs_delta.astype(float)),
            ("delta_tvt_from_last_anchor", tvt_delta.astype(float)),
        ]:
            for k, v in safe_stats(arr).items():
                out[f"{prefix}_{name}_{k}"] = v
        return out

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
        "n_target": int(valid_target.sum()),
        "n_target_inside": int((valid_target & inside).sum()),
        "target_inside_frac": float((valid_target & inside).sum() / max(int(valid_target.sum()), 1)),
        "n_input": int(visible.sum()),
        "n_input_inside": int(visible_inside.sum()),
        "input_inside_frac": float(visible_inside.sum() / max(int(visible.sum()), 1)),
    }
    summary.update(group_stats(valid_target, "all"))
    summary.update(group_stats(eval_mask, "eval"))
    summary.update(group_stats(visible, "visible"))

    point_rows = pd.DataFrame(
        {
            "well": well,
            "row_id": h_row,
            "MD": h_md,
            "TVT": h_tvt,
            "TVT_input": h_tvt_input,
            "eval_mask": eval_mask.astype(int),
            "visible_mask": visible.astype(int),
            "inside_typewell": inside.astype(int),
            "interval_idx": interval_idx,
            "interval_left_tvt": np.where(interval_idx >= 0, axis[np.clip(interval_idx, 0, len(axis) - 2)], np.nan),
            "interval_right_tvt": np.where(interval_idx >= 0, axis[np.clip(interval_idx + 1, 1, len(axis) - 1)], np.nan),
            "interval_alpha": alpha,
            "interval_width": np.where(interval_idx >= 0, interval_widths[np.clip(interval_idx, 0, len(interval_widths) - 1)], np.nan),
            "delta_interval_from_last_anchor": delta_from_anchor,
            "delta_tvt_from_last_anchor": tvt_delta_from_anchor,
        }
    )
    return summary, point_rows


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
        "total_target": int(valid["n_target"].sum()),
        "total_target_inside": int(valid["n_target_inside"].sum()),
        "target_inside_frac_global": float(valid["n_target_inside"].sum() / max(int(valid["n_target"].sum()), 1)),
        "total_input": int(valid["n_input"].sum()),
        "total_input_inside": int(valid["n_input_inside"].sum()),
        "input_inside_frac_global": float(valid["n_input_inside"].sum() / max(int(valid["n_input"].sum()), 1)),
        "total_eval": int(valid["eval_n"].sum()),
        "total_eval_inside": int(valid["eval_inside_n"].sum()),
        "eval_inside_frac_global": float(valid["eval_inside_n"].sum() / max(int(valid["eval_n"].sum()), 1)),
    }
    for prefix in ["all", "eval", "visible"]:
        n_col = f"{prefix}_inside_n"
        for col in [
            "interval_width_mean",
            "interval_width_median",
            "alpha_mean",
            "alpha_median",
            "abs_delta_interval_from_last_anchor_mean",
            "abs_delta_interval_from_last_anchor_median",
            "abs_delta_interval_from_last_anchor_p90",
            "abs_delta_interval_from_last_anchor_p95",
            "delta_tvt_from_last_anchor_mean",
            "delta_tvt_from_last_anchor_median",
            "delta_tvt_from_last_anchor_p90",
            "delta_tvt_from_last_anchor_p95",
        ]:
            full = f"{prefix}_{col}"
            if full in valid.columns:
                out[f"{full}_weighted_mean"] = weighted_mean(valid, full, n_col)
                vals = valid[full].to_numpy(dtype=float)
                vals = vals[np.isfinite(vals)]
                out[f"{full}_median_well"] = float(np.median(vals)) if len(vals) else float("nan")
    return out


def plot_global_figures(per_well: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    valid = per_well[per_well["valid"].astype(bool)].copy()
    if valid.empty:
        return

    def finite(col: str) -> np.ndarray:
        return valid[col].to_numpy(dtype=float)[np.isfinite(valid[col].to_numpy(dtype=float))]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    axes[0, 0].hist(finite("target_inside_frac"), bins=40, color="tab:blue", alpha=0.85)
    axes[0, 0].axvline(summary.get("target_inside_frac_global", np.nan), color="black", lw=1.2, label="global")
    axes[0, 0].set_title("Coverage TVT_h by native typewell intervals")
    axes[0, 0].set_xlabel("target_inside_frac per well")
    axes[0, 0].set_ylabel("wells")
    axes[0, 0].legend()

    axes[0, 1].hist(finite("eval_inside_frac"), bins=40, color="tab:green", alpha=0.85)
    axes[0, 1].axvline(summary.get("eval_inside_frac_global", np.nan), color="black", lw=1.2, label="global")
    axes[0, 1].set_title("Eval coverage by typewell intervals")
    axes[0, 1].set_xlabel("eval_inside_frac per well")
    axes[0, 1].legend()

    axes[1, 0].hist(finite("typewell_interval_width_median"), bins=50, color="tab:purple", alpha=0.85)
    axes[1, 0].set_title("Native typewell interval width")
    axes[1, 0].set_xlabel("median interval width, ft")
    axes[1, 0].set_ylabel("wells")

    axes[1, 1].hist(finite("eval_alpha_median"), bins=50, color="tab:orange", alpha=0.85)
    axes[1, 1].axvline(0.5, color="black", lw=1.0)
    axes[1, 1].set_title("Fractional position alpha inside interval")
    axes[1, 1].set_xlabel("median alpha in eval rows")
    fig.savefig(fig_dir / "global_interval_coverage_width_alpha.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    bins = np.linspace(0, min(250, np.nanpercentile(finite("eval_abs_delta_interval_from_last_anchor_p95"), 98)), 60)
    axes[0].hist(finite("eval_abs_delta_interval_from_last_anchor_median"), bins=bins, alpha=0.75, label="median")
    axes[0].hist(finite("eval_abs_delta_interval_from_last_anchor_p95"), bins=bins, alpha=0.55, label="p95")
    axes[0].set_title("Eval interval distance from last visible anchor")
    axes[0].set_xlabel("|interval_idx - last_anchor_interval|")
    axes[0].set_ylabel("wells")
    axes[0].legend()

    bins_ft = np.linspace(
        np.nanpercentile(finite("eval_delta_tvt_from_last_anchor_median"), 1),
        np.nanpercentile(finite("eval_delta_tvt_from_last_anchor_p95"), 99),
        70,
    )
    axes[1].hist(finite("eval_delta_tvt_from_last_anchor_median"), bins=bins_ft, alpha=0.75, label="median")
    axes[1].hist(finite("eval_delta_tvt_from_last_anchor_p95"), bins=bins_ft, alpha=0.55, label="p95")
    axes[1].axvline(0.0, color="black", lw=1.0)
    axes[1].set_title("Eval TVT distance from last visible anchor")
    axes[1].set_xlabel("TVT_h - last_anchor_TVT, ft")
    axes[1].legend()
    fig.savefig(fig_dir / "global_eval_distance_from_last_anchor.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    x = valid["eval_abs_delta_interval_from_last_anchor_median"].to_numpy(dtype=float)
    y = valid["eval_abs_delta_interval_from_last_anchor_p95"].to_numpy(dtype=float)
    n_eval = valid["eval_n"].to_numpy(dtype=float)
    size = 10 + 40 * np.sqrt(np.maximum(n_eval, 1) / np.nanmax(np.maximum(n_eval, 1)))
    ax.scatter(x, y, s=size, alpha=0.55, color="tab:blue", edgecolor="none")
    ax.plot([0, np.nanmax(y)], [0, np.nanmax(y)], color="0.4", lw=1.0)
    ax.set_title("Per-well hidden interval spread")
    ax.set_xlabel("median abs interval delta from last anchor")
    ax.set_ylabel("p95 abs interval delta from last anchor")
    fig.savefig(fig_dir / "per_well_eval_interval_spread_scatter.png", dpi=150)
    plt.close(fig)


def plot_diagnostic_well(points: pd.DataFrame, out_dir: Path) -> None:
    if points.empty:
        return
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    well = str(points["well"].iloc[0])
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in well)
    md = points["MD"].to_numpy(dtype=float)
    interval_idx = points["interval_idx"].to_numpy(dtype=float)
    delta_idx = points["delta_interval_from_last_anchor"].to_numpy(dtype=float)
    alpha = points["interval_alpha"].to_numpy(dtype=float)
    tvt = points["TVT"].to_numpy(dtype=float)
    eval_mask = points["eval_mask"].to_numpy(dtype=bool)
    visible = points["visible_mask"].to_numpy(dtype=bool)
    inside = points["inside_typewell"].to_numpy(dtype=bool)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True, constrained_layout=True)
    axes[0].plot(md[inside], interval_idx[inside], color="black", lw=0.8, label="target interval_idx")
    if np.any(visible & inside):
        axes[0].scatter(md[visible & inside], interval_idx[visible & inside], s=4, color="tab:green", alpha=0.75, label="visible")
    if np.any(eval_mask & inside):
        idx = np.flatnonzero(eval_mask & inside)
        axes[0].axvspan(float(md[idx[0]]), float(md[idx[-1]]), color="0.9", zorder=-1)
    axes[0].set_title(f"{well} native typewell interval localization")
    axes[0].set_ylabel("interval idx")
    axes[0].legend(loc="best")

    axes[1].plot(md[inside], delta_idx[inside], color="tab:blue", lw=0.8)
    axes[1].axhline(0.0, color="0.4", lw=0.8)
    axes[1].set_ylabel("delta idx\nfrom last anchor")

    axes[2].plot(md[inside], tvt[inside], color="tab:purple", lw=0.8)
    axes[2].set_ylabel("TVT_h")

    axes[3].scatter(md[inside], alpha[inside], s=3, color="tab:orange", alpha=0.55)
    axes[3].axhline(0.5, color="0.4", lw=0.8)
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].set_ylabel("alpha")
    axes[3].set_xlabel("MD")
    fig.savefig(diag_dir / f"{safe}_interval_localization.png", dpi=150)
    plt.close(fig)

    if np.any(eval_mask & inside):
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        ax.hist(delta_idx[eval_mask & inside], bins=60, color="tab:blue", alpha=0.85)
        ax.axvline(np.nanmedian(delta_idx[eval_mask & inside]), color="black", lw=1.1, label="median")
        ax.set_title(f"{well} eval interval deltas from last anchor")
        ax.set_xlabel("interval_idx - last_anchor_interval")
        ax.set_ylabel("rows")
        ax.legend()
        fig.savefig(diag_dir / f"{safe}_eval_delta_interval_hist.png", dpi=150)
        plt.close(fig)


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: int(cfg.max_wells)]
    summaries: list[dict[str, Any]] = []
    point_parts: list[pd.DataFrame] = []
    diagnostic_parts: list[pd.DataFrame] = []
    for i, path in enumerate(paths, start=1):
        summary, points = analyze_well(path)
        summaries.append(summary)
        if cfg.export_point_level and not points.empty:
            point_parts.append(points)
        if i <= int(cfg.diagnostic_wells) and not points.empty:
            diagnostic_parts.append(points)
        if i % 100 == 0 or i == len(paths):
            print(f"[interval-localization] {i}/{len(paths)}", flush=True)

    per_well = pd.DataFrame(summaries)
    per_well.to_csv(out_dir / "per_well_interval_localization.csv", index=False)
    if cfg.export_point_level and point_parts:
        pd.concat(point_parts, ignore_index=True).to_csv(
            out_dir / "point_level_interval_localization.csv.gz",
            index=False,
            compression="gzip",
        )
    summary = summarize(per_well)
    plot_global_figures(per_well, summary, out_dir)
    for points in diagnostic_parts:
        plot_diagnostic_well(points, out_dir)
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
