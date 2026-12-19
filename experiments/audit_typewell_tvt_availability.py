#!/usr/bin/env python3
"""Audit whether the Typewell TVT axis contains the horizontal target TVT.

This deliberately ignores GR and ignores any neural model.  The question is:

    For a horizontal target TVT_h(MD), where does this value live on the
    Typewell TVT axis, and how broad/ambiguous is that availability?

For each horizontal row and tolerance tau, we count Typewell samples satisfying

    |TVT_typewell[j] - TVT_true[i]| <= tau.

The outputs are meant to separate target availability from model/GR reading
quality.  If availability is high but learned models fail, the failure is in
contextual reading/decoding rather than in the Typewell axis itself.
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
    out_dir: str = "outputs/audit_typewell_tvt_availability"
    wells: str = ""
    max_wells: int = 0
    mask: str = "eval"  # eval, all, visible
    tolerances_ft: str = "0.5,1,2,5"
    diagnostic_wells: int = 16
    export_point_level: bool = False
    density_bins: int = 160


def parse_tolerances(text: str) -> list[float]:
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not vals:
        raise ValueError("At least one tolerance is required.")
    return vals


def load_paths(npz_root: Path, split: str, wells: list[str] | None = None) -> list[Path]:
    if wells:
        return [npz_root / split / f"{w}.npz" for w in wells]
    index_path = npz_root / f"{split}_index.json"
    if index_path.exists():
        rows = json.loads(index_path.read_text(encoding="utf-8"))
        paths: list[Path] = []
        for row in rows:
            p = Path(row["path"])
            paths.append(p if p.is_absolute() or p.exists() else npz_root / p)
        return paths
    return sorted((npz_root / split).glob("*.npz"))


def ffill_bfill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = x.copy()
    finite = np.isfinite(out)
    if not np.any(finite):
        return np.full_like(out, np.nan, dtype=np.float64)
    idx = np.where(finite, np.arange(len(out)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = out[idx]
    finite = np.isfinite(out)
    idx = np.where(finite, np.arange(len(out)), len(out) - 1)
    idx = np.minimum.accumulate(idx[::-1])[::-1]
    return out[idx].astype(np.float64)


def nearest_indices(values: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    idx = np.searchsorted(grid, values)
    idx = np.clip(idx, 1, len(grid) - 1)
    left = grid[idx - 1]
    right = grid[idx]
    use_left = np.abs(values - left) <= np.abs(values - right)
    nearest = np.where(use_left, idx - 1, idx).astype(np.int64)
    err = np.abs(grid[nearest] - values)
    bad = ~np.isfinite(values)
    nearest[bad] = -1
    err[bad] = np.nan
    return nearest, err


def safe_stats(x: np.ndarray) -> dict[str, float]:
    y = np.asarray(x, dtype=np.float64)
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


def select_mask(z: Any, cfg: CFG, h_tvt: np.ndarray, h_tvt_input: np.ndarray) -> np.ndarray:
    finite_target = np.isfinite(h_tvt)
    if cfg.mask == "all":
        return finite_target
    if cfg.mask == "visible":
        visible = z["h_visible_mask"].astype(bool) if "h_visible_mask" in z.files else np.isfinite(h_tvt_input)
        return finite_target & visible
    if cfg.mask == "eval":
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        return finite_target & eval_mask
    raise ValueError(f"Unknown mask: {cfg.mask}")


def analyze_well(path: Path, cfg: CFG, tolerances: list[float]) -> tuple[dict[str, Any], pd.DataFrame, dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(np.float64)
        h_tvt = z["h_TVT"].astype(np.float64)
        h_tvt_input = z["h_TVT_input"].astype(np.float64)
        t_tvt = z["t_TVT"].astype(np.float64)
        mask = select_mask(z, cfg, h_tvt, h_tvt_input)

    t_valid = np.isfinite(t_tvt)
    t_axis = t_tvt[t_valid]
    t_index = np.flatnonzero(t_valid)
    if len(t_axis) < 2 or int(mask.sum()) == 0:
        return (
            {
                "well": well,
                "valid": False,
                "reason": "empty_typewell_or_mask",
                "n_rows": int(mask.sum()),
                "n_typewell": int(len(t_axis)),
            },
            pd.DataFrame(),
            {},
        )

    order = np.argsort(t_axis)
    t_sorted = t_axis[order]
    idx_sorted_to_native = t_index[order]
    anchor = ffill_bfill(h_tvt_input)
    anchor_idx_sorted, anchor_err = nearest_indices(anchor, t_sorted)
    true_idx_sorted, true_err = nearest_indices(h_tvt, t_sorted)

    row_ids = np.flatnonzero(mask)
    tvt_eval = h_tvt[row_ids]
    md_eval = md[row_ids]
    true_idx_eval = true_idx_sorted[row_ids]
    anchor_idx_eval = anchor_idx_sorted[row_ids]
    anchor_eval = anchor[row_ids]

    rows: dict[str, Any] = {
        "well": well,
        "valid": True,
        "n_rows": int(len(row_ids)),
        "n_typewell": int(len(t_sorted)),
        "typewell_tvt_min": float(np.nanmin(t_sorted)),
        "typewell_tvt_max": float(np.nanmax(t_sorted)),
        "target_tvt_min": float(np.nanmin(tvt_eval)),
        "target_tvt_max": float(np.nanmax(tvt_eval)),
        "target_inside_range_frac": float(np.mean((tvt_eval >= np.nanmin(t_sorted)) & (tvt_eval <= np.nanmax(t_sorted)))),
        "anchor_rmse_on_mask": float(np.sqrt(np.nanmean((anchor_eval - tvt_eval) ** 2))),
    }
    for name, arr in [
        ("nearest_typewell_abs_error_ft", true_err[row_ids]),
        ("abs_tvt_true_minus_anchor_ft", np.abs(tvt_eval - anchor_eval)),
        ("abs_true_index_minus_anchor_index_bins", np.abs(true_idx_eval - anchor_idx_eval).astype(float)),
        ("signed_true_minus_anchor_ft", tvt_eval - anchor_eval),
    ]:
        for stat, val in safe_stats(arr).items():
            rows[f"{name}_{stat}"] = val

    point = pd.DataFrame(
        {
            "well": well,
            "row_id": row_ids,
            "MD": md_eval,
            "TVT_true": tvt_eval,
            "TVT_anchor": anchor_eval,
            "nearest_typewell_idx_sorted": true_idx_eval,
            "nearest_typewell_idx_native": np.where(true_idx_eval >= 0, idx_sorted_to_native[np.clip(true_idx_eval, 0, len(t_sorted) - 1)], -1),
            "nearest_typewell_tvt": np.where(true_idx_eval >= 0, t_sorted[np.clip(true_idx_eval, 0, len(t_sorted) - 1)], np.nan),
            "nearest_typewell_abs_error_ft": true_err[row_ids],
            "anchor_idx_sorted": anchor_idx_eval,
            "anchor_tvt_error_ft": anchor_err[row_ids],
            "signed_true_minus_anchor_ft": tvt_eval - anchor_eval,
            "abs_true_index_minus_anchor_index_bins": np.abs(true_idx_eval - anchor_idx_eval).astype(float),
        }
    )

    density_by_tol: dict[str, np.ndarray] = {}
    for tol in tolerances:
        lo = np.searchsorted(t_sorted, tvt_eval - tol, side="left")
        hi = np.searchsorted(t_sorted, tvt_eval + tol, side="right")
        counts = np.maximum(hi - lo, 0)
        point[f"count_tol_{tol:g}ft"] = counts
        point[f"exists_tol_{tol:g}ft"] = (counts > 0).astype(np.int8)
        rows[f"exists_tol_{tol:g}ft_frac"] = float(np.mean(counts > 0))
        for stat, val in safe_stats(counts.astype(float)).items():
            rows[f"count_tol_{tol:g}ft_{stat}"] = val

        dens = np.zeros(len(t_sorted), dtype=np.float64)
        for a, b in zip(lo, hi):
            if b > a:
                dens[a:b] += 1.0
        density_by_tol[f"{tol:g}"] = dens / max(float(len(tvt_eval)), 1.0)

    aux = {
        "md_eval": md_eval,
        "t_sorted": t_sorted,
        "tvt_eval": tvt_eval,
        "anchor_eval": anchor_eval,
        "true_idx_eval": true_idx_eval,
        "anchor_idx_eval": anchor_idx_eval,
        "density_by_tol": density_by_tol,
    }
    return rows, point, aux


def plot_well(out_dir: Path, well: str, point: pd.DataFrame, aux: dict[str, np.ndarray], tolerances: list[float]) -> None:
    md = aux["md_eval"]
    t_axis = aux["t_sorted"]
    tvt = aux["tvt_eval"]
    anchor = aux["anchor_eval"]
    true_idx = aux["true_idx_eval"].astype(float)
    anchor_idx = aux["anchor_idx_eval"].astype(float)

    fig, axes = plt.subplots(4, 1, figsize=(14, 12), constrained_layout=True)
    fig.suptitle(f"{well} | Typewell TVT availability audit", fontsize=14)

    axes[0].plot(md, tvt, color="black", lw=1.2, label="TVT_true")
    axes[0].plot(md, anchor, color="#2ca02c", lw=1.0, label="TVT_anchor")
    axes[0].fill_between(md, anchor, tvt, color="0.8", alpha=0.5)
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best", fontsize=8)
    axes[0].grid(alpha=0.2)

    axes[1].plot(md, true_idx, color="black", lw=1.0, label="nearest Typewell index for TVT_true")
    axes[1].plot(md, anchor_idx, color="#2ca02c", lw=0.9, label="anchor index")
    axes[1].fill_between(md, anchor_idx, true_idx, color="0.8", alpha=0.5)
    axes[1].set_ylabel("Typewell index")
    axes[1].legend(loc="best", fontsize=8)
    axes[1].grid(alpha=0.2)

    for tol in tolerances:
        col = f"count_tol_{tol:g}ft"
        axes[2].plot(md, point[col].to_numpy(float), lw=1.0, label=f"tol={tol:g} ft")
    axes[2].set_ylabel("candidate count")
    axes[2].legend(loc="best", fontsize=8)
    axes[2].grid(alpha=0.2)

    for tol in tolerances:
        key = f"{tol:g}"
        axes[3].plot(t_axis, aux["density_by_tol"][key], lw=1.0, label=f"tol={tol:g} ft")
    axes[3].axvspan(float(np.nanmin(tvt)), float(np.nanmax(tvt)), color="black", alpha=0.06, label="TVT_true range")
    axes[3].set_xlabel("Typewell TVT axis")
    axes[3].set_ylabel("fraction of rows covered")
    axes[3].legend(loc="best", fontsize=8)
    axes[3].grid(alpha=0.2)

    fig.savefig(out_dir / f"{well}_typewell_tvt_availability.png", dpi=160)
    plt.close(fig)


def plot_global(out_dir: Path, per_well: pd.DataFrame, point: pd.DataFrame, tolerances: list[float]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("Global Typewell TVT availability summary", fontsize=14)

    axes[0, 0].hist(per_well["anchor_rmse_on_mask"].dropna(), bins=40, color="#2ca02c", alpha=0.75)
    axes[0, 0].set_title("Anchor RMSE on audited rows")
    axes[0, 0].set_xlabel("ft")
    axes[0, 0].set_ylabel("wells")

    axes[0, 1].hist(per_well["nearest_typewell_abs_error_ft_max"].dropna(), bins=40, color="#1f77b4", alpha=0.75)
    axes[0, 1].set_title("Worst nearest Typewell TVT error per well")
    axes[0, 1].set_xlabel("ft")
    axes[0, 1].set_ylabel("wells")

    for tol in tolerances:
        col = f"exists_tol_{tol:g}ft_frac"
        axes[1, 0].hist(per_well[col].dropna(), bins=np.linspace(0, 1, 31), alpha=0.45, label=f"{tol:g} ft")
    axes[1, 0].set_title("Fraction of rows with Typewell candidate")
    axes[1, 0].set_xlabel("availability fraction")
    axes[1, 0].set_ylabel("wells")
    axes[1, 0].legend(fontsize=8)

    x = point["signed_true_minus_anchor_ft"].to_numpy(float)
    y = point["nearest_typewell_abs_error_ft"].to_numpy(float)
    m = np.isfinite(x) & np.isfinite(y)
    axes[1, 1].hexbin(x[m], y[m], gridsize=50, mincnt=1, cmap="viridis")
    axes[1, 1].set_title("Nearest Typewell error vs departure from anchor")
    axes[1, 1].set_xlabel("TVT_true - TVT_anchor (ft)")
    axes[1, 1].set_ylabel("nearest Typewell abs error (ft)")

    fig.savefig(out_dir / "global_typewell_tvt_availability_summary.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    defaults = CFG()
    for k, v in asdict(defaults).items():
        arg = f"--{k.replace('_', '-')}"
        if isinstance(v, bool):
            ap.add_argument(arg, action="store_true", default=v)
        elif isinstance(v, int):
            ap.add_argument(arg, type=int, default=v)
        else:
            ap.add_argument(arg, default=v)
    args = ap.parse_args()
    cfg = CFG(**vars(args))

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    tolerances = parse_tolerances(cfg.tolerances_ft)
    wells = [w.strip() for w in cfg.wells.split(",") if w.strip()] if cfg.wells else None
    paths = load_paths(Path(cfg.npz_root), cfg.split, wells=wells)
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]

    summaries: list[dict[str, Any]] = []
    point_tables: list[pd.DataFrame] = []
    diagnostic_payloads: list[tuple[str, pd.DataFrame, dict[str, np.ndarray]]] = []

    for path in paths:
        summary, point, aux = analyze_well(path, cfg, tolerances)
        summaries.append(summary)
        if not point.empty:
            point_tables.append(point)
            if len(diagnostic_payloads) < cfg.diagnostic_wells:
                diagnostic_payloads.append((str(summary["well"]), point, aux))

    per_well = pd.DataFrame(summaries)
    per_well.to_csv(out_dir / "per_well_typewell_tvt_availability.csv", index=False)

    if point_tables:
        point_all = pd.concat(point_tables, ignore_index=True)
        if cfg.export_point_level:
            point_all.to_csv(out_dir / "point_level_typewell_tvt_availability.csv", index=False)
        # Always save a compact sampled table for quick inspection.
        sample_n = min(len(point_all), 200_000)
        point_all.sample(sample_n, random_state=7).to_csv(out_dir / "point_level_sample.csv", index=False)
        for well, point, aux in diagnostic_payloads:
            plot_well(out_dir, well, point, aux, tolerances)
        plot_global(out_dir, per_well[per_well["valid"].astype(bool)], point_all, tolerances)

    valid = per_well[per_well["valid"].astype(bool)]
    report_lines = [
        "# Typewell TVT Availability Audit",
        "",
        "This audit uses only `TVT_true`, `TVT_input/anchor`, and the native `t_TVT` axis.",
        "It does not use GR and does not use a model.",
        "",
        f"- wells: {len(per_well)}",
        f"- valid wells: {len(valid)}",
        f"- audited mask: `{cfg.mask}`",
        f"- tolerances: {', '.join(f'{t:g} ft' for t in tolerances)}",
    ]
    if len(valid):
        report_lines += [
            "",
            "## Global Metrics",
            "",
            f"- mean target-inside-Typewell-range fraction: {valid['target_inside_range_frac'].mean():.4f}",
            f"- median anchor RMSE on audited rows: {valid['anchor_rmse_on_mask'].median():.2f} ft",
            f"- median nearest Typewell abs error: {valid['nearest_typewell_abs_error_ft_median'].median():.4f} ft",
            f"- p95 nearest Typewell abs error median over wells: {valid['nearest_typewell_abs_error_ft_p95'].median():.4f} ft",
        ]
        for tol in tolerances:
            col = f"exists_tol_{tol:g}ft_frac"
            count_col = f"count_tol_{tol:g}ft_median"
            report_lines.append(
                f"- tolerance {tol:g} ft: mean availability={valid[col].mean():.4f}, "
                f"median candidates/row={valid[count_col].median():.1f}"
            )
    report_lines += [
        "",
        "## Files",
        "",
        "- `per_well_typewell_tvt_availability.csv`",
        "- `point_level_sample.csv`",
        "- `global_typewell_tvt_availability_summary.png`",
        "- `*_typewell_tvt_availability.png` for diagnostic wells",
    ]
    (out_dir / "README.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
