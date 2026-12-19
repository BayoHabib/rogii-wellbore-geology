"""Audit whether geological context separates repeated TVT_t interval visits.

For a native typewell interval j, horizontal points in the eval zone may visit
that same vertical interval several times along MD.  If those visits are
separable from observable context, then the hard problem is not point TVT
decoding inside the interval.  It is choosing the correct lateral component.

This script uses true TVT only to assign labels:

    horizontal point -> native TVT_t interval -> component id

The tested feature families do not include true TVT:

    gr_only      : horizontal GR and local GR context
    z_only       : Z and local trajectory derivatives
    gr_z         : GR context + Z context
    xyz_no_md    : X/Y/Z and local trajectory derivatives
    md_xyz       : MD/X/Y/Z and local trajectory derivatives

For every multi-component native interval, a simple nearest-centroid classifier
is evaluated.  The important metric is lift over the majority-component
baseline.  MD/X/Y often separates components by construction; GR/Z separation is
the stricter evidence that geological context can disambiguate repeated visits.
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
    out_dir: str = "outputs/audit_component_context_separability"
    max_wells: int = 0
    diagnostic_wells: int = 12
    min_components: int = 2
    min_points_per_component: int = 3
    min_total_points: int = 12
    rolling_short: int = 5
    rolling_long: int = 25


FEATURE_SETS = {
    "gr_only": [
        "GR",
        "GR_smooth_short",
        "GR_smooth_long",
        "GR_resid_short",
        "GR_resid_long",
        "dGR_dMD",
    ],
    "z_only": [
        "Z",
        "Z_smooth_short",
        "Z_smooth_long",
        "Z_resid_short",
        "Z_resid_long",
        "dZ_dMD",
        "d2Z_dMD2",
    ],
    "gr_z": [
        "GR",
        "GR_smooth_short",
        "GR_smooth_long",
        "GR_resid_short",
        "GR_resid_long",
        "dGR_dMD",
        "Z",
        "Z_smooth_short",
        "Z_smooth_long",
        "Z_resid_short",
        "Z_resid_long",
        "dZ_dMD",
        "d2Z_dMD2",
    ],
    "xyz_no_md": [
        "X",
        "Y",
        "Z",
        "dX_dMD",
        "dY_dMD",
        "dZ_dMD",
        "d2Z_dMD2",
        "step_xy",
        "step_xyz",
    ],
    "md_xyz": [
        "MD",
        "X",
        "Y",
        "Z",
        "dX_dMD",
        "dY_dMD",
        "dZ_dMD",
        "d2Z_dMD2",
        "step_xy",
        "step_xyz",
    ],
}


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
    alpha = np.full(len(x), np.nan, dtype=float)
    if n_intervals <= 0:
        return idx, np.zeros(len(x), dtype=bool), alpha
    inside = np.isfinite(x) & (x >= axis[0]) & (x <= axis[-1])
    right = np.searchsorted(axis, x[inside], side="right")
    right = np.clip(right, 1, len(axis) - 1)
    left = right - 1
    idx[inside] = left.astype(np.int64)
    width = np.maximum(axis[idx[inside] + 1] - axis[idx[inside]], 1e-9)
    alpha[inside] = np.clip((x[inside] - axis[idx[inside]]) / width, 0.0, 1.0)
    return idx, inside, alpha


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    s = pd.Series(np.asarray(x, dtype=float))
    return s.rolling(window, center=True, min_periods=1).mean().to_numpy(dtype=float)


def safe_grad(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    out = np.full_like(y, np.nan, dtype=float)
    m = np.isfinite(y) & np.isfinite(x)
    if np.sum(m) < 2:
        return out
    idx = np.flatnonzero(m)
    out[idx] = np.gradient(y[idx], x[idx])
    return out


def robust_scale_matrix(df: pd.DataFrame, columns: list[str]) -> np.ndarray:
    x = df[columns].to_numpy(dtype=float)
    med = np.nanmedian(x, axis=0)
    q25 = np.nanpercentile(x, 25, axis=0)
    q75 = np.nanpercentile(x, 75, axis=0)
    scale = q75 - q25
    fallback = np.nanstd(x, axis=0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, fallback)
    scale = np.where(np.isfinite(scale) & (scale > 1e-9), scale, 1.0)
    return (x - med) / scale


def point_context_frame(
    well: str,
    h_row: np.ndarray,
    h_md: np.ndarray,
    h_x: np.ndarray,
    h_y: np.ndarray,
    h_z: np.ndarray,
    h_gr: np.ndarray,
    h_tvt: np.ndarray,
    h_eval_mask: np.ndarray,
    interval_idx: np.ndarray,
    inside: np.ndarray,
    alpha: np.ndarray,
    cfg: CFG,
) -> pd.DataFrame:
    gr_short = rolling_mean(h_gr, cfg.rolling_short)
    gr_long = rolling_mean(h_gr, cfg.rolling_long)
    z_short = rolling_mean(h_z, cfg.rolling_short)
    z_long = rolling_mean(h_z, cfg.rolling_long)
    dgr = safe_grad(h_gr, h_md)
    dx = safe_grad(h_x, h_md)
    dy = safe_grad(h_y, h_md)
    dz = safe_grad(h_z, h_md)
    d2z = safe_grad(dz, h_md)
    step_xy = np.sqrt(dx**2 + dy**2)
    step_xyz = np.sqrt(dx**2 + dy**2 + dz**2)

    return pd.DataFrame(
        {
            "well": well,
            "row_id": h_row,
            "MD": h_md,
            "X": h_x,
            "Y": h_y,
            "Z": h_z,
            "GR": h_gr,
            "TVT": h_tvt,
            "eval": h_eval_mask.astype(bool),
            "interval_inside": inside.astype(bool),
            "native_interval_idx": interval_idx,
            "interval_alpha": alpha,
            "GR_smooth_short": gr_short,
            "GR_smooth_long": gr_long,
            "GR_resid_short": h_gr - gr_short,
            "GR_resid_long": h_gr - gr_long,
            "dGR_dMD": dgr,
            "Z_smooth_short": z_short,
            "Z_smooth_long": z_long,
            "Z_resid_short": h_z - z_short,
            "Z_resid_long": h_z - z_long,
            "dX_dMD": dx,
            "dY_dMD": dy,
            "dZ_dMD": dz,
            "d2Z_dMD2": d2z,
            "step_xy": step_xy,
            "step_xyz": step_xyz,
        }
    )


def assign_components(points: pd.DataFrame) -> pd.DataFrame:
    """Assign component ids within each native interval using row continuity."""
    out_parts: list[pd.DataFrame] = []
    for native_idx, g in points.groupby("native_interval_idx", sort=False):
        if int(native_idx) < 0:
            continue
        g = g.sort_values("row_id").copy()
        rows = g["row_id"].to_numpy(dtype=int)
        # A component is a contiguous run of points that remain in the same
        # native interval.  If the curve leaves and later returns to the same
        # interval, row_id is no longer consecutive and a new component starts.
        breaks = np.concatenate([[True], np.diff(rows) > 1])
        comp = np.cumsum(breaks) - 1
        g["component_id"] = comp.astype(int)
        out_parts.append(g)
    return pd.concat(out_parts, ignore_index=True) if out_parts else pd.DataFrame()


def nearest_centroid_metrics(x: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    labels = np.asarray(labels, dtype=int)
    keep = np.isfinite(x).all(axis=1)
    x = x[keep]
    labels = labels[keep]
    uniq, counts = np.unique(labels, return_counts=True)
    if len(uniq) < 2 or len(x) == 0:
        return {}
    centroids = np.vstack([x[labels == lab].mean(axis=0) for lab in uniq])
    dist = np.sum((x[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    pred = uniq[np.argmin(dist, axis=1)]
    acc = float(np.mean(pred == labels))
    majority = float(np.max(counts) / np.sum(counts))

    # Separation score: nearest other centroid distance normalized by average
    # within-component RMS radius.  >1 means centroids are farther apart than
    # local component spread.
    within_rms_parts: list[float] = []
    for i, lab in enumerate(uniq):
        xi = x[labels == lab]
        if len(xi) == 0:
            continue
        within_rms_parts.append(float(np.sqrt(np.mean(np.sum((xi - centroids[i]) ** 2, axis=1)))))
    within_rms = float(np.mean(within_rms_parts)) if within_rms_parts else float("nan")
    centroid_dist = np.sqrt(np.sum((centroids[:, None, :] - centroids[None, :, :]) ** 2, axis=2))
    centroid_dist[centroid_dist == 0] = np.nan
    min_centroid_dist = float(np.nanmin(centroid_dist))
    median_centroid_dist = float(np.nanmedian(centroid_dist))
    separation = min_centroid_dist / within_rms if np.isfinite(within_rms) and within_rms > 1e-9 else float("nan")
    return {
        "n_points": int(len(x)),
        "n_components": int(len(uniq)),
        "majority_acc": majority,
        "nearest_centroid_acc": acc,
        "acc_lift": acc - majority,
        "min_centroid_dist": min_centroid_dist,
        "median_centroid_dist": median_centroid_dist,
        "within_rms": within_rms,
        "separation_ratio": float(separation),
    }


def analyze_well(path: Path, cfg: CFG) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_row = z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(z["h_TVT"]))
        h_md = z["h_MD"].astype(float)
        h_x = z["h_X"].astype(float)
        h_y = z["h_Y"].astype(float)
        h_z = z["h_Z"].astype(float)
        h_gr = z["h_GR"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt = z["t_TVT"].astype(float)

    axis = unique_sorted_tvt(t_tvt)
    if len(axis) < 2:
        return [], [], pd.DataFrame()
    interval_idx, inside, alpha = locate_interval_idx(h_tvt, axis)
    points = point_context_frame(
        well,
        h_row,
        h_md,
        h_x,
        h_y,
        h_z,
        h_gr,
        h_tvt,
        h_eval_mask,
        interval_idx,
        inside,
        alpha,
        cfg,
    )
    feature_cols = sorted({c for cols in FEATURE_SETS.values() for c in cols})
    finite_features = np.isfinite(points[feature_cols].to_numpy(dtype=float)).all(axis=1)
    points = points[points["eval"] & points["interval_inside"] & finite_features].copy()
    if points.empty:
        return [], [], pd.DataFrame()
    points = assign_components(points)
    if points.empty:
        return [], [], pd.DataFrame()

    interval_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []

    scaled_by_set = {name: robust_scale_matrix(points, cols) for name, cols in FEATURE_SETS.items()}
    points = points.reset_index(drop=True)
    original_index = np.arange(len(points))
    points["_local_index"] = original_index

    for native_idx, g in points.groupby("native_interval_idx", sort=False):
        comp_counts = g.groupby("component_id").size()
        good_components = comp_counts[comp_counts >= cfg.min_points_per_component].index.to_numpy(dtype=int)
        if len(good_components) < cfg.min_components:
            continue
        g = g[g["component_id"].isin(good_components)].copy()
        if len(g) < cfg.min_total_points:
            continue
        labels = g["component_id"].to_numpy(dtype=int)
        local_idx = g["_local_index"].to_numpy(dtype=int)
        base = {
            "well": well,
            "native_interval_idx": int(native_idx),
            "n_points": int(len(g)),
            "n_components": int(len(np.unique(labels))),
            "majority_component_frac": float(g.groupby("component_id").size().max() / len(g)),
            "md_min": float(g["MD"].min()),
            "md_max": float(g["MD"].max()),
            "md_span": float(g["MD"].max() - g["MD"].min()),
            "tvt_min": float(g["TVT"].min()),
            "tvt_max": float(g["TVT"].max()),
            "tvt_range": float(g["TVT"].max() - g["TVT"].min()),
            "gr_mean": float(g["GR"].mean()),
            "gr_std": float(g["GR"].std(ddof=0)),
            "z_range": float(g["Z"].max() - g["Z"].min()),
        }
        for feature_set, x_all in scaled_by_set.items():
            metrics = nearest_centroid_metrics(x_all[local_idx], labels)
            if not metrics:
                continue
            row = {**base, "feature_set": feature_set, **metrics}
            interval_rows.append(row)

        for comp_id, cg in g.groupby("component_id", sort=False):
            component_rows.append(
                {
                    "well": well,
                    "native_interval_idx": int(native_idx),
                    "component_id": int(comp_id),
                    "n_points": int(len(cg)),
                    "md_min": float(cg["MD"].min()),
                    "md_max": float(cg["MD"].max()),
                    "md_span": float(cg["MD"].max() - cg["MD"].min()),
                    "x_mean": float(cg["X"].mean()),
                    "y_mean": float(cg["Y"].mean()),
                    "z_mean": float(cg["Z"].mean()),
                    "gr_mean": float(cg["GR"].mean()),
                    "gr_std": float(cg["GR"].std(ddof=0)),
                    "tvt_mean": float(cg["TVT"].mean()),
                    "tvt_range": float(cg["TVT"].max() - cg["TVT"].min()),
                }
            )

    return interval_rows, component_rows, points


def summarize_interval_scores(interval_scores: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    if interval_scores.empty:
        return pd.DataFrame(), {}
    grouped_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "n_scored_interval_feature_rows": int(len(interval_scores)),
        "n_scored_intervals": int(interval_scores[["well", "native_interval_idx"]].drop_duplicates().shape[0]),
    }
    for feature_set, g in interval_scores.groupby("feature_set", sort=False):
        weights = g["n_points"].to_numpy(dtype=float)
        row: dict[str, Any] = {
            "feature_set": feature_set,
            "n_intervals": int(len(g)),
            "n_points": int(g["n_points"].sum()),
        }
        for col in [
            "majority_acc",
            "nearest_centroid_acc",
            "acc_lift",
            "separation_ratio",
            "min_centroid_dist",
            "within_rms",
        ]:
            v = g[col].to_numpy(dtype=float)
            m = np.isfinite(v) & np.isfinite(weights) & (weights > 0)
            row[f"{col}_weighted_mean"] = float(np.average(v[m], weights=weights[m])) if np.any(m) else float("nan")
            row[f"{col}_median"] = float(np.nanmedian(v)) if np.any(np.isfinite(v)) else float("nan")
            row[f"{col}_p25"] = float(np.nanpercentile(v, 25)) if np.any(np.isfinite(v)) else float("nan")
            row[f"{col}_p75"] = float(np.nanpercentile(v, 75)) if np.any(np.isfinite(v)) else float("nan")
        grouped_rows.append(row)
        for k, v in row.items():
            if k != "feature_set":
                summary[f"{feature_set}_{k}"] = v
    return pd.DataFrame(grouped_rows), summary


def plot_global(summary_by_feature: pd.DataFrame, interval_scores: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    if summary_by_feature.empty:
        return
    order = list(FEATURE_SETS.keys())
    s = summary_by_feature.set_index("feature_set").reindex(order).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(s))
    axes[0].bar(x - 0.2, s["majority_acc_weighted_mean"], width=0.4, label="majority")
    axes[0].bar(x + 0.2, s["nearest_centroid_acc_weighted_mean"], width=0.4, label="nearest centroid")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(s["feature_set"], rotation=25, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("weighted accuracy")
    axes[0].set_title("Component classification inside same TVT_t interval")
    axes[0].legend()

    axes[1].bar(x, s["acc_lift_weighted_mean"], color="tab:green", alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(s["feature_set"], rotation=25, ha="right")
    axes[1].set_ylabel("accuracy lift over majority")
    axes[1].set_title("Useful disambiguation signal")
    fig.tight_layout()
    fig.savefig(fig_dir / "global_context_separability_by_feature_set.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    for feature_set in ["gr_only", "z_only", "gr_z", "xyz_no_md", "md_xyz"]:
        g = interval_scores[interval_scores["feature_set"] == feature_set]
        if g.empty:
            continue
        ax.hist(g["acc_lift"], bins=np.linspace(-0.2, 1.0, 61), alpha=0.35, label=feature_set)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("accuracy lift over majority")
    ax.set_ylabel("interval-feature rows")
    ax.set_title("Distribution of component separability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "context_separability_lift_distribution.png", dpi=150)
    plt.close(fig)


def plot_diagnostics(
    component_catalog: pd.DataFrame,
    interval_scores: pd.DataFrame,
    out_dir: Path,
    cfg: CFG,
) -> None:
    diag_dir = out_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    if component_catalog.empty or interval_scores.empty:
        return
    # Prefer intervals where GR+Z helps, and include some hard cases where only
    # MD/XYZ helps.
    pivot = interval_scores.pivot_table(
        index=["well", "native_interval_idx"],
        columns="feature_set",
        values="acc_lift",
        aggfunc="mean",
    ).reset_index()
    pivot["interesting"] = pivot.get("gr_z", 0).fillna(0) + 0.5 * pivot.get("z_only", 0).fillna(0)
    selected = pivot.sort_values("interesting", ascending=False).head(cfg.diagnostic_wells)
    for _, row in selected.iterrows():
        well = row["well"]
        native_idx = int(row["native_interval_idx"])
        g = component_catalog[
            (component_catalog["well"] == well) & (component_catalog["native_interval_idx"] == native_idx)
        ].copy()
        if g.empty:
            continue
        fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
        colors = plt.cm.tab20(np.linspace(0, 1, max(int(g["component_id"].nunique()), 1)))
        comp_to_color = {comp: colors[i % len(colors)] for i, comp in enumerate(sorted(g["component_id"].unique()))}
        for comp, cg in g.groupby("component_id"):
            color = comp_to_color[comp]
            axes[0].hlines(comp, cg["md_min"].iloc[0], cg["md_max"].iloc[0], color=color, lw=5)
            axes[1].scatter(0.5 * (cg["md_min"] + cg["md_max"]), cg["gr_mean"], s=30, color=color)
            axes[2].scatter(0.5 * (cg["md_min"] + cg["md_max"]), cg["z_mean"], s=30, color=color)
        axes[0].set_ylabel("component")
        axes[1].set_ylabel("GR mean")
        axes[2].set_ylabel("Z mean")
        axes[2].set_xlabel("MD")
        title_parts = [f"{well} interval={native_idx}"]
        for fs in ["gr_only", "z_only", "gr_z", "md_xyz"]:
            if fs in row and pd.notna(row[fs]):
                title_parts.append(f"{fs} lift={row[fs]:.2f}")
        fig.suptitle(" | ".join(title_parts))
        fig.tight_layout()
        fig.savefig(diag_dir / f"{well}_{native_idx}_component_context.png", dpi=150)
        plt.close(fig)


def parse_args() -> CFG:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--diagnostic-wells", type=int, default=CFG.diagnostic_wells)
    parser.add_argument("--min-components", type=int, default=CFG.min_components)
    parser.add_argument("--min-points-per-component", type=int, default=CFG.min_points_per_component)
    parser.add_argument("--min-total-points", type=int, default=CFG.min_total_points)
    parser.add_argument("--rolling-short", type=int, default=CFG.rolling_short)
    parser.add_argument("--rolling-long", type=int, default=CFG.rolling_long)
    return CFG(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: cfg.max_wells]

    interval_parts: list[dict[str, Any]] = []
    component_parts: list[dict[str, Any]] = []
    for i, path in enumerate(paths, 1):
        interval_rows, component_rows, _ = analyze_well(path, cfg)
        interval_parts.extend(interval_rows)
        component_parts.extend(component_rows)
        if i % 50 == 0 or i == len(paths):
            print(f"[component-separability] processed {i}/{len(paths)} wells")

    interval_scores = pd.DataFrame(interval_parts)
    component_catalog = pd.DataFrame(component_parts)
    interval_scores.to_csv(out_dir / "per_interval_component_context_scores.csv", index=False)
    component_catalog.to_csv(out_dir / "component_context_catalog.csv", index=False)
    summary_by_feature, summary = summarize_interval_scores(interval_scores)
    summary_by_feature.to_csv(out_dir / "summary_by_feature_set.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_global(summary_by_feature, interval_scores, out_dir)
    plot_diagnostics(component_catalog, interval_scores, out_dir, cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
