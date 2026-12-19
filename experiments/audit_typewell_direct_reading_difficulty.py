#!/usr/bin/env python3
"""Measure how difficult direct Typewell reading is from raw GR motifs.

This audit is model-free.  It asks:

    If I compare a horizontal GR motif to every Typewell GR motif, where does
    the true TVT location rank?

The output quantifies direct-reading ambiguity:
  - true-rank distribution: rank 1 means the true TVT has the best raw GR match.
  - top-k recall around the true TVT.
  - alias gap: TVT distance between the best raw-GR match and the true TVT.
  - margin: score(true TVT) - best score outside a local neighborhood.

This deliberately separates "Typewell contains the right TVT" from "raw GR can
read that TVT without contextual/geological help".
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
    out_dir: str = "outputs/audit_typewell_direct_reading_difficulty"
    wells: str = ""
    max_wells: int = 0
    mask: str = "eval"
    max_rows_per_well: int = 384
    max_typewell_points: int = 768
    motif_windows_ft: str = "0,25,75,150"
    topk: str = "1,5,10,25,50"
    true_neighborhood_ft: float = 2.0
    diagnostic_wells: int = 24
    export_point_level: bool = False
    seed: int = 7


def load_paths(npz_root: Path, split: str, wells: list[str] | None = None) -> list[Path]:
    if wells:
        return [npz_root / split / f"{w}.npz" for w in wells]
    index = npz_root / f"{split}_index.json"
    if index.exists():
        rows = json.loads(index.read_text(encoding="utf-8"))
        paths: list[Path] = []
        for row in rows:
            p = Path(row["path"])
            paths.append(p if p.is_absolute() or p.exists() else npz_root / p)
        return paths
    return sorted((npz_root / split).glob("*.npz"))


def parse_ints(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_floats(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def robust_z(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float64)
    med = np.nanmedian(y)
    mad = np.nanmedian(np.abs(y - med))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = np.nanstd(y)
    if not np.isfinite(scale) or scale < 1e-6:
        return np.zeros_like(y, dtype=np.float32)
    return np.nan_to_num((y - med) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full(len(x_new), np.nan, dtype=np.float32)
    xp = x[m]
    fp = y[m]
    order = np.argsort(xp)
    xp = xp[order]
    fp = fp[order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full(len(x_new), np.nan, dtype=np.float32)
    return np.interp(x_new, xp, fp, left=np.nan, right=np.nan).astype(np.float32)


def ffill_bfill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    out = x.copy()
    finite = np.isfinite(out)
    if not np.any(finite):
        return np.full_like(out, np.nan)
    idx = np.where(finite, np.arange(len(out)), 0)
    np.maximum.accumulate(idx, out=idx)
    out = out[idx]
    finite = np.isfinite(out)
    idx = np.where(finite, np.arange(len(out)), len(out) - 1)
    idx = np.minimum.accumulate(idx[::-1])[::-1]
    return out[idx]


def nearest_indices(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    idx = np.searchsorted(grid, values)
    idx = np.clip(idx, 1, len(grid) - 1)
    left = grid[idx - 1]
    right = grid[idx]
    out = np.where(np.abs(values - left) <= np.abs(values - right), idx - 1, idx).astype(np.int64)
    out[~np.isfinite(values)] = -1
    return out


def select_mask(z: Any, cfg: CFG, h_tvt: np.ndarray, h_tvt_input: np.ndarray, h_gr: np.ndarray) -> np.ndarray:
    base = np.isfinite(h_tvt) & np.isfinite(h_gr)
    if cfg.mask == "all":
        return base
    if cfg.mask == "visible":
        visible = z["h_visible_mask"].astype(bool) if "h_visible_mask" in z.files else np.isfinite(h_tvt_input)
        return base & visible
    if cfg.mask == "eval":
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        return base & eval_mask
    raise ValueError(f"Unknown mask: {cfg.mask}")


def choose_rows(mask: np.ndarray, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if len(idx) <= max_rows or max_rows <= 0:
        return idx
    # Deterministic stratified sample keeps the whole MD span visible.
    q = np.linspace(0, len(idx) - 1, max_rows)
    return idx[np.rint(q).astype(int)]


def downsample_typewell(tvt: np.ndarray, gr: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    m = np.isfinite(tvt) & np.isfinite(gr)
    tvt = np.asarray(tvt[m], dtype=np.float64)
    gr = np.asarray(gr[m], dtype=np.float64)
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    keep = np.concatenate([[True], np.diff(tvt) > 1e-9])
    tvt = tvt[keep]
    gr = gr[keep]
    if len(tvt) <= max_points or max_points <= 0:
        return tvt.astype(np.float32), gr.astype(np.float32)
    grid = np.linspace(float(tvt[0]), float(tvt[-1]), max_points, dtype=np.float32)
    return grid, finite_interp(grid, tvt, gr)


def patch_descriptor(axis: np.ndarray, signal_z: np.ndarray, centers: np.ndarray, window_ft: float, n_points: int = 33) -> np.ndarray:
    if window_ft <= 0:
        desc = finite_interp(centers, axis, signal_z)[:, None]
        return np.nan_to_num(desc, nan=0.0).astype(np.float32)
    rel = np.linspace(-0.5 * window_ft, 0.5 * window_ft, n_points, dtype=np.float32)
    patches = np.empty((len(centers), n_points), dtype=np.float32)
    for i, c in enumerate(centers):
        patches[i] = finite_interp(float(c) + rel, axis, signal_z)
    patches = np.nan_to_num(patches, nan=0.0, posinf=0.0, neginf=0.0)
    patches = patches - patches.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(patches, axis=1, keepdims=True)
    return (patches / np.maximum(norm, 1e-6)).astype(np.float32)


def point_descriptor(values: np.ndarray) -> np.ndarray:
    x = np.asarray(values, dtype=np.float32)[:, None]
    return x


def score_matrix(h_desc: np.ndarray, t_desc: np.ndarray, window_ft: float) -> np.ndarray:
    if window_ft <= 0:
        return -np.abs(h_desc - t_desc.T).astype(np.float32)
    return (h_desc @ t_desc.T).astype(np.float32)


def ranks_and_margins(
    score: np.ndarray,
    tvt_axis: np.ndarray,
    tvt_true: np.ndarray,
    topk: list[int],
    true_neighborhood_ft: float,
) -> pd.DataFrame:
    true_idx = nearest_indices(tvt_true, tvt_axis)
    rows = []
    for i in range(score.shape[0]):
        j = int(true_idx[i])
        if j < 0 or not np.isfinite(score[i, j]):
            continue
        s = score[i]
        true_score = float(s[j])
        rank = 1 + int(np.sum(s > true_score))
        arg = int(np.nanargmax(s))
        alias_mask = np.abs(tvt_axis - float(tvt_true[i])) > true_neighborhood_ft
        best_alias_score = float(np.nanmax(s[alias_mask])) if np.any(alias_mask) else np.nan
        local_mask = np.abs(tvt_axis - float(tvt_true[i])) <= true_neighborhood_ft
        best_local_score = float(np.nanmax(s[local_mask])) if np.any(local_mask) else np.nan
        rec = {f"top{k}": int(rank <= k) for k in topk}
        rows.append(
            {
                "local_row": i,
                "true_idx": j,
                "argmax_idx": arg,
                "true_score": true_score,
                "argmax_score": float(s[arg]),
                "best_alias_score": best_alias_score,
                "best_local_score": best_local_score,
                "true_minus_best_alias_margin": true_score - best_alias_score,
                "local_minus_best_alias_margin": best_local_score - best_alias_score,
                "rank_true": float(rank),
                "argmax_tvt": float(tvt_axis[arg]),
                "argmax_abs_error_ft": float(abs(tvt_axis[arg] - tvt_true[i])),
                **rec,
            }
        )
    return pd.DataFrame(rows)


def safe_stats(x: np.ndarray) -> dict[str, float]:
    y = np.asarray(x, dtype=np.float64)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return {"mean": np.nan, "median": np.nan, "p90": np.nan, "p95": np.nan}
    return {
        "mean": float(np.mean(y)),
        "median": float(np.median(y)),
        "p90": float(np.percentile(y, 90)),
        "p95": float(np.percentile(y, 95)),
    }


def analyze_well(path: Path, cfg: CFG, windows: list[float], topk: list[int], rng: np.random.Generator) -> tuple[list[dict[str, Any]], pd.DataFrame, dict[str, Any]]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(np.float64)
        h_gr = z["h_GR"].astype(np.float64)
        h_tvt = z["h_TVT"].astype(np.float64)
        h_tvt_input = z["h_TVT_input"].astype(np.float64)
        t_tvt_raw = z["t_TVT"].astype(np.float64)
        t_gr_raw = z["t_GR"].astype(np.float64)
        mask = select_mask(z, cfg, h_tvt, h_tvt_input, h_gr)

    rows = choose_rows(mask, cfg.max_rows_per_well, rng)
    if len(rows) < 4:
        return [{"well": well, "valid": False, "reason": "too_few_rows"}], pd.DataFrame(), {}

    t_tvt, t_gr = downsample_typewell(t_tvt_raw, t_gr_raw, cfg.max_typewell_points)
    if len(t_tvt) < 4:
        return [{"well": well, "valid": False, "reason": "too_few_typewell_points"}], pd.DataFrame(), {}

    h_md = md[rows]
    h_tvt = h_tvt[rows]
    h_anchor = ffill_bfill(h_tvt_input)[rows]
    h_gr_z_full = robust_z(h_gr)
    t_gr_z = robust_z(t_gr)
    anchor_rmse = float(np.sqrt(np.nanmean((h_anchor - h_tvt) ** 2)))

    summaries: list[dict[str, Any]] = []
    point_parts: list[pd.DataFrame] = []
    diag: dict[str, Any] = {"well": well, "md": h_md, "tvt": h_tvt, "anchor": h_anchor, "t_tvt": t_tvt, "scores": {}}

    for window in windows:
        if window <= 0:
            h_desc = point_descriptor(h_gr_z_full[rows])
            t_desc = point_descriptor(t_gr_z)
        else:
            h_desc = patch_descriptor(md, h_gr_z_full, h_md, window)
            t_desc = patch_descriptor(t_tvt, t_gr_z, t_tvt, window)
        score = score_matrix(h_desc, t_desc, window)
        metr = ranks_and_margins(score, t_tvt, h_tvt, topk, cfg.true_neighborhood_ft)
        if metr.empty:
            summaries.append({"well": well, "valid": False, "method": f"motif_{window:g}ft", "reason": "empty_metrics"})
            continue
        metr.insert(0, "well", well)
        metr.insert(1, "motif_window_ft", window)
        metr["MD"] = h_md[metr["local_row"].to_numpy(int)]
        metr["TVT_true"] = h_tvt[metr["local_row"].to_numpy(int)]
        metr["TVT_anchor"] = h_anchor[metr["local_row"].to_numpy(int)]
        point_parts.append(metr)
        method = f"motif_{window:g}ft"
        summary: dict[str, Any] = {
            "well": well,
            "valid": True,
            "method": method,
            "motif_window_ft": float(window),
            "n_rows": int(len(metr)),
            "anchor_rmse_on_sample": anchor_rmse,
        }
        for col in [
            "rank_true",
            "argmax_abs_error_ft",
            "true_minus_best_alias_margin",
            "local_minus_best_alias_margin",
        ]:
            for stat, val in safe_stats(metr[col].to_numpy(float)).items():
                summary[f"{col}_{stat}"] = val
        for k in topk:
            summary[f"recall_true_top{k}"] = float(metr[f"top{k}"].mean())
        summary["argmax_within_2ft_frac"] = float((metr["argmax_abs_error_ft"] <= 2.0).mean())
        summary["argmax_within_10ft_frac"] = float((metr["argmax_abs_error_ft"] <= 10.0).mean())
        summaries.append(summary)
        if len(diag["scores"]) < 2 and window in (0.0, max(windows)):
            diag["scores"][method] = score

    point = pd.concat(point_parts, ignore_index=True) if point_parts else pd.DataFrame()
    return summaries, point, diag


def plot_well(out_dir: Path, diag: dict[str, Any]) -> None:
    if not diag or not diag.get("scores"):
        return
    well = str(diag["well"])
    n = len(diag["scores"])
    fig, axes = plt.subplots(n + 1, 1, figsize=(14, 4 + 3.5 * n), constrained_layout=True)
    if n == 0:
        return
    fig.suptitle(f"{well} | direct Typewell reading difficulty", fontsize=14)
    axes[0].plot(diag["md"], diag["tvt"], color="black", lw=1.1, label="TVT_true")
    axes[0].plot(diag["md"], diag["anchor"], color="#2ca02c", lw=0.9, label="anchor")
    axes[0].set_ylabel("TVT")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.2)
    for ax, (method, score) in zip(axes[1:], diag["scores"].items()):
        finite = score[np.isfinite(score)]
        lo, hi = np.percentile(finite, [2, 98]) if finite.size else (-1, 1)
        ax.imshow(
            score.T,
            origin="lower",
            aspect="auto",
            cmap="viridis",
            vmin=float(lo),
            vmax=float(hi),
            extent=[float(diag["md"][0]), float(diag["md"][-1]), float(diag["t_tvt"][0]), float(diag["t_tvt"][-1])],
        )
        ax.plot(diag["md"], diag["tvt"], color="white", lw=1.0, label="true")
        ax.plot(diag["md"], diag["anchor"], color="#ffdd57", lw=0.8, label="anchor")
        ax.set_title(method)
        ax.set_ylabel("Typewell TVT")
        ax.legend(fontsize=8)
    axes[-1].set_xlabel("MD")
    fig.savefig(out_dir / f"{well}_direct_typewell_reading.png", dpi=150)
    plt.close(fig)


def plot_global(out_dir: Path, per: pd.DataFrame, points: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    fig.suptitle("Direct Typewell reading difficulty", fontsize=14)
    for method, g in per[per["valid"].astype(bool)].groupby("method"):
        axes[0, 0].hist(np.clip(g["rank_true_median"].to_numpy(float), 1, 200), bins=60, alpha=0.45, label=method)
        axes[0, 1].hist(np.clip(g["argmax_abs_error_ft_median"].to_numpy(float), 0, 200), bins=60, alpha=0.45, label=method)
    axes[0, 0].set_title("Per-well median true rank")
    axes[0, 0].set_xlabel("rank clipped [1,200]")
    axes[0, 0].set_ylabel("wells")
    axes[0, 1].set_title("Per-well median argmax TVT error")
    axes[0, 1].set_xlabel("ft clipped [0,200]")
    axes[0, 1].set_ylabel("wells")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    best = per[per["valid"].astype(bool)].sort_values("motif_window_ft").groupby("well").tail(1)
    axes[1, 0].scatter(best["anchor_rmse_on_sample"], best["rank_true_median"], s=12, alpha=0.45)
    axes[1, 0].set_xlabel("anchor RMSE")
    axes[1, 0].set_ylabel("median true rank")
    axes[1, 0].set_title("Difficulty vs anchor quality")
    if not points.empty:
        method = sorted(points["motif_window_ft"].unique())[-1]
        sub = points[points["motif_window_ft"].eq(method)]
        axes[1, 1].hexbin(
            sub["argmax_abs_error_ft"].to_numpy(float),
            sub["rank_true"].to_numpy(float),
            gridsize=55,
            mincnt=1,
            cmap="viridis",
            xscale="linear",
            yscale="log",
        )
        axes[1, 1].set_xlabel("argmax TVT error ft")
        axes[1, 1].set_ylabel("true rank log")
        axes[1, 1].set_title(f"Point difficulty, motif {method:g} ft")
    fig.savefig(out_dir / "global_direct_typewell_reading_difficulty.png", dpi=160)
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
        elif isinstance(v, float):
            ap.add_argument(arg, type=float, default=v)
        else:
            ap.add_argument(arg, default=v)
    args = ap.parse_args()
    cfg = CFG(**vars(args))

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    rng = np.random.default_rng(cfg.seed)
    windows = parse_floats(cfg.motif_windows_ft)
    topk = parse_ints(cfg.topk)
    wells = [w.strip() for w in cfg.wells.split(",") if w.strip()] if cfg.wells else None
    paths = load_paths(Path(cfg.npz_root), cfg.split, wells=wells)
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]

    summaries: list[dict[str, Any]] = []
    points: list[pd.DataFrame] = []
    diagnostics: list[dict[str, Any]] = []
    for path in paths:
        s, p, diag = analyze_well(path, cfg, windows, topk, rng)
        summaries.extend(s)
        if not p.empty:
            points.append(p)
        if diag and len(diagnostics) < cfg.diagnostic_wells:
            diagnostics.append(diag)

    per = pd.DataFrame(summaries)
    per.to_csv(out_dir / "per_well_direct_typewell_reading_difficulty.csv", index=False)
    point = pd.concat(points, ignore_index=True) if points else pd.DataFrame()
    if not point.empty:
        if cfg.export_point_level:
            point.to_csv(out_dir / "point_level_direct_typewell_reading_difficulty.csv", index=False)
        else:
            point.sample(min(len(point), 200_000), random_state=cfg.seed).to_csv(out_dir / "point_level_sample.csv", index=False)
    for diag in diagnostics:
        plot_well(out_dir, diag)
    if not per.empty:
        plot_global(out_dir, per, point)

    valid = per[per["valid"].astype(bool)] if "valid" in per else pd.DataFrame()
    lines = [
        "# Direct Typewell Reading Difficulty",
        "",
        "Model-free audit: raw horizontal GR motifs are compared to raw Typewell GR motifs.",
        "The target is hard to read directly when the true TVT has poor rank, low top-k recall, or negative alias margin.",
        "",
        f"- wells: {len(paths)}",
        f"- valid rows: {len(valid)} method-well rows",
        f"- mask: `{cfg.mask}`",
        f"- motif windows: {', '.join(f'{w:g} ft' for w in windows)}",
    ]
    if len(valid):
        lines += ["", "## Global Metrics", ""]
        for method, g in valid.groupby("method"):
            lines += [
                f"### {method}",
                f"- median true-rank median: {g['rank_true_median'].median():.1f}",
                f"- median argmax abs error median: {g['argmax_abs_error_ft_median'].median():.1f} ft",
                f"- median recall@10: {g['recall_true_top10'].median():.3f}",
                f"- median recall@50: {g['recall_true_top50'].median():.3f}",
                f"- median true-vs-alias margin: {g['true_minus_best_alias_margin_median'].median():.3f}",
                "",
            ]
    lines += [
        "## Files",
        "",
        "- `per_well_direct_typewell_reading_difficulty.csv`",
        "- `point_level_sample.csv` or full point-level CSV",
        "- `global_direct_typewell_reading_difficulty.png`",
        "- `*_direct_typewell_reading.png` diagnostic figures",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
