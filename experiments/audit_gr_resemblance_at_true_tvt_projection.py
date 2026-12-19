"""Audit GR resemblance after projecting horizontal TVT onto the typewell.

For each horizontal point with known TVT_h:

1. Find the typewell TVT interval [TVT_t[j], TVT_t[j+1]] containing TVT_h.
2. Compare GR_h(point) with:
   - linearly interpolated GR_t(TVT_h)
   - the raw endpoint interval [GR_t[j], GR_t[j+1]]
   - the robust-z endpoint interval in per-well GR-z space

This uses train targets for diagnosis only.  It is not deployable.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/audit_gr_resemblance_at_true_tvt_projection"
    max_wells: int = 0
    eps: float = 1e-9


def robust_z(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    med = np.nanmedian(y)
    mad = np.nanmedian(np.abs(y - med))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < eps:
        scale = np.nanstd(y)
    if not np.isfinite(scale) or scale < eps:
        return np.zeros_like(y, dtype=np.float32)
    return ((y - med) / scale).astype(np.float32)


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    out: list[Path] = []
    for row in rows:
        p = Path(row["path"])
        out.append(p if p.is_absolute() or p.exists() else npz_root / p)
    return out


def finite_typewell(t_tvt: np.ndarray, t_gr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.isfinite(t_tvt) & np.isfinite(t_gr)
    tvt = np.asarray(t_tvt[m], dtype=float)
    gr = np.asarray(t_gr[m], dtype=float)
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    keep = np.concatenate([[True], np.diff(tvt) > 1e-9])
    return tvt[keep], gr[keep]


def interval_distance_to_value(value: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    lower = np.minimum(lo, hi)
    upper = np.maximum(lo, hi)
    return np.maximum(np.maximum(lower - value, value - upper), 0.0)


def analyze_well(path: Path, cfg: CFG) -> tuple[dict[str, Any], pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_tvt = z["h_TVT"].astype(float)
        h_gr = z["h_GR"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt_raw = z["t_TVT"].astype(float)
        t_gr_raw = z["t_GR"].astype(float)

    t_tvt, t_gr = finite_typewell(t_tvt_raw, t_gr_raw)
    if len(t_tvt) < 2:
        return {"well": well, "valid": False, "reason": "typewell_lt_2"}, pd.DataFrame()

    valid_h = np.isfinite(h_tvt) & np.isfinite(h_gr)
    inside = valid_h & (h_tvt >= t_tvt[0]) & (h_tvt <= t_tvt[-1])
    idx_right = np.searchsorted(t_tvt, h_tvt[inside], side="right")
    idx_right = np.clip(idx_right, 1, len(t_tvt) - 1)
    idx_left = idx_right - 1

    t0 = t_tvt[idx_left]
    t1 = t_tvt[idx_right]
    g0 = t_gr[idx_left]
    g1 = t_gr[idx_right]
    alpha = (h_tvt[inside] - t0) / np.maximum(t1 - t0, cfg.eps)
    gr_interp = g0 + alpha * (g1 - g0)
    h_gr_inside = h_gr[inside]

    h_z = robust_z(h_gr)
    t_z = robust_z(t_gr)
    hz = h_z[inside]
    z0 = t_z[idx_left]
    z1 = t_z[idx_right]
    z_interp = z0 + alpha * (z1 - z0)

    raw_abs_interp = np.abs(h_gr_inside - gr_interp)
    z_abs_interp = np.abs(hz - z_interp)
    raw_interval_dist = interval_distance_to_value(h_gr_inside, g0, g1)
    z_interval_dist = interval_distance_to_value(hz, z0, z1)

    point_rows = pd.DataFrame(
        {
            "well": well,
            "row": np.flatnonzero(inside),
            "eval_mask": h_eval_mask[inside].astype(int),
            "visible_mask": np.isfinite(h_tvt_input[inside]).astype(int),
            "TVT_h": h_tvt[inside],
            "GR_h": h_gr_inside,
            "TVT_t_left": t0,
            "TVT_t_right": t1,
            "GR_t_left": g0,
            "GR_t_right": g1,
            "GR_t_interp": gr_interp,
            "alpha": alpha,
            "GR_raw_abs_interp": raw_abs_interp,
            "GR_raw_interval_dist": raw_interval_dist,
            "GR_z_h": hz,
            "GR_z_t_left": z0,
            "GR_z_t_right": z1,
            "GR_z_t_interp": z_interp,
            "GR_z_abs_interp": z_abs_interp,
            "GR_z_interval_dist": z_interval_dist,
        }
    )

    def stats_for(mask: np.ndarray, prefix: str) -> dict[str, float | int]:
        if int(mask.sum()) == 0:
            return {
                f"{prefix}_n": 0,
                f"{prefix}_raw_interp_mae": float("nan"),
                f"{prefix}_z_interp_mae": float("nan"),
                f"{prefix}_raw_interval_hit_frac": float("nan"),
                f"{prefix}_z_interval_hit_frac": float("nan"),
            }
        return {
            f"{prefix}_n": int(mask.sum()),
            f"{prefix}_raw_interp_mae": float(np.mean(raw_abs_interp[mask])),
            f"{prefix}_raw_interp_median": float(np.median(raw_abs_interp[mask])),
            f"{prefix}_raw_interp_p90": float(np.percentile(raw_abs_interp[mask], 90)),
            f"{prefix}_z_interp_mae": float(np.mean(z_abs_interp[mask])),
            f"{prefix}_z_interp_median": float(np.median(z_abs_interp[mask])),
            f"{prefix}_z_interp_p90": float(np.percentile(z_abs_interp[mask], 90)),
            f"{prefix}_raw_interval_hit_frac": float(np.mean(raw_interval_dist[mask] <= 1e-6)),
            f"{prefix}_raw_interval_dist_mae": float(np.mean(raw_interval_dist[mask])),
            f"{prefix}_z_interval_hit_frac": float(np.mean(z_interval_dist[mask] <= 1e-6)),
            f"{prefix}_z_interval_dist_mae": float(np.mean(z_interval_dist[mask])),
        }

    eval_inside = h_eval_mask[inside].astype(bool)
    visible_inside = np.isfinite(h_tvt_input[inside])
    summary: dict[str, Any] = {
        "well": well,
        "valid": True,
        "n_h_valid": int(valid_h.sum()),
        "n_inside_typewell": int(inside.sum()),
        "n_outside_typewell": int(valid_h.sum() - inside.sum()),
        "inside_frac": float(inside.sum() / max(int(valid_h.sum()), 1)),
        "typewell_tvt_min": float(t_tvt[0]),
        "typewell_tvt_max": float(t_tvt[-1]),
    }
    summary.update(stats_for(np.ones(int(inside.sum()), dtype=bool), "all"))
    summary.update(stats_for(eval_inside, "eval"))
    summary.update(stats_for(visible_inside, "visible"))
    return summary, point_rows


def summarize_global(per_well: pd.DataFrame) -> dict[str, Any]:
    valid = per_well[per_well["valid"].astype(bool)].copy()
    out: dict[str, Any] = {
        "n_wells": int(len(per_well)),
        "n_valid_wells": int(len(valid)),
        "total_h_valid": int(valid["n_h_valid"].sum()),
        "total_inside_typewell": int(valid["n_inside_typewell"].sum()),
        "total_outside_typewell": int(valid["n_outside_typewell"].sum()),
        "global_inside_frac": float(valid["n_inside_typewell"].sum() / max(int(valid["n_h_valid"].sum()), 1)),
    }
    for prefix in ["all", "eval", "visible"]:
        n_col = f"{prefix}_n"
        total = float(valid[n_col].sum())
        out[f"{prefix}_total_n"] = int(total)
        for col in [
            "raw_interp_mae",
            "raw_interp_median",
            "raw_interp_p90",
            "z_interp_mae",
            "z_interp_median",
            "z_interp_p90",
            "raw_interval_hit_frac",
            "raw_interval_dist_mae",
            "z_interval_hit_frac",
            "z_interval_dist_mae",
        ]:
            full = f"{prefix}_{col}"
            vals = valid[full].to_numpy(dtype=float)
            weights = valid[n_col].to_numpy(dtype=float)
            m = np.isfinite(vals) & np.isfinite(weights) & (weights > 0)
            if not np.any(m):
                out[f"{prefix}_{col}_weighted_mean"] = float("nan")
                out[f"{prefix}_{col}_median_well"] = float("nan")
            else:
                out[f"{prefix}_{col}_weighted_mean"] = float(np.average(vals[m], weights=weights[m]))
                out[f"{prefix}_{col}_median_well"] = float(np.median(vals[m]))
    return out


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: int(cfg.max_wells)]
    summaries: list[dict[str, Any]] = []
    point_parts: list[pd.DataFrame] = []
    for i, path in enumerate(paths, start=1):
        summary, points = analyze_well(path, cfg)
        summaries.append(summary)
        if not points.empty:
            point_parts.append(points)
        if i % 100 == 0 or i == len(paths):
            print(f"[gr-proj] {i}/{len(paths)}", flush=True)

    per_well = pd.DataFrame(summaries)
    per_well.to_csv(out_dir / "per_well_gr_projection_resemblance.csv", index=False)
    if point_parts:
        # Full point-level output is large; keep it compressed and dependency-free.
        points = pd.concat(point_parts, ignore_index=True)
        points.to_csv(out_dir / "point_level_gr_projection_resemblance.csv.gz", index=False, compression="gzip")
    summary = summarize_global(per_well)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap


def main() -> None:
    run(CFG(**vars(build_argparser().parse_args())))


if __name__ == "__main__":
    main()
