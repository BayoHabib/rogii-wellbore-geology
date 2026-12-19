#!/usr/bin/env python3
"""Evaluate whether a typewell behaves like a finely graduated GR ruler."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SURFACES = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * mad if mad > 1e-8 else np.nanstd(x)
    scale = scale if np.isfinite(scale) and scale > 1e-8 else 1.0
    return np.nan_to_num((x - med) / scale, nan=0.0)


def moving(x: np.ndarray, width: int) -> np.ndarray:
    width = int(width) | 1
    p = width // 2
    return np.convolve(np.pad(x, (p, p), mode="edge"), np.ones(width) / width, mode="valid")


def local_descriptor(gr: np.ndarray, tvt: np.ndarray, radius: int) -> np.ndarray:
    z = robust_z(gr)
    filled = np.interp(np.arange(len(z)), np.flatnonzero(np.isfinite(z)), z[np.isfinite(z)])
    gradient = np.gradient(filled, tvt)
    short = moving(filled, 9)
    medium = moving(filled, 33)
    desc = []
    for i in range(radius, len(z) - radius):
        sl = slice(i - radius, i + radius + 1)
        core = filled[sl]
        desc.append(np.r_[
            (core - core.mean()) / max(core.std(), 0.1),
            gradient[sl] / max(np.std(gradient), 0.1),
            short[i] - medium[i],
        ])
    return np.asarray(desc, float)


def transition_metrics(t: pd.DataFrame, z: np.ndarray) -> dict:
    tvt = t.TVT.to_numpy(float)
    geo = t.Geology.fillna("").astype(str).str.strip().to_numpy()
    valid = np.isfinite(tvt) & np.isfinite(z) & (geo != "")
    tvt, z, geo = tvt[valid], z[valid], geo[valid]
    order = np.argsort(tvt)
    tvt, z, geo = tvt[order], z[order], geo[order]
    transitions = np.flatnonzero(geo[1:] != geo[:-1])
    if not len(transitions):
        return {"boundary_count": 0}
    jumps = z[transitions + 1] - z[transitions]
    near = np.zeros(len(z), bool)
    for i in transitions:
        near[max(0, i - 10):min(len(z), i + 12)] = True
    interior = ~near
    return {
        "boundary_count": int(len(transitions)),
        "boundary_abs_jump_median": float(np.median(np.abs(jumps))),
        "boundary_abs_jump_p90": float(np.percentile(np.abs(jumps), 90)),
        "boundary_gr_gradient_mean": float(np.mean(np.abs(np.gradient(z, tvt))[near])),
        "interior_gr_gradient_mean": float(np.mean(np.abs(np.gradient(z, tvt))[interior])),
        "boundary_to_interior_gradient_ratio": float(np.mean(np.abs(np.gradient(z, tvt))[near]) / max(np.mean(np.abs(np.gradient(z, tvt))[interior]), 1e-8)),
    }


def ambiguity_metrics(t: pd.DataFrame, radius: int, stride: int, exclusion_ft: float) -> dict:
    tvt = t.TVT.to_numpy(float)
    gr = t.GR.to_numpy(float)
    valid = np.isfinite(tvt) & np.isfinite(gr)
    tvt, gr = tvt[valid], gr[valid]
    order = np.argsort(tvt)
    tvt, gr = tvt[order], gr[order]
    d = local_descriptor(gr, tvt, radius)
    centers = np.arange(radius, len(tvt) - radius, max(int(stride), 1))
    centers = centers[:len(d)]
    if len(centers) < 4:
        return {"ruler_queries": int(len(centers))}
    sample = d[::max(int(stride), 1)]
    q = sample
    qcenters = centers[:len(q)]
    candidate_tvt = tvt[radius:len(tvt)-radius: max(int(stride), 1)]
    candidate_tvt = candidate_tvt[:len(sample)]
    dist = np.sqrt(((q[:, None, :] - sample[None, :, :]) ** 2).mean(axis=2))
    tvt_dist = np.abs(tvt[qcenters, None] - candidate_tvt[None, :])
    dist[tvt_dist <= exclusion_ft] = np.inf
    nearest = np.argmin(dist, axis=1)
    separation = np.abs(tvt[qcenters] - candidate_tvt[nearest])
    return {
        "ruler_queries": int(len(q)),
        "nearest_nonlocal_separation_median_ft": float(np.median(separation)),
        "nearest_nonlocal_separation_p25_ft": float(np.percentile(separation, 25)),
        "ambiguous_within_100ft_fraction": float(np.mean(separation <= 100.0)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--out-dir", default="outputs/typewell_ruler_evaluation_v1")
    p.add_argument("--radius", type=int, default=20)
    p.add_argument("--stride", type=int, default=40)
    p.add_argument("--exclusion-ft", type=float, default=40.0)
    p.add_argument("--ambiguity-wells", type=int, default=120)
    args = p.parse_args()
    root = Path(args.data_dir) / "train"
    rows = []
    for well_index, hp in enumerate(sorted(root.glob("*__horizontal_well.csv"))):
        tp = hp.with_name(hp.name.replace("__horizontal_well.csv", "__typewell.csv"))
        if not tp.exists():
            continue
        t = pd.read_csv(tp)
        tvt, gr = t.TVT.to_numpy(float), t.GR.to_numpy(float)
        z = robust_z(gr)
        row = {"well": hp.name.split("__")[0], "typewell_tvt_min": float(np.nanmin(tvt)), "typewell_tvt_max": float(np.nanmax(tvt)), "typewell_tvt_width": float(np.nanmax(tvt) - np.nanmin(tvt))}
        row.update(transition_metrics(t, z))
        if well_index < args.ambiguity_wells:
            row.update(ambiguity_metrics(t, args.radius, args.stride, args.exclusion_ft))
        rows.append(row)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(out / "typewell_ruler_metrics.csv", index=False)
    numeric = df.select_dtypes(include=np.number)
    summary = numeric.quantile([0.25, 0.5, 0.75]).T
    lines = ["# Typewell ruler evaluation", "", f"Typewells evaluated: {len(df)}", "", "The typewell is evaluated as an ordered TVT ruler with local GR graduations.", "", "## Median metrics", ""]
    for key, value in summary[0.5].items():
        lines.append(f"- `{key}`: {value:.4f}")
    lines += ["", "A small nearest non-local separation means repeated GR graduations and higher ambiguity. Boundary gradient ratio above 1 means that the frontier is sharper than the interior."]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
