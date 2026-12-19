#!/usr/bin/env python3
"""Build triangular surface meshes from ROGII horizon columns.

The mesh is a 2D Delaunay triangulation in map view (X/Y), with each horizon
column used as Z.  Outputs are intended for diagnostics, structural priors, and
visual inspection rather than final reservoir modeling.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay


SURFACES = ("ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA")
DERIVED_SURFACES = ("TVT", "TVT_INPUT", "TVT_PLUS_Z", "TVT_INPUT_PLUS_Z", "DTVT_DMD")


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/surface_meshes_codex"
    surfaces: str = ",".join(SURFACES)
    row_stride: int = 32
    max_points: int = 80000
    xy_round_ft: float = 1.0
    seed: int = 0
    write_obj: bool = True
    plot: bool = True


def parse_surfaces(text: str) -> list[str]:
    vals = [s.strip() for s in str(text).split(",") if s.strip()]
    return vals or list(SURFACES)


def slope_source_column(surface: str) -> str | None:
    """Return source column for derived names like DANCC_DMD."""
    if not (surface.startswith("D") and surface.endswith("_DMD")):
        return None
    src = surface[1:-4]
    return src if src in SURFACES else None


def compute_slope_by_md(h: pd.DataFrame, value_col: str) -> np.ndarray:
    h_sorted = h.sort_values("MD").reset_index()
    md = h_sorted["MD"].to_numpy(float)
    val = h_sorted[value_col].to_numpy(float)
    slope_sorted = np.full(len(h_sorted), np.nan, dtype=float)
    finite_slope = np.isfinite(md) & np.isfinite(val)
    if finite_slope.sum() >= 3:
        good_idx = np.flatnonzero(finite_slope)
        md_good = md[good_idx]
        val_good = val[good_idx]
        keep = np.r_[True, np.diff(md_good) > 1e-9]
        good_idx = good_idx[keep]
        md_good = md_good[keep]
        val_good = val_good[keep]
        if len(md_good) >= 3:
            slope_sorted[good_idx] = np.gradient(val_good, md_good)
    slope = np.full(len(h), np.nan, dtype=float)
    slope[h_sorted["index"].to_numpy(int)] = slope_sorted
    return slope


def load_points(cfg: Config, surfaces: list[str]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    base_cols = {"X", "Y"}
    for s in surfaces:
        slope_src = slope_source_column(s)
        if s == "TVT":
            base_cols.add("TVT")
        elif s == "TVT_INPUT":
            base_cols.add("TVT_input")
        elif s == "TVT_PLUS_Z":
            base_cols.update(["TVT", "Z"])
        elif s == "TVT_INPUT_PLUS_Z":
            base_cols.update(["TVT_input", "Z"])
        elif s == "DTVT_DMD":
            base_cols.update(["MD", "TVT"])
        elif slope_src:
            base_cols.update(["MD", slope_src])
        else:
            base_cols.add(s)
    cols = sorted(base_cols)
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    for i, path in enumerate(paths, 1):
        try:
            h = pd.read_csv(path, usecols=lambda c: c in cols)
        except Exception:
            continue
        if not {"X", "Y"}.issubset(h.columns):
            continue
        missing = [s for s in surfaces if s not in DERIVED_SURFACES and not slope_source_column(s) and s not in h.columns]
        if missing:
            continue
        if "TVT" in surfaces:
            if "TVT" not in h.columns:
                continue
        if "TVT_INPUT" in surfaces:
            if "TVT_input" not in h.columns:
                continue
            h["TVT_INPUT"] = h["TVT_input"].to_numpy(float)
        if "TVT_PLUS_Z" in surfaces:
            if not {"TVT", "Z"}.issubset(h.columns):
                continue
            h["TVT_PLUS_Z"] = h["TVT"].to_numpy(float) + h["Z"].to_numpy(float)
        if "TVT_INPUT_PLUS_Z" in surfaces:
            if not {"TVT_input", "Z"}.issubset(h.columns):
                continue
            h["TVT_INPUT_PLUS_Z"] = h["TVT_input"].to_numpy(float) + h["Z"].to_numpy(float)
        if "DTVT_DMD" in surfaces:
            if not {"MD", "TVT"}.issubset(h.columns):
                continue
            h["DTVT_DMD"] = compute_slope_by_md(h, "TVT")
        for s in surfaces:
            slope_src = slope_source_column(s)
            if not slope_src:
                continue
            if not {"MD", slope_src}.issubset(h.columns):
                continue
            h[s] = compute_slope_by_md(h, slope_src)
        h = h.iloc[:: max(1, int(cfg.row_stride))].copy()
        h["well"] = path.name.split("__", 1)[0]
        rows.append(h[["well", "X", "Y", *surfaces]])
        if i % 200 == 0:
            print(f"[mesh] loaded {i}/{len(paths)} files rows={sum(len(r) for r in rows)}", flush=True)
    if not rows:
        raise RuntimeError("no usable surface rows found")
    df = pd.concat(rows, ignore_index=True)
    finite = np.isfinite(df["X"].to_numpy(float)) & np.isfinite(df["Y"].to_numpy(float))
    for s in surfaces:
        finite &= np.isfinite(df[s].to_numpy(float))
    df = df.loc[finite].reset_index(drop=True)
    if cfg.max_points and len(df) > int(cfg.max_points):
        df = df.sample(n=int(cfg.max_points), random_state=int(cfg.seed)).sort_index().reset_index(drop=True)
    return df


def dedupe_xy(df: pd.DataFrame, surfaces: list[str], xy_round_ft: float) -> pd.DataFrame:
    q = max(float(xy_round_ft), 1e-9)
    d = df.copy()
    d["xq"] = np.round(d["X"].to_numpy(float) / q) * q
    d["yq"] = np.round(d["Y"].to_numpy(float) / q) * q
    agg = {"X": "mean", "Y": "mean", "well": "nunique"}
    for s in surfaces:
        agg[s] = "mean"
    out = d.groupby(["xq", "yq"], as_index=False).agg(agg)
    out = out.rename(columns={"well": "n_wells_at_xy"})
    return out


def triangle_metrics(xy: np.ndarray, faces: np.ndarray) -> dict[str, float]:
    tri = xy[faces]
    edges = np.stack(
        [
            np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
            np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
            np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
        ],
        axis=1,
    )
    area = 0.5 * np.abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
    maxe = edges.max(axis=1)
    mine = np.maximum(edges.min(axis=1), 1e-9)
    aspect = maxe / mine
    return {
        "n_faces": int(len(faces)),
        "area_median": float(np.median(area)),
        "area_p95": float(np.percentile(area, 95)),
        "max_edge_median": float(np.median(maxe)),
        "max_edge_p95": float(np.percentile(maxe, 95)),
        "aspect_median": float(np.median(aspect)),
        "aspect_p95": float(np.percentile(aspect, 95)),
    }


def write_obj(path: Path, x: np.ndarray, y: np.ndarray, z: np.ndarray, faces: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as f:
        f.write(f"# surface mesh: {path.stem}\n")
        for xi, yi, zi in zip(x, y, z):
            f.write(f"v {xi:.6f} {yi:.6f} {zi:.6f}\n")
        for a, b, c in faces:
            f.write(f"f {int(a) + 1} {int(b) + 1} {int(c) + 1}\n")


def plot_surface(path: Path, x: np.ndarray, y: np.ndarray, z: np.ndarray, faces: np.ndarray, title: str) -> None:
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(x, y, z, triangles=faces, cmap="viridis", linewidth=0.05, antialiased=True, alpha=0.95)
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("surface Z")
    ax.view_init(elev=32, azim=-130)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    surfaces = parse_surfaces(cfg.surfaces)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    raw = load_points(cfg, surfaces)
    pts = dedupe_xy(raw, surfaces, cfg.xy_round_ft)
    xy = pts[["X", "Y"]].to_numpy(float)
    if len(xy) < 4:
        raise RuntimeError("not enough unique XY points to mesh")
    center = xy.mean(axis=0)
    scale = np.maximum(xy.std(axis=0), 1e-9)
    tri = Delaunay((xy - center) / scale)
    faces = tri.simplices.astype(np.int32)
    metrics = {
        "n_raw_rows": int(len(raw)),
        "n_vertices": int(len(pts)),
        "surfaces": surfaces,
        **triangle_metrics(xy, faces),
    }
    for s in surfaces:
        z = pts[s].to_numpy(float)
        np.savez_compressed(
            out_dir / f"{s}_mesh.npz",
            x=pts["X"].to_numpy(np.float32),
            y=pts["Y"].to_numpy(np.float32),
            z=z.astype(np.float32),
            faces=faces,
            n_wells_at_xy=pts["n_wells_at_xy"].to_numpy(np.int16),
        )
        if cfg.write_obj:
            write_obj(out_dir / f"{s}_mesh.obj", pts["X"].to_numpy(float), pts["Y"].to_numpy(float), z, faces)
        if cfg.plot:
            plot_surface(out_dir / f"{s}_mesh_preview.png", pts["X"].to_numpy(float), pts["Y"].to_numpy(float), z, faces, s)
        metrics[f"{s}_z_min"] = float(np.nanmin(z))
        metrics[f"{s}_z_max"] = float(np.nanmax(z))
        metrics[f"{s}_z_std"] = float(np.nanstd(z))
    pd.DataFrame([metrics]).to_csv(out_dir / "mesh_summary.csv", index=False)
    (out_dir / "mesh_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"[mesh] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--surfaces", default=Config.surfaces, help=f"Comma-separated columns or derived names: {', '.join(DERIVED_SURFACES)}")
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--max-points", type=int, default=Config.max_points)
    p.add_argument("--xy-round-ft", type=float, default=Config.xy_round_ft)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--no-obj", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()
    run(
        Config(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            surfaces=args.surfaces,
            row_stride=args.row_stride,
            max_points=args.max_points,
            xy_round_ft=args.xy_round_ft,
            seed=args.seed,
            write_obj=not args.no_obj,
            plot=not args.no_plot,
        )
    )


if __name__ == "__main__":
    main()
