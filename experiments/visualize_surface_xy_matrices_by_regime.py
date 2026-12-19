#!/usr/bin/env python3
"""Visualize geological surfaces as regular S(x,y) matrices for selected wells.

Each surface is interpolated independently from the selected wells only.  This
avoids mixing different surface columns or pulling unrelated neighboring wells
into the visual support.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import Delaunay


SURFACES = ("ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA")


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    selected_wells_csv: str = "outputs/tvt_surface_by_regime_codex/selected_wells.csv"
    out_dir: str = "outputs/surface_xy_matrices_by_regime_codex"
    surfaces: str = ",".join(SURFACES)
    row_stride: int = 16
    grid_size: int = 260
    bbox_pad_frac: float = 0.18
    max_points: int = 90000
    selected_only: bool = True
    seed: int = 0


def parse_surfaces(text: str) -> list[str]:
    out = [x.strip() for x in str(text).split(",") if x.strip()]
    return out or list(SURFACES)


def load_selected_wells(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"selected wells file not found: {path}")
    df = pd.read_csv(path)
    if not {"label", "well"}.issubset(df.columns):
        raise ValueError(f"{path} must contain label,well columns")
    return df


def load_well_paths(data_dir: Path, wells: list[str]) -> pd.DataFrame:
    rows = []
    for w in wells:
        p = data_dir / f"{w}__horizontal_well.csv"
        if not p.exists():
            continue
        h = pd.read_csv(p, usecols=lambda c: c in {"MD", "X", "Y"}).sort_values("MD")
        h["well"] = w
        rows.append(h)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def bbox_with_padding(paths: pd.DataFrame, pad_frac: float) -> tuple[float, float, float, float]:
    x0, x1 = float(paths["X"].min()), float(paths["X"].max())
    y0, y1 = float(paths["Y"].min()), float(paths["Y"].max())
    dx = max(x1 - x0, 1.0)
    dy = max(y1 - y0, 1.0)
    return x0 - pad_frac * dx, x1 + pad_frac * dx, y0 - pad_frac * dy, y1 + pad_frac * dy


def collect_surface_points(
    data_dir: Path,
    wells: list[str],
    surface: str,
    bbox: tuple[float, float, float, float],
    cfg: Config,
) -> pd.DataFrame:
    x0, x1, y0, y1 = bbox
    rows = []
    usecols = ["X", "Y", surface]
    paths = [data_dir / f"{w}__horizontal_well.csv" for w in wells] if cfg.selected_only else sorted(data_dir.glob("*__horizontal_well.csv"))
    for i, p in enumerate(paths, 1):
        if not p.exists():
            continue
        try:
            h = pd.read_csv(p, usecols=lambda c: c in usecols)
        except Exception:
            continue
        if not {"X", "Y", surface}.issubset(h.columns):
            continue
        h = h.iloc[:: max(1, int(cfg.row_stride))].copy()
        m = h["X"].between(x0, x1) & h["Y"].between(y0, y1)
        if not m.any():
            continue
        h = h.loc[m, usecols]
        ok = np.isfinite(h["X"]) & np.isfinite(h["Y"]) & np.isfinite(h[surface])
        rows.append(h.loc[ok])
        if i % 250 == 0:
            print(f"[surface-matrix] scanned {i} files rows={sum(len(r) for r in rows)}", flush=True)
    if not rows:
        return pd.DataFrame()
    pts = pd.concat(rows, ignore_index=True)
    if cfg.max_points and len(pts) > int(cfg.max_points):
        pts = pts.sample(n=int(cfg.max_points), random_state=int(cfg.seed)).sort_index().reset_index(drop=True)
    return pts


def interpolate_grid(pts: pd.DataFrame, surface: str, bbox: tuple[float, float, float, float], grid_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x0, x1, y0, y1 = bbox
    gx = np.linspace(x0, x1, int(grid_size))
    gy = np.linspace(y0, y1, int(grid_size))
    xx, yy = np.meshgrid(gx, gy)
    xy = pts[["X", "Y"]].to_numpy(float)
    val = pts[surface].to_numpy(float)
    center = xy.mean(axis=0)
    scale = np.maximum(xy.std(axis=0), 1e-9)
    xy_s = (xy - center) / scale
    q = (np.c_[xx.ravel(), yy.ravel()] - center) / scale
    tri = Delaunay(xy_s)
    lin = LinearNDInterpolator(tri, val, fill_value=np.nan)
    nn = NearestNDInterpolator(xy_s, val)
    zz = np.asarray(lin(q), dtype=float)
    miss = ~np.isfinite(zz)
    if miss.any():
        zz[miss] = np.asarray(nn(q[miss]), dtype=float)
    return xx, yy, zz.reshape(xx.shape)


def plot_surface_matrix(
    label: str,
    surface: str,
    xx: np.ndarray,
    yy: np.ndarray,
    zz: np.ndarray,
    paths: pd.DataFrame,
    out_dir: Path,
) -> dict:
    fig, ax = plt.subplots(figsize=(10, 9))
    vmin, vmax = np.nanpercentile(zz, [2, 98])
    im = ax.imshow(
        zz,
        origin="lower",
        extent=[float(xx.min()), float(xx.max()), float(yy.min()), float(yy.max())],
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )
    levels = np.linspace(vmin, vmax, 12)
    cs = ax.contour(xx, yy, zz, levels=levels, colors="black", linewidths=0.35, alpha=0.45)
    ax.clabel(cs, inline=True, fontsize=6, fmt="%.0f")
    for w, g in paths.groupby("well"):
        g = g.sort_values("MD")
        ax.plot(g["X"], g["Y"], linewidth=1.5, label=w)
        ax.scatter(g["X"].iloc[0], g["Y"].iloc[0], s=18, marker="o")
        ax.scatter(g["X"].iloc[-1], g["Y"].iloc[-1], s=24, marker="x")
    ax.set_title(f"{surface}(x,y) matrix - {label}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend(loc="best", fontsize=7)
    fig.colorbar(im, ax=ax, label=surface)
    fig.tight_layout()
    path = out_dir / f"{label}_{surface}_xy_matrix.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return {
        "label": label,
        "surface": surface,
        "path": str(path),
        "grid_min": float(np.nanmin(zz)),
        "grid_max": float(np.nanmax(zz)),
        "grid_p02": float(vmin),
        "grid_p98": float(vmax),
    }


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    data_dir = Path(cfg.data_dir)
    selected = load_selected_wells(Path(cfg.selected_wells_csv))
    surfaces = parse_surfaces(cfg.surfaces)
    rows = []
    selected.to_csv(out_dir / "selected_wells.csv", index=False)
    for label, sg in selected.groupby("label", sort=False):
        wells = sg["well"].astype(str).tolist()
        paths = load_well_paths(data_dir, wells)
        if paths.empty:
            continue
        bbox = bbox_with_padding(paths, cfg.bbox_pad_frac)
        for s in surfaces:
            pts = collect_surface_points(data_dir, wells, s, bbox, cfg)
            if pts.empty or len(pts) < 4:
                continue
            xx, yy, zz = interpolate_grid(pts, s, bbox, cfg.grid_size)
            row = plot_surface_matrix(label, s, xx, yy, zz, paths, out_dir)
            row.update({"n_points": int(len(pts)), "wells": ",".join(wells)})
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "surface_matrix_summary.csv", index=False)
    (out_dir / "surface_matrix_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    lines = ["# Surface S(x,y) Matrices By Regime", ""]
    for label, g in summary.groupby("label", sort=False):
        lines.append(f"- {label}: {len(g)} matrices, surfaces={', '.join(g['surface'].astype(str))}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[surface-matrix] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--selected-wells-csv", default=Config.selected_wells_csv)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--surfaces", default=Config.surfaces)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--grid-size", type=int, default=Config.grid_size)
    p.add_argument("--bbox-pad-frac", type=float, default=Config.bbox_pad_frac)
    p.add_argument("--max-points", type=int, default=Config.max_points)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--include-neighbor-wells", action="store_true", help="Use all wells inside the bbox instead of selected wells only.")
    args = p.parse_args()
    cfg = Config(**{k: v for k, v in vars(args).items() if k != "include_neighbor_wells"})
    cfg.selected_only = not args.include_neighbor_wells
    run(cfg)


if __name__ == "__main__":
    main()
