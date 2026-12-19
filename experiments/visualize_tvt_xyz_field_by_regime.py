#!/usr/bin/env python3
"""Visualize TVT as a scalar field over physical X/Y/Z well coordinates."""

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
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection


REGIME_ALIASES = {
    "stable": "anchor_safe",
    "mixed": "dynamic_mixed",
    "oscillating": "oscillating",
}


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    metrics_csv: str = "outputs/anchor_residual_kriging_local24_full_codex/well_metrics.csv"
    selected_wells_csv: str = "outputs/tvt_surface_by_regime_codex/selected_wells.csv"
    out_dir: str = "outputs/tvt_xyz_field_by_regime_codex"
    regimes: str = "stable,mixed,oscillating"
    wells_per_regime: int = 5
    row_stride: int = 4


def select_wells(metrics: pd.DataFrame, regime: str, n: int) -> list[str]:
    g = metrics[metrics["regime"].eq(regime)].copy()
    if g.empty:
        return []
    if regime == "anchor_safe":
        g = g.sort_values(["rmse_hold", "n_eval"], ascending=[True, False])
    else:
        g = g.sort_values(["delta_range", "n_eval"], ascending=[False, False])
    return g["well"].head(int(n)).astype(str).tolist()


def load_wells(data_dir: Path, wells: list[str], stride: int) -> pd.DataFrame:
    rows = []
    for w in wells:
        path = data_dir / f"{w}__horizontal_well.csv"
        if not path.exists():
            continue
        h = pd.read_csv(path, usecols=lambda c: c in {"MD", "X", "Y", "Z", "TVT", "TVT_input", "GR"})
        if not {"MD", "X", "Y", "Z", "TVT"}.issubset(h.columns):
            continue
        h = h.sort_values("MD").iloc[:: max(1, int(stride))].copy()
        h["well"] = w
        rows.append(h)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    ok = np.isfinite(df["X"]) & np.isfinite(df["Y"]) & np.isfinite(df["Z"]) & np.isfinite(df["TVT"])
    return df.loc[ok].reset_index(drop=True)


def add_colored_3d_line(ax, g: pd.DataFrame, norm, cmap) -> None:
    pts = g[["X", "Y", "Z"]].to_numpy(float)
    if len(pts) < 2:
        return
    seg = np.stack([pts[:-1], pts[1:]], axis=1)
    vals = 0.5 * (g["TVT"].to_numpy(float)[:-1] + g["TVT"].to_numpy(float)[1:])
    lc = Line3DCollection(seg, cmap=cmap, norm=norm, linewidth=2.0, alpha=0.95)
    lc.set_array(vals)
    ax.add_collection3d(lc)


def add_colored_2d_line(ax, g: pd.DataFrame, xcol: str, ycol: str, norm, cmap) -> None:
    pts = g[[xcol, ycol]].to_numpy(float)
    if len(pts) < 2:
        return
    seg = np.stack([pts[:-1], pts[1:]], axis=1)
    vals = 0.5 * (g["TVT"].to_numpy(float)[:-1] + g["TVT"].to_numpy(float)[1:])
    lc = LineCollection(seg, cmap=cmap, norm=norm, linewidth=1.8, alpha=0.95)
    lc.set_array(vals)
    ax.add_collection(lc)
    ax.autoscale()


def set_equalish_3d(ax, df: pd.DataFrame) -> None:
    xs = df["X"].to_numpy(float)
    ys = df["Y"].to_numpy(float)
    zs = df["Z"].to_numpy(float)
    ranges = np.array([xs.max() - xs.min(), ys.max() - ys.min(), zs.max() - zs.min()])
    radius = 0.5 * max(float(ranges.max()), 1.0)
    cx, cy, cz = float(xs.mean()), float(ys.mean()), float(zs.mean())
    ax.set_xlim(cx - radius, cx + radius)
    ax.set_ylim(cy - radius, cy + radius)
    ax.set_zlim(cz - radius, cz + radius)


def plot_xyz_field(df: pd.DataFrame, label: str, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("viridis")
    tvt = df["TVT"].to_numpy(float)
    vmin, vmax = np.nanpercentile(tvt, [1, 99])
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    fig = plt.figure(figsize=(13, 10))
    ax = fig.add_subplot(111, projection="3d")
    for w, g in df.groupby("well"):
        g = g.sort_values("MD")
        add_colored_3d_line(ax, g, norm, cmap)
        ax.text(float(g["X"].iloc[0]), float(g["Y"].iloc[0]), float(g["Z"].iloc[0]), w, fontsize=7)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.65, pad=0.08, label="TVT")
    ax.set_title(f"TVT(X,Y,Z) scalar field on well paths - {label}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=28, azim=-132)
    set_equalish_3d(ax, df)
    fig.tight_layout()
    fig.savefig(out_dir / f"{label}_tvt_xyz_3d_field.png", dpi=180)
    plt.close(fig)

    projections = [("X", "Y"), ("X", "Z"), ("Y", "Z")]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, (xcol, ycol) in zip(axes, projections):
        for _, g in df.groupby("well"):
            add_colored_2d_line(ax, g.sort_values("MD"), xcol, ycol, norm, cmap)
        ax.set_title(f"{xcol}/{ycol}")
        ax.set_xlabel(xcol)
        ax.set_ylabel(ycol)
        ax.grid(alpha=0.25)
        if xcol != "Z" and ycol != "Z":
            ax.set_aspect("equal", adjustable="box")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.85, label="TVT")
    fig.suptitle(f"TVT(X,Y,Z) projections - {label}")
    fig.savefig(out_dir / f"{label}_tvt_xyz_projections.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 7))
    for w, g in df.groupby("well"):
        g = g.sort_values("MD")
        sc = ax.scatter(g["Z"], g["TVT"], c=g["MD"], s=4, alpha=0.75, cmap="plasma", label=w)
    ax.set_title(f"TVT versus Z, colored by MD - {label}")
    ax.set_xlabel("Z")
    ax.set_ylabel("TVT")
    ax.grid(alpha=0.25)
    fig.colorbar(sc, ax=ax, label="MD")
    fig.tight_layout()
    fig.savefig(out_dir / f"{label}_tvt_vs_z_md_color.png", dpi=180)
    plt.close(fig)

    return {
        "regime": label,
        "wells": sorted(df["well"].unique()),
        "n_points": int(len(df)),
        "tvt_p01": float(vmin),
        "tvt_p99": float(vmax),
        "z_min": float(np.nanmin(df["Z"])),
        "z_max": float(np.nanmax(df["Z"])),
    }


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    data_dir = Path(cfg.data_dir)
    metrics = pd.read_csv(cfg.metrics_csv)
    selected_path = Path(cfg.selected_wells_csv)
    selected = pd.read_csv(selected_path) if selected_path.exists() else pd.DataFrame()

    summary = []
    selected_rows = []
    for label in [x.strip() for x in cfg.regimes.split(",") if x.strip()]:
        regime = REGIME_ALIASES.get(label, label)
        if not selected.empty and {"label", "well"}.issubset(selected.columns):
            wells = selected[selected["label"].eq(label)]["well"].astype(str).tolist()
        else:
            wells = select_wells(metrics, regime, cfg.wells_per_regime)
        if not wells:
            continue
        selected_rows.extend({"label": label, "regime": regime, "well": w} for w in wells)
        df = load_wells(data_dir, wells, cfg.row_stride)
        if not df.empty:
            summary.append(plot_xyz_field(df, label, out_dir))

    pd.DataFrame(selected_rows).to_csv(out_dir / "selected_wells.csv", index=False)
    pd.DataFrame(summary).to_csv(out_dir / "xyz_field_summary.csv", index=False)
    (out_dir / "xyz_field_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# TVT(X,Y,Z) Field By Regime", ""]
    for row in summary:
        lines.append(f"- {row['regime']}: wells={', '.join(row['wells'])}; points={row['n_points']}; TVT p01/p99={row['tvt_p01']:.2f}/{row['tvt_p99']:.2f}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[tvt-xyz-field] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--metrics-csv", default=Config.metrics_csv)
    p.add_argument("--selected-wells-csv", default=Config.selected_wells_csv)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--regimes", default=Config.regimes)
    p.add_argument("--wells-per-regime", type=int, default=Config.wells_per_regime)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
