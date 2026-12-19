#!/usr/bin/env python3
"""Visualize TVT as local X/Y surfaces for representative well regimes."""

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
from scipy.spatial import Delaunay


REGIME_ALIASES = {
    "stable": "anchor_safe",
    "mixed": "dynamic_mixed",
    "oscillating": "oscillating",
}


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    metrics_csv: str = "outputs/anchor_residual_kriging_local24_full_codex/well_metrics.csv"
    out_dir: str = "outputs/tvt_surface_by_regime_codex"
    regimes: str = "stable,mixed,oscillating"
    wells_per_regime: int = 5
    row_stride: int = 8
    max_edge_pctl_clip: float = 92.0
    seed: int = 0


def rmse_col_for_sort(regime: str) -> str:
    if regime == "anchor_safe":
        return "rmse_hold"
    if regime == "dynamic_mixed":
        return "delta_range"
    if regime == "oscillating":
        return "delta_range"
    return "n_eval"


def select_wells(metrics: pd.DataFrame, regime: str, n: int) -> list[str]:
    g = metrics[metrics["regime"].eq(regime)].copy()
    if g.empty:
        return []
    if regime == "anchor_safe":
        g = g.sort_values(["rmse_hold", "n_eval"], ascending=[True, False])
    else:
        col = rmse_col_for_sort(regime)
        g = g.sort_values([col, "n_eval"], ascending=[False, False])
    return g["well"].head(int(n)).astype(str).tolist()


def load_selected(data_dir: Path, wells: list[str], stride: int) -> pd.DataFrame:
    rows = []
    for w in wells:
        path = data_dir / f"{w}__horizontal_well.csv"
        if not path.exists():
            continue
        h = pd.read_csv(path, usecols=lambda c: c in {"MD", "X", "Y", "Z", "TVT", "TVT_input", "GR"})
        needed = {"MD", "X", "Y", "TVT"}
        if not needed.issubset(h.columns):
            continue
        h = h.sort_values("MD").iloc[:: max(1, int(stride))].copy()
        h["well"] = w
        rows.append(h)
    if not rows:
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    ok = np.isfinite(df["X"]) & np.isfinite(df["Y"]) & np.isfinite(df["TVT"])
    return df.loc[ok].reset_index(drop=True)


def filter_faces_by_edge(xy: np.ndarray, faces: np.ndarray, pctl: float) -> np.ndarray:
    tri = xy[faces]
    edges = np.stack(
        [
            np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
            np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
            np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
        ],
        axis=1,
    )
    max_edge = edges.max(axis=1)
    lim = np.percentile(max_edge, float(pctl))
    return faces[max_edge <= lim]


def plot_regime_surface(df: pd.DataFrame, regime_label: str, out_dir: Path, edge_pctl: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = sorted(df["well"].unique())
    x = df["X"].to_numpy(float)
    y = df["Y"].to_numpy(float)
    z = df["TVT"].to_numpy(float)
    xy = np.c_[x, y]
    center = xy.mean(axis=0)
    scale = np.maximum(xy.std(axis=0), 1e-9)
    tri = Delaunay((xy - center) / scale)
    faces = filter_faces_by_edge(xy, tri.simplices.astype(np.int32), edge_pctl)

    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_trisurf(x, y, z, triangles=faces, cmap="viridis", linewidth=0.05, alpha=0.82, antialiased=True)
    for w, g in df.groupby("well"):
        ax.plot(g["X"], g["Y"], g["TVT"], linewidth=1.8, label=w)
    ax.set_title(f"TVT surface proxy - {regime_label} ({len(wells)} wells)")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("TVT")
    ax.view_init(elev=32, azim=-135)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"{regime_label}_tvt_surface_3d.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 9))
    tpc = ax.tripcolor(x, y, faces, z, shading="flat", cmap="viridis")
    for w, g in df.groupby("well"):
        ax.plot(g["X"], g["Y"], linewidth=1.4, label=w)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"TVT top view - {regime_label}")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.colorbar(tpc, ax=ax, label="TVT")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / f"{regime_label}_tvt_surface_topview.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(len(wells), 1, figsize=(12, max(3, 2.3 * len(wells))), sharex=False)
    if len(wells) == 1:
        axes = [axes]
    for ax, w in zip(axes, wells):
        g = df[df["well"].eq(w)].sort_values("MD")
        ax.plot(g["MD"], g["TVT"], color="#1f77b4", linewidth=1.6)
        if "TVT_input" in g.columns:
            vis = np.isfinite(g["TVT_input"].to_numpy(float))
            ax.scatter(g.loc[vis, "MD"], g.loc[vis, "TVT_input"], s=8, color="#d62728", label="TVT_input")
        ax.set_ylabel(w)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("MD")
    fig.suptitle(f"MD -> TVT profiles - {regime_label}", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / f"{regime_label}_md_tvt_profiles.png", dpi=170)
    plt.close(fig)

    return {
        "regime": regime_label,
        "wells": wells,
        "n_points": int(len(df)),
        "n_faces_raw": int(len(tri.simplices)),
        "n_faces_kept": int(len(faces)),
        "tvt_min": float(np.nanmin(z)),
        "tvt_max": float(np.nanmax(z)),
        "tvt_std": float(np.nanstd(z)),
    }


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    metrics = pd.read_csv(cfg.metrics_csv)
    data_dir = Path(cfg.data_dir)
    requested = [r.strip() for r in cfg.regimes.split(",") if r.strip()]
    summary = []
    selected_rows = []
    for label in requested:
        regime = REGIME_ALIASES.get(label, label)
        wells = select_wells(metrics, regime, cfg.wells_per_regime)
        selected_rows.extend({"label": label, "regime": regime, "well": w} for w in wells)
        df = load_selected(data_dir, wells, cfg.row_stride)
        if df.empty or len(df) < 4:
            continue
        summary.append(plot_regime_surface(df, label, out_dir, cfg.max_edge_pctl_clip))
    pd.DataFrame(selected_rows).to_csv(out_dir / "selected_wells.csv", index=False)
    pd.DataFrame(summary).to_csv(out_dir / "surface_summary.csv", index=False)
    (out_dir / "surface_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = ["# TVT Surface By Regime", ""]
    for row in summary:
        lines.append(f"- {row['regime']}: wells={', '.join(row['wells'])}; points={row['n_points']}; faces={row['n_faces_kept']}/{row['n_faces_raw']}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[tvt-surface-regime] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--metrics-csv", default=Config.metrics_csv)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--regimes", default=Config.regimes)
    p.add_argument("--wells-per-regime", type=int, default=Config.wells_per_regime)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--max-edge-pctl-clip", type=float, default=Config.max_edge_pctl_clip)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
