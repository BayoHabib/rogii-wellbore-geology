#!/usr/bin/env python3
"""Leave-one-well-out local TIN for A = TVT + Z.

This is stricter than k-fold OOF at the well level: every target well is fully
excluded from its support.  To keep the run practical, each target uses a local
TIN built from nearby sampled points from other wells instead of rebuilding one
global Delaunay mesh 773 times.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.spatial import Delaunay, cKDTree


DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/tvt_plus_z_local_tin_loo_codex"
    row_stride: int = 16
    query_stride: int = 64
    nearest_per_query: int = 96
    max_nodes: int = 10000
    min_nodes: int = 64
    xy_round_ft: float = 1.0
    max_wells: int = 0
    seed: int = 0


def rmse(e: np.ndarray) -> float:
    e = np.asarray(e, dtype=float)
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e * e))) if len(e) else float("nan")


def load_well(path: Path) -> pd.DataFrame:
    return pd.read_csv(path).sort_values("MD").reset_index(drop=True)


def build_support(paths: list[Path], cfg: Config) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for i, p in enumerate(paths, 1):
        h = pd.read_csv(p, usecols=["X", "Y", "Z", "TVT"])
        h = h.iloc[:: max(1, int(cfg.row_stride))].copy()
        h["well"] = p.name.split("__", 1)[0]
        h["A"] = h["TVT"].to_numpy(float) + h["Z"].to_numpy(float)
        ok = np.isfinite(h["X"]) & np.isfinite(h["Y"]) & np.isfinite(h["A"])
        rows.append(h.loc[ok, ["well", "X", "Y", "A"]])
        if i % 200 == 0:
            print(f"[loo-tin] support load {i}/{len(paths)} rows={sum(len(r) for r in rows)}", flush=True)
    pts = pd.concat(rows, ignore_index=True)
    q = max(float(cfg.xy_round_ft), 1e-9)
    pts["xq"] = np.round(pts["X"].to_numpy(float) / q) * q
    pts["yq"] = np.round(pts["Y"].to_numpy(float) / q) * q
    # Preserve well identity for exclusion. If multiple wells share a rounded XY,
    # keep the mean A but mark a synthetic mixed id that will not match targets.
    g = pts.groupby(["xq", "yq"], as_index=False).agg({"X": "mean", "Y": "mean", "A": "mean", "well": lambda s: s.iloc[0] if s.nunique() == 1 else "__mixed__"})
    return g.reset_index(drop=True)


def local_node_indices(
    tree: cKDTree,
    support: pd.DataFrame,
    target_well: str,
    query_xy: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    query_xy = query_xy[np.all(np.isfinite(query_xy), axis=1)]
    if len(query_xy) == 0:
        return np.array([], dtype=int)
    query_xy = query_xy[:: max(1, int(cfg.query_stride))]
    if len(query_xy) == 0:
        return np.array([], dtype=int)
    k = min(max(1, int(cfg.nearest_per_query)), len(support))
    _, idx = tree.query(query_xy, k=k)
    idx = np.asarray(idx, dtype=int).reshape(-1)
    idx = np.unique(idx)
    not_target = support["well"].to_numpy(str)[idx] != str(target_well)
    idx = idx[not_target]
    if len(idx) > int(cfg.max_nodes):
        # Keep nodes closest to target centroid when the path is long.
        centroid = np.nanmedian(query_xy, axis=0)
        xy = support[["X", "Y"]].to_numpy(float)[idx]
        d = np.sum((xy - centroid) ** 2, axis=1)
        idx = idx[np.argsort(d)[: int(cfg.max_nodes)]]
    return idx


def predict_local_tin(support: pd.DataFrame, idx: np.ndarray, qxy: np.ndarray) -> np.ndarray:
    out = np.full(len(qxy), np.nan, dtype=float)
    if len(idx) < 4:
        return out
    pts = support.iloc[idx]
    xy = pts[["X", "Y"]].to_numpy(float)
    a = pts["A"].to_numpy(float)
    center = xy.mean(axis=0)
    scale = np.maximum(xy.std(axis=0), 1e-9)
    xy_s = (xy - center) / scale
    q_s = (qxy - center) / scale
    try:
        tri = Delaunay(xy_s)
        lin = LinearNDInterpolator(tri, a, fill_value=np.nan)
        out = np.asarray(lin(q_s), dtype=float)
    except Exception:
        out[:] = np.nan
    miss = ~np.isfinite(out)
    if miss.any():
        nn = NearestNDInterpolator(xy_s, a)
        out[miss] = np.asarray(nn(q_s[miss]), dtype=float)
    return out


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    if cfg.max_wells > 0:
        paths = paths[: int(cfg.max_wells)]
    support = build_support(paths, cfg)
    tree = cKDTree(support[["X", "Y"]].to_numpy(float))
    rows: list[dict] = []
    all_dist: list[np.ndarray] = []
    all_err_direct: list[np.ndarray] = []
    all_err_re: list[np.ndarray] = []
    for i, p in enumerate(paths, 1):
        well = p.name.split("__", 1)[0]
        h = load_well(p)
        required = {"MD", "X", "Y", "Z", "TVT", "TVT_input"}
        if not required.issubset(h.columns):
            continue
        x = h["X"].to_numpy(float)
        y = h["Y"].to_numpy(float)
        z = h["Z"].to_numpy(float)
        tvt = h["TVT"].to_numpy(float)
        tvt_input = h["TVT_input"].to_numpy(float)
        visible = np.isfinite(tvt_input)
        eval_mask = (~visible) & np.isfinite(tvt)
        if visible.sum() < 8 or eval_mask.sum() < 20:
            continue
        qxy = np.c_[x, y]
        idx = local_node_indices(tree, support, well, qxy[visible | eval_mask], cfg)
        if len(idx) < int(cfg.min_nodes):
            continue
        a_pred = predict_local_tin(support, idx, qxy)
        anchor_idx = int(np.flatnonzero(visible)[-1])
        direct = a_pred - z
        offset = float(np.nanmedian((tvt_input[visible] + z[visible]) - a_pred[visible]))
        reanchored = a_pred + offset - z
        err_d = direct[eval_mask] - tvt[eval_mask]
        err_r = reanchored[eval_mask] - tvt[eval_mask]
        dist = h["MD"].to_numpy(float)[eval_mask] - float(h["MD"].iloc[anchor_idx])
        rows.append(
            {
                "well": well,
                "n_eval": int(eval_mask.sum()),
                "n_nodes": int(len(idx)),
                "rmse_hold": rmse(float(tvt_input[anchor_idx]) - tvt[eval_mask]),
                "rmse_tin_a": rmse(err_d),
                "rmse_tin_a_reanchored": rmse(err_r),
                "mean_err_tin_a": float(np.nanmean(err_d)),
                "mean_err_tin_a_reanchored": float(np.nanmean(err_r)),
            }
        )
        all_dist.append(dist)
        all_err_direct.append(err_d)
        all_err_re.append(err_r)
        if i % 100 == 0:
            print(f"[loo-tin] {i}/{len(paths)} wells rows={len(rows)}", flush=True)

    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    dist = np.concatenate(all_dist) if all_dist else np.array([])
    err_d = np.concatenate(all_err_direct) if all_err_direct else np.array([])
    err_r = np.concatenate(all_err_re) if all_err_re else np.array([])
    lines = [
        f"# TVT+Z Local TIN LOO - {len(meta)} wells",
        "",
        "```",
        f"{'dist(ft)':14}{'n':>10}{'tin_A':>14}{'tin_A_reanch':>16}",
    ]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if int(m.sum()):
            lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>10}{rmse(err_d[m]):>14.3f}{rmse(err_r[m]):>16.3f}")
    if len(dist):
        lines.append(f"{'GLOBAL':14}{len(dist):>10}{rmse(err_d):>14.3f}{rmse(err_r):>16.3f}")
    lines += ["```", ""]
    if not meta.empty:
        lines.append(f"per-well median tin_A RMSE: {meta['rmse_tin_a'].median():.3f}")
        lines.append(f"per-well mean tin_A RMSE: {meta['rmse_tin_a'].mean():.3f}")
        lines.append(f"per-well median tin_A_reanchored RMSE: {meta['rmse_tin_a_reanchored'].median():.3f}")
        lines.append(f"per-well mean tin_A_reanchored RMSE: {meta['rmse_tin_a_reanchored'].mean():.3f}")
        lines.append(f"per-well median hold RMSE: {meta['rmse_hold'].median():.3f}")
        lines.append(f"per-well mean hold RMSE: {meta['rmse_hold'].mean():.3f}")
        lines.append(f"tin_A<hold: {int((meta['rmse_tin_a'] < meta['rmse_hold']).sum())}/{len(meta)}")
        lines.append(f"tin_A_reanchored<hold: {int((meta['rmse_tin_a_reanchored'] < meta['rmse_hold']).sum())}/{len(meta)}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        **asdict(cfg),
        "n_wells": int(len(meta)),
        "global_rmse_tin_a": rmse(err_d),
        "global_rmse_tin_a_reanchored": rmse(err_r),
        "median_rmse_tin_a": float(meta["rmse_tin_a"].median()) if not meta.empty else float("nan"),
        "mean_rmse_tin_a": float(meta["rmse_tin_a"].mean()) if not meta.empty else float("nan"),
        "median_rmse_tin_a_reanchored": float(meta["rmse_tin_a_reanchored"].median()) if not meta.empty else float("nan"),
        "mean_rmse_tin_a_reanchored": float(meta["rmse_tin_a_reanchored"].mean()) if not meta.empty else float("nan"),
        "median_rmse_hold": float(meta["rmse_hold"].median()) if not meta.empty else float("nan"),
        "mean_rmse_hold": float(meta["rmse_hold"].mean()) if not meta.empty else float("nan"),
        "wins_vs_hold": int((meta["rmse_tin_a"] < meta["rmse_hold"]).sum()) if not meta.empty else 0,
        "wins_reanchored_vs_hold": int((meta["rmse_tin_a_reanchored"] < meta["rmse_hold"]).sum()) if not meta.empty else 0,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[loo-tin] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--row-stride", type=int, default=Config.row_stride)
    p.add_argument("--query-stride", type=int, default=Config.query_stride)
    p.add_argument("--nearest-per-query", type=int, default=Config.nearest_per_query)
    p.add_argument("--max-nodes", type=int, default=Config.max_nodes)
    p.add_argument("--min-nodes", type=int, default=Config.min_nodes)
    p.add_argument("--xy-round-ft", type=float, default=Config.xy_round_ft)
    p.add_argument("--max-wells", type=int, default=Config.max_wells)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
