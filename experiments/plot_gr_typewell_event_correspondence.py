#!/usr/bin/env python3
"""Plot horizontal GR and typewell GR colored by EventListRanker matches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rogii.config import CFG  # noqa: E402
from rogii.io import load_horizontal_well, load_typewell  # noqa: E402
from rogii.table_store import read_table  # noqa: E402


def slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(text)).strip("_")


def finite_interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    x = np.asarray(x, dtype=float)
    m = np.isfinite(xp) & np.isfinite(fp)
    if int(m.sum()) < 2:
        return np.full(len(x), np.nan, dtype=float)
    order = np.argsort(xp[m])
    return np.interp(x, xp[m][order], fp[m][order], left=np.nan, right=np.nan)


def prediction_start_md(h: pd.DataFrame) -> float | None:
    if "TVT_input" not in h.columns:
        return None
    miss = h["TVT_input"].isna().to_numpy()
    idx = np.flatnonzero(miss)
    if len(idx) == 0:
        return None
    return float(h.loc[int(idx[0]), "MD"])


def make_colored_segments(
    md: np.ndarray,
    gr: np.ndarray,
    event_md: np.ndarray,
    event_tvt: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray]:
    md = np.asarray(md, dtype=float)
    gr = np.asarray(gr, dtype=float)
    event_md = np.asarray(event_md, dtype=float)
    event_tvt = np.asarray(event_tvt, dtype=float)
    m_ev = np.isfinite(event_md) & np.isfinite(event_tvt)
    event_md = event_md[m_ev]
    event_tvt = event_tvt[m_ev]
    order = np.argsort(event_md)
    event_md = event_md[order]
    event_tvt = event_tvt[order]
    if len(event_md) == 0:
        return [], np.array([], dtype=float)
    mids = (event_md[:-1] + event_md[1:]) / 2.0
    left = np.r_[-np.inf, mids]
    right = np.r_[mids, np.inf]
    segments = []
    colors = []
    for lo, hi, tvt in zip(left, right, event_tvt):
        keep = (md >= lo) & (md < hi) & np.isfinite(md) & np.isfinite(gr)
        if int(keep.sum()) < 2:
            continue
        pts = np.column_stack([md[keep], gr[keep]])
        segments.append(pts)
        colors.append(float(tvt))
    return segments, np.asarray(colors, dtype=float)


def plot_one_well(
    well_id: str,
    category: str,
    h: pd.DataFrame,
    tw: pd.DataFrame,
    matches: pd.DataFrame,
    out_dir: Path,
    cmap_name: str,
) -> Path | None:
    top = matches[matches["well_id"].astype(str) == str(well_id)].copy()
    if len(top) == 0:
        return None
    top["candidate_rank"] = pd.to_numeric(top["candidate_rank"], errors="coerce")
    top = top[top["candidate_rank"] == 1].copy()
    if len(top) == 0:
        return None
    top["anchor_md"] = pd.to_numeric(top["anchor_md"], errors="coerce")
    top["anchor_tvt"] = pd.to_numeric(top["anchor_tvt"], errors="coerce")
    top["candidate_prob"] = pd.to_numeric(top["candidate_prob"], errors="coerce")
    top["score_margin"] = pd.to_numeric(top["score_margin"], errors="coerce")
    top = top[np.isfinite(top["anchor_md"]) & np.isfinite(top["anchor_tvt"])].sort_values("anchor_md")
    if len(top) == 0:
        return None

    md = h["MD"].to_numpy(float)
    h_gr = pd.to_numeric(h["GR"], errors="coerce").to_numpy(float)
    tw_tvt = pd.to_numeric(tw["TVT"], errors="coerce").to_numpy(float)
    tw_gr = pd.to_numeric(tw["GR"], errors="coerce").to_numpy(float)

    event_md = top["anchor_md"].to_numpy(float)
    event_tvt = top["anchor_tvt"].to_numpy(float)
    event_prob = top["candidate_prob"].fillna(0.0).to_numpy(float)
    event_h_gr = finite_interp(event_md, md, h_gr)
    event_tw_gr = finite_interp(event_tvt, tw_tvt, tw_gr)

    fig, axes = plt.subplots(2, 1, figsize=(15, 8.5), sharex=False)
    cmap = plt.get_cmap(cmap_name)
    vmin = float(np.nanpercentile(event_tvt, 2)) if len(event_tvt) else 0.0
    vmax = float(np.nanpercentile(event_tvt, 98)) if len(event_tvt) else 1.0
    if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < 1e-9:
        vmin, vmax = float(np.nanmin(event_tvt)), float(np.nanmax(event_tvt) + 1.0)

    ax = axes[0]
    ax.plot(md, h_gr, color="#b8b8b8", linewidth=0.9, label="GR horizontal raw")
    segments, seg_colors = make_colored_segments(md, h_gr, event_md, event_tvt)
    if segments:
        lc = LineCollection(segments, cmap=cmap, linewidths=2.1, alpha=0.9)
        lc.set_array(seg_colors)
        lc.set_clim(vmin, vmax)
        ax.add_collection(lc)
    sizes = 30.0 + 120.0 * np.clip(event_prob, 0.0, 1.0)
    sc = ax.scatter(event_md, event_h_gr, c=event_tvt, s=sizes, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="black", linewidth=0.4, label="matched horizontal events")
    ps = prediction_start_md(h)
    if ps is not None:
        ax.axvline(ps, color="#aa0000", linewidth=1.0, alpha=0.8, label="eval start")
    ax.set_title(
        f"{well_id} [{category}] - horizontal GR colored by matched typewell TVT | "
        f"events={len(top)} mean_prob={np.nanmean(event_prob):.3f}",
        fontsize=11,
    )
    ax.set_xlabel("MD")
    ax.set_ylabel("GR")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    ax2 = axes[1]
    m_tw = np.isfinite(tw_tvt) & np.isfinite(tw_gr)
    ax2.plot(tw_tvt[m_tw], tw_gr[m_tw], color="#9a9a9a", linewidth=0.9, label="GR typewell raw")
    ax2.scatter(event_tvt, event_tw_gr, c=event_tvt, s=sizes, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="black", linewidth=0.4, label="selected typewell events")
    for x, y, p, margin in zip(event_tvt, event_tw_gr, event_prob, top["score_margin"].fillna(0.0).to_numpy(float)):
        if np.isfinite(x) and np.isfinite(y) and (p >= 0.35 or margin >= 0.15):
            ax2.annotate("", xy=(x, y), xytext=(x, y + 0.01), alpha=0.0)
    ax2.set_title("typewell GR with selected correspondences", fontsize=11)
    ax2.set_xlabel("Typewell TVT")
    ax2.set_ylabel("GR")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="best", fontsize=8)
    cb = fig.colorbar(sc, ax=axes.ravel().tolist(), shrink=0.95, pad=0.015)
    cb.set_label("matched typewell TVT")

    fig.tight_layout()
    out_path = out_dir / f"{slug(category)}__{slug(well_id)}__gr_typewell_match.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--matches", type=Path, required=True)
    ap.add_argument("--selected-wells", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--top-n-per-category", type=int, default=6)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--cmap", default="viridis")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    matches = read_table(args.matches)
    if "well_id" not in matches.columns:
        raise ValueError("matches table must contain well_id")
    if args.selected_wells is not None and args.selected_wells.exists():
        selected = pd.read_csv(args.selected_wells)
        if "category" not in selected.columns:
            selected["category"] = "selected"
        selected = selected.groupby("category", sort=False).head(int(args.top_n_per_category)).reset_index(drop=True)
    else:
        wells = sorted(matches["well_id"].astype(str).unique().tolist())
        if args.max_wells > 0:
            wells = wells[: int(args.max_wells)]
        selected = pd.DataFrame({"well_id": wells, "category": "selected"})

    paths = []
    skipped = []
    for rec in selected.itertuples(index=False):
        well_id = str(rec.well_id)
        category = str(getattr(rec, "category", "selected"))
        h_path = args.data_root / args.split / f"{well_id}__horizontal_well.csv"
        tw_path = args.data_root / args.split / f"{well_id}__typewell.csv"
        if not h_path.exists() or not tw_path.exists():
            skipped.append({"well_id": well_id, "reason": "missing_csv"})
            continue
        h = load_horizontal_well(h_path)
        tw = load_typewell(tw_path)
        p = plot_one_well(well_id, category, h, tw, matches, args.out_dir, args.cmap)
        if p is None:
            skipped.append({"well_id": well_id, "reason": "no_matches"})
        else:
            paths.append({"well_id": well_id, "category": category, "figure": str(p)})

    pd.DataFrame(paths).to_csv(args.out_dir / "figure_index.csv", index=False)
    pd.DataFrame(skipped).to_csv(args.out_dir / "skipped_wells.csv", index=False)
    payload = {"n_figures": len(paths), "n_skipped": len(skipped), "out_dir": str(args.out_dir)}
    with open(args.out_dir / "plot_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
