"""Plot horizontal GR with local MD neighborhoods highlighted.

This is a visual sanity check for the segment-matching formulation:

    MD_i -> GR_h[MD_i - radius, MD_i + radius]

The highlighted points are the actual horizontal samples in that MD window.
The gray curve uses a filled/interpolated GR only to make the background trace
readable when raw GR contains short NaN gaps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full_like(x_new, np.nan, dtype=np.float32)
    order = np.argsort(x[m])
    xp = x[m][order]
    fp = y[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full_like(x_new, np.nan, dtype=np.float32)
    return np.interp(x_new, xp, fp, left=np.nan, right=np.nan).astype(np.float32)


def fill_nan_by_md(md: np.ndarray, gr: np.ndarray) -> np.ndarray:
    out = finite_interp(md, md, gr)
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(md), dtype=np.float32)
    out[: finite[0]] = out[finite[0]]
    out[finite[-1] + 1 :] = out[finite[-1]]
    return out.astype(np.float32)


def load_npz(npz_root: Path, split: str, well: str) -> dict[str, np.ndarray | str]:
    path = npz_root / split / f"{well}.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as z:
        return {
            "well": str(z["well_id"].item()) if "well_id" in z.files else well,
            "md": z["h_MD"].astype(float),
            "gr": z["h_GR"].astype(float),
            "tvt": z["h_TVT"].astype(float) if "h_TVT" in z.files else np.full(len(z["h_MD"]), np.nan),
            "row": z["h_row_index"].astype(int) if "h_row_index" in z.files else np.arange(len(z["h_MD"])),
            "eval": z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else np.zeros(len(z["h_MD"]), dtype=bool),
        }


def choose_centers(md: np.ndarray, gr: np.ndarray, eval_mask: np.ndarray, n: int) -> np.ndarray:
    valid = np.flatnonzero(np.isfinite(md) & np.isfinite(gr))
    eval_valid = valid[eval_mask[valid]]
    source = eval_valid if len(eval_valid) >= n else valid
    if len(source) == 0:
        return np.asarray([], dtype=int)
    quantiles = np.linspace(0.15, 0.85, int(n))
    idx = np.unique(np.clip((quantiles * (len(source) - 1)).round().astype(int), 0, len(source) - 1))
    return source[idx]


def plot(well_data: dict[str, np.ndarray | str], radius: float, n_centers: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    well = str(well_data["well"])
    md = np.asarray(well_data["md"], dtype=float)
    gr = np.asarray(well_data["gr"], dtype=float)
    tvt = np.asarray(well_data["tvt"], dtype=float)
    row = np.asarray(well_data["row"], dtype=int)
    eval_mask = np.asarray(well_data["eval"], dtype=bool)
    gr_filled = fill_nan_by_md(md, gr)
    centers = choose_centers(md, gr, eval_mask, n_centers)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(centers), 1)))

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(md, gr_filled, color="0.72", lw=0.8, label="GR_h filled background")
    axes[0].scatter(md[np.isfinite(gr)], gr[np.isfinite(gr)], s=5, color="0.25", alpha=0.35, label="GR_h raw finite")
    axes[1].plot(md, tvt, color="black", lw=0.8, label="TVT true")

    rows = []
    for c, pos in zip(colors, centers):
        lo = float(md[pos] - radius)
        hi = float(md[pos] + radius)
        m = (md >= lo) & (md <= hi) & np.isfinite(gr)
        label = f"row {int(row[pos])}, MD {md[pos]:.1f}, ±{radius:g}ft"
        axes[0].scatter(md[m], gr[m], s=42, color=c, edgecolor="black", linewidth=0.4, label=label, zorder=5)
        axes[0].axvspan(lo, hi, color=c, alpha=0.08)
        axes[1].axvspan(lo, hi, color=c, alpha=0.10)
        rows.append(
            {
                "row": int(row[pos]),
                "MD": float(md[pos]),
                "TVT": float(tvt[pos]) if np.isfinite(tvt[pos]) else None,
                "GR": float(gr[pos]) if np.isfinite(gr[pos]) else None,
                "lo_MD": lo,
                "hi_MD": hi,
                "n_raw_points_in_window": int(m.sum()),
                "gr_min_window": float(np.nanmin(gr[m])) if np.any(m) else None,
                "gr_max_window": float(np.nanmax(gr[m])) if np.any(m) else None,
                "gr_width_window": float(np.nanmax(gr[m]) - np.nanmin(gr[m])) if np.any(m) else None,
            }
        )

    axes[0].set_ylabel("GR")
    axes[0].set_title(f"{well}: GR_h neighborhoods highlighted, radius={radius:g} ft MD")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[1].set_ylabel("TVT")
    axes[1].set_xlabel("MD")
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig_path = out_dir / f"{well}_gr_neighborhood_radius_{radius:g}ft.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    (out_dir / f"{well}_gr_neighborhood_radius_{radius:g}ft.json").write_text(
        json.dumps(rows, indent=2),
        encoding="utf-8",
    )
    return fig_path


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii"))
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--well", type=str, default="0a57a29c")
    ap.add_argument("--radius", type=float, default=1.0)
    ap.add_argument("--n-centers", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/gr_neighborhood_highlights"))
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    path = plot(load_npz(args.npz_root, args.split, args.well), args.radius, args.n_centers, args.out_dir)
    print(f"[gr-neighborhood] wrote {path}")


if __name__ == "__main__":
    main()
