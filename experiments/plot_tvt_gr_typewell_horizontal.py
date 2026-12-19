"""Plot TVT(GR) for typewell and horizontal wells.

For each selected train well, this diagnostic plots:

* typewell TVT vs GR as a vertical reference curve;
* horizontal TVT vs GR as MD-colored points;
* known/eval split from TVT_input;
* the last known TVT_input anchor.

The plot is descriptive.  It is meant to show whether horizontal GR samples the
same GR/TVT manifold as the typewell, and where the horizontal trajectory
revisits similar GR values at different TVT.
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
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/tvt_gr_typewell_horizontal"
    wells: str = "543198e8,e03b45fd,3932faa6,0a57a29c,05a0ee4d"
    max_wells: int = 0
    invert_tvt_axis: bool = True
    scatter_size: float = 8.0
    alpha_eval: float = 0.58
    alpha_known: float = 0.22


def list_wells(data_dir: Path, wells: str, max_wells: int) -> list[str]:
    if str(wells).strip().lower() in {"all", "*"}:
        out = sorted({p.name.split("__")[0] for p in data_dir.glob("*__horizontal_well.csv")})
    else:
        out = [x.strip() for x in str(wells).split(",") if x.strip()]
    if max_wells > 0:
        out = out[:max_wells]
    return out


def find_anchor(tvt_input: np.ndarray, eval_mask: np.ndarray) -> tuple[int | None, float | None]:
    eval_pos = np.flatnonzero(eval_mask.astype(bool))
    if len(eval_pos) == 0:
        known = np.flatnonzero(np.isfinite(tvt_input))
        if len(known) == 0:
            return None, None
        idx = int(known[-1])
        return idx, float(tvt_input[idx])
    first_eval = int(eval_pos[0])
    known_before = np.flatnonzero((np.arange(len(tvt_input)) < first_eval) & np.isfinite(tvt_input))
    if len(known_before) == 0:
        return None, None
    idx = int(known_before[-1])
    return idx, float(tvt_input[idx])


def summarize_well(well: str, h: pd.DataFrame, t: pd.DataFrame) -> dict[str, Any]:
    h_gr = h["GR"].to_numpy(float)
    h_tvt = h["TVT"].to_numpy(float) if "TVT" in h.columns else np.full(len(h), np.nan)
    h_tvt_input = h["TVT_input"].to_numpy(float) if "TVT_input" in h.columns else np.full(len(h), np.nan)
    eval_mask = ~np.isfinite(h_tvt_input) & np.isfinite(h_tvt)
    anchor_pos, anchor_tvt = find_anchor(h_tvt_input, eval_mask)
    t_gr = t["GR"].to_numpy(float)
    t_tvt = t["TVT"].to_numpy(float)
    return {
        "well": well,
        "n_horizontal": int(len(h)),
        "n_horizontal_gr_finite": int(np.isfinite(h_gr).sum()),
        "n_eval": int(eval_mask.sum()),
        "anchor_pos": int(anchor_pos) if anchor_pos is not None else -1,
        "anchor_tvt": float(anchor_tvt) if anchor_tvt is not None else np.nan,
        "h_gr_p05": float(np.nanpercentile(h_gr, 5)) if np.isfinite(h_gr).any() else np.nan,
        "h_gr_p50": float(np.nanmedian(h_gr)) if np.isfinite(h_gr).any() else np.nan,
        "h_gr_p95": float(np.nanpercentile(h_gr, 95)) if np.isfinite(h_gr).any() else np.nan,
        "t_gr_p05": float(np.nanpercentile(t_gr, 5)) if np.isfinite(t_gr).any() else np.nan,
        "t_gr_p50": float(np.nanmedian(t_gr)) if np.isfinite(t_gr).any() else np.nan,
        "t_gr_p95": float(np.nanpercentile(t_gr, 95)) if np.isfinite(t_gr).any() else np.nan,
        "h_tvt_min": float(np.nanmin(h_tvt)) if np.isfinite(h_tvt).any() else np.nan,
        "h_tvt_max": float(np.nanmax(h_tvt)) if np.isfinite(h_tvt).any() else np.nan,
        "t_tvt_min": float(np.nanmin(t_tvt)) if np.isfinite(t_tvt).any() else np.nan,
        "t_tvt_max": float(np.nanmax(t_tvt)) if np.isfinite(t_tvt).any() else np.nan,
    }


def plot_well(well: str, h: pd.DataFrame, t: pd.DataFrame, cfg: CFG, out_dir: Path) -> Path:
    md = h["MD"].to_numpy(float)
    h_gr = h["GR"].to_numpy(float)
    h_tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(h_tvt)
    known_mask = np.isfinite(tvt_input) & np.isfinite(h_tvt)
    anchor_pos, anchor_tvt = find_anchor(tvt_input, eval_mask)

    t_work = t[["TVT", "GR"]].replace([np.inf, -np.inf], np.nan).dropna().sort_values("TVT")
    h_mask = np.isfinite(h_gr) & np.isfinite(h_tvt) & np.isfinite(md)
    md_progress = np.zeros(len(h), dtype=float)
    if np.isfinite(md[h_mask]).any():
        lo = float(np.nanmin(md[h_mask]))
        hi = float(np.nanmax(md[h_mask]))
        den = max(hi - lo, 1e-6)
        md_progress = (md - lo) / den

    fig, axes = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [1.0, 1.15]})

    ax = axes[0]
    ax.plot(t_work["GR"], t_work["TVT"], color="tab:green", lw=1.1, alpha=0.95, label="typewell GR(TVT)")
    if np.any(known_mask & h_mask):
        ax.scatter(
            h_gr[known_mask & h_mask],
            h_tvt[known_mask & h_mask],
            s=float(cfg.scatter_size),
            c=md_progress[known_mask & h_mask],
            cmap="viridis",
            alpha=float(cfg.alpha_known),
            label="horizontal known",
            edgecolors="none",
        )
    if np.any(eval_mask & h_mask):
        sc = ax.scatter(
            h_gr[eval_mask & h_mask],
            h_tvt[eval_mask & h_mask],
            s=float(cfg.scatter_size),
            c=md_progress[eval_mask & h_mask],
            cmap="viridis",
            alpha=float(cfg.alpha_eval),
            label="horizontal eval",
            edgecolors="none",
        )
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("MD progress")
    if anchor_tvt is not None:
        ax.axhline(anchor_tvt, color="0.25", lw=0.9, ls="--", label="TVT anchor")
    ax.set_xlabel("GR")
    ax.set_ylabel("TVT")
    ax.set_title(f"{well}: TVT(GR)")
    ax.grid(alpha=0.18)
    ax.legend(loc="best")
    if cfg.invert_tvt_axis:
        ax.invert_yaxis()

    ax = axes[1]
    ax.plot(t_work["TVT"], t_work["GR"], color="tab:green", lw=1.0, alpha=0.9, label="typewell")
    ax.scatter(h_tvt[h_mask & known_mask], h_gr[h_mask & known_mask], s=float(cfg.scatter_size), color="0.55", alpha=float(cfg.alpha_known), label="horizontal known")
    ax.scatter(h_tvt[h_mask & eval_mask], h_gr[h_mask & eval_mask], s=float(cfg.scatter_size), c=md_progress[h_mask & eval_mask], cmap="viridis", alpha=float(cfg.alpha_eval), edgecolors="none", label="horizontal eval")
    if anchor_tvt is not None:
        ax.axvline(anchor_tvt, color="0.25", lw=0.9, ls="--", label="TVT anchor")
    ax.set_xlabel("TVT")
    ax.set_ylabel("GR")
    ax.set_title("Same relation as GR(TVT)")
    ax.grid(alpha=0.18)
    ax.legend(loc="best")

    fig.tight_layout()
    path = out_dir / f"{well}_tvt_gr_typewell_horizontal.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--scatter-size", type=float, default=CFG.scatter_size)
    parser.add_argument("--alpha-eval", type=float, default=CFG.alpha_eval)
    parser.add_argument("--alpha-known", type=float, default=CFG.alpha_known)
    parser.add_argument("--no-invert-tvt-axis", action="store_true")
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        wells=args.wells,
        max_wells=args.max_wells,
        invert_tvt_axis=not bool(args.no_invert_tvt_axis),
        scatter_size=args.scatter_size,
        alpha_eval=args.alpha_eval,
        alpha_known=args.alpha_known,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    data_dir = Path(cfg.data_dir)
    rows = []
    fig_paths = []
    for well in list_wells(data_dir, cfg.wells, int(cfg.max_wells)):
        h_path = data_dir / f"{well}__horizontal_well.csv"
        t_path = data_dir / f"{well}__typewell.csv"
        if not h_path.exists() or not t_path.exists():
            print(f"[tvt-gr] skip missing {well}", flush=True)
            continue
        h = pd.read_csv(h_path)
        t = pd.read_csv(t_path)
        if not {"MD", "GR", "TVT", "TVT_input"}.issubset(h.columns) or not {"TVT", "GR"}.issubset(t.columns):
            print(f"[tvt-gr] skip columns {well}", flush=True)
            continue
        rows.append(summarize_well(well, h, t))
        p = plot_well(well, h, t, cfg, out_dir)
        fig_paths.append(p)
        print(f"[tvt-gr] wrote {p}", flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "tvt_gr_summary.csv", index=False)
    lines = ["# TVT(GR) Typewell vs Horizontal", "", "## Summary", "", "```csv", summary.to_csv(index=False), "```", "", "## Figures"]
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    (out_dir / "tvt_gr_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[tvt-gr] wrote {out_dir}")


if __name__ == "__main__":
    main()
