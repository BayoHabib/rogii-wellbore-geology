#!/usr/bin/env python3
"""Plot GR and GR-minus-anchor-motif with signed TVT-anchor colors.

For each current GR period in eval, find the closest anchor-zone period motif
inside the same well and same period type.  Resample that anchor motif onto the
current MD interval, then plot:

1. GR_h(MD), colored by TVT_true - TVT_anchor.
2. GR_h(MD) - GR_anchor_motif(MD), with the exact same color scale.

This is intentionally visual.  It asks whether rises/falls relative to the
anchor become legible when the repeated anchor motif is subtracted.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_gr_period_motifs import period_vector


@dataclass
class CFG:
    data_dir: Path = Path("data/raw/rogii-wellbore-geology-prediction/train")
    period_rows: Path = Path("outputs/gr_period_motifs/period_rows.csv")
    out_dir: Path = Path("outputs/gr_anchor_motif_residual")
    resample_n: int = 128
    max_wells: int = 12
    min_abs_delta_for_color_ft: float = 2.0


def robust_limit(x: np.ndarray, q: float = 95.0, floor: float = 4.0) -> float:
    y = np.asarray(x, dtype=float)
    y = np.abs(y[np.isfinite(y)])
    if len(y) == 0:
        return floor
    return float(max(np.nanpercentile(y, q), floor))


def interp_segment_to_len(values: np.ndarray, n: int) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    x = np.linspace(0.0, 1.0, len(v))
    xi = np.linspace(0.0, 1.0, int(n))
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.full(int(n), np.nan, dtype=float)
    return np.interp(xi, x[ok], v[ok])


def load_horizontal(data_dir: Path, well: str) -> pd.DataFrame | None:
    path = data_dir / f"{well}__horizontal_well.csv"
    if not path.exists():
        return None
    h = pd.read_csv(path)
    if not {"MD", "GR", "TVT", "TVT_input"}.issubset(h.columns):
        return None
    h["TVT_anchor"] = pd.Series(h["TVT_input"]).ffill().bfill().to_numpy(float)
    h["delta_anchor"] = h["TVT"].to_numpy(float) - h["TVT_anchor"].to_numpy(float)
    return h


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None:
        return np.inf
    if len(a) != len(b):
        return np.inf
    return float(1.0 - np.dot(a, b))


def build_period_vectors(h: pd.DataFrame, periods: pd.DataFrame, cfg: CFG) -> dict[int, np.ndarray]:
    md = h["MD"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    out: dict[int, np.ndarray] = {}
    for _, r in periods.iterrows():
        v, _ = period_vector(md, gr, int(r["i0"]), int(r["i1"]), cfg.resample_n)
        if v is not None:
            out[int(r["period_id"])] = v
    return out


def build_residual_frame(well: str, periods: pd.DataFrame, cfg: CFG) -> tuple[pd.DataFrame | None, dict | None]:
    h = load_horizontal(cfg.data_dir, well)
    if h is None:
        return None, None
    p = periods[periods["well"].eq(well)].copy()
    if p.empty:
        return None, None
    for c in ["period_id", "i0", "i1", "MD0", "MD1", "MD_mid", "delta_median"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    vectors = build_period_vectors(h, p, cfg)
    if not vectors:
        return None, None

    rows = []
    match_rows = []
    for ptype, g in p.groupby("period_type"):
        anchor = g[g["in_known_anchor_zone"].astype(bool)].copy()
        eval_periods = g[g["in_eval_zone"].astype(bool)].copy()
        anchor_ids = [int(x) for x in anchor["period_id"] if int(x) in vectors]
        if not anchor_ids:
            continue
        for _, cur in eval_periods.iterrows():
            pid = int(cur["period_id"])
            if pid not in vectors:
                continue
            dists = [(aid, cosine_distance(vectors[pid], vectors[aid])) for aid in anchor_ids]
            aid, dist = min(dists, key=lambda x: x[1])
            ar = anchor[anchor["period_id"].eq(aid)].iloc[0]
            i0, i1 = int(cur["i0"]), int(cur["i1"])
            a0, a1 = int(ar["i0"]), int(ar["i1"])
            if i1 <= i0 or a1 <= a0:
                continue
            seg = h.iloc[i0 : i1 + 1]
            aseg = h.iloc[a0 : a1 + 1]
            anchor_gr = interp_segment_to_len(aseg["GR"].to_numpy(float), len(seg))
            gr = seg["GR"].to_numpy(float)
            delta = seg["delta_anchor"].to_numpy(float)
            md = seg["MD"].to_numpy(float)
            residual = gr - anchor_gr
            match_rows.append(
                {
                    "well": well,
                    "period_id": pid,
                    "period_type": ptype,
                    "anchor_period_id": aid,
                    "motif_distance": dist,
                    "MD0": float(cur["MD0"]),
                    "MD1": float(cur["MD1"]),
                    "delta_median": float(cur["delta_median"]),
                    "anchor_MD0": float(ar["MD0"]),
                    "anchor_MD1": float(ar["MD1"]),
                }
            )
            for j in range(len(seg)):
                if not np.isfinite(gr[j]) or not np.isfinite(residual[j]) or not np.isfinite(delta[j]):
                    continue
                rows.append(
                    {
                        "well": well,
                        "MD": float(md[j]),
                        "GR": float(gr[j]),
                        "GR_anchor_motif": float(anchor_gr[j]),
                        "GR_minus_anchor_motif": float(residual[j]),
                        "delta_anchor": float(delta[j]),
                        "period_id": pid,
                        "period_type": ptype,
                        "anchor_period_id": aid,
                        "motif_distance": dist,
                    }
                )
    if not rows:
        return None, None
    df = pd.DataFrame(rows)
    # Peak-to-peak and trough-to-trough periods overlap. Average duplicate MDs
    # for a curve-like residual while preserving the signed color variable.
    curve = (
        df.groupby("MD", as_index=False)
        .agg(
            GR=("GR", "mean"),
            GR_anchor_motif=("GR_anchor_motif", "mean"),
            GR_minus_anchor_motif=("GR_minus_anchor_motif", "mean"),
            delta_anchor=("delta_anchor", "mean"),
            motif_distance=("motif_distance", "mean"),
        )
        .sort_values("MD")
    )
    summary = {
        "well": well,
        "n_curve_points": int(len(curve)),
        "delta_min": float(curve["delta_anchor"].min()),
        "delta_max": float(curve["delta_anchor"].max()),
        "delta_range": float(curve["delta_anchor"].max() - curve["delta_anchor"].min()),
        "residual_std": float(curve["GR_minus_anchor_motif"].std()),
        "mean_abs_residual": float(curve["GR_minus_anchor_motif"].abs().mean()),
        "n_matches": int(len(match_rows)),
    }
    return curve, summary


def choose_wells(periods: pd.DataFrame, cfg: CFG) -> list[str]:
    rows = []
    for well, g in periods.groupby("well"):
        vals = pd.to_numeric(g.loc[g["in_eval_zone"].astype(bool), "delta_median"], errors="coerce").to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        has_up = np.nanmax(vals) >= cfg.min_abs_delta_for_color_ft
        has_down = np.nanmin(vals) <= -cfg.min_abs_delta_for_color_ft
        rows.append(
            {
                "well": well,
                "n_eval_periods": len(vals),
                "has_up": has_up,
                "has_down": has_down,
                "delta_range": float(np.nanmax(vals) - np.nanmin(vals)),
                "max_abs_delta": float(np.nanmax(np.abs(vals))),
            }
        )
    s = pd.DataFrame(rows)
    both = s[s["has_up"] & s["has_down"]].sort_values(["delta_range", "n_eval_periods"], ascending=False)
    one_side = s[~(s["has_up"] & s["has_down"])].sort_values(["delta_range", "n_eval_periods"], ascending=False)
    return pd.concat([both, one_side]).head(cfg.max_wells)["well"].tolist()


def plot_well(curve: pd.DataFrame, summary: dict, cfg: CFG) -> None:
    out_dir = cfg.out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    well = str(summary["well"])
    md = curve["MD"].to_numpy(float)
    delta = curve["delta_anchor"].to_numpy(float)
    clim = robust_limit(delta)
    cmap = "coolwarm"
    norm = plt.Normalize(vmin=-clim, vmax=clim)

    fig, axes = plt.subplots(2, 1, figsize=(18, 9), sharex=True, constrained_layout=True)
    fig.suptitle(
        f"{well} | GR and GR-anchor-motif colored by TVT-anchor "
        f"(delta range {summary['delta_min']:.1f}..{summary['delta_max']:.1f} ft)",
        fontsize=15,
    )

    ax = axes[0]
    ax.plot(md, curve["GR"], color="0.75", lw=0.7, zorder=1)
    sc = ax.scatter(md, curve["GR"], c=delta, cmap=cmap, norm=norm, s=9, zorder=2)
    ax.set_ylabel("GR_h")
    ax.axhline(np.nanmedian(curve["GR"]), color="0.35", lw=0.7, ls=":")
    ax.grid(alpha=0.15)

    ax = axes[1]
    ax.plot(md, curve["GR_minus_anchor_motif"], color="0.75", lw=0.7, zorder=1)
    ax.scatter(md, curve["GR_minus_anchor_motif"], c=delta, cmap=cmap, norm=norm, s=9, zorder=2)
    ax.axhline(0, color="0.2", lw=0.9)
    ax.set_ylabel("GR_h - GR_anchor_motif")
    ax.set_xlabel("MD")
    ax.grid(alpha=0.15)

    cbar = fig.colorbar(sc, ax=axes, label="TVT_true - TVT_anchor (ft)")
    cbar.ax.axhline(norm(0.0), color="black", lw=0.8)
    fig.savefig(out_dir / f"{well}_gr_anchor_motif_residual_colored.png", dpi=170)
    plt.close(fig)


def write_report(summaries: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# GR minus Anchor Motif Residual",
        "",
        "Each figure has two aligned panels:",
        "- `GR_h(MD)` colored by signed `TVT_true - TVT_anchor`.",
        "- `GR_h - GR_anchor_motif` using the same color scale.",
        "",
        "The anchor motif is the nearest period motif extracted from the known anchor zone of the same well.",
        "",
        "Generated wells:",
        "",
        "```text",
        summaries.to_string(index=False),
        "```",
        "",
        "Files:",
        "- `residual_curve_rows.csv`: averaged curve rows.",
        "- `residual_well_summary.csv`: per-well summary.",
        "- `figures/*.png`: requested two-panel layouts.",
    ]
    (cfg.out_dir / "gr_anchor_motif_residual_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    p.add_argument("--period-rows", type=Path, default=CFG.period_rows)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--wells", type=str, default="")
    p.add_argument("--max-wells", type=int, default=CFG.max_wells)
    args = p.parse_args()
    cfg = CFG(data_dir=args.data_dir, period_rows=args.period_rows, out_dir=args.out_dir, max_wells=args.max_wells)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    periods = pd.read_csv(cfg.period_rows)
    wells = [w.strip() for w in args.wells.split(",") if w.strip()] if args.wells else choose_wells(periods, cfg)
    curves = []
    summaries = []
    for well in wells:
        curve, summary = build_residual_frame(well, periods, cfg)
        if curve is None or summary is None:
            continue
        plot_well(curve, summary, cfg)
        curves.append(curve.assign(well=well))
        summaries.append(summary)
    curve_df = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    summary_df = pd.DataFrame(summaries)
    curve_df.to_csv(cfg.out_dir / "residual_curve_rows.csv", index=False)
    summary_df.to_csv(cfg.out_dir / "residual_well_summary.csv", index=False)
    write_report(summary_df, cfg)
    print(f"[gr-anchor-residual] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
