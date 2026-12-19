#!/usr/bin/env python3
"""Plot GR residuals relative to the anchor motif and first rupture motif.

This is a stricter version of ``plot_gr_vs_anchor_motif_residual.py``.
Instead of rematching every later period back to an anchor motif, it asks:

1. Where is the first meaningful rupture from the anchor dynamics?
2. If that rupture becomes the new local reference, do later GR residuals
   become easier to read against signed ``TVT_true - TVT_anchor``?

The output is intentionally visual.  The same signed color scale is used in
all panels so that positive and negative TVT departures can be compared
directly.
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
    transition_rows: Path = Path("outputs/gr_period_persistence_rule/period_transition_rows.csv")
    out_dir: Path = Path("outputs/gr_first_break_reference_residual")
    resample_n: int = 128
    max_wells: int = 12
    min_abs_d_delta_ft: float = 1.0
    min_break_score: float = 0.58
    break_bins: tuple[str, ...] = ("changed", "most_changed")


def robust_limit(x: np.ndarray, q: float = 95.0, floor: float = 4.0) -> float:
    y = np.abs(np.asarray(x, dtype=float))
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return floor
    return float(max(np.nanpercentile(y, q), floor))


def interp_segment_to_len(values: np.ndarray, n: int) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    xi = np.linspace(0.0, 1.0, int(n))
    if len(v) == 0:
        return np.full(int(n), np.nan, dtype=float)
    x = np.linspace(0.0, 1.0, len(v))
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.full(int(n), np.nan, dtype=float)
    return np.interp(xi, x[ok], v[ok])


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a is None or b is None or len(a) != len(b):
        return np.inf
    return float(1.0 - np.dot(a, b))


def load_horizontal(data_dir: Path, well: str) -> pd.DataFrame | None:
    path = data_dir / f"{well}__horizontal_well.csv"
    if not path.exists():
        return None
    h = pd.read_csv(path)
    required = {"MD", "GR", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        return None
    h["TVT_anchor"] = pd.Series(h["TVT_input"]).ffill().bfill().to_numpy(float)
    h["delta_anchor"] = h["TVT"].to_numpy(float) - h["TVT_anchor"].to_numpy(float)
    return h


def build_period_vectors(h: pd.DataFrame, periods: pd.DataFrame, cfg: CFG) -> dict[int, np.ndarray]:
    md = h["MD"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    out: dict[int, np.ndarray] = {}
    for _, r in periods.iterrows():
        v, _ = period_vector(md, gr, int(r["i0"]), int(r["i1"]), cfg.resample_n)
        if v is not None:
            out[int(r["period_id"])] = v
    return out


def first_global_break(transitions: pd.DataFrame, cfg: CFG) -> pd.Series | None:
    if transitions.empty:
        return None
    t = transitions.copy()
    for c in ["MD_mid", "abs_d_delta", "repeat_break_score", "period_id", "prev_period_id"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")
    mask = (
        t["repeat_bin"].isin(cfg.break_bins)
        & (t["abs_d_delta"] >= cfg.min_abs_d_delta_ft)
        & (t["repeat_break_score"] >= cfg.min_break_score)
    )
    cand = t[mask].sort_values("MD_mid")
    if cand.empty:
        # Fallback: use the earliest changed transition with enough TVT motion.
        cand = t[t["repeat_bin"].isin(cfg.break_bins) & (t["abs_d_delta"] >= cfg.min_abs_d_delta_ft)].sort_values("MD_mid")
    if cand.empty:
        return None
    return cand.iloc[0]


def choose_break_refs_by_type(periods: pd.DataFrame, transitions: pd.DataFrame, global_break: pd.Series, cfg: CFG) -> dict[str, int]:
    """Pick one first-rupture reference period for each phase family.

    Peak-to-peak and trough-to-trough periods are different phase families.
    A single peak-to-peak rupture is not a clean reference for trough-to-trough
    periods, so we choose the earliest same-type rupture at or after the global
    rupture.  If no same-type rupture passes the threshold, we fall back to the
    earliest eval period of that type after the global rupture.
    """

    refs: dict[str, int] = {}
    gmd = float(global_break["MD_mid"])
    t = transitions.copy()
    for c in ["MD_mid", "abs_d_delta", "repeat_break_score", "period_id"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")

    for ptype in sorted(periods["period_type"].dropna().unique()):
        cand = t[
            t["period_type"].eq(ptype)
            & (t["MD_mid"] >= gmd)
            & t["repeat_bin"].isin(cfg.break_bins)
            & (t["abs_d_delta"] >= cfg.min_abs_d_delta_ft)
            & (t["repeat_break_score"] >= cfg.min_break_score)
        ].sort_values("MD_mid")
        if cand.empty:
            cand = t[
                t["period_type"].eq(ptype)
                & (t["MD_mid"] >= gmd)
                & t["repeat_bin"].isin(cfg.break_bins)
                & (t["abs_d_delta"] >= cfg.min_abs_d_delta_ft)
            ].sort_values("MD_mid")
        if not cand.empty:
            refs[ptype] = int(cand.iloc[0]["period_id"])
            continue

        p = periods[
            periods["period_type"].eq(ptype)
            & periods["in_eval_zone"].astype(bool)
            & (pd.to_numeric(periods["MD_mid"], errors="coerce") >= gmd)
        ].sort_values("MD_mid")
        if not p.empty:
            refs[ptype] = int(p.iloc[0]["period_id"])
    return refs


def nearest_anchor_id(cur_vec: np.ndarray, anchor_ids: list[int], vectors: dict[int, np.ndarray]) -> tuple[int | None, float]:
    valid = [(aid, cosine_distance(cur_vec, vectors[aid])) for aid in anchor_ids if aid in vectors]
    if not valid:
        return None, np.inf
    aid, dist = min(valid, key=lambda x: x[1])
    return int(aid), float(dist)


def add_period_rows(
    rows: list[dict],
    h: pd.DataFrame,
    cur: pd.Series,
    ref: pd.Series,
    residual_name: str,
    ref_label: str,
    well: str,
) -> None:
    i0, i1 = int(cur["i0"]), int(cur["i1"])
    r0, r1 = int(ref["i0"]), int(ref["i1"])
    if i1 <= i0 or r1 <= r0:
        return
    seg = h.iloc[i0 : i1 + 1]
    ref_seg = h.iloc[r0 : r1 + 1]
    gr = seg["GR"].to_numpy(float)
    ref_gr = interp_segment_to_len(ref_seg["GR"].to_numpy(float), len(seg))
    md = seg["MD"].to_numpy(float)
    delta = seg["delta_anchor"].to_numpy(float)
    residual = gr - ref_gr
    for j in range(len(seg)):
        if not (np.isfinite(md[j]) and np.isfinite(gr[j]) and np.isfinite(delta[j]) and np.isfinite(residual[j])):
            continue
        rows.append(
            {
                "well": well,
                "MD": float(md[j]),
                "GR": float(gr[j]),
                "delta_anchor": float(delta[j]),
                residual_name: float(residual[j]),
                f"{residual_name}_ref_gr": float(ref_gr[j]),
                f"{residual_name}_ref_label": ref_label,
                "period_id": int(cur["period_id"]),
                "period_type": str(cur["period_type"]),
                f"{residual_name}_ref_period_id": int(ref["period_id"]),
            }
        )


def build_first_break_frame(
    well: str, periods_all: pd.DataFrame, transitions_all: pd.DataFrame, cfg: CFG
) -> tuple[pd.DataFrame | None, dict | None]:
    h = load_horizontal(cfg.data_dir, well)
    if h is None:
        return None, None
    p = periods_all[periods_all["well"].eq(well)].copy()
    t = transitions_all[transitions_all["well"].eq(well)].copy()
    if p.empty or t.empty:
        return None, None
    for c in ["period_id", "i0", "i1", "MD0", "MD1", "MD_mid", "delta_median"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")

    gb = first_global_break(t, cfg)
    if gb is None:
        return None, None
    global_break_md = float(gb["MD_mid"])
    break_refs = choose_break_refs_by_type(p, t, gb, cfg)
    vectors = build_period_vectors(h, p, cfg)
    if not vectors or not break_refs:
        return None, None

    period_by_id = {int(r["period_id"]): r for _, r in p.iterrows()}
    rows: list[dict] = []
    match_rows: list[dict] = []

    for ptype, g in p.groupby("period_type"):
        anchor = g[g["in_known_anchor_zone"].astype(bool)].copy()
        eval_periods = g[g["in_eval_zone"].astype(bool)].copy()
        anchor_ids = [int(x) for x in anchor["period_id"] if int(x) in vectors]
        break_ref_id = break_refs.get(str(ptype))
        if not anchor_ids or break_ref_id not in period_by_id or break_ref_id not in vectors:
            continue
        break_ref = period_by_id[break_ref_id]
        for _, cur in eval_periods.iterrows():
            pid = int(cur["period_id"])
            if pid not in vectors:
                continue
            aid, adist = nearest_anchor_id(vectors[pid], anchor_ids, vectors)
            if aid is None:
                continue
            anchor_ref = period_by_id[aid]
            add_period_rows(rows, h, cur, anchor_ref, "GR_minus_anchor_motif", "anchor", well)
            if float(cur["MD_mid"]) >= global_break_md:
                add_period_rows(rows, h, cur, break_ref, "GR_minus_first_break_motif", "first_break", well)
            bdist = cosine_distance(vectors[pid], vectors[break_ref_id])
            match_rows.append(
                {
                    "well": well,
                    "period_id": pid,
                    "period_type": ptype,
                    "MD_mid": float(cur["MD_mid"]),
                    "delta_median": float(cur["delta_median"]),
                    "anchor_ref_period_id": aid,
                    "anchor_distance": adist,
                    "first_break_ref_period_id": break_ref_id,
                    "first_break_distance": bdist,
                    "after_first_break": bool(float(cur["MD_mid"]) >= global_break_md),
                }
            )

    if not rows:
        return None, None
    raw = pd.DataFrame(rows)
    agg_spec = {
        "GR": ("GR", "mean"),
        "delta_anchor": ("delta_anchor", "mean"),
        "GR_minus_anchor_motif": ("GR_minus_anchor_motif", "mean"),
        "GR_minus_first_break_motif": ("GR_minus_first_break_motif", "mean"),
    }
    curve = raw.groupby("MD", as_index=False).agg(**agg_spec).sort_values("MD")
    summary = {
        "well": well,
        "first_break_MD": global_break_md,
        "first_break_period_type": str(gb["period_type"]),
        "first_break_period_id": int(gb["period_id"]),
        "first_break_abs_d_delta": float(gb["abs_d_delta"]),
        "first_break_score": float(gb["repeat_break_score"]),
        "first_break_bin": str(gb["repeat_bin"]),
        "break_refs": ";".join(f"{k}:{v}" for k, v in sorted(break_refs.items())),
        "n_curve_points": int(len(curve)),
        "delta_min": float(curve["delta_anchor"].min()),
        "delta_max": float(curve["delta_anchor"].max()),
        "anchor_resid_std": float(curve["GR_minus_anchor_motif"].std(skipna=True)),
        "first_break_resid_std": float(curve["GR_minus_first_break_motif"].std(skipna=True)),
        "n_matches": int(len(match_rows)),
    }
    curve["well"] = well
    return curve, summary


def choose_wells(periods: pd.DataFrame, transitions: pd.DataFrame, cfg: CFG) -> list[str]:
    rows = []
    for well, g in periods.groupby("well"):
        gb = first_global_break(transitions[transitions["well"].eq(well)], cfg)
        if gb is None:
            continue
        vals = pd.to_numeric(g.loc[g["in_eval_zone"].astype(bool), "delta_median"], errors="coerce").to_numpy(float)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            continue
        rows.append(
            {
                "well": well,
                "first_break_MD": float(gb["MD_mid"]),
                "delta_range": float(np.nanmax(vals) - np.nanmin(vals)),
                "max_abs_delta": float(np.nanmax(np.abs(vals))),
                "has_both_signs": bool(np.nanmax(vals) >= 2.0 and np.nanmin(vals) <= -2.0),
                "n_eval_periods": int(len(vals)),
            }
        )
    s = pd.DataFrame(rows)
    if s.empty:
        return []
    return (
        s.sort_values(["has_both_signs", "delta_range", "n_eval_periods"], ascending=False)
        .head(cfg.max_wells)["well"]
        .tolist()
    )


def plot_well(curve: pd.DataFrame, summary: dict, cfg: CFG) -> None:
    out_dir = cfg.out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    well = str(summary["well"])
    md = curve["MD"].to_numpy(float)
    delta = curve["delta_anchor"].to_numpy(float)
    clim = robust_limit(delta)
    norm = plt.Normalize(vmin=-clim, vmax=clim)
    cmap = "coolwarm"

    fig, axes = plt.subplots(3, 1, figsize=(18, 12), sharex=True, constrained_layout=True)
    fig.suptitle(
        f"{well} | first rupture reference at MD={summary['first_break_MD']:.1f} "
        f"({summary['first_break_bin']}, score={summary['first_break_score']:.2f})",
        fontsize=15,
    )

    panels = [
        ("GR_h", "GR", "GR_h(MD)"),
        ("GR_minus_anchor_motif", "GR_minus_anchor_motif", "GR_h - nearest anchor motif"),
        ("GR_minus_first_break_motif", "GR_minus_first_break_motif", "GR_h - first rupture motif"),
    ]
    sc = None
    for ax, (_, col, ylabel) in zip(axes, panels):
        y = curve[col].to_numpy(float)
        ok = np.isfinite(y) & np.isfinite(delta)
        sc = ax.scatter(md[ok], y[ok], c=delta[ok], cmap=cmap, norm=norm, s=9, zorder=2)
        ax.axvline(summary["first_break_MD"], color="black", lw=1.1, ls="--", alpha=0.85)
        if col != "GR":
            ax.axhline(0, color="0.2", lw=0.9)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.15)

    axes[-1].set_xlabel("MD")
    if sc is not None:
        cbar = fig.colorbar(sc, ax=axes, label="TVT_true - TVT_anchor (ft)")
        cbar.ax.axhline(norm(0.0), color="black", lw=0.8)
    fig.savefig(out_dir / f"{well}_gr_first_break_reference_residual.png", dpi=170)
    plt.close(fig)


def write_report(summaries: pd.DataFrame, cfg: CFG) -> None:
    lines = [
        "# GR First-Rupture Reference Residual",
        "",
        "This analysis uses the first meaningful rupture as a new local motif reference.",
        "",
        "Panels per figure:",
        "- `GR_h(MD)` colored by signed `TVT_true - TVT_anchor`.",
        "- `GR_h - nearest anchor motif`.",
        "- `GR_h - first rupture motif`, only after the first rupture.",
        "",
        "First rupture criterion:",
        f"- `repeat_bin in {cfg.break_bins}`",
        f"- `abs_d_delta >= {cfg.min_abs_d_delta_ft}` ft",
        f"- `repeat_break_score >= {cfg.min_break_score}` when possible",
        "",
        "Generated wells:",
        "",
        "```text",
        summaries.to_string(index=False) if not summaries.empty else "<none>",
        "```",
        "",
        "Files:",
        "- `first_break_residual_curve_rows.csv`",
        "- `first_break_well_summary.csv`",
        "- `figures/*.png`",
    ]
    (cfg.out_dir / "gr_first_break_reference_residual_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    parser.add_argument("--period-rows", type=Path, default=CFG.period_rows)
    parser.add_argument("--transition-rows", type=Path, default=CFG.transition_rows)
    parser.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    parser.add_argument("--wells", type=str, default="")
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--min-abs-d-delta-ft", type=float, default=CFG.min_abs_d_delta_ft)
    parser.add_argument("--min-break-score", type=float, default=CFG.min_break_score)
    args = parser.parse_args()

    cfg = CFG(
        data_dir=args.data_dir,
        period_rows=args.period_rows,
        transition_rows=args.transition_rows,
        out_dir=args.out_dir,
        max_wells=args.max_wells,
        min_abs_d_delta_ft=args.min_abs_d_delta_ft,
        min_break_score=args.min_break_score,
    )
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    periods = pd.read_csv(cfg.period_rows, dtype={"well": str})
    transitions = pd.read_csv(cfg.transition_rows, dtype={"well": str})
    wells = [w.strip() for w in args.wells.split(",") if w.strip()] if args.wells else choose_wells(periods, transitions, cfg)

    curves: list[pd.DataFrame] = []
    summaries: list[dict] = []
    for well in wells:
        curve, summary = build_first_break_frame(well, periods, transitions, cfg)
        if curve is None or summary is None:
            print(f"[skip] {well}: no valid first rupture frame")
            continue
        plot_well(curve, summary, cfg)
        curves.append(curve)
        summaries.append(summary)
        print(
            f"[ok] {well}: first_break_MD={summary['first_break_MD']:.1f} "
            f"refs={summary['break_refs']}"
        )

    curve_df = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    summary_df = pd.DataFrame(summaries)
    curve_df.to_csv(cfg.out_dir / "first_break_residual_curve_rows.csv", index=False)
    summary_df.to_csv(cfg.out_dir / "first_break_well_summary.csv", index=False)
    write_report(summary_df, cfg)
    print(f"[gr-first-break-residual] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
