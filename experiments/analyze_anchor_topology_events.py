"""Audit whether GR/Vsh events capture TVT-anchor topology.

This is a non-predictive diagnostic.  It asks a narrow question:

    Are extrema in the horizontal GR/Vsh sequence located near the structural
    events of delta(MD) = TVT(MD) - TVT_anchor?

The structural events are:

    * anchor crossings: delta crosses or nearly touches zero;
    * positive extrema: local maxima of delta above the anchor;
    * negative extrema: local minima of delta below the anchor.

If Vsh events cover these landmarks, then later models can focus on assigning
roles and amplitudes to a sparse event sequence instead of predicting TVT at
every MD row.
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

from analyze_vsh_dense_relative_rate import dense_turning_points, smooth_by_md
from analyze_vsh_relative_anchor import CFG as VshCFG
from analyze_vsh_relative_anchor import analyze_well, choose_auto_wells


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/anchor_topology_events"
    wells: str = "auto"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    vsh_col: str = "Vsh_linear"
    vsh_smooth_half_width_md: float = 8.0
    gr_smooth_half_width_md: float = 8.0
    delta_smooth_half_width_md: float = 25.0
    min_vsh_event_separation_md: float = 25.0
    min_delta_event_separation_md: float = 50.0
    crossing_eps_ft: float = 1.0
    extremum_min_abs_delta_ft: float = 2.0
    match_windows_md: tuple[float, ...] = (10.0, 25.0, 50.0, 100.0)
    plot_known: bool = False


ROLE_COLORS = {
    "anchor_crossing": "tab:green",
    "positive_extremum": "tab:red",
    "negative_extremum": "tab:blue",
    "neutral": "0.55",
}


def choose_wells(cfg: CFG) -> list[str]:
    if cfg.wells.lower() == "auto":
        return choose_auto_wells(
            VshCFG(
                data_dir=cfg.data_dir,
                audit_metrics=cfg.audit_metrics,
                out_dir=cfg.out_dir,
                wells="auto",
                local_half_width_md=cfg.local_half_width_md,
                anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
                typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
            )
        )
    if cfg.wells.lower() == "all":
        return sorted(p.name.split("__")[0] for p in Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    return [w.strip() for w in cfg.wells.split(",") if w.strip()]


def safe_rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(a[m] - b[m]))))


def build_sequence(points: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> pd.DataFrame:
    anchor_row = points.loc[points["row"].eq(int(summary["anchor_idx"]))].copy()
    if cfg.plot_known:
        tail = points.loc[np.isfinite(points["TVT"])].copy()
    else:
        tail = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    seq = pd.concat([anchor_row, tail], ignore_index=True)
    seq = seq.sort_values("MD").drop_duplicates("MD", keep="last").reset_index(drop=True)
    seq["anchor_tvt"] = float(summary["anchor_tvt"])
    seq["delta_tvt_anchor"] = seq["TVT"].astype(float) - float(summary["anchor_tvt"])
    seq["Vsh_used"] = seq[cfg.vsh_col].astype(float)
    md = seq["MD"].to_numpy(float)
    seq["Vsh_smooth"] = smooth_by_md(md, seq["Vsh_used"].to_numpy(float), float(cfg.vsh_smooth_half_width_md))
    seq["GR_smooth"] = smooth_by_md(md, seq["GR"].to_numpy(float), float(cfg.gr_smooth_half_width_md))
    seq["delta_smooth"] = smooth_by_md(
        md,
        seq["delta_tvt_anchor"].to_numpy(float),
        float(cfg.delta_smooth_half_width_md),
    )
    return seq


def linear_zero_crossing_md(x0: float, y0: float, x1: float, y1: float) -> float:
    denom = float(y1 - y0)
    if not np.isfinite(denom) or abs(denom) < 1e-12:
        return 0.5 * (float(x0) + float(x1))
    t = float(np.clip(-float(y0) / denom, 0.0, 1.0))
    return float(x0) + t * (float(x1) - float(x0))


def detect_anchor_crossings(seq: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    md = seq["MD"].to_numpy(float)
    delta = seq["delta_smooth"].to_numpy(float)
    rows: list[dict[str, Any]] = []
    for i in range(1, len(seq)):
        y0 = float(delta[i - 1])
        y1 = float(delta[i])
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        changed = (y0 < 0.0 <= y1) or (y0 > 0.0 >= y1)
        near_touch = min(abs(y0), abs(y1)) <= float(cfg.crossing_eps_ft)
        if not (changed or near_touch):
            continue
        x = linear_zero_crossing_md(float(md[i - 1]), y0, float(md[i]), y1) if changed else float(md[i if abs(y1) <= abs(y0) else i - 1])
        row_idx = int(np.argmin(np.abs(md - x)))
        rows.append(
            {
                "landmark_type": "anchor_crossing",
                "MD": x,
                "row": int(seq.iloc[row_idx]["row"]),
                "TVT": float(seq.iloc[row_idx]["TVT"]),
                "delta": float(seq.iloc[row_idx]["delta_tvt_anchor"]),
                "delta_smooth": float(seq.iloc[row_idx]["delta_smooth"]),
                "direction": "neg_to_pos" if y1 > y0 else "pos_to_neg",
            }
        )
    if not rows:
        return pd.DataFrame(columns=["landmark_type", "MD", "row", "TVT", "delta", "delta_smooth", "direction"])

    # Collapse adjacent near-zero rows into a single crossing/touch event.
    out = pd.DataFrame(rows).sort_values("MD").reset_index(drop=True)
    groups = []
    cur = [0]
    for i in range(1, len(out)):
        if float(out.loc[i, "MD"] - out.loc[cur[-1], "MD"]) <= max(2.0, float(cfg.min_delta_event_separation_md) * 0.5):
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)
    reduced = []
    for g in groups:
        block = out.iloc[g].copy()
        j = int(np.argmin(np.abs(block["delta_smooth"].to_numpy(float))))
        reduced.append(block.iloc[j].to_dict())
    return pd.DataFrame(reduced).reset_index(drop=True)


def detect_delta_extrema(seq: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    md = seq["MD"].to_numpy(float)
    delta = seq["delta_smooth"].to_numpy(float)
    turning = dense_turning_points(md, delta, float(cfg.min_delta_event_separation_md))
    rows: list[dict[str, Any]] = []
    for seq_idx, typ in turning:
        if typ not in {"peak", "trough"}:
            continue
        row = seq.iloc[int(seq_idx)]
        d = float(row["delta_smooth"])
        if typ == "peak" and d >= float(cfg.extremum_min_abs_delta_ft):
            landmark_type = "positive_extremum"
        elif typ == "trough" and d <= -float(cfg.extremum_min_abs_delta_ft):
            landmark_type = "negative_extremum"
        else:
            continue
        rows.append(
            {
                "landmark_type": landmark_type,
                "MD": float(row["MD"]),
                "row": int(row["row"]),
                "TVT": float(row["TVT"]),
                "delta": float(row["delta_tvt_anchor"]),
                "delta_smooth": d,
                "direction": typ,
            }
        )
    return pd.DataFrame(rows)


def build_topology_landmarks(seq: pd.DataFrame, cfg: CFG) -> pd.DataFrame:
    crossings = detect_anchor_crossings(seq, cfg)
    extrema = detect_delta_extrema(seq, cfg)
    frames = [x for x in [crossings, extrema] if len(x)]
    if not frames:
        return pd.DataFrame(columns=["landmark_id", "landmark_type", "MD", "row", "TVT", "delta", "delta_smooth", "direction"])
    out = pd.concat(frames, ignore_index=True).sort_values("MD").reset_index(drop=True)
    out.insert(0, "landmark_id", np.arange(len(out), dtype=int))
    return out


def build_vsh_events(seq: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> pd.DataFrame:
    md = seq["MD"].to_numpy(float)
    turning = dense_turning_points(md, seq["Vsh_smooth"].to_numpy(float), float(cfg.min_vsh_event_separation_md))
    rows = []
    for event_id, (seq_idx, typ) in enumerate(turning):
        row = seq.iloc[int(seq_idx)]
        rows.append(
            {
                "well": str(summary["well"]),
                "event_id": int(event_id),
                "seq_idx": int(seq_idx),
                "row": int(row["row"]),
                "event_type": typ,
                "MD": float(row["MD"]),
                "GR": float(row["GR"]),
                "GR_smooth": float(row["GR_smooth"]),
                "Vsh": float(row["Vsh_used"]),
                "Vsh_smooth": float(row["Vsh_smooth"]),
                "TVT": float(row["TVT"]),
                "delta": float(row["delta_tvt_anchor"]),
                "delta_smooth": float(row["delta_smooth"]),
            }
        )
    return pd.DataFrame(rows)


def assign_nearest_landmarks(events: pd.DataFrame, landmarks: pd.DataFrame, match_window_md: float) -> pd.DataFrame:
    out = events.copy()
    if out.empty:
        return out
    out["nearest_landmark_id"] = -1
    out["nearest_landmark_type"] = "none"
    out["nearest_landmark_md"] = np.nan
    out["nearest_landmark_abs_md"] = np.nan
    out["topology_role"] = "neutral"
    if landmarks.empty:
        return out
    lm_md = landmarks["MD"].to_numpy(float)
    for i, row in out.iterrows():
        j = int(np.argmin(np.abs(lm_md - float(row["MD"]))))
        dist = float(abs(lm_md[j] - float(row["MD"])))
        out.at[i, "nearest_landmark_id"] = int(landmarks.iloc[j]["landmark_id"])
        out.at[i, "nearest_landmark_type"] = str(landmarks.iloc[j]["landmark_type"])
        out.at[i, "nearest_landmark_md"] = float(lm_md[j])
        out.at[i, "nearest_landmark_abs_md"] = dist
        if dist <= float(match_window_md):
            out.at[i, "topology_role"] = str(landmarks.iloc[j]["landmark_type"])
    return out


def landmark_coverage(landmarks: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    if landmarks.empty:
        return landmarks.copy()
    out = landmarks.copy()
    out["nearest_vsh_event_id"] = -1
    out["nearest_vsh_event_type"] = "none"
    out["nearest_vsh_event_md"] = np.nan
    out["nearest_vsh_event_abs_md"] = np.nan
    if events.empty:
        return out
    ev_md = events["MD"].to_numpy(float)
    for i, row in out.iterrows():
        j = int(np.argmin(np.abs(ev_md - float(row["MD"]))))
        out.at[i, "nearest_vsh_event_id"] = int(events.iloc[j]["event_id"])
        out.at[i, "nearest_vsh_event_type"] = str(events.iloc[j]["event_type"])
        out.at[i, "nearest_vsh_event_md"] = float(ev_md[j])
        out.at[i, "nearest_vsh_event_abs_md"] = float(abs(ev_md[j] - float(row["MD"])))
    return out


def summarize(
    well: str,
    summary: dict[str, Any],
    seq: pd.DataFrame,
    events: pd.DataFrame,
    landmarks: pd.DataFrame,
    covered: pd.DataFrame,
    cfg: CFG,
) -> dict[str, Any]:
    eval_mask = np.isfinite(seq["TVT"].to_numpy(float))
    event_md = events["MD"].to_numpy(float) if len(events) else np.asarray([], dtype=float)
    event_spacing = np.diff(np.sort(event_md)) if len(event_md) > 1 else np.asarray([], dtype=float)
    near_25 = (
        events["nearest_landmark_abs_md"].to_numpy(float) <= 25.0
        if len(events) and "nearest_landmark_abs_md" in events
        else np.asarray([], dtype=bool)
    )
    row: dict[str, Any] = {
        "well": well,
        "anchor_rmse": safe_rmse(seq.loc[eval_mask, "anchor_tvt"], seq.loc[eval_mask, "TVT"]),
        "delta_p05": float(np.nanpercentile(seq["delta_tvt_anchor"], 5)),
        "delta_p95": float(np.nanpercentile(seq["delta_tvt_anchor"], 95)),
        "n_vsh_events": int(len(events)),
        "vsh_event_spacing_median": float(np.nanmedian(event_spacing)) if len(event_spacing) else float("nan"),
        "vsh_event_spacing_p90": float(np.nanpercentile(event_spacing, 90)) if len(event_spacing) else float("nan"),
        "vsh_events_near_landmark_25ft": int(near_25.sum()) if len(near_25) else 0,
        "vsh_events_near_landmark_25ft_frac": float(near_25.mean()) if len(near_25) else float("nan"),
        "n_landmarks": int(len(landmarks)),
        "n_anchor_crossings": int((landmarks.get("landmark_type", pd.Series(dtype=str)) == "anchor_crossing").sum()) if len(landmarks) else 0,
        "n_positive_extrema": int((landmarks.get("landmark_type", pd.Series(dtype=str)) == "positive_extremum").sum()) if len(landmarks) else 0,
        "n_negative_extrema": int((landmarks.get("landmark_type", pd.Series(dtype=str)) == "negative_extremum").sum()) if len(landmarks) else 0,
        "landmark_nearest_vsh_md_median": float(np.nanmedian(covered["nearest_vsh_event_abs_md"])) if len(covered) else float("nan"),
        "landmark_nearest_vsh_md_p90": float(np.nanpercentile(covered["nearest_vsh_event_abs_md"], 90)) if len(covered) else float("nan"),
    }
    if len(covered):
        for w in cfg.match_windows_md:
            row[f"landmark_covered_{int(w)}ft_frac"] = float((covered["nearest_vsh_event_abs_md"].to_numpy(float) <= float(w)).mean())
            for typ in ["anchor_crossing", "positive_extremum", "negative_extremum"]:
                g = covered.loc[covered["landmark_type"].eq(typ)]
                row[f"{typ}_covered_{int(w)}ft_frac"] = float((g["nearest_vsh_event_abs_md"].to_numpy(float) <= float(w)).mean()) if len(g) else float("nan")
    return row


def plot_well(
    well: str,
    seq: pd.DataFrame,
    events: pd.DataFrame,
    landmarks: pd.DataFrame,
    covered: pd.DataFrame,
    summary: dict[str, Any],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
    md = seq["MD"].to_numpy(float)

    ax = axes[0]
    ax.plot(md, seq["GR"].to_numpy(float), color="0.75", lw=0.6, label="GR")
    ax.plot(md, seq["GR_smooth"].to_numpy(float), color="black", lw=0.9, label="GR smooth")
    for role, color in ROLE_COLORS.items():
        g = events.loc[events["topology_role"].eq(role)] if "topology_role" in events else pd.DataFrame()
        if len(g):
            ax.scatter(g["MD"], g["GR_smooth"], s=28, color=color, edgecolors="white", linewidths=0.5, label=role, zorder=3)
    ax.set_ylabel("GR")
    ax.legend(loc="best", ncol=5, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[1]
    ax.plot(md, seq["Vsh_used"].to_numpy(float), color="0.70", lw=0.6, label="Vsh")
    ax.plot(md, seq["Vsh_smooth"].to_numpy(float), color="black", lw=0.9, label="Vsh smooth")
    peaks = events.loc[events["event_type"].eq("peak")]
    troughs = events.loc[events["event_type"].eq("trough")]
    if len(peaks):
        ax.scatter(peaks["MD"], peaks["Vsh_smooth"], color="tab:red", s=22, label="Vsh peak", zorder=3)
    if len(troughs):
        ax.scatter(troughs["MD"], troughs["Vsh_smooth"], color="tab:blue", s=22, label="Vsh trough", zorder=3)
    ax.set_ylabel("Vsh")
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[2]
    ax.plot(md, seq["delta_tvt_anchor"].to_numpy(float), color="0.65", lw=0.7, label="TVT-anchor")
    ax.plot(md, seq["delta_smooth"].to_numpy(float), color="black", lw=1.1, label="delta smooth")
    ax.axhline(0.0, color="0.25", lw=0.8)
    for typ, color in ROLE_COLORS.items():
        if typ == "neutral":
            continue
        g = landmarks.loc[landmarks["landmark_type"].eq(typ)] if len(landmarks) else pd.DataFrame()
        if len(g):
            ax.scatter(g["MD"], g["delta_smooth"], color=color, s=42, marker="D", edgecolors="black", linewidths=0.4, label=typ, zorder=4)
    if len(covered):
        missed = covered.loc[covered["nearest_vsh_event_abs_md"] > 50.0]
        if len(missed):
            ax.scatter(missed["MD"], missed["delta_smooth"], facecolors="none", edgecolors="black", s=90, linewidths=1.1, label="landmark >50ft from Vsh event", zorder=5)
    ax.set_ylabel("TVT-anchor")
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[3]
    ax.plot(md, seq["TVT"].to_numpy(float), color="black", lw=1.0, label="TVT true")
    ax.plot(md, seq["anchor_tvt"].to_numpy(float), color="tab:green", lw=0.9, ls="--", label="anchor hold")
    if len(events):
        ax.scatter(events["MD"], events["TVT"], c=[ROLE_COLORS.get(x, "0.55") for x in events["topology_role"]], s=22, label="Vsh events", zorder=3)
    ax.set_ylabel("TVT")
    ax.set_xlabel("MD")
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    title = (
        f"{well}: anchor topology by Vsh events | anchor RMSE={summary['anchor_rmse']:.2f} ft | "
        f"landmark coverage <=25ft={summary.get('landmark_covered_25ft_frac', np.nan):.2f}"
    )
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    path = out_dir / f"{well}_anchor_topology_events.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def analyze_one_well(well: str, cfg: CFG, out_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    vsh_cfg = VshCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=cfg.wells,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
        plot_known=cfg.plot_known,
    )
    points, vsh_summary = analyze_well(well, vsh_cfg)
    seq = build_sequence(points, vsh_summary, cfg)
    landmarks = build_topology_landmarks(seq, cfg)
    events = build_vsh_events(seq, vsh_summary, cfg)
    events = assign_nearest_landmarks(events, landmarks, match_window_md=25.0)
    covered = landmark_coverage(landmarks, events)
    seq.to_csv(out_dir / f"{well}_sequence.csv", index=False)
    events.to_csv(out_dir / f"{well}_vsh_events.csv", index=False)
    landmarks.to_csv(out_dir / f"{well}_topology_landmarks.csv", index=False)
    covered.to_csv(out_dir / f"{well}_landmark_coverage.csv", index=False)
    row = summarize(well, vsh_summary, seq, events, landmarks, covered, cfg)
    fig = plot_well(well, seq, events, landmarks, covered, row, out_dir)
    return row, [fig]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--local-half-width-md", type=float, default=CFG.local_half_width_md)
    parser.add_argument("--anchor-ref-trailing-width-md", type=float, default=CFG.anchor_ref_trailing_width_md)
    parser.add_argument("--typewell-ref-half-width-tvt", type=float, default=CFG.typewell_ref_half_width_tvt)
    parser.add_argument("--vsh-col", default=CFG.vsh_col)
    parser.add_argument("--vsh-smooth-half-width-md", type=float, default=CFG.vsh_smooth_half_width_md)
    parser.add_argument("--gr-smooth-half-width-md", type=float, default=CFG.gr_smooth_half_width_md)
    parser.add_argument("--delta-smooth-half-width-md", type=float, default=CFG.delta_smooth_half_width_md)
    parser.add_argument("--min-vsh-event-separation-md", type=float, default=CFG.min_vsh_event_separation_md)
    parser.add_argument("--min-delta-event-separation-md", type=float, default=CFG.min_delta_event_separation_md)
    parser.add_argument("--crossing-eps-ft", type=float, default=CFG.crossing_eps_ft)
    parser.add_argument("--extremum-min-abs-delta-ft", type=float, default=CFG.extremum_min_abs_delta_ft)
    parser.add_argument("--plot-known", action="store_true")
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        wells=args.wells,
        local_half_width_md=args.local_half_width_md,
        anchor_ref_trailing_width_md=args.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=args.typewell_ref_half_width_tvt,
        vsh_col=args.vsh_col,
        vsh_smooth_half_width_md=args.vsh_smooth_half_width_md,
        gr_smooth_half_width_md=args.gr_smooth_half_width_md,
        delta_smooth_half_width_md=args.delta_smooth_half_width_md,
        min_vsh_event_separation_md=args.min_vsh_event_separation_md,
        min_delta_event_separation_md=args.min_delta_event_separation_md,
        crossing_eps_ft=args.crossing_eps_ft,
        extremum_min_abs_delta_ft=args.extremum_min_abs_delta_ft,
        plot_known=bool(args.plot_known),
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = choose_wells(cfg)
    (out_dir / "config.json").write_text(
        json.dumps({**asdict(cfg), "resolved_wells": wells}, indent=2),
        encoding="utf-8",
    )

    rows = []
    figs: list[Path] = []
    for well in wells:
        row, well_figs = analyze_one_well(well, cfg, out_dir)
        rows.append(row)
        figs.extend(well_figs)
        print(f"[anchor-topology] {well}")
        print(pd.Series(row).to_string())

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "anchor_topology_event_summary.csv", index=False)
    report = [
        "# Anchor Topology Events",
        "",
        "This diagnostic checks whether Vsh/GR events cover structural landmarks of `TVT-anchor`: anchor crossings, positive extrema, and negative extrema.",
        "",
        "```csv",
        summary.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report += [f"- `{p.as_posix()}`" for p in figs]
    (out_dir / "anchor_topology_event_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[anchor-topology] wrote {out_dir}")


if __name__ == "__main__":
    main()
