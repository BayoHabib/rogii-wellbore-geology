"""Visualize how Vsh smoothing scale changes event/topology detection.

This is a visual diagnostic, not a model.  It keeps the horizontal context:
`Vsh_linear` is the unclipped gamma-ray index produced by
`analyze_vsh_relative_anchor.py`, then this script overlays events detected at
several smoothing scales against the true topology of:

    delta(MD) = TVT(MD) - TVT_anchor

The intent is to see which events are erased by smoothing and which scales best
cover anchor crossings / extrema.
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

from analyze_anchor_topology_events import (
    ROLE_COLORS,
    assign_nearest_landmarks,
    build_topology_landmarks,
    landmark_coverage,
)
from analyze_vsh_dense_relative_rate import dense_turning_points, smooth_by_md
from analyze_vsh_relative_anchor import CFG as VshCFG
from analyze_vsh_relative_anchor import analyze_well, choose_auto_wells


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/vsh_multiscale_event_topology"
    wells: str = "auto"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    vsh_col: str = "Vsh_linear"
    scales_md: str = "0,1,2,4,8,16"
    gr_smooth_half_width_md: float = 2.0
    delta_smooth_half_width_md: float = 25.0
    min_event_separation_md: float = 5.0
    min_delta_event_separation_md: float = 50.0
    crossing_eps_ft: float = 1.0
    extremum_min_abs_delta_ft: float = 2.0
    match_window_md: float = 25.0
    plot_known: bool = False


def parse_scales(text: str) -> list[float]:
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    if not out:
        raise ValueError("empty scales")
    return sorted(set(out))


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
    seq["GR_smooth"] = smooth_by_md(md, seq["GR"].to_numpy(float), float(cfg.gr_smooth_half_width_md))
    seq["delta_smooth"] = smooth_by_md(
        md,
        seq["delta_tvt_anchor"].to_numpy(float),
        float(cfg.delta_smooth_half_width_md),
    )
    return seq


def event_spacing(events: pd.DataFrame) -> tuple[float, float]:
    if len(events) < 2:
        return float("nan"), float("nan")
    d = np.diff(np.sort(events["MD"].to_numpy(float)))
    return float(np.nanmedian(d)), float(np.nanpercentile(d, 90))


def detect_events_at_scale(
    seq: pd.DataFrame,
    landmarks: pd.DataFrame,
    scale_md: float,
    cfg: CFG,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    md = seq["MD"].to_numpy(float)
    raw = seq["Vsh_used"].to_numpy(float)
    signal = raw if float(scale_md) <= 0 else smooth_by_md(md, raw, float(scale_md))
    turning = dense_turning_points(md, signal, float(cfg.min_event_separation_md))
    rows = []
    for event_id, (seq_idx, typ) in enumerate(turning):
        row = seq.iloc[int(seq_idx)]
        rows.append(
            {
                "event_id": int(event_id),
                "scale_md": float(scale_md),
                "seq_idx": int(seq_idx),
                "row": int(row["row"]),
                "event_type": typ,
                "MD": float(row["MD"]),
                "GR": float(row["GR"]),
                "Vsh": float(row["Vsh_used"]),
                "Vsh_signal": float(signal[int(seq_idx)]),
                "TVT": float(row["TVT"]),
                "delta": float(row["delta_tvt_anchor"]),
                "delta_smooth": float(row["delta_smooth"]),
            }
        )
    events = pd.DataFrame(rows)
    events = assign_nearest_landmarks(events, landmarks, float(cfg.match_window_md))
    covered = landmark_coverage(landmarks, events)
    spacing_median, spacing_p90 = event_spacing(events)
    near = events["nearest_landmark_abs_md"].to_numpy(float) <= float(cfg.match_window_md) if len(events) else np.asarray([], dtype=bool)
    met: dict[str, Any] = {
        "scale_md": float(scale_md),
        "n_events": int(len(events)),
        "event_spacing_median": spacing_median,
        "event_spacing_p90": spacing_p90,
        "event_near_landmark_frac": float(near.mean()) if len(near) else float("nan"),
        "event_near_landmark_n": int(near.sum()) if len(near) else 0,
        "landmark_covered_10ft_frac": float((covered["nearest_vsh_event_abs_md"].to_numpy(float) <= 10.0).mean()) if len(covered) else float("nan"),
        "landmark_covered_25ft_frac": float((covered["nearest_vsh_event_abs_md"].to_numpy(float) <= 25.0).mean()) if len(covered) else float("nan"),
        "landmark_covered_50ft_frac": float((covered["nearest_vsh_event_abs_md"].to_numpy(float) <= 50.0).mean()) if len(covered) else float("nan"),
        "landmark_nearest_vsh_md_median": float(np.nanmedian(covered["nearest_vsh_event_abs_md"])) if len(covered) else float("nan"),
        "landmark_nearest_vsh_md_p90": float(np.nanpercentile(covered["nearest_vsh_event_abs_md"], 90)) if len(covered) else float("nan"),
    }
    for role in ["anchor_crossing", "positive_extremum", "negative_extremum", "neutral"]:
        met[f"n_events_{role}"] = int((events.get("topology_role", pd.Series(dtype=str)) == role).sum()) if len(events) else 0
    return events, covered, met


def plot_multiscale(
    well: str,
    seq: pd.DataFrame,
    landmarks: pd.DataFrame,
    events_by_scale: dict[float, pd.DataFrame],
    metrics: pd.DataFrame,
    cfg: CFG,
    out_dir: Path,
) -> Path:
    scales = list(events_by_scale.keys())
    fig, axes = plt.subplots(5, 1, figsize=(17, 14), sharex=False, gridspec_kw={"height_ratios": [1.0, 1.2, 1.0, 1.0, 1.4]})
    md = seq["MD"].to_numpy(float)
    md_xlim = (float(np.nanmin(md)), float(np.nanmax(md)))

    ax = axes[0]
    ax.plot(md, seq["GR"].to_numpy(float), color="0.75", lw=0.55, label="GR raw")
    ax.plot(md, seq["GR_smooth"].to_numpy(float), color="black", lw=0.9, label="GR smooth 2ft")
    ax.set_ylabel("GR")
    ax.set_xlim(md_xlim)
    ax.legend(loc="best", ncol=2, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[1]
    ax.plot(md, seq["Vsh_used"].to_numpy(float), color="0.78", lw=0.55, label="Vsh / IGR raw unclipped")
    colors = plt.cm.viridis(np.linspace(0.15, 0.9, max(len(scales), 2)))
    for color, scale in zip(colors, scales):
        if scale <= 0:
            continue
        sig = smooth_by_md(md, seq["Vsh_used"].to_numpy(float), float(scale))
        ax.plot(md, sig, lw=0.85, color=color, label=f"smooth {scale:g}ft")
    ax.axhline(0.0, color="0.5", lw=0.7, ls=":")
    ax.axhline(1.0, color="0.5", lw=0.7, ls=":")
    ax.set_ylabel("Vsh / IGR")
    ax.set_xlim(md_xlim)
    ax.legend(loc="best", ncol=5, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[2]
    ax.plot(md, seq["delta_tvt_anchor"].to_numpy(float), color="0.70", lw=0.65, label="TVT-anchor")
    ax.plot(md, seq["delta_smooth"].to_numpy(float), color="black", lw=1.0, label="delta smooth")
    ax.axhline(0.0, color="0.25", lw=0.8)
    for role, color in ROLE_COLORS.items():
        if role == "neutral":
            continue
        g = landmarks.loc[landmarks["landmark_type"].eq(role)] if len(landmarks) else pd.DataFrame()
        if len(g):
            ax.scatter(g["MD"], g["delta_smooth"], color=color, marker="D", s=38, edgecolors="black", linewidths=0.4, label=role, zorder=3)
    ax.set_ylabel("TVT-anchor")
    ax.set_xlim(md_xlim)
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[3]
    y_positions = {scale: i for i, scale in enumerate(scales)}
    for scale, events in events_by_scale.items():
        y = np.full(len(events), y_positions[scale], dtype=float)
        colors_role = [ROLE_COLORS.get(x, "0.55") for x in events["topology_role"]] if len(events) else []
        ax.scatter(events["MD"], y, s=16, c=colors_role, alpha=0.85)
    for _, lm in landmarks.iterrows():
        ax.axvline(float(lm["MD"]), color=ROLE_COLORS.get(str(lm["landmark_type"]), "0.3"), lw=0.75, alpha=0.35)
    ax.set_yticks([y_positions[s] for s in scales])
    ax.set_yticklabels([f"{s:g}ft" if s > 0 else "raw" for s in scales])
    ax.set_ylabel("event scale")
    ax.set_xlim(md_xlim)
    ax.set_title("event raster: colored only when close to a true topology landmark; gray = neutral/no role")
    ax.grid(alpha=0.18, axis="x")

    ax = axes[4]
    if len(metrics):
        ax.plot(metrics["scale_md"], metrics["landmark_covered_10ft_frac"], marker="o", label="landmarks covered <=10ft")
        ax.plot(metrics["scale_md"], metrics["landmark_covered_25ft_frac"], marker="o", label="landmarks covered <=25ft")
        ax.plot(metrics["scale_md"], metrics["event_near_landmark_frac"], marker="o", label="events near landmark <=25ft")
        ax2 = ax.twinx()
        ax2.plot(metrics["scale_md"], metrics["n_events"], marker="s", color="0.35", label="n_events")
        ax2.set_ylabel("n events")
        ax2.legend(loc="upper right", fontsize=8)
    ax.set_xlabel("Vsh smoothing half-width MD (ft), 0=raw")
    ax.set_ylabel("fraction")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.18)

    fig.suptitle(f"{well}: multiscale Vsh event topology audit", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    path = out_dir / f"{well}_vsh_multiscale_event_topology.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def analyze_one(well: str, cfg: CFG, out_dir: Path) -> tuple[pd.DataFrame, list[Path]]:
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
    points, summary = analyze_well(well, vsh_cfg)
    seq = build_sequence(points, summary, cfg)
    # Reuse the topology detector with this script's delta settings.
    from analyze_anchor_topology_events import CFG as TopologyCFG

    top_cfg = TopologyCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=cfg.wells,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
        vsh_col=cfg.vsh_col,
        delta_smooth_half_width_md=cfg.delta_smooth_half_width_md,
        min_delta_event_separation_md=cfg.min_delta_event_separation_md,
        crossing_eps_ft=cfg.crossing_eps_ft,
        extremum_min_abs_delta_ft=cfg.extremum_min_abs_delta_ft,
        plot_known=cfg.plot_known,
    )
    landmarks = build_topology_landmarks(seq, top_cfg)
    scales = parse_scales(cfg.scales_md)
    event_frames = []
    cover_frames = []
    rows = []
    events_by_scale: dict[float, pd.DataFrame] = {}
    for scale in scales:
        events, covered, met = detect_events_at_scale(seq, landmarks, scale, cfg)
        events["well"] = well
        covered["well"] = well
        covered["scale_md"] = float(scale)
        met["well"] = well
        rows.append(met)
        event_frames.append(events)
        cover_frames.append(covered)
        events_by_scale[scale] = events
    metrics = pd.DataFrame(rows)
    seq.to_csv(out_dir / f"{well}_sequence.csv", index=False)
    landmarks.to_csv(out_dir / f"{well}_topology_landmarks.csv", index=False)
    if event_frames:
        pd.concat(event_frames, ignore_index=True).to_csv(out_dir / f"{well}_events_by_scale.csv", index=False)
    if cover_frames:
        pd.concat(cover_frames, ignore_index=True).to_csv(out_dir / f"{well}_landmark_coverage_by_scale.csv", index=False)
    metrics.to_csv(out_dir / f"{well}_scale_metrics.csv", index=False)
    fig = plot_multiscale(well, seq, landmarks, events_by_scale, metrics, cfg, out_dir)
    return metrics, [fig]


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
    parser.add_argument("--scales-md", default=CFG.scales_md)
    parser.add_argument("--gr-smooth-half-width-md", type=float, default=CFG.gr_smooth_half_width_md)
    parser.add_argument("--delta-smooth-half-width-md", type=float, default=CFG.delta_smooth_half_width_md)
    parser.add_argument("--min-event-separation-md", type=float, default=CFG.min_event_separation_md)
    parser.add_argument("--min-delta-event-separation-md", type=float, default=CFG.min_delta_event_separation_md)
    parser.add_argument("--crossing-eps-ft", type=float, default=CFG.crossing_eps_ft)
    parser.add_argument("--extremum-min-abs-delta-ft", type=float, default=CFG.extremum_min_abs_delta_ft)
    parser.add_argument("--match-window-md", type=float, default=CFG.match_window_md)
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
        scales_md=args.scales_md,
        gr_smooth_half_width_md=args.gr_smooth_half_width_md,
        delta_smooth_half_width_md=args.delta_smooth_half_width_md,
        min_event_separation_md=args.min_event_separation_md,
        min_delta_event_separation_md=args.min_delta_event_separation_md,
        crossing_eps_ft=args.crossing_eps_ft,
        extremum_min_abs_delta_ft=args.extremum_min_abs_delta_ft,
        match_window_md=args.match_window_md,
        plot_known=bool(args.plot_known),
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = choose_wells(cfg)
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "resolved_wells": wells}, indent=2), encoding="utf-8")

    all_metrics = []
    figs: list[Path] = []
    for well in wells:
        metrics, well_figs = analyze_one(well, cfg, out_dir)
        all_metrics.append(metrics)
        figs.extend(well_figs)
        print(f"[vsh-multiscale] {well}")
        print(metrics.to_string(index=False))
    summary = pd.concat(all_metrics, ignore_index=True) if all_metrics else pd.DataFrame()
    summary.to_csv(out_dir / "multiscale_event_topology_summary.csv", index=False)
    report = [
        "# Vsh Multiscale Event Topology",
        "",
        "Visual audit of unclipped Vsh/IGR events at multiple smoothing scales against `TVT-anchor` topology.",
        "",
        "```csv",
        summary.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report += [f"- `{p.as_posix()}`" for p in figs]
    (out_dir / "vsh_multiscale_event_topology_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[vsh-multiscale] wrote {out_dir}")


if __name__ == "__main__":
    main()
