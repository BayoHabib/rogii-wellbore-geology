"""Analyze Markov-like Vsh event transitions relative to the anchor.

The hypothesis is not pointwise:

    TVT-anchor != f(Vsh_t)

Instead, the current TVT evolution depends on the previous event and the next
event in the shale-content sequence:

    Delta TVT_k ~= f(event_{k-1}, event_k)

This script builds a simple zigzag event sequence from local Vsh p50, then
audits:

1. all consecutive event transitions,
2. consecutive peak-to-peak transitions.

For peaks, it tests the specific sign rule:

    if peak_k > peak_{k+1}, TVT should increase between the peaks.

Equivalently:

    sign(Delta TVT_peak) == sign(-(Delta Vsh_peak)).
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

from analyze_vsh_relative_anchor import CFG as VshCFG
from analyze_vsh_relative_anchor import analyze_well, choose_auto_wells


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/vsh_event_transitions"
    wells: str = "auto"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    min_vsh_swing: float = 0.08
    min_event_separation_md: float = 30.0
    smooth_half_width_md: float = 10.0


def rolling_window_from_md(md: np.ndarray, half_width_md: float) -> int:
    finite = np.asarray(md, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) > 2:
        step = float(np.nanmedian(np.diff(np.sort(finite))))
    else:
        step = 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    win = max(3, int(round((2.0 * float(half_width_md)) / step)) + 1)
    if win % 2 == 0:
        win += 1
    return win


def smooth_by_md(md: np.ndarray, y: np.ndarray, half_width_md: float) -> np.ndarray:
    win = rolling_window_from_md(md, half_width_md)
    min_periods = max(3, win // 5)
    out = pd.Series(y).rolling(win, center=True, min_periods=min_periods).median()
    out = out.rolling(win, center=True, min_periods=min_periods).mean().to_numpy(float)
    m = np.isfinite(out)
    if int(m.sum()) < 2:
        return np.asarray(y, dtype=float)
    return np.interp(md, md[m], out[m], left=out[m][0], right=out[m][-1])


def zigzag_events(
    md: np.ndarray,
    y: np.ndarray,
    min_swing: float,
    min_separation_md: float,
) -> list[tuple[int, str]]:
    """Return significant alternating extrema from a 1D series.

    The method is deliberately simple and inspectable. It tracks a candidate
    high and low and commits an event only after a reversal of at least
    min_swing. A minimum MD separation removes micro-events.
    """

    md = np.asarray(md, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.flatnonzero(np.isfinite(md) & np.isfinite(y))
    if len(valid) == 0:
        return []
    start = int(valid[0])
    events: list[tuple[int, str]] = [(start, "start")]
    cand_high = start
    cand_low = start
    direction = 0

    def far_enough(idx: int) -> bool:
        return abs(float(md[idx] - md[events[-1][0]])) >= float(min_separation_md)

    for idx in valid[1:]:
        idx = int(idx)
        if y[idx] >= y[cand_high]:
            cand_high = idx
        if y[idx] <= y[cand_low]:
            cand_low = idx

        if direction >= 0:
            if y[cand_high] - y[idx] >= min_swing:
                if far_enough(cand_high):
                    events.append((int(cand_high), "peak"))
                direction = -1
                cand_low = idx
        if direction <= 0:
            if y[idx] - y[cand_low] >= min_swing:
                if far_enough(cand_low):
                    events.append((int(cand_low), "trough"))
                direction = 1
                cand_high = idx

    end = int(valid[-1])
    if end != events[-1][0] and far_enough(end):
        events.append((end, "end"))

    # Remove consecutive same-type extrema by keeping the more extreme one.
    cleaned: list[tuple[int, str]] = []
    for idx, typ in events:
        if not cleaned or typ in {"start", "end"} or cleaned[-1][1] in {"start", "end"} or typ != cleaned[-1][1]:
            cleaned.append((idx, typ))
            continue
        prev_idx, prev_typ = cleaned[-1]
        if typ == "peak" and y[idx] > y[prev_idx]:
            cleaned[-1] = (idx, typ)
        elif typ == "trough" and y[idx] < y[prev_idx]:
            cleaned[-1] = (idx, typ)
    return cleaned


def build_event_tables(points: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> tuple[pd.DataFrame, pd.DataFrame]:
    eval_points = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    if eval_points.empty:
        return pd.DataFrame(), pd.DataFrame()
    anchor_row = pd.DataFrame(
        [
            {
                "row": int(summary["anchor_idx"]),
                "MD": float(summary["anchor_md"]),
                "TVT": float(summary["anchor_tvt"]),
                "delta_tvt_anchor": 0.0,
                "dVsh_p50_ref": 0.0,
                "Vsh_p50": float(summary["anchor_ref_vsh_p50"]),
                "event_type": "anchor",
            }
        ]
    )
    seq = pd.concat(
        [
            anchor_row,
            eval_points[
                [
                    "row",
                    "MD",
                    "TVT",
                    "delta_tvt_anchor",
                    "dVsh_p50_ref",
                    "Vsh_p50",
                ]
            ].assign(event_type="candidate"),
        ],
        ignore_index=True,
    )
    seq = seq.sort_values("MD").drop_duplicates("MD", keep="last").reset_index(drop=True)
    md = seq["MD"].to_numpy(float)
    vsh = seq["Vsh_p50"].to_numpy(float)
    vsh_smooth = smooth_by_md(md, vsh, float(cfg.smooth_half_width_md))
    seq["Vsh_p50_smooth"] = vsh_smooth
    seq["dVsh_p50_ref_smooth"] = vsh_smooth - float(summary["anchor_ref_vsh_p50"])

    raw_events = zigzag_events(
        md=md,
        y=vsh_smooth,
        min_swing=float(cfg.min_vsh_swing),
        min_separation_md=float(cfg.min_event_separation_md),
    )
    if len(raw_events) < 2:
        return pd.DataFrame(), pd.DataFrame()
    event_rows = []
    for event_id, (seq_idx, typ) in enumerate(raw_events):
        row = seq.iloc[int(seq_idx)]
        event_rows.append(
            {
                "well": summary["well"],
                "event_id": event_id,
                "seq_idx": int(seq_idx),
                "row": int(row["row"]),
                "event_type": typ,
                "MD": float(row["MD"]),
                "TVT": float(row["TVT"]),
                "delta_tvt_anchor": float(row["delta_tvt_anchor"]),
                "Vsh_p50": float(row["Vsh_p50"]),
                "Vsh_p50_smooth": float(row["Vsh_p50_smooth"]),
                "dVsh_p50_ref": float(row["dVsh_p50_ref"]),
                "dVsh_p50_ref_smooth": float(row["dVsh_p50_ref_smooth"]),
            }
        )
    events = pd.DataFrame(event_rows)

    transitions = []
    for i in range(1, len(events)):
        prev = events.iloc[i - 1]
        cur = events.iloc[i]
        lo = int(min(prev["seq_idx"], cur["seq_idx"]))
        hi = int(max(prev["seq_idx"], cur["seq_idx"]))
        seg = seq.iloc[lo : hi + 1]
        seg_md = seg["MD"].to_numpy(float)
        seg_dvsh = seg["dVsh_p50_ref_smooth"].to_numpy(float)
        area = float(np.trapezoid(seg_dvsh, seg_md)) if len(seg) >= 2 else 0.0
        area_abs = float(np.trapezoid(np.abs(seg_dvsh), seg_md)) if len(seg) >= 2 else 0.0
        dmd = float(cur["MD"] - prev["MD"])
        dtvt = float(cur["TVT"] - prev["TVT"])
        dvsh = float(cur["Vsh_p50_smooth"] - prev["Vsh_p50_smooth"])
        transitions.append(
            {
                "well": summary["well"],
                "transition_id": i - 1,
                "prev_event_type": prev["event_type"],
                "event_type": cur["event_type"],
                "prev_MD": float(prev["MD"]),
                "MD": float(cur["MD"]),
                "dMD": dmd,
                "prev_TVT": float(prev["TVT"]),
                "TVT": float(cur["TVT"]),
                "dTVT": dtvt,
                "dTVT_per_MD": dtvt / dmd if dmd > 0 else np.nan,
                "prev_Vsh": float(prev["Vsh_p50_smooth"]),
                "Vsh": float(cur["Vsh_p50_smooth"]),
                "dVsh": dvsh,
                "minus_dVsh": -dvsh,
                "prev_delta_tvt_anchor": float(prev["delta_tvt_anchor"]),
                "delta_tvt_anchor": float(cur["delta_tvt_anchor"]),
                "area_dVsh": area,
                "area_abs_dVsh": area_abs,
                "segment_vsh_min": float(np.nanmin(seg["Vsh_p50_smooth"])),
                "segment_vsh_max": float(np.nanmax(seg["Vsh_p50_smooth"])),
                "segment_vsh_width": float(np.nanmax(seg["Vsh_p50_smooth"]) - np.nanmin(seg["Vsh_p50_smooth"])),
            }
        )
    transitions_df = pd.DataFrame(transitions)
    return events, transitions_df


def peak_pair_table(events: pd.DataFrame) -> pd.DataFrame:
    peaks = events.loc[events["event_type"].eq("peak")].copy().reset_index(drop=True)
    rows = []
    for i in range(1, len(peaks)):
        prev = peaks.iloc[i - 1]
        cur = peaks.iloc[i]
        dmd = float(cur["MD"] - prev["MD"])
        dtvt = float(cur["TVT"] - prev["TVT"])
        dvsh = float(cur["Vsh_p50_smooth"] - prev["Vsh_p50_smooth"])
        rows.append(
            {
                "well": cur["well"],
                "peak_pair_id": i - 1,
                "prev_MD": float(prev["MD"]),
                "MD": float(cur["MD"]),
                "dMD": dmd,
                "prev_peak_vsh": float(prev["Vsh_p50_smooth"]),
                "peak_vsh": float(cur["Vsh_p50_smooth"]),
                "dPeakVsh": dvsh,
                "minus_dPeakVsh": -dvsh,
                "prev_TVT": float(prev["TVT"]),
                "TVT": float(cur["TVT"]),
                "dTVT": dtvt,
                "rule_correct": bool(np.sign(dtvt) == np.sign(-dvsh)) if abs(dtvt) > 1e-9 and abs(dvsh) > 1e-9 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def safe_corr(a: pd.Series, b: pd.Series) -> float:
    m = np.isfinite(a.to_numpy(float)) & np.isfinite(b.to_numpy(float))
    if int(m.sum()) < 3:
        return float("nan")
    return float(np.corrcoef(a.to_numpy(float)[m], b.to_numpy(float)[m])[0, 1])


def summarize(well: str, summary: dict[str, Any], events: pd.DataFrame, transitions: pd.DataFrame, peaks: pd.DataFrame) -> dict[str, Any]:
    return {
        "well": well,
        "anchor_rmse": float(summary["eval_tvt_anchor_rmse"]),
        "delta_tvt_p05": float(summary["eval_delta_tvt_p05"]),
        "delta_tvt_p95": float(summary["eval_delta_tvt_p95"]),
        "n_events": int(len(events)),
        "n_transitions": int(len(transitions)),
        "n_peak_pairs": int(len(peaks)),
        "corr_transition_minus_dVsh_dTVT": safe_corr(transitions.get("minus_dVsh", pd.Series(dtype=float)), transitions.get("dTVT", pd.Series(dtype=float))),
        "corr_transition_area_dVsh_dTVT": safe_corr(transitions.get("area_dVsh", pd.Series(dtype=float)), transitions.get("dTVT", pd.Series(dtype=float))),
        "corr_peak_minus_dVsh_dTVT": safe_corr(peaks.get("minus_dPeakVsh", pd.Series(dtype=float)), peaks.get("dTVT", pd.Series(dtype=float))),
        "peak_rule_accuracy": float(peaks["rule_correct"].mean()) if "rule_correct" in peaks and peaks["rule_correct"].notna().any() else float("nan"),
        "peak_abs_dTVT_median": float(np.nanmedian(np.abs(peaks["dTVT"]))) if "dTVT" in peaks and len(peaks) else float("nan"),
        "transition_abs_dTVT_median": float(np.nanmedian(np.abs(transitions["dTVT"]))) if "dTVT" in transitions and len(transitions) else float("nan"),
    }


def plot_events(points: pd.DataFrame, events: pd.DataFrame, transitions: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> Path:
    well = str(summary["well"])
    p = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)
    ax = axes[0]
    ax.plot(p["MD"], p["Vsh_p50"], color="0.65", lw=0.8, label="local Vsh p50")
    ax.plot(events["MD"], events["Vsh_p50_smooth"], color="black", lw=1.2, marker="o", ms=3, label="events")
    peaks = events.loc[events["event_type"].eq("peak")]
    troughs = events.loc[events["event_type"].eq("trough")]
    ax.scatter(peaks["MD"], peaks["Vsh_p50_smooth"], color="tab:red", s=30, label="peaks", zorder=3)
    ax.scatter(troughs["MD"], troughs["Vsh_p50_smooth"], color="tab:blue", s=30, label="troughs", zorder=3)
    ax.axhline(float(summary["anchor_ref_vsh_p50"]), color="tab:green", ls="--", lw=0.9, label="anchor Vsh p50")
    ax.set_ylabel("Vsh")
    ax.set_title(f"{well}: Vsh event transitions | anchor RMSE={summary['eval_tvt_anchor_rmse']:.2f} ft")
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[1]
    ax.plot(p["MD"], p["delta_tvt_anchor"], color="black", lw=1.0, label="TVT-anchor")
    ax.scatter(events["MD"], events["delta_tvt_anchor"], color="tab:purple", s=25, label="event TVT-anchor", zorder=3)
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_ylabel("TVT-anchor")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[2]
    if len(transitions):
        mid = 0.5 * (transitions["prev_MD"].to_numpy(float) + transitions["MD"].to_numpy(float))
        ax.bar(mid, transitions["dTVT"], width=np.maximum(5.0, 0.8 * transitions["dMD"].to_numpy(float)), color="tab:gray", alpha=0.45, label="dTVT event transition")
        ax.plot(mid, 100.0 * transitions["minus_dVsh"], color="tab:red", marker="o", ms=3, lw=1.0, label="-100*dVsh transition")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_ylabel("transition")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[3]
    ax.plot(p["MD"], p["dVsh_p50_ref"] * 100.0, color="tab:green", lw=0.8, label="100*dVsh_p50_ref")
    ax.scatter(events["MD"], events["dVsh_p50_ref_smooth"] * 100.0, color="black", s=22, label="events", zorder=3)
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_ylabel("dVsh points")
    ax.set_xlabel("MD")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    fig.tight_layout()
    out = out_dir / f"{well}_vsh_event_transitions.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_peak_scatter(peaks: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> Path | None:
    if len(peaks) < 2:
        return None
    well = str(summary["well"])
    fig, ax = plt.subplots(figsize=(7, 6))
    x = 100.0 * peaks["minus_dPeakVsh"].to_numpy(float)
    y = peaks["dTVT"].to_numpy(float)
    ax.scatter(x, y, s=34, c=peaks["MD"], cmap="viridis", alpha=0.85)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) > 2:
        corr = float(np.corrcoef(x[m], y[m])[0, 1])
        lo, hi = np.nanpercentile(x[m], [2, 98])
        xx = np.linspace(lo, hi, 100)
        z = np.polyfit(x[m], y[m], 1)
        ax.plot(xx, z[0] * xx + z[1], color="red", lw=1.2, label=f"corr={corr:.2f}")
        ax.legend(loc="best")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.axvline(0, color="0.25", lw=0.8)
    ax.set_xlabel("-100 * (peak Vsh current - peak Vsh previous)")
    ax.set_ylabel("TVT current peak - TVT previous peak")
    ax.set_title(f"{well}: peak-to-peak rule")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    out = out_dir / f"{well}_peak_transition_scatter.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--local-half-width-md", type=float, default=CFG.local_half_width_md)
    parser.add_argument("--anchor-ref-trailing-width-md", type=float, default=CFG.anchor_ref_trailing_width_md)
    parser.add_argument("--typewell-ref-half-width-tvt", type=float, default=CFG.typewell_ref_half_width_tvt)
    parser.add_argument("--min-vsh-swing", type=float, default=CFG.min_vsh_swing)
    parser.add_argument("--min-event-separation-md", type=float, default=CFG.min_event_separation_md)
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        wells=args.wells,
        local_half_width_md=args.local_half_width_md,
        anchor_ref_trailing_width_md=args.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=args.typewell_ref_half_width_tvt,
        min_vsh_swing=args.min_vsh_swing,
        min_event_separation_md=args.min_event_separation_md,
        smooth_half_width_md=args.smooth_half_width_md,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vsh_cfg = VshCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=cfg.wells,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
        plot_known=False,
    )
    wells = choose_auto_wells(vsh_cfg) if str(cfg.wells).lower() == "auto" else [w.strip() for w in str(cfg.wells).split(",") if w.strip()]
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "resolved_wells": wells}, indent=2), encoding="utf-8")

    summaries = []
    all_events = []
    all_transitions = []
    all_peaks = []
    figs = []
    for well in wells:
        points, vsh_summary = analyze_well(well, vsh_cfg)
        events, transitions = build_event_tables(points, vsh_summary, cfg)
        peaks = peak_pair_table(events) if len(events) else pd.DataFrame()
        events.to_csv(out_dir / f"{well}_events.csv", index=False)
        transitions.to_csv(out_dir / f"{well}_event_transitions.csv", index=False)
        peaks.to_csv(out_dir / f"{well}_peak_pairs.csv", index=False)
        if len(events):
            figs.append(plot_events(points, events, transitions, vsh_summary, out_dir))
        peak_fig = plot_peak_scatter(peaks, vsh_summary, out_dir)
        if peak_fig is not None:
            figs.append(peak_fig)
        row = summarize(well, vsh_summary, events, transitions, peaks)
        summaries.append(row)
        all_events.append(events)
        all_transitions.append(transitions)
        all_peaks.append(peaks)
        print(f"[vsh-events] {well}")
        print(pd.Series(row).to_string())

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "vsh_event_transition_summary.csv", index=False)
    if all_events:
        pd.concat(all_events, ignore_index=True).to_csv(out_dir / "all_events.csv", index=False)
    if all_transitions:
        pd.concat(all_transitions, ignore_index=True).to_csv(out_dir / "all_event_transitions.csv", index=False)
    if all_peaks:
        pd.concat(all_peaks, ignore_index=True).to_csv(out_dir / "all_peak_pairs.csv", index=False)
    report = [
        "# Vsh Event Transitions",
        "",
        "```csv",
        summary_df.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report += [f"- `{p.as_posix()}`" for p in figs]
    (out_dir / "vsh_event_transition_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[vsh-events] wrote {out_dir}")


if __name__ == "__main__":
    main()
