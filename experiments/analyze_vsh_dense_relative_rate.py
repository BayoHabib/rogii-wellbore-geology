"""Dense Vsh turning-point dynamics with relative TVT rate target.

Current hypothesis:

    TVT_k = TVT_{k-1} + relative_rate(Vsh_{k-1}, Vsh_k) * TVT_{k-1}

This means the target is not dTVT itself but:

    relative_rate_k = (TVT_k - TVT_{k-1}) / TVT_{k-1}

The script deliberately keeps dense Vsh turning points. It does not discard
small peaks by a swing threshold because the hypothesis says every peak can
carry incremental information.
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
    out_dir: str = "outputs/vsh_dense_relative_rate"
    wells: str = "auto"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    smooth_half_width_md: float = 3.0
    min_event_separation_md: float = 1.0
    eps_vsh: float = 1e-3


def rolling_window_from_md(md: np.ndarray, half_width_md: float) -> int:
    finite = np.asarray(md, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) > 2:
        step = float(np.nanmedian(np.diff(np.sort(finite))))
    else:
        step = 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    if half_width_md <= 0:
        return 1
    win = max(3, int(round((2.0 * float(half_width_md)) / step)) + 1)
    if win % 2 == 0:
        win += 1
    return win


def smooth_by_md(md: np.ndarray, y: np.ndarray, half_width_md: float) -> np.ndarray:
    win = rolling_window_from_md(md, half_width_md)
    if win <= 1:
        return np.asarray(y, dtype=float)
    min_periods = max(3, win // 5)
    out = pd.Series(y).rolling(win, center=True, min_periods=min_periods).median().to_numpy(float)
    m = np.isfinite(out)
    if int(m.sum()) < 2:
        return np.asarray(y, dtype=float)
    return np.interp(md, md[m], out[m], left=out[m][0], right=out[m][-1])


def fill_zero_signs(sign: np.ndarray) -> np.ndarray:
    sign = np.asarray(sign, dtype=float).copy()
    if len(sign) == 0:
        return sign
    finite = np.isfinite(sign)
    sign[~finite] = 0.0
    nonzero = np.flatnonzero(sign != 0)
    if len(nonzero) == 0:
        return sign
    sign[: nonzero[0]] = sign[nonzero[0]]
    for i in range(nonzero[0] + 1, len(sign)):
        if sign[i] == 0:
            sign[i] = sign[i - 1]
    return sign


def dense_turning_points(md: np.ndarray, y: np.ndarray, min_separation_md: float) -> list[tuple[int, str]]:
    """Return all local turning points after smoothing/plateau compression."""

    md = np.asarray(md, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.flatnonzero(np.isfinite(md) & np.isfinite(y))
    if len(valid) < 3:
        return [(int(i), "event") for i in valid]
    dy = np.diff(y[valid])
    sign = fill_zero_signs(np.sign(dy))
    events: list[tuple[int, str]] = [(int(valid[0]), "start")]
    last_md = float(md[valid[0]])
    for j in range(1, len(sign)):
        prev_s = sign[j - 1]
        cur_s = sign[j]
        if prev_s > 0 and cur_s < 0:
            idx = int(valid[j])
            typ = "peak"
        elif prev_s < 0 and cur_s > 0:
            idx = int(valid[j])
            typ = "trough"
        else:
            continue
        if float(md[idx] - last_md) >= float(min_separation_md):
            events.append((idx, typ))
            last_md = float(md[idx])
    end = int(valid[-1])
    if end != events[-1][0] and float(md[end] - last_md) >= float(min_separation_md):
        events.append((end, "end"))
    return events


def build_dense_tables(points: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> tuple[pd.DataFrame, pd.DataFrame]:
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
                "Vsh_p50": float(summary["anchor_ref_vsh_p50"]),
                "dVsh_p50_ref": 0.0,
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
                    "Vsh_p50",
                    "dVsh_p50_ref",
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

    turning = dense_turning_points(md, vsh_smooth, float(cfg.min_event_separation_md))
    rows = []
    for event_id, (seq_idx, typ) in enumerate(turning):
        row = seq.iloc[int(seq_idx)]
        rows.append(
            {
                "well": summary["well"],
                "event_id": event_id,
                "seq_idx": int(seq_idx),
                "row": int(row["row"]),
                "event_type": typ,
                "MD": float(row["MD"]),
                "TVT": float(row["TVT"]),
                "delta_tvt_anchor": float(row["delta_tvt_anchor"]),
                "Vsh": float(row["Vsh_p50_smooth"]),
                "dVsh_ref": float(row["dVsh_p50_ref_smooth"]),
            }
        )
    events = pd.DataFrame(rows)
    trans_rows = []
    for i in range(1, len(events)):
        prev = events.iloc[i - 1]
        cur = events.iloc[i]
        prev_v = float(prev["Vsh"])
        cur_v = float(cur["Vsh"])
        prev_tvt = float(prev["TVT"])
        cur_tvt = float(cur["TVT"])
        dmd = float(cur["MD"] - prev["MD"])
        dtvt = cur_tvt - prev_tvt
        denom = max(abs(prev_tvt), 1e-6)
        d_vsh = cur_v - prev_v
        rel_vsh_change = d_vsh / max(abs(prev_v), float(cfg.eps_vsh))
        shale_drop_frac = (prev_v - cur_v) / max(abs(prev_v), float(cfg.eps_vsh))
        trans_rows.append(
            {
                "well": summary["well"],
                "transition_id": i - 1,
                "prev_event_type": str(prev["event_type"]),
                "event_type": str(cur["event_type"]),
                "prev_MD": float(prev["MD"]),
                "MD": float(cur["MD"]),
                "dMD": dmd,
                "prev_TVT": prev_tvt,
                "TVT": cur_tvt,
                "dTVT": dtvt,
                "relative_rate": dtvt / denom,
                "relative_rate_per10k": 10000.0 * dtvt / denom,
                "prev_Vsh": prev_v,
                "Vsh": cur_v,
                "dVsh": d_vsh,
                "minus_dVsh": -d_vsh,
                "relative_vsh_change": rel_vsh_change,
                "shale_drop_frac": shale_drop_frac,
                "log_vsh_ratio": float(np.log((cur_v + cfg.eps_vsh) / (prev_v + cfg.eps_vsh))),
                "log_prev_over_cur": float(np.log((prev_v + cfg.eps_vsh) / (cur_v + cfg.eps_vsh))),
                "prev_delta_tvt_anchor": float(prev["delta_tvt_anchor"]),
                "delta_tvt_anchor": float(cur["delta_tvt_anchor"]),
            }
        )
    transitions = pd.DataFrame(trans_rows)
    return events, transitions


def safe_corr(df: pd.DataFrame, x: str, y: str) -> float:
    if x not in df.columns or y not in df.columns:
        return float("nan")
    xv = df[x].to_numpy(float)
    yv = df[y].to_numpy(float)
    m = np.isfinite(xv) & np.isfinite(yv)
    if int(m.sum()) < 3:
        return float("nan")
    return float(np.corrcoef(xv[m], yv[m])[0, 1])


def summarize(summary: dict[str, Any], events: pd.DataFrame, transitions: pd.DataFrame) -> dict[str, Any]:
    target = "relative_rate_per10k"
    signs = np.sign(transitions["relative_rate"].to_numpy(float)) if len(transitions) else np.array([])
    sign_rule = np.sign(transitions["shale_drop_frac"].to_numpy(float)) if len(transitions) else np.array([])
    valid = (signs != 0) & (sign_rule != 0) & np.isfinite(signs) & np.isfinite(sign_rule)
    return {
        "well": summary["well"],
        "anchor_rmse": float(summary["eval_tvt_anchor_rmse"]),
        "delta_tvt_p05": float(summary["eval_delta_tvt_p05"]),
        "delta_tvt_p95": float(summary["eval_delta_tvt_p95"]),
        "n_events": int(len(events)),
        "n_transitions": int(len(transitions)),
        "relative_rate_per10k_p05": float(np.nanpercentile(transitions[target], 5)) if len(transitions) else float("nan"),
        "relative_rate_per10k_p95": float(np.nanpercentile(transitions[target], 95)) if len(transitions) else float("nan"),
        "corr_minus_dVsh_relrate": safe_corr(transitions, "minus_dVsh", target),
        "corr_shale_drop_frac_relrate": safe_corr(transitions, "shale_drop_frac", target),
        "corr_log_prev_over_cur_relrate": safe_corr(transitions, "log_prev_over_cur", target),
        "sign_accuracy_shale_drop": float((signs[valid] == sign_rule[valid]).mean()) if int(valid.sum()) else float("nan"),
        "median_abs_dTVT": float(np.nanmedian(np.abs(transitions["dTVT"]))) if len(transitions) else float("nan"),
    }


def plot_dynamics(points: pd.DataFrame, events: pd.DataFrame, transitions: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> Path:
    well = str(summary["well"])
    p = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    fig, axes = plt.subplots(5, 1, figsize=(15, 13), sharex=True)

    ax = axes[0]
    ax.plot(p["MD"], p["Vsh_p50"], color="0.65", lw=0.8, label="local Vsh p50")
    ax.plot(events["MD"], events["Vsh"], color="black", marker="o", ms=2.2, lw=0.9, label="dense turning points")
    peaks = events.loc[events["event_type"].eq("peak")]
    troughs = events.loc[events["event_type"].eq("trough")]
    ax.scatter(peaks["MD"], peaks["Vsh"], color="tab:red", s=18, label="peaks", zorder=3)
    ax.scatter(troughs["MD"], troughs["Vsh"], color="tab:blue", s=18, label="troughs", zorder=3)
    ax.axhline(float(summary["anchor_ref_vsh_p50"]), color="tab:green", ls="--", lw=0.9, label="anchor Vsh p50")
    ax.set_ylabel("Vsh")
    ax.set_title(f"{well}: dense Vsh dynamics | target=(TVT_k-TVT_k-1)/TVT_k-1")
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[1]
    ax.plot(p["MD"], p["delta_tvt_anchor"], color="black", lw=1.0, label="TVT-anchor")
    ax.scatter(events["MD"], events["delta_tvt_anchor"], color="tab:purple", s=16, label="event TVT-anchor", zorder=3)
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_ylabel("TVT-anchor")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[2]
    if len(transitions):
        mid = 0.5 * (transitions["prev_MD"].to_numpy(float) + transitions["MD"].to_numpy(float))
        ax.plot(mid, transitions["relative_rate_per10k"], color="tab:gray", lw=1.0, marker="o", ms=2.2, label="10000 * relative TVT rate")
        ax.plot(mid, 100.0 * transitions["shale_drop_frac"], color="tab:red", lw=0.85, alpha=0.8, label="100 * shale drop fraction")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_ylabel("relative transition")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[3]
    if len(transitions):
        mid = 0.5 * (transitions["prev_MD"].to_numpy(float) + transitions["MD"].to_numpy(float))
        ax.bar(mid, transitions["dTVT"], width=np.maximum(1.0, 0.7 * transitions["dMD"].to_numpy(float)), color="tab:gray", alpha=0.4, label="dTVT")
        ax.plot(mid, 100.0 * transitions["minus_dVsh"], color="tab:red", lw=0.8, label="-100*dVsh")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_ylabel("absolute transition")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[4]
    ax.plot(p["MD"], 100.0 * p["dVsh_p50_ref"], color="tab:green", lw=0.8, label="100*dVsh_p50_ref")
    ax.scatter(events["MD"], 100.0 * events["dVsh_ref"], color="black", s=14, label="events", zorder=3)
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_ylabel("dVsh points")
    ax.set_xlabel("MD")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    fig.tight_layout()
    out = out_dir / f"{well}_dense_relative_rate.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_scatter(transitions: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> Path | None:
    if len(transitions) < 3:
        return None
    well = str(summary["well"])
    specs = [
        ("minus_dVsh", "-dVsh"),
        ("shale_drop_frac", "(Vsh_prev - Vsh_cur)/Vsh_prev"),
        ("log_prev_over_cur", "log(Vsh_prev/Vsh_cur)"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)
    y = transitions["relative_rate_per10k"].to_numpy(float)
    for ax, (col, label) in zip(axs, specs):
        x = transitions[col].to_numpy(float)
        ax.scatter(x, y, s=20, c=transitions["MD"], cmap="viridis", alpha=0.8)
        m = np.isfinite(x) & np.isfinite(y)
        if int(m.sum()) >= 3:
            corr = float(np.corrcoef(x[m], y[m])[0, 1])
            lo, hi = np.nanpercentile(x[m], [2, 98])
            xx = np.linspace(lo, hi, 100)
            z = np.polyfit(x[m], y[m], 1)
            ax.plot(xx, z[0] * xx + z[1], color="red", lw=1.1, label=f"corr={corr:.2f}")
            ax.legend(loc="best")
        ax.axhline(0, color="0.25", lw=0.8)
        ax.axvline(0, color="0.25", lw=0.8)
        ax.set_xlabel(label)
        ax.grid(alpha=0.18)
    axs[0].set_ylabel("10000 * (TVT_k - TVT_prev) / TVT_prev")
    fig.suptitle(f"{well}: relative_rate(Vsh_prev,Vsh_cur)")
    fig.tight_layout()
    out = out_dir / f"{well}_dense_relative_rate_scatter.png"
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
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    parser.add_argument("--min-event-separation-md", type=float, default=CFG.min_event_separation_md)
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        wells=args.wells,
        local_half_width_md=args.local_half_width_md,
        anchor_ref_trailing_width_md=args.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=args.typewell_ref_half_width_tvt,
        smooth_half_width_md=args.smooth_half_width_md,
        min_event_separation_md=args.min_event_separation_md,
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
    figs = []
    for well in wells:
        points, vsh_summary = analyze_well(well, vsh_cfg)
        events, transitions = build_dense_tables(points, vsh_summary, cfg)
        events.to_csv(out_dir / f"{well}_dense_events.csv", index=False)
        transitions.to_csv(out_dir / f"{well}_dense_relative_rate_transitions.csv", index=False)
        row = summarize(vsh_summary, events, transitions)
        summaries.append(row)
        all_events.append(events)
        all_transitions.append(transitions)
        if len(events):
            figs.append(plot_dynamics(points, events, transitions, vsh_summary, out_dir))
        sc = plot_scatter(transitions, vsh_summary, out_dir)
        if sc is not None:
            figs.append(sc)
        print(f"[dense-rate] {well}")
        print(pd.Series(row).to_string())

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "dense_relative_rate_summary.csv", index=False)
    if all_events:
        pd.concat(all_events, ignore_index=True).to_csv(out_dir / "all_dense_events.csv", index=False)
    if all_transitions:
        pd.concat(all_transitions, ignore_index=True).to_csv(out_dir / "all_dense_relative_rate_transitions.csv", index=False)
    report = [
        "# Dense Vsh Relative Rate",
        "",
        "```csv",
        summary_df.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report += [f"- `{p.as_posix()}`" for p in figs]
    (out_dir / "dense_relative_rate_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[dense-rate] wrote {out_dir}")


if __name__ == "__main__":
    main()
