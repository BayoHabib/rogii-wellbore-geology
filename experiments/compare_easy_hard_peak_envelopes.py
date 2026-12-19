"""Compare peak/valley envelope dynamics on easy vs hard wells.

Easy/hard is defined diagnostically on train wells:

- easy: eval TVT stays close to the last known TVT_input anchor;
- hard: eval TVT moves far away from that anchor.

For the selected wells we compare:

- upper peak envelope P(MD);
- lower valley envelope V(MD);
- cycle center C(MD);
- cycle amplitude A(MD);
- anchor-relative variations dP, dV, dC, dA.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from validate_gr_cycle_state_dynamics import CFG as CycleCFG, build_cycle_state, load_index  # noqa: E402


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/easy_hard_peak_envelopes"
    smooth_half_width_md: float = 2.0
    min_extrema_distance_md: float = 20.0
    event_smooth: int = 9
    interval_steps_md: str = "50,100,200"
    interval_start_stride_md: float = 50.0
    min_eval_rows: int = 500
    top_candidates: int = 10


def robust_slope(md: np.ndarray, y: np.ndarray) -> float:
    md = np.asarray(md, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(md) & np.isfinite(y)
    if int(m.sum()) < 3:
        return np.nan
    x = md[m] - np.nanmedian(md[m])
    yy = y[m]
    try:
        return float(np.polyfit(x, yy, deg=1)[0])
    except Exception:
        return np.nan


def curve_stats(md: np.ndarray, values: np.ndarray, anchor_value: float, mask: np.ndarray, prefix: str) -> dict[str, Any]:
    vals = np.asarray(values, dtype=float)[mask]
    mdv = np.asarray(md, dtype=float)[mask]
    d = vals - float(anchor_value)
    return {
        f"{prefix}_anchor": float(anchor_value),
        f"{prefix}_eval_median": float(np.nanmedian(vals)),
        f"{prefix}_d_median": float(np.nanmedian(d)),
        f"{prefix}_d_mean": float(np.nanmean(d)),
        f"{prefix}_d_p05": float(np.nanquantile(d, 0.05)),
        f"{prefix}_d_p95": float(np.nanquantile(d, 0.95)),
        f"{prefix}_d_range_p95_p05": float(np.nanquantile(d, 0.95) - np.nanquantile(d, 0.05)),
        f"{prefix}_d_std": float(np.nanstd(d)),
        f"{prefix}_slope_per_md": robust_slope(mdv, d),
    }


def summarize_well(path: Path, cfg: CFG) -> tuple[dict[str, Any] | None, dict[str, np.ndarray] | None]:
    cycle_cfg = CycleCFG(
        npz_root=cfg.npz_root,
        split=cfg.split,
        out_dir=cfg.out_dir,
        smooth_half_width_md=cfg.smooth_half_width_md,
        min_extrema_distance_md=cfg.min_extrema_distance_md,
        event_smooth=cfg.event_smooth,
        interval_steps_md=cfg.interval_steps_md,
        interval_start_stride_md=cfg.interval_start_stride_md,
        top_wells=0,
    )
    rows, meta, arr = build_cycle_state(path, cycle_cfg)
    if meta is None or arr is None:
        return None, None
    md = arr["md"].astype(float)
    tvt = arr["tvt"].astype(float)
    tvt_input = arr["tvt_input"].astype(float)
    eval_mask = arr["eval_mask"].astype(bool)
    P = arr["P"].astype(float)
    V = arr["V"].astype(float)
    C = arr["C"].astype(float)
    A = arr["A"].astype(float)
    anchor_idx = int(meta["anchor_idx"])
    anchor_tvt = float(meta["anchor_tvt"])
    mask = eval_mask & np.isfinite(tvt) & np.isfinite(P) & np.isfinite(V) & np.isfinite(C) & np.isfinite(A)
    if int(mask.sum()) < cfg.min_eval_rows:
        return None, None

    delta = tvt[mask] - anchor_tvt
    known_mask = np.isfinite(tvt_input)
    rec: dict[str, Any] = {
        "well": str(meta["well"]),
        "n_rows": int(len(md)),
        "n_eval": int(mask.sum()),
        "anchor_idx": anchor_idx,
        "anchor_md": float(md[anchor_idx]),
        "anchor_tvt": anchor_tvt,
        "eval_md_start": float(np.nanmin(md[mask])),
        "eval_md_end": float(np.nanmax(md[mask])),
        "eval_md_span": float(np.nanmax(md[mask]) - np.nanmin(md[mask])),
        "delta_tvt_median": float(np.nanmedian(delta)),
        "delta_tvt_mean": float(np.nanmean(delta)),
        "delta_tvt_abs_median": float(np.nanmedian(np.abs(delta))),
        "delta_tvt_abs_p90": float(np.nanquantile(np.abs(delta), 0.90)),
        "delta_tvt_abs_p95": float(np.nanquantile(np.abs(delta), 0.95)),
        "delta_tvt_abs_max": float(np.nanmax(np.abs(delta))),
        "delta_tvt_slope_per_md": robust_slope(md[mask], delta),
        "n_known_input": int(known_mask.sum()),
        "n_peaks": int(meta.get("n_peaks", 0)),
        "n_valleys": int(meta.get("n_valleys", 0)),
    }
    rec.update(curve_stats(md, P, float(P[anchor_idx]), mask, "P"))
    rec.update(curve_stats(md, V, float(V[anchor_idx]), mask, "V"))
    rec.update(curve_stats(md, C, float(C[anchor_idx]), mask, "C"))
    rec.update(curve_stats(md, A, float(A[anchor_idx]), mask, "A"))
    rec["corr_delta_tvt_dP"] = float(pd.Series(delta).corr(pd.Series(P[mask] - P[anchor_idx]), method="pearson"))
    rec["corr_delta_tvt_dV"] = float(pd.Series(delta).corr(pd.Series(V[mask] - V[anchor_idx]), method="pearson"))
    rec["corr_delta_tvt_dC"] = float(pd.Series(delta).corr(pd.Series(C[mask] - C[anchor_idx]), method="pearson"))
    rec["corr_delta_tvt_dA"] = float(pd.Series(delta).corr(pd.Series(A[mask] - A[anchor_idx]), method="pearson"))
    return rec, arr


def select_wells(summary: pd.DataFrame, cfg: CFG) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    ranked = summary.sort_values("delta_tvt_abs_p95").reset_index(drop=True)
    easy_candidates = ranked.head(cfg.top_candidates).copy()
    hard_candidates = ranked.tail(cfg.top_candidates).sort_values("delta_tvt_abs_p95", ascending=False).copy()
    easy = easy_candidates.iloc[0]
    hard = hard_candidates.iloc[0]
    return easy_candidates, hard_candidates, easy, hard


def plot_well(arr: dict[str, np.ndarray], rec: pd.Series, label: str, out_dir: Path) -> Path:
    md = arr["md"].astype(float)
    gr = arr["gr"].astype(float)
    gr_smooth = arr["gr_smooth"].astype(float)
    tvt = arr["tvt"].astype(float)
    tvt_input = arr["tvt_input"].astype(float)
    eval_mask = arr["eval_mask"].astype(bool)
    peaks = arr["peaks"]
    valleys = arr["valleys"]
    P = arr["P"].astype(float)
    V = arr["V"].astype(float)
    C = arr["C"].astype(float)
    A = arr["A"].astype(float)
    anchor_idx = int(rec["anchor_idx"])
    anchor_tvt = float(rec["anchor_tvt"])
    P0 = float(P[anchor_idx])
    V0 = float(V[anchor_idx])
    C0 = float(C[anchor_idx])
    A0 = float(A[anchor_idx])

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True, gridspec_kw={"height_ratios": [1.2, 0.85, 0.9, 0.9]})
    for ax in axes:
        if eval_mask.any():
            ax.axvspan(float(np.nanmin(md[eval_mask])), float(np.nanmax(md[eval_mask])), color="0.90", alpha=0.5)
        ax.axvline(float(md[anchor_idx]), color="tab:green", lw=1.2, linestyle="--")

    ax = axes[0]
    ax.plot(md, gr, color="0.82", lw=0.8, label="GR_h")
    ax.plot(md, gr_smooth, color="0.15", lw=1.0, label="GR_smooth")
    ax.plot(md, P, color="tab:red", lw=1.5, label="P upper peaks")
    ax.plot(md, V, color="tab:blue", lw=1.5, label="V lower valleys")
    ax.plot(md, C, color="tab:purple", lw=1.0, label="C center")
    ax.scatter(md[peaks], gr_smooth[peaks], s=10, color="tab:red", alpha=0.7)
    ax.scatter(md[valleys], gr_smooth[valleys], s=10, color="tab:blue", alpha=0.7)
    ax.set_ylabel("GR")
    ax.set_title(f"{label}: {rec['well']} | abs_p95(TVT-anchor)={rec['delta_tvt_abs_p95']:.2f} ft")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(md, tvt - anchor_tvt, color="black", lw=1.2, label="TVT-anchor")
    ax.plot(md, tvt_input - anchor_tvt, color="tab:green", lw=1.0, alpha=0.85, label="TVT_input-anchor")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_ylabel("dTVT")
    ax.legend(loc="upper right")

    ax = axes[2]
    ax.plot(md, P - P0, color="tab:red", lw=1.2, label="P-P_anchor")
    ax.plot(md, V - V0, color="tab:blue", lw=1.2, label="V-V_anchor")
    ax.plot(md, C - C0, color="tab:purple", lw=1.0, label="C-C_anchor")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_ylabel("dGR envelopes")
    ax.legend(loc="upper right")

    ax = axes[3]
    ax.plot(md, A - A0, color="tab:orange", lw=1.2, label="A-A_anchor")
    ax.plot(md, (P - P0) - (V - V0), color="tab:brown", lw=1.0, alpha=0.8, label="dP-dV")
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xlabel("MD")
    ax.set_ylabel("amplitude")
    ax.legend(loc="upper right")

    p = out_dir / f"{label.lower()}_{rec['well']}_peak_envelopes.png"
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def plot_comparison(summary_rows: pd.DataFrame, easy: pd.Series, hard: pd.Series, out_dir: Path) -> Path:
    fields = [
        "delta_tvt_abs_p95",
        "P_d_range_p95_p05",
        "V_d_range_p95_p05",
        "C_d_range_p95_p05",
        "A_d_range_p95_p05",
        "P_d_std",
        "V_d_std",
        "A_d_std",
    ]
    comp = pd.DataFrame(
        {
            "metric": fields,
            "easy": [float(easy[f]) for f in fields],
            "hard": [float(hard[f]) for f in fields],
        }
    )
    x = np.arange(len(comp))
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - 0.18, comp["easy"], width=0.36, label=f"easy {easy['well']}")
    ax.bar(x + 0.18, comp["hard"], width=0.36, label=f"hard {hard['well']}")
    ax.set_xticks(x)
    ax.set_xticklabels(comp["metric"], rotation=35, ha="right")
    ax.set_title("Easy vs hard: TVT-anchor error and peak/valley envelope variation")
    ax.set_ylabel("value")
    ax.legend()
    p = out_dir / "easy_hard_metric_comparison.png"
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def write_report(cfg: CFG, easy_candidates: pd.DataFrame, hard_candidates: pd.DataFrame, selected: pd.DataFrame, fig_paths: list[Path], out_dir: Path) -> None:
    lines = []
    lines.append("# Easy vs hard peak/valley envelope comparison\n")
    lines.append("## Goal\n")
    lines.append("Compare wells where `TVT_true` stays close to the anchor against wells where it diverges strongly, then measure how the upper peak envelope `P` and lower valley envelope `V` vary in eval.\n")
    lines.append("## Configuration\n")
    for k, v in asdict(cfg).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    lines.append("## Selected wells\n")
    cols = [
        "case",
        "well",
        "n_eval",
        "delta_tvt_abs_p95",
        "delta_tvt_abs_max",
        "P_d_range_p95_p05",
        "V_d_range_p95_p05",
        "C_d_range_p95_p05",
        "A_d_range_p95_p05",
        "P_d_std",
        "V_d_std",
        "A_d_std",
        "corr_delta_tvt_dP",
        "corr_delta_tvt_dV",
        "corr_delta_tvt_dA",
    ]
    lines.append("```csv\n" + selected[cols].to_csv(index=False) + "```")
    lines.append("")
    lines.append("## Easy candidates\n")
    lines.append("```csv\n" + easy_candidates[["well", "n_eval", "delta_tvt_abs_p95", "delta_tvt_abs_max", "P_d_range_p95_p05", "V_d_range_p95_p05", "A_d_range_p95_p05"]].to_csv(index=False) + "```")
    lines.append("")
    lines.append("## Hard candidates\n")
    lines.append("```csv\n" + hard_candidates[["well", "n_eval", "delta_tvt_abs_p95", "delta_tvt_abs_max", "P_d_range_p95_p05", "V_d_range_p95_p05", "A_d_range_p95_p05"]].to_csv(index=False) + "```")
    lines.append("")
    lines.append("## Figures\n")
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    lines.append("")
    lines.append("## Reading\n")
    lines.append("If the hypothesis is visible, hard wells should show larger and/or more structured anchor-relative variation in `P` and `V` than easy wells. The comparison does not prove causality; it checks whether the peak/valley state is at least aligned with the failure mode of anchor-only prediction.")
    (out_dir / "easy_hard_peak_envelope_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    parser.add_argument("--min-extrema-distance-md", type=float, default=CFG.min_extrema_distance_md)
    parser.add_argument("--event-smooth", type=int, default=CFG.event_smooth)
    parser.add_argument("--interval-steps-md", default=CFG.interval_steps_md)
    parser.add_argument("--interval-start-stride-md", type=float, default=CFG.interval_start_stride_md)
    parser.add_argument("--min-eval-rows", type=int, default=CFG.min_eval_rows)
    parser.add_argument("--top-candidates", type=int, default=CFG.top_candidates)
    args = parser.parse_args()
    cfg = CFG(
        npz_root=args.npz_root,
        split=args.split,
        out_dir=args.out_dir,
        smooth_half_width_md=args.smooth_half_width_md,
        min_extrema_distance_md=args.min_extrema_distance_md,
        event_smooth=args.event_smooth,
        interval_steps_md=args.interval_steps_md,
        interval_start_stride_md=args.interval_start_stride_md,
        min_eval_rows=args.min_eval_rows,
        top_candidates=args.top_candidates,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    records = []
    arrays = {}
    for path in load_index(Path(cfg.npz_root), cfg.split):
        rec, arr = summarize_well(path, cfg)
        if rec is None or arr is None:
            continue
        records.append(rec)
        arrays[str(rec["well"])] = arr

    summary = pd.DataFrame(records).sort_values("delta_tvt_abs_p95").reset_index(drop=True)
    summary.to_csv(out_dir / "easy_hard_all_well_summary.csv", index=False)
    easy_candidates, hard_candidates, easy, hard = select_wells(summary, cfg)
    selected = pd.DataFrame([easy, hard]).copy()
    selected["case"] = ["easy", "hard"]
    # Move case first.
    selected = selected[["case"] + [c for c in selected.columns if c != "case"]]
    selected.to_csv(out_dir / "easy_hard_selected_wells.csv", index=False)
    easy_candidates.to_csv(out_dir / "easy_candidates.csv", index=False)
    hard_candidates.to_csv(out_dir / "hard_candidates.csv", index=False)

    fig_paths = [
        plot_well(arrays[str(easy["well"])], easy, "easy", out_dir),
        plot_well(arrays[str(hard["well"])], hard, "hard", out_dir),
        plot_comparison(summary, easy, hard, out_dir),
    ]
    (out_dir / "figures.txt").write_text("\n".join(str(p) for p in fig_paths), encoding="utf-8")
    write_report(cfg, easy_candidates, hard_candidates, selected, fig_paths, out_dir)

    print(f"[easy-hard] wrote {out_dir}")
    print(selected[[
        "case",
        "well",
        "n_eval",
        "delta_tvt_abs_p95",
        "delta_tvt_abs_max",
        "P_d_range_p95_p05",
        "V_d_range_p95_p05",
        "A_d_range_p95_p05",
        "corr_delta_tvt_dP",
        "corr_delta_tvt_dV",
        "corr_delta_tvt_dA",
    ]].to_string(index=False))
    print(f"[easy-hard] report {out_dir / 'easy_hard_peak_envelope_report.md'}")


if __name__ == "__main__":
    main()
