"""Find wells where TVT oscillates around the anchor.

This diagnostic targets the genuinely difficult class described by the user:

    TVT does not simply drift away from the last known anchor and remain
    parallel; instead, TVT-anchor crosses back and forth around zero.

For selected wells, the script overlays:

- TVT-anchor;
- GR peak envelope P;
- GR valley envelope V;
- cycle center C;
- amplitude A.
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
    out_dir: str = "outputs/anchor_oscillating_wells"
    smooth_half_width_md: float = 2.0
    min_extrema_distance_md: float = 20.0
    event_smooth: int = 9
    interval_steps_md: str = "50,100,200"
    interval_start_stride_md: float = 50.0
    min_eval_rows: int = 500
    neutral_ft: float = 2.0
    top_wells: int = 12


def robust_slope(md: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(md) & np.isfinite(y)
    if int(m.sum()) < 3:
        return np.nan
    x = md[m] - np.nanmedian(md[m])
    try:
        return float(np.polyfit(x, y[m], deg=1)[0])
    except Exception:
        return np.nan


def count_sign_transitions(delta: np.ndarray, neutral_ft: float) -> tuple[int, int, int]:
    state = np.zeros(len(delta), dtype=np.int8)
    state[delta > neutral_ft] = 1
    state[delta < -neutral_ft] = -1
    nz = state[state != 0]
    if len(nz) == 0:
        return 0, 0, 0
    compressed = [int(nz[0])]
    for s in nz[1:]:
        if int(s) != compressed[-1]:
            compressed.append(int(s))
    transitions = int(sum(1 for a, b in zip(compressed[:-1], compressed[1:]) if a != b))
    pos_components = int(sum(1 for i, s in enumerate(compressed) if s == 1))
    neg_components = int(sum(1 for i, s in enumerate(compressed) if s == -1))
    return transitions, pos_components, neg_components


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
    _, meta, arr = build_cycle_state(path, cycle_cfg)
    if meta is None or arr is None:
        return None, None

    md = arr["md"].astype(float)
    tvt = arr["tvt"].astype(float)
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
    md_eval = md[mask]
    transitions, pos_components, neg_components = count_sign_transitions(delta, cfg.neutral_ft)
    frac_pos = float(np.mean(delta > cfg.neutral_ft))
    frac_neg = float(np.mean(delta < -cfg.neutral_ft))
    frac_neutral = float(np.mean(np.abs(delta) <= cfg.neutral_ft))
    pos_p90 = float(np.nanquantile(np.maximum(delta, 0.0), 0.90))
    neg_p90 = float(np.nanquantile(np.maximum(-delta, 0.0), 0.90))
    two_sided_amp = min(pos_p90, neg_p90)
    range_90 = float(np.nanquantile(delta, 0.95) - np.nanquantile(delta, 0.05))
    mean_bias = abs(float(np.nanmean(delta)))
    slope_abs = abs(robust_slope(md_eval, delta))
    balance = min(frac_pos, frac_neg)
    oscillation_score = transitions * two_sided_amp * (0.25 + balance) / (1.0 + 0.02 * mean_bias)

    rec: dict[str, Any] = {
        "well": str(meta["well"]),
        "n_eval": int(mask.sum()),
        "anchor_idx": anchor_idx,
        "anchor_md": float(md[anchor_idx]),
        "anchor_tvt": anchor_tvt,
        "eval_md_start": float(np.nanmin(md_eval)),
        "eval_md_end": float(np.nanmax(md_eval)),
        "eval_md_span": float(np.nanmax(md_eval) - np.nanmin(md_eval)),
        "delta_mean": float(np.nanmean(delta)),
        "delta_median": float(np.nanmedian(delta)),
        "delta_p05": float(np.nanquantile(delta, 0.05)),
        "delta_p95": float(np.nanquantile(delta, 0.95)),
        "delta_abs_p95": float(np.nanquantile(np.abs(delta), 0.95)),
        "delta_range_p95_p05": range_90,
        "delta_slope_per_md": robust_slope(md_eval, delta),
        "frac_pos": frac_pos,
        "frac_neg": frac_neg,
        "frac_neutral": frac_neutral,
        "sign_transitions": transitions,
        "pos_components": pos_components,
        "neg_components": neg_components,
        "two_sided_amp_p90": float(two_sided_amp),
        "oscillation_score": float(oscillation_score),
        "P_d_range": float(np.nanquantile(P[mask] - P[anchor_idx], 0.95) - np.nanquantile(P[mask] - P[anchor_idx], 0.05)),
        "V_d_range": float(np.nanquantile(V[mask] - V[anchor_idx], 0.95) - np.nanquantile(V[mask] - V[anchor_idx], 0.05)),
        "C_d_range": float(np.nanquantile(C[mask] - C[anchor_idx], 0.95) - np.nanquantile(C[mask] - C[anchor_idx], 0.05)),
        "A_d_range": float(np.nanquantile(A[mask] - A[anchor_idx], 0.95) - np.nanquantile(A[mask] - A[anchor_idx], 0.05)),
        "corr_delta_dP": float(pd.Series(delta).corr(pd.Series(P[mask] - P[anchor_idx]), method="pearson")),
        "corr_delta_dV": float(pd.Series(delta).corr(pd.Series(V[mask] - V[anchor_idx]), method="pearson")),
        "corr_delta_dC": float(pd.Series(delta).corr(pd.Series(C[mask] - C[anchor_idx]), method="pearson")),
        "corr_delta_dA": float(pd.Series(delta).corr(pd.Series(A[mask] - A[anchor_idx]), method="pearson")),
    }
    return rec, arr


def plot_well(arr: dict[str, np.ndarray], rec: pd.Series, rank: int, out_dir: Path) -> Path:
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
    P0, V0, C0, A0 = float(P[anchor_idx]), float(V[anchor_idx]), float(C[anchor_idx]), float(A[anchor_idx])

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True, gridspec_kw={"height_ratios": [1.15, 0.95, 0.9, 0.85]})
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
    ax.scatter(md[peaks], gr_smooth[peaks], s=9, color="tab:red", alpha=0.65)
    ax.scatter(md[valleys], gr_smooth[valleys], s=9, color="tab:blue", alpha=0.65)
    ax.set_ylabel("GR")
    ax.set_title(
        f"oscillating hard #{rank}: {rec['well']} | transitions={int(rec['sign_transitions'])}, "
        f"score={rec['oscillation_score']:.1f}"
    )
    ax.legend(loc="upper right")

    ax = axes[1]
    delta = tvt - anchor_tvt
    ax.plot(md, delta, color="black", lw=1.2, label="TVT-anchor")
    ax.plot(md, tvt_input - anchor_tvt, color="tab:green", lw=1.0, alpha=0.8, label="TVT_input-anchor")
    ax.axhline(0, color="0.25", lw=0.9)
    ax.axhline(float(rec.get("neutral_ft", 2.0)), color="0.55", lw=0.7, linestyle=":")
    ax.axhline(-float(rec.get("neutral_ft", 2.0)), color="0.55", lw=0.7, linestyle=":")
    ax.fill_between(md, 0, delta, where=delta >= 0, color="tab:red", alpha=0.10)
    ax.fill_between(md, 0, delta, where=delta < 0, color="tab:blue", alpha=0.10)
    ax.set_ylabel("dTVT")
    ax.legend(loc="upper right")

    ax = axes[2]
    ax.plot(md, P - P0, color="tab:red", lw=1.2, label="P-P_anchor")
    ax.plot(md, V - V0, color="tab:blue", lw=1.2, label="V-V_anchor")
    ax.plot(md, C - C0, color="tab:purple", lw=1.0, label="C-C_anchor")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_ylabel("dGR envelopes")
    ax.legend(loc="upper right")

    ax = axes[3]
    ax.plot(md, A - A0, color="tab:orange", lw=1.2, label="A-A_anchor")
    ax.plot(md, (P - P0) - (V - V0), color="tab:brown", lw=1.0, alpha=0.8, label="dP-dV")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_xlabel("MD")
    ax.set_ylabel("amplitude")
    ax.legend(loc="upper right")

    p = out_dir / f"oscillating_{rank:02d}_{rec['well']}.png"
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def plot_well_eval_zoom(arr: dict[str, np.ndarray], rec: pd.Series, rank: int, out_dir: Path) -> Path:
    md = arr["md"].astype(float)
    gr_smooth = arr["gr_smooth"].astype(float)
    tvt = arr["tvt"].astype(float)
    eval_mask = arr["eval_mask"].astype(bool)
    P = arr["P"].astype(float)
    V = arr["V"].astype(float)
    C = arr["C"].astype(float)
    A = arr["A"].astype(float)
    anchor_idx = int(rec["anchor_idx"])
    anchor_tvt = float(rec["anchor_tvt"])
    P0, V0, C0, A0 = float(P[anchor_idx]), float(V[anchor_idx]), float(C[anchor_idx]), float(A[anchor_idx])
    m = eval_mask & np.isfinite(tvt) & np.isfinite(P) & np.isfinite(V) & np.isfinite(C) & np.isfinite(A)
    if int(m.sum()) < 5:
        return plot_well(arr, rec, rank, out_dir)

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.0, 0.9, 0.8]})
    x = md[m]
    dtvt = tvt[m] - anchor_tvt

    ax = axes[0]
    ax.plot(x, gr_smooth[m], color="0.20", lw=1.0, label="GR_smooth")
    ax.plot(x, P[m], color="tab:red", lw=1.5, label="P upper peaks")
    ax.plot(x, V[m], color="tab:blue", lw=1.5, label="V lower valleys")
    ax.plot(x, C[m], color="tab:purple", lw=1.0, label="C center")
    ax.set_ylabel("GR")
    ax.set_title(
        f"eval zoom oscillating #{rank}: {rec['well']} | "
        f"p05={rec['delta_p05']:.1f}, p95={rec['delta_p95']:.1f}, transitions={int(rec['sign_transitions'])}"
    )
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(x, dtvt, color="black", lw=1.4, label="TVT-anchor")
    ax.axhline(0, color="0.15", lw=1.0)
    ax.axhline(float(rec.get("neutral_ft", 2.0)), color="0.55", lw=0.8, linestyle=":")
    ax.axhline(-float(rec.get("neutral_ft", 2.0)), color="0.55", lw=0.8, linestyle=":")
    ax.fill_between(x, 0, dtvt, where=dtvt >= 0, color="tab:red", alpha=0.16)
    ax.fill_between(x, 0, dtvt, where=dtvt < 0, color="tab:blue", alpha=0.16)
    ax.set_ylabel("TVT-anchor")
    ax.legend(loc="upper right")

    ax = axes[2]
    ax.plot(x, P[m] - P0, color="tab:red", lw=1.2, label="P-P_anchor")
    ax.plot(x, V[m] - V0, color="tab:blue", lw=1.2, label="V-V_anchor")
    ax.plot(x, C[m] - C0, color="tab:purple", lw=1.0, label="C-C_anchor")
    ax.axhline(0, color="0.15", lw=0.8)
    ax.set_ylabel("dGR envelopes")
    ax.legend(loc="upper right")

    ax = axes[3]
    ax.plot(x, A[m] - A0, color="tab:orange", lw=1.2, label="A-A_anchor")
    ax.axhline(0, color="0.15", lw=0.8)
    ax.set_xlabel("MD")
    ax.set_ylabel("dA")
    ax.legend(loc="upper right")

    p = out_dir / f"oscillating_{rank:02d}_{rec['well']}_eval_zoom.png"
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def write_report(cfg: CFG, selected: pd.DataFrame, fig_paths: list[Path], out_dir: Path) -> None:
    lines = []
    lines.append("# Anchor-oscillating hard wells\n")
    lines.append("## Definition\n")
    lines.append("A hard oscillating well has `TVT-anchor` visiting both positive and negative sides of the anchor with multiple sign transitions. A neutral band is ignored around zero to avoid counting noise.\n")
    lines.append("## Configuration\n")
    for k, v in asdict(cfg).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    cols = [
        "rank",
        "well",
        "n_eval",
        "sign_transitions",
        "pos_components",
        "neg_components",
        "frac_pos",
        "frac_neg",
        "frac_neutral",
        "delta_p05",
        "delta_p95",
        "delta_abs_p95",
        "delta_range_p95_p05",
        "two_sided_amp_p90",
        "oscillation_score",
        "P_d_range",
        "V_d_range",
        "C_d_range",
        "A_d_range",
        "corr_delta_dP",
        "corr_delta_dV",
        "corr_delta_dC",
        "corr_delta_dA",
    ]
    lines.append("## Selected wells\n")
    lines.append("```csv\n" + selected[cols].to_csv(index=False) + "```")
    lines.append("")
    lines.append("## Figures\n")
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    lines.append("")
    lines.append("## Reading\n")
    lines.append("These are closer to the difficult regime described by the user than monotone hard wells: the target is not simply shifted from the anchor; it repeatedly changes side. The useful diagnostic is whether `P/V/C/A` show coherent anchor-relative deformation around those sign changes.")
    (out_dir / "anchor_oscillating_wells_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    parser.add_argument("--min-extrema-distance-md", type=float, default=CFG.min_extrema_distance_md)
    parser.add_argument("--event-smooth", type=int, default=CFG.event_smooth)
    parser.add_argument("--neutral-ft", type=float, default=CFG.neutral_ft)
    parser.add_argument("--min-eval-rows", type=int, default=CFG.min_eval_rows)
    parser.add_argument("--top-wells", type=int, default=CFG.top_wells)
    args = parser.parse_args()
    cfg = CFG(
        npz_root=args.npz_root,
        split=args.split,
        out_dir=args.out_dir,
        smooth_half_width_md=args.smooth_half_width_md,
        min_extrema_distance_md=args.min_extrema_distance_md,
        event_smooth=args.event_smooth,
        neutral_ft=args.neutral_ft,
        min_eval_rows=args.min_eval_rows,
        top_wells=args.top_wells,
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
        rec["neutral_ft"] = cfg.neutral_ft
        records.append(rec)
        arrays[str(rec["well"])] = arr
    summary = pd.DataFrame(records)
    summary.to_csv(out_dir / "all_anchor_oscillation_summary.csv", index=False)

    # Require both sides to be meaningfully visited.
    candidates = summary[
        (summary["sign_transitions"] >= 2)
        & (summary["frac_pos"] >= 0.05)
        & (summary["frac_neg"] >= 0.05)
        & (summary["two_sided_amp_p90"] >= cfg.neutral_ft)
    ].copy()
    candidates = candidates.sort_values("oscillation_score", ascending=False).reset_index(drop=True)
    selected = candidates.head(cfg.top_wells).copy()
    selected.insert(0, "rank", np.arange(1, len(selected) + 1))
    selected.to_csv(out_dir / "selected_anchor_oscillating_wells.csv", index=False)

    fig_paths = []
    for _, row in selected.iterrows():
        fig_paths.append(plot_well(arrays[str(row["well"])], row, int(row["rank"]), out_dir))
        fig_paths.append(plot_well_eval_zoom(arrays[str(row["well"])], row, int(row["rank"]), out_dir))
    (out_dir / "figures.txt").write_text("\n".join(str(p) for p in fig_paths), encoding="utf-8")
    write_report(cfg, selected, fig_paths, out_dir)

    print(f"[anchor-oscillation] wrote {out_dir}")
    cols = [
        "rank",
        "well",
        "n_eval",
        "sign_transitions",
        "frac_pos",
        "frac_neg",
        "delta_p05",
        "delta_p95",
        "delta_abs_p95",
        "oscillation_score",
        "corr_delta_dP",
        "corr_delta_dV",
        "corr_delta_dA",
    ]
    print(selected[cols].to_string(index=False))
    print(f"[anchor-oscillation] report {out_dir / 'anchor_oscillating_wells_report.md'}")


if __name__ == "__main__":
    main()
