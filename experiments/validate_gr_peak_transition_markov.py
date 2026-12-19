"""Validate the peak-to-peak inverse Markov rule.

User hypothesis
---------------
Detect consecutive GR peak events p_k and p_{k+1}, where a peak is followed by
a descent and then the next significant rise.  The proposed local dynamics is:

    GR_peak_k > GR_peak_{k+1}  =>  TVT_k < TVT_{k+1}
    GR_peak_k < GR_peak_{k+1}  =>  TVT_k > TVT_{k+1}

Equivalently:

    sign(TVT_{k+1} - TVT_k) = -sign(GR_peak_{k+1} - GR_peak_k)

This script tests that rule directly, with explicit valley/rise filters between
consecutive retained peaks.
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

from validate_gr_peak_to_higher_peak_tvt import (  # noqa: E402
    CFG as PeakCFG,
    analyze_well,
    classify_region,
    load_index,
)


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/gr_peak_transition_markov"
    smooth_half_width_md: float = 2.0
    min_peak_distance_md: float = 20.0
    min_drop_gr: float = 2.0
    min_rise_gr: float = 2.0
    min_abs_peak_delta_gr: float = 0.0
    min_segment_md: float = 1.0
    max_segment_md: float = 2000.0
    top_wells: int = 12


def build_peak_transition_rows(path: Path, cfg: CFG) -> tuple[pd.DataFrame, dict[str, Any] | None, dict[str, np.ndarray] | None]:
    peak_cfg = PeakCFG(
        npz_root=cfg.npz_root,
        split=cfg.split,
        out_dir=cfg.out_dir,
        smooth_half_width_md=cfg.smooth_half_width_md,
        min_peak_distance_md=cfg.min_peak_distance_md,
        min_segment_md=cfg.min_segment_md,
        max_segment_md=cfg.max_segment_md,
        top_wells=cfg.top_wells,
    )
    _, meta, arr = analyze_well(path, peak_cfg)
    if meta is None or arr is None:
        return pd.DataFrame(), meta, arr

    well = str(meta["well"])
    md = arr["md"]
    gr = arr["gr"]
    gr_smooth = arr["gr_smooth"]
    tvt = arr["tvt"]
    tvt_input = arr["tvt_input"]
    peaks = arr["peaks"]
    first_eval_pos = int(meta["first_eval_pos"])
    anchor_idx = int(meta["anchor_idx"])
    anchor_tvt = float(meta["anchor_tvt"])

    records: list[dict[str, Any]] = []
    for pair_id, (a, b) in enumerate(zip(peaks[:-1], peaks[1:])):
        a = int(a)
        b = int(b)
        if b <= a:
            continue
        dmd = float(md[b] - md[a])
        if not np.isfinite(dmd) or dmd < cfg.min_segment_md or dmd > cfg.max_segment_md:
            continue

        seg = gr_smooth[a : b + 1]
        if len(seg) < 3 or not np.isfinite(seg).any():
            continue
        local_valley_offset = int(np.nanargmin(seg))
        valley_idx = a + local_valley_offset
        valley_gr = float(gr_smooth[valley_idx])
        peak_gr_a = float(gr_smooth[a])
        peak_gr_b = float(gr_smooth[b])
        drop_from_start = peak_gr_a - valley_gr
        rise_to_end = peak_gr_b - valley_gr
        dgr = peak_gr_b - peak_gr_a

        if drop_from_start < cfg.min_drop_gr or rise_to_end < cfg.min_rise_gr:
            continue
        if abs(dgr) < cfg.min_abs_peak_delta_gr:
            continue

        dtvt = float(tvt[b] - tvt[a])
        if not np.isfinite(dtvt):
            continue

        pred_sign = -np.sign(dgr)
        actual_sign = np.sign(dtvt)
        sign_match = bool(pred_sign == actual_sign) if actual_sign != 0 and pred_sign != 0 else False

        tvt_seg = tvt[a : b + 1]
        row_dtvt = np.diff(tvt_seg)
        row_ok = np.isfinite(row_dtvt)
        records.append(
            {
                "well": well,
                "pair_id": pair_id,
                "region": classify_region(a, b, first_eval_pos),
                "start_idx": a,
                "end_idx": b,
                "valley_idx": valley_idx,
                "n_rows": int(b - a + 1),
                "md_start": float(md[a]),
                "md_end": float(md[b]),
                "md_valley": float(md[valley_idx]),
                "dmd": dmd,
                "gr_start": float(gr[a]),
                "gr_end": float(gr[b]),
                "gr_smooth_start": peak_gr_a,
                "gr_smooth_end": peak_gr_b,
                "gr_smooth_valley": valley_gr,
                "dgr_peak": dgr,
                "drop_from_start": float(drop_from_start),
                "rise_to_end": float(rise_to_end),
                "min_drop_rise": float(min(drop_from_start, rise_to_end)),
                "tvt_start": float(tvt[a]),
                "tvt_end": float(tvt[b]),
                "dtvt": dtvt,
                "dtvt_per_md": dtvt / dmd,
                "predicted_dtvt_sign": float(pred_sign),
                "actual_dtvt_sign": float(actual_sign),
                "sign_match_raw": sign_match,
                "frac_row_dtvt_positive": float(np.mean(row_dtvt[row_ok] > 0)) if int(row_ok.sum()) else np.nan,
                "anchor_idx": anchor_idx,
                "anchor_tvt": anchor_tvt,
                "start_tvt_minus_anchor": float(tvt[a] - anchor_tvt),
                "end_tvt_minus_anchor": float(tvt[b] - anchor_tvt),
                "tvt_input_start": float(tvt_input[a]) if np.isfinite(tvt_input[a]) else np.nan,
                "tvt_input_end": float(tvt_input[b]) if np.isfinite(tvt_input[b]) else np.nan,
            }
        )

    return pd.DataFrame(records), meta, arr


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame()
    out: list[dict[str, Any]] = []
    for region, sub in rows.groupby("region"):
        for min_abs_dtvt in [0.0, 0.1, 0.5, 1.0, 2.0, 5.0]:
            s = sub[np.abs(sub["dtvt"]) >= min_abs_dtvt].copy()
            if s.empty:
                continue
            out.append(
                {
                    "region": region,
                    "min_abs_dtvt": min_abs_dtvt,
                    "n_pairs": int(len(s)),
                    "n_wells": int(s["well"].nunique()),
                    "sign_match_rate": float(s["sign_match_raw"].mean()),
                    "frac_dtvt_positive": float((s["dtvt"] > 0).mean()),
                    "frac_dgr_positive": float((s["dgr_peak"] > 0).mean()),
                    "median_dtvt": float(s["dtvt"].median()),
                    "median_dgr_peak": float(s["dgr_peak"].median()),
                    "median_dmd": float(s["dmd"].median()),
                    "median_min_drop_rise": float(s["min_drop_rise"].median()),
                }
            )
    return pd.DataFrame(out).sort_values(["region", "min_abs_dtvt"]).reset_index(drop=True)


def sensitivity(paths: list[Path], base_cfg: CFG, out_dir: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    grid = [
        (2.0, 2.0, 0.0),
        (5.0, 5.0, 0.0),
        (10.0, 10.0, 0.0),
        (5.0, 5.0, 2.0),
        (10.0, 10.0, 2.0),
        (10.0, 10.0, 5.0),
    ]
    for min_drop, min_rise, min_abs_dgr in grid:
        cfg = CFG(**{**asdict(base_cfg), "min_drop_gr": min_drop, "min_rise_gr": min_rise, "min_abs_peak_delta_gr": min_abs_dgr})
        all_rows: list[pd.DataFrame] = []
        for p in paths:
            df, _, _ = build_peak_transition_rows(p, cfg)
            if not df.empty:
                all_rows.append(df)
        df_all = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
        sm = summarize(df_all)
        if sm.empty:
            continue
        sm["min_drop_gr"] = min_drop
        sm["min_rise_gr"] = min_rise
        sm["min_abs_peak_delta_gr"] = min_abs_dgr
        rows.append(sm)
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out.to_csv(out_dir / "peak_transition_sensitivity_summary.csv", index=False)
    return out


def plot_global(rows: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    if rows.empty:
        return paths

    eval_rows = rows[rows["region"] == "eval"].copy()
    fig, ax = plt.subplots(figsize=(8, 6))
    if len(eval_rows):
        sc = ax.scatter(
            eval_rows["dgr_peak"],
            eval_rows["dtvt"],
            c=eval_rows["min_drop_rise"],
            s=8,
            alpha=0.35,
            cmap="viridis",
        )
        fig.colorbar(sc, ax=ax, label="min(drop from p_k, rise to p_{k+1})")
    ax.axhline(0, color="black", lw=1)
    ax.axvline(0, color="black", lw=1)
    ax.set_title("Eval peak transitions: dGR_peak vs dTVT")
    ax.set_xlabel("GR_peak_{k+1} - GR_peak_k")
    ax.set_ylabel("TVT_{k+1} - TVT_k")
    p = out_dir / "eval_dgr_peak_vs_dtvt.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(10, 5))
    for region, color in [("known", "tab:green"), ("mixed", "tab:orange"), ("eval", "tab:blue")]:
        sub = rows[rows["region"] == region]
        if sub.empty:
            continue
        ax.hist(sub["dtvt"].clip(-50, 50), bins=80, alpha=0.45, density=True, label=f"{region} n={len(sub)}", color=color)
    ax.axvline(0, color="black", lw=1)
    ax.set_title("Peak transition dTVT distribution")
    ax.set_xlabel("dTVT over peak-to-peak transition, clipped [-50, 50]")
    ax.set_ylabel("density")
    ax.legend()
    p = out_dir / "dtvt_distribution_by_region.png"
    fig.tight_layout()
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)
    return paths


def plot_well_examples(
    rows: pd.DataFrame,
    arrays: dict[str, dict[str, np.ndarray]],
    out_dir: Path,
    top_wells: int,
) -> list[Path]:
    paths: list[Path] = []
    if rows.empty:
        return paths
    ex_dir = out_dir / "well_examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    rank = (
        rows[rows["region"] == "eval"]
        .assign(miss=(~rows["sign_match_raw"]).astype(int))
        .groupby("well")
        .agg(n=("dtvt", "size"), acc=("sign_match_raw", "mean"), med_abs_dtvt=("dtvt", lambda x: float(np.median(np.abs(x)))))
        .reset_index()
    )
    if rank.empty:
        return paths
    rank["score"] = rank["n"] * rank["med_abs_dtvt"].clip(0, 10) * (1.0 + (0.5 - rank["acc"]).abs())
    selected = rank.sort_values("score", ascending=False)["well"].head(top_wells).tolist()

    for well in selected:
        arr = arrays.get(well)
        if arr is None:
            continue
        sub = rows[(rows["well"] == well) & (rows["region"] == "eval")].copy()
        if sub.empty:
            continue
        md = arr["md"]
        gr = arr["gr"]
        gr_smooth = arr["gr_smooth"]
        tvt = arr["tvt"]
        peaks = arr["peaks"]
        fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True, gridspec_kw={"height_ratios": [1.2, 1.0]})

        ax = axes[0]
        ax.plot(md, gr, color="0.75", lw=0.8, label="GR_h")
        ax.plot(md, gr_smooth, color="black", lw=1.1, label="GR_h smooth")
        ax.scatter(md[peaks], gr_smooth[peaks], s=16, color="tab:purple", label="retained peaks", zorder=3)
        for _, r in sub.iterrows():
            color = "tab:blue" if bool(r["sign_match_raw"]) else "tab:red"
            ax.axvspan(float(r["md_start"]), float(r["md_end"]), color=color, alpha=0.10)
            ax.plot(
                [float(r["md_start"]), float(r["md_valley"]), float(r["md_end"])],
                [float(r["gr_smooth_start"]), float(r["gr_smooth_valley"]), float(r["gr_smooth_end"])],
                color=color,
                lw=1.7,
                alpha=0.8,
            )
        ax.set_title(f"{well}: peak-transition Markov rule (blue match, red mismatch)")
        ax.set_ylabel("GR")
        ax.legend(loc="upper right")

        ax = axes[1]
        ax.plot(md, tvt, color="black", lw=1.2, label="TVT true")
        for _, r in sub.iterrows():
            color = "tab:blue" if bool(r["sign_match_raw"]) else "tab:red"
            ax.axvspan(float(r["md_start"]), float(r["md_end"]), color=color, alpha=0.10)
            ax.plot(
                [float(r["md_start"]), float(r["md_end"])],
                [float(r["tvt_start"]), float(r["tvt_end"])],
                color=color,
                lw=1.7,
                alpha=0.8,
            )
        ax.set_xlabel("MD")
        ax.set_ylabel("TVT")
        ax.legend(loc="upper right")
        p = ex_dir / f"{well}_peak_transition_markov.png"
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        paths.append(p)
    return paths


def write_report(cfg: CFG, summary: pd.DataFrame, sensitivity_df: pd.DataFrame, fig_paths: list[Path], out_dir: Path) -> None:
    lines: list[str] = []
    lines.append("# Peak-transition Markov validation\n")
    lines.append("## Formulation\n")
    lines.append("Consecutive retained GR peaks `p_k`, `p_{k+1}` are connected only if there is a significant valley between them.")
    lines.append("The rule under test is:\n")
    lines.append("- if `GR(p_k) > GR(p_{k+1})`, then `TVT(p_k) < TVT(p_{k+1})`")
    lines.append("- if `GR(p_k) < GR(p_{k+1})`, then `TVT(p_k) > TVT(p_{k+1})`\n")
    lines.append("Equivalent: `sign(dTVT) = -sign(dGR_peak)`.\n")
    lines.append("## Configuration\n")
    for k, v in asdict(cfg).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    lines.append("## Main summary\n")
    if summary.empty:
        lines.append("No rows.")
    else:
        lines.append("```csv\n" + summary.to_csv(index=False) + "```")
    lines.append("")
    lines.append("## Sensitivity summary\n")
    if sensitivity_df.empty:
        lines.append("No sensitivity rows.")
    else:
        keep = sensitivity_df[(sensitivity_df["region"] == "eval") & (sensitivity_df["min_abs_dtvt"].isin([0.0, 0.5, 1.0, 2.0]))].copy()
        lines.append("```csv\n" + keep.to_csv(index=False) + "```")
    lines.append("")
    lines.append("## Figures\n")
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    (out_dir / "peak_transition_markov_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    parser.add_argument("--min-peak-distance-md", type=float, default=CFG.min_peak_distance_md)
    parser.add_argument("--min-drop-gr", type=float, default=CFG.min_drop_gr)
    parser.add_argument("--min-rise-gr", type=float, default=CFG.min_rise_gr)
    parser.add_argument("--min-abs-peak-delta-gr", type=float, default=CFG.min_abs_peak_delta_gr)
    parser.add_argument("--min-segment-md", type=float, default=CFG.min_segment_md)
    parser.add_argument("--max-segment-md", type=float, default=CFG.max_segment_md)
    parser.add_argument("--top-wells", type=int, default=CFG.top_wells)
    parser.add_argument("--skip-sensitivity", action="store_true")
    args = parser.parse_args()
    cfg = CFG(
        npz_root=args.npz_root,
        split=args.split,
        out_dir=args.out_dir,
        smooth_half_width_md=args.smooth_half_width_md,
        min_peak_distance_md=args.min_peak_distance_md,
        min_drop_gr=args.min_drop_gr,
        min_rise_gr=args.min_rise_gr,
        min_abs_peak_delta_gr=args.min_abs_peak_delta_gr,
        min_segment_md=args.min_segment_md,
        max_segment_md=args.max_segment_md,
        top_wells=args.top_wells,
    )

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = load_index(Path(cfg.npz_root), cfg.split)
    all_rows: list[pd.DataFrame] = []
    metas: list[dict[str, Any]] = []
    arrays: dict[str, dict[str, np.ndarray]] = {}
    for path in paths:
        df, meta, arr = build_peak_transition_rows(path, cfg)
        if meta is not None:
            metas.append(meta)
        if arr is not None and meta is not None:
            arrays[str(meta["well"])] = arr
        if not df.empty:
            all_rows.append(df)

    rows = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()
    meta_df = pd.DataFrame(metas)
    summary = summarize(rows)
    sensitivity_df = pd.DataFrame() if args.skip_sensitivity else sensitivity(paths, cfg, out_dir)

    rows.to_csv(out_dir / "peak_transition_markov_rows.csv", index=False)
    meta_df.to_csv(out_dir / "peak_transition_markov_well_meta.csv", index=False)
    summary.to_csv(out_dir / "peak_transition_markov_summary.csv", index=False)

    fig_paths = plot_global(rows, out_dir)
    fig_paths.extend(plot_well_examples(rows, arrays, out_dir, cfg.top_wells))
    (out_dir / "figures.txt").write_text("\n".join(str(p) for p in fig_paths), encoding="utf-8")
    write_report(cfg, summary, sensitivity_df, fig_paths, out_dir)

    print(f"[peak-transition-markov] wrote {out_dir}")
    if not summary.empty:
        print(summary.to_string(index=False))
    print(f"[peak-transition-markov] report {out_dir / 'peak_transition_markov_report.md'}")


if __name__ == "__main__":
    main()
