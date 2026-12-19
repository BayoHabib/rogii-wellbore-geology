"""Global (all-wells) audit of the anchor-relative Vsh interpretation.

Scales the 3-well pilots (analyze_vsh_relative_anchor.py,
analyze_vsh_event_transitions.py) to the full train set and answers, in one
run, the general questions:

    1. Does dVsh (Vsh relative to the anchor band) carry the SIGN of
       TVT-anchor, and up to what distance from the anchor?
    2. Does the ordinal peak rule (next Vsh peak higher => TVT decreases)
       hold in general or only on easy wells?
    3. Is the |dVsh| / Vsh-activity channel a general AMPLITUDE (risk)
       predictor even where the sign is lost?

Outputs are stratified by:
    - distance to anchor (MD bins);
    - well regime (easy/mid/hard terciles of anchor RMSE);
    - |delta| magnitude.

Everything is diagnostic-vs-truth (uses eval TVT), leak-irrelevant.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_vsh_event_transitions import CFG as EventCFG
from analyze_vsh_event_transitions import build_event_tables, peak_pair_table
from analyze_vsh_relative_anchor import CFG as VshCFG
from analyze_vsh_relative_anchor import analyze_well


DIST_BINS = [0.0, 150.0, 500.0, 1000.0, 2500.0, np.inf]
DIST_LABELS = ["0-150", "150-500", "500-1000", "1000-2500", "2500+"]


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/vsh_relative_anchor_global"
    max_wells: int = 0
    jobs: int = 8
    point_stride: int = 2
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    clean_q: float = 0.05
    shale_q: float = 0.95
    min_vsh_swing: float = 0.08
    min_event_separation_md: float = 30.0
    smooth_half_width_md: float = 10.0


def list_wells(data_dir: str) -> list[str]:
    return sorted(p.name.split("__")[0] for p in Path(data_dir).glob("*__horizontal_well.csv"))


def process_well(well: str, cfg_dict: dict[str, Any]) -> dict[str, Any]:
    cfg = CFG(**cfg_dict)
    vsh_cfg = VshCFG(
        data_dir=cfg.data_dir,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
        clean_q=cfg.clean_q,
        shale_q=cfg.shale_q,
    )
    event_cfg = EventCFG(
        data_dir=cfg.data_dir,
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
        min_vsh_swing=cfg.min_vsh_swing,
        min_event_separation_md=cfg.min_event_separation_md,
        smooth_half_width_md=cfg.smooth_half_width_md,
    )
    points, summary = analyze_well(well, vsh_cfg)
    events, transitions = build_event_tables(points, summary, event_cfg)
    peaks = peak_pair_table(events) if len(events) else pd.DataFrame()

    anchor_md = float(summary["anchor_md"])
    e = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    e = e.iloc[:: max(1, int(cfg.point_stride))]
    pts = pd.DataFrame(
        {
            "well": well,
            "dist_md": (e["MD"].to_numpy(float) - anchor_md).astype(np.float32),
            "delta": e["delta_tvt_anchor"].to_numpy(np.float32),
            "dVsh": e["dVsh"].to_numpy(np.float32),
            "dVsh_p50_ref": e["dVsh_p50_ref"].to_numpy(np.float32),
            "dVsh_width_ref": e["dVsh_width_ref"].to_numpy(np.float32),
        }
    )

    if len(transitions):
        transitions = transitions.copy()
        transitions["dist_md"] = transitions["MD"].to_numpy(float) - anchor_md
    if len(peaks):
        peaks = peaks.copy()
        peaks["dist_md"] = peaks["MD"].to_numpy(float) - anchor_md

    well_summary = {
        "well": well,
        "anchor_rmse": float(summary["eval_tvt_anchor_rmse"]),
        "eval_n": int(summary["eval_n"]),
        "delta_p05": float(summary["eval_delta_tvt_p05"]),
        "delta_p95": float(summary["eval_delta_tvt_p95"]),
        "corr_dVsh_delta": float(summary["corr_dVsh_delta"]),
        "corr_dVsh_p50_delta": float(summary["corr_dVsh_p50_delta"]),
        "n_events": int(len(events)),
        "n_transitions": int(len(transitions)),
        "n_peak_pairs": int(len(peaks)),
    }
    if len(peaks) and peaks["rule_correct"].notna().any():
        well_summary["peak_rule_accuracy"] = float(peaks["rule_correct"].mean())
        well_summary["peak_rule_n"] = int(peaks["rule_correct"].notna().sum())
    else:
        well_summary["peak_rule_accuracy"] = float("nan")
        well_summary["peak_rule_n"] = 0

    keep_t = ["well", "dist_md", "dMD", "dTVT", "dVsh", "minus_dVsh", "area_dVsh", "segment_vsh_width"]
    keep_p = ["well", "dist_md", "dMD", "dTVT", "dPeakVsh", "minus_dPeakVsh", "rule_correct"]
    return {
        "well_summary": well_summary,
        "points": pts,
        "transitions": transitions[keep_t] if len(transitions) else pd.DataFrame(columns=keep_t),
        "peaks": peaks[keep_p] if len(peaks) else pd.DataFrame(columns=keep_p),
    }


def _process_well_safe(well: str, cfg_dict: dict[str, Any]) -> tuple[str, dict[str, Any] | None, str | None]:
    try:
        return well, process_well(well, cfg_dict), None
    except Exception:
        return well, None, traceback.format_exc()


def pooled_corr(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 10:
        return float("nan")
    return float(np.corrcoef(x[m], y[m])[0, 1])


def per_well_median_corr(df: pd.DataFrame, xcol: str, ycol: str, min_n: int = 30) -> tuple[float, int]:
    vals = []
    for _, g in df.groupby("well"):
        x = g[xcol].to_numpy(float)
        y = g[ycol].to_numpy(float)
        m = np.isfinite(x) & np.isfinite(y)
        if int(m.sum()) >= min_n and np.nanstd(x[m]) > 1e-9 and np.nanstd(y[m]) > 1e-9:
            vals.append(float(np.corrcoef(x[m], y[m])[0, 1]))
    if not vals:
        return float("nan"), 0
    return float(np.median(vals)), len(vals)


def build_report(
    cfg: CFG,
    wells_df: pd.DataFrame,
    points: pd.DataFrame,
    transitions: pd.DataFrame,
    peaks: pd.DataFrame,
    errors: dict[str, str],
    out_dir: Path,
) -> None:
    # --- regimes: anchor_rmse terciles ---
    q33, q66 = np.nanpercentile(wells_df["anchor_rmse"], [33.3, 66.6])

    def regime_of(rmse: float) -> str:
        if rmse <= q33:
            return "easy"
        if rmse <= q66:
            return "mid"
        return "hard"

    wells_df["regime"] = wells_df["anchor_rmse"].map(regime_of)
    reg_map = wells_df.set_index("well")["regime"]
    for df in (points, transitions, peaks):
        if len(df):
            df["regime"] = df["well"].map(reg_map)
    for df in (points, transitions, peaks):
        if len(df):
            df["dist_bin"] = pd.cut(df["dist_md"], bins=DIST_BINS, labels=DIST_LABELS, right=False)

    lines: list[str] = [
        "# Vsh Relative-To-Anchor — Global Audit",
        "",
        f"Wells processed: {len(wells_df)} (errors: {len(errors)}), point stride: {cfg.point_stride}",
        f"Regime terciles on anchor_rmse: easy<={q33:.2f} ft, mid<={q66:.2f} ft, hard>{q66:.2f} ft",
        "",
        "## 1. Point-level: dVsh vs TVT-anchor (signed) and |dVsh| vs |delta| (amplitude)",
        "",
    ]

    rows = []
    for regime in ["easy", "mid", "hard", "all"]:
        sub_r = points if regime == "all" else points.loc[points["regime"].eq(regime)]
        for dist in DIST_LABELS + ["all"]:
            sub = sub_r if dist == "all" else sub_r.loc[sub_r["dist_bin"].eq(dist)]
            if len(sub) < 50:
                continue
            x = sub["dVsh_p50_ref"].to_numpy(float)
            y = sub["delta"].to_numpy(float)
            med_corr, n_wells_corr = per_well_median_corr(sub, "dVsh_p50_ref", "delta")
            rows.append(
                {
                    "regime": regime,
                    "dist_bin": dist,
                    "n_points": int(len(sub)),
                    "n_wells": int(sub["well"].nunique()),
                    "pooled_corr_signed": round(pooled_corr(x, y), 3),
                    "perwell_median_corr_signed": round(med_corr, 3),
                    "n_wells_perwell": n_wells_corr,
                    "pooled_corr_abs": round(pooled_corr(np.abs(x), np.abs(y)), 3),
                    "pooled_corr_width_absdelta": round(
                        pooled_corr(sub["dVsh_width_ref"].to_numpy(float), np.abs(y)), 3
                    ),
                    "delta_rms": round(float(np.sqrt(np.nanmean(y**2))), 2),
                }
            )
    point_table = pd.DataFrame(rows)
    point_table.to_csv(out_dir / "point_level_stratified.csv", index=False)
    lines += ["```", point_table.to_string(index=False), "```", ""]

    lines += ["## 2. Event transitions: -dVsh vs dTVT (signed) and amplitude channel", ""]
    rows = []
    for regime in ["easy", "mid", "hard", "all"]:
        sub_r = transitions if regime == "all" else transitions.loc[transitions["regime"].eq(regime)]
        for dist in DIST_LABELS + ["all"]:
            sub = sub_r if dist == "all" else sub_r.loc[sub_r["dist_bin"].eq(dist)]
            if len(sub) < 30:
                continue
            sign_ok = np.sign(sub["minus_dVsh"]) == np.sign(sub["dTVT"])
            valid = (np.abs(sub["minus_dVsh"]) > 1e-9) & (np.abs(sub["dTVT"]) > 1e-9)
            rows.append(
                {
                    "regime": regime,
                    "dist_bin": dist,
                    "n_transitions": int(len(sub)),
                    "n_wells": int(sub["well"].nunique()),
                    "corr_minus_dVsh_dTVT": round(
                        pooled_corr(sub["minus_dVsh"].to_numpy(float), sub["dTVT"].to_numpy(float)), 3
                    ),
                    "sign_accuracy": round(float(sign_ok[valid].mean()), 3) if int(valid.sum()) > 10 else float("nan"),
                    "corr_absdVsh_absdTVT": round(
                        pooled_corr(np.abs(sub["dVsh"].to_numpy(float)), np.abs(sub["dTVT"].to_numpy(float))), 3
                    ),
                    "corr_segwidth_absdTVT": round(
                        pooled_corr(sub["segment_vsh_width"].to_numpy(float), np.abs(sub["dTVT"].to_numpy(float))), 3
                    ),
                    "abs_dTVT_median": round(float(np.nanmedian(np.abs(sub["dTVT"]))), 2),
                }
            )
    trans_table = pd.DataFrame(rows)
    trans_table.to_csv(out_dir / "transition_level_stratified.csv", index=False)
    lines += ["```", trans_table.to_string(index=False), "```", ""]

    lines += ["## 3. Ordinal peak rule (next peak higher => TVT down)", ""]
    rows = []
    for regime in ["easy", "mid", "hard", "all"]:
        sub_r = peaks if regime == "all" else peaks.loc[peaks["regime"].eq(regime)]
        for dist in DIST_LABELS + ["all"]:
            sub = sub_r if dist == "all" else sub_r.loc[sub_r["dist_bin"].eq(dist)]
            rc = sub["rule_correct"].dropna() if len(sub) else pd.Series(dtype=float)
            if len(rc) < 20:
                continue
            rows.append(
                {
                    "regime": regime,
                    "dist_bin": dist,
                    "n_pairs": int(len(rc)),
                    "n_wells": int(sub["well"].nunique()),
                    "peak_rule_accuracy": round(float(rc.astype(float).mean()), 3),
                    "corr_minus_dPeakVsh_dTVT": round(
                        pooled_corr(sub["minus_dPeakVsh"].to_numpy(float), sub["dTVT"].to_numpy(float)), 3
                    ),
                }
            )
    peak_table = pd.DataFrame(rows)
    peak_table.to_csv(out_dir / "peak_rule_stratified.csv", index=False)
    lines += ["```", peak_table.to_string(index=False), "```", ""]

    lines += ["## 4. Per-well signed-corr distribution by regime", ""]
    dist_rows = []
    for regime in ["easy", "mid", "hard"]:
        sub = wells_df.loc[wells_df["regime"].eq(regime), "corr_dVsh_p50_delta"].dropna()
        if not len(sub):
            continue
        dist_rows.append(
            {
                "regime": regime,
                "n_wells": int(len(sub)),
                "corr_p10": round(float(np.percentile(sub, 10)), 3),
                "corr_p50": round(float(np.percentile(sub, 50)), 3),
                "corr_p90": round(float(np.percentile(sub, 90)), 3),
                "frac_strong_neg(<-0.5)": round(float((sub < -0.5).mean()), 3),
                "frac_strong_pos(>0.5)": round(float((sub > 0.5).mean()), 3),
            }
        )
    dist_table = pd.DataFrame(dist_rows)
    dist_table.to_csv(out_dir / "per_well_corr_distribution.csv", index=False)
    lines += ["```", dist_table.to_string(index=False), "```", ""]

    if errors:
        lines += ["## Errors", ""] + [f"- `{w}`" for w in sorted(errors)] + [""]

    (out_dir / "global_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--jobs", type=int, default=CFG.jobs)
    parser.add_argument("--point-stride", type=int, default=CFG.point_stride)
    parser.add_argument("--min-vsh-swing", type=float, default=CFG.min_vsh_swing)
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        max_wells=args.max_wells,
        jobs=args.jobs,
        point_stride=args.point_stride,
        min_vsh_swing=args.min_vsh_swing,
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = list_wells(cfg.data_dir)
    if cfg.max_wells > 0:
        wells = wells[: cfg.max_wells]
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "n_wells": len(wells)}, indent=2), encoding="utf-8")
    print(f"[vsh-global] {len(wells)} wells, jobs={cfg.jobs}")

    cfg_dict = asdict(cfg)
    summaries: list[dict[str, Any]] = []
    all_points: list[pd.DataFrame] = []
    all_transitions: list[pd.DataFrame] = []
    all_peaks: list[pd.DataFrame] = []
    errors: dict[str, str] = {}

    if cfg.jobs <= 1:
        results = (_process_well_safe(w, cfg_dict) for w in wells)
        for i, (well, res, err) in enumerate(results):
            _collect(well, res, err, summaries, all_points, all_transitions, all_peaks, errors)
            if (i + 1) % 50 == 0:
                print(f"[vsh-global] {i + 1}/{len(wells)}")
    else:
        with ProcessPoolExecutor(max_workers=cfg.jobs) as ex:
            futs = {ex.submit(_process_well_safe, w, cfg_dict): w for w in wells}
            for i, fut in enumerate(as_completed(futs)):
                well, res, err = fut.result()
                _collect(well, res, err, summaries, all_points, all_transitions, all_peaks, errors)
                if (i + 1) % 50 == 0:
                    print(f"[vsh-global] {i + 1}/{len(wells)}")

    wells_df = pd.DataFrame(summaries)
    wells_df.to_csv(out_dir / "per_well_summary.csv", index=False)
    points = pd.concat(all_points, ignore_index=True) if all_points else pd.DataFrame()
    transitions = pd.concat(all_transitions, ignore_index=True) if all_transitions else pd.DataFrame()
    peaks = pd.concat(all_peaks, ignore_index=True) if all_peaks else pd.DataFrame()
    transitions.to_csv(out_dir / "all_transitions.csv", index=False)
    peaks.to_csv(out_dir / "all_peak_pairs.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")

    build_report(cfg, wells_df, points, transitions, peaks, errors, out_dir)
    print(f"[vsh-global] wrote {out_dir / 'global_report.md'}")


def _collect(well, res, err, summaries, all_points, all_transitions, all_peaks, errors) -> None:
    if err is not None:
        errors[well] = err
        return
    summaries.append(res["well_summary"])
    if len(res["points"]):
        all_points.append(res["points"])
    if len(res["transitions"]):
        all_transitions.append(res["transitions"])
    if len(res["peaks"]):
        all_peaks.append(res["peaks"])


if __name__ == "__main__":
    main()
