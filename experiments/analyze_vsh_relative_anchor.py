"""Analyze GR as shale-volume change relative to the anchor.

This diagnostic moves away from raw GR_min/GR_max bands.  It converts horizontal
GR into a local gamma-ray index:

    IGR = (GR_h - GR_clean_ref) / (GR_shale_ref - GR_clean_ref)

where GR_clean_ref and GR_shale_ref are robust typewell quantiles around the
anchor TVT.  The horizontal sequence is then expressed relative to a deployable
pre-anchor horizontal reference window:

    dVsh = Vsh_h - median(Vsh_h before anchor)

For the event/topology experiments, `Vsh_linear` deliberately keeps the raw
unclipped IGR.  A clipped bounded variant is still exported as
`Vsh_linear_clipped` for explicitly petrophysical use.  Clipping is physically
reasonable for shale volume fractions, but it erases the over/under-shoots that
can carry event information.

The plots are meant to test whether shale-content changes around the anchor
carry the TVT-anchor dynamics better than raw GR bands.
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


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/vsh_relative_anchor"
    wells: str = "auto"
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    clean_q: float = 0.05
    shale_q: float = 0.95
    plot_known: bool = False


def finite_interp(axis: np.ndarray, y: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.full(len(axis), np.nan, dtype=np.float32)
    m = np.isfinite(axis) & np.isfinite(y)
    if int(m.sum()) < 2:
        out[:] = float(np.nanmedian(y)) if np.isfinite(y).any() else 0.0
        return out
    order = np.argsort(axis[m])
    xp = axis[m][order]
    fp = y[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    out[:] = np.interp(axis, xp, fp, left=fp[0], right=fp[-1])
    return out.astype(np.float32)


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


def rolling_quantile(md: np.ndarray, y: np.ndarray, half_width_md: float, q: float) -> np.ndarray:
    win = rolling_window_from_md(md, half_width_md)
    min_periods = max(3, win // 10)
    out = pd.Series(y).rolling(win, center=True, min_periods=min_periods).quantile(q).to_numpy(float)
    return finite_interp(md, out)


def find_anchor(tvt_input: np.ndarray, tvt: np.ndarray) -> tuple[int | None, float | None, int | None]:
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(tvt)
    eval_pos = np.flatnonzero(eval_mask)
    if len(eval_pos) == 0:
        known = np.flatnonzero(np.isfinite(tvt_input))
        if len(known) == 0:
            return None, None, None
        idx = int(known[-1])
        return idx, float(tvt_input[idx]), min(idx + 1, len(tvt_input) - 1)
    first_eval = int(eval_pos[0])
    known_before = np.flatnonzero((np.arange(len(tvt_input)) < first_eval) & np.isfinite(tvt_input))
    if len(known_before) == 0:
        return None, None, first_eval
    idx = int(known_before[-1])
    return idx, float(tvt_input[idx]), first_eval


def choose_auto_wells(cfg: CFG) -> list[str]:
    metrics_path = Path(cfg.audit_metrics)
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing {metrics_path}; run analyze_horizontal_gr_signal.py first.")
    per = pd.read_csv(metrics_path).replace([np.inf, -np.inf], np.nan)
    per = per.dropna(subset=["anchor_rmse_eval", "abs_delta_p95", "delta_p05", "delta_p95"])
    close = per.sort_values(["anchor_rmse_eval", "abs_delta_p95"]).iloc[0]["well"]
    oscillating = per[(per["delta_p05"] < -10.0) & (per["delta_p95"] > 10.0)].copy()
    if not oscillating.empty:
        oscillating["osc_score"] = 10.0 * oscillating["delta_sign_changes_gt2ft"].fillna(0) + oscillating[
            "abs_delta_p95"
        ].fillna(0)
        hard = oscillating.sort_values("osc_score", ascending=False).iloc[0]["well"]
    else:
        hard = per.sort_values("abs_delta_p95", ascending=False).iloc[0]["well"]
    out = []
    for well in [str(close), str(hard), "543198e8"]:
        if well not in out:
            out.append(well)
    return out


def vsh_models(igr: np.ndarray) -> dict[str, np.ndarray]:
    igr = np.asarray(igr, dtype=float)
    c = np.clip(igr, 0.0, 1.0)
    clavier_arg = np.maximum(0.0, 3.38 - np.square(c + 0.7))
    return {
        "igr": igr,
        "igr_clip": c,
        "vsh_linear": igr,
        "vsh_linear_clipped": c,
        "vsh_larionov_old": np.clip(0.33 * (np.power(2.0, 2.0 * c) - 1.0), 0.0, 1.0),
        "vsh_larionov_tertiary": np.clip(0.083 * (np.power(2.0, 3.7 * c) - 1.0), 0.0, 1.0),
        "vsh_stieber": np.clip(c / np.maximum(1e-6, 3.0 - 2.0 * c), 0.0, 1.0),
        "vsh_clavier": np.clip(1.7 - np.sqrt(clavier_arg), 0.0, 1.0),
    }


def calibrate_typewell(typewell: pd.DataFrame, anchor_tvt: float, cfg: CFG) -> dict[str, float]:
    tvt = typewell["TVT"].to_numpy(float)
    gr = typewell["GR"].to_numpy(float)
    mask = (
        np.isfinite(tvt)
        & np.isfinite(gr)
        & (tvt >= anchor_tvt - float(cfg.typewell_ref_half_width_tvt))
        & (tvt <= anchor_tvt + float(cfg.typewell_ref_half_width_tvt))
    )
    if int(mask.sum()) < 20:
        mask = np.isfinite(tvt) & np.isfinite(gr)
    vals = gr[mask]
    clean = float(np.nanquantile(vals, float(cfg.clean_q)))
    shale = float(np.nanquantile(vals, float(cfg.shale_q)))
    if not np.isfinite(clean) or not np.isfinite(shale) or shale <= clean + 1e-6:
        clean = float(np.nanmin(vals))
        shale = float(np.nanmax(vals))
    if shale <= clean + 1e-6:
        shale = clean + 1.0
    return {
        "typewell_ref_n": int(mask.sum()),
        "typewell_ref_gr_clean": clean,
        "typewell_ref_gr_shale": shale,
        "typewell_ref_gr_span": float(shale - clean),
        "typewell_ref_tvt_min": float(np.nanmin(tvt[mask])),
        "typewell_ref_tvt_max": float(np.nanmax(tvt[mask])),
    }


def analyze_well(well: str, cfg: CFG) -> tuple[pd.DataFrame, dict[str, Any]]:
    data_dir = Path(cfg.data_dir)
    h_path = data_dir / f"{well}__horizontal_well.csv"
    t_path = data_dir / f"{well}__typewell.csv"
    if not h_path.exists():
        raise FileNotFoundError(h_path)
    if not t_path.exists():
        raise FileNotFoundError(t_path)
    h = pd.read_csv(h_path)
    t = pd.read_csv(t_path)
    md = h["MD"].to_numpy(float)
    gr_raw = h["GR"].to_numpy(float)
    gr = finite_interp(md, gr_raw)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(tvt)
    anchor_idx, anchor_tvt, first_eval = find_anchor(tvt_input, tvt)
    if anchor_idx is None or anchor_tvt is None:
        raise RuntimeError(f"{well}: no anchor")

    calib = calibrate_typewell(t, float(anchor_tvt), cfg)
    clean = float(calib["typewell_ref_gr_clean"])
    shale = float(calib["typewell_ref_gr_shale"])
    igr = (gr - clean) / max(1e-6, shale - clean)
    models = vsh_models(igr)
    vsh = models["vsh_linear"]

    anchor_md = float(md[anchor_idx])
    ref_mask = (
        np.isfinite(gr_raw)
        & (md <= anchor_md)
        & (md >= anchor_md - float(cfg.anchor_ref_trailing_width_md))
    )
    if int(ref_mask.sum()) < 3:
        ref_mask = np.isfinite(gr_raw) & np.isfinite(tvt_input) & (np.arange(len(h)) <= anchor_idx)
    if int(ref_mask.sum()) < 1:
        raise RuntimeError(f"{well}: no horizontal GR in anchor reference window")

    ref_vsh = vsh[ref_mask]
    ref_vsh_p05 = float(np.nanquantile(ref_vsh, 0.05))
    ref_vsh_p50 = float(np.nanmedian(ref_vsh))
    ref_vsh_p95 = float(np.nanquantile(ref_vsh, 0.95))
    ref_vsh_width = ref_vsh_p95 - ref_vsh_p05

    vsh_p05 = rolling_quantile(md, vsh, float(cfg.local_half_width_md), 0.05)
    vsh_p50 = rolling_quantile(md, vsh, float(cfg.local_half_width_md), 0.50)
    vsh_p95 = rolling_quantile(md, vsh, float(cfg.local_half_width_md), 0.95)
    vsh_width = vsh_p95 - vsh_p05
    delta_tvt = tvt - float(anchor_tvt)

    points = pd.DataFrame(
        {
            "well": well,
            "row": np.arange(len(h), dtype=int),
            "MD": md,
            "GR": gr,
            "GR_raw_missing": ~np.isfinite(gr_raw),
            "TVT": tvt,
            "TVT_input": tvt_input,
            "known_mask": np.isfinite(tvt_input),
            "eval_mask": eval_mask,
            "anchor_tvt": float(anchor_tvt),
            "delta_tvt_anchor": delta_tvt,
            "IGR": models["igr"],
            "IGR_clip": models["igr_clip"],
            "Vsh_linear": models["vsh_linear"],
            "Vsh_linear_clipped": models["vsh_linear_clipped"],
            "Vsh_larionov_old": models["vsh_larionov_old"],
            "Vsh_larionov_tertiary": models["vsh_larionov_tertiary"],
            "Vsh_stieber": models["vsh_stieber"],
            "Vsh_clavier": models["vsh_clavier"],
            "Vsh_p05": vsh_p05,
            "Vsh_p50": vsh_p50,
            "Vsh_p95": vsh_p95,
            "Vsh_width": vsh_width,
            "dVsh": vsh - ref_vsh_p50,
            "dVsh_p05_ref": vsh_p05 - ref_vsh_p05,
            "dVsh_p50_ref": vsh_p50 - ref_vsh_p50,
            "dVsh_p95_ref": vsh_p95 - ref_vsh_p95,
            "dVsh_width_ref": vsh_width - ref_vsh_width,
        }
    )
    eval_points = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    summary: dict[str, Any] = {
        "well": well,
        "anchor_idx": int(anchor_idx),
        "first_eval": int(first_eval) if first_eval is not None else -1,
        "anchor_md": anchor_md,
        "anchor_tvt": float(anchor_tvt),
        "local_half_width_md": float(cfg.local_half_width_md),
        "anchor_ref_trailing_width_md": float(cfg.anchor_ref_trailing_width_md),
        "anchor_ref_n": int(ref_mask.sum()),
        "anchor_ref_vsh_p05": ref_vsh_p05,
        "anchor_ref_vsh_p50": ref_vsh_p50,
        "anchor_ref_vsh_p95": ref_vsh_p95,
        "anchor_ref_vsh_width": ref_vsh_width,
        "eval_n": int(len(eval_points)),
        "eval_tvt_anchor_rmse": float(np.sqrt(np.nanmean(eval_points["delta_tvt_anchor"].to_numpy(float) ** 2))),
        "eval_delta_tvt_p05": float(np.nanpercentile(eval_points["delta_tvt_anchor"], 5)),
        "eval_delta_tvt_p50": float(np.nanmedian(eval_points["delta_tvt_anchor"])),
        "eval_delta_tvt_p95": float(np.nanpercentile(eval_points["delta_tvt_anchor"], 95)),
        "eval_abs_dVsh_p95": float(np.nanpercentile(np.abs(eval_points["dVsh"]), 95)),
        "eval_abs_dVsh_p50_ref_p95": float(np.nanpercentile(np.abs(eval_points["dVsh_p50_ref"]), 95)),
        "corr_dVsh_delta": float(eval_points["dVsh"].corr(eval_points["delta_tvt_anchor"])),
        "corr_dVsh_p50_delta": float(eval_points["dVsh_p50_ref"].corr(eval_points["delta_tvt_anchor"])),
        "corr_dVsh_width_delta": float(eval_points["dVsh_width_ref"].corr(eval_points["delta_tvt_anchor"])),
    }
    summary.update(calib)
    return points, summary


def plot(points: pd.DataFrame, summary: dict[str, Any], cfg: CFG, out_dir: Path) -> Path:
    well = str(summary["well"])
    p = points.copy()
    if not cfg.plot_known:
        p = p.loc[p["eval_mask"]].copy()
    md = p["MD"].to_numpy(float)
    anchor_md = float(summary["anchor_md"])
    first_eval = int(summary["first_eval"])
    if first_eval >= 0 and points["row"].eq(first_eval).any():
        first_eval_md = float(points.loc[points["row"].eq(first_eval), "MD"].iloc[0])
    else:
        first_eval_md = anchor_md

    fig, axes = plt.subplots(5, 1, figsize=(15, 13), sharex=True)
    ax = axes[0]
    ax.plot(md, p["GR"], color="0.35", lw=0.75, label="GR_h")
    ax.axhline(float(summary["typewell_ref_gr_clean"]), color="tab:blue", lw=1.0, ls="--", label="typewell local clean q05")
    ax.axhline(float(summary["typewell_ref_gr_shale"]), color="tab:red", lw=1.0, ls="--", label="typewell local shale q95")
    ax.axvline(anchor_md, color="0.2", lw=0.9, ls="--", label="anchor MD")
    ax.axvline(first_eval_md, color="0.55", lw=0.8, ls=":", label="first eval")
    ax.set_ylabel("GR")
    ax.set_title(
        f"{well}: Vsh relative to anchor | anchor RMSE={summary['eval_tvt_anchor_rmse']:.2f} ft"
    )
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[1]
    ax.plot(md, p["Vsh_linear"], color="0.35", lw=0.75, label="Vsh linear")
    ax.fill_between(md, p["Vsh_p05"], p["Vsh_p95"], color="tab:green", alpha=0.18, label="local Vsh p05-p95")
    ax.plot(md, p["Vsh_p50"], color="tab:green", lw=1.0, label="local Vsh p50")
    ax.axhline(float(summary["anchor_ref_vsh_p05"]), color="tab:blue", lw=0.9, ls="--", label="anchor Vsh p05")
    ax.axhline(float(summary["anchor_ref_vsh_p50"]), color="tab:green", lw=0.9, ls="--", label="anchor Vsh p50")
    ax.axhline(float(summary["anchor_ref_vsh_p95"]), color="tab:red", lw=0.9, ls="--", label="anchor Vsh p95")
    ax.axvline(anchor_md, color="0.2", lw=0.9, ls="--")
    ax.axvline(first_eval_md, color="0.55", lw=0.8, ls=":")
    ax.set_ylabel("Vsh")
    ax.legend(loc="best", ncol=3, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[2]
    ax.plot(md, p["TVT"], color="black", lw=1.0, label="TVT true")
    ax.plot(md, p["anchor_tvt"], color="tab:green", lw=1.0, label="TVT anchor")
    ax.axvline(anchor_md, color="0.2", lw=0.9, ls="--")
    ax.axvline(first_eval_md, color="0.55", lw=0.8, ls=":")
    ax.set_ylabel("TVT")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[3]
    ax.plot(md, p["delta_tvt_anchor"], color="black", lw=1.0, label="TVT-anchor")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.axhline(2, color="tab:red", lw=0.8, ls="--")
    ax.axhline(-2, color="tab:blue", lw=0.8, ls="--")
    ax.axvline(anchor_md, color="0.2", lw=0.9, ls="--")
    ax.axvline(first_eval_md, color="0.55", lw=0.8, ls=":")
    ax.set_ylabel("TVT-anchor")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[4]
    ax.plot(md, 100.0 * p["dVsh_p05_ref"], color="tab:blue", lw=0.9, label="100*(Vsh_p05-anchor_p05)")
    ax.plot(md, 100.0 * p["dVsh_p50_ref"], color="tab:green", lw=0.9, label="100*(Vsh_p50-anchor_p50)")
    ax.plot(md, 100.0 * p["dVsh_p95_ref"], color="tab:red", lw=0.9, label="100*(Vsh_p95-anchor_p95)")
    ax.plot(md, 100.0 * p["dVsh_width_ref"], color="tab:orange", lw=0.9, label="100*(Vsh_width-anchor_width)")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.axvline(anchor_md, color="0.2", lw=0.9, ls="--")
    ax.axvline(first_eval_md, color="0.55", lw=0.8, ls=":")
    ax.set_ylabel("dVsh points")
    ax.set_xlabel("MD")
    ax.legend(loc="best", ncol=2, fontsize=8)
    ax.grid(alpha=0.18)

    fig.tight_layout()
    out = out_dir / f"{well}_vsh_relative_anchor.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_scatter(points: pd.DataFrame, summary: dict[str, Any], out_dir: Path) -> Path:
    e = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    features = [
        ("dVsh", "Vsh - anchor Vsh p50"),
        ("dVsh_p05_ref", "Vsh_p05 - anchor p05"),
        ("dVsh_p50_ref", "Vsh_p50 - anchor p50"),
        ("dVsh_p95_ref", "Vsh_p95 - anchor p95"),
        ("dVsh_width_ref", "Vsh width - anchor width"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(13, 8), sharey=True)
    for ax, (col, label) in zip(axs.ravel(), features):
        x = 100.0 * e[col].to_numpy(float)
        y = e["delta_tvt_anchor"].to_numpy(float)
        md = e["MD"].to_numpy(float)
        ax.scatter(x, y, s=4, alpha=0.35, c=md, cmap="viridis")
        m = np.isfinite(x) & np.isfinite(y)
        if int(m.sum()) > 3:
            corr = float(np.corrcoef(x[m], y[m])[0, 1])
            lo, hi = np.nanpercentile(x[m], [1, 99])
            xx = np.linspace(lo, hi, 100)
            z = np.polyfit(x[m], y[m], 1)
            ax.plot(xx, z[0] * xx + z[1], color="red", lw=1.1, label=f"corr={corr:.2f}")
            ax.legend(loc="best", fontsize=8)
        ax.axhline(0, color="0.25", lw=0.8)
        ax.axvline(0, color="0.25", lw=0.8)
        ax.set_xlabel(label + " (points)")
        ax.grid(alpha=0.18)
    axs.ravel()[-1].axis("off")
    axs[0, 0].set_ylabel("TVT-anchor")
    axs[1, 0].set_ylabel("TVT-anchor")
    fig.suptitle(f"{summary['well']}: dVsh relative to anchor vs TVT-anchor")
    fig.tight_layout()
    out = out_dir / f"{summary['well']}_vsh_delta_scatter.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells, help="'auto' or comma-separated well ids")
    parser.add_argument("--local-half-width-md", type=float, default=CFG.local_half_width_md)
    parser.add_argument("--anchor-ref-trailing-width-md", type=float, default=CFG.anchor_ref_trailing_width_md)
    parser.add_argument("--typewell-ref-half-width-tvt", type=float, default=CFG.typewell_ref_half_width_tvt)
    parser.add_argument("--clean-q", type=float, default=CFG.clean_q)
    parser.add_argument("--shale-q", type=float, default=CFG.shale_q)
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
        clean_q=args.clean_q,
        shale_q=args.shale_q,
        plot_known=bool(args.plot_known),
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(cfg.wells).lower() == "auto":
        wells = choose_auto_wells(cfg)
    else:
        wells = [w.strip() for w in str(cfg.wells).split(",") if w.strip()]
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "resolved_wells": wells}, indent=2), encoding="utf-8")

    summaries = []
    figure_paths = []
    for well in wells:
        points, summary = analyze_well(well, cfg)
        points.to_csv(out_dir / f"{well}_vsh_points.csv", index=False)
        fig = plot(points, summary, cfg, out_dir)
        sc = plot_scatter(points, summary, out_dir)
        summaries.append(summary)
        figure_paths.extend([fig, sc])
        print(f"[vsh-anchor] {well}")
        print(pd.Series(summary).to_string())

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "vsh_relative_anchor_summary.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    report = [
        "# Vsh Relative To Anchor",
        "",
        "## Summary",
        "",
        "```csv",
        summary_df.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report += [f"- `{p.as_posix()}`" for p in figure_paths]
    (out_dir / "vsh_relative_anchor_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[vsh-anchor] wrote {out_dir}")


if __name__ == "__main__":
    main()
