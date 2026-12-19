#!/usr/bin/env python3
"""Project typewell GR through target-prefix dip TVT trajectories.

This audit uses only the target well prefix to estimate the structural dip:

    A = TVT + Z
    A_hat = A_anchor + slope_prefix * (MD - MD_anchor)
    TVT_hat = A_hat - Z

Then it projects typewell GR through TVT_hat and compares it to measured GR_h.
No neighbor dip is used here.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"
REGIMES = ["anchor_safe", "dynamic_mixed", "drift_up", "drift_down", "oscillating"]


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.sum() else float("nan")


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8 or np.nanstd(a[m]) < 1e-9 or np.nanstd(b[m]) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def robust_z(x: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    r = x if ref is None else np.asarray(ref, dtype=float)
    m = np.isfinite(r)
    if m.sum() < 4:
        return np.zeros_like(x)
    med = float(np.nanmedian(r[m]))
    iqr = float(np.nanpercentile(r[m], 75) - np.nanpercentile(r[m], 25))
    scale = iqr / 1.349 if iqr > 1e-9 else float(np.nanstd(r[m]))
    scale = scale if scale > 1e-9 else 1.0
    return (x - med) / scale


def finite_tail_indices(md: np.ndarray, visible: np.ndarray, anchor_idx: int, tail_ft: float, max_visible: int) -> np.ndarray:
    idx = np.flatnonzero(visible & (np.arange(len(md)) <= anchor_idx))
    if len(idx) == 0:
        return idx
    tail = idx[md[idx] >= md[anchor_idx] - float(tail_ft)]
    if len(tail) >= max(8, min(32, max_visible // 2)):
        idx = tail
    if max_visible > 0 and len(idx) > max_visible:
        idx = idx[-max_visible:]
    return idx


def classify_regime(true_tvt: np.ndarray, anchor_tvt: float) -> str:
    delta = np.asarray(true_tvt, dtype=float) - float(anchor_tvt)
    delta = delta[np.isfinite(delta)]
    if len(delta) == 0:
        return "unknown"
    abs_p95 = float(np.percentile(np.abs(delta), 95))
    d_range = float(np.max(delta) - np.min(delta))
    grad = np.diff(delta)
    grad = grad[np.abs(grad) > 0.25]
    turns = int(np.sum(np.sign(grad[1:]) != np.sign(grad[:-1]))) if len(grad) > 1 else 0
    slope = float(delta[-1] - delta[0])
    if abs_p95 <= 8.0:
        return "anchor_safe"
    if turns >= 3 and d_range >= 18.0:
        return "oscillating"
    if slope >= 12.0:
        return "drift_up"
    if slope <= -12.0:
        return "drift_down"
    return "dynamic_mixed"


def project_typewell_gr(typewell: pd.DataFrame, tvt_path: np.ndarray) -> np.ndarray:
    tw = typewell[["TVT", "GR"]].dropna().sort_values("TVT")
    x = tw["TVT"].to_numpy(float)
    y = tw["GR"].to_numpy(float)
    keep = np.r_[True, np.diff(x) > 1e-9]
    return np.interp(np.asarray(tvt_path, dtype=float), x[keep], y[keep], left=np.nan, right=np.nan)


def prefix_dip_paths(
    h: pd.DataFrame,
    stride: int,
    tail_ft: float,
    max_visible: int,
    rate_clip: float,
    blend_ft: float,
    blend_power: float,
) -> dict[str, np.ndarray | float | str]:
    md = h["MD"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    gr = h["GR"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_idx = np.flatnonzero((~visible) & np.isfinite(tvt) & (np.arange(len(md)) > anchor_idx))[:: max(1, int(stride))]
    obs_idx = finite_tail_indices(md, visible, anchor_idx, tail_ft, max_visible)
    anchor_md = float(md[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    anchor_a = float(anchor_tvt + z[anchor_idx])
    if len(obs_idx) >= 2:
        a_obs = tvt_input[obs_idx] + z[obs_idx]
        raw_rate = float(np.polyfit(md[obs_idx] - anchor_md, a_obs, 1)[0])
    else:
        raw_rate = 0.0
    rate = float(np.clip(raw_rate, -rate_clip, rate_clip)) if rate_clip > 0 else raw_rate
    dt = md[eval_idx] - anchor_md
    hold = np.full(len(eval_idx), anchor_tvt, dtype=float)
    raw_dip = (anchor_a + raw_rate * dt) - z[eval_idx]
    clipped_dip = (anchor_a + rate * dt) - z[eval_idx]
    w = np.exp(-np.power(np.maximum(dt, 0.0) / max(float(blend_ft), 1e-6), max(float(blend_power), 1e-6)))
    blend_clip = hold + w * (clipped_dip - hold)
    return {
        "md": md[eval_idx],
        "gr_h": np.interp(md[eval_idx], md, gr, left=np.nan, right=np.nan),
        "true": tvt[eval_idx],
        "H0": hold,
        "prefix_dip_raw": raw_dip,
        "prefix_dip_clip": clipped_dip,
        "prefix_dip_blend_clip": blend_clip,
        "anchor_tvt": anchor_tvt,
        "raw_rate": raw_rate,
        "rate": rate,
        "regime": classify_regime(tvt[eval_idx], anchor_tvt),
    }


def choose_wells(data_dir: Path, per_regime: int) -> list[str]:
    rows = []
    for fp in sorted(data_dir.glob("*__horizontal_well.csv")):
        well = fp.name.split("__")[0]
        h = pd.read_csv(fp)
        if "TVT_input" not in h.columns:
            continue
        visible = np.isfinite(h["TVT_input"].to_numpy(float))
        if visible.sum() < 20:
            continue
        anchor_idx = int(np.flatnonzero(visible)[-1])
        hidden = (~visible) & (np.arange(len(h)) > anchor_idx) & np.isfinite(h["TVT"].to_numpy(float))
        if hidden.sum() < 50:
            continue
        anchor = float(h["TVT_input"].iloc[anchor_idx])
        tvt = h.loc[hidden, "TVT"].to_numpy(float)
        regime = classify_regime(tvt, anchor)
        h0 = rmse(tvt, np.full(len(tvt), anchor))
        rows.append({"well": well, "regime": regime, "h0": h0})
    df = pd.DataFrame(rows)
    picks = []
    for regime in REGIMES:
        g = df[df["regime"].eq(regime)].sort_values("h0", ascending=False)
        if g.empty:
            continue
        picks.extend(g.head(per_regime)["well"].tolist())
    return picks


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=DATA_DEFAULT)
    p.add_argument("--out-dir", default="outputs/target_prefix_dip_tsp_gr_projection")
    p.add_argument("--wells", default="")
    p.add_argument("--per-regime", type=int, default=3)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--tail-ft", type=float, default=800.0)
    p.add_argument("--max-visible", type=int, default=256)
    p.add_argument("--rate-clip", type=float, default=0.03)
    p.add_argument("--blend-ft", type=float, default=1200.0)
    p.add_argument("--blend-power", type=float, default=1.0)
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wells = [w.strip() for w in args.wells.split(",") if w.strip()] or choose_wells(data_dir, args.per_regime)
    rows = []
    models = ["true", "H0", "prefix_dip_raw", "prefix_dip_clip", "prefix_dip_blend_clip"]
    for well in wells:
        hfp = data_dir / f"{well}__horizontal_well.csv"
        tfp = data_dir / f"{well}__typewell.csv"
        if not hfp.exists() or not tfp.exists():
            continue
        h = pd.read_csv(hfp).sort_values("MD").reset_index(drop=True)
        tw = pd.read_csv(tfp)
        d = prefix_dip_paths(h, args.stride, args.tail_ft, args.max_visible, args.rate_clip, args.blend_ft, args.blend_power)
        md = np.asarray(d["md"], dtype=float)
        gr_h = np.asarray(d["gr_h"], dtype=float)
        gr_h_z = robust_z(gr_h)
        projections = {m: project_typewell_gr(tw, np.asarray(d[m], dtype=float)) for m in models}
        projections_z = {m: robust_z(projections[m], gr_h) for m in models}

        case_rows = []
        for m in models:
            row = {
                "well": well,
                "regime": d["regime"],
                "model": m,
                "tvt_rmse": rmse(np.asarray(d[m], dtype=float), np.asarray(d["true"], dtype=float)),
                "gr_rmse_raw": rmse(gr_h, projections[m]),
                "gr_rmse_z": rmse(gr_h_z, projections_z[m]),
                "gr_corr": corr(gr_h, projections[m]),
                "raw_rate": float(d["raw_rate"]),
                "clipped_rate": float(d["rate"]),
            }
            rows.append(row)
            case_rows.append(row)

        fig, ax = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
        ax[0].plot(md, d["true"], color="black", lw=1.4, label="TVT vrai")
        ax[0].plot(md, d["H0"], color="0.5", lw=1.0, ls="--", label="H0")
        ax[0].plot(md, d["prefix_dip_raw"], color="tab:blue", lw=0.9, label="prefix dip raw")
        ax[0].plot(md, d["prefix_dip_clip"], color="tab:orange", lw=0.9, label="prefix dip clip")
        ax[0].plot(md, d["prefix_dip_blend_clip"], color="tab:red", lw=1.1, label="prefix dip blend clip")
        ax[0].set_ylabel("TVT")
        ax[0].grid(alpha=0.25)
        ax[0].legend(loc="best", fontsize=8)
        ax[0].set_title(
            f"{well} | {d['regime']} | target prefix dip TSP | "
            f"rate={float(d['raw_rate']):.4f}, clipped={float(d['rate']):.4f}"
        )

        ax[1].plot(md, gr_h, color="black", lw=1.2, label="GR_h mesure")
        ax[1].plot(md, projections["true"], color="0.35", lw=1.0, label="GR_type(TVT vrai)")
        ax[1].plot(md, projections["H0"], color="0.5", lw=0.9, ls="--", label="GR_type(H0)")
        ax[1].plot(md, projections["prefix_dip_raw"], color="tab:blue", lw=0.9, label="GR_type(prefix raw)")
        ax[1].plot(md, projections["prefix_dip_blend_clip"], color="tab:red", lw=1.0, label="GR_type(prefix blend clip)")
        ax[1].set_ylabel("GR raw")
        ax[1].grid(alpha=0.25)
        ax[1].legend(loc="best", fontsize=8)

        ax[2].plot(md, gr_h_z, color="black", lw=1.2, label="GR_h z")
        ax[2].plot(md, projections_z["true"], color="0.35", lw=1.0, label="TSP vrai z")
        ax[2].plot(md, projections_z["H0"], color="0.5", lw=0.9, ls="--", label="H0 z")
        ax[2].plot(md, projections_z["prefix_dip_raw"], color="tab:blue", lw=0.9, label="prefix raw z")
        ax[2].plot(md, projections_z["prefix_dip_blend_clip"], color="tab:red", lw=1.0, label="prefix blend clip z")
        ax[2].set_xlabel("MD")
        ax[2].set_ylabel("GR robust z")
        ax[2].grid(alpha=0.25)
        ax[2].legend(loc="best", fontsize=8)

        txt = "\n".join(f"{r['model']}: GRz RMSE={r['gr_rmse_z']:.2f}, corr={r['gr_corr']:.2f}" for r in case_rows)
        ax[1].text(
            0.01,
            0.02,
            txt,
            transform=ax[1].transAxes,
            fontsize=8,
            va="bottom",
            bbox=dict(facecolor="white", alpha=0.78, edgecolor="0.8"),
        )
        fig.tight_layout()
        fig.savefig(out / f"{well}_{d['regime']}_target_prefix_dip_tsp_gr.png", dpi=160)
        plt.close(fig)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "target_prefix_dip_gr_projection_metrics.csv", index=False)
    summary = metrics.groupby("model")[["tvt_rmse", "gr_rmse_raw", "gr_rmse_z", "gr_corr"]].median().sort_values("gr_rmse_z")
    summary.to_csv(out / "summary_by_model.csv")
    lines = [
        "# Target Prefix Dip TSP GR Projection",
        "",
        f"Generated {metrics['well'].nunique()} wells.",
        "",
        "```",
        summary.to_string(),
        "```",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[target-prefix-tsp] wrote {out}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
