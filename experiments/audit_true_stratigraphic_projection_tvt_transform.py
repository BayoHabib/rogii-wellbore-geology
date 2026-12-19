#!/usr/bin/env python3
"""Audit how f(TVT) propagates through true stratigraphic projection.

For a horizontal well with true TVT t(MD), the projected GR is

    y(MD) = GR_type(t(MD)).

If we transform the TVT curve by f, the new projection is

    y_f(MD) = GR_type(f(t(MD))).

This script does not train or correct a model.  It measures the sensitivity and
ambiguity of this composition for controlled families of f:

  - offset: f(t) = t + c
  - angle/scale around the anchor: f(t) = a + beta * (t - a)
  - scale + offset

The goal is to understand whether an angle drift in TVT is visible in the GR
projection, and where the typewell GR is locally insensitive or repetitive.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"


@dataclass
class Config:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/tsp_tvt_transform_audit"
    jobs: int = 16
    stride: int = 4
    max_wells: int = 0
    offset_min: float = -40.0
    offset_max: float = 40.0
    offset_step: float = 2.0
    beta_min: float = 0.60
    beta_max: float = 1.40
    beta_step: float = 0.025
    finite_diff_ft: float = 2.0
    flat_grad_threshold: float = 0.25
    high_corr_threshold: float = 0.90
    min_tvt_deformation_ft: float = 8.0
    plot_examples: int = 20
    seed: int = 0


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if int(m.sum()) else float("nan")


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 8:
        return float("nan")
    aa = a[m]
    bb = b[m]
    if float(np.nanstd(aa)) < 1e-9 or float(np.nanstd(bb)) < 1e-9:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def robust_z(x: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    r = x if ref is None else np.asarray(ref, dtype=float)
    m = np.isfinite(r)
    if int(m.sum()) < 4:
        return np.zeros_like(x, dtype=float)
    med = float(np.nanmedian(r[m]))
    iqr = float(np.nanpercentile(r[m], 75) - np.nanpercentile(r[m], 25))
    scale = iqr / 1.349 if iqr > 1e-9 else float(np.nanstd(r[m]))
    scale = scale if scale > 1e-9 else 1.0
    return (x - med) / scale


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


def typewell_arrays(tw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    d = tw[["TVT", "GR"]].dropna().sort_values("TVT")
    x = d["TVT"].to_numpy(float)
    y = d["GR"].to_numpy(float)
    keep = np.r_[True, np.diff(x) > 1e-9]
    return x[keep], y[keep]


def project(tw_tvt: np.ndarray, tw_gr: np.ndarray, tvt_path: np.ndarray) -> np.ndarray:
    return np.interp(np.asarray(tvt_path, dtype=float), tw_tvt, tw_gr, left=np.nan, right=np.nan)


def derivative_projection(tw_tvt: np.ndarray, tw_gr: np.ndarray, tvt_path: np.ndarray, eps: float) -> np.ndarray:
    eps = max(float(eps), 1e-6)
    return (project(tw_tvt, tw_gr, tvt_path + eps) - project(tw_tvt, tw_gr, tvt_path - eps)) / (2.0 * eps)


def load_case(well: str, cfg: Config) -> dict:
    h = pd.read_csv(Path(cfg.data_dir) / f"{well}__horizontal_well.csv").sort_values("MD").reset_index(drop=True)
    tw = pd.read_csv(Path(cfg.data_dir) / f"{well}__typewell.csv")
    md = h["MD"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    gr_h = h["GR"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    if int(visible.sum()) < 8:
        raise ValueError("not enough visible TVT_input")
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_idx = np.flatnonzero((~visible) & np.isfinite(tvt) & (np.arange(len(md)) > anchor_idx))[:: max(1, int(cfg.stride))]
    if len(eval_idx) < 20:
        raise ValueError("not enough hidden eval points")
    tw_tvt, tw_gr = typewell_arrays(tw)
    anchor_tvt = float(tvt_input[anchor_idx])
    return {
        "well": well,
        "md": md[eval_idx],
        "tvt": tvt[eval_idx],
        "anchor_tvt": anchor_tvt,
        "gr_h": gr_h[eval_idx],
        "tw_tvt": tw_tvt,
        "tw_gr": tw_gr,
        "regime": classify_regime(tvt[eval_idx], anchor_tvt),
    }


def process_well(well: str, cfg_dict: dict) -> tuple[str, dict | None, str | None]:
    cfg = Config(**cfg_dict)
    try:
        d = load_case(well, cfg)
        tvt = np.asarray(d["tvt"], dtype=float)
        anchor = float(d["anchor_tvt"])
        tw_tvt = np.asarray(d["tw_tvt"], dtype=float)
        tw_gr = np.asarray(d["tw_gr"], dtype=float)
        y0 = project(tw_tvt, tw_gr, tvt)
        y0z = robust_z(y0)
        grhz = robust_z(np.asarray(d["gr_h"], dtype=float), y0)
        sens = derivative_projection(tw_tvt, tw_gr, tvt, cfg.finite_diff_ft)

        offsets = np.arange(cfg.offset_min, cfg.offset_max + 0.5 * cfg.offset_step, cfg.offset_step)
        betas = np.arange(cfg.beta_min, cfg.beta_max + 0.5 * cfg.beta_step, cfg.beta_step)

        offset_rows = []
        best_offset_amb = {"corr": -np.inf, "offset": 0.0, "tvt_rmse": 0.0, "gr_rmse_z": 0.0}
        for off in offsets:
            path = tvt + float(off)
            yf = project(tw_tvt, tw_gr, path)
            rho = corr(y0z, robust_z(yf, y0))
            tvt_def = rmse(path, tvt)
            gr_def = rmse(robust_z(yf, y0), y0z)
            offset_rows.append((float(off), float(rho), float(tvt_def), float(gr_def)))
            if abs(float(off)) >= cfg.min_tvt_deformation_ft and np.isfinite(rho) and rho > best_offset_amb["corr"]:
                best_offset_amb = {"corr": float(rho), "offset": float(off), "tvt_rmse": float(tvt_def), "gr_rmse_z": float(gr_def)}

        scale_rows = []
        best_scale_any = {"corr": -np.inf, "beta": 1.0, "tvt_rmse": 0.0, "gr_rmse_z": 0.0}
        best_scale_amb = {"corr": -np.inf, "beta": 1.0, "tvt_rmse": 0.0, "gr_rmse_z": 0.0}
        for beta in betas:
            path = anchor + float(beta) * (tvt - anchor)
            yf = project(tw_tvt, tw_gr, path)
            rho = corr(y0z, robust_z(yf, y0))
            tvt_def = rmse(path, tvt)
            gr_def = rmse(robust_z(yf, y0), y0z)
            scale_rows.append((float(beta), float(rho), float(tvt_def), float(gr_def)))
            if abs(float(beta) - 1.0) > 1e-9 and np.isfinite(rho) and rho > best_scale_any["corr"]:
                best_scale_any = {"corr": float(rho), "beta": float(beta), "tvt_rmse": float(tvt_def), "gr_rmse_z": float(gr_def)}
            if tvt_def >= cfg.min_tvt_deformation_ft and np.isfinite(rho) and rho > best_scale_amb["corr"]:
                best_scale_amb = {"corr": float(rho), "beta": float(beta), "tvt_rmse": float(tvt_def), "gr_rmse_z": float(gr_def)}
        if not np.isfinite(best_scale_amb["corr"]):
            best_scale_amb = best_scale_any

        # Coarse 2D grid for maximum ambiguity under scale+offset.
        best_combo_amb = {"corr": -np.inf, "beta": 1.0, "offset": 0.0, "tvt_rmse": 0.0, "gr_rmse_z": 0.0}
        combo_heat = np.full((len(betas), len(offsets)), np.nan, dtype=np.float32)
        for bi, beta in enumerate(betas):
            scaled = anchor + float(beta) * (tvt - anchor)
            for oi, off in enumerate(offsets):
                path = scaled + float(off)
                yf = project(tw_tvt, tw_gr, path)
                rho = corr(y0z, robust_z(yf, y0))
                combo_heat[bi, oi] = rho
                tvt_def = rmse(path, tvt)
                if tvt_def >= cfg.min_tvt_deformation_ft and np.isfinite(rho) and rho > best_combo_amb["corr"]:
                    best_combo_amb = {
                        "corr": float(rho),
                        "beta": float(beta),
                        "offset": float(off),
                        "tvt_rmse": float(tvt_def),
                        "gr_rmse_z": rmse(robust_z(yf, y0), y0z),
                    }

        return well, {
            "well": well,
            "regime": d["regime"],
            "n_eval": int(len(tvt)),
            "anchor_tvt": anchor,
            "tvt_range": float(np.nanmax(tvt) - np.nanmin(tvt)),
            "tvt_end_delta": float(tvt[-1] - anchor),
            "grh_vs_true_tsp_corr_z": corr(grhz, y0z),
            "sensitivity_abs_median": float(np.nanmedian(np.abs(sens))),
            "sensitivity_abs_p90": float(np.nanpercentile(np.abs(sens), 90)),
            "flat_sensitivity_frac": float(np.mean(np.abs(sens) < cfg.flat_grad_threshold)),
            "best_offset_amb_corr": float(best_offset_amb["corr"]),
            "best_offset_amb_offset": float(best_offset_amb["offset"]),
            "best_offset_amb_tvt_rmse": float(best_offset_amb["tvt_rmse"]),
            "best_offset_amb_gr_rmse_z": float(best_offset_amb["gr_rmse_z"]),
            "best_scale_amb_corr": float(best_scale_amb["corr"]),
            "best_scale_amb_beta": float(best_scale_amb["beta"]),
            "best_scale_amb_tvt_rmse": float(best_scale_amb["tvt_rmse"]),
            "best_scale_amb_gr_rmse_z": float(best_scale_amb["gr_rmse_z"]),
            "best_combo_amb_corr": float(best_combo_amb["corr"]),
            "best_combo_amb_beta": float(best_combo_amb["beta"]),
            "best_combo_amb_offset": float(best_combo_amb["offset"]),
            "best_combo_amb_tvt_rmse": float(best_combo_amb["tvt_rmse"]),
            "best_combo_amb_gr_rmse_z": float(best_combo_amb["gr_rmse_z"]),
            "_md": np.asarray(d["md"], dtype=np.float32),
            "_tvt": tvt.astype(np.float32),
            "_anchor": np.asarray([anchor], dtype=np.float32),
            "_gr_h_z": grhz.astype(np.float32),
            "_y0_z": y0z.astype(np.float32),
            "_sens": sens.astype(np.float32),
            "_offset_rows": np.asarray(offset_rows, dtype=np.float32),
            "_scale_rows": np.asarray(scale_rows, dtype=np.float32),
            "_combo_heat": combo_heat,
            "_offsets": offsets.astype(np.float32),
            "_betas": betas.astype(np.float32),
        }, None
    except Exception:
        return well, None, traceback.format_exc()


def plot_case(r: dict, out_dir: Path) -> None:
    md = r["_md"]
    tvt = r["_tvt"]
    anchor = float(r["_anchor"][0])
    offsets = r["_offsets"]
    betas = r["_betas"]
    heat = r["_combo_heat"]

    f_offset = tvt + float(r["best_offset_amb_offset"])
    f_scale = anchor + float(r["best_scale_amb_beta"]) * (tvt - anchor)
    f_combo = anchor + float(r["best_combo_amb_beta"]) * (tvt - anchor) + float(r["best_combo_amb_offset"])

    fig, ax = plt.subplots(3, 2, figsize=(14, 10))
    ax[0, 0].plot(md, tvt, color="black", lw=1.3, label="TVT true")
    ax[0, 0].plot(md, f_offset, lw=0.9, label=f"offset {r['best_offset_amb_offset']:.1f}ft")
    ax[0, 0].plot(md, f_scale, lw=0.9, label=f"scale beta={r['best_scale_amb_beta']:.2f}")
    ax[0, 0].plot(md, f_combo, lw=0.9, label=f"combo beta={r['best_combo_amb_beta']:.2f}, off={r['best_combo_amb_offset']:.1f}")
    ax[0, 0].axhline(anchor, color="0.5", lw=0.8, ls="--", label="anchor")
    ax[0, 0].set_ylabel("TVT")
    ax[0, 0].legend(fontsize=7)
    ax[0, 0].grid(alpha=0.2)

    ax[1, 0].plot(md, r["_y0_z"], color="black", lw=1.1, label="GR_type(TVT true)")
    ax[1, 0].plot(md, r["_gr_h_z"], color="tab:gray", lw=0.8, alpha=0.8, label="GR_h robust-z")
    ax[1, 0].set_ylabel("GR z")
    ax[1, 0].legend(fontsize=7)
    ax[1, 0].grid(alpha=0.2)

    ax[2, 0].plot(md, r["_sens"], color="tab:red", lw=0.9)
    ax[2, 0].axhline(0, color="0.4", lw=0.8)
    ax[2, 0].set_ylabel("d GR_type / d TVT")
    ax[2, 0].set_xlabel("MD")
    ax[2, 0].grid(alpha=0.2)

    off_rows = r["_offset_rows"]
    scale_rows = r["_scale_rows"]
    ax[0, 1].plot(off_rows[:, 0], off_rows[:, 1], color="tab:blue")
    ax[0, 1].axhline(0.9, color="0.5", ls="--", lw=0.8)
    ax[0, 1].axvline(0, color="0.5", ls="--", lw=0.8)
    ax[0, 1].set_title("Offset: corr(GR(TVT), GR(TVT+c))")
    ax[0, 1].set_xlabel("offset ft")
    ax[0, 1].set_ylabel("corr")
    ax[0, 1].grid(alpha=0.2)

    ax[1, 1].plot(scale_rows[:, 0], scale_rows[:, 1], color="tab:green")
    ax[1, 1].axhline(0.9, color="0.5", ls="--", lw=0.8)
    ax[1, 1].axvline(1, color="0.5", ls="--", lw=0.8)
    ax[1, 1].set_title("Scale: corr(GR(TVT), GR(anchor + beta*(TVT-anchor)))")
    ax[1, 1].set_xlabel("beta")
    ax[1, 1].set_ylabel("corr")
    ax[1, 1].grid(alpha=0.2)

    im = ax[2, 1].imshow(
        heat,
        origin="lower",
        aspect="auto",
        extent=[float(offsets[0]), float(offsets[-1]), float(betas[0]), float(betas[-1])],
        cmap="viridis",
        vmin=-1,
        vmax=1,
    )
    ax[2, 1].axvline(0, color="white", lw=0.8, alpha=0.8)
    ax[2, 1].axhline(1, color="white", lw=0.8, alpha=0.8)
    ax[2, 1].set_xlabel("offset ft")
    ax[2, 1].set_ylabel("beta")
    ax[2, 1].set_title("Scale+offset projection correlation")
    fig.colorbar(im, ax=ax[2, 1], fraction=0.046, pad=0.04)

    fig.suptitle(
        f"{r['well']} | {r['regime']} | true GR corr={r['grh_vs_true_tsp_corr_z']:.2f} | "
        f"flat sensitivity={100*r['flat_sensitivity_frac']:.1f}%"
    )
    fig.tight_layout()
    fig.savefig(out_dir / f"{r['well']}_{r['regime']}_tsp_f_tvt_audit.png", dpi=150)
    plt.close(fig)


def write_report(results: list[dict], errors: dict[str, str], cfg: Config, out_dir: Path) -> None:
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "tsp_transform_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    lines = [f"# TSP f(TVT) Transform Audit - {len(results)} wells", ""]
    if not meta.empty:
        cols = [
            "grh_vs_true_tsp_corr_z",
            "sensitivity_abs_median",
            "flat_sensitivity_frac",
            "best_offset_amb_corr",
            "best_scale_amb_corr",
            "best_combo_amb_corr",
            "best_combo_amb_tvt_rmse",
        ]
        lines.append("## Global medians")
        lines.append(meta[cols].median().round(3).to_string())
        lines.append("")
        lines.append("## By regime")
        lines.append(meta.groupby("regime")[cols].agg(["count", "median", "mean"]).round(3).to_string())
        lines.append("")
        high_combo = int((meta["best_combo_amb_corr"] >= cfg.high_corr_threshold).sum())
        lines.append(
            f"High-ambiguity combo cases corr>={cfg.high_corr_threshold:.2f} with deformation>={cfg.min_tvt_deformation_ft:.1f}ft: "
            f"{high_combo}/{len(meta)}"
        )
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {**asdict(cfg), "n_wells": int(len(results)), "n_errors": int(len(errors))}
    if not meta.empty:
        summary["median_grh_vs_true_tsp_corr_z"] = float(meta["grh_vs_true_tsp_corr_z"].median())
        summary["median_flat_sensitivity_frac"] = float(meta["flat_sensitivity_frac"].median())
        summary["median_best_combo_amb_corr"] = float(meta["best_combo_amb_corr"].median())
        summary["median_best_combo_amb_tvt_rmse"] = float(meta["best_combo_amb_tvt_rmse"].median())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    wells = sorted(os.path.basename(f).split("__")[0] for f in os.listdir(cfg.data_dir) if f.endswith("__horizontal_well.csv"))
    if cfg.max_wells > 0:
        wells = wells[: cfg.max_wells]
    results: list[dict] = []
    errors: dict[str, str] = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_well, w, cfg_dict): w for w in wells}
        for i, fut in enumerate(as_completed(futs), 1):
            w, r, err = fut.result()
            if err:
                errors[w] = err
            elif r is not None:
                results.append(r)
            if i % 100 == 0:
                print(f"[tsp-transform] {i}/{len(wells)} done results={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)

    if results and cfg.plot_examples > 0:
        rng = np.random.default_rng(cfg.seed)
        by_regime: list[dict] = []
        for _, group in pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results]).groupby("regime"):
            picks = group.sort_values("best_combo_amb_corr", ascending=False).head(2)["well"].tolist()
            by_regime.extend([r for r in results if r["well"] in picks])
        remaining = [r for r in results if r not in by_regime]
        if remaining and len(by_regime) < cfg.plot_examples:
            by_regime.extend(list(rng.choice(remaining, size=min(len(remaining), cfg.plot_examples - len(by_regime)), replace=False)))
        seen: set[str] = set()
        for r in by_regime[: cfg.plot_examples]:
            if r["well"] in seen:
                continue
            seen.add(r["well"])
            plot_case(r, fig_dir)
    print(f"[tsp-transform] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--jobs", type=int, default=Config.jobs)
    p.add_argument("--stride", type=int, default=Config.stride)
    p.add_argument("--max-wells", type=int, default=Config.max_wells)
    p.add_argument("--offset-min", type=float, default=Config.offset_min)
    p.add_argument("--offset-max", type=float, default=Config.offset_max)
    p.add_argument("--offset-step", type=float, default=Config.offset_step)
    p.add_argument("--beta-min", type=float, default=Config.beta_min)
    p.add_argument("--beta-max", type=float, default=Config.beta_max)
    p.add_argument("--beta-step", type=float, default=Config.beta_step)
    p.add_argument("--finite-diff-ft", type=float, default=Config.finite_diff_ft)
    p.add_argument("--flat-grad-threshold", type=float, default=Config.flat_grad_threshold)
    p.add_argument("--high-corr-threshold", type=float, default=Config.high_corr_threshold)
    p.add_argument("--min-tvt-deformation-ft", type=float, default=Config.min_tvt_deformation_ft)
    p.add_argument("--plot-examples", type=int, default=Config.plot_examples)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
