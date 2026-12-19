#!/usr/bin/env python3
"""Angle/similarity correction around structural kriging using GR correlation.

The structural kriging baseline predicts a plausible TVT trajectory but often
with an angle-like drift.  This audit keeps the trajectory anchored and only
tests small similarity corrections:

    TVT_corr = TVT_anchor + beta * (TVT_krig - TVT_anchor)

Optionally a progressive tail offset can be added.  The correction is selected
only from candidates whose projected typewell GR has correlation in a requested
band with GR_h.  This is deliberately a local correction around the krigged
trajectory, not an unconstrained typewell reader.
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

from run_structural_kriging_oof import KrigingConfig, predict_well

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"
DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


@dataclass
class Config:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/structural_kriging_angle_similarity_correction"
    jobs: int = 24
    stride: int = 4
    max_wells: int = 0
    kriging_config: str = "outputs/structural_kriging_blend_tail_clip003_full/config.json"
    beta_min: float = 0.50
    beta_max: float = 1.50
    beta_step: float = 0.025
    offset_min: float = 0.0
    offset_max: float = 0.0
    offset_step: float = 5.0
    corr_low: float = 0.5
    corr_high: float = 0.8
    min_corr_gain: float = 0.02
    smooth_md_ft: float = 64.0
    selection_mode: str = "min_deformation_in_band"
    gr_source: str = "raw"
    grcorr_npz_dir: str = ""
    plot_examples: int = 16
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


def median_step(x: np.ndarray) -> float:
    d = np.diff(np.asarray(x, dtype=float))
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.nanmedian(d)) if len(d) else 1.0


def rolling_mean_by_md(md: np.ndarray, y: np.ndarray, width_ft: float) -> np.ndarray:
    rows = max(3, int(round(float(width_ft) / max(median_step(md), 1e-6))))
    if rows % 2 == 0:
        rows += 1
    return (
        pd.Series(np.asarray(y, dtype=float))
        .interpolate()
        .bfill()
        .ffill()
        .rolling(rows, center=True, min_periods=max(2, rows // 5))
        .mean()
        .bfill()
        .ffill()
        .to_numpy(float)
    )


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


def project_typewell_gr(tw: pd.DataFrame, tvt_path: np.ndarray) -> np.ndarray:
    d = tw[["TVT", "GR"]].dropna().sort_values("TVT")
    x = d["TVT"].to_numpy(float)
    y = d["GR"].to_numpy(float)
    keep = np.r_[True, np.diff(x) > 1e-9]
    return np.interp(np.asarray(tvt_path, dtype=float), x[keep], y[keep], left=np.nan, right=np.nan)


def load_gr_signal(well: str, h: pd.DataFrame, md_eval: np.ndarray, cfg: Config) -> np.ndarray:
    if cfg.gr_source == "raw":
        return np.interp(md_eval, h["MD"].to_numpy(float), h["GR"].to_numpy(float), left=np.nan, right=np.nan)
    if cfg.gr_source == "corrected_npz":
        if not cfg.grcorr_npz_dir:
            raise ValueError("--grcorr-npz-dir is required when --gr-source corrected_npz")
        fp = Path(cfg.grcorr_npz_dir) / f"{well}.npz"
        if not fp.exists():
            raise FileNotFoundError(str(fp))
        z = np.load(fp)
        md_key = "MD" if "MD" in z.files else "md"
        gr_key = "GR_corr" if "GR_corr" in z.files else ("gr_corr" if "gr_corr" in z.files else "GR")
        return np.interp(md_eval, z[md_key].astype(float), z[gr_key].astype(float), left=np.nan, right=np.nan)
    raise ValueError(f"unknown gr_source={cfg.gr_source!r}")


def anchored_similarity_candidates(base: np.ndarray, anchor_tvt: float, dist: np.ndarray, cfg: Config):
    betas = np.arange(float(cfg.beta_min), float(cfg.beta_max) + 0.5 * float(cfg.beta_step), float(cfg.beta_step))
    if float(cfg.offset_max) == 0.0 and float(cfg.offset_min) == 0.0:
        offsets = np.array([0.0], dtype=float)
    else:
        offsets = np.arange(float(cfg.offset_min), float(cfg.offset_max) + 0.5 * float(cfg.offset_step), float(cfg.offset_step))
    ramp = np.asarray(dist, dtype=float)
    ramp = ramp / max(float(np.nanmax(np.abs(ramp))), 1e-6)
    ramp = np.clip(ramp, 0.0, 1.0)
    for beta in betas:
        scaled = float(anchor_tvt) + float(beta) * (np.asarray(base, dtype=float) - float(anchor_tvt))
        for off in offsets:
            yield float(beta), float(off), (scaled + float(off) * ramp)


def choose_candidate(rows: list[dict], rho_initial: float, cfg: Config) -> dict:
    finite = [r for r in rows if np.isfinite(r["rho"])]
    if not finite:
        return {"beta": 1.0, "offset": 0.0, "rho": float("nan"), "accepted": False, "reason": "no_finite_corr"}
    rho_max = max(float(r["rho"]) for r in finite)
    in_band = [
        r
        for r in finite
        if float(cfg.corr_low) <= float(r["rho"]) <= float(cfg.corr_high)
        and float(r["rho"]) >= float(rho_initial) + float(cfg.min_corr_gain)
    ]
    if not in_band:
        if rho_max < float(cfg.corr_low):
            reason = "rho_below_low"
        elif rho_max > float(cfg.corr_high):
            reason = "rho_above_high_or_no_gain"
        else:
            reason = "no_corr_gain"
        return {"beta": 1.0, "offset": 0.0, "rho": rho_max, "accepted": False, "reason": reason}
    if cfg.selection_mode == "max_corr_in_band":
        best = max(in_band, key=lambda r: (r["rho"], -r["penalty"]))
    else:
        best = min(in_band, key=lambda r: (r["penalty"], -r["rho"]))
    return {**best, "accepted": True, "reason": "accepted"}


def load_kriging_cfg(path: str, outer: Config) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = set(KrigingConfig.__dataclass_fields__.keys())
    raw = {k: v for k, v in raw.items() if k in allowed}
    raw["data_dir"] = outer.data_dir
    raw["stride"] = outer.stride
    return asdict(KrigingConfig(**raw))


def process_well(well: str, cfg_dict: dict, krig_cfg: dict) -> tuple[str, dict | None, str | None]:
    cfg = Config(**cfg_dict)
    try:
        r = predict_well(well, krig_cfg)
        h = pd.read_csv(Path(cfg.data_dir) / f"{well}__horizontal_well.csv").sort_values("MD").reset_index(drop=True)
        tw = pd.read_csv(Path(cfg.data_dir) / f"{well}__typewell.csv")
        md = np.asarray(r["_md"], dtype=float)
        true = np.asarray(r["_true"], dtype=float)
        hold = np.asarray(r["_hold"], dtype=float)
        base = np.asarray(r["_krig"], dtype=float)
        anchor_tvt = float(r["anchor_tvt"])
        dist = np.asarray(r["_dist"], dtype=float)
        gr_h = load_gr_signal(well, h, md, cfg)
        gr_h_s = rolling_mean_by_md(md, gr_h, cfg.smooth_md_ft)

        gr_base = rolling_mean_by_md(md, project_typewell_gr(tw, base), cfg.smooth_md_ft)
        gr_true = rolling_mean_by_md(md, project_typewell_gr(tw, true), cfg.smooth_md_ft)
        rho_initial = corr(gr_h_s, gr_base)
        candidate_rows: list[dict] = []
        oracle = {"rmse": rmse(base, true), "beta": 1.0, "offset": 0.0, "rho": rho_initial}
        for beta, offset, pred in anchored_similarity_candidates(base, anchor_tvt, dist, cfg):
            gr_pred = rolling_mean_by_md(md, project_typewell_gr(tw, pred), cfg.smooth_md_ft)
            rho = corr(gr_h_s, gr_pred)
            tvt_rmse = rmse(pred, true)
            penalty = abs(beta - 1.0) + abs(offset) / 50.0
            row = {"beta": beta, "offset": offset, "rho": rho, "penalty": penalty, "rmse": tvt_rmse}
            candidate_rows.append(row)
            if np.isfinite(tvt_rmse) and tvt_rmse < oracle["rmse"]:
                oracle = row
        chosen = choose_candidate(candidate_rows, rho_initial, cfg)
        corrected = anchor_tvt + float(chosen["beta"]) * (base - anchor_tvt)
        if float(chosen["offset"]) != 0.0:
            ramp = dist / max(float(np.nanmax(np.abs(dist))), 1e-6)
            corrected = corrected + float(chosen["offset"]) * np.clip(ramp, 0.0, 1.0)
        if not chosen["accepted"]:
            corrected = base.copy()
        gr_corrected = rolling_mean_by_md(md, project_typewell_gr(tw, corrected), cfg.smooth_md_ft)
        regime = classify_regime(true, anchor_tvt)
        return well, {
            "well": well,
            "regime": regime,
            "n_eval": int(len(true)),
            "anchor_tvt": anchor_tvt,
            "rmse_hold": rmse(hold, true),
            "rmse_krig": rmse(base, true),
            "rmse_corrected": rmse(corrected, true),
            "rmse_oracle_similarity": float(oracle["rmse"]),
            "rho_initial": rho_initial,
            "rho_corrected": corr(gr_h_s, gr_corrected),
            "rho_true": corr(gr_h_s, gr_true),
            "rho_selected_max": float(chosen["rho"]),
            "accepted": bool(chosen["accepted"]),
            "reason": str(chosen["reason"]),
            "selected_beta": float(chosen["beta"]),
            "selected_offset": float(chosen["offset"]),
            "oracle_beta": float(oracle["beta"]),
            "oracle_offset": float(oracle["offset"]),
            "oracle_rho": float(oracle["rho"]),
            "_md": md.astype(np.float32),
            "_true": true.astype(np.float32),
            "_hold": hold.astype(np.float32),
            "_krig": base.astype(np.float32),
            "_corrected": corrected.astype(np.float32),
            "_gr_h": gr_h.astype(np.float32),
            "_gr_h_s": gr_h_s.astype(np.float32),
            "_gr_krig": gr_base.astype(np.float32),
            "_gr_corrected": gr_corrected.astype(np.float32),
            "_dist": dist.astype(np.float32),
        }, None
    except Exception:
        return well, None, traceback.format_exc()


def write_report(results: list[dict], errors: dict[str, str], cfg: Config, out_dir: Path) -> None:
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    lines = [f"# Structural Kriging Angle Similarity Correction - {len(results)} wells", ""]
    if not meta.empty:
        for name in ["hold", "krig", "corrected", "oracle_similarity"]:
            lines.append(
                f"{name:18s} median={meta[f'rmse_{name}'].median():.3f} mean={meta[f'rmse_{name}'].mean():.3f}"
            )
        lines.append("")
        lines.append(f"accepted: {int(meta['accepted'].sum())}/{len(meta)}")
        lines.append(f"corrected < krig: {int((meta['rmse_corrected'] < meta['rmse_krig']).sum())}/{len(meta)}")
        lines.append(f"corrected < hold: {int((meta['rmse_corrected'] < meta['rmse_hold']).sum())}/{len(meta)}")
        lines.append(f"oracle_similarity < krig: {int((meta['rmse_oracle_similarity'] < meta['rmse_krig']).sum())}/{len(meta)}")
        lines.append("")
        lines.append("## By Regime")
        lines.append(
            meta.groupby("regime")[["rmse_hold", "rmse_krig", "rmse_corrected", "rmse_oracle_similarity", "rho_initial", "rho_true"]]
            .agg(["count", "median", "mean"])
            .round(3)
            .to_string()
        )
        lines.append("")
        lines.append("## Selection Reasons")
        lines.append(meta["reason"].value_counts().to_string())
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {**asdict(cfg), "n_wells": int(len(results)), "n_errors": int(len(errors))}
    if not meta.empty:
        for name in ["hold", "krig", "corrected", "oracle_similarity"]:
            summary[f"median_rmse_{name}"] = float(meta[f"rmse_{name}"].median())
            summary[f"mean_rmse_{name}"] = float(meta[f"rmse_{name}"].mean())
        summary["accepted"] = int(meta["accepted"].sum())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def plot_examples(results: list[dict], out_dir: Path, n: int, seed: int) -> None:
    if n <= 0 or not results:
        return
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ranked = sorted(results, key=lambda r: r["rmse_krig"] - r["rmse_corrected"], reverse=True)
    picks = ranked[: max(4, n // 2)]
    remaining = [r for r in results if r not in picks]
    if remaining and len(picks) < n:
        picks += list(rng.choice(remaining, size=min(len(remaining), n - len(picks)), replace=False))
    seen: set[str] = set()
    for r in picks[:n]:
        if r["well"] in seen:
            continue
        seen.add(r["well"])
        fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        ax[0].plot(r["_md"], r["_true"], color="black", lw=1.3, label="true TVT")
        ax[0].plot(r["_md"], r["_hold"], color="0.55", lw=0.9, label="H0")
        ax[0].plot(r["_md"], r["_krig"], color="tab:red", lw=1.0, label="krig")
        ax[0].plot(r["_md"], r["_corrected"], color="tab:green", lw=1.1, label="angle-corrected")
        ax[0].set_ylabel("TVT")
        ax[0].grid(alpha=0.2)
        ax[0].legend(fontsize=8)
        ax[0].set_title(
            f"{r['well']} {r['regime']} | krig={r['rmse_krig']:.2f} corr={r['rmse_corrected']:.2f} "
            f"beta={r['selected_beta']:.3f} rho={r['rho_corrected']:.2f} accepted={r['accepted']}"
        )
        ax[1].plot(r["_md"], r["_gr_h_s"], color="black", lw=1.0, label="GR_h smooth")
        ax[1].plot(r["_md"], r["_gr_krig"], color="tab:red", lw=0.9, label="GR_type(krig)")
        ax[1].plot(r["_md"], r["_gr_corrected"], color="tab:green", lw=0.9, label="GR_type(corrected)")
        ax[1].set_xlabel("MD")
        ax[1].set_ylabel("GR")
        ax[1].grid(alpha=0.2)
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{r['well']}_{r['regime']}_angle_similarity.png", dpi=150)
        plt.close(fig)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    krig_cfg = load_kriging_cfg(cfg.kriging_config, cfg)
    wells = sorted(os.path.basename(f).split("__")[0] for f in os.listdir(cfg.data_dir) if f.endswith("__horizontal_well.csv"))
    if cfg.max_wells > 0:
        wells = wells[: cfg.max_wells]
    results: list[dict] = []
    errors: dict[str, str] = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_well, w, cfg_dict, krig_cfg): w for w in wells}
        for i, fut in enumerate(as_completed(futs), 1):
            w, r, err = fut.result()
            if err:
                errors[w] = err
            elif r is not None:
                results.append(r)
            if i % 100 == 0:
                print(f"[angle-corr] {i}/{len(wells)} done results={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)
    plot_examples(results, out_dir, cfg.plot_examples, cfg.seed)
    print(f"[angle-corr] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--jobs", type=int, default=Config.jobs)
    p.add_argument("--stride", type=int, default=Config.stride)
    p.add_argument("--max-wells", type=int, default=Config.max_wells)
    p.add_argument("--kriging-config", default=Config.kriging_config)
    p.add_argument("--beta-min", type=float, default=Config.beta_min)
    p.add_argument("--beta-max", type=float, default=Config.beta_max)
    p.add_argument("--beta-step", type=float, default=Config.beta_step)
    p.add_argument("--offset-min", type=float, default=Config.offset_min)
    p.add_argument("--offset-max", type=float, default=Config.offset_max)
    p.add_argument("--offset-step", type=float, default=Config.offset_step)
    p.add_argument("--corr-low", type=float, default=Config.corr_low)
    p.add_argument("--corr-high", type=float, default=Config.corr_high)
    p.add_argument("--min-corr-gain", type=float, default=Config.min_corr_gain)
    p.add_argument("--smooth-md-ft", type=float, default=Config.smooth_md_ft)
    p.add_argument("--selection-mode", choices=["min_deformation_in_band", "max_corr_in_band"], default=Config.selection_mode)
    p.add_argument("--gr-source", choices=["raw", "corrected_npz"], default=Config.gr_source)
    p.add_argument("--grcorr-npz-dir", default=Config.grcorr_npz_dir)
    p.add_argument("--plot-examples", type=int, default=Config.plot_examples)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
