#!/usr/bin/env python3
"""Search a nonlinear TVT reparameterization through true stratigraphic projection.

We start from a structural kriging prediction t_k(MD) and search a function f
such that the true stratigraphic projection

    GR_type(f(t_k(MD)))

is positively correlated with the measured horizontal GR_h(MD).

This script deliberately does not force the anchor.  Anchor preservation can be
added later as a penalty or a constrained family, but the first question is
whether the TSP correlation can identify a useful reparameterization of the
krigged TVT axis.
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


@dataclass
class Config:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/krig_tsp_reparameterization_search"
    jobs: int = 24
    stride: int = 4
    max_wells: int = 0
    kriging_config: str = "outputs/structural_kriging_blend_tail_clip003_full/config.json"
    offset_min: float = -40.0
    offset_max: float = 40.0
    offset_step: float = 4.0
    beta_min: float = 0.60
    beta_max: float = 1.40
    beta_step: float = 0.05
    curvature_min: float = -0.50
    curvature_max: float = 0.50
    curvature_step: float = 0.10
    smooth_md_ft: float = 64.0
    min_positive_corr: float = 0.0
    corr_gain_weight: float = 1.0
    deformation_penalty: float = 0.0
    require_monotone_f: bool = False
    min_dfdt: float = 0.05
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


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    m = np.isfinite(x)
    if int(m.sum()) < 4:
        return np.zeros_like(x, dtype=float)
    med = float(np.nanmedian(x[m]))
    iqr = float(np.nanpercentile(x[m], 75) - np.nanpercentile(x[m], 25))
    scale = iqr / 1.349 if iqr > 1e-9 else float(np.nanstd(x[m]))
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


def project_gr(tw_tvt: np.ndarray, tw_gr: np.ndarray, tvt_path: np.ndarray) -> np.ndarray:
    return np.interp(np.asarray(tvt_path, dtype=float), tw_tvt, tw_gr, left=np.nan, right=np.nan)


def load_kriging_cfg(path: str, outer: Config) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = set(KrigingConfig.__dataclass_fields__.keys())
    raw = {k: v for k, v in raw.items() if k in allowed}
    raw["data_dir"] = outer.data_dir
    raw["stride"] = outer.stride
    return asdict(KrigingConfig(**raw))


def affine_transform(t: np.ndarray, center: float, offset: float, beta: float) -> np.ndarray:
    u = np.asarray(t, dtype=float) - float(center)
    return float(center) + float(offset) + float(beta) * u


def quadratic_transform(t: np.ndarray, center: float, scale: float, offset: float, beta: float, curvature: float) -> np.ndarray:
    u = np.asarray(t, dtype=float) - float(center)
    s = max(float(scale), 1e-6)
    return float(center) + float(offset) + float(beta) * u + float(curvature) * (u * u / s)


def quadratic_min_dfdt(t: np.ndarray, center: float, scale: float, beta: float, curvature: float) -> float:
    u = np.asarray(t, dtype=float) - float(center)
    s = max(float(scale), 1e-6)
    deriv = float(beta) + 2.0 * float(curvature) * u / s
    return float(np.nanmin(deriv))


def score_path(md: np.ndarray, gr_h_z: np.ndarray, tw_tvt: np.ndarray, tw_gr: np.ndarray, path: np.ndarray, cfg: Config) -> tuple[float, np.ndarray]:
    gr = rolling_mean_by_md(md, project_gr(tw_tvt, tw_gr, path), cfg.smooth_md_ft)
    return corr(gr_h_z, robust_z(gr)), gr


def search_family(
    family: str,
    md: np.ndarray,
    gr_h_z: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    krig: np.ndarray,
    true: np.ndarray,
    cfg: Config,
) -> tuple[dict, dict]:
    center = float(np.nanmedian(krig))
    scale = float(np.nanpercentile(np.abs(krig - center), 90))
    scale = max(scale, 10.0)
    offsets = np.arange(cfg.offset_min, cfg.offset_max + 0.5 * cfg.offset_step, cfg.offset_step)
    betas = np.arange(cfg.beta_min, cfg.beta_max + 0.5 * cfg.beta_step, cfg.beta_step)
    curvatures = np.array([0.0], dtype=float)
    if family == "quadratic":
        curvatures = np.arange(cfg.curvature_min, cfg.curvature_max + 0.5 * cfg.curvature_step, cfg.curvature_step)

    best_corr = {
        "family": family,
        "rho": -np.inf,
        "offset": 0.0,
        "beta": 1.0,
        "curvature": 0.0,
        "rmse_tvt": rmse(krig, true),
        "deformation": 0.0,
        "min_dfdt": 1.0,
        "path": krig.copy(),
        "gr": rolling_mean_by_md(md, project_gr(tw_tvt, tw_gr, krig), cfg.smooth_md_ft),
    }
    best_oracle = dict(best_corr)
    best_oracle["rmse_tvt"] = float("inf")

    for beta in betas:
        for curvature in curvatures:
            if family == "quadratic":
                min_dfdt = quadratic_min_dfdt(krig, center, scale, beta, curvature)
                if cfg.require_monotone_f and min_dfdt < cfg.min_dfdt:
                    continue
            else:
                min_dfdt = float(beta)
                if cfg.require_monotone_f and min_dfdt < cfg.min_dfdt:
                    continue
            for offset in offsets:
                if family == "quadratic":
                    path = quadratic_transform(krig, center, scale, offset, beta, curvature)
                else:
                    path = affine_transform(krig, center, offset, beta)
                rho, gr = score_path(md, gr_h_z, tw_tvt, tw_gr, path, cfg)
                tvt_rmse = rmse(path, true)
                deform = rmse(path, krig)
                objective = float(rho) * cfg.corr_gain_weight - cfg.deformation_penalty * deform if np.isfinite(rho) else -np.inf
                current = (
                    float(best_corr["rho"]) * cfg.corr_gain_weight
                    - cfg.deformation_penalty * float(best_corr["deformation"])
                    if np.isfinite(float(best_corr["rho"]))
                    else -np.inf
                )
                if np.isfinite(rho) and rho >= cfg.min_positive_corr and objective > current:
                    best_corr = {
                        "family": family,
                        "rho": float(rho),
                        "offset": float(offset),
                        "beta": float(beta),
                        "curvature": float(curvature),
                        "rmse_tvt": float(tvt_rmse),
                        "deformation": float(deform),
                        "min_dfdt": float(min_dfdt),
                        "path": path.astype(np.float32),
                        "gr": gr.astype(np.float32),
                    }
                if np.isfinite(tvt_rmse) and tvt_rmse < float(best_oracle["rmse_tvt"]):
                    best_oracle = {
                        "family": family,
                        "rho": float(rho),
                        "offset": float(offset),
                        "beta": float(beta),
                        "curvature": float(curvature),
                        "rmse_tvt": float(tvt_rmse),
                        "deformation": float(deform),
                        "min_dfdt": float(min_dfdt),
                        "path": path.astype(np.float32),
                        "gr": gr.astype(np.float32),
                    }
    return best_corr, best_oracle


def process_well(well: str, cfg_dict: dict, krig_cfg: dict) -> tuple[str, dict | None, str | None]:
    cfg = Config(**cfg_dict)
    try:
        pred = predict_well(well, krig_cfg)
        h = pd.read_csv(Path(cfg.data_dir) / f"{well}__horizontal_well.csv").sort_values("MD").reset_index(drop=True)
        tw = pd.read_csv(Path(cfg.data_dir) / f"{well}__typewell.csv")
        tw_tvt, tw_gr = typewell_arrays(tw)
        md = np.asarray(pred["_md"], dtype=float)
        true = np.asarray(pred["_true"], dtype=float)
        krig = np.asarray(pred["_krig"], dtype=float)
        hold = np.asarray(pred["_hold"], dtype=float)
        gr_h = np.interp(md, h["MD"].to_numpy(float), h["GR"].to_numpy(float), left=np.nan, right=np.nan)
        gr_h_s = rolling_mean_by_md(md, gr_h, cfg.smooth_md_ft)
        gr_h_z = robust_z(gr_h_s)
        gr_identity = rolling_mean_by_md(md, project_gr(tw_tvt, tw_gr, krig), cfg.smooth_md_ft)
        gr_true = rolling_mean_by_md(md, project_gr(tw_tvt, tw_gr, true), cfg.smooth_md_ft)
        rho_identity = corr(gr_h_z, robust_z(gr_identity))
        rho_true = corr(gr_h_z, robust_z(gr_true))
        best_affine, oracle_affine = search_family("affine", md, gr_h_z, tw_tvt, tw_gr, krig, true, cfg)
        best_quad, oracle_quad = search_family("quadratic", md, gr_h_z, tw_tvt, tw_gr, krig, true, cfg)
        best = best_quad if best_quad["rho"] > best_affine["rho"] else best_affine
        oracle = oracle_quad if oracle_quad["rmse_tvt"] < oracle_affine["rmse_tvt"] else oracle_affine
        anchor_tvt = float(pred["anchor_tvt"])
        return well, {
            "well": well,
            "regime": classify_regime(true, anchor_tvt),
            "n_eval": int(len(true)),
            "anchor_tvt": anchor_tvt,
            "rmse_hold": rmse(hold, true),
            "rmse_krig": rmse(krig, true),
            "rho_identity": float(rho_identity),
            "rho_true_tsp": float(rho_true),
            "best_family": str(best["family"]),
            "best_rho": float(best["rho"]),
            "best_rmse_tvt": float(best["rmse_tvt"]),
            "best_deformation": float(best["deformation"]),
            "best_offset": float(best["offset"]),
            "best_beta": float(best["beta"]),
            "best_curvature": float(best["curvature"]),
            "best_min_dfdt": float(best["min_dfdt"]),
            "affine_rho": float(best_affine["rho"]),
            "affine_rmse_tvt": float(best_affine["rmse_tvt"]),
            "affine_offset": float(best_affine["offset"]),
            "affine_beta": float(best_affine["beta"]),
            "quadratic_rho": float(best_quad["rho"]),
            "quadratic_rmse_tvt": float(best_quad["rmse_tvt"]),
            "quadratic_offset": float(best_quad["offset"]),
            "quadratic_beta": float(best_quad["beta"]),
            "quadratic_curvature": float(best_quad["curvature"]),
            "oracle_family": str(oracle["family"]),
            "oracle_rho": float(oracle["rho"]),
            "oracle_rmse_tvt": float(oracle["rmse_tvt"]),
            "oracle_offset": float(oracle["offset"]),
            "oracle_beta": float(oracle["beta"]),
            "oracle_curvature": float(oracle["curvature"]),
            "_md": md.astype(np.float32),
            "_true": true.astype(np.float32),
            "_hold": hold.astype(np.float32),
            "_krig": krig.astype(np.float32),
            "_best": np.asarray(best["path"], dtype=np.float32),
            "_oracle": np.asarray(oracle["path"], dtype=np.float32),
            "_gr_h_z": gr_h_z.astype(np.float32),
            "_gr_identity_z": robust_z(gr_identity).astype(np.float32),
            "_gr_best_z": robust_z(np.asarray(best["gr"], dtype=float)).astype(np.float32),
            "_gr_true_z": robust_z(gr_true).astype(np.float32),
        }, None
    except Exception:
        return well, None, traceback.format_exc()


def write_report(results: list[dict], errors: dict[str, str], cfg: Config, out_dir: Path) -> None:
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "reparameterization_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    lines = [f"# Krig TSP Reparameterization Search - {len(results)} wells", ""]
    if not meta.empty:
        rows = [
            ("H0", "rmse_hold"),
            ("krig", "rmse_krig"),
            ("best_by_corr", "best_rmse_tvt"),
            ("oracle_family", "oracle_rmse_tvt"),
        ]
        for label, col in rows:
            lines.append(f"{label:16s} median={meta[col].median():.3f} mean={meta[col].mean():.3f}")
        lines += [
            "",
            f"best_by_corr < krig: {int((meta['best_rmse_tvt'] < meta['rmse_krig']).sum())}/{len(meta)}",
            f"oracle_family < krig: {int((meta['oracle_rmse_tvt'] < meta['rmse_krig']).sum())}/{len(meta)}",
            f"positive best corr: {int((meta['best_rho'] > 0).sum())}/{len(meta)}",
            "",
            "## Correlation medians",
            meta[["rho_identity", "best_rho", "rho_true_tsp", "oracle_rho"]].median().round(3).to_string(),
            "",
            "## By regime",
            meta.groupby("regime")[
                ["rmse_hold", "rmse_krig", "best_rmse_tvt", "oracle_rmse_tvt", "rho_identity", "best_rho", "rho_true_tsp"]
            ]
            .agg(["count", "median", "mean"])
            .round(3)
            .to_string(),
            "",
            "## Best family counts",
            meta["best_family"].value_counts().to_string(),
        ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {**asdict(cfg), "n_wells": int(len(results)), "n_errors": int(len(errors))}
    if not meta.empty:
        for col in ["rmse_hold", "rmse_krig", "best_rmse_tvt", "oracle_rmse_tvt", "rho_identity", "best_rho", "rho_true_tsp"]:
            summary[f"median_{col}"] = float(meta[col].median())
            summary[f"mean_{col}"] = float(meta[col].mean())
        summary["best_by_corr_wins_vs_krig"] = int((meta["best_rmse_tvt"] < meta["rmse_krig"]).sum())
        summary["oracle_wins_vs_krig"] = int((meta["oracle_rmse_tvt"] < meta["rmse_krig"]).sum())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def plot_examples(results: list[dict], out_dir: Path, n: int, seed: int) -> None:
    if n <= 0 or not results:
        return
    fig_dir = out_dir / "examples"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    ranked = sorted(results, key=lambda r: r["best_rho"] - r["rho_identity"], reverse=True)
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
        ax[0].plot(r["_md"], r["_best"], color="tab:green", lw=1.0, label="f(krig) best corr")
        ax[0].plot(r["_md"], r["_oracle"], color="tab:blue", lw=0.9, ls="--", label="oracle family")
        ax[0].set_ylabel("TVT")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.2)
        ax[0].set_title(
            f"{r['well']} {r['regime']} | {r['best_family']} rho {r['rho_identity']:.2f}->{r['best_rho']:.2f} "
            f"RMSE krig={r['rmse_krig']:.2f} best={r['best_rmse_tvt']:.2f}"
        )
        ax[1].plot(r["_md"], r["_gr_h_z"], color="black", lw=1.0, label="GR_h z")
        ax[1].plot(r["_md"], r["_gr_identity_z"], color="tab:red", lw=0.9, label="GR_type(krig)")
        ax[1].plot(r["_md"], r["_gr_best_z"], color="tab:green", lw=0.9, label="GR_type(f(krig))")
        ax[1].plot(r["_md"], r["_gr_true_z"], color="tab:blue", lw=0.8, ls="--", label="GR_type(TVT true)")
        ax[1].set_xlabel("MD")
        ax[1].set_ylabel("GR robust-z")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{r['well']}_{r['regime']}_tsp_reparameterization.png", dpi=150)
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
                print(f"[tsp-reparam] {i}/{len(wells)} done results={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)
    plot_examples(results, out_dir, cfg.plot_examples, cfg.seed)
    print(f"[tsp-reparam] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--jobs", type=int, default=Config.jobs)
    p.add_argument("--stride", type=int, default=Config.stride)
    p.add_argument("--max-wells", type=int, default=Config.max_wells)
    p.add_argument("--kriging-config", default=Config.kriging_config)
    p.add_argument("--offset-min", type=float, default=Config.offset_min)
    p.add_argument("--offset-max", type=float, default=Config.offset_max)
    p.add_argument("--offset-step", type=float, default=Config.offset_step)
    p.add_argument("--beta-min", type=float, default=Config.beta_min)
    p.add_argument("--beta-max", type=float, default=Config.beta_max)
    p.add_argument("--beta-step", type=float, default=Config.beta_step)
    p.add_argument("--curvature-min", type=float, default=Config.curvature_min)
    p.add_argument("--curvature-max", type=float, default=Config.curvature_max)
    p.add_argument("--curvature-step", type=float, default=Config.curvature_step)
    p.add_argument("--smooth-md-ft", type=float, default=Config.smooth_md_ft)
    p.add_argument("--min-positive-corr", type=float, default=Config.min_positive_corr)
    p.add_argument("--corr-gain-weight", type=float, default=Config.corr_gain_weight)
    p.add_argument("--deformation-penalty", type=float, default=Config.deformation_penalty)
    p.add_argument("--require-monotone-f", action="store_true")
    p.add_argument("--min-dfdt", type=float, default=Config.min_dfdt)
    p.add_argument("--plot-examples", type=int, default=Config.plot_examples)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
