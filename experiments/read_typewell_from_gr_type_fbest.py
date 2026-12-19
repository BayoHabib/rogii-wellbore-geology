#!/usr/bin/env python3
"""Direct typewell rereading from GR_type(f_best(TVT_krig)).

This is a diagnostic, not a model:

  1. compute structural kriging TVT_krig;
  2. search f_best by TSP correlation as in run_krig_tsp_reparameterization_search;
  3. build the projected signal GR_best = GR_type(f_best(TVT_krig));
  4. reread the typewell from GR_best with pointwise nearest-GR decoding.

We compare three targets:
  - f_best itself: can the projected signal recover the transformation path?
  - TVT_true: does rereading with GR_best move toward truth?
  - TVT_krig: how far the reread departs from the structural prior?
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

from run_krig_tsp_reparameterization_search import (
    Config as SearchConfig,
    classify_regime,
    corr,
    load_kriging_cfg,
    project_gr,
    rmse,
    robust_z,
    rolling_mean_by_md,
    search_family,
    typewell_arrays,
)
from run_structural_kriging_oof import predict_well

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"


@dataclass
class Config:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/typewell_reread_from_gr_type_fbest"
    jobs: int = 16
    stride: int = 4
    max_wells: int = 0
    kriging_config: str = "outputs/structural_kriging_blend_tail_clip003_full/config.json"
    offset_min: float = -30.0
    offset_max: float = 30.0
    offset_step: float = 6.0
    beta_min: float = 0.7
    beta_max: float = 1.3
    beta_step: float = 0.1
    curvature_min: float = -0.3
    curvature_max: float = 0.3
    curvature_step: float = 0.15
    smooth_md_ft: float = 64.0
    deformation_penalty: float = 0.03
    corridors: str = "none,50,100,200"
    plot_examples: int = 12
    seed: int = 0


def parse_corridors(text: str) -> list[float | None]:
    out: list[float | None] = []
    for part in str(text).split(","):
        p = part.strip().lower()
        if not p:
            continue
        if p in {"none", "full", "all"}:
            out.append(None)
        else:
            out.append(float(p))
    return out or [None]


def nearest_gr_decode(
    signal_z: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr_z: np.ndarray,
    center: np.ndarray | None = None,
    corridor: float | None = None,
) -> np.ndarray:
    signal_z = np.asarray(signal_z, dtype=float)
    cost = np.abs(signal_z[:, None] - tw_gr_z[None, :])
    if center is not None and corridor is not None:
        allowed = np.abs(tw_tvt[None, :] - np.asarray(center, dtype=float)[:, None]) <= float(corridor)
        cost = np.where(allowed, cost, np.inf)
        empty = ~np.isfinite(cost).any(axis=1)
        if empty.any():
            cost[empty] = np.abs(signal_z[empty, None] - tw_gr_z[None, :])
    idx = np.nanargmin(cost, axis=1)
    return tw_tvt[idx]


def search_cfg_from_cfg(cfg: Config) -> SearchConfig:
    return SearchConfig(
        data_dir=cfg.data_dir,
        out_dir=cfg.out_dir,
        jobs=cfg.jobs,
        stride=cfg.stride,
        max_wells=cfg.max_wells,
        kriging_config=cfg.kriging_config,
        offset_min=cfg.offset_min,
        offset_max=cfg.offset_max,
        offset_step=cfg.offset_step,
        beta_min=cfg.beta_min,
        beta_max=cfg.beta_max,
        beta_step=cfg.beta_step,
        curvature_min=cfg.curvature_min,
        curvature_max=cfg.curvature_max,
        curvature_step=cfg.curvature_step,
        smooth_md_ft=cfg.smooth_md_ft,
        deformation_penalty=cfg.deformation_penalty,
        plot_examples=cfg.plot_examples,
        seed=cfg.seed,
    )


def process_well(well: str, cfg_dict: dict, krig_cfg: dict) -> tuple[str, dict | None, str | None]:
    cfg = Config(**cfg_dict)
    try:
        scfg = search_cfg_from_cfg(cfg)
        pred = predict_well(well, krig_cfg)
        h = pd.read_csv(Path(cfg.data_dir) / f"{well}__horizontal_well.csv").sort_values("MD").reset_index(drop=True)
        tw = pd.read_csv(Path(cfg.data_dir) / f"{well}__typewell.csv")
        tw_tvt, tw_gr = typewell_arrays(tw)
        md = np.asarray(pred["_md"], dtype=float)
        true = np.asarray(pred["_true"], dtype=float)
        hold = np.asarray(pred["_hold"], dtype=float)
        krig = np.asarray(pred["_krig"], dtype=float)
        gr_h = np.interp(md, h["MD"].to_numpy(float), h["GR"].to_numpy(float), left=np.nan, right=np.nan)
        gr_h_z = robust_z(rolling_mean_by_md(md, gr_h, cfg.smooth_md_ft))
        best_affine, _ = search_family("affine", md, gr_h_z, tw_tvt, tw_gr, krig, true, scfg)
        best_quad, _ = search_family("quadratic", md, gr_h_z, tw_tvt, tw_gr, krig, true, scfg)
        best = best_quad if best_quad["rho"] > best_affine["rho"] else best_affine
        fbest = np.asarray(best["path"], dtype=float)
        gr_best = rolling_mean_by_md(md, project_gr(tw_tvt, tw_gr, fbest), cfg.smooth_md_ft)
        gr_best_z = robust_z(gr_best)
        tw_gr_z = robust_z(tw_gr)

        row = {
            "well": well,
            "regime": classify_regime(true, float(pred["anchor_tvt"])),
            "n_eval": int(len(true)),
            "rmse_hold_true": rmse(hold, true),
            "rmse_krig_true": rmse(krig, true),
            "rmse_fbest_true": rmse(fbest, true),
            "rho_grh_grbest": corr(gr_h_z, gr_best_z),
            "best_family": str(best["family"]),
            "best_beta": float(best["beta"]),
            "best_offset": float(best["offset"]),
            "best_curvature": float(best["curvature"]),
        }
        decoded_paths: dict[str, np.ndarray] = {}
        for corridor in parse_corridors(cfg.corridors):
            tag = "full" if corridor is None else f"c{int(corridor)}"
            center = None if corridor is None else krig
            dec = nearest_gr_decode(gr_best_z, tw_tvt, tw_gr_z, center=center, corridor=corridor)
            decoded_paths[tag] = dec.astype(np.float32)
            row[f"read_{tag}_rmse_true"] = rmse(dec, true)
            row[f"read_{tag}_rmse_fbest"] = rmse(dec, fbest)
            row[f"read_{tag}_rmse_krig"] = rmse(dec, krig)
        row.update(
            {
                "_md": md.astype(np.float32),
                "_true": true.astype(np.float32),
                "_hold": hold.astype(np.float32),
                "_krig": krig.astype(np.float32),
                "_fbest": fbest.astype(np.float32),
                "_gr_h_z": gr_h_z.astype(np.float32),
                "_gr_best_z": gr_best_z.astype(np.float32),
                **{f"_read_{tag}": path for tag, path in decoded_paths.items()},
            }
        )
        return well, row, None
    except Exception:
        return well, None, traceback.format_exc()


def write_report(results: list[dict], errors: dict[str, str], cfg: Config, out_dir: Path) -> None:
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "reread_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    lines = [f"# Typewell reread from GR_type(f_best) - {len(results)} wells", ""]
    if not meta.empty:
        base_cols = ["rmse_hold_true", "rmse_krig_true", "rmse_fbest_true"]
        for col in base_cols:
            lines.append(f"{col:24s} median={meta[col].median():.3f} mean={meta[col].mean():.3f}")
        lines.append("")
        for corridor in parse_corridors(cfg.corridors):
            tag = "full" if corridor is None else f"c{int(corridor)}"
            col = f"read_{tag}_rmse_true"
            lines.append(f"{col:24s} median={meta[col].median():.3f} mean={meta[col].mean():.3f}")
        lines.append("")
        lines.append("## By regime")
        cols = base_cols + [f"read_{'full' if c is None else f'c{int(c)}'}_rmse_true" for c in parse_corridors(cfg.corridors)]
        lines.append(meta.groupby("regime")[cols].agg(["count", "median", "mean"]).round(3).to_string())
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {**asdict(cfg), "n_wells": int(len(results)), "n_errors": int(len(errors))}
    if not meta.empty:
        for col in [c for c in meta.columns if c.endswith("_rmse_true")]:
            summary[f"median_{col}"] = float(meta[col].median())
            summary[f"mean_{col}"] = float(meta[col].mean())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def plot_examples(results: list[dict], cfg: Config, out_dir: Path) -> None:
    if cfg.plot_examples <= 0 or not results:
        return
    fig_dir = out_dir / "examples"
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    picks = list(rng.choice(results, size=min(len(results), cfg.plot_examples), replace=False))
    corridors = parse_corridors(cfg.corridors)
    tags = ["full" if c is None else f"c{int(c)}" for c in corridors]
    for r in picks:
        fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        ax[0].plot(r["_md"], r["_true"], color="black", lw=1.3, label="true")
        ax[0].plot(r["_md"], r["_krig"], color="tab:red", lw=1.0, label="krig")
        ax[0].plot(r["_md"], r["_fbest"], color="tab:green", lw=1.0, label="f_best")
        for tag in tags[:3]:
            ax[0].plot(r["_md"], r[f"_read_{tag}"], lw=0.8, alpha=0.75, label=f"read {tag}")
        ax[0].set_ylabel("TVT")
        ax[0].legend(fontsize=8)
        ax[0].grid(alpha=0.2)
        ax[0].set_title(f"{r['well']} {r['regime']} | GR_type(f_best) reread")
        ax[1].plot(r["_md"], r["_gr_h_z"], color="black", lw=1.0, label="GR_h z")
        ax[1].plot(r["_md"], r["_gr_best_z"], color="tab:green", lw=1.0, label="GR_type(f_best) z")
        ax[1].set_xlabel("MD")
        ax[1].set_ylabel("GR z")
        ax[1].legend(fontsize=8)
        ax[1].grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{r['well']}_{r['regime']}_reread_gr_type_fbest.png", dpi=150)
        plt.close(fig)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    krig_cfg = load_kriging_cfg(cfg.kriging_config, search_cfg_from_cfg(cfg))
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
                print(f"[reread-fbest] {i}/{len(wells)} done results={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)
    plot_examples(results, cfg, out_dir)
    print(f"[reread-fbest] wrote {out_dir}", flush=True)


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
    p.add_argument("--deformation-penalty", type=float, default=Config.deformation_penalty)
    p.add_argument("--corridors", default=Config.corridors)
    p.add_argument("--plot-examples", type=int, default=Config.plot_examples)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
