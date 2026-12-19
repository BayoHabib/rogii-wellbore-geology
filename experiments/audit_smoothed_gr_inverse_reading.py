#!/usr/bin/env python3
"""Inverse reading of smoothed GR through the Typewell.

This audit tests a deliberately simple inverse reader:

    smoothed GR_h(MD_i) -> candidate TVT_j where smoothed GR_typewell(TVT_j)
    has the same value.

Because GR is non-injective, the candidate is selected with a structural prior
from the current kriging trajectory.  This is meant to answer one question:
does smoothed scalar GR inversion add useful local corrections, or does the
ambiguity dominate even after smoothing?
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_kriging_gr_similarity_correction import AuditConfig, build_kriging_trajectory, finite_interp, robust_z, smooth1d
from run_structural_kriging_oof import rmse


@dataclass
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/smoothed_gr_inverse_reading"
    max_wells: int = 0
    stride: int = 4
    smooth_win: int = 31
    search_radius_ft: float = 160.0
    prior_sigma_ft: float = 40.0
    prior_weight: float = 0.25
    derivative_weight: float = 0.15
    min_second_sep_ft: float = 20.0
    plot_examples: int = 16
    seed: int = 0


def interp_derivative(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    values = np.asarray(values, dtype=float)
    if len(axis) < 3:
        return np.zeros_like(values)
    return np.gradient(values, axis)


def inverse_read(
    h_value: float,
    h_dvalue: float,
    prior_tvt: float,
    t_tvt: np.ndarray,
    t_gr_z: np.ndarray,
    t_dgr_z: np.ndarray,
    cfg: Config,
) -> tuple[float, float, float, float]:
    m = np.isfinite(t_tvt) & np.isfinite(t_gr_z)
    m &= np.abs(t_tvt - float(prior_tvt)) <= float(cfg.search_radius_ft)
    if m.sum() < 3 or not np.isfinite(h_value):
        return float(prior_tvt), float("inf"), 0.0, 0.0
    tvt = t_tvt[m]
    amp = (t_gr_z[m] - h_value) ** 2
    if cfg.derivative_weight > 0 and np.isfinite(h_dvalue):
        amp = amp + float(cfg.derivative_weight) * (t_dgr_z[m] - h_dvalue) ** 2
    prior = float(cfg.prior_weight) * ((tvt - float(prior_tvt)) / max(float(cfg.prior_sigma_ft), 1e-6)) ** 2
    cost = amp + prior
    order = np.argsort(cost)
    best = int(order[0])
    best_tvt = float(tvt[best])
    best_cost = float(cost[best])

    sep = np.abs(tvt[order] - best_tvt)
    other = order[sep >= float(cfg.min_second_sep_ft)]
    if len(other):
        margin = float(cost[other[0]] - best_cost)
    elif len(order) > 1:
        margin = float(cost[order[1]] - best_cost)
    else:
        margin = float("inf")
    return best_tvt, best_cost, margin, float(best_tvt - float(prior_tvt))


def process(path: Path, cfg: Config) -> tuple[dict | None, dict | None]:
    with np.load(path) as zf:
        base = build_kriging_trajectory(zf, AuditConfig(data_dir=cfg.data_dir, stride=cfg.stride))
        if base is None:
            return None, None
        well = str(zf["well_id"]) if "well_id" in zf.files else path.stem
        eval_idx = base["eval_idx"]
        md = base["md"][eval_idx]
        true = base["tvt"][eval_idx]
        hold = base["tvt_hold"]
        krig = base["tvt_krig"]

        h_gr_s = smooth1d(base["h_gr"], cfg.smooth_win)
        t_gr_s = smooth1d(base["t_gr"], cfg.smooth_win)
        h_gr_z = robust_z(h_gr_s)
        t_gr_z = robust_z(t_gr_s)
        h_dgr_z = robust_z(interp_derivative(base["md"], h_gr_z))
        t_dgr_z = robust_z(interp_derivative(base["t_tvt"], t_gr_z))

        pred = np.empty_like(krig, dtype=float)
        costs = np.empty_like(krig, dtype=float)
        margins = np.empty_like(krig, dtype=float)
        shifts = np.empty_like(krig, dtype=float)
        for i, idx in enumerate(eval_idx):
            pred[i], costs[i], margins[i], shifts[i] = inverse_read(
                h_gr_z[idx],
                h_dgr_z[idx],
                krig[i],
                base["t_tvt"],
                t_gr_z,
                t_dgr_z,
                cfg,
            )

        gr_krig = finite_interp(krig, base["t_tvt"], base["t_gr"], fill=np.nan)
        gr_inverse = finite_interp(pred, base["t_tvt"], base["t_gr"], fill=np.nan)
        row = {
            "well": well,
            "n_eval": int(len(eval_idx)),
            "rmse_hold": rmse(hold - true),
            "rmse_krig": rmse(krig - true),
            "rmse_inverse": rmse(pred - true),
            "median_abs_shift": float(np.nanmedian(np.abs(shifts))),
            "median_margin": float(np.nanmedian(margins[np.isfinite(margins)])) if np.any(np.isfinite(margins)) else float("nan"),
            "frac_improved_points": float(np.nanmean(np.abs(pred - true) < np.abs(krig - true))),
        }
        case = {
            "well": well,
            "md": md.astype(np.float32),
            "true": true.astype(np.float32),
            "hold": hold.astype(np.float32),
            "krig": krig.astype(np.float32),
            "inverse": pred.astype(np.float32),
            "h_gr": base["h_gr"][eval_idx].astype(np.float32),
            "gr_krig": gr_krig.astype(np.float32),
            "gr_inverse": gr_inverse.astype(np.float32),
            "shifts": shifts.astype(np.float32),
            "margins": margins.astype(np.float32),
            **row,
        }
        return row, case


def plot_case(case: dict, out_path: Path) -> None:
    md = case["md"]
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, case["true"], color="black", lw=1.4, label="true TVT")
    axes[0].plot(md, case["hold"], color="0.55", lw=0.9, label="hold")
    axes[0].plot(md, case["krig"], color="tab:orange", lw=1.0, label="krig")
    axes[0].plot(md, case["inverse"], color="tab:red", lw=1.0, label="smoothed GR inverse")
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best", fontsize=8)
    axes[1].plot(md, robust_z(case["h_gr"]), color="black", lw=0.8, label="GR_h z")
    axes[1].plot(md, robust_z(case["gr_krig"]), color="tab:orange", lw=0.8, label="GR(TVT_krig)")
    axes[1].plot(md, robust_z(case["gr_inverse"]), color="tab:red", lw=0.8, label="GR(TVT_inverse)")
    axes[1].set_ylabel("GR robust z")
    axes[1].legend(loc="best", fontsize=8)
    axes[2].plot(md, case["krig"] - case["true"], color="tab:orange", lw=0.9, label="krig error")
    axes[2].plot(md, case["inverse"] - case["true"], color="tab:red", lw=0.9, label="inverse error")
    axes[2].axhline(0.0, color="black", lw=0.8)
    axes[2].set_ylabel("TVT error")
    axes[2].legend(loc="best", fontsize=8)
    axes[3].plot(md, case["shifts"], color="tab:purple", lw=0.8, label="inverse shift from krig")
    axes[3].set_ylabel("shift ft")
    axes[3].set_xlabel("MD")
    axes[3].legend(loc="best", fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(
        f"{case['well']} | krig={case['rmse_krig']:.2f} inverse={case['rmse_inverse']:.2f} "
        f"median |shift|={case['median_abs_shift']:.1f}"
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    for k, v in asdict(Config()).items():
        arg = "--" + k.replace("_", "-")
        if isinstance(v, int):
            p.add_argument(arg, type=int, default=v)
        elif isinstance(v, float):
            p.add_argument(arg, type=float, default=v)
        else:
            p.add_argument(arg, default=v)
    cfg = Config(**vars(p.parse_args()))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted(Path(cfg.data_dir).glob("*.npz"))
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]
    rows = []
    cases = []
    for i, path in enumerate(paths, 1):
        row, case = process(path, cfg)
        if row is not None:
            rows.append(row)
        if case is not None:
            cases.append(case)
        if i % 100 == 0:
            print(f"[smooth-inverse] {i}/{len(paths)} cases={len(cases)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "well_metrics.csv", index=False)
    lines = [f"# Smoothed GR Inverse Reading - {len(df)} wells", ""]
    if not df.empty:
        lines += [
            "```",
            f"{'metric':24}{'median':>12}{'mean':>12}",
            f"{'rmse_hold':24}{df['rmse_hold'].median():>12.2f}{df['rmse_hold'].mean():>12.2f}",
            f"{'rmse_krig':24}{df['rmse_krig'].median():>12.2f}{df['rmse_krig'].mean():>12.2f}",
            f"{'rmse_inverse':24}{df['rmse_inverse'].median():>12.2f}{df['rmse_inverse'].mean():>12.2f}",
            f"{'median_abs_shift':24}{df['median_abs_shift'].median():>12.2f}{df['median_abs_shift'].mean():>12.2f}",
            f"{'median_margin':24}{df['median_margin'].median():>12.3f}{df['median_margin'].mean():>12.3f}",
            f"{'frac_improved_points':24}{df['frac_improved_points'].median():>12.3f}{df['frac_improved_points'].mean():>12.3f}",
            "```",
            "",
            f"inverse<krig: {int((df['rmse_inverse'] < df['rmse_krig']).sum())}/{len(df)}",
            f"inverse<hold: {int((df['rmse_inverse'] < df['rmse_hold']).sum())}/{len(df)}",
        ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"config": asdict(cfg), "n_wells": len(df)}, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)
    if cfg.plot_examples > 0 and cases:
        plot_dir = out_dir / "examples"
        plot_dir.mkdir(parents=True, exist_ok=True)
        picks = sorted(cases, key=lambda c: c["rmse_krig"] - c["rmse_inverse"], reverse=True)[: cfg.plot_examples // 2]
        picks += sorted(cases, key=lambda c: c["rmse_krig"] - c["rmse_inverse"])[: max(1, cfg.plot_examples - len(picks))]
        seen = set()
        for case in picks:
            if case["well"] in seen:
                continue
            seen.add(case["well"])
            plot_case(case, plot_dir / f"{case['well']}_smoothed_gr_inverse.png")
    print(f"[smooth-inverse] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
