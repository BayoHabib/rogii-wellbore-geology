#!/usr/bin/env python3
"""Correct structural-kriging trajectories by matching generated GR to horizontal GR.

The experiment is intentionally diagnostic:

1. Build the same TVT_krig(MD) trajectory as the structural kriging baseline.
2. Generate GR_krig(MD) = GR_typewell(TVT_krig(MD)).
3. Fit a small similarity transform of the kriged TVT axis using only GR shape:

       TVT_corr(MD) = anchor_tvt + scale * (TVT_krig(MD) - anchor_tvt) + shift

   The objective compares robust-normalized horizontal GR and generated Typewell GR.
4. Report TVT RMSE only after the correction has been selected.

This tests the hypothesis that kriging is often structurally right up to a
small similarity transform, and that the GR read through the Typewell can fix
that transform without supervising on hidden TVT.
"""

from __future__ import annotations

import argparse
import json
import math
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

from run_structural_kriging_oof import (
    KrigingConfig,
    decay_forward,
    drift_a_values,
    finite_tail_indices,
    krige_residual,
    rmse,
    scaled_coords,
)


@dataclass
class AuditConfig:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/kriging_gr_similarity_correction"
    jobs: int = 8
    stride: int = 4
    max_wells: int = 0
    max_visible: int = 256
    tail_ft: float = 800.0
    drift_kind: str = "blend_hold_taildip_clip"
    drift_rate_clip: float = 0.03
    blend_ft: float = 1200.0
    blend_power: float = 1.0
    coord_mode: str = "md"
    kriging_mode: str = "simple"
    kernel: str = "exp"
    range_md: float = 800.0
    range_z: float = 120.0
    range_xy: float = 1500.0
    nugget: float = 1.0
    residual_scale_floor: float = 1.0
    residual_mean: str = "zero"
    residual_gain: float = 1.0
    residual_decay_ft: float = 0.0
    shift_max_ft: float = 80.0
    shift_step_ft: float = 4.0
    scale_min: float = 0.85
    scale_max: float = 1.15
    scale_steps: int = 31
    gr_smooth_win: int = 9
    derivative_weight: float = 0.25
    min_valid_fraction: float = 0.20
    plot_examples: int = 16
    seed: int = 0


def robust_center_scale(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return 0.0, 1.0
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.std(x))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return med, scale


def robust_z(x: np.ndarray) -> np.ndarray:
    med, scale = robust_center_scale(x)
    return (np.asarray(x, dtype=float) - med) / scale


def smooth1d(x: np.ndarray, win: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return np.zeros_like(x, dtype=float)
    filled = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    win = max(1, int(win) | 1)
    if win <= 1:
        return filled
    pad = win // 2
    kernel = np.ones(win, dtype=float) / float(win)
    return np.convolve(np.pad(filled, (pad, pad), mode="edge"), kernel, mode="valid")[: len(x)]


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = np.nan) -> np.ndarray:
    x_new = np.asarray(x_new, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.full_like(x_new, fill, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return out
    order = np.argsort(x[ok])
    xp = x[ok][order]
    fp = y[ok][order]
    m = np.isfinite(x_new)
    out[m] = np.interp(x_new[m], xp, fp, left=fill, right=fill)
    return out


def gr_objective(horizontal_gr: np.ndarray, generated_gr: np.ndarray, cfg: AuditConfig) -> float:
    h = np.asarray(horizontal_gr, dtype=float)
    g = np.asarray(generated_gr, dtype=float)
    ok = np.isfinite(h) & np.isfinite(g)
    if ok.mean() < float(cfg.min_valid_fraction) or ok.sum() < 40:
        return float("inf")
    hz = robust_z(smooth1d(h[ok], cfg.gr_smooth_win))
    gz = robust_z(smooth1d(g[ok], cfg.gr_smooth_win))
    loss = float(np.mean((hz - gz) ** 2))
    if cfg.derivative_weight > 0 and len(hz) > 4:
        dh = robust_z(np.gradient(hz))
        dg = robust_z(np.gradient(gz))
        loss += float(cfg.derivative_weight) * float(np.mean((dh - dg) ** 2))
    return loss


def kriging_cfg(cfg: AuditConfig) -> KrigingConfig:
    return KrigingConfig(
        data_dir="",
        out_dir=cfg.out_dir,
        jobs=cfg.jobs,
        stride=cfg.stride,
        max_wells=cfg.max_wells,
        max_visible=cfg.max_visible,
        tail_ft=cfg.tail_ft,
        drift_kind=cfg.drift_kind,
        drift_rate_clip=cfg.drift_rate_clip,
        blend_ft=cfg.blend_ft,
        blend_power=cfg.blend_power,
        coord_mode=cfg.coord_mode,
        kriging_mode=cfg.kriging_mode,
        kernel=cfg.kernel,
        range_md=cfg.range_md,
        range_z=cfg.range_z,
        range_xy=cfg.range_xy,
        nugget=cfg.nugget,
        residual_scale_floor=cfg.residual_scale_floor,
        residual_mean=cfg.residual_mean,
        residual_gain=cfg.residual_gain,
        residual_decay_ft=cfg.residual_decay_ft,
        plot_examples=0,
    )


def build_kriging_trajectory(zf: np.lib.npyio.NpzFile, cfg: AuditConfig) -> dict | None:
    kcfg = kriging_cfg(cfg)
    md = np.asarray(zf["h_MD"], dtype=float)
    x = np.asarray(zf["h_X"], dtype=float)
    y = np.asarray(zf["h_Y"], dtype=float)
    z = np.asarray(zf["h_Z"], dtype=float)
    tvt = np.asarray(zf["h_TVT"], dtype=float)
    tvt_input = np.asarray(zf["h_TVT_input"], dtype=float)
    visible = np.asarray(zf["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
    eval_mask = np.asarray(zf["h_eval_mask"], dtype=bool) & np.isfinite(tvt)
    if visible.sum() < 20 or eval_mask.sum() < 50:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_idx = np.flatnonzero(eval_mask & (np.arange(len(md)) > anchor_idx))[:: max(1, int(cfg.stride))]
    if len(eval_idx) < 20:
        return None
    obs_idx = finite_tail_indices(md, visible, anchor_idx, cfg.tail_ft, cfg.max_visible)
    if len(obs_idx) < 8:
        return None

    anchor_md = float(md[anchor_idx])
    anchor_x = float(x[anchor_idx])
    anchor_y = float(y[anchor_idx])
    anchor_z = float(z[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    a_obs = tvt_input[obs_idx] + z[obs_idx]

    drift_obs, _ = drift_a_values(
        cfg.drift_kind,
        md[obs_idx],
        z[obs_idx],
        md[obs_idx],
        z[obs_idx],
        a_obs,
        anchor_md,
        anchor_z,
        anchor_tvt,
        obs_idx,
        md,
        z,
        tvt_input,
        kcfg.drift_order,
        kcfg.ridge,
        kcfg.drift_decay_ft,
        cfg.drift_rate_clip,
        cfg.blend_ft,
        cfg.blend_power,
        x_query=x[obs_idx],
        y_query=y[obs_idx],
        x_obs=x[obs_idx],
        y_obs=y[obs_idx],
        anchor_x=anchor_x,
        anchor_y=anchor_y,
        range_xy=cfg.range_xy,
    )
    drift_eval, _ = drift_a_values(
        cfg.drift_kind,
        md[eval_idx],
        z[eval_idx],
        md[obs_idx],
        z[obs_idx],
        a_obs,
        anchor_md,
        anchor_z,
        anchor_tvt,
        obs_idx,
        md,
        z,
        tvt_input,
        kcfg.drift_order,
        kcfg.ridge,
        kcfg.drift_decay_ft,
        cfg.drift_rate_clip,
        cfg.blend_ft,
        cfg.blend_power,
        x_query=x[eval_idx],
        y_query=y[eval_idx],
        x_obs=x[obs_idx],
        y_obs=y[obs_idx],
        anchor_x=anchor_x,
        anchor_y=anchor_y,
        range_xy=cfg.range_xy,
    )
    obs_coord = scaled_coords(cfg.coord_mode, md[obs_idx], x[obs_idx], y[obs_idx], z[obs_idx], anchor_md, anchor_x, anchor_y, anchor_z, kcfg)
    eval_coord = scaled_coords(
        cfg.coord_mode, md[eval_idx], x[eval_idx], y[eval_idx], z[eval_idx], anchor_md, anchor_x, anchor_y, anchor_z, kcfg
    )
    krig_resid, krig_var = krige_residual(obs_coord, eval_coord, a_obs - drift_obs, kcfg)
    krig_resid = decay_forward(krig_resid, md[eval_idx], anchor_md, cfg.residual_decay_ft, cfg.residual_gain)
    tvt_krig = drift_eval + krig_resid - z[eval_idx]
    tvt_hold = np.full(len(eval_idx), anchor_tvt, dtype=float)
    return {
        "md": md,
        "z": z,
        "tvt": tvt,
        "tvt_input": tvt_input,
        "h_gr": np.asarray(zf["h_GR"], dtype=float),
        "t_tvt": np.asarray(zf["t_TVT"], dtype=float),
        "t_gr": np.asarray(zf["t_GR"], dtype=float),
        "anchor_idx": anchor_idx,
        "anchor_md": anchor_md,
        "anchor_tvt": anchor_tvt,
        "eval_idx": eval_idx,
        "tvt_hold": tvt_hold,
        "tvt_krig": tvt_krig,
        "krig_sigma": np.sqrt(np.maximum(krig_var, 0.0)),
    }


def fit_gr_similarity_transform(base: dict, cfg: AuditConfig) -> dict:
    eval_idx = base["eval_idx"]
    h_gr = base["h_gr"][eval_idx]
    t_tvt = base["t_tvt"]
    t_gr = base["t_gr"]
    anchor = float(base["anchor_tvt"])
    tvt0 = np.asarray(base["tvt_krig"], dtype=float)
    shifts = np.arange(-cfg.shift_max_ft, cfg.shift_max_ft + 0.5 * cfg.shift_step_ft, cfg.shift_step_ft, dtype=float)
    scales = np.linspace(cfg.scale_min, cfg.scale_max, max(2, int(cfg.scale_steps)), dtype=float)

    def score(tvt_candidate: np.ndarray) -> tuple[float, np.ndarray]:
        gr = finite_interp(tvt_candidate, t_tvt, t_gr, fill=np.nan)
        return gr_objective(h_gr, gr, cfg), gr

    base_loss, base_gr = score(tvt0)
    best_shift = {"loss": base_loss, "shift": 0.0, "scale": 1.0, "tvt": tvt0, "gr": base_gr}
    for shift in shifts:
        tvt_candidate = tvt0 + shift
        loss, gr = score(tvt_candidate)
        if loss < best_shift["loss"]:
            best_shift = {"loss": loss, "shift": float(shift), "scale": 1.0, "tvt": tvt_candidate, "gr": gr}

    best_scale = {"loss": base_loss, "shift": 0.0, "scale": 1.0, "tvt": tvt0, "gr": base_gr}
    for scale in scales:
        tvt_candidate = anchor + scale * (tvt0 - anchor)
        loss, gr = score(tvt_candidate)
        if loss < best_scale["loss"]:
            best_scale = {"loss": loss, "shift": 0.0, "scale": float(scale), "tvt": tvt_candidate, "gr": gr}

    best_sim = {"loss": base_loss, "shift": 0.0, "scale": 1.0, "tvt": tvt0, "gr": base_gr}
    for scale in scales:
        scaled = anchor + scale * (tvt0 - anchor)
        for shift in shifts:
            tvt_candidate = scaled + shift
            loss, gr = score(tvt_candidate)
            if loss < best_sim["loss"]:
                best_sim = {"loss": loss, "shift": float(shift), "scale": float(scale), "tvt": tvt_candidate, "gr": gr}

    return {
        "base_loss": float(base_loss),
        "base_gr": base_gr,
        "shift": best_shift,
        "scale": best_scale,
        "similarity": best_sim,
    }


def process_file(path: str, cfg_dict: dict) -> tuple[str, dict | None, str | None]:
    cfg = AuditConfig(**cfg_dict)
    well = Path(path).stem
    try:
        with np.load(path) as zf:
            base = build_kriging_trajectory(zf, cfg)
            if base is None:
                return well, None, None
            fit = fit_gr_similarity_transform(base, cfg)
            eval_idx = base["eval_idx"]
            true = base["tvt"][eval_idx]
            hold = base["tvt_hold"]
            krig = base["tvt_krig"]
            out = {
                "well": well,
                "n_eval": int(len(eval_idx)),
                "anchor_md": float(base["anchor_md"]),
                "anchor_tvt": float(base["anchor_tvt"]),
                "eval_span_ft": float(base["md"][eval_idx[-1]] - base["md"][eval_idx[0]]),
                "rmse_hold": rmse(hold - true),
                "rmse_krig": rmse(krig - true),
                "rmse_shift": rmse(fit["shift"]["tvt"] - true),
                "rmse_scale": rmse(fit["scale"]["tvt"] - true),
                "rmse_similarity": rmse(fit["similarity"]["tvt"] - true),
                "gr_loss_krig": fit["base_loss"],
                "gr_loss_shift": float(fit["shift"]["loss"]),
                "gr_loss_scale": float(fit["scale"]["loss"]),
                "gr_loss_similarity": float(fit["similarity"]["loss"]),
                "best_shift_ft": float(fit["similarity"]["shift"]),
                "best_scale": float(fit["similarity"]["scale"]),
                "_md": base["md"][eval_idx].astype(np.float32),
                "_true": true.astype(np.float32),
                "_hold": hold.astype(np.float32),
                "_krig": krig.astype(np.float32),
                "_shift": fit["shift"]["tvt"].astype(np.float32),
                "_scale": fit["scale"]["tvt"].astype(np.float32),
                "_similarity": fit["similarity"]["tvt"].astype(np.float32),
                "_h_gr": base["h_gr"][eval_idx].astype(np.float32),
                "_gr_krig": fit["base_gr"].astype(np.float32),
                "_gr_similarity": fit["similarity"]["gr"].astype(np.float32),
            }
            return well, out, None
    except Exception:
        return well, None, traceback.format_exc()


def write_report(results: list[dict], errors: dict[str, str], cfg: AuditConfig, out_dir: Path) -> None:
    names = ["hold", "krig", "shift", "scale", "similarity"]
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    lines = [f"# Kriging GR Similarity Correction - {len(results)} wells", ""]
    if not meta.empty:
        lines.append("```")
        lines.append(f"{'metric':22}" + "".join(f"{n:>13}" for n in names))
        lines.append(f"{'per-well median RMSE':22}" + "".join(f"{meta[f'rmse_{n}'].median():>13.2f}" for n in names))
        lines.append(f"{'per-well mean RMSE':22}" + "".join(f"{meta[f'rmse_{n}'].mean():>13.2f}" for n in names))
        lines.append(f"{'GR loss median':22}{'':>13}{meta['gr_loss_krig'].median():>13.3f}{meta['gr_loss_shift'].median():>13.3f}{meta['gr_loss_scale'].median():>13.3f}{meta['gr_loss_similarity'].median():>13.3f}")
        lines.append("```")
        lines.append("")
        lines.append(f"similarity<krig: {int((meta['rmse_similarity'] < meta['rmse_krig']).sum())}/{len(meta)}")
        lines.append(f"similarity<hold: {int((meta['rmse_similarity'] < meta['rmse_hold']).sum())}/{len(meta)}")
        lines.append(f"shift<krig: {int((meta['rmse_shift'] < meta['rmse_krig']).sum())}/{len(meta)}")
        lines.append(f"scale<krig: {int((meta['rmse_scale'] < meta['rmse_krig']).sum())}/{len(meta)}")
        lines.append("")
        lines.append(f"median selected shift ft: {meta['best_shift_ft'].median():.2f}")
        lines.append(f"median selected scale: {meta['best_scale'].median():.4f}")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {**asdict(cfg), "n_wells": len(results), "n_errors": len(errors)}
    if not meta.empty:
        for n in names:
            summary[f"median_rmse_{n}"] = float(meta[f"rmse_{n}"].median())
            summary[f"mean_rmse_{n}"] = float(meta[f"rmse_{n}"].mean())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def plot_examples(results: list[dict], out_dir: Path, n: int, seed: int) -> None:
    if not results or n <= 0:
        return
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(parents=True, exist_ok=True)
    ranked_gain = sorted(results, key=lambda r: r["rmse_krig"] - r["rmse_similarity"], reverse=True)
    ranked_loss = sorted(results, key=lambda r: r["rmse_krig"] - r["rmse_similarity"])
    picks = ranked_gain[: max(1, n // 2)] + ranked_loss[: max(1, n - n // 2)]
    seen = set()
    for r in picks:
        if r["well"] in seen:
            continue
        seen.add(r["well"])
        md = r["_md"]
        fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True, constrained_layout=True)
        axes[0].plot(md, r["_true"], color="black", lw=1.5, label="true TVT")
        axes[0].plot(md, r["_hold"], color="0.55", lw=0.9, label="hold")
        axes[0].plot(md, r["_krig"], color="tab:orange", lw=1.0, label="krig")
        axes[0].plot(md, r["_similarity"], color="tab:red", lw=1.1, label="GR-corrected similarity")
        axes[0].set_ylabel("TVT")
        axes[0].set_title(
            f"{r['well']} | krig={r['rmse_krig']:.2f} sim={r['rmse_similarity']:.2f} "
            f"shift={r['best_shift_ft']:.1f} scale={r['best_scale']:.3f}"
        )
        axes[0].legend(loc="best", fontsize=8)
        axes[1].plot(md, robust_z(r["_h_gr"]), color="black", lw=0.9, label="horizontal GR z")
        axes[1].plot(md, robust_z(r["_gr_krig"]), color="tab:orange", lw=0.8, label="GR_typewell(TVT_krig)")
        axes[1].plot(md, robust_z(r["_gr_similarity"]), color="tab:red", lw=0.8, label="GR_typewell(TVT_similarity)")
        axes[1].set_ylabel("robust z GR")
        axes[1].legend(loc="best", fontsize=8)
        axes[2].plot(md, r["_krig"] - r["_true"], color="tab:orange", lw=0.9, label="krig error")
        axes[2].plot(md, r["_similarity"] - r["_true"], color="tab:red", lw=0.9, label="similarity error")
        axes[2].axhline(0.0, color="black", lw=0.8)
        axes[2].set_xlabel("MD")
        axes[2].set_ylabel("TVT error")
        axes[2].legend(loc="best", fontsize=8)
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.savefig(plot_dir / f"{r['well']}_gr_similarity_correction.png", dpi=150)
        plt.close(fig)


def run(cfg: AuditConfig) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted(str(p) for p in Path(cfg.data_dir).glob("*.npz"))
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]
    results: list[dict] = []
    errors: dict[str, str] = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_file, p, cfg_dict): p for p in paths}
        for i, fut in enumerate(as_completed(futs), 1):
            well, result, err = fut.result()
            if err:
                errors[well] = err
            elif result is not None:
                results.append(result)
            if i % 100 == 0:
                print(f"[gr-sim] {i}/{len(paths)} done results={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)
    plot_examples(results, out_dir, cfg.plot_examples, cfg.seed)
    print(f"[gr-sim] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    for field, value in asdict(AuditConfig()).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            p.add_argument(arg, action="store_true", default=value)
        elif isinstance(value, int):
            p.add_argument(arg, type=int, default=value)
        elif isinstance(value, float):
            p.add_argument(arg, type=float, default=value)
        else:
            p.add_argument(arg, default=value)
    run(AuditConfig(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
