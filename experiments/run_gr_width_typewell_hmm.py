#!/usr/bin/env python3
"""Typewell-constrained signed GR-width filter.

This script tests the next hypothesis after the apparent-dip audit:

    GR transition width constrains |dS/dMD|, S = TVT + Z.
    The sign/branch is selected by typewell GR compatibility and continuity.

It is deliberately not a neural model.  The goal is to isolate whether the
typewell/order term can resolve the sign before adding learnable components.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from numpy.lib.stride_tricks import sliding_window_view

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.analyze_gr_apparent_dip_tvt import (  # noqa: E402
    fit_all_transitions,
    fit_visible_calibration,
    finite_tail_indices,
    interp_finite,
    list_npz_paths,
    rmse,
    robust_center_scale,
    smooth1d,
)


@dataclass
class TypewellHMMConfig:
    data_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/gr_width_typewell_hmm"
    max_wells: int = 0
    jobs: int = 8
    seed: int = 17
    n_h: int = 512
    n_t: int = 512
    min_visible: int = 40
    min_eval: int = 100
    tail_ft: float = 800.0
    max_visible: int = 256
    rate_ceil: float = 0.03
    rate_floor: float = 0.0
    transition_sigma: float = 0.012
    emission_weight: float = 1.0
    emission_mode: str = "point"
    motif_scales_ft: str = "8,24,64"
    patch_weight: float = 0.0
    patch_windows: str = "17,41,81"
    beam_size: int = 96
    radius_ft: float = 1.0
    smooth_sigma_samples: float = 4.0
    min_distance_ft: float = 8.0
    half_window_ft: float = 18.0
    min_amplitude_api: float = 8.0
    max_relative_rmse: float = 0.35
    max_transitions_per_well: int = 80
    plot_examples: int = 12


def fill_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_new = np.asarray(x_new, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return np.zeros(len(x_new), dtype=np.float32)
    if ok.sum() == 1:
        return np.full(len(x_new), float(y[ok][0]), dtype=np.float32)
    order = np.argsort(x[ok])
    return np.interp(x_new, x[ok][order], y[ok][order]).astype(np.float32)


def anchored_tail_rate(md: np.ndarray, coord_input: np.ndarray, obs_idx: np.ndarray, anchor_md: float) -> float:
    if len(obs_idx) < 2:
        return 0.0
    y = coord_input[obs_idx]
    x = md[obs_idx] - anchor_md
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return 0.0
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def gradient_feature(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if len(y) < 2:
        return np.zeros_like(y)
    return np.gradient(y, x)


def parse_float_list(text: str) -> list[float]:
    vals = []
    for part in str(text).split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    return vals


def gaussian_by_ft(y: np.ndarray, x: np.ndarray, scale_ft: float) -> np.ndarray:
    step = float(np.nanmedian(np.diff(np.asarray(x, dtype=float))))
    sigma = max(float(scale_ft) / max(step, 1e-6), 0.25)
    return gaussian_filter1d(np.asarray(y, dtype=float), sigma=sigma, mode="nearest")


def local_std_by_ft(y: np.ndarray, x: np.ndarray, scale_ft: float) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    mean = gaussian_by_ft(y, x, scale_ft)
    mean2 = gaussian_by_ft(y * y, x, scale_ft)
    return np.sqrt(np.maximum(mean2 - mean * mean, 0.0))


def zscore_with(med: float, scale: float, x: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, dtype=float) - med) / max(float(scale), 1e-6)).astype(np.float32)


def odd_window(n: int) -> int:
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def normalized_patches(y: np.ndarray, window: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    window = odd_window(window)
    pad = window // 2
    patches = sliding_window_view(np.pad(y, (pad, pad), mode="edge"), window_shape=window)
    mean = patches.mean(axis=1, keepdims=True)
    std = patches.std(axis=1, keepdims=True)
    return ((patches - mean) / np.maximum(std, 1e-4)).astype(np.float32)


def patch_cost_matrix(h_gr: np.ndarray, t_gr: np.ndarray, windows: str) -> np.ndarray:
    parsed = [odd_window(int(v)) for v in parse_float_list(windows)]
    if not parsed:
        return np.zeros((len(h_gr), len(t_gr)), dtype=np.float32)
    gr_med, gr_scale = robust_center_scale(np.concatenate([h_gr, t_gr]))
    h_base = zscore_with(gr_med, gr_scale, smooth1d(h_gr, 7))
    t_base = zscore_with(gr_med, gr_scale, smooth1d(t_gr, 7))
    mats = []
    for window in parsed:
        hp = normalized_patches(h_base, window)
        tp = normalized_patches(t_base, window)
        h2 = np.sum(hp * hp, axis=1, keepdims=True)
        t2 = np.sum(tp * tp, axis=1, keepdims=True).T
        cost = (h2 + t2 - 2.0 * (hp @ tp.T)) / float(window)
        med = float(np.nanmedian(cost))
        mad = 1.4826 * float(np.nanmedian(np.abs(cost - med)))
        mats.append(((cost - med) / max(mad, 1e-3)).astype(np.float32))
    return np.mean(mats, axis=0).astype(np.float32)


def build_features(
    h_gr: np.ndarray,
    h_md: np.ndarray,
    t_gr: np.ndarray,
    t_tvt: np.ndarray,
    mode: str,
    motif_scales_ft: str,
) -> tuple[np.ndarray, np.ndarray]:
    h_gr = smooth1d(h_gr, 7)
    t_gr = smooth1d(t_gr, 7)
    gr_med, gr_scale = robust_center_scale(np.concatenate([h_gr, t_gr]))
    h_d = gradient_feature(h_gr, h_md)
    t_d = gradient_feature(t_gr, t_tvt)
    d_med, d_scale = robust_center_scale(np.concatenate([h_d, t_d]))
    h_dd = gradient_feature(h_d, h_md)
    t_dd = gradient_feature(t_d, t_tvt)
    dd_med, dd_scale = robust_center_scale(np.concatenate([h_dd, t_dd]))
    h_cols = [
        zscore_with(gr_med, gr_scale, h_gr),
        0.5 * zscore_with(d_med, d_scale, h_d),
        0.25 * zscore_with(dd_med, dd_scale, h_dd),
    ]
    t_cols = [
        zscore_with(gr_med, gr_scale, t_gr),
        0.5 * zscore_with(d_med, d_scale, t_d),
        0.25 * zscore_with(dd_med, dd_scale, t_dd),
    ]
    if mode == "multiscale":
        scales = parse_float_list(motif_scales_ft)
        w = 1.0 / max(len(scales), 1)
        for scale in scales:
            h_s = gaussian_by_ft(h_gr, h_md, scale)
            t_s = gaussian_by_ft(t_gr, t_tvt, scale)
            h_sd = gradient_feature(h_s, h_md)
            t_sd = gradient_feature(t_s, t_tvt)
            h_std = local_std_by_ft(h_gr, h_md, scale)
            t_std = local_std_by_ft(t_gr, t_tvt, scale)
            s_med, s_scale = robust_center_scale(np.concatenate([h_s, t_s]))
            sd_med, sd_scale = robust_center_scale(np.concatenate([h_sd, t_sd]))
            std_med, std_scale = robust_center_scale(np.concatenate([h_std, t_std]))
            h_cols.extend(
                [
                    0.45 * w * zscore_with(s_med, s_scale, h_s),
                    0.30 * w * zscore_with(sd_med, sd_scale, h_sd),
                    0.25 * w * zscore_with(std_med, std_scale, h_std),
                ]
            )
            t_cols.extend(
                [
                    0.45 * w * zscore_with(s_med, s_scale, t_s),
                    0.30 * w * zscore_with(sd_med, sd_scale, t_sd),
                    0.25 * w * zscore_with(std_med, std_scale, t_std),
                ]
            )
    elif mode != "point":
        raise ValueError(f"unknown emission_mode={mode!r}")
    h_feat = np.stack(h_cols, axis=1)
    t_feat = np.stack(t_cols, axis=1)
    return h_feat.astype(np.float32), t_feat.astype(np.float32)


def calibrate_magnitude(md: np.ndarray, z: np.ndarray, gr: np.ndarray, tvt_input: np.ndarray, anchor_idx: int, cfg: TypewellHMMConfig) -> tuple[np.ndarray, np.ndarray, float, float, float, int]:
    visible = np.isfinite(tvt_input)
    obs_idx = finite_tail_indices(md, visible, anchor_idx, cfg.tail_ft, cfg.max_visible)
    anchor_md = float(md[anchor_idx])
    coord_input = tvt_input + z
    tail_rate = anchored_tail_rate(md, coord_input, obs_idx, anchor_md)

    # Reuse the apparent-dip fit API. It only accesses matching attributes.
    class _Cfg:
        pass

    tc = _Cfg()
    tc.radius_ft = cfg.radius_ft
    tc.smooth_sigma_samples = cfg.smooth_sigma_samples
    tc.min_distance_ft = cfg.min_distance_ft
    tc.half_window_ft = cfg.half_window_ft
    tc.min_amplitude_api = cfg.min_amplitude_api
    tc.max_relative_rmse = cfg.max_relative_rmse
    tc.max_transitions_per_well = cfg.max_transitions_per_well
    trans = fit_all_transitions(md, gr, tc)

    if trans.empty:
        return np.asarray([anchor_md], dtype=float), np.asarray([abs(tail_rate)], dtype=float), tail_rate, 0.0, 0.0, 0

    trans_md = trans["center_md"].to_numpy(float)
    q_abs = trans["q_abs"].to_numpy(float)
    visible_coord = np.where(visible, coord_input, np.nan)
    visible_rate = np.gradient(visible_coord[: anchor_idx + 1], md[: anchor_idx + 1])
    vis_mask = trans_md <= anchor_md
    vis_nodes = trans_md[vis_mask]
    vis_q = q_abs[vis_mask]
    vis_rate_abs = np.abs(interp_finite(vis_nodes, md[: anchor_idx + 1], visible_rate, fill=abs(tail_rate)))
    cal_a, cal_b, n_cal = fit_visible_calibration(vis_q, vis_rate_abs, tail_rate)

    fwd_mask = trans_md > anchor_md
    fwd_nodes = trans_md[fwd_mask]
    fwd_q = q_abs[fwd_mask]
    fwd_mag = np.clip(cal_a + cal_b * fwd_q, cfg.rate_floor, cfg.rate_ceil)
    if len(fwd_nodes) == 0:
        return np.asarray([anchor_md], dtype=float), np.asarray([abs(tail_rate)], dtype=float), tail_rate, cal_a, cal_b, n_cal
    node_md = np.concatenate([[anchor_md], fwd_nodes])
    node_mag = np.concatenate([[min(abs(tail_rate), cfg.rate_ceil)], fwd_mag])
    return node_md, node_mag, tail_rate, cal_a, cal_b, n_cal


def viterbi_typewell_path(
    md: np.ndarray,
    z: np.ndarray,
    h_feat: np.ndarray,
    tvt_grid: np.ndarray,
    t_feat: np.ndarray,
    rate_mag: np.ndarray,
    anchor_md: float,
    anchor_s: float,
    cfg: TypewellHMMConfig,
    emission_extra: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n_h = len(md)
    n_t = len(tvt_grid)
    emission = np.sum((h_feat[:, None, :] - t_feat[None, :, :]) ** 2, axis=2).astype(np.float32)
    emission *= float(cfg.emission_weight)
    if emission_extra is not None and cfg.patch_weight > 0:
        emission = emission + float(cfg.patch_weight) * emission_extra.astype(np.float32)
    sigma = max(float(cfg.transition_sigma), 1e-6)
    beam = max(4, min(int(cfg.beam_size), n_t))

    costs = np.full((n_h, n_t), np.inf, dtype=np.float32)
    pred = np.full((n_h, n_t), -1, dtype=np.int32)

    dmd0 = np.maximum(md[0] - anchor_md, 1e-3)
    cur_s = tvt_grid + z[0]
    rate0 = (cur_s - anchor_s) / dmd0
    costs[0] = emission[0] + ((np.abs(rate0) - rate_mag[0]) / sigma) ** 2

    for i in range(1, n_h):
        dmd = max(float(md[i] - md[i - 1]), 1e-3)
        prev_top = np.argpartition(costs[i - 1], beam - 1)[:beam]
        prev_s = tvt_grid[prev_top] + z[i - 1]
        cur_s = tvt_grid + z[i]
        rates = (cur_s[None, :] - prev_s[:, None]) / dmd
        trans = ((np.abs(rates) - rate_mag[i]) / sigma) ** 2
        total = costs[i - 1, prev_top][:, None] + trans
        best = np.argmin(total, axis=0)
        costs[i] = emission[i] + total[best, np.arange(n_t)]
        pred[i] = prev_top[best]

    path_idx = np.empty(n_h, dtype=np.int32)
    path_idx[-1] = int(np.argmin(costs[-1]))
    for i in range(n_h - 2, -1, -1):
        path_idx[i] = pred[i + 1, path_idx[i + 1]]
    return tvt_grid[path_idx].astype(np.float32), path_idx


def predict_one(path: Path, cfg: TypewellHMMConfig) -> dict | None:
    with np.load(path, allow_pickle=False) as zf:
        well = str(zf["well_id"]) if "well_id" in zf.files else path.stem
        md = np.asarray(zf["h_MD"], dtype=float)
        z = np.asarray(zf["h_Z"], dtype=float)
        gr = smooth1d(np.asarray(zf["h_GR"], dtype=float), 7)
        tvt = np.asarray(zf["h_TVT"], dtype=float)
        tvt_input = np.asarray(zf["h_TVT_input"], dtype=float)
        tw_tvt_raw = np.asarray(zf["t_TVT"], dtype=float)
        tw_gr_raw = smooth1d(np.asarray(zf["t_GR"], dtype=float), 7)

    visible = np.isfinite(tvt_input)
    eval_mask = (~visible) & np.isfinite(tvt)
    if visible.sum() < cfg.min_visible or eval_mask.sum() < cfg.min_eval:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_full = np.flatnonzero(eval_mask & (np.arange(len(md)) > anchor_idx))
    if len(eval_full) < cfg.min_eval:
        return None

    row_axis = np.arange(len(md), dtype=float)
    src_rows = np.linspace(float(eval_full[0]), float(eval_full[-1]), int(cfg.n_h), dtype=np.float32)
    md_s = fill_interp(src_rows, row_axis, md).astype(float)
    z_s = fill_interp(src_rows, row_axis, z).astype(float)
    gr_s = fill_interp(src_rows, row_axis, gr).astype(float)
    target = fill_interp(src_rows, row_axis, tvt).astype(float)

    anchor_md = float(md[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    anchor_s = anchor_tvt + float(z[anchor_idx])
    node_md, node_mag, tail_rate, cal_a, cal_b, n_cal = calibrate_magnitude(md, z, gr, tvt_input, anchor_idx, cfg)
    rate_mag = interp_finite(md_s, node_md, node_mag, fill=min(abs(tail_rate), cfg.rate_ceil))
    rate_mag = np.clip(rate_mag, cfg.rate_floor, cfg.rate_ceil)

    tvt_grid = np.linspace(float(np.nanmin(tw_tvt_raw)), float(np.nanmax(tw_tvt_raw)), int(cfg.n_t), dtype=np.float32)
    tw_gr = fill_interp(tvt_grid, tw_tvt_raw, tw_gr_raw).astype(float)
    h_feat, t_feat = build_features(gr_s, md_s, tw_gr, tvt_grid, cfg.emission_mode, cfg.motif_scales_ft)
    extra = patch_cost_matrix(gr_s, tw_gr, cfg.patch_windows) if cfg.patch_weight > 0 else None
    hmm_tvt, path_idx = viterbi_typewell_path(
        md_s,
        z_s,
        h_feat,
        tvt_grid,
        t_feat,
        rate_mag,
        anchor_md,
        anchor_s,
        cfg,
        emission_extra=extra,
    )

    hold = np.full_like(target, anchor_tvt, dtype=float)
    tail_coord = anchor_s + tail_rate * (md_s - anchor_md)
    tail_tvt = tail_coord - z_s
    err_hmm = hmm_tvt - target
    return {
        "well": well,
        "n_eval": int(len(target)),
        "n_nodes": int(len(node_md)),
        "n_calibration_transitions": int(n_cal),
        "anchor_md": anchor_md,
        "anchor_tvt": anchor_tvt,
        "tail_rate": float(tail_rate),
        "cal_a": float(cal_a),
        "cal_b": float(cal_b),
        "rate_mag_median": float(np.nanmedian(rate_mag)),
        "rmse_hold": rmse(hold - target),
        "rmse_tail": rmse(tail_tvt - target),
        "rmse_typewell_hmm": rmse(err_hmm),
        "_md": md_s.astype(np.float32),
        "_gr": gr_s.astype(np.float32),
        "_target": target.astype(np.float32),
        "_hold": hold.astype(np.float32),
        "_tail": tail_tvt.astype(np.float32),
        "_typewell_hmm": hmm_tvt.astype(np.float32),
        "_rate_mag": rate_mag.astype(np.float32),
        "_node_md": node_md.astype(np.float32),
        "_node_mag": node_mag.astype(np.float32),
        "_path_idx": path_idx.astype(np.int32),
    }


def safe_predict(path: Path, cfg_dict: dict) -> tuple[str, dict | None, str | None]:
    try:
        return path.stem, predict_one(path, TypewellHMMConfig(**cfg_dict)), None
    except Exception:
        return path.stem, None, traceback.format_exc()


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = []
    for row in rows:
        for key in row:
            if not key.startswith("_") and key not in keys:
                keys.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in keys})


def write_report(results: list[dict], errors: dict[str, str], cfg: TypewellHMMConfig, out_dir: Path) -> None:
    write_csv(out_dir / "well_metrics.csv", results)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    lines = [f"# GR-width Typewell HMM - {len(results)} wells", ""]
    summary = {**asdict(cfg), "n_wells": len(results), "n_errors": len(errors)}
    if results:
        import pandas as pd

        df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
        names = ["hold", "tail", "typewell_hmm"]
        lines += [
            "```",
            f"{'metric':18}{'median':>10}{'mean':>10}{'beats_tail':>12}{'beats_hold':>12}",
        ]
        for name in names:
            col = f"rmse_{name}"
            beats_tail = int((df[col] < df["rmse_tail"]).sum()) if name != "tail" else int((df[col] < df["rmse_hold"]).sum())
            beats_hold = int((df[col] < df["rmse_hold"]).sum())
            lines.append(f"{name:18}{df[col].median():>10.2f}{df[col].mean():>10.2f}{beats_tail:>12}{beats_hold:>12}")
            summary[f"median_rmse_{name}"] = float(df[col].median())
            summary[f"mean_rmse_{name}"] = float(df[col].mean())
        lines += ["```", ""]
        lines.append(f"median rate_mag: {df['rate_mag_median'].median():.4f}")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def plot_examples(results: list[dict], out_dir: Path, n: int) -> None:
    if plt is None or n <= 0 or not results:
        return
    import pandas as pd

    plot_dir = out_dir / "examples"
    plot_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    df["gain_vs_tail"] = df["rmse_tail"] - df["rmse_typewell_hmm"]
    pick_wells = (
        df.sort_values("gain_vs_tail", ascending=False)["well"].head(n // 2 + 1).tolist()
        + df.sort_values("gain_vs_tail", ascending=True)["well"].head(n // 2 + 1).tolist()
    )
    by_well = {r["well"]: r for r in results}
    seen = set()
    for well in pick_wells:
        if well in seen:
            continue
        seen.add(well)
        r = by_well[well]
        fig, axes = plt.subplots(3, 1, figsize=(13.5, 8.0), sharex=True)
        axes[0].plot(r["_md"], r["_gr"], color="0.25", lw=0.8)
        axes[0].set_ylabel("GR_h")
        axes[0].set_title(f"{well} | hold={r['rmse_hold']:.2f} tail={r['rmse_tail']:.2f} hmm={r['rmse_typewell_hmm']:.2f}")
        axes[1].plot(r["_md"], r["_target"], color="black", lw=1.4, label="target")
        axes[1].plot(r["_md"], r["_hold"], color="0.55", lw=0.9, label="hold")
        axes[1].plot(r["_md"], r["_tail"], color="tab:blue", lw=1.0, label="tail")
        axes[1].plot(r["_md"], r["_typewell_hmm"], color="tab:red", lw=1.0, label="typewell HMM")
        axes[1].set_ylabel("TVT")
        axes[1].legend(fontsize=8)
        axes[2].plot(r["_md"], r["_rate_mag"], color="tab:purple", lw=0.9, label="|dS/dMD| prior")
        axes[2].scatter(r["_node_md"], r["_node_mag"], color="tab:purple", s=12)
        axes[2].set_ylabel("rate magnitude")
        axes[2].set_xlabel("MD")
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{well}_gr_width_typewell_hmm.png", dpi=150)
        plt.close(fig)
        if len(seen) >= n:
            break


def run(cfg: TypewellHMMConfig) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = list_npz_paths(Path(cfg.data_root), cfg.split, cfg.max_wells, cfg.seed)
    results = []
    errors = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(safe_predict, p, cfg_dict): p for p in paths}
        for i, fut in enumerate(as_completed(futs), 1):
            name, result, err = fut.result()
            if err:
                errors[name] = err
            elif result is not None:
                results.append(result)
            if i % 50 == 0:
                print(f"[gr-hmm] {i}/{len(paths)} done results={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)
    plot_examples(results, out_dir, cfg.plot_examples)
    print(f"[gr-hmm] wrote {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=TypewellHMMConfig.data_root)
    ap.add_argument("--split", default=TypewellHMMConfig.split)
    ap.add_argument("--out-dir", default=TypewellHMMConfig.out_dir)
    ap.add_argument("--max-wells", type=int, default=TypewellHMMConfig.max_wells)
    ap.add_argument("--jobs", type=int, default=TypewellHMMConfig.jobs)
    ap.add_argument("--seed", type=int, default=TypewellHMMConfig.seed)
    ap.add_argument("--n-h", type=int, default=TypewellHMMConfig.n_h)
    ap.add_argument("--n-t", type=int, default=TypewellHMMConfig.n_t)
    ap.add_argument("--rate-ceil", type=float, default=TypewellHMMConfig.rate_ceil)
    ap.add_argument("--transition-sigma", type=float, default=TypewellHMMConfig.transition_sigma)
    ap.add_argument("--emission-weight", type=float, default=TypewellHMMConfig.emission_weight)
    ap.add_argument("--emission-mode", choices=["point", "multiscale"], default=TypewellHMMConfig.emission_mode)
    ap.add_argument("--motif-scales-ft", default=TypewellHMMConfig.motif_scales_ft)
    ap.add_argument("--patch-weight", type=float, default=TypewellHMMConfig.patch_weight)
    ap.add_argument("--patch-windows", default=TypewellHMMConfig.patch_windows)
    ap.add_argument("--beam-size", type=int, default=TypewellHMMConfig.beam_size)
    ap.add_argument("--plot-examples", type=int, default=TypewellHMMConfig.plot_examples)
    args = ap.parse_args()
    run(TypewellHMMConfig(**vars(args)))


if __name__ == "__main__":
    main()
