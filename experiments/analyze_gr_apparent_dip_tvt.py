#!/usr/bin/env python3
"""Audit GR apparent-dip information for TVT reconstruction.

The tested hypothesis is:

    non-azimuthal GR transition width -> |q| ~= |dS/dMD|, with S = TVT + Z

The sign/branch is not observable from non-azimuthal GR alone, so this script
reports deployable branch choices and an oracle-sign upper bound.  This keeps
the test falsifiable: if the oracle-sign curve is not good, transition width is
not carrying enough useful rate information in this dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.signal import find_peaks

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - plotting is optional on lean pods.
    plt = None


NPZ_DEFAULT = "data/npz/rogii"
EPS = 1e-12


@dataclass
class ApparentDipAuditConfig:
    data_root: str = NPZ_DEFAULT
    split: str = "train"
    out_dir: str = "outputs/gr_apparent_dip_tvt_audit"
    max_wells: int = 0
    jobs: int = 8
    seed: int = 17
    stride: int = 2
    tail_ft: float = 800.0
    max_visible: int = 256
    min_visible: int = 40
    min_eval: int = 100
    rate_target: str = "structural"
    radius_ft: float = 1.0
    smooth_sigma_samples: float = 4.0
    min_distance_ft: float = 8.0
    half_window_ft: float = 18.0
    min_amplitude_api: float = 8.0
    max_relative_rmse: float = 0.35
    max_transitions_per_well: int = 80
    rate_floor: float = 0.0
    rate_ceil: float = 1.5
    dp_smooth_weight: float = 4.0
    dp_prior_weight: float = 0.25
    plot_examples: int = 12


@dataclass(frozen=True)
class TransitionFit:
    center_md: float
    delta_s_ft: float
    q_abs: float
    gr_before: float
    gr_after: float
    baseline_slope: float
    rmse_api: float
    amplitude_api: float
    relative_rmse: float
    success: bool
    n_points: int

    def to_dict(self) -> dict:
        return asdict(self)


def rmse(err: np.ndarray) -> float:
    err = np.asarray(err, dtype=float)
    err = err[np.isfinite(err)]
    return float(np.sqrt(np.mean(err * err))) if len(err) else float("nan")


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


def validate_md(md: np.ndarray) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    if md.ndim != 1 or md.size < 2:
        raise ValueError("MD must be a 1D vector with at least two points")
    if not np.all(np.isfinite(md)) or np.any(np.diff(md) <= 0):
        raise ValueError("MD must be finite and strictly increasing")
    return md


def smooth1d(y: np.ndarray, win: int = 7) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(y)
    if ok.sum() == 0:
        return np.zeros(len(y), dtype=np.float32)
    filled = np.interp(np.arange(len(y)), np.flatnonzero(ok), y[ok])
    win = max(1, int(win) | 1)
    if win <= 1:
        return filled.astype(np.float32)
    pad = win // 2
    kernel = np.ones(win, dtype=float) / float(win)
    return np.convolve(np.pad(filled, (pad, pad), mode="edge"), kernel, mode="valid")[: len(y)].astype(np.float32)


def sphere_fraction(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    out[x <= -1.0] = 0.0
    out[x >= 1.0] = 1.0
    inside = (x > -1.0) & (x < 1.0)
    xi = x[inside]
    out[inside] = 0.5 + 0.75 * xi - 0.25 * xi**3
    return out


def single_boundary_response(
    md: np.ndarray,
    center_md: float,
    delta_s_ft: float,
    gr_before: float,
    gr_after: float,
    baseline_slope: float,
) -> np.ndarray:
    x = 2.0 * (np.asarray(md, dtype=float) - float(center_md)) / max(float(delta_s_ft), EPS)
    return gr_before + (gr_after - gr_before) * sphere_fraction(x) + baseline_slope * (md - center_md)


def find_candidate_boundaries(
    md: np.ndarray,
    gr: np.ndarray,
    smooth_sigma_samples: float,
    min_distance_ft: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    md = validate_md(md)
    gr = np.asarray(gr, dtype=float)
    smooth = gaussian_filter1d(gr, float(smooth_sigma_samples))
    score = np.abs(np.gradient(smooth, md))
    median = float(np.median(score))
    mad = 1.4826 * float(np.median(np.abs(score - median)))
    dynamic = float(np.max(score) - np.min(score))
    prominence = max(3.0 * mad, 0.05 * dynamic, EPS)
    step = float(np.median(np.diff(md)))
    distance_samples = max(1, int(round(float(min_distance_ft) / max(step, EPS))))
    peaks, _ = find_peaks(score, prominence=prominence, distance=distance_samples)
    return peaks.astype(int), smooth, score


def fit_transition(
    md: np.ndarray,
    gr: np.ndarray,
    radius_ft: float,
    center_guess_md: float,
    half_window_ft: float,
) -> TransitionFit:
    md = validate_md(md)
    gr = np.asarray(gr, dtype=float)
    mask = (
        (md >= center_guess_md - half_window_ft)
        & (md <= center_guess_md + half_window_ft)
        & np.isfinite(gr)
    )
    x = md[mask]
    y = gr[mask]
    if x.size < 12:
        raise ValueError("not enough transition points")

    edge_n = max(3, x.size // 8)
    left0 = float(np.median(y[:edge_n]))
    right0 = float(np.median(y[-edge_n:]))
    span = float(x[-1] - x[0])
    step = float(np.median(np.diff(x)))
    min_width = max(2.0 * float(radius_ft), 2.0 * step)
    width0 = max(min_width, min(span / 3.0, 0.8 * span))
    y_min, y_max = float(np.min(y)), float(np.max(y))
    y_range = max(y_max - y_min, 1.0)
    max_slope = 10.0 * y_range / max(span, step)

    p0 = np.asarray([center_guess_md, np.log(width0), left0, right0, 0.0], dtype=float)
    lower = np.asarray([x[0], np.log(min_width), y_min - y_range, y_min - y_range, -max_slope])
    upper = np.asarray([x[-1], np.log(1.5 * span), y_max + y_range, y_max + y_range, max_slope])

    robust_scale = 1.4826 * np.median(np.abs(y - np.median(y)))
    robust_scale = max(float(robust_scale), 1.0)

    def residuals(params: np.ndarray) -> np.ndarray:
        center, log_width, before, after, slope = params
        return single_boundary_response(x, center, float(np.exp(log_width)), before, after, slope) - y

    result = least_squares(
        residuals,
        p0,
        bounds=(lower, upper),
        loss="soft_l1",
        f_scale=robust_scale,
        max_nfev=1200,
    )
    center, log_width, before, after, slope = result.x
    width = float(np.exp(log_width))
    pred = single_boundary_response(x, center, width, before, after, slope)
    fit_rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    amp = float(abs(after - before))
    rel = fit_rmse / max(amp, EPS)
    q_abs = float(np.clip(2.0 * float(radius_ft) / max(width, EPS), 0.0, 1.0))
    return TransitionFit(
        center_md=float(center),
        delta_s_ft=width,
        q_abs=q_abs,
        gr_before=float(before),
        gr_after=float(after),
        baseline_slope=float(slope),
        rmse_api=fit_rmse,
        amplitude_api=amp,
        relative_rmse=float(rel),
        success=bool(result.success),
        n_points=int(x.size),
    )


def fit_all_transitions(md: np.ndarray, gr: np.ndarray, cfg: ApparentDipAuditConfig) -> pd.DataFrame:
    peaks, _, score = find_candidate_boundaries(md, gr, cfg.smooth_sigma_samples, cfg.min_distance_ft)
    if len(peaks) > cfg.max_transitions_per_well:
        order = np.argsort(score[peaks])[::-1][: cfg.max_transitions_per_well]
        peaks = np.sort(peaks[order])
    rows = []
    for idx in peaks:
        try:
            fit = fit_transition(md, gr, cfg.radius_ft, float(md[idx]), cfg.half_window_ft)
        except Exception:
            continue
        if (
            fit.success
            and fit.amplitude_api >= cfg.min_amplitude_api
            and fit.relative_rmse <= cfg.max_relative_rmse
        ):
            rows.append(fit.to_dict())
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows).sort_values("center_md").reset_index(drop=True)
    keep = []
    for i, row in out.iterrows():
        if not keep or row["center_md"] - out.loc[keep[-1], "center_md"] >= cfg.min_distance_ft * 0.5:
            keep.append(i)
        elif row["relative_rmse"] < out.loc[keep[-1], "relative_rmse"]:
            keep[-1] = i
    return out.loc[keep].reset_index(drop=True)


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


def anchored_tail_rate(md: np.ndarray, coord_input: np.ndarray, obs_idx: np.ndarray, anchor_md: float) -> float:
    if len(obs_idx) < 2:
        return 0.0
    obs = coord_input[obs_idx]
    x = md[obs_idx] - anchor_md
    ok = np.isfinite(x) & np.isfinite(obs)
    if ok.sum() < 2:
        return 0.0
    return float(np.polyfit(x[ok], obs[ok], 1)[0])


def interp_finite(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = 0.0) -> np.ndarray:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() == 0:
        return np.full_like(x_new, fill, dtype=float)
    if ok.sum() == 1:
        return np.full_like(x_new, float(y[ok][0]), dtype=float)
    order = np.argsort(x[ok])
    return np.interp(x_new, x[ok][order], y[ok][order], left=y[ok][order][0], right=y[ok][order][-1])


def fit_visible_calibration(q_abs: np.ndarray, rate_abs: np.ndarray, fallback_rate: float) -> tuple[float, float, int]:
    q_abs = np.asarray(q_abs, dtype=float)
    rate_abs = np.asarray(rate_abs, dtype=float)
    ok = np.isfinite(q_abs) & np.isfinite(rate_abs) & (q_abs > 1e-4) & (rate_abs >= 0)
    if ok.sum() >= 4:
        x = np.column_stack([np.ones(ok.sum()), q_abs[ok]])
        coef, *_ = np.linalg.lstsq(x, rate_abs[ok], rcond=None)
        return float(coef[0]), float(coef[1]), int(ok.sum())
    q_med = float(np.nanmedian(q_abs[ok])) if ok.any() else 1.0
    scale = abs(float(fallback_rate)) / max(q_med, 1e-3)
    return 0.0, float(scale), int(ok.sum())


def integrate_rate(anchor_md: float, anchor_s: float, md_eval: np.ndarray, rate_eval: np.ndarray) -> np.ndarray:
    x = np.concatenate([[float(anchor_md)], np.asarray(md_eval, dtype=float)])
    r = np.concatenate([[float(rate_eval[0]) if len(rate_eval) else 0.0], np.asarray(rate_eval, dtype=float)])
    ds = np.diff(x)
    area = 0.5 * (r[:-1] + r[1:]) * ds
    return anchor_s + np.concatenate([[0.0], np.cumsum(area)])[1:]


def dp_signed_rates(node_md: np.ndarray, node_mag: np.ndarray, prior_rate: float, cfg: ApparentDipAuditConfig) -> np.ndarray:
    node_md = np.asarray(node_md, dtype=float)
    node_mag = np.asarray(node_mag, dtype=float)
    if len(node_md) == 0:
        return np.asarray([], dtype=float)
    candidates = np.stack([-node_mag, node_mag], axis=1)
    local = cfg.dp_prior_weight * (candidates - float(prior_rate)) ** 2
    cost = np.full_like(local, np.inf)
    pred = np.full(local.shape, -1, dtype=int)
    cost[0] = local[0]
    for i in range(1, len(node_md)):
        dist = max(float(node_md[i] - node_md[i - 1]), EPS)
        for b in range(2):
            transition = cost[i - 1] + cfg.dp_smooth_weight * (candidates[i, b] - candidates[i - 1]) ** 2 / dist
            j = int(np.argmin(transition))
            cost[i, b] = local[i, b] + transition[j]
            pred[i, b] = j
    branch = np.empty(len(node_md), dtype=int)
    branch[-1] = int(np.argmin(cost[-1]))
    for i in range(len(node_md) - 2, -1, -1):
        branch[i] = pred[i + 1, branch[i + 1]]
    return candidates[np.arange(len(node_md)), branch]


def list_npz_paths(data_root: Path, split: str, max_wells: int, seed: int) -> list[Path]:
    index = data_root / f"{split}_index.json"
    if index.exists():
        rows = json.loads(index.read_text(encoding="utf-8"))
        paths = []
        for row in rows:
            raw = Path(str(row["path"]).replace("\\", "/"))
            for candidate in [raw, data_root / raw.name, data_root / split / raw.name]:
                if candidate.exists():
                    paths.append(candidate)
                    break
    else:
        paths = sorted((data_root / split).glob("*.npz"))
    paths = [p for p in paths if p.exists()]
    if max_wells and len(paths) > max_wells:
        rng = random.Random(seed)
        rng.shuffle(paths)
        paths = sorted(paths[:max_wells])
    return sorted(paths)


def predict_one(path: Path, cfg: ApparentDipAuditConfig) -> dict | None:
    with np.load(path, allow_pickle=False) as zf:
        well = str(zf["well_id"]) if "well_id" in zf.files else path.stem
        md = np.asarray(zf["h_MD"], dtype=float)
        z = np.asarray(zf["h_Z"], dtype=float)
        gr = smooth1d(np.asarray(zf["h_GR"], dtype=float), win=7)
        tvt = np.asarray(zf["h_TVT"], dtype=float)
        tvt_input = np.asarray(zf["h_TVT_input"], dtype=float)
    visible = np.isfinite(tvt_input)
    eval_mask = (~visible) & np.isfinite(tvt)
    if visible.sum() < cfg.min_visible or eval_mask.sum() < cfg.min_eval:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_idx = np.flatnonzero(eval_mask & (np.arange(len(md)) > anchor_idx))[:: max(1, int(cfg.stride))]
    if len(eval_idx) < cfg.min_eval:
        return None
    obs_idx = finite_tail_indices(md, visible, anchor_idx, cfg.tail_ft, cfg.max_visible)
    if len(obs_idx) < 8:
        return None

    anchor_md = float(md[anchor_idx])
    anchor_z = float(z[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    if cfg.rate_target == "structural":
        coord_true = tvt + z
        coord_input = tvt_input + z
        anchor_coord = anchor_tvt + anchor_z

        def coord_to_tvt(coord: np.ndarray, idx: np.ndarray) -> np.ndarray:
            return coord - z[idx]

    elif cfg.rate_target == "tvt":
        coord_true = tvt
        coord_input = tvt_input
        anchor_coord = anchor_tvt

        def coord_to_tvt(coord: np.ndarray, idx: np.ndarray) -> np.ndarray:
            return coord

    else:
        raise ValueError(f"unknown rate_target={cfg.rate_target!r}")

    tail_rate = anchored_tail_rate(md, coord_input, obs_idx, anchor_md)

    trans = fit_all_transitions(md, gr, cfg)
    true_rate = np.gradient(coord_true, md)
    visible_coord = np.where(visible, coord_input, np.nan)
    visible_rate = np.gradient(visible_coord[: anchor_idx + 1], md[: anchor_idx + 1])

    if trans.empty:
        trans_md = np.asarray([], dtype=float)
        q_abs = np.asarray([], dtype=float)
    else:
        trans_md = trans["center_md"].to_numpy(float)
        q_abs = trans["q_abs"].to_numpy(float)

    vis_nodes = trans_md[trans_md <= anchor_md]
    vis_q = q_abs[trans_md <= anchor_md]
    vis_rate_abs = np.abs(interp_finite(vis_nodes, md[: anchor_idx + 1], visible_rate, fill=abs(tail_rate)))
    cal_a, cal_b, n_cal = fit_visible_calibration(vis_q, vis_rate_abs, tail_rate)

    eval_nodes = trans_md[trans_md > anchor_md]
    eval_q = q_abs[trans_md > anchor_md]
    raw_mag_nodes = np.clip(cal_a + cal_b * eval_q, cfg.rate_floor, cfg.rate_ceil)
    if len(raw_mag_nodes) == 0:
        node_md = np.asarray([anchor_md], dtype=float)
        mag_nodes = np.asarray([abs(tail_rate)], dtype=float)
    else:
        node_md = np.concatenate([[anchor_md], eval_nodes])
        mag_nodes = np.concatenate([[abs(tail_rate)], raw_mag_nodes])

    eval_md = md[eval_idx]
    eval_z = z[eval_idx]
    target = tvt[eval_idx]
    hold = np.full(len(eval_idx), anchor_tvt, dtype=float)
    tail_coord = anchor_coord + tail_rate * (eval_md - anchor_md)
    tail_tvt = coord_to_tvt(tail_coord, eval_idx)

    fixed_sign = 1.0 if tail_rate >= 0 else -1.0
    fixed_node_rate = fixed_sign * mag_nodes
    fixed_rate = interp_finite(eval_md, node_md, fixed_node_rate, fill=tail_rate)
    fixed_tvt = coord_to_tvt(integrate_rate(anchor_md, anchor_coord, eval_md, fixed_rate), eval_idx)

    dp_node_rate = dp_signed_rates(node_md, mag_nodes, tail_rate, cfg)
    dp_rate = interp_finite(eval_md, node_md, dp_node_rate, fill=tail_rate)
    dp_tvt = coord_to_tvt(integrate_rate(anchor_md, anchor_coord, eval_md, dp_rate), eval_idx)

    true_node_rate = interp_finite(node_md, md, true_rate, fill=tail_rate)
    oracle_node_rate = np.sign(true_node_rate) * mag_nodes
    oracle_rate = interp_finite(eval_md, node_md, oracle_node_rate, fill=tail_rate)
    oracle_tvt = coord_to_tvt(integrate_rate(anchor_md, anchor_coord, eval_md, oracle_rate), eval_idx)

    true_eval_rate = interp_finite(eval_md, md, true_rate, fill=tail_rate)
    transition_true_abs = np.abs(interp_finite(eval_nodes, md, true_rate, fill=np.nan)) if len(eval_nodes) else np.asarray([])
    transition_corr = float(np.corrcoef(eval_q, transition_true_abs)[0, 1]) if len(eval_q) >= 3 and np.isfinite(transition_true_abs).sum() >= 3 else float("nan")

    row = {
        "well": well,
        "n_eval": int(len(eval_idx)),
        "n_transitions": int(len(trans)),
        "n_eval_transitions": int(len(eval_nodes)),
        "n_calibration_transitions": int(n_cal),
        "anchor_md": anchor_md,
        "anchor_tvt": anchor_tvt,
        "rate_target": cfg.rate_target,
        "tail_rate": float(tail_rate),
        "cal_a": float(cal_a),
        "cal_b": float(cal_b),
        "q_abs_eval_median": float(np.nanmedian(eval_q)) if len(eval_q) else float("nan"),
        "true_abs_rate_eval_median": float(np.nanmedian(np.abs(true_eval_rate))),
        "transition_q_true_abs_corr": transition_corr,
        "rmse_hold": rmse(hold - target),
        "rmse_tail": rmse(tail_tvt - target),
        "rmse_q_fixed_sign": rmse(fixed_tvt - target),
        "rmse_q_dp_sign": rmse(dp_tvt - target),
        "rmse_q_oracle_sign": rmse(oracle_tvt - target),
        "_md": eval_md.astype(np.float32),
        "_gr_md": md.astype(np.float32),
        "_gr": gr.astype(np.float32),
        "_target": target.astype(np.float32),
        "_hold": hold.astype(np.float32),
        "_tail": tail_tvt.astype(np.float32),
        "_q_fixed_sign": fixed_tvt.astype(np.float32),
        "_q_dp_sign": dp_tvt.astype(np.float32),
        "_q_oracle_sign": oracle_tvt.astype(np.float32),
        "_node_md": node_md.astype(np.float32),
        "_node_rate_dp": dp_node_rate.astype(np.float32),
        "_node_rate_oracle": oracle_node_rate.astype(np.float32),
        "_node_mag": mag_nodes.astype(np.float32),
        "_transition_md": trans_md.astype(np.float32),
        "_transition_q_abs": q_abs.astype(np.float32),
    }
    return row


def safe_predict(path: Path, cfg_dict: dict) -> tuple[str, dict | None, str | None]:
    try:
        cfg = ApparentDipAuditConfig(**cfg_dict)
        out = predict_one(path, cfg)
        return path.stem, out, None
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


def summarize(results: list[dict], errors: dict[str, str], cfg: ApparentDipAuditConfig, out_dir: Path) -> None:
    write_csv(out_dir / "well_metrics.csv", results)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    names = ["hold", "tail", "q_fixed_sign", "q_dp_sign", "q_oracle_sign"]
    lines = [f"# GR apparent-dip TVT audit - {len(results)} wells", ""]
    if results:
        meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
        lines += [
            "```",
            f"{'metric':18}{'median':>10}{'mean':>10}{'beats_tail':>12}{'beats_hold':>12}",
        ]
        for name in names:
            col = f"rmse_{name}"
            beats_tail = int((meta[col] < meta["rmse_tail"]).sum()) if name != "tail" else int((meta[col] < meta["rmse_hold"]).sum())
            beats_hold = int((meta[col] < meta["rmse_hold"]).sum())
            lines.append(f"{name:18}{meta[col].median():>10.2f}{meta[col].mean():>10.2f}{beats_tail:>12}{beats_hold:>12}")
        lines += ["```", ""]
        lines.append(f"median transition corr(q_abs, |true rate|): {meta['transition_q_true_abs_corr'].median():.3f}")
        lines.append(f"median eval transitions/well: {meta['n_eval_transitions'].median():.1f}")
        summary = {
            **asdict(cfg),
            "n_wells": int(len(results)),
            "n_errors": int(len(errors)),
            "median_transition_corr": float(meta["transition_q_true_abs_corr"].median()),
        }
        for name in names:
            summary[f"median_rmse_{name}"] = float(meta[f"rmse_{name}"].median())
            summary[f"mean_rmse_{name}"] = float(meta[f"rmse_{name}"].mean())
    else:
        summary = {**asdict(cfg), "n_wells": 0, "n_errors": int(len(errors))}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


def plot_examples(results: list[dict], out_dir: Path, n: int, seed: int) -> None:
    if plt is None or n <= 0 or not results:
        return
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta["gain_oracle_vs_tail"] = meta["rmse_tail"] - meta["rmse_q_oracle_sign"]
    meta["gain_dp_vs_tail"] = meta["rmse_tail"] - meta["rmse_q_dp_sign"]
    pick_wells = []
    pick_wells += meta.sort_values("gain_oracle_vs_tail", ascending=False)["well"].head(n // 2 + 1).tolist()
    pick_wells += meta.sort_values("gain_dp_vs_tail", ascending=False)["well"].head(n // 2 + 1).tolist()
    pick_wells += meta.sort_values("rmse_q_dp_sign", ascending=False)["well"].head(max(1, n // 3)).tolist()
    by_well = {r["well"]: r for r in results}
    seen = set()
    for well in pick_wells:
        if well in seen or well not in by_well:
            continue
        seen.add(well)
        r = by_well[well]
        fig, axes = plt.subplots(3, 1, figsize=(13.5, 8.0), sharex=False)
        axes[0].plot(r["_gr_md"], r["_gr"], color="0.25", lw=0.7)
        if len(r["_transition_md"]):
            axes[0].vlines(r["_transition_md"], ymin=np.nanmin(r["_gr"]), ymax=np.nanmax(r["_gr"]), color="tab:red", alpha=0.18, lw=0.8)
        axes[0].set_ylabel("GR")
        axes[0].set_title(
            f"{well} | tail={r['rmse_tail']:.2f} dp={r['rmse_q_dp_sign']:.2f} oracle={r['rmse_q_oracle_sign']:.2f}"
        )
        axes[1].plot(r["_md"], r["_target"], color="black", lw=1.4, label="target TVT")
        axes[1].plot(r["_md"], r["_hold"], color="0.55", lw=0.9, label="hold")
        axes[1].plot(r["_md"], r["_tail"], color="tab:blue", lw=1.0, label="tail S-rate")
        axes[1].plot(r["_md"], r["_q_dp_sign"], color="tab:orange", lw=1.0, label="GR-width DP sign")
        axes[1].plot(r["_md"], r["_q_oracle_sign"], color="tab:red", lw=1.0, label="GR-width oracle sign")
        axes[1].set_ylabel("TVT")
        axes[1].legend(loc="best", fontsize=8)
        axes[2].plot(r["_node_md"], r["_node_mag"], color="0.25", lw=0.9, marker=".", label="calibrated |rate|")
        axes[2].plot(r["_node_md"], r["_node_rate_dp"], color="tab:orange", lw=0.9, marker=".", label="DP signed rate")
        axes[2].plot(r["_node_md"], r["_node_rate_oracle"], color="tab:red", lw=0.9, marker=".", label="oracle signed rate")
        axes[2].axhline(0.0, color="0.5", lw=0.7)
        axes[2].set_ylabel("rate")
        axes[2].set_xlabel("MD")
        axes[2].legend(loc="best", fontsize=8)
        for ax in axes:
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{well}_gr_apparent_dip_tvt.png", dpi=150)
        plt.close(fig)
        if len(seen) >= n:
            break


def run(cfg: ApparentDipAuditConfig) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = list_npz_paths(Path(cfg.data_root), cfg.split, cfg.max_wells, cfg.seed)
    results: list[dict] = []
    errors: dict[str, str] = {}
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
                print(f"[gr-dip] {i}/{len(paths)} done results={len(results)} errors={len(errors)}", flush=True)
    summarize(results, errors, cfg, out_dir)
    plot_examples(results, out_dir, cfg.plot_examples, cfg.seed)
    print(f"[gr-dip] wrote {out_dir}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=ApparentDipAuditConfig.data_root)
    ap.add_argument("--split", default=ApparentDipAuditConfig.split)
    ap.add_argument("--out-dir", default=ApparentDipAuditConfig.out_dir)
    ap.add_argument("--max-wells", type=int, default=ApparentDipAuditConfig.max_wells)
    ap.add_argument("--jobs", type=int, default=ApparentDipAuditConfig.jobs)
    ap.add_argument("--seed", type=int, default=ApparentDipAuditConfig.seed)
    ap.add_argument("--stride", type=int, default=ApparentDipAuditConfig.stride)
    ap.add_argument("--tail-ft", type=float, default=ApparentDipAuditConfig.tail_ft)
    ap.add_argument("--max-visible", type=int, default=ApparentDipAuditConfig.max_visible)
    ap.add_argument("--min-visible", type=int, default=ApparentDipAuditConfig.min_visible)
    ap.add_argument("--min-eval", type=int, default=ApparentDipAuditConfig.min_eval)
    ap.add_argument("--rate-target", choices=["structural", "tvt"], default=ApparentDipAuditConfig.rate_target)
    ap.add_argument("--radius-ft", type=float, default=ApparentDipAuditConfig.radius_ft)
    ap.add_argument("--smooth-sigma-samples", type=float, default=ApparentDipAuditConfig.smooth_sigma_samples)
    ap.add_argument("--min-distance-ft", type=float, default=ApparentDipAuditConfig.min_distance_ft)
    ap.add_argument("--half-window-ft", type=float, default=ApparentDipAuditConfig.half_window_ft)
    ap.add_argument("--min-amplitude-api", type=float, default=ApparentDipAuditConfig.min_amplitude_api)
    ap.add_argument("--max-relative-rmse", type=float, default=ApparentDipAuditConfig.max_relative_rmse)
    ap.add_argument("--max-transitions-per-well", type=int, default=ApparentDipAuditConfig.max_transitions_per_well)
    ap.add_argument("--rate-floor", type=float, default=ApparentDipAuditConfig.rate_floor)
    ap.add_argument("--rate-ceil", type=float, default=ApparentDipAuditConfig.rate_ceil)
    ap.add_argument("--dp-smooth-weight", type=float, default=ApparentDipAuditConfig.dp_smooth_weight)
    ap.add_argument("--dp-prior-weight", type=float, default=ApparentDipAuditConfig.dp_prior_weight)
    ap.add_argument("--plot-examples", type=int, default=ApparentDipAuditConfig.plot_examples)
    run(ApparentDipAuditConfig(**vars(ap.parse_args())))


if __name__ == "__main__":
    main()
