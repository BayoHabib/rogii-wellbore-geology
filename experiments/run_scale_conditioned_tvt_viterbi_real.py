#!/usr/bin/env python3
"""Scale-conditioned GR matching on real wells.

This is the first concrete test of the reformulated cost:

    C(i, j, k) = d[ GR_h(MD_i + u),
                    GR_type(TVT_j + v_k u) ]

where v_k is a candidate stratigraphic velocity dTVT/dMD.  The decoder keeps a
strong H0 corridor around the anchor TVT, so the GR evidence must justify
leaving the constant solution.

The implementation is intentionally conservative and parallelized by well.
It uses a deterministic velocity transition approximation for tractability:
given current (j, k), the previous j is the nearest index to TVT_j - v_k dMD.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_structural_kriging_oof import rmse
from run_tvt_hypothesis_bundle_real import Config as BundleConfig
from run_tvt_hypothesis_bundle_real import load_case, robust_z


@dataclass
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/scale_conditioned_tvt_viterbi_real"
    jobs: int = 8
    max_wells: int = 0
    md_stride: int = 12
    typewell_step_ft: float = 4.0
    velocities: str = "-0.04,-0.025,-0.015,-0.008,0.0,0.008,0.015,0.025,0.04"
    window_half_md_ft: float = 60.0
    window_points: int = 31
    emission_weight: float = 1.0
    corridor_base_ft: float = 8.0
    corridor_rate: float = 0.018
    corridor_weight: float = 0.08
    offset_sigma_ft: float = 10.0
    offset_weight: float = 0.0
    dynamic_weight: float = 0.12
    activation_weight: float = 0.0
    activation_step_ft: float = 0.5
    velocity_smooth_weight: float = 0.15
    zero_retract_weight: float = 0.02
    max_transition_jump_ft: float = 12.0
    evidence_margin: float = 0.05
    evidence_temperature: float = 0.03
    correction_retract_ft: float = 18.0
    max_blend_alpha: float = 0.35
    plot_examples: int = 16
    seed: int = 0


def parse_floats(text: str) -> np.ndarray:
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    if not vals:
        raise ValueError("empty velocity list")
    return np.asarray(vals, dtype=float)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = np.nan) -> np.ndarray:
    out = np.full_like(np.asarray(x_new, dtype=float), fill, dtype=float)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return out
    order = np.argsort(x[ok])
    xp = x[ok][order]
    fp = y[ok][order]
    xq = np.asarray(x_new, dtype=float)
    m = np.isfinite(xq)
    out[m] = np.interp(xq[m], xp, fp, left=fill, right=fill)
    return out


def normalize_rows(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    count = ok.sum(axis=1)
    filled = np.where(ok, x, 0.0)
    mean = np.divide(filled.sum(axis=1), np.maximum(count, 1), where=count > 0)
    centered = np.where(ok, x - mean[:, None], 0.0)
    var = np.divide((centered * centered).sum(axis=1), np.maximum(count, 1), where=count > 0)
    std = np.sqrt(np.maximum(var, 1e-12))
    return centered / std[:, None], count


def window_cost_for_state(
    md: np.ndarray,
    gr_h: np.ndarray,
    i: int,
    state_tvt_grid: np.ndarray,
    typewell_tvt_grid: np.ndarray,
    gr_type: np.ndarray,
    velocities: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    u = np.linspace(-cfg.window_half_md_ft, cfg.window_half_md_ft, int(cfg.window_points), dtype=float)
    h_win = finite_interp(md[i] + u, md, gr_h, fill=np.nan)[None, :]
    h_z, h_count = normalize_rows(h_win)
    if h_count[0] < max(8, cfg.window_points // 2):
        return np.full((len(velocities), len(state_tvt_grid)), 2.0, dtype=np.float32)
    costs = []
    for v in velocities:
        pos = state_tvt_grid[:, None] + float(v) * u[None, :]
        t_win = finite_interp(pos.reshape(-1), typewell_tvt_grid, gr_type, fill=np.nan).reshape(pos.shape)
        t_z, t_count = normalize_rows(t_win)
        valid = t_count >= max(8, cfg.window_points // 2)
        corr = np.mean(t_z * h_z, axis=1)
        cost = np.clip(1.0 - corr, 0.0, 2.0)
        cost[~valid] = 2.5
        costs.append(cost.astype(np.float32))
    return np.stack(costs, axis=0)


def decode_scale_conditioned(
    md: np.ndarray,
    gr_h: np.ndarray,
    tvt_grid: np.ndarray,
    gr_type: np.ndarray,
    anchor_idx: int,
    anchor_tvt: float,
    cfg: Config,
) -> tuple[np.ndarray, dict[str, np.ndarray | float]]:
    velocities = parse_floats(cfg.velocities)
    k_count = len(velocities)
    m = len(tvt_grid)
    suffix = np.arange(anchor_idx + 1, len(md), dtype=int)
    if len(suffix) == 0:
        return np.full(len(md), anchor_tvt, dtype=float), {}

    j0 = int(np.argmin(np.abs(tvt_grid - anchor_tvt)))
    state_tvt_grid = float(anchor_tvt) + (tvt_grid - tvt_grid[j0])
    prev = np.full((k_count, m), np.inf, dtype=float)
    prev[:, j0] = cfg.dynamic_weight * (np.abs(velocities) / max(np.max(np.abs(velocities)), 1e-6))
    back_j = np.full((len(suffix), k_count, m), -1, dtype=np.int32)
    back_k = np.full((len(suffix), k_count, m), -1, dtype=np.int16)
    chosen_emission = np.full((len(suffix), k_count, m), np.nan, dtype=np.float32)
    zero_k = int(np.argmin(np.abs(velocities)))
    h0_objective = 0.0

    v_scale = max(float(np.max(np.abs(velocities))), 1e-6)
    for t, i in enumerate(suffix):
        dmd = float(md[i] - md[i - 1])
        dist = max(float(md[i] - md[anchor_idx]), 0.0)
        corridor_sigma = max(float(cfg.corridor_base_ft) + float(cfg.corridor_rate) * dist, 1e-6)
        corridor = ((state_tvt_grid - float(anchor_tvt)) / corridor_sigma) ** 2
        emission = window_cost_for_state(md, gr_h, int(i), state_tvt_grid, tvt_grid, gr_type, velocities, cfg)
        chosen_emission[t] = emission
        h0_objective += float(cfg.emission_weight * emission[zero_k, j0])
        current = np.full_like(prev, np.inf)
        for kc, v in enumerate(velocities):
            expected_prev = state_tvt_grid - float(v) * dmd
            jp = np.searchsorted(state_tvt_grid, expected_prev)
            cand_prev_indices = np.vstack([np.clip(jp - 1, 0, m - 1), np.clip(jp, 0, m - 1)])
            best_for_k = np.full(m, np.inf, dtype=float)
            best_j_for_k = np.full(m, -1, dtype=np.int32)
            best_prev_k_for_k = np.full(m, -1, dtype=np.int16)
            for candidate_j in cand_prev_indices:
                transition_error = np.abs(state_tvt_grid - state_tvt_grid[candidate_j] - float(v) * dmd)
                transition_penalty = (transition_error / max(float(cfg.max_transition_jump_ft), 1e-6)) ** 2
                actual_step = np.abs(state_tvt_grid - state_tvt_grid[candidate_j])
                activation_penalty = float(cfg.activation_weight) * (actual_step > float(cfg.activation_step_ft))
                for kp, vp in enumerate(velocities):
                    vel_penalty = cfg.velocity_smooth_weight * ((float(v) - float(vp)) / v_scale) ** 2
                    val = prev[kp, candidate_j] + transition_penalty + activation_penalty + vel_penalty
                    better = val < best_for_k
                    best_for_k[better] = val[better]
                    best_j_for_k[better] = candidate_j[better]
                    best_prev_k_for_k[better] = kp
            dynamic_penalty = cfg.dynamic_weight * (abs(float(v)) / v_scale)
            zero_retract = cfg.zero_retract_weight * (abs(float(v)) / v_scale) * (dist / 1000.0)
            offset_penalty = cfg.offset_weight * ((state_tvt_grid - float(anchor_tvt)) / max(float(cfg.offset_sigma_ft), 1e-6)) ** 2
            current[kc] = (
                best_for_k
                + cfg.emission_weight * emission[kc]
                + cfg.corridor_weight * corridor
                + offset_penalty
                + dynamic_penalty
                + zero_retract
            )
            back_j[t, kc] = best_j_for_k
            back_k[t, kc] = best_prev_k_for_k
        prev = current

    flat = int(np.argmin(prev))
    k_idx, j_idx = np.unravel_index(flat, prev.shape)
    path_j = np.full(len(md), j0, dtype=np.int32)
    path_k = np.full(len(md), -1, dtype=np.int16)
    for t in range(len(suffix) - 1, -1, -1):
        i = int(suffix[t])
        path_j[i] = j_idx
        path_k[i] = k_idx
        pj = int(back_j[t, k_idx, j_idx])
        pk = int(back_k[t, k_idx, j_idx])
        if pj < 0 or pk < 0:
            break
        j_idx, k_idx = pj, pk
    path_j[: anchor_idx + 1] = j0
    tvt = state_tvt_grid[path_j]
    return tvt, {
        "path_j": path_j,
        "path_k": path_k,
        "objective": float(np.nanmin(prev)),
        "h0_objective": float(h0_objective),
        "evidence_gain": float(h0_objective - np.nanmin(prev)),
        "n_decoded": int(len(suffix)),
        "velocities": velocities,
    }


def conservative_alpha(evidence_gain_per_step: float, correction_rms: float, cfg: Config) -> float:
    if not np.isfinite(evidence_gain_per_step) or not np.isfinite(correction_rms):
        return 0.0
    temp = max(float(cfg.evidence_temperature), 1e-6)
    z = np.clip((float(evidence_gain_per_step) - float(cfg.evidence_margin)) / temp, -60.0, 60.0)
    evidence_alpha = 1.0 / (1.0 + np.exp(-z))
    retract_scale = max(float(cfg.correction_retract_ft), 1e-6)
    correction_alpha = 1.0 / (1.0 + (float(correction_rms) / retract_scale) ** 2)
    return float(np.clip(evidence_alpha * correction_alpha, 0.0, float(cfg.max_blend_alpha)))


def sign_accuracy_3class(md: np.ndarray, pred: np.ndarray, true: np.ndarray, mask: np.ndarray, eps: float = 0.005) -> float:
    v_true = np.gradient(true, md)
    v_pred = np.gradient(pred, md)
    m = np.asarray(mask, dtype=bool) & np.isfinite(v_true) & np.isfinite(v_pred)
    if m.sum() == 0:
        return float("nan")
    def cls(v: np.ndarray) -> np.ndarray:
        return np.where(v > eps, 1, np.where(v < -eps, -1, 0))
    return float(np.mean(cls(v_true[m]) == cls(v_pred[m])))


def process_file(path: str, cfg_dict: dict) -> tuple[str, dict | None, dict | None, str | None]:
    cfg = Config(**cfg_dict)
    well_name = Path(path).stem
    try:
        bundle_cfg = BundleConfig(
            data_dir=cfg.data_dir,
            md_stride=cfg.md_stride,
            typewell_step_ft=cfg.typewell_step_ft,
        )
        well, typewell = load_case(Path(path), bundle_cfg)
        hidden = ~well.observed_mask
        anchor = well.anchor_index
        h0 = np.full_like(well.tvt_true, well.tvt_input[anchor], dtype=float)
        pred, diag = decode_scale_conditioned(
            well.md,
            well.gr,
            typewell.tvt,
            typewell.gr,
            anchor,
            float(well.tvt_input[anchor]),
            cfg,
        )
        pred[well.observed_mask] = well.tvt_input[well.observed_mask]
        correction = pred - h0
        hidden_correction = correction[hidden]
        correction_rms = rmse(hidden_correction)
        evidence_gain = float(diag.get("evidence_gain", np.nan))
        n_decoded = max(int(diag.get("n_decoded", int(hidden.sum()))), 1)
        evidence_gain_per_step = evidence_gain / n_decoded
        alpha = conservative_alpha(evidence_gain_per_step, correction_rms, cfg)
        blend = h0 + alpha * correction
        blend[well.observed_mask] = well.tvt_input[well.observed_mask]
        pred_velocity = np.gradient(pred, well.md)
        blend_velocity = np.gradient(blend, well.md)
        hidden_velocity = pred_velocity[hidden]
        hidden_blend_velocity = blend_velocity[hidden]
        hidden_path_k = np.asarray(diag.get("path_k", np.full(len(well.md), -1)), dtype=int)[hidden]
        velocity_grid = np.asarray(diag.get("velocities", []), dtype=float)
        if len(velocity_grid) and len(hidden_path_k):
            valid_k = (hidden_path_k >= 0) & (hidden_path_k < len(velocity_grid))
            active_velocity_frac = float(np.nanmean(np.abs(velocity_grid[hidden_path_k[valid_k]]) > 1e-9)) if valid_k.any() else 0.0
        else:
            active_velocity_frac = 0.0
        row = {
            "well": well.name,
            "n_samples": int(len(well.md)),
            "n_typewell": int(len(typewell.tvt)),
            "anchor_md": float(well.md[anchor]),
            "rmse_h0": rmse(h0[hidden] - well.tvt_true[hidden]),
            "rmse_scale_viterbi": rmse(pred[hidden] - well.tvt_true[hidden]),
            "rmse_scale_blend": rmse(blend[hidden] - well.tvt_true[hidden]),
            "endpoint_h0": float(abs(h0[-1] - well.tvt_true[-1])),
            "endpoint_scale_viterbi": float(abs(pred[-1] - well.tvt_true[-1])),
            "endpoint_scale_blend": float(abs(blend[-1] - well.tvt_true[-1])),
            "sign3_h0": sign_accuracy_3class(well.md, h0, well.tvt_true, hidden),
            "sign3_scale_viterbi": sign_accuracy_3class(well.md, pred, well.tvt_true, hidden),
            "sign3_scale_blend": sign_accuracy_3class(well.md, blend, well.tvt_true, hidden),
            "objective": float(diag.get("objective", np.nan)),
            "objective_per_hidden": float(diag.get("objective", np.nan)) / max(int(hidden.sum()), 1),
            "h0_objective": float(diag.get("h0_objective", np.nan)),
            "evidence_gain": evidence_gain,
            "evidence_gain_per_step": evidence_gain_per_step,
            "blend_alpha": alpha,
            "correction_rms": correction_rms,
            "correction_mean_abs": float(np.nanmean(np.abs(hidden_correction))),
            "correction_endpoint_abs": float(abs(correction[-1])),
            "correction_range": float(np.nanmax(hidden_correction) - np.nanmin(hidden_correction)) if hidden.sum() else 0.0,
            "pred_velocity_rms": rmse(hidden_velocity),
            "pred_velocity_mean_abs": float(np.nanmean(np.abs(hidden_velocity))),
            "blend_velocity_rms": rmse(hidden_blend_velocity),
            "blend_velocity_mean_abs": float(np.nanmean(np.abs(hidden_blend_velocity))),
            "active_velocity_frac": active_velocity_frac,
        }
        case = {
            "well": well.name,
            "md": well.md.astype(np.float32),
            "true": well.tvt_true.astype(np.float32),
            "input": well.tvt_input.astype(np.float32),
            "observed": well.observed_mask,
            "h0": h0.astype(np.float32),
            "pred": pred.astype(np.float32),
            "blend": blend.astype(np.float32),
            "gr": well.gr.astype(np.float32),
            **row,
        }
        return well.name, row, case, None
    except Exception:
        return well_name, None, None, traceback.format_exc()


def plot_case(case: dict, out_path: Path) -> None:
    md = case["md"]
    obs = case["observed"]
    fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True, constrained_layout=True)
    axes[0].plot(md, case["true"], color="black", lw=1.4, label="TVT true")
    axes[0].plot(md[obs], case["input"][obs], color="tab:green", lw=1.0, label="TVT input")
    axes[0].plot(md, case["h0"], color="0.55", lw=0.9, label="H0")
    axes[0].plot(md, case["pred"], color="tab:red", lw=1.0, label="scale-conditioned")
    axes[0].plot(md, case["blend"], color="tab:orange", lw=1.0, label="scale blend")
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best", fontsize=8)
    axes[1].plot(md, case["pred"] - case["true"], color="tab:red", lw=0.9, label="scale-conditioned error")
    axes[1].plot(md, case["blend"] - case["true"], color="tab:orange", lw=0.9, label="scale blend error")
    axes[1].plot(md, case["h0"] - case["true"], color="0.55", lw=0.8, label="H0 error")
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_ylabel("TVT error")
    axes[1].legend(loc="best", fontsize=8)
    axes[2].plot(md, case["gr"], color="0.25", lw=0.7, label="GR_h")
    axes[2].fill_between(md, np.nanmin(case["gr"]), np.nanmax(case["gr"]), where=obs, color="tab:green", alpha=0.08)
    axes[2].set_ylabel("GR")
    axes[2].set_xlabel("MD")
    axes[2].legend(loc="best", fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(
        f"{case['well']} | H0={case['rmse_h0']:.2f} viterbi={case['rmse_scale_viterbi']:.2f} "
        f"blend={case['rmse_scale_blend']:.2f} alpha={case['blend_alpha']:.2f}"
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def summarize(df: pd.DataFrame, errors: dict[str, str], cfg: Config, out_dir: Path) -> None:
    df.to_csv(out_dir / "well_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    lines = [f"# Scale-Conditioned TVT Viterbi Real - {len(df)} wells", ""]
    if not df.empty:
        lines += [
            "```",
            f"{'metric':28}{'median':>12}{'mean':>12}{'p95':>12}{'max':>12}",
            f"{'rmse_h0':28}{df['rmse_h0'].median():>12.2f}{df['rmse_h0'].mean():>12.2f}{df['rmse_h0'].quantile(0.95):>12.2f}{df['rmse_h0'].max():>12.2f}",
            f"{'rmse_scale_viterbi':28}{df['rmse_scale_viterbi'].median():>12.2f}{df['rmse_scale_viterbi'].mean():>12.2f}{df['rmse_scale_viterbi'].quantile(0.95):>12.2f}{df['rmse_scale_viterbi'].max():>12.2f}",
            f"{'rmse_scale_blend':28}{df['rmse_scale_blend'].median():>12.2f}{df['rmse_scale_blend'].mean():>12.2f}{df['rmse_scale_blend'].quantile(0.95):>12.2f}{df['rmse_scale_blend'].max():>12.2f}",
            f"{'endpoint_h0':28}{df['endpoint_h0'].median():>12.2f}{df['endpoint_h0'].mean():>12.2f}{df['endpoint_h0'].quantile(0.95):>12.2f}{df['endpoint_h0'].max():>12.2f}",
            f"{'endpoint_scale_viterbi':28}{df['endpoint_scale_viterbi'].median():>12.2f}{df['endpoint_scale_viterbi'].mean():>12.2f}{df['endpoint_scale_viterbi'].quantile(0.95):>12.2f}{df['endpoint_scale_viterbi'].max():>12.2f}",
            f"{'endpoint_scale_blend':28}{df['endpoint_scale_blend'].median():>12.2f}{df['endpoint_scale_blend'].mean():>12.2f}{df['endpoint_scale_blend'].quantile(0.95):>12.2f}{df['endpoint_scale_blend'].max():>12.2f}",
            "```",
            "",
            f"scale<H0: {int((df['rmse_scale_viterbi'] < df['rmse_h0']).sum())}/{len(df)}",
            f"blend<H0: {int((df['rmse_scale_blend'] < df['rmse_h0']).sum())}/{len(df)}",
            f"median sign3 H0: {df['sign3_h0'].median():.3f}",
            f"median sign3 scale: {df['sign3_scale_viterbi'].median():.3f}",
            f"median sign3 blend: {df['sign3_scale_blend'].median():.3f}",
            f"median blend alpha: {df['blend_alpha'].median():.3f}",
            f"median evidence gain/step: {df['evidence_gain_per_step'].median():.3f}",
        ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"config": asdict(cfg), "n_wells": len(df)}, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(str(p) for p in Path(cfg.data_dir).glob("*.npz"))
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]
    rows = []
    cases = []
    errors: dict[str, str] = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_file, p, cfg_dict): p for p in paths}
        for i, fut in enumerate(as_completed(futs), 1):
            well, row, case, err = fut.result()
            if err:
                errors[well] = err
            else:
                if row is not None:
                    rows.append(row)
                if case is not None:
                    cases.append(case)
            if i % 50 == 0:
                print(f"[scale-viterbi] {i}/{len(paths)} rows={len(rows)} errors={len(errors)}", flush=True)
    df = pd.DataFrame(rows)
    summarize(df, errors, cfg, out_dir)
    if cfg.plot_examples > 0 and cases:
        plot_dir = out_dir / "examples"
        plot_dir.mkdir(parents=True, exist_ok=True)
        picks = sorted(cases, key=lambda c: c["rmse_h0"] - c["rmse_scale_viterbi"], reverse=True)[: cfg.plot_examples // 2]
        picks += sorted(cases, key=lambda c: c["rmse_h0"] - c["rmse_scale_viterbi"])[: max(1, cfg.plot_examples - len(picks))]
        seen = set()
        for case in picks:
            if case["well"] in seen:
                continue
            seen.add(case["well"])
            plot_case(case, plot_dir / f"{case['well']}_scale_conditioned_viterbi.png")
    print(f"[scale-viterbi] wrote {out_dir}", flush=True)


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
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
