#!/usr/bin/env python3
"""Fast exploration of iterative Typewell landmark matching.

This is not a production decoder.  It tests one idea:

1. Start from a structural kriging TVT trajectory.
2. Around that trajectory, search small TVT shifts whose Typewell GR window
   best matches the horizontal GR window.
3. Keep only non-ambiguous high-correlation landmarks.
4. Interpolate a smooth correction through the landmarks.
5. Repeat a few times and measure hidden TVT RMSE after each iteration.

The point is to verify whether "obvious" GR landmarks can progressively
improve the trajectory without using hidden TVT labels during selection.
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

from audit_kriging_gr_similarity_correction import AuditConfig, build_kriging_trajectory, finite_interp
from run_structural_kriging_oof import rmse


@dataclass
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/iterative_typewell_landmarks"
    max_wells: int = 0
    stride: int = 8
    iterations: int = 3
    shift_max_ft: float = 80.0
    shift_step_ft: float = 4.0
    md_window_ft: float = 80.0
    tvt_window_ft: float = 40.0
    window_points: int = 41
    min_corr: float = 0.45
    min_margin: float = 0.08
    max_landmarks_per_well: int = 96
    drift_kind: str = "blend_hold_taildip_clip"
    coord_mode: str = "mdxyz"
    range_md: float = 800.0
    range_z: float = 120.0
    range_xy: float = 1500.0
    plot_examples: int = 16
    seed: int = 0


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.nanstd(x))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return (x - med) / scale


def corr_score(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < max(8, len(a) // 2):
        return float("-inf")
    az = robust_z(a[ok])
    bz = robust_z(b[ok])
    den = float(np.sqrt(np.sum(az * az) * np.sum(bz * bz)))
    if den <= 1e-12:
        return float("-inf")
    return float(np.sum(az * bz) / den)


def horizontal_window(md: np.ndarray, gr: np.ndarray, center_md: float, half_ft: float, n: int) -> np.ndarray:
    axis = np.linspace(center_md - half_ft, center_md + half_ft, n)
    return finite_interp(axis, md, gr, fill=np.nan)


def typewell_window(tvt_axis: np.ndarray, gr: np.ndarray, center_tvt: float, half_ft: float, n: int) -> np.ndarray:
    axis = np.linspace(center_tvt - half_ft, center_tvt + half_ft, n)
    return finite_interp(axis, tvt_axis, gr, fill=np.nan)


def select_landmarks(base: dict, current_tvt: np.ndarray, cfg: Config) -> pd.DataFrame:
    md = base["md"][base["eval_idx"]]
    h_gr_full = base["h_gr"]
    shifts = np.arange(-cfg.shift_max_ft, cfg.shift_max_ft + 0.5 * cfg.shift_step_ft, cfg.shift_step_ft)
    rows = []
    for local_i in range(0, len(md), max(1, int(cfg.stride))):
        center_md = float(md[local_i])
        h_win = horizontal_window(base["md"], h_gr_full, center_md, cfg.md_window_ft, cfg.window_points)
        scores = []
        for shift in shifts:
            candidate_tvt = float(current_tvt[local_i] + shift)
            t_win = typewell_window(base["t_tvt"], base["t_gr"], candidate_tvt, cfg.tvt_window_ft, cfg.window_points)
            scores.append(corr_score(h_win, t_win))
        score_arr = np.asarray(scores, dtype=float)
        if not np.any(np.isfinite(score_arr)):
            continue
        order = np.argsort(score_arr)[::-1]
        best = int(order[0])
        second = int(order[1]) if len(order) > 1 else best
        best_corr = float(score_arr[best])
        margin = float(best_corr - score_arr[second]) if second != best else float("inf")
        if best_corr >= cfg.min_corr and margin >= cfg.min_margin:
            rows.append(
                {
                    "local_i": local_i,
                    "md": center_md,
                    "prior_tvt": float(current_tvt[local_i]),
                    "match_tvt": float(current_tvt[local_i] + shifts[best]),
                    "shift": float(shifts[best]),
                    "corr": best_corr,
                    "margin": margin,
                    "quality": best_corr + margin,
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values("quality", ascending=False).head(max(1, int(cfg.max_landmarks_per_well)))
    return df.sort_values("md").reset_index(drop=True)


def interpolate_correction(eval_md: np.ndarray, anchor_md: float, landmarks: pd.DataFrame) -> np.ndarray:
    if landmarks.empty:
        return np.zeros_like(eval_md, dtype=float)
    x = np.concatenate([[float(anchor_md)], landmarks["md"].to_numpy(float)])
    y = np.concatenate([[0.0], landmarks["shift"].to_numpy(float)])
    order = np.argsort(x)
    return np.interp(eval_md, x[order], y[order], left=0.0, right=y[order][-1])


def process(path: Path, cfg: Config) -> tuple[dict | None, dict | None]:
    with np.load(path) as zf:
        base_cfg = AuditConfig(
            data_dir=cfg.data_dir,
            stride=1,
            drift_kind=cfg.drift_kind,
            coord_mode=cfg.coord_mode,
            range_md=cfg.range_md,
            range_z=cfg.range_z,
            range_xy=cfg.range_xy,
        )
        base = build_kriging_trajectory(zf, base_cfg)
        if base is None:
            return None, None
        well = str(zf["well_id"]) if "well_id" in zf.files else path.stem
        eval_md = base["md"][base["eval_idx"]]
        true = base["tvt"][base["eval_idx"]]
        krig = np.asarray(base["tvt_krig"], dtype=float)
        current = krig.copy()
        rows = [
            {
                "well": well,
                "iteration": 0,
                "n_landmarks": 0,
                "rmse": rmse(current - true),
                "rmse_hold": rmse(base["tvt_hold"] - true),
                "mean_abs_shift": 0.0,
            }
        ]
        last_landmarks = pd.DataFrame()
        for it in range(1, int(cfg.iterations) + 1):
            landmarks = select_landmarks(base, current, cfg)
            corr = interpolate_correction(eval_md, base["anchor_md"], landmarks)
            current = current + corr
            last_landmarks = landmarks
            rows.append(
                {
                    "well": well,
                    "iteration": it,
                    "n_landmarks": int(len(landmarks)),
                    "rmse": rmse(current - true),
                    "rmse_hold": rmse(base["tvt_hold"] - true),
                    "mean_abs_shift": float(np.nanmean(np.abs(landmarks["shift"]))) if len(landmarks) else 0.0,
                }
            )
        case = {
            "well": well,
            "md": eval_md.astype(np.float32),
            "true": true.astype(np.float32),
            "hold": base["tvt_hold"].astype(np.float32),
            "krig": krig.astype(np.float32),
            "final": current.astype(np.float32),
            "h_gr": base["h_gr"][base["eval_idx"]].astype(np.float32),
            "gr_krig": finite_interp(krig, base["t_tvt"], base["t_gr"], fill=np.nan).astype(np.float32),
            "gr_final": finite_interp(current, base["t_tvt"], base["t_gr"], fill=np.nan).astype(np.float32),
            "landmarks_md": last_landmarks["md"].to_numpy(np.float32) if len(last_landmarks) else np.asarray([], dtype=np.float32),
            "landmarks_tvt": last_landmarks["match_tvt"].to_numpy(np.float32) if len(last_landmarks) else np.asarray([], dtype=np.float32),
            "rmse_krig": rows[0]["rmse"],
            "rmse_final": rows[-1]["rmse"],
            "n_landmarks": rows[-1]["n_landmarks"],
        }
        return {"rows": rows}, case


def plot_case(case: dict, out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=True, constrained_layout=True)
    md = case["md"]
    axes[0].plot(md, case["true"], color="black", lw=1.4, label="true TVT")
    axes[0].plot(md, case["hold"], color="0.55", lw=0.9, label="hold")
    axes[0].plot(md, case["krig"], color="tab:orange", lw=1.0, label="krig")
    axes[0].plot(md, case["final"], color="tab:red", lw=1.1, label="iterative landmarks")
    if len(case["landmarks_md"]):
        axes[0].scatter(case["landmarks_md"], case["landmarks_tvt"], s=12, color="tab:purple", label="selected landmarks")
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best", fontsize=8)
    axes[1].plot(md, robust_z(case["h_gr"]), color="black", lw=0.8, label="GR_h z")
    axes[1].plot(md, robust_z(case["gr_krig"]), color="tab:orange", lw=0.8, label="GR krig z")
    axes[1].plot(md, robust_z(case["gr_final"]), color="tab:red", lw=0.8, label="GR final z")
    axes[1].set_ylabel("GR robust z")
    axes[1].legend(loc="best", fontsize=8)
    axes[2].plot(md, case["krig"] - case["true"], color="tab:orange", lw=0.9, label="krig error")
    axes[2].plot(md, case["final"] - case["true"], color="tab:red", lw=0.9, label="final error")
    axes[2].axhline(0.0, color="black", lw=0.8)
    axes[2].set_xlabel("MD")
    axes[2].set_ylabel("TVT error")
    axes[2].legend(loc="best", fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(
        f"{case['well']} | krig={case['rmse_krig']:.2f} final={case['rmse_final']:.2f} "
        f"landmarks={case['n_landmarks']}"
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
        result, case = process(path, cfg)
        if result is not None:
            rows.extend(result["rows"])
        if case is not None:
            cases.append(case)
        if i % 100 == 0:
            print(f"[iter-landmarks] {i}/{len(paths)} cases={len(cases)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)
    lines = [f"# Iterative Typewell Landmarks - {df['well'].nunique()} wells", ""]
    if not df.empty:
        lines += ["```", f"{'iteration':>10}{'median_rmse':>14}{'mean_rmse':>12}{'median_n_lm':>14}{'beats_krig':>12}"]
        base = df[df["iteration"].eq(0)][["well", "rmse"]].rename(columns={"rmse": "base_rmse"})
        for it, g in df.groupby("iteration"):
            merged = g.merge(base, on="well", how="left")
            lines.append(
                f"{int(it):>10}{g['rmse'].median():>14.2f}{g['rmse'].mean():>12.2f}"
                f"{g['n_landmarks'].median():>14.0f}{int((merged['rmse'] < merged['base_rmse']).sum()):>12}"
            )
        lines += ["```", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps({"config": asdict(cfg), "n_wells": len(cases)}, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)
    if cfg.plot_examples > 0 and cases:
        plot_dir = out_dir / "examples"
        plot_dir.mkdir(parents=True, exist_ok=True)
        picks = sorted(cases, key=lambda c: c["rmse_krig"] - c["rmse_final"], reverse=True)[: cfg.plot_examples // 2]
        picks += sorted(cases, key=lambda c: c["rmse_krig"] - c["rmse_final"])[: max(1, cfg.plot_examples - len(picks))]
        seen = set()
        for case in picks:
            if case["well"] in seen:
                continue
            seen.add(case["well"])
            plot_case(case, plot_dir / f"{case['well']}_iterative_landmarks.png")
    print(f"[iter-landmarks] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
