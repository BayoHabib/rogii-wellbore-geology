#!/usr/bin/env python3
"""Audit whether the Typewell GR contains the horizontal GR information.

For each real well NPZ, this script reads the Typewell along the true hidden
TVT trajectory:

    GR_oracle(MD) = GR_typewell(TVT_true(MD))

and compares it to the measured horizontal GR.  TVT_true is used only to build
the oracle read; the goal is to measure whether the information exists in the
Typewell before training another matcher.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]


@dataclass
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/typewell_gr_oracle_real"
    max_wells: int = 0
    smooth_win: int = 9
    shift_max_ft: float = 60.0
    shift_step_ft: float = 2.0
    plot_examples: int = 18
    seed: int = 0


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


def rmse(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(x * x)))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 4:
        return float("nan")
    az = a[ok] - float(np.mean(a[ok]))
    bz = b[ok] - float(np.mean(b[ok]))
    den = float(np.sqrt(np.sum(az * az) * np.sum(bz * bz)))
    if den <= 1e-12:
        return float("nan")
    return float(np.sum(az * bz) / den)


def segment_metrics(h_gr: np.ndarray, t_gr: np.ndarray, mask: np.ndarray, smooth_win: int) -> dict[str, float]:
    ok = np.asarray(mask, dtype=bool) & np.isfinite(h_gr) & np.isfinite(t_gr)
    if ok.sum() < 8:
        return {
            "n": int(ok.sum()),
            "raw_rmse": float("nan"),
            "z_rmse": float("nan"),
            "corr": float("nan"),
            "smooth_z_rmse": float("nan"),
            "smooth_corr": float("nan"),
            "dgr_z_rmse": float("nan"),
            "dgr_corr": float("nan"),
        }
    h = np.asarray(h_gr[ok], dtype=float)
    t = np.asarray(t_gr[ok], dtype=float)
    hz = robust_z(h)
    tz = robust_z(t)
    hs = robust_z(smooth1d(h, smooth_win))
    ts = robust_z(smooth1d(t, smooth_win))
    dh = robust_z(np.gradient(hs))
    dt = robust_z(np.gradient(ts))
    return {
        "n": int(ok.sum()),
        "raw_rmse": rmse(h - t),
        "z_rmse": rmse(hz - tz),
        "corr": corr(h, t),
        "smooth_z_rmse": rmse(hs - ts),
        "smooth_corr": corr(hs, ts),
        "dgr_z_rmse": rmse(dh - dt),
        "dgr_corr": corr(dh, dt),
    }


def gr_shape_loss(h_gr: np.ndarray, t_gr: np.ndarray, mask: np.ndarray, smooth_win: int) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(h_gr) & np.isfinite(t_gr)
    if m.sum() < 40:
        return float("inf")
    h = robust_z(smooth1d(h_gr[m], smooth_win))
    t = robust_z(smooth1d(t_gr[m], smooth_win))
    return float(np.mean((h - t) ** 2))


def classify_regime(tvt: np.ndarray, anchor_tvt: float, mask: np.ndarray) -> str:
    m = np.asarray(mask, dtype=bool) & np.isfinite(tvt)
    if m.sum() < 10:
        return "unknown"
    delta = np.asarray(tvt[m], dtype=float) - float(anchor_tvt)
    hold = rmse(delta)
    net = float(delta[-1] - delta[0])
    osc = float(np.percentile(delta, 90) - np.percentile(delta, 10))
    if hold <= 5.0:
        return "anchor_safe"
    if osc >= 25.0 and abs(net) < 0.75 * osc:
        return "strong_oscillation"
    if net > 8.0:
        return "drift_up"
    if net < -8.0:
        return "drift_down"
    return "mixed"


def process(path: Path, cfg: Config) -> tuple[dict | None, dict | None]:
    with np.load(path) as zf:
        well = str(zf["well_id"]) if "well_id" in zf.files else path.stem
        md = np.asarray(zf["h_MD"], dtype=float)
        h_gr = np.asarray(zf["h_GR"], dtype=float)
        tvt = np.asarray(zf["h_TVT"], dtype=float)
        tvt_input = np.asarray(zf["h_TVT_input"], dtype=float)
        visible = np.asarray(zf["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
        hidden = np.asarray(zf["h_eval_mask"], dtype=bool) & np.isfinite(tvt)
        if visible.sum() < 20 or hidden.sum() < 50:
            return None, None
        anchor_idx = int(np.flatnonzero(visible)[-1])
        anchor_md = float(md[anchor_idx])
        anchor_tvt = float(tvt_input[anchor_idx])
        dist = md - anchor_md
        t_tvt = np.asarray(zf["t_TVT"], dtype=float)
        t_gr = np.asarray(zf["t_GR"], dtype=float)
        gr_oracle = finite_interp(tvt, t_tvt, t_gr, fill=np.nan)

        shifts = np.arange(-cfg.shift_max_ft, cfg.shift_max_ft + 0.5 * cfg.shift_step_ft, cfg.shift_step_ft)
        best_loss = gr_shape_loss(h_gr, gr_oracle, hidden, cfg.smooth_win)
        best_shift = 0.0
        best_gr = gr_oracle
        for shift in shifts:
            shifted = finite_interp(tvt + shift, t_tvt, t_gr, fill=np.nan)
            loss = gr_shape_loss(h_gr, shifted, hidden, cfg.smooth_win)
            if loss < best_loss:
                best_loss = loss
                best_shift = float(shift)
                best_gr = shifted

        rows = []
        for split, mask in [("visible", visible), ("hidden", hidden), ("all", visible | hidden)]:
            met = segment_metrics(h_gr, gr_oracle, mask, cfg.smooth_win)
            shift_met = segment_metrics(h_gr, best_gr, mask, cfg.smooth_win)
            rows.append(
                {
                    "well": well,
                    "split": split,
                    "regime": classify_regime(tvt, anchor_tvt, hidden),
                    "anchor_md": anchor_md,
                    "anchor_tvt": anchor_tvt,
                    "best_shift_ft": best_shift,
                    "best_shift_loss": best_loss,
                    **{f"oracle_{k}": v for k, v in met.items()},
                    **{f"shifted_{k}": v for k, v in shift_met.items()},
                }
            )
        for lo, hi in DIST_EDGES:
            mask = hidden & (dist >= lo) & (dist < hi)
            met = segment_metrics(h_gr, gr_oracle, mask, cfg.smooth_win)
            rows.append(
                {
                    "well": well,
                    "split": f"hidden_dist_{lo:g}_{hi:g}",
                    "regime": classify_regime(tvt, anchor_tvt, hidden),
                    "anchor_md": anchor_md,
                    "anchor_tvt": anchor_tvt,
                    "best_shift_ft": best_shift,
                    "best_shift_loss": best_loss,
                    **{f"oracle_{k}": v for k, v in met.items()},
                }
            )

        case = {
            "well": well,
            "md": md.astype(np.float32),
            "visible": visible,
            "hidden": hidden,
            "tvt": tvt.astype(np.float32),
            "tvt_input": tvt_input.astype(np.float32),
            "h_gr": h_gr.astype(np.float32),
            "gr_oracle": gr_oracle.astype(np.float32),
            "gr_shifted": best_gr.astype(np.float32),
            "best_shift_ft": best_shift,
            "regime": classify_regime(tvt, anchor_tvt, hidden),
            "hidden_corr": rows[1]["oracle_smooth_corr"],
            "hidden_z_rmse": rows[1]["oracle_smooth_z_rmse"],
        }
        return {"rows": rows}, case


def plot_case(case: dict, out_path: Path) -> None:
    md = case["md"]
    visible = case["visible"]
    hidden = case["hidden"]
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True, constrained_layout=True)
    axes[0].plot(md, case["h_gr"], color="black", lw=0.8, label="GR_h")
    axes[0].plot(md, case["gr_oracle"], color="tab:blue", lw=0.8, label="GR_typewell(TVT_true)")
    axes[0].plot(md, case["gr_shifted"], color="tab:orange", lw=0.8, alpha=0.85, label=f"best shifted ({case['best_shift_ft']:.1f} ft)")
    axes[0].set_ylabel("GR raw")
    axes[0].legend(loc="best", fontsize=8)
    axes[1].plot(md, robust_z(case["h_gr"]), color="black", lw=0.8, label="GR_h z")
    axes[1].plot(md, robust_z(case["gr_oracle"]), color="tab:blue", lw=0.8, label="oracle z")
    axes[1].plot(md, robust_z(case["gr_shifted"]), color="tab:orange", lw=0.8, label="shifted z")
    axes[1].set_ylabel("robust z")
    axes[1].legend(loc="best", fontsize=8)
    axes[2].plot(md, case["tvt"], color="black", lw=1.1, label="TVT true")
    axes[2].plot(md[visible], case["tvt_input"][visible], color="tab:green", lw=1.0, label="TVT input")
    axes[2].set_ylabel("TVT")
    axes[2].legend(loc="best", fontsize=8)
    err = robust_z(case["h_gr"]) - robust_z(case["gr_oracle"])
    axes[3].plot(md, err, color="tab:red", lw=0.7, label="z(GR_h)-z(GR_oracle)")
    axes[3].fill_between(md, -0.2, 0.2, where=visible, color="tab:green", alpha=0.10, label="visible")
    axes[3].fill_between(md, -0.2, 0.2, where=hidden, color="tab:purple", alpha=0.10, label="hidden")
    axes[3].axhline(0.0, color="black", lw=0.8)
    axes[3].set_xlabel("MD")
    axes[3].set_ylabel("z error")
    axes[3].legend(loc="best", fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(
        f"{case['well']} | {case['regime']} | hidden smooth corr={case['hidden_corr']:.3f} "
        f"zRMSE={case['hidden_z_rmse']:.2f}"
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_report(df: pd.DataFrame, cfg: Config, out_dir: Path) -> None:
    lines = [f"# Typewell GR Oracle Audit - {df['well'].nunique()} wells", ""]
    for split in ["visible", "hidden", "all"]:
        sub = df[df["split"].eq(split)].copy()
        if sub.empty:
            continue
        lines += [
            f"## {split}",
            "",
            "```",
            f"{'metric':24}{'median':>12}{'mean':>12}",
            f"{'oracle_smooth_corr':24}{sub['oracle_smooth_corr'].median():>12.3f}{sub['oracle_smooth_corr'].mean():>12.3f}",
            f"{'oracle_smooth_z_rmse':24}{sub['oracle_smooth_z_rmse'].median():>12.3f}{sub['oracle_smooth_z_rmse'].mean():>12.3f}",
            f"{'oracle_dgr_corr':24}{sub['oracle_dgr_corr'].median():>12.3f}{sub['oracle_dgr_corr'].mean():>12.3f}",
            f"{'oracle_dgr_z_rmse':24}{sub['oracle_dgr_z_rmse'].median():>12.3f}{sub['oracle_dgr_z_rmse'].mean():>12.3f}",
            f"{'best_shift_ft':24}{sub['best_shift_ft'].median():>12.2f}{sub['best_shift_ft'].mean():>12.2f}",
            f"{'shifted_smooth_z_rmse':24}{sub['shifted_smooth_z_rmse'].median():>12.3f}{sub['shifted_smooth_z_rmse'].mean():>12.3f}",
            "```",
            "",
        ]
    hidden = df[df["split"].eq("hidden")].copy()
    if not hidden.empty:
        lines += ["## Hidden By Regime", "", "```", f"{'regime':22}{'n':>8}{'corr_med':>12}{'zrmse_med':>12}{'shift_med':>12}"]
        for reg, g in hidden.groupby("regime"):
            lines.append(
                f"{reg:22}{len(g):>8}{g['oracle_smooth_corr'].median():>12.3f}"
                f"{g['oracle_smooth_z_rmse'].median():>12.3f}{g['best_shift_ft'].median():>12.2f}"
            )
        lines += ["```", ""]
    dist = df[df["split"].str.startswith("hidden_dist_")].copy()
    if not dist.empty:
        lines += ["## Hidden By Distance", "", "```", f"{'bin':24}{'n_pts_med':>12}{'corr_med':>12}{'zrmse_med':>12}"]
        for split, g in dist.groupby("split", sort=False):
            lines.append(
                f"{split.replace('hidden_dist_', ''):24}{g['oracle_n'].median():>12.0f}"
                f"{g['oracle_smooth_corr'].median():>12.3f}{g['oracle_smooth_z_rmse'].median():>12.3f}"
            )
        lines += ["```", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {
        **asdict(cfg),
        "n_wells": int(df["well"].nunique()),
    }
    if not hidden.empty:
        summary["hidden_median_smooth_corr"] = float(hidden["oracle_smooth_corr"].median())
        summary["hidden_median_smooth_z_rmse"] = float(hidden["oracle_smooth_z_rmse"].median())
        summary["hidden_median_best_shift_ft"] = float(hidden["best_shift_ft"].median())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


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
    rows: list[dict] = []
    cases: list[dict] = []
    for i, path in enumerate(paths, 1):
        result, case = process(path, cfg)
        if result is not None:
            rows.extend(result["rows"])
        if case is not None:
            cases.append(case)
        if i % 100 == 0:
            print(f"[typewell-gr] {i}/{len(paths)} done cases={len(cases)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)
    write_report(df, cfg, out_dir)
    if cfg.plot_examples > 0 and cases:
        plot_dir = out_dir / "examples"
        plot_dir.mkdir(parents=True, exist_ok=True)
        ranked_good = sorted(cases, key=lambda c: (-np.nan_to_num(c["hidden_corr"], nan=-9), c["hidden_z_rmse"]))
        ranked_bad = sorted(cases, key=lambda c: (np.nan_to_num(c["hidden_corr"], nan=9), -c["hidden_z_rmse"]))
        picks = ranked_good[: cfg.plot_examples // 2] + ranked_bad[: max(1, cfg.plot_examples - cfg.plot_examples // 2)]
        seen = set()
        for case in picks:
            if case["well"] in seen:
                continue
            seen.add(case["well"])
            plot_case(case, plot_dir / f"{case['well']}_typewell_gr_oracle.png")
    print(f"[typewell-gr] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
