#!/usr/bin/env python3
"""Audit GR_h correction as a Typewell-similarity preprocessor.

This script applies a trained GR_h signal-reconstruction model to real wells
and compares dense raw-vs-Typewell and corrected-vs-Typewell similarity
matrices.  The goal is not to predict TVT directly, but to verify whether the
learned GR correction makes the Typewell reading problem more legible.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_grh_signal_reconstruction import (  # noqa: E402
    CFG,
    GRCorrectionUNet1D,
    finite_fill,
    load_npz_well,
    parse_ints,
    predict_well,
    robust_center_scale,
    robust_z_with,
    smooth1d,
)


def interp_typewell(tvt: np.ndarray, t_tvt: np.ndarray, values: np.ndarray) -> np.ndarray:
    ok = np.isfinite(t_tvt) & np.isfinite(values)
    if ok.sum() < 2:
        return np.full_like(tvt, np.nan, dtype=np.float32)
    order = np.argsort(t_tvt[ok])
    return np.interp(tvt, t_tvt[ok][order], values[ok][order], left=np.nan, right=np.nan).astype(np.float32)


def load_checkpoint(path: Path, device: torch.device) -> tuple[GRCorrectionUNet1D, CFG]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = CFG(**{**CFG().__dict__, **ckpt.get("cfg", {})})
    in_channels = int(ckpt["in_channels"])
    model = GRCorrectionUNet1D(in_channels, cfg.channels, cfg.depth, cfg.kernel, cfg.dropout).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, cfg


def softmax_rows(score: np.ndarray, temperature: float) -> np.ndarray:
    x = score / max(float(temperature), 1.0e-6)
    x = x - np.nanmax(x, axis=1, keepdims=True)
    p = np.exp(np.clip(x, -80.0, 80.0))
    p[~np.isfinite(p)] = 0.0
    z = p.sum(axis=1, keepdims=True)
    return p / np.maximum(z, 1.0e-12)


def dense_similarity(h_signal: np.ndarray, t_signal: np.ndarray, smooth_win: int) -> np.ndarray:
    h = smooth1d(h_signal, smooth_win)
    t = smooth1d(t_signal, smooth_win)
    return -np.square(h[:, None] - t[None, :]).astype(np.float32)


def expected_tvt(prob: np.ndarray, t_tvt: np.ndarray) -> np.ndarray:
    return (prob * t_tvt[None, :]).sum(axis=1).astype(np.float32)


def argmax_tvt(score: np.ndarray, t_tvt: np.ndarray) -> np.ndarray:
    idx = np.nanargmax(score, axis=1)
    return t_tvt[idx].astype(np.float32)


def rmse(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    ok = mask & np.isfinite(pred) & np.isfinite(true)
    if ok.sum() == 0:
        return float("nan")
    err = pred[ok] - true[ok]
    return float(np.sqrt(np.mean(err * err)))


def select_wells(val_csv: Path | None, data_dir: Path, max_wells: int, explicit: list[str]) -> list[str]:
    if explicit:
        return explicit[:max_wells]
    if val_csv and val_csv.exists():
        df = pd.read_csv(val_csv)
        eval_df = df[df["split"] == "eval"].copy()
        if len(eval_df):
            if max_wells >= len(eval_df):
                return eval_df["well_id"].astype(str).drop_duplicates().tolist()[:max_wells]
            eval_df["gain_raw"] = eval_df["raw_rmse"] - eval_df["rmse"]
            eval_df["gain_zero"] = eval_df["zero_rmse"] - eval_df["rmse"]
            best = eval_df.sort_values("gain_raw", ascending=False).head(max(1, max_wells // 3))
            worst = eval_df.sort_values("gain_raw", ascending=True).head(max(1, max_wells // 3))
            med = eval_df.iloc[np.linspace(0, len(eval_df) - 1, max(1, max_wells - len(best) - len(worst))).astype(int)]
            wells = pd.concat([best, worst, med])["well_id"].astype(str).drop_duplicates().tolist()
            return wells[:max_wells]
    return [p.stem for p in sorted(data_dir.glob("*.npz"))[:max_wells]]


def plot_case(
    out_path: Path,
    well_id: str,
    md: np.ndarray,
    tvt_true: np.ndarray,
    t_tvt: np.ndarray,
    t_gr_z: np.ndarray,
    raw_tscale: np.ndarray,
    corrected: np.ndarray,
    target: np.ndarray,
    raw_score: np.ndarray,
    corr_score: np.ndarray,
    raw_exp: np.ndarray,
    corr_exp: np.ndarray,
    raw_arg: np.ndarray,
    corr_arg: np.ndarray,
    eval_mask: np.ndarray,
    metrics: dict[str, float],
) -> None:
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(4, 2, height_ratios=[1.0, 1.0, 2.4, 2.4], hspace=0.28, wspace=0.16)
    ax0 = fig.add_subplot(gs[0, :])
    ax1 = fig.add_subplot(gs[1, :], sharex=ax0)
    ax2 = fig.add_subplot(gs[2, 0])
    ax3 = fig.add_subplot(gs[2, 1], sharex=ax2, sharey=ax2)
    ax4 = fig.add_subplot(gs[3, 0], sharex=ax2)
    ax5 = fig.add_subplot(gs[3, 1], sharex=ax2, sharey=ax4)

    ax0.plot(md, raw_tscale, color="0.55", lw=0.8, label="raw GR_h in typewell scale")
    ax0.plot(md, corrected, color="tab:red", lw=0.9, label="corrected GR_h")
    ax0.plot(md, target, color="black", lw=0.9, label="target GR_type(TVT_true)")
    ax0.fill_between(md, ax0.get_ylim()[0], ax0.get_ylim()[1], where=eval_mask, color="tab:orange", alpha=0.08)
    ax0.legend(ncol=3, fontsize=8)
    ax0.set_title(
        f"{well_id} | corr_exp_rmse={metrics['corr_exp_rmse']:.2f} raw_exp={metrics['raw_exp_rmse']:.2f} "
        f"corr_arg={metrics['corr_arg_rmse']:.2f} raw_arg={metrics['raw_arg_rmse']:.2f}"
    )
    ax0.set_ylabel("GR z")

    ax1.plot(md, tvt_true, color="black", lw=1.0, label="TVT true")
    ax1.plot(md, raw_exp, color="tab:gray", lw=0.9, label="raw expected")
    ax1.plot(md, corr_exp, color="tab:red", lw=0.9, label="corrected expected")
    ax1.legend(ncol=3, fontsize=8)
    ax1.set_ylabel("TVT")

    vmin = np.nanpercentile(np.concatenate([raw_score.ravel(), corr_score.ravel()]), 5)
    vmax = np.nanpercentile(np.concatenate([raw_score.ravel(), corr_score.ravel()]), 99)
    extent = [float(t_tvt[0]), float(t_tvt[-1]), float(md[-1]), float(md[0])]
    ax2.imshow(raw_score, aspect="auto", extent=extent, cmap="magma", vmin=vmin, vmax=vmax)
    ax2.plot(tvt_true, md, color="cyan", lw=0.9, label="true")
    ax2.plot(raw_exp, md, color="white", lw=0.8, label="expected")
    ax2.set_title("Raw similarity")
    ax2.set_ylabel("MD")
    ax2.legend(fontsize=7)

    ax3.imshow(corr_score, aspect="auto", extent=extent, cmap="magma", vmin=vmin, vmax=vmax)
    ax3.plot(tvt_true, md, color="cyan", lw=0.9, label="true")
    ax3.plot(corr_exp, md, color="white", lw=0.8, label="expected")
    ax3.set_title("Corrected similarity")
    ax3.legend(fontsize=7)

    ax4.plot(md, raw_exp - tvt_true, color="tab:gray", lw=0.8, label="raw expected error")
    ax4.plot(md, raw_arg - tvt_true, color="0.2", lw=0.6, alpha=0.7, label="raw argmax error")
    ax4.axhline(0, color="black", lw=0.7)
    ax4.set_ylabel("TVT error")
    ax4.set_xlabel("MD")
    ax4.legend(fontsize=7)

    ax5.plot(md, corr_exp - tvt_true, color="tab:red", lw=0.8, label="corrected expected error")
    ax5.plot(md, corr_arg - tvt_true, color="tab:pink", lw=0.6, alpha=0.7, label="corrected argmax error")
    ax5.axhline(0, color="black", lw=0.7)
    ax5.set_xlabel("MD")
    ax5.legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="data/npz/rogii/train")
    p.add_argument("--val-csv", default="")
    p.add_argument("--out-dir", default="outputs/grcorr_typewell_similarity_audit")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-wells", type=int, default=12)
    p.add_argument("--wells", default="")
    p.add_argument("--smooth-win", type=int, default=7)
    p.add_argument("--temperature", type=float, default=0.18)
    p.add_argument("--h-max-points", type=int, default=420)
    p.add_argument("--t-max-points", type=int, default=520)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = load_checkpoint(Path(args.checkpoint), device)
    cfg = replace(cfg, data_dir=args.data_dir)
    smooth_wins = parse_ints(cfg.input_smooth_wins)
    wells = select_wells(
        Path(args.val_csv) if args.val_csv else None,
        Path(args.data_dir),
        int(args.max_wells),
        [w.strip() for w in args.wells.split(",") if w.strip()],
    )

    rows = []
    for rank, well_id in enumerate(wells, 1):
        path = Path(args.data_dir) / f"{well_id}.npz"
        if not path.exists():
            continue
        well = load_npz_well(path, smooth_wins, cfg.target_smooth_win)
        if well is None:
            continue
        with np.load(path, allow_pickle=False) as z:
            h_gr = finite_fill(z["h_GR"])
            t_tvt = np.asarray(z["t_TVT"], dtype=np.float32)
            t_gr = finite_fill(z["t_GR"])
        t_center, t_scale = robust_center_scale(t_gr)
        t_gr_z = robust_z_with(t_gr, t_center, t_scale)
        raw_tscale = robust_z_with(h_gr, t_center, t_scale)
        corrected = predict_well(model, well, device)
        target = interp_typewell(well.tvt, t_tvt, t_gr_z)

        h_idx = np.linspace(0, len(well.md) - 1, min(int(args.h_max_points), len(well.md))).round().astype(int)
        t_idx = np.linspace(0, len(t_tvt) - 1, min(int(args.t_max_points), len(t_tvt))).round().astype(int)
        md_s = well.md[h_idx]
        tvt_s = well.tvt[h_idx]
        raw_s = raw_tscale[h_idx]
        corr_s = corrected[h_idx]
        target_s = target[h_idx]
        eval_s = well.eval_mask[h_idx]
        t_tvt_s = t_tvt[t_idx]
        t_gr_s = t_gr_z[t_idx]

        raw_score = dense_similarity(raw_s, t_gr_s, int(args.smooth_win))
        corr_score = dense_similarity(corr_s, t_gr_s, int(args.smooth_win))
        raw_prob = softmax_rows(raw_score, float(args.temperature))
        corr_prob = softmax_rows(corr_score, float(args.temperature))
        raw_exp = expected_tvt(raw_prob, t_tvt_s)
        corr_exp = expected_tvt(corr_prob, t_tvt_s)
        raw_arg = argmax_tvt(raw_score, t_tvt_s)
        corr_arg = argmax_tvt(corr_score, t_tvt_s)

        metrics = {
            "well_id": well_id,
            "raw_exp_rmse": rmse(raw_exp, tvt_s, eval_s),
            "corr_exp_rmse": rmse(corr_exp, tvt_s, eval_s),
            "raw_arg_rmse": rmse(raw_arg, tvt_s, eval_s),
            "corr_arg_rmse": rmse(corr_arg, tvt_s, eval_s),
            "gr_raw_rmse": rmse(raw_s, target_s, eval_s),
            "gr_corr_rmse": rmse(corr_s, target_s, eval_s),
            "n_eval": int((eval_s & np.isfinite(tvt_s)).sum()),
        }
        rows.append(metrics)
        plot_case(
            fig_dir / f"{rank:02d}_{well_id}_raw_vs_corrected_similarity.png",
            well_id,
            md_s,
            tvt_s,
            t_tvt_s,
            t_gr_s,
            raw_s,
            corr_s,
            target_s,
            raw_score,
            corr_score,
            raw_exp,
            corr_exp,
            raw_arg,
            corr_arg,
            eval_s,
            metrics,
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "similarity_audit_metrics.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(df.to_string(index=False))
    if len(df):
        print(
            json.dumps(
                {
                    "n": int(len(df)),
                    "raw_exp_rmse_mean": float(df["raw_exp_rmse"].mean()),
                    "corr_exp_rmse_mean": float(df["corr_exp_rmse"].mean()),
                    "raw_arg_rmse_mean": float(df["raw_arg_rmse"].mean()),
                    "corr_arg_rmse_mean": float(df["corr_arg_rmse"].mean()),
                    "gr_raw_rmse_mean": float(df["gr_raw_rmse"].mean()),
                    "gr_corr_rmse_mean": float(df["gr_corr_rmse"].mean()),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
