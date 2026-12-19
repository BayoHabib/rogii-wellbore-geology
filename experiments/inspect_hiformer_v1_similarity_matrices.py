#!/usr/bin/env python3
"""Inspect HiFormer v1 MD x TVT similarity matrices for a trained fold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.train_hiformer_gr_typewell_oof import (  # noqa: E402
    fold_wells,
    list_wells,
    load_well,
    make_model,
    pad_sequence_len,
    tensor,
)


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yhat)
    if not np.any(m):
        return float("nan")
    return float(np.sqrt(np.mean((yhat[m] - y[m]) ** 2)))


def entropy(prob: np.ndarray) -> np.ndarray:
    p = np.clip(prob.astype(float), 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1) / max(np.log(p.shape[1]), 1e-12)


def args_from_ckpt(ckpt: dict) -> SimpleNamespace:
    raw = dict(ckpt.get("args", {}))
    defaults = {
        "embed_dim": 32,
        "out_dim": 32,
        "align_dim": 32,
        "heads": 4,
        "dropout": 0.05,
        "attn_dropout": 0.05,
        "drop_path": 0.02,
        "kv_reduction": 4,
        "temperature": 0.1,
        "seg_classes": 7,
        "w_seg": 0.0,
        "w_direction": 0.0,
        "trajectory_features": False,
        "trajectory_bias_correction": False,
        "trajectory_bias_max_ft": 400.0,
        "w_trajectory_bias": 0.0,
    }
    for key, value in defaults.items():
        raw.setdefault(key, value)
    return SimpleNamespace(**raw)


def load_fold_model(checkpoint: Path, device: torch.device):
    ckpt = torch.load(checkpoint, map_location="cpu")
    args = args_from_ckpt(ckpt)
    model = make_model(args, int(ckpt["h_channels"]), int(ckpt["t_channels"]), device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, args


@torch.no_grad()
def forward_well(model, well: dict, device: torch.device):
    hx_np, orig_len = pad_sequence_len(well["horizontal_x"], min_len=64, multiple=8)
    hx = tensor(hx_np[None], device)
    tx = tensor(well["typewell_x"][None], device)
    tvt_type = tensor(well["tvt_type"][None], device)
    out = model(hx, tx, tvt_type)
    scores = out["scores"][0, :orig_len].float().cpu().numpy()
    raw_scores = out.get("raw_scores", out["scores"])[0, :orig_len].float().cpu().numpy()
    prob = out["align_prob"][0, :orig_len].float().cpu().numpy()
    tvt_expected = out["tvt_hat"][0, :orig_len].float().cpu().numpy()
    arg = prob.argmax(axis=1)
    tvt_argmax = well["tvt_type"][arg]
    trajectory_bias = None
    if "trajectory_bias_ft" in out:
        trajectory_bias = out["trajectory_bias_ft"][0, :orig_len].float().cpu().numpy()
    return raw_scores, scores, prob, tvt_expected, tvt_argmax, trajectory_bias


def robust_image_limits(x: np.ndarray) -> tuple[float, float]:
    lo, hi = np.nanpercentile(x, [2, 98])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def plot_case(
    well: dict,
    raw_scores: np.ndarray,
    scores: np.ndarray,
    prob: np.ndarray,
    tvt_expected: np.ndarray,
    tvt_argmax: np.ndarray,
    trajectory_bias: np.ndarray | None,
    out_path: Path,
) -> dict:
    md = well["md"]
    tvt_true = well["true_tvt"]
    tvt_type = well["tvt_type"]
    anchor = well["anchor_tvt"]
    mask = well["eval_mask"].astype(bool)
    ent = entropy(prob)
    maxp = prob.max(axis=1)

    score_lo, score_hi = robust_image_limits(np.concatenate([raw_scores.ravel(), scores.ravel()]))
    log_prob = np.log10(np.clip(prob, 1e-8, 1.0))
    p_lo, p_hi = -8.0, float(np.nanpercentile(log_prob, 99.5))

    n_axes = 7 if trajectory_bias is not None and not np.all(~np.isfinite(trajectory_bias)) else 6
    fig, axes = plt.subplots(n_axes, 1, figsize=(15, 3.1 * n_axes), sharex=True, constrained_layout=True)

    axes[0].plot(md, well["horizontal_x"][0], color="0.25", lw=0.8, label="GR_h robust z")
    axes[0].plot(md, (tvt_true - np.nanmedian(tvt_true)) / max(np.nanstd(tvt_true), 1e-6), color="tab:green", lw=0.8, label="TVT_true scaled")
    axes[0].set_ylabel("GR_h / TVT scaled")
    axes[0].legend(loc="upper right")
    axes[0].set_title(well["well"])

    im0 = axes[1].imshow(
        raw_scores.T,
        aspect="auto",
        origin="lower",
        extent=[float(md[0]), float(md[-1]), float(tvt_type[0]), float(tvt_type[-1])],
        cmap="magma",
        vmin=score_lo,
        vmax=score_hi,
    )
    axes[1].plot(md, tvt_true, color="cyan", lw=1.0, label="TVT_true")
    axes[1].plot(md, anchor, color="black", lw=0.8, label="anchor")
    axes[1].set_ylabel("TVT")
    axes[1].set_title("Raw similarity logits before trajectory-bias correction")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.colorbar(im0, ax=axes[1], fraction=0.015, pad=0.01)

    im1 = axes[2].imshow(
        scores.T,
        aspect="auto",
        origin="lower",
        extent=[float(md[0]), float(md[-1]), float(tvt_type[0]), float(tvt_type[-1])],
        cmap="magma",
        vmin=score_lo,
        vmax=score_hi,
    )
    axes[2].plot(md, tvt_true, color="cyan", lw=1.0, label="TVT_true")
    axes[2].plot(md, tvt_expected, color="white", lw=0.9, label="expected")
    axes[2].plot(md, tvt_argmax, color="lime", lw=0.7, alpha=0.8, label="argmax")
    axes[2].plot(md, anchor, color="black", lw=0.8, label="anchor")
    axes[2].set_ylabel("TVT")
    axes[2].set_title("Corrected similarity logits used by softmax")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.colorbar(im1, ax=axes[2], fraction=0.015, pad=0.01)

    im2 = axes[3].imshow(
        log_prob.T,
        aspect="auto",
        origin="lower",
        extent=[float(md[0]), float(md[-1]), float(tvt_type[0]), float(tvt_type[-1])],
        cmap="viridis",
        vmin=p_lo,
        vmax=p_hi,
    )
    axes[3].plot(md, tvt_true, color="cyan", lw=1.0, label="TVT_true")
    axes[3].plot(md, tvt_expected, color="white", lw=0.9, label="expected")
    axes[3].plot(md, anchor, color="black", lw=0.8, label="anchor")
    axes[3].set_ylabel("TVT")
    axes[3].set_title("log10 alignment probability after correction")
    fig.colorbar(im2, ax=axes[3], fraction=0.015, pad=0.01)

    axes[4].plot(md, tvt_true, color="black", lw=1.0, label="true")
    axes[4].plot(md, tvt_expected, color="tab:red", lw=1.0, label="expected")
    axes[4].plot(md, tvt_argmax, color="tab:blue", lw=0.8, label="argmax")
    axes[4].plot(md, anchor, color="tab:green", lw=0.9, label="anchor")
    axes[4].fill_between(md, np.nanmin(tvt_true), np.nanmax(tvt_true), where=mask, color="tab:orange", alpha=0.08)
    axes[4].set_ylabel("TVT")
    axes[4].legend(loc="upper right")

    ax_conf = axes[5]
    ax_conf.plot(md, ent, color="tab:purple", lw=1.0, label="entropy / log(M)")
    ax_conf.plot(md, maxp, color="tab:orange", lw=1.0, label="max prob")
    ax_conf.set_ylabel("confidence")
    ax_conf.legend(loc="upper right")

    if n_axes > 6:
        axes[6].axhline(0.0, color="0.25", lw=0.8)
        axes[6].plot(md, trajectory_bias, color="tab:brown", lw=1.0, label="trajectory bias ft")
        axes[6].set_ylabel("bias ft")
        axes[6].set_xlabel("MD")
        axes[6].legend(loc="upper right")
    else:
        axes[5].set_xlabel("MD")
    for ax in axes:
        ax.grid(alpha=0.15)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=155)
    plt.close(fig)

    return {
        "well": well["well"],
        "rmse_expected": rmse(tvt_true[mask], tvt_expected[mask]),
        "rmse_argmax": rmse(tvt_true[mask], tvt_argmax[mask]),
        "rmse_anchor": rmse(tvt_true[mask], anchor[mask]),
        "gain_expected_vs_anchor": rmse(tvt_true[mask], anchor[mask]) - rmse(tvt_true[mask], tvt_expected[mask]),
        "entropy_median": float(np.nanmedian(ent[mask])),
        "maxprob_median": float(np.nanmedian(maxp[mask])),
        "bias_abs_median": float(np.nanmedian(np.abs(trajectory_bias[mask]))) if trajectory_bias is not None else float("nan"),
        "bias_p95_abs": float(np.nanpercentile(np.abs(trajectory_bias[mask]), 95)) if trajectory_bias is not None else float("nan"),
        "figure": str(out_path),
    }


def select_wells(metrics_path: Path, n_each: int) -> list[str]:
    m = pd.read_csv(metrics_path)
    m["gain"] = m["rmse_anchor"] - m["rmse_expected"]
    picks: list[str] = []
    groups = [
        m.sort_values("gain", ascending=False),
        m.sort_values("gain", ascending=True),
        m.sort_values("rmse_expected", ascending=False),
        m.sort_values("rmse_anchor", ascending=False),
    ]
    for g in groups:
        for well in g["well"].head(n_each):
            if str(well) not in picks:
                picks.append(str(well))
    return picks


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-each", type=int, default=3)
    p.add_argument("--wells", nargs="*", default=None)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    model, model_args = load_fold_model(args.checkpoint, device)
    wells = args.wells or select_wells(args.metrics, args.n_each)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for well_id in wells:
        print(f"[sim-inspect] {well_id}", flush=True)
        grcorr_npz_dir = getattr(model_args, "grcorr_npz_dir", "")
        grcorr_npz_dir = Path(grcorr_npz_dir) if grcorr_npz_dir else None
        well = load_well(
            args.data_dir,
            well_id,
            "train",
            trajectory_features=bool(getattr(model_args, "trajectory_features", False)),
            grcorr_npz_dir=grcorr_npz_dir,
        )
        raw_scores, scores, prob, tvt_expected, tvt_argmax, trajectory_bias = forward_well(model, well, device)
        rows.append(
            plot_case(
                well,
                raw_scores,
                scores,
                prob,
                tvt_expected,
                tvt_argmax,
                trajectory_bias,
                args.out_dir / f"{well_id}_similarity_matrix.png",
            )
        )
    pd.DataFrame(rows).to_csv(args.out_dir / "similarity_matrix_summary.csv", index=False)
    (args.out_dir / "inspect_config.json").write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "metrics": str(args.metrics),
                "wells": wells,
                "model_args": vars(model_args),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[sim-inspect] wrote {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
