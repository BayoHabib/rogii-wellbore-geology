#!/usr/bin/env python3
"""Evaluate an existing HiFormer checkpoint with learned corrected GR_h.

The checkpoint architecture is unchanged.  We run two passes on the same OOF
wells:

  raw      : original horizontal_x[0] = robust_z(GR_h)
  grcorr   : horizontal_x[0] replaced by h_GR_corrected_z from exported NPZ

This is a compatibility probe, not a retraining experiment.  If the corrected
signal helps a checkpoint trained on raw GR, the effect should show up here.
If not, the corrected signal should be added as an extra channel and retrained.
"""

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.inspect_hiformer_v1_similarity_matrices import args_from_ckpt, entropy, load_fold_model, rmse  # noqa: E402
from experiments.train_hiformer_gr_typewell_oof import fold_wells, list_wells, load_well, pad_sequence_len, tensor  # noqa: E402


def tensor_to_numpy(x: torch.Tensor, dtype=np.float32) -> np.ndarray:
    return np.asarray(x.detach().cpu().float().tolist(), dtype=dtype)


@torch.no_grad()
def forward_well_safe(model: torch.nn.Module, well: dict, device: torch.device) -> dict[str, np.ndarray]:
    hx_np, orig_len = pad_sequence_len(well["horizontal_x"], min_len=64, multiple=8)
    hx = tensor(hx_np[None], device)
    tx = tensor(well["typewell_x"][None], device)
    tvt_type = tensor(well["tvt_type"][None], device)
    out = model(hx, tx, tvt_type)
    prob_t = out["align_prob"][0, :orig_len].float()
    scores_t = out["scores"][0, :orig_len].float()
    raw_scores_t = out.get("raw_scores", out["scores"])[0, :orig_len].float()
    tvt_expected = tensor_to_numpy(out["tvt_hat"][0, :orig_len].float())
    prob = tensor_to_numpy(prob_t)
    arg = np.argmax(prob, axis=1)
    return {
        "scores": tensor_to_numpy(scores_t),
        "raw_scores": tensor_to_numpy(raw_scores_t),
        "prob": prob,
        "tvt_expected": tvt_expected,
        "tvt_argmax": well["tvt_type"][arg].astype(np.float32),
        "entropy": entropy(prob).astype(np.float32),
        "maxprob": prob.max(axis=1).astype(np.float32),
    }


def apply_corrected_gr(well: dict, corr_npz: Path) -> dict:
    out = dict(well)
    out["horizontal_x"] = np.array(well["horizontal_x"], copy=True)
    with np.load(corr_npz, allow_pickle=False) as z:
        corrected = np.asarray(z["h_GR_corrected_z"], dtype=np.float32)
    if corrected.shape[0] != out["horizontal_x"].shape[1]:
        raise ValueError(f"length mismatch {corr_npz}: corrected={corrected.shape[0]} h={out['horizontal_x'].shape[1]}")
    out["horizontal_x"][0] = np.nan_to_num(corrected, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return out


def metrics_for(prefix: str, pred: dict[str, np.ndarray], well: dict) -> dict[str, float]:
    mask = well["eval_mask"].astype(bool)
    true = well["true_tvt"]
    anchor = well["anchor_tvt"]
    return {
        f"{prefix}_rmse_expected": rmse(true[mask], pred["tvt_expected"][mask]),
        f"{prefix}_rmse_argmax": rmse(true[mask], pred["tvt_argmax"][mask]),
        f"{prefix}_entropy_median": float(np.nanmedian(pred["entropy"][mask])),
        f"{prefix}_maxprob_median": float(np.nanmedian(pred["maxprob"][mask])),
        "anchor_rmse": rmse(true[mask], anchor[mask]),
    }


def robust_limits(*arrays: np.ndarray) -> tuple[float, float]:
    flat = np.concatenate([a[np.isfinite(a)].ravel() for a in arrays if np.isfinite(a).any()])
    if flat.size == 0:
        return -1.0, 1.0
    lo, hi = np.percentile(flat, [2, 98])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.min(flat)), float(np.max(flat))
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def plot_compare(well: dict, raw_pred: dict[str, np.ndarray], corr_pred: dict[str, np.ndarray], row: dict, out_path: Path) -> None:
    md = well["md"]
    tvt_type = well["tvt_type"]
    true = well["true_tvt"]
    anchor = well["anchor_tvt"]
    mask = well["eval_mask"].astype(bool)
    score_lo, score_hi = robust_limits(raw_pred["scores"], corr_pred["scores"])
    extent = [float(md[0]), float(md[-1]), float(tvt_type[0]), float(tvt_type[-1])]

    fig, ax = plt.subplots(6, 1, figsize=(15, 18), sharex=True, constrained_layout=True)
    ax[0].plot(md, well["horizontal_x"][0], color="0.35", lw=0.8, label="raw input channel")
    ax[0].fill_between(md, ax[0].get_ylim()[0], ax[0].get_ylim()[1], where=mask, color="tab:orange", alpha=0.08)
    ax[0].set_title(
        f"{well['well']} | raw_exp={row['raw_rmse_expected']:.2f}, grcorr_exp={row['grcorr_rmse_expected']:.2f}, "
        f"anchor={row['anchor_rmse']:.2f}"
    )
    ax[0].legend(fontsize=8)

    im1 = ax[1].imshow(raw_pred["scores"].T, aspect="auto", origin="lower", extent=extent, cmap="magma", vmin=score_lo, vmax=score_hi)
    ax[1].plot(md, true, color="cyan", lw=0.9, label="true")
    ax[1].plot(md, raw_pred["tvt_expected"], color="white", lw=0.8, label="raw expected")
    ax[1].plot(md, anchor, color="black", lw=0.7, label="anchor")
    ax[1].set_ylabel("TVT")
    ax[1].set_title("HiFormer scores with raw GR_h")
    ax[1].legend(fontsize=8)
    fig.colorbar(im1, ax=ax[1], fraction=0.015, pad=0.01)

    im2 = ax[2].imshow(corr_pred["scores"].T, aspect="auto", origin="lower", extent=extent, cmap="magma", vmin=score_lo, vmax=score_hi)
    ax[2].plot(md, true, color="cyan", lw=0.9, label="true")
    ax[2].plot(md, corr_pred["tvt_expected"], color="white", lw=0.8, label="grcorr expected")
    ax[2].plot(md, anchor, color="black", lw=0.7, label="anchor")
    ax[2].set_ylabel("TVT")
    ax[2].set_title("HiFormer scores with corrected GR_h as channel 0")
    ax[2].legend(fontsize=8)
    fig.colorbar(im2, ax=ax[2], fraction=0.015, pad=0.01)

    ax[3].plot(md, true, color="black", lw=1.0, label="true")
    ax[3].plot(md, anchor, color="tab:green", lw=0.9, label="anchor")
    ax[3].plot(md, raw_pred["tvt_expected"], color="0.45", lw=0.9, label="raw expected")
    ax[3].plot(md, corr_pred["tvt_expected"], color="tab:red", lw=0.9, label="grcorr expected")
    ax[3].set_ylabel("TVT")
    ax[3].legend(fontsize=8, ncol=4)

    ax[4].axhline(0, color="black", lw=0.7)
    ax[4].plot(md, raw_pred["tvt_expected"] - true, color="0.45", lw=0.8, label="raw expected error")
    ax[4].plot(md, corr_pred["tvt_expected"] - true, color="tab:red", lw=0.8, label="grcorr expected error")
    ax[4].set_ylabel("TVT error")
    ax[4].legend(fontsize=8)

    ax[5].plot(md, raw_pred["entropy"], color="0.45", lw=0.8, label="raw entropy")
    ax[5].plot(md, corr_pred["entropy"], color="tab:red", lw=0.8, label="grcorr entropy")
    ax[5].plot(md, raw_pred["maxprob"], color="0.65", lw=0.8, ls="--", label="raw max prob")
    ax[5].plot(md, corr_pred["maxprob"], color="tab:pink", lw=0.8, ls="--", label="grcorr max prob")
    ax[5].set_ylabel("confidence")
    ax[5].set_xlabel("MD")
    ax[5].legend(fontsize=8, ncol=4)
    for a in ax:
        a.grid(alpha=0.15)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=145)
    plt.close(fig)


def select_plot_wells(df: pd.DataFrame, n: int) -> list[str]:
    df = df.copy()
    df["delta"] = df["grcorr_rmse_expected"] - df["raw_rmse_expected"]
    picks = []
    for sub in [df.sort_values("delta"), df.sort_values("delta", ascending=False), df.sort_values("raw_rmse_expected", ascending=False)]:
        for w in sub["well"].head(max(1, n // 3 + 1)):
            if w not in picks:
                picks.append(w)
            if len(picks) >= n:
                return picks
    return picks[:n]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--corrected-dir", required=True)
    p.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--out-dir", default="outputs/hiformer_with_grcorr_probe")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-wells", type=int, default=0)
    p.add_argument("--plot-wells", type=int, default=12)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_args = args_from_ckpt(ckpt)
    model, model_args = load_fold_model(Path(args.checkpoint), device)
    data_dir = Path(args.data_dir)
    val_ids = fold_wells(list_wells(data_dir, "train"), args.n_folds, args.fold)[1]
    corrected_dir = Path(args.corrected_dir)
    rows = []
    preds_for_plot = {}
    for i, well_id in enumerate(val_ids):
        if args.max_wells and i >= args.max_wells:
            break
        corr_npz = corrected_dir / f"{well_id}.npz"
        if not corr_npz.exists():
            continue
        well = load_well(data_dir, well_id, "train", trajectory_features=bool(getattr(model_args, "trajectory_features", False)))
        raw_pred = forward_well_safe(model, well, device)
        corr_well = apply_corrected_gr(well, corr_npz)
        corr_pred = forward_well_safe(model, corr_well, device)
        row = {"well": well_id, **metrics_for("raw", raw_pred, well), **metrics_for("grcorr", corr_pred, well)}
        row["delta_expected"] = row["grcorr_rmse_expected"] - row["raw_rmse_expected"]
        row["delta_argmax"] = row["grcorr_rmse_argmax"] - row["raw_rmse_argmax"]
        rows.append(row)
        preds_for_plot[well_id] = (well, raw_pred, corr_pred, row)
        print(f"{well_id} raw={row['raw_rmse_expected']:.2f} grcorr={row['grcorr_rmse_expected']:.2f} delta={row['delta_expected']:.2f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "hiformer_grcorr_probe_metrics.csv", index=False)
    if len(df):
        for well_id in select_plot_wells(df, int(args.plot_wells)):
            well, raw_pred, corr_pred, row = preds_for_plot[well_id]
            plot_compare(well, raw_pred, corr_pred, row, fig_dir / f"{well_id}_hiformer_raw_vs_grcorr.png")
        summary = {
            "n": int(len(df)),
            "raw_mean_rmse": float(df["raw_rmse_expected"].mean()),
            "grcorr_mean_rmse": float(df["grcorr_rmse_expected"].mean()),
            "raw_median_rmse": float(df["raw_rmse_expected"].median()),
            "grcorr_median_rmse": float(df["grcorr_rmse_expected"].median()),
            "grcorr_win_frac": float((df["delta_expected"] < 0).mean()),
            "anchor_mean_rmse": float(df["anchor_rmse"].mean()),
        }
    else:
        summary = {"n": 0}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
