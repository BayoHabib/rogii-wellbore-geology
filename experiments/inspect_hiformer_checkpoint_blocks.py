#!/usr/bin/env python3
"""Block-level visual audit for a trained HiFormer checkpoint.

This complements the pre-run CNN audit by inspecting actual learned activations
from a saved checkpoint. It focuses on the feature extractors before the
MD x TVT similarity matrix:

  - horizontal encoder block heatmaps over MD;
  - typewell encoder block heatmaps over TVT;
  - activation energy curves per block;
  - final similarity matrix for context.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "runpod_stage_hiformer"
if str(STAGE) not in sys.path:
    sys.path.insert(0, str(STAGE))

from train_hiformer_gr_typewell_oof import load_well, pad_sequence_len, tensor  # noqa: E402
from inspect_hiformer_feature_extractors import load_model, to_numpy_tensor  # noqa: E402


DEFAULT_CKPT = (
    ROOT
    / "outputs/runpod_hiformer_snapshot_20260707"
    / "hiformer_out_gr_causal_xyz_f1/fold1/best.pt"
)
DEFAULT_OUT = ROOT / "outputs/hiformer_checkpoint_block_audit/gr_causal_xyz_fold1"
DEFAULT_WELLS = ["543198e8", "0a57a29c", "f88ddb26", "283269ac"]


def robust_scale(x: np.ndarray) -> np.ndarray:
    lo, hi = np.nanpercentile(x, [2, 98])
    return ((x - lo) / max(hi - lo, 1e-6)).clip(0, 1)


def capture_encoder_blocks(model, hx: torch.Tensor, tx: torch.Tensor, tvt_grid: torch.Tensor, anchor: torch.Tensor):
    captures: dict[str, torch.Tensor] = {}
    handles = []

    def hook(name):
        def _h(_m, _inp, out):
            if isinstance(out, tuple):
                out = out[0]
            if torch.is_tensor(out):
                captures[name] = out.detach().cpu()
        return _h

    targets = {
        "h_stem": model.horizontal_encoder.stem,
        "h_block1": model.horizontal_encoder.block1,
        "h_block2": model.horizontal_encoder.block2,
        "h_out_proj": model.horizontal_encoder.out_proj,
        "t_stem": model.typewell_encoder.stem,
        "t_block1": model.typewell_encoder.block1,
        "t_block2": model.typewell_encoder.block2,
        "t_out_proj": model.typewell_encoder.out_proj,
    }
    if getattr(model, "gr_causal_score_decoder", None) is not None:
        targets["gr_causal_stem"] = model.gr_causal_score_decoder.stem
        targets["gr_causal_decoder"] = model.gr_causal_score_decoder.decoder

    for name, module in targets.items():
        if module is not None:
            handles.append(module.register_forward_hook(hook(name)))
    try:
        with torch.no_grad():
            out = model(hx, tx, tvt_grid, anchor_tvt=anchor)
    finally:
        for h in handles:
            h.remove()
    captures["h_final"] = out["h_feats"].detach().cpu()
    captures["t_final"] = out["t_feats"].detach().cpu()
    return out, captures


def activation_energy(x: torch.Tensor, target_len: int) -> np.ndarray:
    y = x.float()
    if y.ndim == 3 and y.shape[1] <= y.shape[2]:  # [B,C,L]
        e = y.pow(2).mean(dim=1, keepdim=True)
    elif y.ndim == 3:  # [B,L,C]
        e = y.pow(2).mean(dim=2).unsqueeze(1)
    else:
        return np.zeros(target_len, dtype=np.float32)
    if e.shape[-1] != target_len:
        e = F.interpolate(e, size=target_len, mode="linear", align_corners=False)
    return robust_scale(to_numpy_tensor(e[0, 0]))


def channel_heatmap(x: torch.Tensor, target_len: int, max_channels: int = 32) -> np.ndarray:
    y = x.float()
    if y.ndim == 3 and y.shape[1] <= y.shape[2]:  # [B,C,L]
        z = y[0, :max_channels]
    elif y.ndim == 3:  # [B,L,C]
        z = y[0].transpose(0, 1)[:max_channels]
    else:
        return np.zeros((1, target_len), dtype=np.float32)
    if z.shape[-1] != target_len:
        z = F.interpolate(z[None], size=target_len, mode="linear", align_corners=False)[0]
    a = to_numpy_tensor(z)
    med = np.nanmedian(a, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(a - med), axis=1, keepdims=True)
    return np.clip((a - med) / np.maximum(1.4826 * mad, 1e-6), -4, 4)


def roughness(x: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    return float(np.nanmean(np.abs(np.diff(x, n=2))))


def plot_checkpoint_well(well: dict, out, captures: dict[str, torch.Tensor], out_path: Path, title: str):
    md = well["md"]
    tvt = well["true_tvt"]
    anchor = well["anchor_tvt"]
    tt = well["tvt_type"]
    eval_mask = well["eval_mask"] & np.isfinite(tvt)

    scores = to_numpy_tensor(out["scores"][0].float())
    prob = to_numpy_tensor(out["align_prob"][0].float())
    pred = to_numpy_tensor(out["tvt_hat"][0].float())
    arg_tvt = tt[prob.argmax(axis=1)]

    h_layers = ["h_stem", "h_block1", "h_block2", "h_final"]
    t_layers = ["t_stem", "t_block1", "t_block2", "t_final"]

    fig, axes = plt.subplots(10, 1, figsize=(18, 30), constrained_layout=True)
    fig.suptitle(f"{well['well']} trained checkpoint block audit - {title}", fontsize=16)

    ax = axes[0]
    ax.plot(md, well["horizontal_x"][0], color="0.2", lw=0.8, label="GR_h robust_z")
    ax.scatter(md[eval_mask], well["horizontal_x"][0][eval_mask], c=(tvt - anchor)[eval_mask], cmap="coolwarm", s=5, alpha=0.7)
    ax.set_ylabel("GR_h")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(md, tvt, color="black", lw=1.0, label="TVT true")
    ax.plot(md, anchor, color="#2ca02c", lw=0.8, label="anchor")
    ax.plot(md, pred, color="#1f77b4", lw=0.8, label="expected")
    ax.plot(md, arg_tvt, color="#ff7f0e", lw=0.7, alpha=0.8, label="argmax")
    ax.set_ylabel("TVT")
    ax.legend(loc="upper right")

    ax = axes[2]
    for name in h_layers:
        if name in captures:
            ax.plot(md, activation_energy(captures[name], len(md)), lw=1.0, label=name)
    ax.set_title("Horizontal encoder activation energy")
    ax.set_ylabel("energy")
    ax.legend(loc="upper right", ncol=4)

    ax = axes[3]
    for name in t_layers:
        if name in captures:
            ax.plot(tt, activation_energy(captures[name], len(tt)), lw=1.0, label=name)
    ax.set_title("Typewell encoder activation energy")
    ax.set_ylabel("energy")
    ax.legend(loc="upper right", ncol=4)

    for ax, name, axis_len, extent, label in [
        (axes[4], "h_stem", len(md), [float(md.min()), float(md.max()), 0, 32], "h_stem channels"),
        (axes[5], "h_block1", len(md), [float(md.min()), float(md.max()), 0, 32], "h_block1 channels"),
        (axes[6], "h_block2", len(md), [float(md.min()), float(md.max()), 0, 32], "h_block2 channels"),
        (axes[7], "h_final", len(md), [float(md.min()), float(md.max()), 0, 32], "h_final channels"),
    ]:
        if name in captures:
            hm = channel_heatmap(captures[name], axis_len, 32)
            im = ax.imshow(hm, aspect="auto", origin="lower", extent=extent, cmap="coolwarm", vmin=-4, vmax=4)
            ax.set_title(label)
            ax.set_ylabel("channel")
            fig.colorbar(im, ax=ax, fraction=0.015)

    ax = axes[8]
    hm = channel_heatmap(captures["t_final"], len(tt), 32)
    im = ax.imshow(hm, aspect="auto", origin="lower", extent=[float(tt.min()), float(tt.max()), 0, 32], cmap="coolwarm", vmin=-4, vmax=4)
    ax.set_title("t_final channels")
    ax.set_ylabel("channel")
    fig.colorbar(im, ax=ax, fraction=0.015)

    ax = axes[9]
    im = ax.imshow(
        scores.T,
        aspect="auto",
        origin="lower",
        extent=[float(md.min()), float(md.max()), float(tt.min()), float(tt.max())],
        cmap="viridis",
    )
    ax.plot(md, tvt, color="white", lw=1.0, label="true")
    ax.plot(md, arg_tvt, color="red", lw=0.8, label="argmax")
    ax.set_title("Final similarity logits")
    ax.set_xlabel("MD")
    ax.set_ylabel("TVT")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, fraction=0.015)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    rows = []
    for name, ten in captures.items():
        if name.startswith(("h_", "gr_")):
            target_len = len(md)
            axis = "MD"
        elif name.startswith("t_"):
            target_len = len(tt)
            axis = "TVT"
        else:
            continue
        e = activation_energy(ten, target_len)
        rows.append(
            {
                "well": well["well"],
                "layer": name,
                "axis": axis,
                "mean_energy": float(np.mean(e)),
                "p95_energy": float(np.quantile(e, 0.95)),
                "roughness_energy": roughness(e),
                "argmax_position": int(np.argmax(e)),
            }
        )
    return rows


@torch.no_grad()
def inspect_one(model, well: dict, device: torch.device, out_dir: Path, title: str):
    hx_np, orig_len = pad_sequence_len(well["horizontal_x"], min_len=64, multiple=8)
    anchor_np, _ = pad_sequence_len(well["anchor_tvt"][None], min_len=64, multiple=8)
    hx = tensor(hx_np[None], device)
    tx = tensor(well["typewell_x"][None], device)
    tvt_grid = tensor(well["tvt_type"][None], device)
    anchor = tensor(anchor_np, device)
    out, captures = capture_encoder_blocks(model, hx, tx, tvt_grid, anchor)
    sliced = {}
    for k, v in out.items():
        if torch.is_tensor(v) and v.ndim >= 2 and v.shape[1] == hx.shape[-1]:
            sliced[k] = v[:, :orig_len]
        else:
            sliced[k] = v
    for k in ["scores", "align_prob", "raw_scores", "gr_causal_score_residual"]:
        if k in sliced and sliced[k].ndim >= 2 and sliced[k].shape[1] == hx.shape[-1]:
            sliced[k] = sliced[k][:, :orig_len]
    return plot_checkpoint_well(well, sliced, captures, out_dir / f"{well['well']}_checkpoint_blocks.png", title)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/hiformer_checkpoint_block_audit/cache_npz")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--wells", nargs="*", default=DEFAULT_WELLS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    model, model_args, ckpt = load_model(args.checkpoint, device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "checkpoint": str(args.checkpoint),
        "wells": args.wells,
        "h_channels": ckpt.get("h_channels"),
        "t_channels": ckpt.get("t_channels"),
        "model_args": vars(model_args),
    }
    (args.out_dir / "audit_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    rows = []
    title = args.checkpoint.parent.parent.name
    for well_id in args.wells:
        print(f"[checkpoint block inspect] {well_id}")
        w = load_well(args.data_dir, well_id, "train", args.cache_dir)
        rows.extend(inspect_one(model, w, device, args.out_dir, title))
    pd.DataFrame(rows).to_csv(args.out_dir / "checkpoint_block_energy_summary.csv", index=False)
    print(f"[done] {args.out_dir}")


if __name__ == "__main__":
    main()
