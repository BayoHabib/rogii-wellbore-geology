#!/usr/bin/env python3
"""Inspect HiFormer feature extractors on easy/mid/hard wells.

This is an analysis script, not a training script. It loads a saved HiFormer
checkpoint, reuses the training preprocessing, registers hooks on feature
extractor blocks, and exports figures that show where the model concentrates:

  - horizontal feature activation energy along MD;
  - typewell feature activation energy along TVT;
  - final MD x TVT similarity/probability matrix;
  - decoded argmax/expected TVT and uncertainty proxies.

The goal is to audit the feature extractor behavior before changing the model.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "runpod_stage_hiformer"
if str(STAGE) not in sys.path:
    sys.path.insert(0, str(STAGE))

from train_hiformer_gr_typewell_oof import (  # noqa: E402
    fold_wells,
    list_wells,
    load_well,
    make_model,
    pad_sequence_len,
    tensor,
)


DEFAULT_CKPT = (
    ROOT
    / "outputs/runpod_hiformer_snapshot_20260707"
    / "hiformer_out_gr_causal_xyz_f1/fold1/best.pt"
)
DEFAULT_METRICS = (
    ROOT
    / "outputs/runpod_hiformer_snapshot_20260707"
    / "hiformer_out_gr_causal_xyz_f1/fold1/per_well_metrics.csv"
)
DEFAULT_OUT = ROOT / "outputs/hiformer_feature_audit/gr_causal_xyz_fold1"


H_CHANNEL_NAMES = [
    "GR_h_robust_z",
    "MD_relative",
    "GR_valid",
    "TVT_input_known",
    "X_robust_z",
    "Y_robust_z",
    "Z_robust_z",
]
T_CHANNEL_NAMES = ["GR_t_robust_z", "TVT_relative", "GR_t_valid"]


def _args_from_checkpoint(ckpt: dict) -> SimpleNamespace:
    args = dict(ckpt.get("args", {}))
    defaults = {
        "embed_dim": 32,
        "out_dim": 32,
        "align_dim": 32,
        "heads": 4,
        "dropout": 0.05,
        "attn_dropout": 0.05,
        "drop_path": 0.02,
        "kv_reduction": 4,
        "encoder_mode": "cmt",
        "temperature": 0.1,
        "seg_classes": 7,
        "w_seg": 0.2,
        "w_seg_type": 0.1,
        "w_form_align": 0.2,
        "seg_score_bias": 0.0,
        "context_refine": False,
        "context_hidden": 8,
        "context_layers": 3,
        "context_anchor_scale": 80.0,
        "context_max_residual": 2.0,
        "anchor_gate_refine": False,
        "anchor_gate_heads": 4,
        "anchor_gate_layers": 1,
        "anchor_gate_max_weight": 0.75,
        "anchor_gate_init_bias": -3.0,
        "anchor_gate_logit_dampen": 0.0,
        "horizontal_self_refine": False,
        "horizontal_self_heads": 4,
        "horizontal_self_layers": 1,
        "horizontal_self_max_residual": 1.0,
        "horizontal_score_modulate": False,
        "horizontal_score_heads": 4,
        "horizontal_score_layers": 1,
        "horizontal_score_dim": 32,
        "horizontal_score_max_residual": 1.0,
        "gr_causal_score_decode": False,
        "gr_causal_channels": "0,1,2",
        "gr_causal_dim": 48,
        "gr_causal_score_dim": 32,
        "gr_causal_heads": 4,
        "gr_causal_layers": 2,
        "gr_causal_max_residual": 1.0,
    }
    for k, v in defaults.items():
        args.setdefault(k, v)
    return SimpleNamespace(**args)


def load_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    args = _args_from_checkpoint(ckpt)
    model = make_model(args, int(ckpt["h_channels"]), int(ckpt["t_channels"]), device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model, args, ckpt


def register_hooks(model):
    captures: dict[str, torch.Tensor] = {}
    handles = []

    def hook(name):
        def _h(_module, _inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            if torch.is_tensor(output):
                captures[name] = output.detach().cpu()
        return _h

    targets = {
        "h_stem": model.horizontal_encoder.stem,
        "h_block1": model.horizontal_encoder.block1,
        "h_block2": model.horizontal_encoder.block2,
        "t_stem": model.typewell_encoder.stem,
        "t_block1": model.typewell_encoder.block1,
        "t_block2": model.typewell_encoder.block2,
    }
    if getattr(model, "gr_causal_score_decoder", None) is not None:
        targets["gr_causal_stem"] = model.gr_causal_score_decoder.stem
        targets["gr_causal_decoder"] = model.gr_causal_score_decoder.decoder
    if getattr(model, "horizontal_self_refiner", None) is not None:
        targets["horizontal_self_refiner"] = model.horizontal_self_refiner
    if getattr(model, "horizontal_score_modulator", None) is not None:
        targets["horizontal_score_modulator"] = model.horizontal_score_modulator

    for name, module in targets.items():
        handles.append(module.register_forward_hook(hook(name)))
    return captures, handles


def activation_energy(x: torch.Tensor, target_len: int) -> np.ndarray:
    """Return per-position feature energy, resized to target_len."""
    y = x.float()
    if y.ndim == 3 and y.shape[1] < y.shape[2]:  # [B,C,L]
        e = y.pow(2).mean(dim=1, keepdim=True)
    elif y.ndim == 3:  # [B,L,C]
        e = y.pow(2).mean(dim=2).unsqueeze(1)
    else:
        return np.array([], dtype=np.float32)
    if e.shape[-1] != target_len:
        e = F.interpolate(e, size=target_len, mode="linear", align_corners=False)
    out = np.asarray(e[0, 0].cpu().tolist(), dtype=np.float32)
    lo, hi = np.nanpercentile(out, [2, 98])
    return ((out - lo) / max(hi - lo, 1e-6)).clip(0, 1)


def row_entropy(prob: np.ndarray) -> np.ndarray:
    p = np.clip(prob, 1e-12, 1.0)
    ent = -(p * np.log(p)).sum(axis=1) / math.log(max(2, p.shape[1]))
    return ent.astype(np.float32)


def to_numpy_tensor(x: torch.Tensor) -> np.ndarray:
    """Convert tensor to numpy without relying on torch.Tensor.numpy().

    The local Windows torch build can fail to initialize NumPy 2.x. Using
    tolist() is slower but robust enough for these audit-sized tensors.
    """
    return np.asarray(x.detach().cpu().tolist(), dtype=np.float32)


def select_wells(metrics_path: Path, fold: int, data_dir: Path, n_each: int) -> list[str]:
    if metrics_path.exists():
        m = pd.read_csv(metrics_path)
        m = m.replace([np.inf, -np.inf], np.nan).dropna(subset=["rmse_anchor"])
        if len(m) >= 3:
            m = m.sort_values("rmse_anchor")
            easy = m.head(n_each)["well"].tolist()
            hard = m.tail(n_each)["well"].tolist()
            mid_start = max(0, len(m) // 2 - n_each // 2)
            mid = m.iloc[mid_start : mid_start + n_each]["well"].tolist()
            out = []
            for w in easy + mid + hard:
                if w not in out:
                    out.append(w)
            return out
    wells = list_wells(data_dir, "train")
    _, val = fold_wells(wells, 5, fold)
    return val[: max(3, 3 * n_each)]


def plot_audit(
    well: dict,
    out,
    captures: dict[str, torch.Tensor],
    output_path: Path,
    title_suffix: str,
):
    md = well["md"]
    tvt = well["true_tvt"]
    anchor = well["anchor_tvt"]
    eval_mask = well["eval_mask"] & np.isfinite(tvt)
    tt = well["tvt_type"]
    scores = to_numpy_tensor(out["scores"][0].float())
    prob = to_numpy_tensor(out["align_prob"][0].float())
    pred = to_numpy_tensor(out["tvt_hat"][0].float())
    arg_idx = prob.argmax(axis=1)
    arg_tvt = tt[arg_idx]
    max_prob = prob.max(axis=1)
    ent = row_entropy(prob)

    h_norm = activation_energy(out["h_feats"].detach().cpu(), len(md))
    t_norm = activation_energy(out["t_feats"].detach().cpu(), len(tt))
    raw = out.get("raw_scores")
    raw_np = to_numpy_tensor(raw[0].float()) if raw is not None else scores

    n_panels = 6
    fig, axes = plt.subplots(n_panels, 1, figsize=(18, 22), constrained_layout=True)
    fig.suptitle(f"{well['well']} feature extractor audit {title_suffix}", fontsize=16)

    ax = axes[0]
    ax.plot(md, well["horizontal_x"][0], color="0.25", lw=0.8, label="GR_h robust_z")
    ax.plot(md, h_norm * np.nanmax(np.abs(well["horizontal_x"][0])), color="#d62728", lw=1.2, label="h feature energy scaled")
    ax.scatter(md[eval_mask], well["horizontal_x"][0][eval_mask], c=(tvt-anchor)[eval_mask], s=5, cmap="coolwarm", alpha=0.7)
    ax.set_ylabel("GR_h / h energy")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(md, tvt, color="black", lw=1.0, label="TVT true")
    ax.plot(md, anchor, color="#2ca02c", lw=0.9, label="anchor")
    ax.plot(md, pred, color="#1f77b4", lw=0.9, label="expected")
    ax.plot(md, arg_tvt, color="#ff7f0e", lw=0.7, alpha=0.8, label="argmax")
    ax.fill_between(md, np.nanmin(tt), np.nanmax(tt), where=eval_mask, color="0.9", alpha=0.5, label="eval")
    ax.set_ylabel("TVT")
    ax.legend(loc="upper right")

    ax = axes[2]
    im = ax.imshow(
        scores.T,
        aspect="auto",
        origin="lower",
        extent=[float(md.min()), float(md.max()), float(tt.min()), float(tt.max())],
        cmap="viridis",
    )
    ax.plot(md, tvt, color="white", lw=1.0, label="true")
    ax.plot(md, arg_tvt, color="red", lw=0.8, label="argmax")
    ax.set_ylabel("TVT")
    ax.set_title("final similarity logits")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, fraction=0.015)

    ax = axes[3]
    im = ax.imshow(
        raw_np.T,
        aspect="auto",
        origin="lower",
        extent=[float(md.min()), float(md.max()), float(tt.min()), float(tt.max())],
        cmap="viridis",
    )
    ax.plot(md, tvt, color="white", lw=1.0, label="true")
    ax.set_ylabel("TVT")
    ax.set_title("raw q/k similarity before residual branches")
    fig.colorbar(im, ax=ax, fraction=0.015)

    ax = axes[4]
    ax.plot(md, max_prob, color="#9467bd", lw=1.0, label="max probability")
    ax.plot(md, 1 - ent, color="#8c564b", lw=1.0, label="1 - normalized entropy")
    if "gr_causal_score_residual" in out:
        res = to_numpy_tensor(out["gr_causal_score_residual"][0].float())
        res_strength = np.std(res, axis=1)
        qlo, qhi = np.nanpercentile(res_strength, [2, 98])
        res_strength = ((res_strength - qlo) / max(qhi - qlo, 1e-6)).clip(0, 1)
        ax.plot(md, res_strength, color="#e377c2", lw=1.0, label="GR causal residual row-std")
    ax.set_ylabel("concentration")
    ax.legend(loc="upper right")

    ax = axes[5]
    ax.plot(tt, well["typewell_x"][0], color="0.2", lw=0.8, label="GR_t robust_z")
    if len(t_norm):
        ax.plot(tt, t_norm * np.nanmax(np.abs(well["typewell_x"][0])), color="#d62728", lw=1.2, label="t feature energy scaled")
    ax.set_xlabel("TVT typewell")
    ax.set_ylabel("GR_t / t energy")
    ax.legend(loc="upper right")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    rows = []
    for name, ten in captures.items():
        length = len(md) if name.startswith(("h_", "gr_", "horizontal")) else len(tt)
        energy = activation_energy(ten, length)
        if len(energy):
            rows.append(
                {
                    "well": well["well"],
                    "layer": name,
                    "mean_energy": float(np.mean(energy)),
                    "p95_energy": float(np.quantile(energy, 0.95)),
                    "argmax_position": int(np.argmax(energy)),
                    "axis": "MD" if length == len(md) else "TVT",
                }
            )
    return rows


@torch.no_grad()
def inspect_well(model, well: dict, device: torch.device, out_dir: Path, suffix: str):
    captures, handles = register_hooks(model)
    try:
        hx_np, orig_len = pad_sequence_len(well["horizontal_x"], min_len=64, multiple=8)
        anchor_np, _ = pad_sequence_len(well["anchor_tvt"][None], min_len=64, multiple=8)
        hx = tensor(hx_np[None], device)
        tx = tensor(well["typewell_x"][None], device)
        tvt_grid = tensor(well["tvt_type"][None], device)
        anchor = tensor(anchor_np, device)
        out = model(hx, tx, tvt_grid, anchor_tvt=anchor)
        sliced = {}
        for k, v in out.items():
            if torch.is_tensor(v) and v.ndim >= 2 and v.shape[1] == hx.shape[-1]:
                sliced[k] = v[:, :orig_len]
            else:
                sliced[k] = v
        if "scores" in sliced:
            sliced["scores"] = sliced["scores"][:, :orig_len]
        if "align_prob" in sliced:
            sliced["align_prob"] = sliced["align_prob"][:, :orig_len]
        if "raw_scores" in sliced:
            sliced["raw_scores"] = sliced["raw_scores"][:, :orig_len]
        if "gr_causal_score_residual" in sliced:
            sliced["gr_causal_score_residual"] = sliced["gr_causal_score_residual"][:, :orig_len]
        metric_rows = plot_audit(
            well,
            sliced,
            captures,
            out_dir / f"{well['well']}_feature_audit.png",
            suffix,
        )
        return metric_rows
    finally:
        for h in handles:
            h.remove()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/hiformer_feature_audit/cache_npz")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--fold", type=int, default=1)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-each", type=int, default=3)
    p.add_argument("--wells", nargs="*", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.checkpoint, args.out_dir / "inspected_checkpoint.pt")

    model, model_args, ckpt = load_model(args.checkpoint, device)
    wells = args.wells or select_wells(args.metrics, args.fold, args.data_dir, args.n_each)
    all_rows = []
    summary = {
        "checkpoint": str(args.checkpoint),
        "wells": wells,
        "h_channels": ckpt.get("h_channels"),
        "t_channels": ckpt.get("t_channels"),
        "model_args": vars(model_args),
        "h_channel_names": H_CHANNEL_NAMES,
        "t_channel_names": T_CHANNEL_NAMES,
    }
    (args.out_dir / "audit_config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for well_id in wells:
        print(f"[inspect] {well_id}")
        w = load_well(args.data_dir, well_id, "train", args.cache_dir)
        rows = inspect_well(model, w, device, args.out_dir, args.checkpoint.parent.parent.name)
        all_rows.extend(rows)
    pd.DataFrame(all_rows).to_csv(args.out_dir / "feature_energy_summary.csv", index=False)
    print(f"[done] {args.out_dir}")


if __name__ == "__main__":
    main()
