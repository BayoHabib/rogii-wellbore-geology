#!/usr/bin/env python3
"""Visual pre-run audit for the proposed high-resolution CNN backbone.

The model is intentionally untrained here. These figures do not show learned
geological semantics; they verify the architectural behavior before spending
GPU time:

  - sequence length is preserved;
  - activations are not structurally collapsed into smooth low-frequency bands;
  - high-resolution CNN blocks keep local variation better than the original
    CMT downsample+upsample backbone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "runpod_stage_hiformer"
if str(STAGE) not in sys.path:
    sys.path.insert(0, str(STAGE))

from models.geology_informed_hiformer import GIHiFormerConfig, make_backbone_1d  # noqa: E402
from train_hiformer_gr_typewell_oof import load_well, tensor  # noqa: E402


DEFAULT_WELLS = ["543198e8", "0a57a29c", "f88ddb26", "283269ac"]


def to_np(x: torch.Tensor) -> np.ndarray:
    return np.asarray(x.detach().cpu().tolist(), dtype=np.float32)


def robust_scale(x: np.ndarray) -> np.ndarray:
    lo, hi = np.nanpercentile(x, [2, 98])
    return ((x - lo) / max(hi - lo, 1e-6)).clip(0, 1)


def capture_backbone(backbone, x: torch.Tensor):
    captures = {}
    handles = []

    def hook(name):
        def _h(_m, _inp, out):
            if torch.is_tensor(out):
                captures[name] = out.detach().cpu()
        return _h

    for name in ["stem", "block1", "block2", "out_proj"]:
        if hasattr(backbone, name):
            handles.append(getattr(backbone, name).register_forward_hook(hook(name)))
    try:
        with torch.no_grad():
            out = backbone(x, output_len=x.shape[-1])
        captures["final_feats"] = out.detach().cpu()  # [B,L,D]
    finally:
        for h in handles:
            h.remove()
    return captures


def activation_energy(arr: torch.Tensor, target_len: int) -> np.ndarray:
    x = arr.float()
    if x.ndim == 3 and x.shape[1] <= x.shape[2]:  # [B,C,L]
        e = x.pow(2).mean(dim=1, keepdim=True)
    elif x.ndim == 3:  # [B,L,C]
        e = x.pow(2).mean(dim=2).unsqueeze(1)
    else:
        return np.zeros(target_len, dtype=np.float32)
    if e.shape[-1] != target_len:
        e = F.interpolate(e, size=target_len, mode="linear", align_corners=False)
    return robust_scale(to_np(e[0, 0]))


def channel_heatmap(arr: torch.Tensor, target_len: int, max_channels: int = 32) -> np.ndarray:
    x = arr.float()
    if x.ndim == 3 and x.shape[1] <= x.shape[2]:  # [B,C,L]
        y = x[0, :max_channels]
    elif x.ndim == 3:  # [B,L,C]
        y = x[0].transpose(0, 1)[:max_channels]
    else:
        return np.zeros((1, target_len), dtype=np.float32)
    if y.shape[-1] != target_len:
        y = F.interpolate(y[None], size=target_len, mode="linear", align_corners=False)[0]
    a = to_np(y)
    med = np.nanmedian(a, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(a - med), axis=1, keepdims=True)
    z = (a - med) / np.maximum(1.4826 * mad, 1e-6)
    return np.clip(z, -4, 4)


def roughness(y: np.ndarray) -> float:
    if len(y) < 3:
        return float("nan")
    return float(np.nanmean(np.abs(np.diff(y, n=2))))


def plot_well(well: dict, high, cmt, out_path: Path):
    md = well["md"]
    gr = well["horizontal_x"][0]
    true = well["true_tvt"]
    anchor = well["anchor_tvt"]
    eval_mask = well["eval_mask"] & np.isfinite(true)
    layers = ["stem", "block1", "block2", "final_feats"]

    fig, axes = plt.subplots(8, 1, figsize=(18, 24), constrained_layout=True)
    fig.suptitle(f"{well['well']} pre-run CNN block audit (untrained)", fontsize=16)

    ax = axes[0]
    ax.plot(md, gr, color="0.2", lw=0.8, label="GR_h robust_z")
    ax.scatter(md[eval_mask], gr[eval_mask], c=(true - anchor)[eval_mask], cmap="coolwarm", s=5, alpha=0.75)
    ax.set_ylabel("GR_h")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(md, true, color="black", lw=1.0, label="TVT true")
    ax.plot(md, anchor, color="#2ca02c", lw=0.8, label="anchor")
    ax.set_ylabel("TVT")
    ax.legend(loc="upper right")

    ax = axes[2]
    for name in layers:
        if name in high:
            ax.plot(md, activation_energy(high[name], len(md)), lw=1.0, label=f"highres {name}")
    ax.set_ylabel("energy")
    ax.set_title("HighRes CNN block activation energy")
    ax.legend(loc="upper right", ncol=4)

    ax = axes[3]
    for name in layers:
        if name in cmt:
            ax.plot(md, activation_energy(cmt[name], len(md)), lw=1.0, label=f"CMT {name}")
    ax.set_ylabel("energy")
    ax.set_title("Original CMT block activation energy")
    ax.legend(loc="upper right", ncol=4)

    for ax, captures, name, title in [
        (axes[4], high, "stem", "HighRes stem channels"),
        (axes[5], high, "block1", "HighRes multi-kernel block channels"),
        (axes[6], high, "block2", "HighRes dilated block channels"),
        (axes[7], cmt, "block2", "CMT block2 channels after pooling path"),
    ]:
        if name in captures:
            hm = channel_heatmap(captures[name], len(md), max_channels=32)
            im = ax.imshow(
                hm,
                aspect="auto",
                origin="lower",
                extent=[float(md.min()), float(md.max()), 0, hm.shape[0]],
                cmap="coolwarm",
                vmin=-4,
                vmax=4,
            )
            ax.set_title(title)
            ax.set_ylabel("channel")
            fig.colorbar(im, ax=ax, fraction=0.015)
    axes[-1].set_xlabel("MD")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    rows = []
    for family, captures in [("highres", high), ("cmt", cmt)]:
        for name in layers:
            if name not in captures:
                continue
            e = activation_energy(captures[name], len(md))
            rows.append(
                {
                    "well": well["well"],
                    "family": family,
                    "layer": name,
                    "mean_energy": float(np.mean(e)),
                    "p95_energy": float(np.quantile(e, 0.95)),
                    "roughness_energy": roughness(e),
                }
            )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--cache-dir", type=Path, default=ROOT / "outputs/highres_cnn_pre_run/cache_npz")
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs/highres_cnn_pre_run/block_audit")
    p.add_argument("--wells", nargs="*", default=DEFAULT_WELLS)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    hcfg_high = GIHiFormerConfig(
        in_channels=7,
        embed_dim=32,
        out_dim=32,
        num_heads=4,
        kv_reduction=1,
        encoder_mode="highres_cnn",
    )
    hcfg_cmt = GIHiFormerConfig(
        in_channels=7,
        embed_dim=32,
        out_dim=32,
        num_heads=4,
        kv_reduction=4,
        encoder_mode="cmt",
    )
    high = make_backbone_1d(hcfg_high).to(device).eval()
    cmt = make_backbone_1d(hcfg_cmt).to(device).eval()

    all_rows = []
    for well_id in args.wells:
        print(f"[pre-run inspect] {well_id}")
        w = load_well(args.data_dir, well_id, "train", args.cache_dir)
        x = tensor(w["horizontal_x"][None], device)
        high_cap = capture_backbone(high, x)
        cmt_cap = capture_backbone(cmt, x)
        rows = plot_well(w, high_cap, cmt_cap, args.out_dir / f"{well_id}_cnn_blocks_pre_run.png")
        all_rows.extend(rows)
    pd = __import__("pandas")
    pd.DataFrame(all_rows).to_csv(args.out_dir / "block_energy_summary.csv", index=False)
    print(f"[done] {args.out_dir}")


if __name__ == "__main__":
    main()
