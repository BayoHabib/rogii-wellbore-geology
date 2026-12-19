#!/usr/bin/env python3
"""Smoke and audit for ContextualTypewellReader.

This is deliberately small. It verifies the model wiring on real wells before
any training code is introduced.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runpod_stage_hiformer"))

from models.contextual_typewell_reader import (  # noqa: E402
    ContextualReaderConfig,
    ContextualTypewellReader,
    expectation_from_belief,
)
from train_hiformer_gr_typewell_oof import list_wells, load_well  # noqa: E402


def nearest_indices(values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    idx = np.searchsorted(grid, values)
    idx = np.clip(idx, 1, len(grid) - 1)
    left = grid[idx - 1]
    right = grid[idx]
    return np.where(np.abs(values - left) <= np.abs(values - right), idx - 1, idx).astype(np.int64)


def choose_crop(mask: np.ndarray, length: int) -> tuple[int, int]:
    valid = np.flatnonzero(mask)
    if len(valid) == 0:
        return 0, min(length, len(mask))
    center = int(valid[len(valid) // 2])
    lo = max(0, center - length // 2)
    hi = min(len(mask), lo + length)
    lo = max(0, hi - length)
    return lo, hi


def activation_energy(x: torch.Tensor) -> np.ndarray:
    # x can be [B, C, L] from encoder activations.
    y = x.detach().float().cpu()
    if y.ndim == 3:
        return y.pow(2).mean(dim=1)[0].sqrt().numpy()
    raise ValueError(tuple(y.shape))


def plot_audit(
    out_path: Path,
    well: str,
    md: np.ndarray,
    gr: np.ndarray,
    tvt_true: np.ndarray,
    anchor_tvt: np.ndarray,
    tvt_pred: np.ndarray,
    tvt_type: np.ndarray,
    belief: np.ndarray,
    emission: np.ndarray,
    activations: dict[str, torch.Tensor],
) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(16, 12), constrained_layout=True)
    axes[0].scatter(md, gr, c=tvt_true - anchor_tvt, s=8, cmap="coolwarm", vmin=-30, vmax=30)
    axes[0].set_title(f"{well} ContextualTypewellReader smoke")
    axes[0].set_ylabel("GR_h")
    axes[1].plot(md, tvt_true, color="black", lw=1.0, label="TVT true")
    axes[1].plot(md, anchor_tvt, color="0.6", lw=0.9, label="anchor")
    axes[1].plot(md, tvt_pred, color="#e45756", lw=0.9, label="belief expectation")
    axes[1].set_ylabel("TVT")
    axes[1].legend(loc="best")
    im0 = axes[2].imshow(
        emission.T,
        aspect="auto",
        origin="lower",
        extent=[float(md[0]), float(md[-1]), float(tvt_type[0]), float(tvt_type[-1])],
        cmap="viridis",
    )
    fig.colorbar(im0, ax=axes[2], label="emission")
    axes[2].plot(md, tvt_true, color="white", lw=0.8, label="true")
    axes[2].plot(md, anchor_tvt, color="red", lw=0.6, alpha=0.8, label="anchor")
    axes[2].set_ylabel("TVT typewell")
    axes[2].set_title("Raw emission logits")
    im1 = axes[3].imshow(
        belief.T,
        aspect="auto",
        origin="lower",
        extent=[float(md[0]), float(md[-1]), float(tvt_type[0]), float(tvt_type[-1])],
        cmap="magma",
    )
    fig.colorbar(im1, ax=axes[3], label="belief")
    axes[3].plot(md, tvt_true, color="white", lw=0.8)
    axes[3].plot(md, anchor_tvt, color="cyan", lw=0.6, alpha=0.8)
    axes[3].set_ylabel("TVT typewell")
    axes[3].set_title("Sequential belief")
    for name in ["h.stem", "h.block1", "h.block2", "h.block3", "h.block4", "h.out"]:
        if name in activations:
            e = activation_energy(activations[name])
            x = np.linspace(float(md[0]), float(md[-1]), len(e))
            axes[4].plot(x, e, lw=0.8, label=name)
    axes[4].set_xlabel("MD")
    axes[4].set_ylabel("activation energy")
    axes[4].legend(loc="best", ncol=3)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--out-dir", default="outputs/contextual_typewell_reader_smoke")
    p.add_argument("--well", default="")
    p.add_argument("--h-len", type=int, default=384)
    p.add_argument("--t-len", type=int, default=768)
    p.add_argument("--hidden", type=int, default=48)
    p.add_argument("--seed", type=int, default=123)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = list_wells(data_dir, split="train")
    well = args.well or wells[0]
    w = load_well(data_dir, well, split="train")

    eval_mask = w["eval_mask"].astype(bool)
    h_lo, h_hi = choose_crop(eval_mask, args.h_len)
    t_len = len(w["tvt_type"])
    anchor_center = float(np.nanmedian(w["anchor_tvt"][h_lo:h_hi]))
    t_center = int(nearest_indices(np.asarray([anchor_center], dtype=np.float32), w["tvt_type"])[0])
    t_lo = max(0, t_center - args.t_len // 2)
    t_hi = min(t_len, t_lo + args.t_len)
    t_lo = max(0, t_hi - args.t_len)

    hx = w["horizontal_x"][:3, h_lo:h_hi]
    tx = w["typewell_x"][:3, t_lo:t_hi]
    tvt_type = w["tvt_type"][t_lo:t_hi]
    anchor = w["anchor_tvt"][h_lo:h_hi]
    tvt_true = w["true_tvt"][h_lo:h_hi]
    md = w["md"][h_lo:h_hi]
    gr = w["horizontal_x"][0, h_lo:h_hi]
    anchor_idx = nearest_indices(anchor, tvt_type)

    model = ContextualTypewellReader(
        ContextualReaderConfig(h_in=3, t_in=3, hidden=args.hidden, n_blocks=4)
    )
    model.eval()
    with torch.no_grad():
        out = model(
            torch.from_numpy(hx[None]).float(),
            torch.from_numpy(tx[None]).float(),
            type_mask=torch.from_numpy(np.isfinite(tvt_type)[None]),
            anchor_index=torch.from_numpy(anchor_idx[None]).float(),
            sequential=True,
            return_activations=True,
        )
        out_nonseq = model(
            torch.from_numpy(hx[None]).float(),
            torch.from_numpy(tx[None]).float(),
            type_mask=torch.from_numpy(np.isfinite(tvt_type)[None]),
            anchor_index=torch.from_numpy(anchor_idx[None]).float(),
            sequential=False,
            return_activations=False,
        )
        belief = out["belief"]
        pred = expectation_from_belief(belief, torch.from_numpy(tvt_type).float())

    checks = {
        "well": well,
        "horizontal_shape": list(hx.shape),
        "typewell_shape": list(tx.shape),
        "emission_shape": list(out["emission_logits"].shape),
        "belief_shape": list(belief.shape),
        "belief_sum_min": float(belief.sum(dim=-1).min().item()),
        "belief_sum_max": float(belief.sum(dim=-1).max().item()),
        "belief_nan_count": int(torch.isnan(belief).sum().item()),
        "nonseq_belief_sum_min": float(out_nonseq["belief"].sum(dim=-1).min().item()),
        "nonseq_belief_sum_max": float(out_nonseq["belief"].sum(dim=-1).max().item()),
        "activation_keys": sorted(list(out["activations"].keys())),
    }
    (out_dir / "smoke_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    plot_audit(
        out_dir / f"{well}_contextual_reader_smoke.png",
        well,
        md,
        gr,
        tvt_true,
        anchor,
        pred[0].cpu().numpy(),
        tvt_type,
        belief[0].cpu().numpy(),
        out["emission_logits"][0].cpu().numpy(),
        out["activations"],
    )
    print(json.dumps(checks, indent=2))
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
