#!/usr/bin/env python3
"""Audit trained ContextualTypewellReader checkpoints.

The goal is to understand failure modes, not to report a single score.
For selected validation wells it exports:
    - GR colored by TVT-anchor,
    - TVT true / anchor / expectation / argmax path,
    - raw emission logits,
    - sequential belief,
    - belief entropy and max probability,
    - horizontal encoder activation energy per block.
"""

from __future__ import annotations

import argparse
import csv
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
from train_contextual_typewell_reader_npz import fold_wells, list_wells, load_npz, nearest_indices  # noqa: E402


def read_csv_rows(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rmse_np(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    mask = mask & np.isfinite(pred) & np.isfinite(true)
    if int(mask.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((pred[mask] - true[mask]) ** 2)))


def choose_eval_crop(w: dict, crop_len: int, mode: str = "middle") -> tuple[int, int]:
    valid = np.flatnonzero(w["eval_mask"] & np.isfinite(w["tvt"]))
    n = w["h_x"].shape[1]
    if len(valid) == 0:
        center = n // 2
    elif mode == "first":
        center = int(valid[min(len(valid) - 1, len(valid) // 5)])
    elif mode == "last":
        center = int(valid[max(0, len(valid) * 4 // 5)])
    else:
        center = int(valid[len(valid) // 2])
    lo = int(np.clip(center - crop_len // 2, 0, max(0, n - crop_len)))
    hi = min(n, lo + crop_len)
    lo = max(0, hi - crop_len)
    return lo, hi


def activation_energy(x: torch.Tensor) -> np.ndarray:
    y = x.detach().float().cpu()
    if y.ndim != 3:
        raise ValueError(tuple(y.shape))
    return y.pow(2).mean(dim=1)[0].sqrt().numpy()


def mass_within(belief: np.ndarray, tvt_type: np.ndarray, true: np.ndarray, tol: float) -> np.ndarray:
    return (belief * (np.abs(tvt_type[None, :] - true[:, None]) <= tol)).sum(axis=1)


@torch.no_grad()
def run_one(model, w: dict, lo: int, hi: int, device: torch.device, sequential: bool) -> dict:
    hx = torch.from_numpy(w["h_x"][:, lo:hi][None]).float().to(device)
    tx = torch.from_numpy(w["t_x"][None]).float().to(device)
    tvt_type = torch.from_numpy(w["tvt_type"]).float().to(device)
    type_mask = torch.from_numpy(np.isfinite(w["tvt_type"])[None]).to(device)
    anchor_idx = nearest_indices(w["anchor"][lo:hi], w["tvt_type"]).astype(np.float32)
    out = model(
        hx,
        tx,
        type_mask=type_mask,
        anchor_index=torch.from_numpy(anchor_idx[None]).float().to(device),
        horizontal_md=torch.from_numpy(w["md"][lo:hi][None]).float().to(device),
        tvt_type=torch.from_numpy(w["tvt_type"][None]).float().to(device),
        sequential=sequential,
        return_activations=True,
    )
    belief = out["belief"][0].detach().float().cpu().numpy()
    emission = out["emission_logits"][0].detach().float().cpu().numpy()
    pred = expectation_from_belief(out["belief"], tvt_type)[0].detach().float().cpu().numpy()
    argmax_idx = np.argmax(belief, axis=1)
    argmax_tvt = w["tvt_type"][argmax_idx]
    ent = -(belief.clip(1e-9) * np.log(belief.clip(1e-9))).sum(axis=1)
    maxp = belief.max(axis=1)
    return {
        "belief": belief,
        "emission": emission,
        "pred": pred,
        "argmax_tvt": argmax_tvt,
        "entropy": ent,
        "maxp": maxp,
        "activations": out["activations"],
    }


def plot_audit(out_path: Path, well: str, w: dict, lo: int, hi: int, result: dict) -> dict:
    md = w["md"][lo:hi]
    gr = w["h_x"][0, lo:hi]
    true = w["tvt"][lo:hi]
    anchor = w["anchor"][lo:hi]
    mask = w["eval_mask"][lo:hi] & np.isfinite(true)
    tvt_type = w["tvt_type"]
    pred = result["pred"]
    argmax_tvt = result["argmax_tvt"]
    belief = result["belief"]
    emission = result["emission"]
    entropy = result["entropy"]
    maxp = result["maxp"]
    m2 = mass_within(belief, tvt_type, true, 2.0)
    m8 = mass_within(belief, tvt_type, true, 8.0)

    metrics = {
        "well": well,
        "lo": int(lo),
        "hi": int(hi),
        "n_eval": int(mask.sum()),
        "rmse_exp": rmse_np(pred, true, mask),
        "rmse_argmax": rmse_np(argmax_tvt, true, mask),
        "anchor_rmse": rmse_np(anchor, true, mask),
        "entropy_mean": float(np.nanmean(entropy[mask])) if int(mask.sum()) else float("nan"),
        "maxp_mean": float(np.nanmean(maxp[mask])) if int(mask.sum()) else float("nan"),
        "mass2_mean": float(np.nanmean(m2[mask])) if int(mask.sum()) else float("nan"),
        "mass8_mean": float(np.nanmean(m8[mask])) if int(mask.sum()) else float("nan"),
    }

    fig, axes = plt.subplots(7, 1, figsize=(17, 17), constrained_layout=True, sharex=False)
    sc = axes[0].scatter(md, gr, c=true - anchor, s=7, cmap="coolwarm", vmin=-30, vmax=30)
    fig.colorbar(sc, ax=axes[0], label="TVT-anchor")
    axes[0].set_title(
        f"{well} | exp={metrics['rmse_exp']:.2f} argmax={metrics['rmse_argmax']:.2f} "
        f"anchor={metrics['anchor_rmse']:.2f}"
    )
    axes[0].set_ylabel("GR_h z")
    axes[1].plot(md, true, color="black", lw=1.1, label="true")
    axes[1].plot(md, anchor, color="0.55", lw=0.9, label="anchor")
    axes[1].plot(md, pred, color="#e45756", lw=0.9, label="expectation")
    axes[1].plot(md, argmax_tvt, color="#4c78a8", lw=0.7, alpha=0.8, label="argmax")
    axes[1].set_ylabel("TVT")
    axes[1].legend(loc="best")
    extent = [float(md[0]), float(md[-1]), float(tvt_type[0]), float(tvt_type[-1])]
    im0 = axes[2].imshow(emission.T, aspect="auto", origin="lower", extent=extent, cmap="viridis")
    fig.colorbar(im0, ax=axes[2], label="emission")
    axes[2].plot(md, true, color="white", lw=0.8)
    axes[2].plot(md, anchor, color="red", lw=0.6)
    axes[2].set_ylabel("TVT")
    axes[2].set_title("Raw emission logits")
    im1 = axes[3].imshow(belief.T, aspect="auto", origin="lower", extent=extent, cmap="magma")
    fig.colorbar(im1, ax=axes[3], label="belief")
    axes[3].plot(md, true, color="white", lw=0.8)
    axes[3].plot(md, anchor, color="cyan", lw=0.6)
    axes[3].set_ylabel("TVT")
    axes[3].set_title("Sequential belief")
    axes[4].plot(md, entropy, color="#f58518", label="entropy")
    axes[4].set_ylabel("entropy")
    ax4 = axes[4].twinx()
    ax4.plot(md, maxp, color="#54a24b", alpha=0.75, label="max prob")
    ax4.set_ylabel("max prob")
    axes[4].set_title("Belief confidence")
    axes[5].plot(md, m2, color="#e45756", label="mass within 2ft")
    axes[5].plot(md, m8, color="#4c78a8", label="mass within 8ft")
    axes[5].set_ylim(-0.02, 1.02)
    axes[5].set_ylabel("prob mass")
    axes[5].legend(loc="best")
    for name in ["h.stem", "h.block1", "h.block2", "h.block3", "h.block4", "h.out"]:
        if name in result["activations"]:
            e = activation_energy(result["activations"][name])
            x = np.linspace(float(md[0]), float(md[-1]), len(e))
            axes[6].plot(x, e, lw=0.8, label=name)
    axes[6].set_ylabel("activation energy")
    axes[6].set_xlabel("MD")
    axes[6].legend(loc="best", ncol=3)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--npz-root", default="data/npz/rogii")
    p.add_argument("--out-dir", default="outputs/contextual_reader_audit")
    p.add_argument("--crop-len", type=int, default=768)
    p.add_argument("--max-wells", type=int, default=12)
    p.add_argument("--device", default="cuda")
    p.add_argument("--sequential", action="store_true")
    p.add_argument("--no-sequential", dest="sequential", action="store_false")
    p.set_defaults(sequential=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ContextualReaderConfig(**ckpt["cfg"])
    model = ContextualTypewellReader(cfg)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing or unexpected:
        print(f"[audit] load_state missing={missing} unexpected={unexpected}")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    train_wells, val_wells = fold_wells(list_wells(Path(args.npz_root), "train"), ckpt["args"]["n_folds"], ckpt["args"]["fold"])
    best_csv = Path(args.checkpoint).with_name("best_val_well_metrics.csv")
    rows = read_csv_rows(best_csv)
    selected: list[str] = []
    if rows:
        rows_sorted = sorted(rows, key=lambda r: float(r["rmse"]) - float(r["anchor_rmse"]), reverse=True)
        selected.extend([r["well"] for r in rows_sorted[: args.max_wells // 2]])
        rows_best = sorted(rows, key=lambda r: float(r["rmse"]) - float(r["anchor_rmse"]))
        selected.extend([r["well"] for r in rows_best[: args.max_wells - len(selected)]])
    else:
        selected = val_wells[: args.max_wells]
    selected = list(dict.fromkeys(selected))[: args.max_wells]

    metric_rows = []
    for well in selected:
        w = load_npz(Path(args.npz_root), well, "train")
        for mode in ["middle"]:
            lo, hi = choose_eval_crop(w, args.crop_len, mode=mode)
            result = run_one(model, w, lo, hi, device, sequential=args.sequential)
            metrics = plot_audit(fig_dir / f"{well}_{mode}_audit.png", well, w, lo, hi, result)
            metrics["mode"] = mode
            metric_rows.append(metrics)
    with (out_dir / "audit_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)
    summary = {
        "checkpoint": str(args.checkpoint),
        "epoch": int(ckpt.get("epoch", -1)),
        "n_wells": len(metric_rows),
        "mean_rmse_exp": float(np.nanmean([r["rmse_exp"] for r in metric_rows])),
        "mean_anchor_rmse": float(np.nanmean([r["anchor_rmse"] for r in metric_rows])),
        "mean_entropy": float(np.nanmean([r["entropy_mean"] for r in metric_rows])),
        "mean_mass2": float(np.nanmean([r["mass2_mean"] for r in metric_rows])),
        "mean_mass8": float(np.nanmean([r["mass8_mean"] for r in metric_rows])),
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[done] wrote {out_dir}")


if __name__ == "__main__":
    main()
