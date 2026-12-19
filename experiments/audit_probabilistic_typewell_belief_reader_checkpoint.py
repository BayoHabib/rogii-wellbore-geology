#!/usr/bin/env python3
"""Audit ProbabilisticTypewellBeliefReader checkpoints.

Exports per-well figures for the current belief-filter formulation:
    - GR_h colored by TVT-anchor,
    - true/anchor/expectation/argmax TVT paths,
    - transition prior logits,
    - gated Typewell evidence logits,
    - final sequential belief,
    - entropy / max probability / mass near truth / evidence gate,
    - learned transition shift and sigma,
    - encoder activation energies.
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

from models.probabilistic_typewell_belief_reader import (  # noqa: E402
    ProbabilisticReaderConfig,
    ProbabilisticTypewellBeliefReader,
    expectation_from_belief,
)
from train_probabilistic_typewell_belief_reader_npz import fold_wells, list_wells, load_npz  # noqa: E402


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


def choose_eval_crop(w: dict, crop_len: int, mode: str) -> tuple[int, int]:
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
def run_one(model: ProbabilisticTypewellBeliefReader, w: dict, lo: int, hi: int, device: torch.device) -> dict:
    hx = torch.from_numpy(w["h_x"][:, lo:hi][None]).float().to(device)
    tx = torch.from_numpy(w["t_x"][None]).float().to(device)
    tvt_type = torch.from_numpy(w["tvt_type"][None]).float().to(device)
    type_mask = torch.from_numpy(np.isfinite(w["tvt_type"])[None]).to(device)
    md = torch.from_numpy(w["md"][lo:hi][None]).float().to(device)
    anchor = torch.from_numpy(w["anchor"][lo:hi][None]).float().to(device)
    out = model(hx, tx, tvt_type, md, type_mask=type_mask, anchor_tvt=anchor, return_activations=True)
    belief = out["belief"][0].detach().float().cpu().numpy()
    prior = out["prior_logits"][0].detach().float().cpu().numpy()
    evidence = out["evidence_logits"][0].detach().float().cpu().numpy()
    gate = out["evidence_weight"][0].detach().float().cpu().numpy()
    pred = expectation_from_belief(out["belief"], tvt_type)[0].detach().float().cpu().numpy()
    argmax_tvt = w["tvt_type"][np.argmax(belief, axis=1)]
    entropy = -(belief.clip(1e-9) * np.log(belief.clip(1e-9))).sum(axis=1)
    maxp = belief.max(axis=1)
    return {
        "belief": belief,
        "prior": prior,
        "evidence": evidence,
        "gated_evidence": evidence * gate[:, None],
        "gate": gate,
        "pred": pred,
        "argmax_tvt": argmax_tvt,
        "entropy": entropy,
        "maxp": maxp,
        "shift": out["transition_shift_ft_per_md"][0].detach().float().cpu().numpy(),
        "sigma": out["transition_sigma_ft"][0].detach().float().cpu().numpy(),
        "activations": out["activations"],
    }


def plot_audit(out_path: Path, well: str, w: dict, lo: int, hi: int, result: dict) -> dict:
    md = w["md"][lo:hi]
    gr = w["h_x"][0, lo:hi]
    true = w["tvt"][lo:hi]
    anchor = w["anchor"][lo:hi]
    mask = w["eval_mask"][lo:hi] & np.isfinite(true)
    tvt_type = w["tvt_type"]
    belief = result["belief"]
    pred = result["pred"]
    argmax_tvt = result["argmax_tvt"]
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
        "mass2_mean": float(np.nanmean(m2[mask])) if int(mask.sum()) else float("nan"),
        "mass8_mean": float(np.nanmean(m8[mask])) if int(mask.sum()) else float("nan"),
        "entropy_mean": float(np.nanmean(result["entropy"][mask])) if int(mask.sum()) else float("nan"),
        "gate_mean": float(np.nanmean(result["gate"][mask])) if int(mask.sum()) else float("nan"),
    }

    fig, axes = plt.subplots(9, 1, figsize=(18, 24), constrained_layout=True)
    sc = axes[0].scatter(md, gr, c=true - anchor, s=7, cmap="coolwarm", vmin=-30, vmax=30)
    fig.colorbar(sc, ax=axes[0], label="TVT-anchor")
    axes[0].set_title(
        f"{well} | exp={metrics['rmse_exp']:.2f} argmax={metrics['rmse_argmax']:.2f} "
        f"anchor={metrics['anchor_rmse']:.2f} mass8={metrics['mass8_mean']:.3f}"
    )
    axes[0].set_ylabel("GR_h z")

    axes[1].plot(md, true, color="black", lw=1.1, label="true")
    axes[1].plot(md, anchor, color="0.55", lw=0.9, label="anchor")
    axes[1].plot(md, pred, color="#e45756", lw=0.95, label="belief expectation")
    axes[1].plot(md, argmax_tvt, color="#4c78a8", lw=0.65, alpha=0.85, label="belief argmax")
    axes[1].set_ylabel("TVT")
    axes[1].legend(loc="best")

    extent = [float(md[0]), float(md[-1]), float(tvt_type[0]), float(tvt_type[-1])]
    for ax, arr, title, cmap in [
        (axes[2], result["prior"], "Transition prior logits", "viridis"),
        (axes[3], result["evidence"], "Raw Typewell evidence logits", "viridis"),
        (axes[4], result["gated_evidence"], "Gate-weighted evidence logits", "viridis"),
        (axes[5], belief, "Final sequential belief", "magma"),
    ]:
        im = ax.imshow(arr.T, aspect="auto", origin="lower", extent=extent, cmap=cmap)
        fig.colorbar(im, ax=ax)
        ax.plot(md, true, color="white", lw=0.8)
        ax.plot(md, anchor, color="cyan" if title.startswith("Final") else "red", lw=0.55)
        ax.set_ylabel("TVT")
        ax.set_title(title)

    axes[6].plot(md, result["entropy"], color="#f58518", label="entropy")
    axes[6].plot(md, result["maxp"], color="#54a24b", label="max prob")
    axes[6].plot(md, m2, color="#e45756", label="mass within 2ft")
    axes[6].plot(md, m8, color="#4c78a8", label="mass within 8ft")
    axes[6].plot(md, result["gate"], color="#b279a2", label="evidence gate")
    axes[6].set_ylim(-0.03, max(1.05, float(np.nanmax(result["entropy"])) * 1.05))
    axes[6].legend(loc="best", ncol=3)
    axes[6].set_title("Belief confidence and evidence usage")

    axes[7].plot(md, result["shift"], color="#e45756", label="shift ft/MD")
    axes[7].set_ylabel("shift")
    ax7 = axes[7].twinx()
    ax7.plot(md, result["sigma"], color="#4c78a8", label="sigma ft", alpha=0.85)
    ax7.set_ylabel("sigma")
    axes[7].set_title("Learned transition parameters")

    for name in [
        "h.stem",
        "h.block1",
        "h.block2",
        "h.block3",
        "h.block4",
        "h.out",
        "h.self_attention_out",
        "h.self_attention_delta",
        "t.stem",
        "t.block1",
        "t.out",
    ]:
        if name in result["activations"]:
            e = activation_energy(result["activations"][name])
            x = np.linspace(float(md[0]), float(md[-1]), len(e))
            axes[8].plot(x, e, lw=0.75, label=name)
    axes[8].set_ylabel("activation energy")
    axes[8].set_xlabel("MD")
    axes[8].legend(loc="best", ncol=4)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--npz-root", default="data/npz/rogii")
    p.add_argument("--out-dir", default="outputs/probabilistic_reader_audit")
    p.add_argument("--crop-len", type=int, default=768)
    p.add_argument("--max-wells", type=int, default=16)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    cfg = ProbabilisticReaderConfig(**ckpt["cfg"])
    model = ProbabilisticTypewellBeliefReader(cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    wells = list_wells(Path(args.npz_root), "train")
    _, val_wells = fold_wells(wells, ckpt["args"]["n_folds"], ckpt["args"]["fold"])
    rows = read_csv_rows(Path(args.checkpoint).with_name("best_val_well_metrics.csv"))
    if rows:
        rows_by_delta_bad = sorted(rows, key=lambda r: float(r["rmse"]) - float(r["anchor_rmse"]), reverse=True)
        rows_by_delta_good = sorted(rows, key=lambda r: float(r["rmse"]) - float(r["anchor_rmse"]))
        rows_by_abs_good = sorted(rows, key=lambda r: float(r["rmse"]))
        selected = [r["well"] for r in rows_by_delta_bad[: args.max_wells // 3]]
        selected += [r["well"] for r in rows_by_delta_good[: args.max_wells // 3]]
        selected += [r["well"] for r in rows_by_abs_good[: args.max_wells - len(selected)]]
    else:
        selected = val_wells[: args.max_wells]
    selected = list(dict.fromkeys(selected))[: args.max_wells]

    metric_rows = []
    for well in selected:
        w = load_npz(Path(args.npz_root), well, "train")
        lo, hi = choose_eval_crop(w, args.crop_len, "middle")
        result = run_one(model, w, lo, hi, device)
        metrics = plot_audit(fig_dir / f"{well}_audit.png", well, w, lo, hi, result)
        metric_rows.append(metrics)
        np.savez_compressed(
            out_dir / f"{well}_belief_arrays.npz",
            md=w["md"][lo:hi],
            tvt_true=w["tvt"][lo:hi],
            tvt_anchor=w["anchor"][lo:hi],
            tvt_type=w["tvt_type"],
            pred=result["pred"],
            argmax_tvt=result["argmax_tvt"],
            belief=result["belief"].astype(np.float32),
            prior=result["prior"].astype(np.float32),
            evidence=result["evidence"].astype(np.float32),
            gate=result["gate"].astype(np.float32),
            shift=result["shift"].astype(np.float32),
            sigma=result["sigma"].astype(np.float32),
        )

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
        "mean_mass8": float(np.nanmean([r["mass8_mean"] for r in metric_rows])),
        "figures": str(fig_dir),
    }
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
