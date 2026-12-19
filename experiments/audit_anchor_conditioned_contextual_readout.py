#!/usr/bin/env python3
"""Audit an anchor-conditioned contextual TVT readout on frozen denoiser output."""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath

from experiments.train_contextual_typewell_matcher import (  # noqa: E402
    FrozenPhysicalDenoiser,
    make_dataset,
    move_batch,
)
from models.canonical_signal_data import (  # noqa: E402
    split_real_well_typewell_grouped_fold,
)
from models.contextual_typewell_candidates import (  # noqa: E402
    chunked_patch_rerank,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--well-ids", nargs="+", required=True)
    parser.add_argument("--anchor-radius-ft", type=float, default=50.0)
    parser.add_argument("--patch-radius-ft", type=float, default=100.0)
    parser.add_argument("--patch-step-ft", type=float, default=12.5)
    parser.add_argument("--derivative-weight", type=float, default=0.25)
    parser.add_argument("--latent-weight", type=float, default=0.10)
    parser.add_argument("--candidate-chunk-size", type=int, default=8)
    parser.add_argument("--window-batch-size", type=int, default=1)
    parser.add_argument("--evaluation-step-ft", type=float, default=4.0)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def anchor_tvt_curve(
    tvt_grid: torch.Tensor,
    visible_position: torch.Tensor,
    visible_mask: torch.Tensor,
) -> torch.Tensor:
    """Build the MD-indexed reference curve and hold its last visible value."""
    batch, steps = visible_position.shape
    indices = torch.arange(tvt_grid.shape[1], device=tvt_grid.device)[None].expand(batch, -1)
    left = visible_position.floor().long().clamp(0, tvt_grid.shape[1] - 1)
    right = (left + 1).clamp_max(tvt_grid.shape[1] - 1)
    fraction = visible_position - left.to(visible_position.dtype)
    visible_tvt = torch.gather(tvt_grid, 1, left) + fraction * (
        torch.gather(tvt_grid, 1, right) - torch.gather(tvt_grid, 1, left)
    )
    positions = torch.arange(steps, device=tvt_grid.device)[None].expand(batch, -1)
    last = positions.masked_fill(~visible_mask.bool(), -1).cummax(dim=1).values.clamp_min(0)
    curve = torch.gather(visible_tvt, 1, last)
    first = positions.masked_fill(~visible_mask.bool(), steps).amin(dim=1)
    first_value = visible_tvt[torch.arange(batch, device=tvt_grid.device), first]
    curve = torch.where(last >= first[:, None], curve, first_value[:, None])
    return curve


def local_anchor_candidates(
    tvt_grid: torch.Tensor,
    anchor_tvt: torch.Tensor,
    radius_ft: float,
) -> dict[str, torch.Tensor]:
    spacing = (tvt_grid[:, 1:] - tvt_grid[:, :-1]).median(dim=1).values
    count = min(
        tvt_grid.shape[1],
        max(3, int(math.ceil(2.0 * float(radius_ft) / float(spacing.min().item()))) + 1),
    )
    distance = (tvt_grid[:, None, :] - anchor_tvt[:, :, None]).abs()
    local_distance, index = torch.topk(distance, count, dim=-1, largest=False, sorted=True)
    expanded_tvt = tvt_grid[:, None, :].expand(-1, anchor_tvt.shape[1], -1)
    return {
        "candidate_index": index,
        "candidate_tvt": torch.gather(expanded_tvt, 2, index),
        "anchor_distance": local_distance,
    }


def metrics(
    score: torch.Tensor,
    candidates: torch.Tensor,
    truth: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    order = score.argsort(dim=-1, descending=True)
    ordered = torch.gather(candidates, 2, order)
    error = (ordered - truth[:, :, None]).abs()
    count = int(mask.sum().item())
    result = {
        "count": count,
        "map_rmse_ft": math.sqrt(float((error[..., 0].square() * mask).sum().item()) / max(count, 1)),
    }
    for top_k in (1, 5, 20, 64):
        nearest = error[..., : min(top_k, error.shape[-1])].amin(dim=-1)
        for tolerance in (1.0, 2.0, 5.0):
            result[f"r{top_k}_{int(tolerance)}"] = float(
                ((nearest <= tolerance) & mask).sum().item()
            ) / max(count, 1)
    return result


def candidate_map(score: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    index = score.argmax(dim=-1, keepdim=True)
    return torch.gather(candidates, 2, index).squeeze(-1)


def plot_case(record: dict[str, object], destination: Path) -> None:
    md = np.asarray(record["md"])
    future = np.asarray(record["future"], dtype=bool)
    figure, axes = plt.subplots(4, 1, figsize=(17, 13), sharex=True)
    axes[0].plot(md, record["observed_gr"], color="0.65", lw=0.7, label="GR_h observe")
    axes[0].plot(md, record["predicted_gr"], color="#00798c", lw=1.0, label="GR_recon")
    axes[0].plot(md, record["clean_gr"], color="black", lw=0.8, alpha=0.8, label="GR_clean oracle")
    axes[0].legend(ncol=3)
    axes[0].set_ylabel("GR robuste-z")

    axes[1].plot(md, record["true_tvt"], color="black", lw=1.2, label="TVT vrai")
    axes[1].plot(md, record["anchor_tvt"], color="#d1495b", lw=1.0, label="TVT anchor(MD)")
    axes[1].plot(md, record["latent_map"], color="#6a4c93", lw=0.75, alpha=0.8, label="latent MAP")
    axes[1].plot(md, record["scalar_map"], color="#f4a261", lw=0.75, alpha=0.8, label="lecture ponctuelle")
    axes[1].plot(md, record["context_map"], color="#00798c", lw=1.0, label="lecture segment")
    axes[1].legend(ncol=5)
    axes[1].set_ylabel("TVT (ft)")

    truth = np.asarray(record["true_tvt"])
    for key, color, label in (
        ("latent_map", "#6a4c93", "latent"),
        ("scalar_map", "#f4a261", "ponctuel"),
        ("context_map", "#00798c", "segment"),
    ):
        axes[2].plot(md[future], np.asarray(record[key])[future] - truth[future], color=color, lw=0.8, label=label)
    axes[2].axhline(0.0, color="black", lw=0.7)
    axes[2].set_ylabel("Erreur TVT (ft)")
    axes[2].legend(ncol=3)

    candidates = np.asarray(record["context_candidates"])
    score = np.asarray(record["context_score"])
    order = np.argsort(-score, axis=-1)[:, : min(20, score.shape[-1])]
    top = np.take_along_axis(candidates, order, axis=-1)
    for rank in range(top.shape[1]):
        axes[3].scatter(md[future], top[future, rank], s=2, alpha=0.12, color="#00798c")
    axes[3].plot(md[future], truth[future], color="black", lw=1.1)
    axes[3].plot(md[future], np.asarray(record["anchor_tvt"])[future], color="#d1495b", lw=0.8)
    axes[3].set_ylabel("Top-20 TVT")
    axes[3].set_xlabel("MD (ft)")
    figure.suptitle(str(record["title"]))
    figure.tight_layout()
    figure.savefig(destination, dpi=160)
    plt.close(figure)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    denoiser = FrozenPhysicalDenoiser(args.checkpoint, device)
    denoiser.training_args["validation_window_batch_size"] = int(args.window_batch_size)
    train_args = denoiser.training_args
    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation = split_real_well_typewell_grouped_fold(
        paths,
        int(train_args["fold"]),
        int(train_args["n_folds"]),
        int(train_args.get("split_seed", train_args["seed"])),
    )
    requested = set(args.well_ids)
    validation = [path for path in validation if path.stem in requested]
    missing = requested - {path.stem for path in validation}
    if missing:
        raise ValueError(f"wells absent from validation fold: {sorted(missing)}")
    dataset = make_dataset(argparse.Namespace(**train_args), validation, False)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    offsets = torch.arange(
        -float(args.patch_radius_ft),
        float(args.patch_radius_ft) + 0.5 * float(args.patch_step_ft),
        float(args.patch_step_ft),
        device=device,
    )
    rates = torch.tensor(
        (-0.10, -0.075, -0.05, -0.035, -0.025, -0.015, 0.0,
         0.015, 0.025, 0.035, 0.05, 0.075, 0.10),
        device=device,
    )
    rows = []
    for raw in loader:
        batch = move_batch(raw, device)
        output = denoiser.reconstruct(batch, device, return_probabilities=True)
        predicted_full = output["predicted_gr"].float()
        probability_full = output["probabilities"].float().clamp_min(1.0e-10)
        anchor_full = anchor_tvt_curve(
            batch["tvt_grid"], batch["visible_position"], batch["visible_mask"]
        )
        native_step = float((batch["md"][:, 1:] - batch["md"][:, :-1]).median().item())
        stride = max(1, int(round(float(args.evaluation_step_ft) / native_step)))
        selection = slice(None, None, stride)
        predicted = predicted_full[:, selection]
        probability = probability_full[:, selection]
        anchor = anchor_full[:, selection]
        md = batch["md"][:, selection]
        true_tvt = batch["true_tvt"][:, selection]
        future = batch["future_mask"][:, selection].bool()
        observed_gr = batch["h_gr"][:, selection]
        clean_gr = batch["clean_gr"][:, selection]
        local = local_anchor_candidates(batch["tvt_grid"], anchor, args.anchor_radius_ft)
        local["scalar_mismatch"] = torch.gather(
            (predicted[:, :, None] - batch["t_gr"][:, None, :]).abs(),
            2,
            local["candidate_index"],
        )
        contextual = chunked_patch_rerank(
            predicted,
            md,
            batch["t_gr"],
            batch["tvt_grid"],
            local,
            rates,
            offsets,
            keep_k=local["candidate_tvt"].shape[-1],
            candidate_chunk_size=args.candidate_chunk_size,
            derivative_weight=args.derivative_weight,
            rates_per_candidate=1,
        )
        latent_score = probability.log()
        scalar_score = -local["scalar_mismatch"]
        context_score = -contextual["patch_cost"]
        gathered_latent = torch.gather(latent_score, 2, contextual["candidate_index"])
        finite_cost = contextual["patch_cost"].isfinite()
        scale = contextual["patch_cost"].masked_fill(~finite_cost, float("nan")).nanmedian().clamp_min(1.0e-3)
        fused_score = context_score / scale + float(args.latent_weight) * gathered_latent
        families = {
            "latent": (latent_score, batch["tvt_grid"][:, None, :].expand_as(latent_score)),
            "scalar_anchor": (scalar_score, local["candidate_tvt"]),
            "context_anchor": (context_score, contextual["candidate_tvt"]),
            "context_anchor_fused": (fused_score, contextual["candidate_tvt"]),
        }
        family_metrics = {
            name: metrics(score, candidates, true_tvt, future)
            for name, (score, candidates) in families.items()
        }
        well = str(batch["well_id"][0])
        row = {"well_id": well, **{f"{name}_{key}": value for name, values in family_metrics.items() for key, value in values.items()}}
        rows.append(row)
        maps = {name: candidate_map(score, candidates) for name, (score, candidates) in families.items()}
        title = (
            f"{well} | RMSE latent={family_metrics['latent']['map_rmse_ft']:.1f}, "
            f"ponctuel={family_metrics['scalar_anchor']['map_rmse_ft']:.1f}, "
            f"segment={family_metrics['context_anchor']['map_rmse_ft']:.1f}, "
            f"fusion={family_metrics['context_anchor_fused']['map_rmse_ft']:.1f} ft"
        )
        record = {
            "title": title,
            "md": md[0].cpu().numpy(),
            "future": future[0].cpu().numpy(),
            "observed_gr": observed_gr[0].cpu().numpy(),
            "predicted_gr": predicted[0].cpu().numpy(),
            "clean_gr": clean_gr[0].cpu().numpy(),
            "true_tvt": true_tvt[0].cpu().numpy(),
            "anchor_tvt": anchor[0].cpu().numpy(),
            "latent_map": maps["latent"][0].cpu().numpy(),
            "scalar_map": maps["scalar_anchor"][0].cpu().numpy(),
            "context_map": maps["context_anchor_fused"][0].cpu().numpy(),
            "context_candidates": contextual["candidate_tvt"][0].cpu().numpy(),
            "context_score": fused_score[0].cpu().numpy(),
        }
        plot_case(record, args.out_dir / f"{well}.png")
    payload = {
        "checkpoint_epoch": denoiser.checkpoint_epoch,
        "anchor_radius_ft": args.anchor_radius_ft,
        "patch_offsets_ft": offsets.cpu().tolist(),
        "rate_bank": rates.cpu().tolist(),
        "latent_weight": args.latent_weight,
        "evaluation_step_ft": args.evaluation_step_ft,
        "wells": rows,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
