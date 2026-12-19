#!/usr/bin/env python3
"""Compare a frozen contextual matcher with its old and improved denoisers.

Only wells held out by both denoiser/matcher split definitions are evaluated.
This separates candidate-support gains from zero-shot matcher compatibility.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import json
import math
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

from experiments.train_contextual_typewell_matcher import (  # noqa: E402
    load_denoiser,
    matcher_forward,
    move_batch,
)
from models.canonical_signal_data import (  # noqa: E402
    split_real_well_fold,
    split_real_well_typewell_grouped_fold,
)
from models.contextual_typewell_candidates import (  # noqa: E402
    ContextualCandidateConfig,
    chunked_patch_rerank,
    horizontal_physical_patches,
    scalar_topk_candidates,
    selected_multi_rate_typewell_patches,
)
from models.contextual_typewell_data import ContextualMatcherRealWellDataset  # noqa: E402
from models.contextual_typewell_matcher import (  # noqa: E402
    ContextualTypewellMatcher,
    ContextualTypewellMatcherConfig,
)
from models.masked_canonical_patch_data import (  # noqa: E402
    build_physical_anchor,
    normalize_xy_to_anchor,
)
from models.masked_canonical_typewell_denoiser import (  # noqa: E402
    MaskedCanonicalDenoiserConfig,
    MaskedCanonicalTypewellDenoiser,
    physical_overlapping_canonical_reconstruction,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--old-denoiser-checkpoint", type=Path, required=True)
    parser.add_argument("--new-denoiser-checkpoint", type=Path, required=True)
    parser.add_argument("--matcher-checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--matcher-fold", type=int, default=0)
    parser.add_argument("--matcher-folds", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--context-k", type=int, default=96)
    parser.add_argument("--rates-per-candidate", type=int, default=3)
    parser.add_argument("--candidate-chunk-size", type=int, default=16)
    parser.add_argument("--patch-derivative-weight", type=float, default=0.25)
    parser.add_argument("--plot-wells", type=int, default=8)
    parser.add_argument("--max-wells", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=321)
    return parser.parse_args()


def load_improved_denoiser(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = MaskedCanonicalTypewellDenoiser(
        MaskedCanonicalDenoiserConfig(**checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint


def load_matcher(path: Path, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = ContextualTypewellMatcher(
        ContextualTypewellMatcherConfig(**checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    candidate_values = dict(checkpoint["candidate_config"])
    candidate_values["md_offsets_ft"] = tuple(candidate_values["md_offsets_ft"])
    candidate_values["rate_bank"] = tuple(candidate_values["rate_bank"])
    return model, checkpoint, ContextualCandidateConfig(**candidate_values)


def amp_context(device: torch.device):
    return (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )


@torch.inference_mode()
def improved_denoise(model, checkpoint, batch, device: torch.device) -> torch.Tensor:
    training_args = checkpoint["training_args"]
    anchors = [
        build_physical_anchor(
            batch["h_gr"][index],
            batch["clean_gr"][index],
            batch["visible_mask"][index],
            batch["md"][index].float().cpu().numpy(),
            int(training_args["anchor_samples"]),
            float(training_args["anchor_width_ft"]),
        )
        for index in range(batch["h_gr"].shape[0])
    ]
    anchor_observed = torch.stack([item[0] for item in anchors]).to(device)
    anchor_canonical = torch.stack([item[1] for item in anchors]).to(device)
    anchor_mask = torch.stack([item[2] for item in anchors]).to(device)
    horizontal_xy = None
    if model.config.use_xy_geometry:
        horizontal_xy = torch.stack(
            [
                normalize_xy_to_anchor(
                    batch["trajectory_xy"][index].T.float(),
                    batch["visible_mask"][index].float(),
                    float(training_args.get("xy_scale_ft", training_args["patch_width_ft"])),
                )
                for index in range(batch["h_gr"].shape[0])
            ]
        ).to(device)
    with amp_context(device):
        output = physical_overlapping_canonical_reconstruction(
            model,
            batch["md"],
            batch["h_gr"],
            batch["t_gr"],
            batch["clean_gr"] * batch["visible_mask"],
            batch["visible_mask"],
            anchor_observed,
            anchor_canonical,
            anchor_mask,
            patch_width_ft=float(training_args["patch_width_ft"]),
            core_width_ft=float(training_args["core_width_ft"]),
            stride_ft=float(training_args["inference_stride_ft"]),
            patch_samples=int(training_args["patch_samples"]),
            window_batch_size=int(training_args["validation_window_batch_size"]),
            return_probabilities=False,
            horizontal_xy=horizontal_xy,
        )
    return output["predicted_gr"].float()


@torch.inference_mode()
def prepare_from_signal(signal, batch, candidate_config, matcher, args):
    coarse = scalar_topk_candidates(
        signal, batch["t_gr"], batch["tvt_grid"], candidate_config.coarse_top_k
    )
    offsets = signal.new_tensor(candidate_config.md_offsets_ft)
    rates = signal.new_tensor(candidate_config.rate_bank)
    reranked = chunked_patch_rerank(
        signal,
        batch["md"],
        batch["t_gr"],
        batch["tvt_grid"],
        coarse,
        rates,
        offsets,
        keep_k=args.context_k,
        candidate_chunk_size=args.candidate_chunk_size,
        derivative_weight=args.patch_derivative_weight,
        rates_per_candidate=args.rates_per_candidate,
    )
    horizontal_channels = torch.stack(
        [batch["h_gr"], signal, batch["h_gr"] - signal], dim=1
    )
    horizontal_patch, horizontal_valid = horizontal_physical_patches(
        horizontal_channels, batch["md"], offsets
    )
    typewell_patch, typewell_valid = selected_multi_rate_typewell_patches(
        batch["t_gr"],
        batch["tvt_grid"],
        reranked["candidate_tvt"],
        reranked["candidate_rates"],
        offsets,
    )
    prepared = {
        "horizontal_patch": horizontal_patch,
        "horizontal_valid": horizontal_valid,
        "typewell_patch": typewell_patch,
        "typewell_valid": typewell_valid,
        "candidate_tvt": reranked["candidate_tvt"],
        "scalar_mismatch": reranked["scalar_mismatch"],
        "patch_cost": reranked["candidate_rate_costs"],
        "candidate_rate": reranked["candidate_rates"],
    }
    with amp_context(signal.device):
        output = matcher_forward(matcher, prepared)
    order = output["logits"].float().argsort(dim=-1, descending=True)
    ordered = torch.gather(reranked["candidate_tvt"], 2, order)
    return coarse["candidate_tvt"], reranked["candidate_tvt"], ordered


def recall(candidate: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, k: int, tolerance: float):
    retained = min(k, candidate.shape[-1])
    hit = (candidate[..., :retained] - target[..., None]).abs().amin(dim=-1) <= tolerance
    return hit & mask


def signal_rmse(signal: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    error = (signal - target).square()
    return torch.sqrt((error * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1))


def save_figures(records: list[dict], out_dir: Path, count: int) -> None:
    if not records or count <= 0:
        return
    delta = np.asarray(
        [record["new_matcher_top20_5ft"] - record["old_matcher_top20_5ft"] for record in records]
    )
    half = max(1, count // 2)
    indices = np.unique(np.r_[np.argsort(delta)[:half], np.argsort(delta)[-half:]])
    for rank, index in enumerate(indices):
        record = records[int(index)]
        md = record["md"]
        future = record["future"]
        figure, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True)
        axes[0].plot(md, record["observed"], color="0.7", lw=0.7, label="GR_h")
        axes[0].plot(md, record["clean"], color="black", lw=1.0, label="GR_clean")
        axes[0].plot(md, record["old_signal"], color="#dc2626", lw=0.8, label="old denoiser")
        axes[0].plot(md, record["new_signal"], color="#2563eb", lw=0.9, label="improved denoiser")
        axes[0].legend(ncol=4, fontsize=8)
        for axis, family, color in (
            (axes[1], "old_ordered", "#dc2626"),
            (axes[2], "new_ordered", "#2563eb"),
        ):
            ordered = record[family]
            for candidate in range(min(20, ordered.shape[-1])):
                axis.scatter(md[future], ordered[future, candidate], s=2.5, color=color, alpha=0.10)
            axis.plot(md, record["true_tvt"], color="black", lw=1.2)
            axis.set_ylabel("TVT (ft)")
        axes[1].set_title("Contextual matcher gele avec ancien denoiser")
        axes[2].set_title("Meme matcher avec denoiser ameliore")
        axes[2].set_xlabel("MD (ft)")
        figure.suptitle(
            f"{record['well_id']} | R20@5 old={record['old_matcher_top20_5ft']:.3f} "
            f"new={record['new_matcher_top20_5ft']:.3f}"
        )
        figure.tight_layout()
        figure.savefig(out_dir / f"case_{rank:02d}_{record['well_id']}.png", dpi=150)
        plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    old_denoiser = load_denoiser(args.old_denoiser_checkpoint, device)
    new_denoiser, new_checkpoint = load_improved_denoiser(
        args.new_denoiser_checkpoint, device
    )
    matcher, matcher_checkpoint, candidate_config = load_matcher(
        args.matcher_checkpoint, device
    )
    args.context_k = min(args.context_k, int(candidate_config.coarse_top_k))

    paths = sorted(args.npz_root.glob("*.npz"))
    _, matcher_validation = split_real_well_fold(
        paths, args.matcher_fold, args.matcher_folds
    )
    new_args = new_checkpoint["training_args"]
    if new_args.get("split_mode", "well") == "typewell-exact":
        _, denoiser_validation = split_real_well_typewell_grouped_fold(
            paths,
            int(new_args["fold"]),
            int(new_args["n_folds"]),
            int(new_args.get("split_seed", new_args["seed"])),
        )
    else:
        _, denoiser_validation = split_real_well_fold(
            paths, int(new_args["fold"]), int(new_args["n_folds"])
        )
    matcher_ids = {path.stem for path in matcher_validation}
    denoiser_ids = {path.stem for path in denoiser_validation}
    common_paths = [path for path in paths if path.stem in matcher_ids & denoiser_ids]
    if args.max_wells > 0:
        common_paths = common_paths[: args.max_wells]
    if not common_paths:
        raise RuntimeError("The matcher and improved denoiser have no common OOF wells")
    dataset = ContextualMatcherRealWellDataset(
        common_paths,
        n_md=int(new_args["n_md"]),
        n_tvt=int(new_args["n_tvt"]),
        visible_frac=float(new_args["visible_frac"]),
        repeats=1,
        generate_synthetic_variants=False,
        seed=args.seed + 100003,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    stages = ("coarse", "support", "matcher")
    top_ks = (1, 5, 20, 64, 96)
    tolerances = (2.0, 5.0)
    totals = {
        (family, stage, k, tolerance): 0
        for family in ("old", "new")
        for stage in stages
        for k in top_ks
        for tolerance in tolerances
    }
    denominator = 0
    rows: list[dict] = []
    records: list[dict] = []
    with torch.inference_mode():
        for raw in loader:
            batch = move_batch(raw, device)
            with amp_context(device):
                old_signal = old_denoiser(
                    batch["h_gr"],
                    batch["t_gr"],
                    batch["visible_position"],
                    batch["visible_mask"],
                )["predicted_gr"].float()
            new_signal = improved_denoise(new_denoiser, new_checkpoint, batch, device)
            candidates = {
                "old": prepare_from_signal(
                    old_signal, batch, candidate_config, matcher, args
                ),
                "new": prepare_from_signal(
                    new_signal, batch, candidate_config, matcher, args
                ),
            }
            future = batch["future_mask"].bool()
            denominator += int(future.sum().cpu())
            for family in ("old", "new"):
                for stage, candidate in zip(stages, candidates[family]):
                    for k in top_ks:
                        for tolerance in tolerances:
                            totals[(family, stage, k, tolerance)] += int(
                                recall(candidate, batch["true_tvt"], future, k, tolerance)
                                .sum()
                                .cpu()
                            )
            old_rmse = signal_rmse(old_signal, batch["clean_gr"], future.float())
            new_rmse = signal_rmse(new_signal, batch["clean_gr"], future.float())
            for index, well_id in enumerate(batch["well_id"]):
                mask = future[index]
                row = {
                    "well_id": str(well_id),
                    "future_points": int(mask.sum().cpu()),
                    "old_gr_rmse": float(old_rmse[index].cpu()),
                    "new_gr_rmse": float(new_rmse[index].cpu()),
                }
                for family in ("old", "new"):
                    for stage, candidate in zip(stages, candidates[family]):
                        for k in (20, 64, 96):
                            for tolerance in tolerances:
                                row[f"{family}_{stage}_top{k}_{int(tolerance)}ft"] = float(
                                    recall(
                                        candidate[index : index + 1],
                                        batch["true_tvt"][index : index + 1],
                                        future[index : index + 1],
                                        k,
                                        tolerance,
                                    )[0, mask]
                                    .float()
                                    .mean()
                                    .cpu()
                                )
                rows.append(row)
                records.append(
                    {
                        **row,
                        "md": batch["md"][index].cpu().numpy(),
                        "future": mask.cpu().numpy(),
                        "observed": batch["h_gr"][index].cpu().numpy(),
                        "clean": batch["clean_gr"][index].cpu().numpy(),
                        "old_signal": old_signal[index].cpu().numpy(),
                        "new_signal": new_signal[index].cpu().numpy(),
                        "true_tvt": batch["true_tvt"][index].cpu().numpy(),
                        "old_ordered": candidates["old"][2][index].cpu().numpy(),
                        "new_ordered": candidates["new"][2][index].cpu().numpy(),
                    }
                )

    metrics = {
        "device": str(device),
        "common_oof_wells": len(dataset.cases),
        "future_positions": denominator,
        "matcher_checkpoint_epoch": int(matcher_checkpoint["epoch"]),
        "new_denoiser_checkpoint_epoch": int(new_checkpoint["epoch"]),
        "old_gr_rmse_mean": float(np.mean([row["old_gr_rmse"] for row in rows])),
        "new_gr_rmse_mean": float(np.mean([row["new_gr_rmse"] for row in rows])),
    }
    for key, value in totals.items():
        family, stage, k, tolerance = key
        metrics[f"{family}_{stage}_top{k}_{int(tolerance)}ft"] = value / max(denominator, 1)
    for stage in stages:
        for k in (20, 64, 96):
            for tolerance in tolerances:
                old_key = f"old_{stage}_top{k}_{int(tolerance)}ft"
                new_key = f"new_{stage}_top{k}_{int(tolerance)}ft"
                metrics[f"delta_{stage}_top{k}_{int(tolerance)}ft"] = (
                    metrics[new_key] - metrics[old_key]
                )
    with (args.out_dir / "per_well_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out_dir / "summary.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    save_figures(records, args.out_dir, args.plot_wells)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
