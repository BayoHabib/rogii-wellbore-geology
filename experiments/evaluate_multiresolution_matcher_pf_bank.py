#!/usr/bin/env python3
"""Score an existing PF/MCMC trajectory bank with the multi-resolution matcher."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import CanonicalSignalRealWellDataset  # noqa: E402
from models.masked_canonical_patch_data import (  # noqa: E402
    MaskedCanonicalPatchDataset,
    collate_canonical_patches,
)
from models.multiresolution_typewell_matcher import (  # noqa: E402
    MultiResolutionMatcherConfig,
    MultiResolutionTypewellMatcher,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--well-npz", type=Path, required=True)
    parser.add_argument("--bank-npz", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--band-ft", type=float, default=5.0)
    parser.add_argument(
        "--score-source",
        choices=("correlation", "logits", "probability"),
        default="logits",
    )
    parser.add_argument("--patch-start-md", type=float)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def load_checkpoint(path: Path) -> dict[str, object]:
    if os.name == "nt":
        pathlib.PosixPath = pathlib.WindowsPath
    return torch.load(path, map_location="cpu", weights_only=False)


def build_patch(path: Path, patch_start_md: float | None) -> dict[str, object]:
    base = CanonicalSignalRealWellDataset(
        paths=[path],
        n_md=384,
        n_tvt=384,
        visible_frac=0.05,
        repeats=1,
        generate_synthetic_variants=False,
        seed=1931,
        md_step_ft=1.0,
        tvt_step_ft=0.5,
    )
    patches = MaskedCanonicalPatchDataset(
        base,
        patch_length=257,
        core_length=129,
        anchor_length=129,
        patch_width_ft=256.0,
        core_width_ft=128.0,
        anchor_width_ft=128.0,
        training=False,
        allow_synthetic_canonical_context=False,
        seed=1931,
        fixed_patch_start_md=patch_start_md,
    )
    return collate_canonical_patches([patches[0]])


def move(batch: dict[str, object], device: torch.device) -> dict[str, object]:
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


@torch.inference_mode()
def matcher_forward(model, batch):
    return model(
        batch["h_gr"],
        batch["t_gr"],
        batch["known_canonical_gr"],
        batch["canonical_mask"],
        batch["anchor_h_gr"],
        batch["anchor_clean_gr"],
        batch["anchor_mask"],
        typewell_mask=batch["typewell_mask"],
        compute_texture=False,
    )


def interpolate_paths(paths: np.ndarray, source_md: np.ndarray, target_md: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.interp(target_md, source_md, path).astype(np.float32) for path in paths],
        axis=0,
    )


def score_paths(
    probabilities: torch.Tensor,
    tvt_grid: torch.Tensor,
    paths: np.ndarray,
    band_ft: float,
    confidence_weighted: bool,
) -> np.ndarray:
    step = float(torch.median(torch.diff(tvt_grid)).cpu())
    radius = max(1, int(math.ceil(band_ft / max(step, 1.0e-6))))
    kernel = torch.ones((1, 1, 2 * radius + 1), device=probabilities.device)
    band_mass = F.conv1d(
        probabilities[:, None], kernel, padding=radius
    )[:, 0].clamp_min(1.0e-12)
    candidate = torch.as_tensor(paths, device=probabilities.device)
    indices = torch.searchsorted(tvt_grid.contiguous(), candidate.contiguous()).clamp(
        0, tvt_grid.numel() - 1
    )
    rows = torch.arange(probabilities.shape[0], device=probabilities.device)[None]
    log_mass = band_mass[rows, indices].log()
    if confidence_weighted:
        entropy = -(probabilities * probabilities.clamp_min(1.0e-12).log()).sum(-1)
        confidence = (1.0 - entropy / math.log(probabilities.shape[-1])).clamp_min(0.05)
        score = (log_mass * confidence[None]).sum(-1) / confidence.sum()
    else:
        score = log_mass.mean(-1)
    return score.float().cpu().numpy()


def score_paths_correlation(
    grouped_correlation: torch.Tensor,
    tvt_grid: torch.Tensor,
    paths: np.ndarray,
) -> np.ndarray:
    """Read raw learned GR compatibility along each proposed TVT path."""
    compatibility = grouped_correlation.float().mean(dim=0)
    candidate = torch.as_tensor(paths, device=compatibility.device)
    indices = torch.searchsorted(tvt_grid.contiguous(), candidate.contiguous()).clamp(
        0, tvt_grid.numel() - 1
    )
    rows = torch.arange(compatibility.shape[0], device=compatibility.device)[None]
    return compatibility[rows, indices].mean(dim=-1).cpu().numpy()


def score_paths_logits(
    logits: torch.Tensor,
    tvt_grid: torch.Tensor,
    paths: np.ndarray,
    band_ft: float,
) -> np.ndarray:
    """Aggregate final learned matching energies around each proposed path."""
    step = float(torch.median(torch.diff(tvt_grid)).cpu())
    radius = max(1, int(math.ceil(band_ft / max(step, 1.0e-6))))
    candidate = torch.as_tensor(paths, device=logits.device)
    centers = torch.searchsorted(tvt_grid.contiguous(), candidate.contiguous()).clamp(
        0, tvt_grid.numel() - 1
    )
    offsets = torch.arange(-radius, radius + 1, device=logits.device)
    indices = (centers[..., None] + offsets).clamp(0, tvt_grid.numel() - 1)
    rows = torch.arange(logits.shape[0], device=logits.device)[None, :, None]
    local_energy = torch.logsumexp(logits[rows, indices], dim=-1)
    return local_energy.mean(dim=-1).float().cpu().numpy()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    checkpoint = load_checkpoint(args.checkpoint)
    config = MultiResolutionMatcherConfig(**checkpoint["model_config"])
    model = MultiResolutionTypewellMatcher(config).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    batch = move(build_patch(args.well_npz, args.patch_start_md), device)
    output = matcher_forward(model, batch)

    bank = np.load(args.bank_npz, allow_pickle=True)
    bank_md = np.asarray(bank["md"], dtype=np.float32)
    patch_md = batch["md"][0].float().cpu().numpy()
    core = batch["supervision_region"][0].bool().cpu().numpy()
    hidden = ~batch["canonical_mask"][0].bool().cpu().numpy()
    overlap = core & hidden & (patch_md >= bank_md[0]) & (patch_md <= bank_md[-1])
    if int(overlap.sum()) < 8:
        raise RuntimeError("PF bank and matcher hidden core do not overlap")
    selected_md = patch_md[overlap]
    bank_paths = interpolate_paths(np.asarray(bank["paths"]), bank_md, selected_md)
    pf_path = np.interp(selected_md, bank_md, np.asarray(bank["pf_map"])).astype(np.float32)
    truth = np.interp(selected_md, bank_md, np.asarray(bank["true_tvt"])).astype(np.float32)
    anchor = np.full_like(truth, float(np.asarray(bank["true_tvt"])[0]))
    labels = [f"bank_{index}" for index in range(len(bank_paths))]
    candidates = np.concatenate(
        [bank_paths, pf_path[None], anchor[None], truth[None]], axis=0
    )
    labels.extend(["pf_map", "anchor", "truth_injected"])
    probability = output["probabilities"][0, overlap].float()
    tvt_grid = batch["tvt_grid"][0].float()
    if args.score_source == "correlation":
        correlation_volume = output["grouped_correlation"][0, :, overlap]
        scores = score_paths_correlation(correlation_volume, tvt_grid, candidates)
        confidence_scores = scores.copy()
    elif args.score_source == "logits":
        scores = score_paths_logits(
            output["logits"][0, overlap].float(),
            tvt_grid,
            candidates,
            args.band_ft,
        )
        confidence_scores = scores.copy()
    else:
        scores = score_paths(probability, tvt_grid, candidates, args.band_ft, False)
        confidence_scores = score_paths(
            probability, tvt_grid, candidates, args.band_ft, True
        )
    errors = np.sqrt(np.mean((candidates - truth[None]) ** 2, axis=1))
    selected = int(np.argmax(scores))
    selected_confidence = int(np.argmax(confidence_scores))
    truth_index = len(candidates) - 1
    truth_rank = int(np.sum(scores > scores[truth_index]) + 1)
    truth_confidence_rank = int(np.sum(confidence_scores > confidence_scores[truth_index]) + 1)
    bank_only = slice(0, len(bank_paths))
    correlation = float(spearmanr(scores[bank_only], -errors[bank_only]).statistic)
    confidence_correlation = float(
        spearmanr(confidence_scores[bank_only], -errors[bank_only]).statistic
    )
    baseline_index = int(np.argmax(np.asarray(bank["matching_scores"])))
    summary = {
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "well_id": args.well_npz.stem,
        "device": str(device),
        "segment_md_start": float(selected_md[0]),
        "segment_md_end": float(selected_md[-1]),
        "segment_points": int(len(selected_md)),
        "candidate_count": int(len(candidates)),
        "band_ft": float(args.band_ft),
        "score_source": args.score_source,
        "truth_injected_rank": truth_rank,
        "truth_injected_confidence_rank": truth_confidence_rank,
        "neural_selected_label": labels[selected],
        "neural_selected_rmse": float(errors[selected]),
        "confidence_selected_label": labels[selected_confidence],
        "confidence_selected_rmse": float(errors[selected_confidence]),
        "pf_map_rmse": float(errors[len(bank_paths)]),
        "anchor_rmse": float(errors[len(bank_paths) + 1]),
        "bank_oracle_rmse": float(errors[bank_only].min()),
        "baseline_selected_rmse": float(errors[baseline_index]),
        "score_error_spearman": correlation,
        "confidence_score_error_spearman": confidence_correlation,
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        args.out_dir / "scores.npz",
        labels=np.asarray(labels),
        candidates=candidates,
        md=selected_md,
        truth=truth,
        scores=scores,
        confidence_scores=confidence_scores,
        errors=errors,
    )

    figure, axes = plt.subplots(3, 1, figsize=(13, 12))
    axes[0].plot(selected_md, truth, color="black", linewidth=2, label="truth")
    axes[0].plot(selected_md, pf_path, linewidth=1.2, label="PF MAP")
    axes[0].plot(selected_md, candidates[selected], linewidth=1.4, label="neural selected")
    axes[0].plot(selected_md, candidates[baseline_index], linewidth=1.0, label="baseline selected")
    axes[0].legend(loc="best")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].set_title(f"{args.well_npz.stem} | matcher epoch {checkpoint['epoch']}")
    axes[1].scatter(errors[: len(bank_paths)], scores[: len(bank_paths)], s=14, alpha=0.6)
    axes[1].scatter(errors[truth_index], scores[truth_index], color="red", marker="*", s=120)
    axes[1].set_xlabel("segment TVT RMSE (ft)")
    axes[1].set_ylabel(
        "learned GR compatibility"
        if args.score_source in {"correlation", "logits"}
        else "neural log band mass"
    )
    axes[1].set_title(f"Spearman(score, -RMSE)={correlation:.3f}")
    image = axes[2].imshow(
        probability.cpu().numpy().T,
        aspect="auto",
        origin="lower",
        extent=(selected_md[0], selected_md[-1], float(tvt_grid[0]), float(tvt_grid[-1])),
        interpolation="nearest",
    )
    axes[2].plot(selected_md, truth, color="white", linewidth=1.5, label="truth")
    axes[2].plot(selected_md, candidates[selected], color="red", linewidth=1.0, label="selected")
    axes[2].legend(loc="best")
    axes[2].set_xlabel("MD (ft)")
    axes[2].set_ylabel("TVT (ft)")
    figure.colorbar(image, ax=axes[2], label="probability")
    figure.tight_layout()
    figure.savefig(args.out_dir / "diagnostic.png", dpi=150)
    plt.close(figure)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
