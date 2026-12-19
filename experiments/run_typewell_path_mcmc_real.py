#!/usr/bin/env python3
"""Generate a diverse high-matching TVT path bank for one real well."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_anisotropic_unet_alignment import robust_z  # noqa: E402
from experiments.run_segment_typewell_particle_filter_real import (  # noqa: E402
    load_canonical_denoiser,
    load_case,
    reconstruct_denoiser_latent,
)
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    interpolate_typewell_path,
    run_segment_typewell_particle_filter,
)
from models.typewell_path_mcmc import (  # noqa: E402
    TypewellPathMCMCConfig,
    reconstruct_pf_lineages,
    sample_typewell_path_level_set,
    score_typewell_paths,
)


DEFAULT_DENOISER = Path(
    "outputs/conditional_grouped_warp_denoiser_fold0_100ep/best_rmse_model.pt"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--well-id", default="1b1eba53")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/typewell_path_mcmc_real_onewell"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--target-source",
        choices=("denoiser", "oracle", "horizontal"),
        default="denoiser",
        help="Signal called GR_synt in the matching objective.",
    )
    parser.add_argument("--denoiser-checkpoint", type=Path, default=DEFAULT_DENOISER)
    parser.add_argument("--denoiser-window-batch-size", type=int, default=32)
    parser.add_argument(
        "--enable-visible-amplitude-calibration",
        action="store_true",
        help="Fit an experimental fixed Typewell gain/offset on the known visible interval.",
    )
    parser.add_argument("--pf-particles", type=int, default=4096)
    parser.add_argument("--segment-ft", type=float, default=256.0)
    parser.add_argument("--likelihood-scale", type=float, default=8.0)
    parser.add_argument("--n-curves", type=int, default=1000)
    parser.add_argument("--n-chains", type=int, default=1024)
    parser.add_argument("--burn-in", type=int, default=40)
    parser.add_argument("--iterations", type=int, default=240)
    parser.add_argument("--thin", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.035)
    parser.add_argument("--quality-band", type=float, default=0.035)
    parser.add_argument(
        "--constraint-score-band",
        type=float,
        default=0.060,
        help="Allowed drop from the best initial structural matching score.",
    )
    parser.add_argument("--minimum-distance-ft", type=float, default=0.75)
    parser.add_argument("--score-batch-size", type=int, default=256)
    parser.add_argument(
        "--matching-score-profile",
        choices=("legacy", "canonical_rmse", "robust_affine"),
        default="canonical_rmse",
        help=(
            "legacy reproduces the historical NCC mixture; canonical_rmse "
            "directly minimizes GR_proj versus reconstructed GR_synt"
        ),
    )
    parser.add_argument(
        "--pf-matching-score-profile",
        choices=("legacy", "canonical_rmse", "robust_affine"),
        default="legacy",
        help="Score used only to generate the initial PF proposal bank.",
    )
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


def prepare_matching_signals(
    case: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict | None, dict[str, float]]:
    typewell_gr = robust_z(np.asarray(case["typewell_gr"], dtype=np.float32))
    denoiser_output = None
    if args.target_source == "denoiser":
        if not args.denoiser_checkpoint.exists():
            raise FileNotFoundError(args.denoiser_checkpoint)
        denoiser, checkpoint = load_canonical_denoiser(args.denoiser_checkpoint, device)
        denoiser_output = reconstruct_denoiser_latent(
            case,
            denoiser,
            checkpoint,
            device,
            args.denoiser_window_batch_size,
        )
        target = np.asarray(denoiser_output["predicted_gr"], dtype=np.float32)
    elif args.target_source == "oracle":
        target_tensor, _ = interpolate_typewell_path(
            torch.as_tensor(case["true_tvt"], dtype=torch.float32),
            torch.as_tensor(case["typewell_tvt"], dtype=torch.float32),
            torch.from_numpy(typewell_gr),
        )
        target = target_tensor.numpy()
    else:
        target = robust_z(np.asarray(case["gr"], dtype=np.float32))
    if target.shape != np.asarray(case["md"]).shape or not np.isfinite(target).all():
        raise ValueError("GR_synt must be finite and aligned with the horizontal MD grid")
    calibration = {"gain": 1.0, "offset": 0.0, "visible_points": 0}
    if args.enable_visible_amplitude_calibration:
        typewell_gr, calibration = calibrate_typewell_on_visible(case, target, typewell_gr)
    return target, typewell_gr, denoiser_output, calibration


def calibrate_typewell_on_visible(
    case: dict,
    target: np.ndarray,
    typewell_gr: np.ndarray,
    iterations: int = 8,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit one robust positive affine scale on known TVT, then keep it fixed."""
    visible = np.asarray(case["visible"], dtype=bool)
    input_tvt = np.asarray(case["input_tvt"], dtype=np.float64)
    tvt_axis = np.asarray(case["typewell_tvt"], dtype=np.float64)
    projected = np.interp(input_tvt[visible], tvt_axis, typewell_gr).astype(np.float64)
    observed = np.asarray(target, dtype=np.float64)[visible]
    finite = np.isfinite(projected) & np.isfinite(observed)
    x = projected[finite]
    y = observed[finite]
    if x.size < 8 or float(np.std(x)) < 1.0e-6:
        return typewell_gr, {"gain": 1.0, "offset": 0.0, "visible_points": int(x.size)}
    design = np.column_stack([x, np.ones_like(x)])
    weight = np.ones_like(x)
    solution = np.array([1.0, 0.0], dtype=np.float64)
    for _ in range(max(1, int(iterations))):
        root_weight = np.sqrt(weight)
        solution = np.linalg.lstsq(
            design * root_weight[:, None], y * root_weight, rcond=None
        )[0]
        residual = y - design @ solution
        scale = max(1.4826 * float(np.median(np.abs(residual - np.median(residual)))), 1.0e-3)
        normalized = np.abs(residual) / (1.5 * scale)
        weight = np.where(normalized <= 1.0, 1.0, 1.0 / normalized)
    gain = float(np.clip(solution[0], 0.25, 4.0))
    offset = float(np.median(y - gain * x))
    calibrated = (gain * np.asarray(typewell_gr, dtype=np.float32) + offset).astype(np.float32)
    return calibrated, {
        "gain": gain,
        "offset": offset,
        "visible_points": int(x.size),
    }


def score_profile_weights(profile: str) -> dict[str, float]:
    if profile == "legacy":
        return {
            "ncc_weight": 0.60,
            "derivative_ncc_weight": 0.25,
            "robust_l1_weight": 0.15,
            "standardized_rmse_weight": 0.0,
            "raw_gr_rmse_weight": 0.0,
        }
    if profile == "canonical_rmse":
        return {
            "ncc_weight": 0.0,
            "derivative_ncc_weight": 0.0,
            "robust_l1_weight": 0.0,
            "standardized_rmse_weight": 0.0,
            "raw_gr_rmse_weight": 1.0,
            "affine_huber_weight": 0.0,
            "matching_prefilter_ft": 4.0,
        }
    if profile == "robust_affine":
        return {
            "ncc_weight": 0.55,
            "derivative_ncc_weight": 0.05,
            "robust_l1_weight": 0.0,
            "standardized_rmse_weight": 0.0,
            "raw_gr_rmse_weight": 0.0,
            "affine_huber_weight": 0.40,
            "matching_prefilter_ft": 4.0,
        }
    raise ValueError(f"unknown score profile: {profile}")


def path_rmse(paths: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean((paths - truth[None, :]) ** 2, axis=1))


def save_figure(
    destination: Path,
    md: np.ndarray,
    truth: np.ndarray,
    anchor: float,
    pf_path: np.ndarray,
    bank: np.ndarray,
    scores: np.ndarray,
    target_gr: np.ndarray,
    typewell_tvt: np.ndarray,
    typewell_gr: np.ndarray,
) -> None:
    errors = path_rmse(bank, truth)
    best_score_index = int(np.argmax(scores))
    oracle_index = int(np.argmin(errors))
    rng = np.random.default_rng(17)
    shown = rng.choice(len(bank), size=min(120, len(bank)), replace=False)
    projected_best, _ = interpolate_typewell_path(
        torch.from_numpy(bank[best_score_index]),
        torch.from_numpy(typewell_tvt),
        torch.from_numpy(typewell_gr),
    )
    projected_oracle, _ = interpolate_typewell_path(
        torch.from_numpy(bank[oracle_index]),
        torch.from_numpy(typewell_tvt),
        torch.from_numpy(typewell_gr),
    )

    fig, axes = plt.subplots(3, 1, figsize=(15, 11), constrained_layout=True)
    for index in shown:
        axes[0].plot(md, bank[index], color="#7d8590", alpha=0.055, linewidth=0.65)
    axes[0].plot(md, truth, color="black", linewidth=2.0, label="TVT true")
    axes[0].plot(md, pf_path, color="#d1495b", linewidth=1.5, label="PF MAP")
    axes[0].plot(md, bank[best_score_index], color="#00798c", linewidth=1.8,
                 label=f"MCMC best score, RMSE {errors[best_score_index]:.2f}")
    axes[0].plot(md, bank[oracle_index], color="#edae49", linewidth=1.8,
                 label=f"MCMC oracle, RMSE {errors[oracle_index]:.2f}")
    axes[0].axhline(anchor, color="#5f6b6d", linestyle="--", linewidth=1.0, label="anchor")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(ncol=3, fontsize=8)
    axes[0].set_title("Banque MCMC de trajectoires distinctes")

    axes[1].plot(md, target_gr, color="black", linewidth=1.4, label="GR_synt")
    axes[1].plot(md, projected_best.numpy(), color="#00798c", linewidth=1.0,
                 label="GR_proj: best score")
    axes[1].plot(md, projected_oracle.numpy(), color="#edae49", linewidth=1.0,
                 label="GR_proj: oracle TVT")
    axes[1].set_ylabel("GR normalise")
    axes[1].set_xlim(axes[0].get_xlim())
    axes[1].legend(ncol=3, fontsize=8)
    axes[1].set_title("Matching GR_proj et GR_synt")

    axes[2].scatter(scores, errors, s=13, alpha=0.55, color="#3066be")
    axes[2].scatter(scores[best_score_index], errors[best_score_index], s=70, color="#00798c")
    axes[2].scatter(scores[oracle_index], errors[oracle_index], s=70, color="#edae49")
    axes[2].set_xlabel("Score de matching GR_proj / GR_synt")
    axes[2].set_ylabel("RMSE TVT (ft), audit uniquement")
    axes[2].set_title("Ambiguite de selection dans le niveau de score")
    fig.savefig(destination, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    case_path = args.npz_root / f"{args.well_id}.npz"
    if not case_path.exists():
        raise FileNotFoundError(case_path)
    case = load_case(case_path)
    target_gr, matching_typewell_gr, denoiser_output, scale_calibration = prepare_matching_signals(
        case, args, device
    )
    visible = np.asarray(case["visible"], dtype=bool)
    anchor_index = int(np.flatnonzero(visible)[-1])
    anchor_tvt = float(np.asarray(case["input_tvt"])[anchor_index])
    pf_config = SegmentParticleFilterConfig(
        n_particles=args.pf_particles,
        segment_length_ft=args.segment_ft,
        include_anchor_candidate=True,
        likelihood_scale=args.likelihood_scale,
        store_segment_particles=True,
        **score_profile_weights(args.pf_matching_score_profile),
    )
    mcmc_score_config = replace(
        pf_config, **score_profile_weights(args.matching_score_profile)
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    started = time.perf_counter()
    pf = run_segment_typewell_particle_filter(
        case["md"],
        case["z"],
        target_gr,
        case["typewell_tvt"],
        matching_typewell_gr,
        case["input_tvt"],
        visible,
        cfg=pf_config,
        device=device,
        generator=generator,
    )
    initial_paths, _ = reconstruct_pf_lineages(pf, anchor_tvt)
    future_slice = slice(anchor_index, len(np.asarray(case["md"])))
    md = np.asarray(case["md"], dtype=np.float32)[future_slice]
    z = np.asarray(case["z"], dtype=np.float32)[future_slice]
    truth = np.asarray(case["true_tvt"], dtype=np.float32)[future_slice]
    target = target_gr[future_slice]
    pf_map = pf.tvt_map.numpy()[future_slice]
    mcmc_config = TypewellPathMCMCConfig(
        n_curves=args.n_curves,
        n_chains=args.n_chains,
        burn_in=args.burn_in,
        iterations=args.iterations,
        thin=args.thin,
        temperature=args.temperature,
        quality_band=args.quality_band,
        constraint_score_band=args.constraint_score_band,
        minimum_descriptor_distance_ft=args.minimum_distance_ft,
        score_batch_size=args.score_batch_size,
    )

    def progress(row: dict[str, float | int]) -> None:
        iteration = int(row["iteration"])
        if iteration == 1 or iteration % max(1, args.log_every) == 0 or iteration == args.iterations:
            print(
                f"[mcmc] iter {iteration:04d}/{args.iterations} "
                f"best={float(row['best_score']):.5f} "
                f"accept={float(row['acceptance_rate']):.3f} "
                f"quality={float(row['retained_fraction']):.3f} "
                f"unique={int(row['reservoir_size'])}",
                flush=True,
            )

    mcmc = sample_typewell_path_level_set(
        initial_paths,
        torch.from_numpy(md),
        torch.from_numpy(z),
        torch.from_numpy(target),
        torch.as_tensor(case["typewell_tvt"], dtype=torch.float32),
        torch.from_numpy(matching_typewell_gr),
        pf_config=mcmc_score_config,
        constraint_pf_config=(
            pf_config
            if args.matching_score_profile != args.pf_matching_score_profile
            else None
        ),
        config=mcmc_config,
        device=device,
        generator=generator,
        progress=progress,
    )
    paths = mcmc.paths.numpy()
    scores = mcmc.matching_scores.numpy()
    constraint_scores = score_typewell_paths(
        mcmc.paths.to(device),
        torch.from_numpy(md).to(device),
        torch.from_numpy(target).to(device),
        torch.as_tensor(case["typewell_tvt"], dtype=torch.float32, device=device),
        torch.from_numpy(matching_typewell_gr).to(device),
        pf_config=pf_config,
        batch_size=args.score_batch_size,
    ).cpu().numpy()
    errors = path_rmse(paths[:, 1:], truth[None, 1:][0])
    pf_rmse = float(np.sqrt(np.mean((pf_map[1:] - truth[1:]) ** 2)))
    anchor_rmse = float(np.sqrt(np.mean((anchor_tvt - truth[1:]) ** 2)))
    best_score_index = int(np.argmax(scores))
    oracle_index = int(np.argmin(errors))
    coverage = {
        f"coverage_{tolerance:g}ft": float(
            (np.min(np.abs(paths[:, 1:] - truth[None, 1:]), axis=0) <= tolerance).mean()
        )
        for tolerance in (1.0, 2.0, 5.0)
    }
    summary = {
        "well_id": args.well_id,
        "target_source": args.target_source,
        "visible_scale_calibration": scale_calibration,
        "matching_score_profile": args.matching_score_profile,
        "pf_matching_score_profile": args.pf_matching_score_profile,
        "device": str(device),
        "elapsed_sec": time.perf_counter() - started,
        "pf_config": asdict(pf_config),
        "mcmc_score_config": asdict(mcmc_score_config),
        "mcmc_config": asdict(mcmc_config),
        "n_curves_requested": args.n_curves,
        "n_curves_retained": int(len(paths)),
        "best_matching_score": float(scores[best_score_index]),
        "quality_threshold": mcmc.quality_threshold,
        "constraint_score_threshold": mcmc.constraint_score_threshold,
        "acceptance_rate": mcmc.acceptance_rate,
        "retained_fraction": mcmc.retained_fraction,
        "unique_reservoir_size": mcmc.unique_reservoir_size,
        "anchor_rmse": anchor_rmse,
        "pf_map_rmse": pf_rmse,
        "mcmc_best_score_rmse": float(errors[best_score_index]),
        "mcmc_oracle_rmse": float(errors[oracle_index]),
        "mcmc_median_rmse": float(np.median(errors)),
        **coverage,
    }
    np.savez_compressed(
        args.out_dir / f"{args.well_id}_mcmc_bank.npz",
        paths=paths,
        matching_scores=scores,
        constraint_matching_scores=constraint_scores,
        physical_energies=mcmc.physical_energies.numpy(),
        descriptors=mcmc.descriptors.numpy(),
        md=md,
        true_tvt=truth,
        pf_map=pf_map,
        gr_synt=target,
        gr_synt_full=target_gr,
        typewell_tvt=np.asarray(case["typewell_tvt"], dtype=np.float32),
        typewell_gr=matching_typewell_gr,
    )
    pd.DataFrame(
        {
            "curve": np.arange(len(paths)),
            "matching_score": scores,
            "physical_energy": mcmc.physical_energies.numpy(),
            "tvt_rmse_audit": errors,
        }
    ).to_csv(args.out_dir / f"{args.well_id}_curve_metrics.csv", index=False)
    save_figure(
        args.out_dir / f"{args.well_id}_mcmc_diagnostic.png",
        md,
        truth,
        anchor_tvt,
        pf_map,
        paths,
        scores,
        target,
        np.asarray(case["typewell_tvt"], dtype=np.float32),
        matching_typewell_gr,
    )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
