#!/usr/bin/env python3
"""Compare legacy PF and a residual PF centered on spatial kriging."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_segment_typewell_particle_filter_real import load_case  # noqa: E402
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    interpolate_typewell_path,
    run_segment_typewell_particle_filter,
)


def prediction_directory(root: Path) -> Path:
    found = [path for path in [root / "loo_selected", *root.glob("fold*")] if path.is_dir()]
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one prediction split under {root}, found {found}")
    return found[0]


def complete_prior(case: dict, prediction: pd.DataFrame, sigma_floor_ft: float) -> tuple[np.ndarray, np.ndarray]:
    md = np.asarray(case["md"], dtype=np.float64)
    visible = np.asarray(case["visible"], dtype=bool)
    input_tvt = np.asarray(case["input_tvt"], dtype=np.float64)
    anchor = int(np.flatnonzero(visible)[-1])
    prior = np.full_like(md, np.nan)
    sigma = np.full_like(md, sigma_floor_ft)
    prior[visible] = input_tvt[visible]
    eval_md = prediction.MD.to_numpy(dtype=np.float64)
    eval_tvt = prediction.TVT_spatial_kriging.to_numpy(dtype=np.float64)
    eval_sigma = np.maximum(prediction.sigma_A.to_numpy(dtype=np.float64), sigma_floor_ft)
    future = np.arange(len(md)) > anchor
    prior[future] = np.interp(
        md[future], np.r_[md[anchor], eval_md], np.r_[input_tvt[anchor], eval_tvt]
    )
    sigma[future] = np.interp(
        md[future], np.r_[md[anchor], eval_md], np.r_[sigma_floor_ft, eval_sigma]
    )
    if not np.isfinite(prior).all() or not np.isfinite(sigma).all():
        raise ValueError("completed spatial prior contains non-finite values")
    return prior.astype(np.float32), sigma.astype(np.float32)


def rmse(prediction: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(prediction[mask] - truth[mask]))))


def projected_gr(path: np.ndarray, case: dict) -> np.ndarray:
    values, _ = interpolate_typewell_path(
        torch.as_tensor(path, dtype=torch.float32),
        torch.as_tensor(case["typewell_tvt"], dtype=torch.float32),
        torch.as_tensor(case["typewell_gr"], dtype=torch.float32),
    )
    return values.numpy()


def reconstruct_final_lineages(result, visible_points: int) -> tuple[np.ndarray, np.ndarray]:
    if (
        result.segment_particle_paths is None
        or result.segment_parent_indices is None
        or not result.segment_particle_paths
    ):
        raise ValueError("PF result does not contain particle lineages")
    count = result.segment_particle_paths[-1].shape[0]
    lineage = torch.arange(count, dtype=torch.long)
    segments = []
    boundary_steps = []
    next_first = None
    for paths, parents in zip(
        reversed(result.segment_particle_paths), reversed(result.segment_parent_indices)
    ):
        selected = paths[lineage].float()
        if next_first is not None:
            # Adjacent segments contain adjacent (not duplicated) MD samples.
            # This is therefore a physical one-sample TVT step, not a C0 jump.
            boundary_steps.append((next_first - selected[:, -1]).abs())
        next_first = selected[:, 0]
        segments.append(selected)
        lineage = parents[lineage].long()
    segments.reverse()
    trajectories = torch.cat(segments, dim=1).numpy()
    jumps = (
        torch.stack(boundary_steps, dim=1).amax(dim=1).numpy()
        if boundary_steps else np.zeros(count, dtype=np.float32)
    )
    if trajectories.shape[1] != visible_points:
        raise ValueError(
            f"lineage length {trajectories.shape[1]} differs from prediction length {visible_points}"
        )
    return trajectories, jumps


def save_figure(out_dir: Path, well: str, case: dict, prior: np.ndarray,
                legacy: np.ndarray, centered: np.ndarray, centered_mean: np.ndarray,
                centered_lineage_mean: np.ndarray,
                metrics: dict) -> None:
    md = np.asarray(case["md"])
    truth = np.asarray(case["true_tvt"])
    gr = np.asarray(case["gr"])
    visible = np.asarray(case["visible"], dtype=bool)
    anchor = int(np.flatnonzero(visible)[-1])
    figure, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True, constrained_layout=True)
    axes[0].plot(md, truth, color="black", lw=1.3, label="TVT true (audit)")
    axes[0].plot(md, prior, color="#059669", lw=1.0, label=f"spatial prior {metrics['prior_rmse']:.2f}")
    axes[0].plot(md, legacy, color="#64748b", lw=0.8, label=f"legacy PF {metrics['legacy_rmse']:.2f}")
    axes[0].plot(md, centered, color="#dc2626", lw=1.0, label=f"prior-centered PF MAP {metrics['centered_map_rmse']:.2f}")
    axes[0].plot(md, centered_mean, color="#7c3aed", lw=0.8, label=f"prior-centered PF mean {metrics['centered_mean_rmse']:.2f}")
    axes[0].plot(
        md, centered_lineage_mean, color="#ea580c", lw=1.0,
        label=f"global lineage mean {metrics['centered_lineage_mean_rmse']:.2f}",
    )
    axes[0].axvline(md[anchor], color="black", ls="--", lw=0.7)
    axes[0].set_ylabel("TVT (ft)")
    axes[0].set_title(well)
    axes[0].legend(fontsize=8, ncol=3)
    axes[1].plot(md, gr, color="black", lw=0.65, label="GR_h")
    axes[1].plot(md, projected_gr(prior, case), color="#059669", lw=0.7, label="Typewell(prior)")
    axes[1].plot(md, projected_gr(centered, case), color="#dc2626", lw=0.7, label="Typewell(centered PF)")
    axes[1].axvline(md[anchor], color="black", ls="--", lw=0.7)
    axes[1].set_xlabel("MD (ft)")
    axes[1].set_ylabel("GR")
    axes[1].legend(fontsize=8)
    figure.savefig(out_dir / f"{well}_comparison.png", dpi=170)
    plt.close(figure)


def pooled(frame: pd.DataFrame, column: str) -> float:
    return float(np.sqrt(np.average(np.square(frame[column]), weights=frame.n)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--particles", type=int, default=1024)
    parser.add_argument("--segment-ft", type=float, default=128.0)
    parser.add_argument("--prior-weight", type=float, default=0.15)
    parser.add_argument("--prior-sigma-floor-ft", type=float, default=2.0)
    parser.add_argument("--prior-max-residual-ft", type=float, default=30.0)
    parser.add_argument("--global-ncc-weight", type=float, default=0.0)
    parser.add_argument("--self-correlation-weight", type=float, default=0.0)
    parser.add_argument("--max-wells", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260728)
    args = parser.parse_args()
    prediction_dir = prediction_directory(args.prediction_root)
    files = sorted(prediction_dir.glob("*_predictions.csv"))
    if args.max_wells > 0 and len(files) > args.max_wells:
        indices = np.linspace(0, len(files) - 1, args.max_wells).round().astype(int)
        files = [files[int(index)] for index in indices]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    common = dict(
        n_particles=args.particles,
        segment_length_ft=args.segment_ft,
        include_anchor_candidate=True,
        self_correlation_weight=args.self_correlation_weight,
        global_ncc_weight=args.global_ncc_weight,
    )
    rows, failures = [], {}
    for number, prediction_path in enumerate(files, start=1):
        well = prediction_path.name.replace("_predictions.csv", "")
        try:
            case = load_case(args.data_dir / f"{well}.npz")
            prediction = pd.read_csv(prediction_path)
            prior, sigma = complete_prior(case, prediction, args.prior_sigma_floor_ft)
            seed = args.seed + int.from_bytes(
                hashlib.blake2b(well.encode("ascii"), digest_size=8).digest(), "little"
            ) % (2**31 - 1)
            legacy = run_segment_typewell_particle_filter(
                case["md"], case["z"], case["gr"], case["typewell_tvt"], case["typewell_gr"],
                case["input_tvt"], case["visible"],
                cfg=SegmentParticleFilterConfig(
                    **common, store_segment_particles=False
                ), device=args.device,
                generator=torch.Generator(device=args.device).manual_seed(seed),
            )
            centered = run_segment_typewell_particle_filter(
                case["md"], case["z"], case["gr"], case["typewell_tvt"], case["typewell_gr"],
                case["input_tvt"], case["visible"],
                cfg=SegmentParticleFilterConfig(
                    **common,
                    store_segment_particles=True,
                    roughening_u_ft=0.0,
                    external_prior_weight=args.prior_weight,
                    external_prior_sigma_ft=args.prior_sigma_floor_ft,
                    external_prior_max_residual_ft=args.prior_max_residual_ft,
                    include_external_prior_candidate=True,
                ),
                device=args.device,
                generator=torch.Generator(device=args.device).manual_seed(seed),
                external_prior_tvt=prior,
                external_prior_sigma_tvt=sigma,
            )
            visible = np.asarray(case["visible"], dtype=bool)
            future = ~visible
            truth = np.asarray(case["true_tvt"])
            legacy_map = legacy.tvt_map.numpy()
            centered_map = centered.tvt_map.numpy()
            centered_mean = centered.tvt_mean.numpy()
            centered_bank, boundary_steps = reconstruct_final_lineages(
                centered, int(future.sum())
            )
            final_weights = centered.final_weights.numpy().astype(np.float64)
            final_weights /= final_weights.sum()
            centered_lineage_mean = prior.copy()
            centered_lineage_mean[future] = final_weights @ centered_bank
            bank_error = np.sqrt(np.mean(
                np.square(centered_bank - truth[future][None, :]), axis=1
            ))
            metrics = {
                "well": well, "n": int(future.sum()),
                "prior_rmse": rmse(prior, truth, future),
                "legacy_rmse": rmse(legacy_map, truth, future),
                "centered_map_rmse": rmse(centered_map, truth, future),
                "centered_mean_rmse": rmse(centered_mean, truth, future),
                "centered_lineage_mean_rmse": rmse(
                    centered_lineage_mean, truth, future
                ),
                "centered_bank_oracle_rmse": float(bank_error.min()),
                "centered_bank_recall_2ft": int(np.any(bank_error <= 2.0)),
                "centered_bank_recall_5ft": int(np.any(bank_error <= 5.0)),
                "centered_bank_median_rmse": float(np.median(bank_error)),
                "median_max_boundary_step_ft": float(np.median(boundary_steps)),
                "maximum_boundary_step_ft": float(np.max(boundary_steps)),
            }
            metrics["centered_map_delta"] = metrics["centered_map_rmse"] - metrics["prior_rmse"]
            rows.append(metrics)
            # Keep completed wells recoverable if a later large lineage audit
            # is interrupted externally (for example by host memory pressure).
            pd.DataFrame(rows).to_csv(args.out_dir / "per_well.partial.csv", index=False)
            prediction_output = pd.DataFrame({
                "MD": np.asarray(case["md"])[future],
                "TVT_true_audit": truth[future],
                "TVT_spatial_prior": prior[future],
                "TVT_legacy_pf": legacy_map[future],
                "TVT_centered_pf_map": centered_map[future],
                "TVT_centered_pf_mean": centered_mean[future],
                "TVT_centered_lineage_mean": centered_lineage_mean[future],
                "TVT_centered_bank_oracle_audit": centered_bank[int(np.argmin(bank_error))],
            })
            prediction_output.to_csv(args.out_dir / f"{well}_predictions.csv", index=False)
            save_figure(
                args.out_dir, well, case, prior, legacy_map, centered_map,
                centered_mean, centered_lineage_mean, metrics,
            )
            print(json.dumps({"progress": f"{number}/{len(files)}", **metrics}), flush=True)
            # Stored particle lineages are intentionally large. Release each
            # well before loading the next one so an audit scales in well count.
            del legacy, centered, centered_bank
            gc.collect()
            if torch.cuda.is_available() and str(args.device).startswith("cuda"):
                torch.cuda.empty_cache()
        except Exception as error:
            failures[well] = repr(error)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(f"No wells evaluated: {failures}")
    frame.to_csv(args.out_dir / "per_well.csv", index=False)
    summary = {
        "wells": len(frame), "failures": failures,
        "pooled_prior": pooled(frame, "prior_rmse"),
        "pooled_legacy": pooled(frame, "legacy_rmse"),
        "pooled_centered_map": pooled(frame, "centered_map_rmse"),
        "pooled_centered_mean": pooled(frame, "centered_mean_rmse"),
        "pooled_centered_lineage_mean": pooled(
            frame, "centered_lineage_mean_rmse"
        ),
        "pooled_centered_bank_oracle": pooled(frame, "centered_bank_oracle_rmse"),
        "bank_recall_2ft": int(frame.centered_bank_recall_2ft.sum()),
        "bank_recall_5ft": int(frame.centered_bank_recall_5ft.sum()),
        "centered_map_improved_vs_prior": int((frame.centered_map_delta < 0.0).sum()),
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failures:
        (args.out_dir / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
