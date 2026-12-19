#!/usr/bin/env python3
"""Audit inference-safe energies relative to a spatial-kriging PF reference."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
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

from experiments.audit_spatial_prior_centered_pf import (  # noqa: E402
    complete_prior,
    prediction_directory,
    projected_gr,
    reconstruct_final_lineages,
)
from experiments.audit_stratigraphic_energy import (  # noqa: E402
    _fit_anchor_affine,
    _rank_correlation,
)
from experiments.run_segment_typewell_particle_filter_real import load_case  # noqa: E402
from models.reference_relative_curve_energy import (  # noqa: E402
    reference_relative_curve_energy,
)
from models.inference_safe_gr_likelihood import (  # noqa: E402
    fit_visible_gr_transfer,
    fit_visible_gr_transfer_gaussian_cv,
    visible_transfer_log_likelihood_ratio,
)
from models.ordered_event_curve_energy import (  # noqa: E402
    ordered_event_curve_energy,
)
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    interpolate_typewell_path,
    run_segment_typewell_particle_filter,
)


def _robust_z(values: np.ndarray, reference_index: int) -> np.ndarray:
    median = float(np.median(values))
    scale = max(1.4826 * float(np.median(np.abs(values - median))), 1.0e-6)
    result = (values - median) / scale
    return result - result[reference_index]


def _robust_transform_one(value: float, bank: np.ndarray, reference_index: int) -> float:
    median = float(np.median(bank))
    scale = max(1.4826 * float(np.median(np.abs(bank - median))), 1.0e-6)
    return float((value - bank[reference_index]) / scale)


def _rank_descending(score: np.ndarray, index: int) -> int:
    return int(np.sum(score > score[index]) + 1)


def _plot_well(
    out_path: Path,
    well: str,
    case: dict,
    prior: np.ndarray,
    bank: np.ndarray,
    errors: np.ndarray,
    scores: dict[str, np.ndarray],
    selected: dict[str, int],
    oracle: int,
    slope: float,
    offset: float,
) -> None:
    md = np.asarray(case["md"])
    visible = np.asarray(case["visible"], dtype=bool)
    future = ~visible
    truth = np.asarray(case["true_tvt"])
    full = np.repeat(prior[None], len(bank), axis=0)
    full[:, future] = bank
    unrestricted = selected["signal_score"]
    trusted = selected["lcb_trust_005"]
    derivative_trusted = selected["derivative_trust_005"]
    eligible = scores["structural_cost"] <= 0.05
    trusted_oracle = int(np.flatnonzero(eligible)[np.argmin(errors[eligible])])
    figure, axes = plt.subplots(3, 1, figsize=(16, 12), constrained_layout=True)
    for index in np.flatnonzero(eligible):
        axes[0].plot(md, full[index], color="#94a3b8", lw=0.35, alpha=0.35)
    axes[0].plot(md, truth, color="black", lw=1.3, label="TVT true (audit)")
    axes[0].plot(md, prior, color="#16a34a", lw=1.1, label="spatial reference")
    axes[0].plot(md, full[unrestricted], color="#7c3aed", lw=0.9,
                 label=f"unrestricted signal: {errors[unrestricted]:.2f} ft")
    axes[0].plot(md, full[trusted], color="#dc2626", lw=1.0,
                 label=f"trusted LCB: {errors[trusted]:.2f} ft")
    axes[0].plot(md, full[derivative_trusted], color="#0284c7", lw=1.0,
                 label=f"trusted derivative: {errors[derivative_trusted]:.2f} ft")
    axes[0].plot(md, full[trusted_oracle], color="#ea580c", lw=0.9, ls=":",
                 label=f"trusted oracle: {errors[trusted_oracle]:.2f} ft")
    axes[0].plot(md, full[oracle], color="#0f766e", lw=0.9, ls="--",
                 label=f"bank oracle: {errors[oracle]:.2f} ft")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].set_title(well)
    axes[0].legend(fontsize=7, ncol=3)

    observed = np.asarray(case["gr"])
    axes[1].plot(md, observed, color="black", lw=0.55, label="GR_h")
    axes[1].plot(md, slope * projected_gr(prior, case) + offset,
                 color="#16a34a", lw=0.8, label="reference projection")
    axes[1].plot(md, slope * projected_gr(full[unrestricted], case) + offset,
                 color="#7c3aed", lw=0.65, label="unrestricted signal")
    axes[1].plot(md, slope * projected_gr(full[trusted], case) + offset,
                 color="#dc2626", lw=0.7, label="trusted LCB")
    axes[1].plot(md, slope * projected_gr(full[derivative_trusted], case) + offset,
                 color="#0284c7", lw=0.7, label="trusted derivative")
    axes[1].plot(md, slope * projected_gr(full[trusted_oracle], case) + offset,
                 color="#ea580c", lw=0.65, ls=":", label="trusted oracle")
    axes[1].set_ylabel("GR")
    axes[1].legend(fontsize=7, ncol=3)

    score = scores["signal_struct_025"]
    axes[2].scatter(score[~eligible], errors[~eligible], s=7, alpha=0.18,
                    color="#94a3b8", label="outside trust region")
    axes[2].scatter(score[eligible], errors[eligible], s=14, alpha=0.6,
                    color="#0284c7", label="eligible")
    axes[2].scatter(score[oracle], errors[oracle], s=55, color="#0f766e", label="oracle")
    ref = int(np.argmin(np.mean(np.abs(bank - prior[future][None]), axis=1)))
    axes[2].scatter(score[ref], errors[ref], s=55, color="#16a34a", label="reference")
    axes[2].set_xlabel("relative score: signal - 0.25 structural cost")
    axes[2].set_ylabel("TVT RMSE (ft, audit)")
    axes[2].scatter(score[trusted], errors[trusted], s=55, color="#dc2626",
                    label="trusted selection")
    axes[2].legend(fontsize=8)
    figure.savefig(out_path, dpi=170)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-root", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--max-wells", type=int, default=4)
    parser.add_argument(
        "--wells", default="",
        help="Optional comma-separated well IDs; overrides evenly spaced selection.",
    )
    parser.add_argument("--save-banks", action="store_true")
    parser.add_argument("--seed", type=int, default=20260728)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(prediction_directory(args.prediction_root).glob("*_predictions.csv"))
    if args.wells:
        requested = [item.strip() for item in args.wells.split(",") if item.strip()]
        by_well = {path.name.replace("_predictions.csv", ""): path for path in files}
        missing = [well for well in requested if well not in by_well]
        if missing:
            raise FileNotFoundError(f"Missing prediction files for wells: {missing}")
        files = [by_well[well] for well in requested]
    elif args.max_wells > 0 and len(files) > args.max_wells:
        index = np.linspace(0, len(files) - 1, args.max_wells).round().astype(int)
        files = [files[int(item)] for item in index]

    rows: list[dict] = []
    curve_frames: list[pd.DataFrame] = []
    metric_names = (
        "residual_gain", "derivative_gain", "ncc_gain", "residual_lcb",
        "signal_score", "signal_struct_010", "signal_struct_025",
        "signal_struct_050", "lcb_struct_025", "derivative_trust_005",
        "signal_trust_005", "lcb_trust_005", "transfer_residual_gain",
        "transfer_derivative_gain", "transfer_data_gain",
        "transfer_posterior_025", "transfer_posterior_050",
        "transfer_posterior_100",
        "gaussian_residual_gain", "gaussian_derivative_gain",
        "gaussian_data_gain", "gaussian_posterior_025",
        "gaussian_posterior_050", "gaussian_posterior_100",
        "event_direction_gain", "event_magnitude_gain",
        "event_block_gain", "event_score",
    )
    for position, prediction_path in enumerate(files, start=1):
        well = prediction_path.name.replace("_predictions.csv", "")
        case = load_case(args.data_dir / f"{well}.npz")
        prior, sigma = complete_prior(case, pd.read_csv(prediction_path), 2.0)
        seed = args.seed + int.from_bytes(
            hashlib.blake2b(well.encode("ascii"), digest_size=8).digest(), "little"
        ) % (2**31 - 1)
        pf = run_segment_typewell_particle_filter(
            case["md"], case["z"], case["gr"], case["typewell_tvt"], case["typewell_gr"],
            case["input_tvt"], case["visible"],
            cfg=SegmentParticleFilterConfig(
                n_particles=args.particles,
                segment_length_ft=128.0,
                include_anchor_candidate=True,
                store_segment_particles=True,
                global_ncc_weight=0.25,
                roughening_u_ft=0.0,
                external_prior_weight=0.15,
                external_prior_sigma_ft=2.0,
                external_prior_max_residual_ft=30.0,
                include_external_prior_candidate=True,
            ),
            device=args.device,
            generator=torch.Generator(device=args.device).manual_seed(seed),
            external_prior_tvt=prior,
            external_prior_sigma_tvt=sigma,
        )
        visible = np.asarray(case["visible"], dtype=bool)
        future = ~visible
        bank, _ = reconstruct_final_lineages(pf, int(future.sum()))
        dev = torch.device(args.device)
        bank_t = torch.as_tensor(bank, device=dev, dtype=torch.float32)
        full_bank = np.repeat(prior[None], len(bank), axis=0)
        full_bank[:, future] = bank
        full_bank_t = torch.as_tensor(full_bank, device=dev, dtype=torch.float32)
        projected, valid = interpolate_typewell_path(
            bank_t,
            torch.as_tensor(case["typewell_tvt"], device=dev, dtype=torch.float32),
            torch.as_tensor(case["typewell_gr"], device=dev, dtype=torch.float32),
        )
        if not bool(valid.all()):
            raise RuntimeError(f"{well}: candidate outside Typewell support")
        prior_projection = projected_gr(prior, case)
        slope, offset = _fit_anchor_affine(
            prior_projection, np.asarray(case["gr"]), visible
        )
        observed_future = np.asarray(case["gr"])[future]
        visible_gr = np.asarray(case["gr"])[visible]
        signal_scale = max(
            1.4826 * float(np.median(np.abs(visible_gr - np.median(visible_gr)))), 1.0
        )
        sample_step = float(np.median(np.diff(np.asarray(case["md"])[future])))
        full_projected, full_valid = interpolate_typewell_path(
            full_bank_t,
            torch.as_tensor(case["typewell_tvt"], device=dev, dtype=torch.float32),
            torch.as_tensor(case["typewell_gr"], device=dev, dtype=torch.float32),
        )
        if not bool(full_valid.all()):
            raise RuntimeError(f"{well}: full candidate outside Typewell support")
        transfer_model = fit_visible_gr_transfer(
            prior_projection,
            np.asarray(case["gr"]),
            visible,
            sample_step,
        )
        prediction_start = int(np.flatnonzero(visible)[-1]) + 1
        transfer = visible_transfer_log_likelihood_ratio(
            torch.as_tensor(case["gr"], device=dev, dtype=torch.float32),
            full_projected,
            torch.as_tensor(prior_projection, device=dev, dtype=torch.float32),
            prediction_start,
            transfer_model,
            full_bank_t,
            torch.as_tensor(prior, device=dev, dtype=torch.float32),
            torch.as_tensor(sigma, device=dev, dtype=torch.float32),
        )
        gaussian_model = fit_visible_gr_transfer_gaussian_cv(
            prior_projection,
            np.asarray(case["gr"]),
            visible,
            sample_step,
        )
        gaussian = visible_transfer_log_likelihood_ratio(
            torch.as_tensor(case["gr"], device=dev, dtype=torch.float32),
            full_projected,
            torch.as_tensor(prior_projection, device=dev, dtype=torch.float32),
            prediction_start,
            gaussian_model,
            full_bank_t,
            torch.as_tensor(prior, device=dev, dtype=torch.float32),
            torch.as_tensor(sigma, device=dev, dtype=torch.float32),
        )
        energy = reference_relative_curve_energy(
            torch.as_tensor(observed_future, device=dev, dtype=torch.float32),
            slope * projected + offset,
            torch.as_tensor(
                slope * prior_projection[future] + offset, device=dev, dtype=torch.float32
            ),
            bank_t,
            torch.as_tensor(prior[future], device=dev, dtype=torch.float32),
            torch.as_tensor(sigma[future], device=dev, dtype=torch.float32),
            sample_step,
            signal_scale,
        )
        event_energy = ordered_event_curve_energy(
            torch.as_tensor(observed_future, device=dev, dtype=torch.float32),
            slope * projected + offset,
            torch.as_tensor(
                slope * prior_projection[future] + offset,
                device=dev, dtype=torch.float32,
            ),
            sample_step,
        )
        scores = {
            name: energy[name].detach().cpu().numpy()
            for name in ("residual_gain", "derivative_gain", "ncc_gain", "residual_lcb", "signal_score")
        }
        scores.update({
            name: event_energy[name].detach().cpu().numpy()
            for name in (
                "event_direction_gain", "event_magnitude_gain",
                "event_block_gain", "event_score",
            )
        })
        scores.update({
            name: transfer[name].detach().cpu().numpy()
            for name in (
                "transfer_residual_gain", "transfer_derivative_gain",
                "transfer_data_gain", "transfer_posterior_025",
                "transfer_posterior_050", "transfer_posterior_100",
            )
        })
        scores.update({
            name.replace("transfer_", "gaussian_"): gaussian[name].detach().cpu().numpy()
            for name in (
                "transfer_residual_gain", "transfer_derivative_gain",
                "transfer_data_gain", "transfer_posterior_025",
                "transfer_posterior_050", "transfer_posterior_100",
            )
        })
        reference_index = int(energy["reference_index"])
        structural = energy["structural_cost"].cpu().numpy()
        lcb_z = _robust_z(scores["residual_lcb"], reference_index)
        scores.update({
            "signal_struct_010": scores["signal_score"] - 0.10 * structural,
            "signal_struct_025": scores["signal_score"] - 0.25 * structural,
            "signal_struct_050": scores["signal_score"] - 0.50 * structural,
            "lcb_struct_025": lcb_z - 0.25 * structural,
            "structural_cost": structural,
        })
        trust_005 = structural <= 0.05
        for output_name, source_name in (
            ("derivative_trust_005", "derivative_gain"),
            ("signal_trust_005", "signal_score"),
            ("lcb_trust_005", "residual_lcb"),
        ):
            scores[output_name] = np.where(
                trust_005, scores[source_name], -1.0e6 - structural
            )
        truth = np.asarray(case["true_tvt"])[future]
        errors = np.sqrt(np.mean(np.square(bank - truth[None]), axis=1))
        oracle = int(np.argmin(errors))
        truth_full = np.asarray(case["true_tvt"], dtype=np.float32)
        probe_tvt = torch.as_tensor(
            np.stack([prior, truth_full]), device=dev, dtype=torch.float32
        )
        probe_projected, probe_valid = interpolate_typewell_path(
            probe_tvt,
            torch.as_tensor(case["typewell_tvt"], device=dev, dtype=torch.float32),
            torch.as_tensor(case["typewell_gr"], device=dev, dtype=torch.float32),
        )
        if not bool(probe_valid.all()):
            raise RuntimeError(f"{well}: audit truth outside Typewell support")
        # The reference-relative probe expects calibrated candidate projections.
        probe_relative = reference_relative_curve_energy(
            torch.as_tensor(observed_future, device=dev, dtype=torch.float32),
            slope * probe_projected[:, future] + offset,
            torch.as_tensor(
                slope * prior_projection[future] + offset, device=dev, dtype=torch.float32
            ),
            probe_tvt[:, future],
            torch.as_tensor(prior[future], device=dev, dtype=torch.float32),
            torch.as_tensor(sigma[future], device=dev, dtype=torch.float32),
            sample_step,
            signal_scale,
        )
        probe_event = ordered_event_curve_energy(
            torch.as_tensor(observed_future, device=dev, dtype=torch.float32),
            slope * probe_projected[:, future] + offset,
            torch.as_tensor(
                slope * prior_projection[future] + offset,
                device=dev, dtype=torch.float32,
            ),
            sample_step,
        )
        probe_transfer = visible_transfer_log_likelihood_ratio(
            torch.as_tensor(case["gr"], device=dev, dtype=torch.float32),
            probe_projected,
            torch.as_tensor(prior_projection, device=dev, dtype=torch.float32),
            prediction_start,
            transfer_model,
            probe_tvt,
            torch.as_tensor(prior, device=dev, dtype=torch.float32),
            torch.as_tensor(sigma, device=dev, dtype=torch.float32),
        )
        probe_gaussian = visible_transfer_log_likelihood_ratio(
            torch.as_tensor(case["gr"], device=dev, dtype=torch.float32),
            probe_projected,
            torch.as_tensor(prior_projection, device=dev, dtype=torch.float32),
            prediction_start,
            gaussian_model,
            probe_tvt,
            torch.as_tensor(prior, device=dev, dtype=torch.float32),
            torch.as_tensor(sigma, device=dev, dtype=torch.float32),
        )
        truth_scores = {
            name: float(probe_relative[name][1].cpu())
            for name in ("residual_gain", "derivative_gain", "ncc_gain", "residual_lcb")
        }
        truth_scores["signal_score"] = (
            _robust_transform_one(truth_scores["residual_gain"], scores["residual_gain"], reference_index)
            + 0.5 * _robust_transform_one(
                truth_scores["derivative_gain"], scores["derivative_gain"], reference_index
            )
            + 0.25 * _robust_transform_one(
                truth_scores["ncc_gain"], scores["ncc_gain"], reference_index
            )
        )
        for name in (
            "event_direction_gain", "event_magnitude_gain",
            "event_block_gain", "event_score",
        ):
            truth_scores[name] = float(probe_event[name][1].cpu())
        truth_structural = float(probe_relative["structural_cost"][1].cpu())
        truth_lcb_z = _robust_transform_one(
            truth_scores["residual_lcb"], scores["residual_lcb"], reference_index
        )
        truth_scores.update({
            "signal_struct_010": truth_scores["signal_score"] - 0.10 * truth_structural,
            "signal_struct_025": truth_scores["signal_score"] - 0.25 * truth_structural,
            "signal_struct_050": truth_scores["signal_score"] - 0.50 * truth_structural,
            "lcb_struct_025": truth_lcb_z - 0.25 * truth_structural,
            "derivative_trust_005": (
                truth_scores["derivative_gain"] if truth_structural <= 0.05 else -1.0e6
            ),
            "signal_trust_005": (
                truth_scores["signal_score"] if truth_structural <= 0.05 else -1.0e6
            ),
            "lcb_trust_005": truth_lcb_z if truth_structural <= 0.05 else -1.0e6,
        })
        for prefix, probe in (("transfer", probe_transfer), ("gaussian", probe_gaussian)):
            for suffix in (
                "residual_gain", "derivative_gain", "data_gain",
                "posterior_025", "posterior_050", "posterior_100",
            ):
                truth_scores[f"{prefix}_{suffix}"] = float(
                    probe[f"transfer_{suffix}"][1].cpu()
                )
        selected = {name: int(np.argmax(scores[name])) for name in metric_names}
        prior_error = float(np.sqrt(np.mean(np.square(prior[future] - truth))))
        for name in metric_names:
            order = np.argsort(scores[name])[::-1]
            eligible = scores[name] > -1.0e5
            eligible_indices = np.flatnonzero(eligible)
            top = order[: min(64, int(eligible.sum()))]
            oracle_eligible = bool(eligible[oracle])
            if len(top) == 0:
                raise RuntimeError(f"{well}/{name}: no eligible curve")
            rows.append({
                "well": well,
                "n": int(future.sum()),
                "metric": name,
                "prior_rmse": prior_error,
                "selected_rmse": float(errors[selected[name]]),
                "oracle_rmse": float(errors[oracle]),
                "oracle_rank": (
                    _rank_descending(
                        scores[name][eligible],
                        int(np.flatnonzero(eligible_indices == oracle)[0]),
                    )
                    if oracle_eligible else int(eligible.sum()) + 1
                ),
                "oracle_eligible": int(oracle_eligible),
                "reference_rank": _rank_descending(scores[name], reference_index),
                "exact_truth_rank": int(1 + np.sum(scores[name] > truth_scores[name])),
                "exact_truth_score": float(truth_scores[name]),
                "exact_truth_eligible": int(truth_scores[name] > -1.0e5),
                "eligible_curves": int(eligible.sum()),
                "spearman_score_vs_negative_rmse": _rank_correlation(
                    scores[name][eligible], -errors[eligible]
                ),
                "top64_rmse_mean": float(errors[top].mean()),
                "top64_rmse_std": float(errors[top].std()),
                "top64_oracle": float(errors[top].min()),
                "gaussian_blur_ft": float(gaussian_model.blur_ft),
            })
        curve_frames.append(pd.DataFrame({
            "well": well,
            "curve": np.arange(len(bank)),
            "tvt_rmse_audit": errors,
            "structural_cost": structural,
            **scores,
        }))
        if args.save_banks:
            np.savez_compressed(
                args.out_dir / f"{well}_curve_bank_audit.npz",
                md=np.asarray(case["md"], dtype=np.float32),
                visible=visible,
                gr=np.asarray(case["gr"], dtype=np.float32),
                prior=prior,
                sigma=sigma,
                truth=truth_full,
                bank=bank.astype(np.float32),
                typewell_tvt=np.asarray(case["typewell_tvt"], dtype=np.float32),
                typewell_gr=np.asarray(case["typewell_gr"], dtype=np.float32),
            )
        _plot_well(
            args.out_dir / f"{well}_relative_energy.png", well, case, prior, bank,
            errors, scores, selected, oracle, slope, offset,
        )
        pd.DataFrame(rows).to_csv(args.out_dir / "per_metric.partial.csv", index=False)
        print(json.dumps({
            "progress": f"{position}/{len(files)}", "well": well,
            "prior_rmse": prior_error, "oracle_rmse": float(errors[oracle]),
            "signal_selected_rmse": float(errors[selected["signal_score"]]),
            "regularized_selected_rmse": float(errors[selected["signal_struct_025"]]),
        }), flush=True)
        del pf, bank_t, full_bank_t, projected, full_projected, energy, event_energy, transfer, gaussian
        gc.collect()
        if torch.cuda.is_available() and str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()

    frame = pd.DataFrame(rows)
    frame.to_csv(args.out_dir / "per_metric.csv", index=False)
    pd.concat(curve_frames, ignore_index=True).to_csv(
        args.out_dir / "per_curve_scores.csv", index=False
    )
    summary_rows = []
    for metric, group in frame.groupby("metric", sort=False):
        summary_rows.append({
            "metric": metric,
            "pooled_prior_rmse": float(np.sqrt(np.average(group.prior_rmse ** 2, weights=group.n))),
            "pooled_selected_rmse": float(np.sqrt(np.average(group.selected_rmse ** 2, weights=group.n))),
            "pooled_oracle_rmse": float(np.sqrt(np.average(group.oracle_rmse ** 2, weights=group.n))),
            "improved_wells": int((group.selected_rmse < group.prior_rmse).sum()),
            "mean_oracle_rank": float(group.oracle_rank.mean()),
            "mean_exact_truth_rank": float(group.exact_truth_rank.mean()),
            "mean_spearman": float(group.spearman_score_vs_negative_rmse.mean()),
            "mean_top64_rmse": float(group.top64_rmse_mean.mean()),
            "mean_top64_std": float(group.top64_rmse_std.mean()),
        })
    summary = pd.DataFrame(summary_rows).sort_values("pooled_selected_rmse")
    summary.to_csv(args.out_dir / "summary.csv", index=False)
    report = {
        "wells": len(files),
        "particles": args.particles,
        "best_metric": summary.iloc[0].to_dict(),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
