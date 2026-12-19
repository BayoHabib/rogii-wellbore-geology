#!/usr/bin/env python3
"""Evaluate one atomic matching loss on a frozen real PF/MCMC path bank."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_segment_typewell_particle_filter_real import load_case  # noqa: E402
from experiments.run_anisotropic_unet_alignment import robust_z  # noqa: E402
from experiments.run_typewell_path_mcmc_real import (  # noqa: E402
    DEFAULT_DENOISER,
    prepare_matching_signals,
)
from models.segment_typewell_particle_filter import interpolate_typewell_path  # noqa: E402
from models.typewell_matching_loss_search import (  # noqa: E402
    fit_fixed_visible_normalization,
    fit_fixed_domain_normalization,
    score_fixed_visible_huber_paths,
    score_fixed_visible_huber_paths_by_segment,
    score_multiscale_transition_paths,
    smooth_signal_physical,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--well-id", required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--denoiser-checkpoint", type=Path, default=DEFAULT_DENOISER)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoothing-ft", type=float, default=4.0)
    parser.add_argument(
        "--normalization-scope", choices=("visible", "global"), default="visible"
    )
    parser.add_argument("--huber-delta", type=float, default=0.5)
    parser.add_argument(
        "--evaluation-target",
        choices=("frozen_bank", "oracle_projection", "raw_gr"),
        default="frozen_bank",
    )
    parser.add_argument(
        "--score-name", choices=("s1_huber", "s2_transition"), default="s1_huber"
    )
    parser.add_argument("--transition-lags-ft", type=float, nargs="+", default=(8.0, 24.0, 64.0))
    parser.add_argument("--transition-softness", type=float, default=0.35)
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def descending_rank(values: np.ndarray, index: int) -> int:
    return int(np.sum(values > values[index]) + 1)


def local_phase_audit(
    md: np.ndarray,
    observed: np.ndarray,
    reference: np.ndarray,
    *,
    segment_ft: float = 100.0,
    maximum_lag_ft: float = 20.0,
) -> pd.DataFrame:
    step = max(float(np.median(np.diff(md))), 1.0e-6)
    segment_points = max(12, int(round(segment_ft / step)))
    maximum_lag = max(1, int(round(maximum_lag_ft / step)))
    rows = []
    for first in range(0, len(md) - 11, segment_points):
        last = min(len(md), first + segment_points)
        x = observed[first:last]
        y = reference[first:last]
        if len(x) < 12:
            continue
        best_correlation = -1.0
        best_lag = 0
        zero_correlation = np.nan
        for lag in range(-maximum_lag, maximum_lag + 1):
            if lag < 0:
                xa, ya = x[-lag:], y[:lag]
            elif lag > 0:
                xa, ya = x[:-lag], y[lag:]
            else:
                xa, ya = x, y
            if len(xa) < 8:
                continue
            xa = xa - np.mean(xa)
            ya = ya - np.mean(ya)
            denominator = float(np.linalg.norm(xa) * np.linalg.norm(ya))
            correlation = float(np.dot(xa, ya) / denominator) if denominator > 1.0e-8 else 0.0
            if lag == 0:
                zero_correlation = correlation
            if correlation > best_correlation:
                best_correlation = correlation
                best_lag = lag
        rows.append(
            {
                "md_start": float(md[first]),
                "md_end": float(md[last - 1]),
                "zero_lag_correlation": float(zero_correlation),
                "best_correlation": best_correlation,
                "best_lag_ft": best_lag * step,
                "correlation_gain": best_correlation - float(zero_correlation),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    case = load_case(args.npz_root / f"{args.well_id}.npz")
    with np.load(args.bank) as archive:
        bank = {name: np.asarray(archive[name]) for name in archive.files}
    if args.well_id not in args.bank.name:
        raise ValueError("bank filename does not identify the requested well")
    required_bank_signals = {"gr_synt", "typewell_gr", "typewell_tvt"}
    missing = required_bank_signals.difference(bank)
    if missing:
        raise ValueError(f"frozen bank is missing exact matching signals: {sorted(missing)}")
    typewell_gr = np.asarray(bank["typewell_gr"], dtype=np.float32)
    future_count = len(bank["md"])
    if "gr_synt_full" in bank:
        target_full = np.asarray(bank["gr_synt_full"], dtype=np.float32)
        if target_full.shape != np.asarray(case["md"]).shape:
            raise ValueError("frozen full target is not aligned with the real MD grid")
    else:
        # Backward-compatible verification for banks generated before the full
        # frozen denoiser target was archived.
        signal_args = SimpleNamespace(
            target_source="denoiser",
            denoiser_checkpoint=args.denoiser_checkpoint,
            denoiser_window_batch_size=32,
            enable_visible_amplitude_calibration=False,
        )
        target_full, current_typewell_gr, _, _ = prepare_matching_signals(
            case, signal_args, device
        )
        if not np.array_equal(current_typewell_gr, typewell_gr):
            raise ValueError("checkpoint Typewell signal differs from the frozen bank")
    if not np.array_equal(target_full[-future_count:], bank["gr_synt"]):
        raise ValueError("full frozen target differs from the bank future target")
    if not np.array_equal(np.asarray(case["md"])[-future_count:], bank["md"]):
        raise ValueError("frozen bank MD grid is not the suffix of the real case")
    if args.evaluation_target == "oracle_projection":
        oracle_full, oracle_valid = interpolate_typewell_path(
            torch.as_tensor(case["true_tvt"], dtype=torch.float32, device=device),
            torch.as_tensor(bank["typewell_tvt"], dtype=torch.float32, device=device),
            torch.from_numpy(typewell_gr).to(device),
        )
        if not bool(oracle_valid.all()):
            raise ValueError("true TVT extends outside the Typewell support")
        normalization_target = oracle_full.cpu().numpy()
        observed_future = normalization_target[-future_count:]
    elif args.evaluation_target == "raw_gr":
        normalization_target = robust_z(np.asarray(case["gr"], dtype=np.float32))
        observed_future = normalization_target[-future_count:]
    else:
        normalization_target = target_full
        observed_future = np.asarray(bank["gr_synt"], dtype=np.float32)
    visible = np.asarray(case["visible"], dtype=bool)
    input_tvt = np.asarray(case["input_tvt"], dtype=np.float32)
    visible_path = torch.from_numpy(input_tvt[visible]).float().to(device)
    visible_projected, visible_valid = interpolate_typewell_path(
        visible_path,
        torch.as_tensor(case["typewell_tvt"], dtype=torch.float32, device=device),
        torch.from_numpy(typewell_gr).float().to(device),
    )
    if int(visible_valid.sum().item()) < 8:
        raise ValueError("fewer than eight visible TVT points lie inside Typewell support")
    visible_observed = torch.from_numpy(normalization_target[visible]).float().to(device)
    visible_md = torch.from_numpy(np.asarray(case["md"])[visible]).float().to(device)
    # The known interval can extend slightly beyond the finite Typewell axis.
    # Normalization is fitted only on the physical intersection; invalid edge
    # points must not invalidate an otherwise usable well.
    visible_projected = visible_projected[visible_valid]
    visible_observed = visible_observed[visible_valid]
    visible_md = visible_md[visible_valid]
    if args.normalization_scope == "visible":
        normalization = fit_fixed_visible_normalization(
            visible_observed,
            visible_projected,
            visible_md,
            smoothing_ft=args.smoothing_ft,
        )
    else:
        normalization = fit_fixed_domain_normalization(
            torch.from_numpy(observed_future).to(device),
            torch.from_numpy(np.asarray(bank["md"], dtype=np.float32)).to(device),
            torch.from_numpy(typewell_gr).to(device),
            torch.from_numpy(np.asarray(bank["typewell_tvt"], dtype=np.float32)).to(device),
            smoothing_ft=args.smoothing_ft,
        )
    visible_observed_smooth = smooth_signal_physical(
        visible_observed,
        visible_md,
        args.smoothing_ft,
    )
    visible_projected_smooth = smooth_signal_physical(
        visible_projected,
        visible_md,
        args.smoothing_ft,
    )
    visible_observed_normalized = (
        visible_observed_smooth - normalization.observed_center
    ) / normalization.observed_scale
    visible_projected_normalized = (
        visible_projected_smooth - normalization.projected_center
    ) / normalization.projected_scale
    visible_fidelity_rmse = float(
        torch.sqrt(
            torch.mean(
                (visible_observed_normalized - visible_projected_normalized).square()
            )
        ).item()
    )

    bank_paths = np.asarray(bank["paths"], dtype=np.float32)
    truth = np.asarray(bank["true_tvt"], dtype=np.float32)
    anchor = np.full_like(truth, truth[0])
    paths = np.concatenate([bank_paths, truth[None], anchor[None]], axis=0)
    labels = np.array(
        ["bank"] * len(bank_paths) + ["truth_injected", "anchor"], dtype=object
    )
    score_args = (
        torch.from_numpy(paths).to(device),
        torch.from_numpy(np.asarray(bank["md"], dtype=np.float32)).to(device),
        torch.from_numpy(observed_future).to(device),
        torch.from_numpy(np.asarray(bank["typewell_tvt"], dtype=np.float32)).to(device),
        torch.from_numpy(typewell_gr).to(device),
        normalization,
    )
    if args.score_name == "s1_huber":
        score = score_fixed_visible_huber_paths(
            *score_args, huber_delta=args.huber_delta, batch_size=args.batch_size
        ).cpu().numpy()
        segment_score = score_fixed_visible_huber_paths_by_segment(
            *score_args,
            segment_ft=100.0,
            huber_delta=args.huber_delta,
            batch_size=args.batch_size,
        ).cpu().numpy()
        np.savez_compressed(
            args.out_dir / "candidate_segment_scores_100ft.npz",
            score=segment_score,
            candidate=np.arange(len(paths), dtype=np.int64),
        )
        score_label = "S1: -Huber visible-normalise, lissage 4 ft"
    else:
        score = score_multiscale_transition_paths(
            *score_args,
            lag_ft=tuple(args.transition_lags_ft),
            transition_softness=args.transition_softness,
            batch_size=args.batch_size,
        ).cpu().numpy()
        score_label = "S2: concordance des transitions multi-echelles"
    truth_projected, truth_projected_valid = interpolate_typewell_path(
        torch.from_numpy(truth).to(device),
        torch.from_numpy(np.asarray(bank["typewell_tvt"], dtype=np.float32)).to(device),
        torch.from_numpy(typewell_gr).to(device),
    )
    if not bool(truth_projected_valid.all()):
        raise ValueError("true future TVT extends outside the Typewell support")
    bank_md_tensor = torch.from_numpy(np.asarray(bank["md"], dtype=np.float32)).to(device)
    observed_smooth = smooth_signal_physical(
        torch.from_numpy(observed_future).to(device), bank_md_tensor, args.smoothing_ft
    )
    truth_smooth = smooth_signal_physical(
        truth_projected, bank_md_tensor, args.smoothing_ft
    )
    observed_normalized = (
        observed_smooth - normalization.observed_center
    ) / normalization.observed_scale
    truth_normalized = (
        truth_smooth - normalization.projected_center
    ) / normalization.projected_scale
    normalized_residual = (observed_normalized - truth_normalized).abs()
    residual_100ft = smooth_signal_physical(
        normalized_residual, bank_md_tensor, 100.0
    )
    fidelity_correlation = float(
        torch.corrcoef(torch.stack([observed_normalized, truth_normalized]))[0, 1].item()
    )
    fidelity_rmse = float(
        torch.sqrt(torch.mean((observed_normalized - truth_normalized).square())).item()
    )
    phase_frame = local_phase_audit(
        np.asarray(bank["md"], dtype=np.float32),
        observed_normalized.cpu().numpy(),
        truth_normalized.cpu().numpy(),
    )
    phase_frame.to_csv(args.out_dir / "local_phase_100ft.csv", index=False)
    rmse = np.sqrt(np.mean((paths[:, 1:] - truth[None, 1:]) ** 2, axis=1))
    frame = pd.DataFrame(
        {"candidate": np.arange(len(paths)), "kind": labels, "score": score, "tvt_rmse": rmse}
    )
    frame.to_csv(args.out_dir / "candidate_scores.csv", index=False)
    selected = int(np.argmax(score))
    truth_index = len(bank_paths)
    anchor_index = truth_index + 1
    bank_oracle = int(np.argmin(rmse[: len(bank_paths)]))
    bank_selected = int(np.argmax(score[: len(bank_paths)]))
    operational_indices = np.concatenate(
        [np.arange(len(bank_paths), dtype=np.int64), np.array([anchor_index])]
    )
    operational_selected = int(
        operational_indices[np.argmax(score[operational_indices])]
    )
    summary = {
        "well_id": args.well_id,
        "bank": str(args.bank),
        "signal_source": "checkpoint_visible_and_identical_frozen_bank_future",
        "evaluation_target": args.evaluation_target,
        "device": str(device),
        "smoothing_ft": args.smoothing_ft,
        "normalization_scope": args.normalization_scope,
        "huber_delta": args.huber_delta,
        "score_name": args.score_name,
        "transition_lags_ft": list(args.transition_lags_ft),
        "transition_softness": args.transition_softness,
        "normalization": normalization.__dict__,
        "visible_fidelity_normalized_rmse": visible_fidelity_rmse,
        "candidate_count": int(len(paths)),
        "selected_candidate": selected,
        "selected_kind": str(labels[selected]),
        "selected_rmse": float(rmse[selected]),
        "bank_selected_candidate": bank_selected,
        "bank_selected_rmse": float(rmse[bank_selected]),
        "operational_selected_candidate": operational_selected,
        "operational_selected_kind": str(labels[operational_selected]),
        "operational_selected_rmse": float(rmse[operational_selected]),
        "truth_rank": descending_rank(score, truth_index),
        "anchor_rank": descending_rank(score, anchor_index),
        "anchor_rmse": float(rmse[anchor_index]),
        "bank_oracle_rank": descending_rank(score, bank_oracle),
        "bank_oracle_rmse": float(rmse[bank_oracle]),
        "target_truth_correlation_4ft": fidelity_correlation,
        "target_truth_normalized_rmse_4ft": fidelity_rmse,
        "target_truth_residual_100ft_p90": float(
            torch.quantile(residual_100ft, 0.90).item()
        ),
        "local_phase_abs_lag_ft_median": float(phase_frame["best_lag_ft"].abs().median()),
        "local_phase_abs_lag_ft_p90": float(phase_frame["best_lag_ft"].abs().quantile(0.90)),
        "local_phase_zero_correlation_median": float(phase_frame["zero_lag_correlation"].median()),
        "local_phase_best_correlation_median": float(phase_frame["best_correlation"].median()),
        "local_phase_fraction_gain_gt_0_1": float((phase_frame["correlation_gain"] > 0.10).mean()),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    axes[0, 0].scatter(score[: len(bank_paths)], rmse[: len(bank_paths)], s=12, alpha=0.45)
    axes[0, 0].scatter(score[truth_index], rmse[truth_index], marker="*", s=140, label="truth")
    axes[0, 0].scatter(score[anchor_index], rmse[anchor_index], marker="D", s=60, label="anchor")
    axes[0, 0].set_xlabel(score_label)
    axes[0, 0].set_ylabel("RMSE TVT (ft), audit")
    axes[0, 0].legend()
    md = np.asarray(bank["md"])
    axes[0, 1].plot(md, truth, color="black", linewidth=2, label="TVT true")
    axes[0, 1].plot(md, paths[selected], linewidth=1.4, label=f"selection {rmse[selected]:.2f} ft")
    axes[0, 1].plot(md, anchor, linestyle="--", linewidth=1.0, label=f"anchor {rmse[anchor_index]:.2f} ft")
    axes[0, 1].set_xlabel("MD (ft)")
    axes[0, 1].set_ylabel("TVT (ft)")
    axes[0, 1].legend()
    axes[1, 0].plot(md, observed_normalized.cpu(), linewidth=1.0, label="cible matcher")
    axes[1, 0].plot(md, truth_normalized.cpu(), linewidth=1.0, alpha=0.8, label="Typewell(TVT true)")
    axes[1, 0].set_xlabel("MD (ft)")
    axes[1, 0].set_ylabel("GR normalise, lissage 4 ft")
    axes[1, 0].legend()
    axes[1, 1].plot(md, residual_100ft.cpu(), color="tab:red", linewidth=1.2)
    axes[1, 1].set_xlabel("MD (ft)")
    axes[1, 1].set_ylabel("|residu normalise| moyen sur 100 ft")
    fig.savefig(args.out_dir / f"{args.score_name}_diagnostic.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
