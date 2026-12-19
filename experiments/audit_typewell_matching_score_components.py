#!/usr/bin/env python3
"""Audit each PF GR-matching component on an existing MCMC path bank."""

from __future__ import annotations

import argparse
import json
import sys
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

from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    interpolate_typewell_path,
    score_projected_segment_components,
)


COMPONENTS = (
    "ncc",
    "derivative_ncc",
    "robust_l1",
    "standardized_rmse",
    "raw_gr_rmse",
    "affine_huber",
    "combined",
)
LOWER_IS_BETTER = {
    "robust_l1",
    "standardized_rmse",
    "raw_gr_rmse",
    "affine_huber",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bank",
        type=Path,
        default=Path(
            "outputs/typewell_path_mcmc_1b1eba53_v4_exact_diversity/"
            "1b1eba53_mcmc_bank.npz"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/audit_typewell_matching_score_1b1eba53"),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--segment-ft", type=float, default=256.0)
    parser.add_argument(
        "--score-profile",
        choices=("legacy", "robust_affine"),
        default="legacy",
    )
    parser.add_argument(
        "--skip-saved-score-check",
        action="store_true",
        help="Allow auditing a bank saved with another score profile.",
    )
    return parser.parse_args()


def segment_bounds(md: torch.Tensor, length_ft: float) -> list[tuple[int, int]]:
    bounds = []
    start = 0
    while start < md.numel() - 1:
        end = int(torch.searchsorted(md, md[start] + length_ft, right=True).item()) - 1
        end = max(start + 1, min(end, md.numel() - 1))
        bounds.append((start, end))
        start = end
    return bounds


@torch.inference_mode()
def compute_components(
    paths: torch.Tensor,
    md: torch.Tensor,
    target_gr: torch.Tensor,
    typewell_tvt: torch.Tensor,
    typewell_gr: torch.Tensor,
    truth: torch.Tensor,
    cfg: SegmentParticleFilterConfig,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    bounds = segment_bounds(md, cfg.segment_length_ft)
    scale_count = len(cfg.matching_scales_ft)
    global_parts = {
        name: torch.zeros(paths.shape[0], scale_count, dtype=torch.float32)
        for name in COMPONENTS
    }
    segment_rows: list[dict[str, float | int]] = []
    total_points = sum(end - start for start, end in bounds)
    for first in range(0, paths.shape[0], batch_size):
        current = paths[first : first + batch_size]
        projected, valid = interpolate_typewell_path(current, typewell_tvt, typewell_gr)
        for segment_index, (start, end) in enumerate(bounds):
            local_slice = slice(start + 1, end + 1)
            step = md[start + 1 : end + 1] - md[start:end]
            components = score_projected_segment_components(
                target_gr[start],
                target_gr[local_slice],
                projected[:, start],
                projected[:, local_slice],
                valid[:, local_slice],
                float(torch.median(step).item()),
                cfg,
            )
            points = end - start
            for name in COMPONENTS:
                global_parts[name][first : first + len(current)] += (
                    points * components[name].detach().cpu()
                )
            local_rmse = torch.sqrt(
                torch.mean((current[:, local_slice] - truth[None, local_slice]) ** 2, dim=1)
            ).detach().cpu().numpy()
            for local_index in range(len(current)):
                row: dict[str, float | int] = {
                    "curve": first + local_index,
                    "segment": segment_index,
                    "start": start,
                    "end": end,
                    "tvt_rmse": float(local_rmse[local_index]),
                }
                for name in COMPONENTS:
                    values = components[name][local_index].detach().cpu().numpy()
                    for scale_index, scale in enumerate(cfg.matching_scales_ft):
                        row[f"{name}_{scale:g}ft"] = float(values[scale_index])
                    row[f"{name}_weighted"] = float(
                        np.dot(values, np.asarray(cfg.matching_scale_weights))
                        / sum(cfg.matching_scale_weights)
                    )
                segment_rows.append(row)
    return (
        {name: (value / total_points).numpy() for name, value in global_parts.items()},
        pd.DataFrame(segment_rows),
    )


def quality(values: np.ndarray, component: str) -> np.ndarray:
    return -values if component in LOWER_IS_BETTER else values


def rank_descending(values: np.ndarray, index: int) -> int:
    return int(np.sum(values > values[index]) + 1)


def percentile_quality(values: np.ndarray) -> np.ndarray:
    """Map a candidate-bank quality score to [0, 1] without assuming units."""
    return pd.Series(values).rank(method="average", pct=True).to_numpy(dtype=np.float64)


def add_rank_ensembles(frame: pd.DataFrame) -> None:
    derivative = percentile_quality(frame["derivative_ncc_weighted"].to_numpy())
    amplitude = percentile_quality(-frame["raw_gr_rmse_weighted"].to_numpy())
    frame["rank_derivative_amplitude_mean"] = 0.5 * (derivative + amplitude)
    frame["rank_derivative_amplitude_min"] = np.minimum(derivative, amplitude)


def summarize_components(
    global_frame: pd.DataFrame,
    segment_frame: pd.DataFrame,
    scales: tuple[float, ...],
) -> pd.DataFrame:
    oracle_index = int(global_frame["tvt_rmse"].argmin())
    rows = []
    for component in COMPONENTS:
        columns = [f"{component}_{scale:g}ft" for scale in scales] + [f"{component}_weighted"]
        for column in columns:
            global_score = quality(global_frame[column].to_numpy(), component)
            segment_score = quality(segment_frame[column].to_numpy(), component)
            best_index = int(np.argmax(global_score))
            rows.append(
                {
                    "component": component,
                    "aggregation": column.removeprefix(component + "_"),
                    "global_spearman_score_vs_rmse": float(
                        pd.Series(global_score).corr(global_frame["tvt_rmse"], method="spearman")
                    ),
                    "segment_spearman_score_vs_rmse": float(
                        pd.Series(segment_score).corr(segment_frame["tvt_rmse"], method="spearman")
                    ),
                    "oracle_rank": rank_descending(global_score, oracle_index),
                    "selected_curve": best_index,
                    "selected_rmse": float(global_frame.loc[best_index, "tvt_rmse"]),
                    "oracle_score_percentile": float(
                        np.mean(global_score <= global_score[oracle_index])
                    ),
                }
            )
    return pd.DataFrame(rows)


def plot_scatter(summary_dir: Path, frame: pd.DataFrame) -> None:
    columns = [f"{name}_weighted" for name in COMPONENTS]
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), constrained_layout=True)
    for axis, component, column in zip(axes.flat, COMPONENTS, columns):
        score = quality(frame[column].to_numpy(), component)
        axis.scatter(score, frame["tvt_rmse"], s=11, alpha=0.45, color="#3066be")
        rho = pd.Series(score).corr(frame["tvt_rmse"], method="spearman")
        axis.set_title(f"{component} | rho={rho:+.3f}")
        axis.set_xlabel("qualite selon la composante")
        axis.set_ylabel("RMSE TVT (ft)")
    for axis in axes.flat[len(COMPONENTS) :]:
        axis.axis("off")
    fig.savefig(summary_dir / "component_score_vs_tvt_rmse.png", dpi=180)
    plt.close(fig)


def plot_correlations(summary_dir: Path, summary: pd.DataFrame) -> None:
    labels = summary["component"] + " / " + summary["aggregation"]
    order = np.argsort(summary["global_spearman_score_vs_rmse"].to_numpy())
    ordered = summary.iloc[order]
    labels = labels.iloc[order]
    y = np.arange(len(ordered))
    fig, axis = plt.subplots(figsize=(11, 10), constrained_layout=True)
    axis.barh(y - 0.18, ordered["global_spearman_score_vs_rmse"], height=0.35,
              color="#00798c", label="trajectoire complete")
    axis.barh(y + 0.18, ordered["segment_spearman_score_vs_rmse"], height=0.35,
              color="#edae49", label="segments")
    axis.axvline(0.0, color="black", linewidth=0.8)
    axis.set_yticks(y, labels)
    axis.set_xlabel("Spearman(score de qualite, RMSE TVT); negatif = souhaitable")
    axis.legend()
    fig.savefig(summary_dir / "component_correlations.png", dpi=180)
    plt.close(fig)


def plot_selected_paths(
    summary_dir: Path,
    md: np.ndarray,
    truth: np.ndarray,
    paths: np.ndarray,
    frame: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), sharex=True, sharey=True, constrained_layout=True)
    for axis, component in zip(axes.flat, COMPONENTS):
        column = f"{component}_weighted"
        score = quality(frame[column].to_numpy(), component)
        selected = int(np.argmax(score))
        axis.plot(md, truth, color="black", linewidth=1.8, label="TVT true")
        axis.plot(md, paths[selected], color="#d1495b", linewidth=1.3,
                  label=f"selection, RMSE {frame.loc[selected, 'tvt_rmse']:.2f}")
        axis.set_title(component)
        axis.legend(fontsize=8)
        axis.set_xlabel("MD (ft)")
        axis.set_ylabel("TVT (ft)")
    for axis in axes.flat[len(COMPONENTS) :]:
        axis.axis("off")
    fig.savefig(summary_dir / "paths_selected_by_component.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    with np.load(args.bank) as archive:
        arrays = {name: np.asarray(archive[name]) for name in archive.files}
    paths = torch.from_numpy(arrays["paths"]).float().to(device)
    md = torch.from_numpy(arrays["md"]).float().to(device)
    truth = torch.from_numpy(arrays["true_tvt"]).float().to(device)
    target = torch.from_numpy(arrays["gr_synt"]).float().to(device)
    tw_tvt = torch.from_numpy(arrays["typewell_tvt"]).float().to(device)
    tw_gr = torch.from_numpy(arrays["typewell_gr"]).float().to(device)
    profile = (
        {
            "ncc_weight": 0.55,
            "derivative_ncc_weight": 0.05,
            "robust_l1_weight": 0.0,
            "standardized_rmse_weight": 0.0,
            "raw_gr_rmse_weight": 0.0,
            "affine_huber_weight": 0.40,
            "matching_prefilter_ft": 4.0,
        }
        if args.score_profile == "robust_affine"
        else {}
    )
    cfg = SegmentParticleFilterConfig(segment_length_ft=args.segment_ft, **profile)
    parts, segment_frame = compute_components(
        torch.cat([paths, truth[None, :]], dim=0),
        md,
        target,
        tw_tvt,
        tw_gr,
        truth,
        cfg,
        args.batch_size,
    )
    weights = np.asarray(cfg.matching_scale_weights, dtype=np.float32)
    weights /= weights.sum()
    audited_paths = np.concatenate([arrays["paths"], arrays["true_tvt"][None, :]], axis=0)
    global_frame = pd.DataFrame({
        "curve": np.arange(len(audited_paths)),
        "tvt_rmse": np.sqrt(
            np.mean((audited_paths[:, 1:] - arrays["true_tvt"][None, 1:]) ** 2, axis=1)
        ),
        "is_injected_truth": np.arange(len(audited_paths)) == len(paths),
    })
    global_frame["saved_matching_score"] = np.nan
    global_frame.loc[: len(paths) - 1, "saved_matching_score"] = arrays["matching_scores"]
    for component, values in parts.items():
        for scale_index, scale in enumerate(cfg.matching_scales_ft):
            global_frame[f"{component}_{scale:g}ft"] = values[:, scale_index]
        global_frame[f"{component}_weighted"] = values @ weights
    add_rank_ensembles(global_frame)
    maximum_recomposition_error = float(
        np.max(
            np.abs(
                global_frame.loc[: len(paths) - 1, "combined_weighted"]
                - global_frame.loc[: len(paths) - 1, "saved_matching_score"]
            )
        )
    )
    if (
        maximum_recomposition_error > 2.0e-5
        and not args.skip_saved_score_check
        and args.score_profile == "legacy"
    ):
        raise RuntimeError(
            f"component recomposition changed the baseline score: {maximum_recomposition_error}"
        )
    summary = summarize_components(global_frame, segment_frame, cfg.matching_scales_ft)
    global_frame.to_csv(args.out_dir / "global_curve_components.csv", index=False)
    segment_frame.to_csv(args.out_dir / "segment_curve_components.csv", index=False)
    summary.to_csv(args.out_dir / "component_summary.csv", index=False)
    plot_scatter(args.out_dir, global_frame)
    plot_correlations(args.out_dir, summary)
    plot_selected_paths(
        args.out_dir, arrays["md"], arrays["true_tvt"], audited_paths, global_frame
    )
    truth_index = len(paths)
    ensemble_report = {}
    for column in ("rank_derivative_amplitude_mean", "rank_derivative_amplitude_min"):
        score = global_frame[column].to_numpy()
        selected = int(np.argmax(score))
        ensemble_report[column] = {
            "selected_curve": selected,
            "selected_rmse": float(global_frame.loc[selected, "tvt_rmse"]),
            "injected_truth_rank": rank_descending(score, truth_index),
        }
    report = {
        "bank": str(args.bank),
        "device": str(device),
        "score_profile": args.score_profile,
        "curves": int(len(paths)),
        "injected_truth_curve": truth_index,
        "segments": int(segment_frame["segment"].nunique()),
        "maximum_recomposition_error": maximum_recomposition_error,
        "oracle_curve": int(global_frame["tvt_rmse"].argmin()),
        "oracle_rmse": float(global_frame["tvt_rmse"].min()),
        "current_score_selected_rmse": float(
            global_frame.loc[global_frame["combined_weighted"].idxmax(), "tvt_rmse"]
        ),
        "injected_truth_ranks": {
            component: rank_descending(
                quality(global_frame[f"{component}_weighted"].to_numpy(), component),
                truth_index,
            )
            for component in COMPONENTS
        },
        "rank_ensembles": ensemble_report,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("\nWeighted components:")
    print(summary[summary["aggregation"] == "weighted"].to_string(index=False))


if __name__ == "__main__":
    main()
