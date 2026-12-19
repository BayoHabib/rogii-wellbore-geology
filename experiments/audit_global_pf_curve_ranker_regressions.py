#!/usr/bin/env python3
"""Paired diagnostics for wells regressed by a global PF curve ranker."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.visualize_global_pf_curve_ranker import _load_model, _move  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    CachedGlobalCurveBankDataset,
    collate_global_curve_banks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint-v1", type=Path, required=True)
    parser.add_argument("--checkpoint-v2", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--minimum-regression-ft", type=float, default=1.0e-3)
    parser.add_argument("--rows-per-figure", type=int, default=6)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def _signal_metrics(observed: np.ndarray, projected: np.ndarray) -> tuple[float, float]:
    finite = np.isfinite(observed) & np.isfinite(projected)
    if finite.sum() < 3:
        return float("nan"), float("nan")
    left = observed[finite]
    right = projected[finite]
    rmse = float(np.sqrt(np.mean((left - right) ** 2)))
    left = left - left.mean()
    right = right - right.mean()
    denominator = float(np.sqrt(np.sum(left**2) * np.sum(right**2)))
    correlation = float(np.sum(left * right) / denominator) if denominator > 1.0e-8 else 0.0
    return rmse, correlation


def _path_diagnostics(selected: np.ndarray, oracle: np.ndarray) -> dict[str, float | str]:
    delta = selected - oracle
    offset = float(np.mean(delta))
    deformation = float(np.sqrt(np.mean((delta - offset) ** 2)))
    selected_variation = float(np.std(np.diff(selected)))
    oracle_variation = float(np.std(np.diff(oracle)))
    variation_ratio = selected_variation / max(oracle_variation, 1.0e-6)
    if variation_ratio < 0.35:
        family = "flat_contraction"
    elif abs(offset) > 1.5 * deformation:
        family = "branch_translation"
    else:
        family = "shape_deformation"
    return {
        "path_offset_ft": offset,
        "path_deformation_ft": deformation,
        "variation_ratio": variation_ratio,
        "diagnostic_family": family,
    }


def _plot_pages(
    regressions: list[dict[str, object]], out_dir: Path, rows_per_figure: int
) -> None:
    for page_start in range(0, len(regressions), rows_per_figure):
        page = regressions[page_start : page_start + rows_per_figure]
        figure, axes = plt.subplots(len(page), 4, figsize=(23, 4.1 * len(page)))
        axes = np.asarray(axes).reshape(len(page), 4)
        for row_index, item in enumerate(page):
            md = np.asarray(item["md"])
            truth = np.asarray(item["truth"])
            paths = np.asarray(item["paths"])
            projected = np.asarray(item["projected"])
            observed = np.asarray(item["observed"])
            error = np.asarray(item["error"])
            score_v1 = np.asarray(item["score_v1"])
            score_v2 = np.asarray(item["score_v2"])
            selected_v1 = int(item["selected_v1"])
            selected_v2 = int(item["selected_v2"])
            oracle = int(item["oracle"])

            ax = axes[row_index, 0]
            ax.plot(md, truth, color="black", lw=1.5, label="truth")
            ax.plot(md, paths[oracle], color="#16a34a", lw=1.1, label="oracle")
            ax.plot(md, paths[selected_v1], color="#2563eb", lw=1.0, label="v1")
            ax.plot(md, paths[selected_v2], color="#dc2626", lw=1.0, label="v2")
            ax.set_ylabel("TVT (ft)")
            ax.set_title(
                f"{item['well_id']} | v1={item['error_v1_ft']:.2f} | "
                f"v2={item['error_v2_ft']:.2f} | oracle={item['oracle_error_ft']:.2f} ft"
            )
            ax.legend(fontsize=7, ncol=4)

            ax = axes[row_index, 1]
            ax.plot(md, observed, color="black", lw=0.75, label="GR_h")
            ax.plot(md, projected[oracle], color="#16a34a", lw=0.7, label="oracle")
            ax.plot(md, projected[selected_v1], color="#2563eb", lw=0.7, label="v1")
            ax.plot(md, projected[selected_v2], color="#dc2626", lw=0.7, label="v2")
            ax.set_ylabel("shared normalized GR")
            ax.legend(fontsize=7, ncol=4)

            ax = axes[row_index, 2]
            ax.scatter(error, score_v1, s=12, alpha=0.55, color="#2563eb", label="score v1")
            ax.scatter(error, score_v2, s=12, alpha=0.55, color="#dc2626", label="score v2")
            ax.axvline(error[oracle], color="#16a34a", lw=0.9, ls="--")
            ax.set_xlabel("candidate TVT RMSE (ft)")
            ax.set_ylabel("global score")
            ax.legend(fontsize=7)

            ax = axes[row_index, 3]
            ax.plot(md, paths[selected_v2] - paths[oracle], color="#dc2626", lw=0.9)
            ax.axhline(0.0, color="black", lw=0.7)
            ax.set_ylabel("v2 - oracle TVT (ft)")
            ax.set_title(
                f"{item['diagnostic_family']} | offset={item['path_offset_ft']:.1f} ft | "
                f"shape={item['path_deformation_ft']:.1f} ft\n"
                f"GR RMSE v1/v2/oracle={item['gr_rmse_v1']:.2f}/"
                f"{item['gr_rmse_v2']:.2f}/{item['gr_rmse_oracle']:.2f}"
            )
        figure.tight_layout()
        page_index = page_start // rows_per_figure + 1
        figure.savefig(out_dir / f"regressions_page{page_index}.png", dpi=150)
        plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    model_v1, checkpoint_v1 = _load_model(args.checkpoint_v1, device)
    model_v2, checkpoint_v2 = _load_model(args.checkpoint_v2, device)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", "validation", shuffle_candidates=False, cache_wells=2
    )
    regressions: list[dict[str, object]] = []
    all_rows: list[dict[str, object]] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        batch = _move(collate_global_curve_banks([sample]), device)
        with torch.inference_mode():
            output_v1 = model_v1(batch)
            output_v2 = model_v2(batch)
        score_v1 = output_v1["score"][0].float().cpu().numpy()
        score_v2 = output_v2["score"][0].float().cpu().numpy()
        error = sample["candidate_error_ft"].float().numpy()
        prior = sample.get("candidate_prior_score")
        prior_score = (
            np.nan_to_num(prior.float().numpy(), nan=-np.inf)
            if prior is not None else np.full_like(error, -np.inf)
        )
        selected_v1 = int(np.argmax(score_v1))
        selected_v2 = int(np.argmax(score_v2))
        oracle = int(np.argmin(error))
        prior_selected = int(np.argmax(prior_score))
        observed = sample["horizontal"][0].float().numpy()
        projected = sample["candidates"][:, 0].float().numpy()
        paths = sample["candidate_tvt"].float().numpy()
        gr_rmse_v1, gr_ncc_v1 = _signal_metrics(observed, projected[selected_v1])
        gr_rmse_v2, gr_ncc_v2 = _signal_metrics(observed, projected[selected_v2])
        gr_rmse_oracle, gr_ncc_oracle = _signal_metrics(observed, projected[oracle])
        diagnostics = _path_diagnostics(paths[selected_v2], paths[oracle])
        record = dataset.records[index]
        row: dict[str, object] = {
            "well_id": str(record.get("well_id", Path(record["file"]).stem)),
            "selected_v1": selected_v1,
            "selected_v2": selected_v2,
            "oracle": oracle,
            "prior_selected": prior_selected,
            "error_v1_ft": float(error[selected_v1]),
            "error_v2_ft": float(error[selected_v2]),
            "oracle_error_ft": float(error[oracle]),
            "prior_error_ft": float(error[prior_selected]),
            "regression_ft": float(error[selected_v2] - error[selected_v1]),
            "oracle_rank_v1": int(np.where(np.argsort(score_v1)[::-1] == oracle)[0][0] + 1),
            "oracle_rank_v2": int(np.where(np.argsort(score_v2)[::-1] == oracle)[0][0] + 1),
            "oracle_rank_prior": int(
                np.where(np.argsort(prior_score)[::-1] == oracle)[0][0] + 1
            ),
            "v2_rank_prior": int(
                np.where(np.argsort(prior_score)[::-1] == selected_v2)[0][0] + 1
            ),
            "score_gap_v1_oracle": float(score_v1[selected_v1] - score_v1[oracle]),
            "score_gap_v2_oracle": float(score_v2[selected_v2] - score_v2[oracle]),
            "gr_rmse_v1": gr_rmse_v1,
            "gr_rmse_v2": gr_rmse_v2,
            "gr_rmse_oracle": gr_rmse_oracle,
            "gr_ncc_v1": gr_ncc_v1,
            "gr_ncc_v2": gr_ncc_v2,
            "gr_ncc_oracle": gr_ncc_oracle,
            **diagnostics,
        }
        for gate_count in (8, 16, 32, 48):
            gate = np.argsort(prior_score)[-min(gate_count, len(prior_score)) :]
            gated_selected = int(gate[np.argmax(score_v2[gate])])
            row[f"v2_pf_top{gate_count}_error_ft"] = float(error[gated_selected])
            row[f"oracle_in_pf_top{gate_count}"] = bool(oracle in gate)
        all_rows.append(row)
        if row["regression_ft"] > args.minimum_regression_ft:
            regressions.append(
                {
                    **row,
                    "md": sample["md"].float().numpy(),
                    "truth": sample["true_tvt"].float().numpy(),
                    "paths": paths,
                    "observed": observed,
                    "projected": projected,
                    "error": error,
                    "score_v1": score_v1,
                    "score_v2": score_v2,
                }
            )
    regressions.sort(key=lambda row: float(row["regression_ft"]), reverse=True)
    fieldnames = [key for key in all_rows[0] if not isinstance(all_rows[0][key], np.ndarray)]
    with (args.out_dir / "paired_per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    _plot_pages(regressions, args.out_dir, max(1, args.rows_per_figure))
    summary = {
        "checkpoint_v1_epoch": checkpoint_v1.get("epoch"),
        "checkpoint_v2_epoch": checkpoint_v2.get("epoch"),
        "wells": len(all_rows),
        "regressions": len(regressions),
        "diagnostic_families": dict(Counter(str(row["diagnostic_family"]) for row in regressions)),
        "mean_regression_ft": float(np.mean([row["regression_ft"] for row in regressions])),
        "median_oracle_rank_v2": float(np.median([row["oracle_rank_v2"] for row in regressions])),
        "median_oracle_rank_prior": float(
            np.median([row["oracle_rank_prior"] for row in regressions])
        ),
        "median_v2_rank_under_prior": float(
            np.median([row["v2_rank_prior"] for row in regressions])
        ),
        "pooled_prior_rmse_ft": float(
            np.sqrt(np.mean([float(row["prior_error_ft"]) ** 2 for row in all_rows]))
        ),
        "v2_has_lower_gr_rmse_than_oracle": int(
            sum(row["gr_rmse_v2"] < row["gr_rmse_oracle"] for row in regressions)
        ),
    }
    for gate_count in (8, 16, 32, 48):
        summary[f"v2_pf_top{gate_count}_pooled_rmse_ft"] = float(
            np.sqrt(
                np.mean(
                    [float(row[f"v2_pf_top{gate_count}_error_ft"]) ** 2 for row in all_rows]
                )
            )
        )
        summary[f"oracle_recall_pf_top{gate_count}"] = float(
            np.mean([bool(row[f"oracle_in_pf_top{gate_count}"]) for row in all_rows])
        )
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
