#!/usr/bin/env python3
"""Test whether the global curve ranker selects an injected true TVT path."""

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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.visualize_global_pf_curve_ranker import _load_model, _move  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    CachedGlobalCurveBankDataset,
    build_global_curve_bank,
    collate_global_curve_banks,
)
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--examples", type=int, default=6)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def _plot_failure(record: dict[str, object], path: Path) -> None:
    md = np.asarray(record["md"])
    truth = np.asarray(record["truth"])
    selected = np.asarray(record["selected"])
    observed = np.asarray(record["observed"])
    truth_gr = np.asarray(record["truth_gr"])
    selected_gr = np.asarray(record["selected_gr"])
    scores = np.asarray(record["scores"])
    errors = np.asarray(record["errors"])

    figure, axes = plt.subplots(3, 1, figsize=(15, 9), sharex=False)
    axes[0].plot(md, truth, color="#16a34a", lw=1.4, label="TVT vraie injectee")
    axes[0].plot(md, selected, color="#dc2626", lw=1.1, label="courbe choisie")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend()
    axes[0].set_title(
        f"{record['well_id']} | rang verite={record['truth_rank']}/{record['candidate_count']} | "
        f"selection RMSE={record['selected_rmse_ft']:.2f} ft"
    )

    axes[1].plot(md, observed, color="black", lw=0.8, label="GR_h")
    axes[1].plot(md, truth_gr, color="#16a34a", lw=0.9, label="Typewell(TVT vraie)")
    axes[1].plot(md, selected_gr, color="#dc2626", lw=0.8, label="Typewell(TVT choisie)")
    axes[1].set_ylabel("GR")
    axes[1].legend(ncol=3)

    axes[2].scatter(errors[1:], scores[1:], s=15, alpha=0.55, label="PF")
    axes[2].scatter([errors[0]], [scores[0]], s=70, color="#16a34a", label="verite injectee")
    selected_index = int(record["selected_index"])
    axes[2].scatter(
        [errors[selected_index]], [scores[selected_index]],
        s=70, marker="x", color="#dc2626", label="selection",
    )
    axes[2].set_xlabel("RMSE TVT de la candidate (ft)")
    axes[2].set_ylabel("score neural")
    axes[2].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=165)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    model, checkpoint = _load_model(args.checkpoint, device)
    dataset = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json",
        args.split,
        shuffle_candidates=False,
        cache_wells=2,
    )

    rows: list[dict[str, object]] = []
    failures: list[dict[str, object]] = []
    for index in range(len(dataset)):
        cached = dataset[index]
        metadata = dataset.records[index]
        well_id = str(metadata.get("well_id", Path(metadata["file"]).stem))
        case = load_pf_real_case(args.npz_root / f"{well_id}.npz")
        md = cached["md"].float().numpy()
        truth = cached["true_tvt"].float().numpy()
        pf_paths = cached["candidate_tvt"].float().numpy()
        candidate_tvt = np.concatenate([truth[None], pf_paths], axis=0)
        observed = np.interp(md, case["md"], case["gr"]).astype(np.float32)
        sample = build_global_curve_bank(
            md=md,
            observed_gr=observed,
            candidate_tvt=candidate_tvt,
            typewell_tvt=case["typewell_tvt"],
            typewell_gr=case["typewell_gr"],
            true_tvt=truth,
            max_points=len(md),
        )
        batch = _move(collate_global_curve_banks([sample]), device)
        with torch.inference_mode():
            output = model(batch)
        score = output["selection_score"][0].float().cpu().numpy()
        errors = sample["candidate_error_ft"].float().numpy()
        selected = int(np.argmax(score))
        truth_rank = int(1 + np.sum(score[1:] > score[0]))
        row = {
            "well_id": well_id,
            "truth_rank": truth_rank,
            "candidate_count": len(score),
            "truth_score": float(score[0]),
            "selected_index": selected,
            "selected_rmse_ft": float(errors[selected]),
            "truth_selected": selected == 0,
        }
        rows.append(row)
        if selected != 0:
            failures.append(
                {
                    **row,
                    "md": md,
                    "truth": truth,
                    "selected": candidate_tvt[selected],
                    "observed": observed,
                    "truth_gr": np.interp(truth, case["typewell_tvt"], case["typewell_gr"]),
                    "selected_gr": np.interp(
                        candidate_tvt[selected], case["typewell_tvt"], case["typewell_gr"]
                    ),
                    "scores": score,
                    "errors": errors,
                }
            )

    with (args.out_dir / "per_well.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    ranks = np.asarray([int(row["truth_rank"]) for row in rows])
    selected_errors = np.asarray([float(row["selected_rmse_ft"]) for row in rows])
    summary = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "wells": len(rows),
        "candidates_per_well": int(rows[0]["candidate_count"]),
        "truth_top1_rate": float(np.mean(ranks <= 1)),
        "truth_top3_rate": float(np.mean(ranks <= 3)),
        "truth_top5_rate": float(np.mean(ranks <= 5)),
        "truth_top10_rate": float(np.mean(ranks <= 10)),
        "median_truth_rank": float(np.median(ranks)),
        "worst_truth_rank": int(np.max(ranks)),
        "pooled_selected_rmse_ft": float(np.sqrt(np.mean(selected_errors**2))),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    failures.sort(key=lambda item: int(item["truth_rank"]), reverse=True)
    for rank, record in enumerate(failures[: max(args.examples, 0)]):
        _plot_failure(record, args.out_dir / f"failure_{rank:02d}_{record['well_id']}.png")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
