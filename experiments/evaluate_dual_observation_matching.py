#!/usr/bin/env python3
"""Fuse frozen raw-GR and reconstructed-GR candidate audits."""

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

from models.typewell_matching_loss_search import (  # noqa: E402
    fuse_dual_observation_scores,
    select_anchor_constrained_candidate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-audit-dir", type=Path, required=True)
    parser.add_argument("--reconstructed-audit-dir", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--anchor-confidence-z",
        type=float,
        default=1.282,
        help="One-sided confidence threshold required to preserve the anchor.",
    )
    return parser.parse_args()


def descending_rank(values: np.ndarray, index: int) -> int:
    return int(np.sum(values > values[index]) + 1)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.raw_audit_dir / "candidate_scores.csv")
    reconstructed = pd.read_csv(args.reconstructed_audit_dir / "candidate_scores.csv")
    raw_summary = json.loads((args.raw_audit_dir / "summary.json").read_text())
    reconstructed_summary = json.loads(
        (args.reconstructed_audit_dir / "summary.json").read_text()
    )
    if not raw[["candidate", "kind", "tvt_rmse"]].equals(
        reconstructed[["candidate", "kind", "tvt_rmse"]]
    ):
        raise ValueError("the two audits do not describe the same frozen candidates")
    fusion = fuse_dual_observation_scores(
        torch.from_numpy(raw["score"].to_numpy(np.float32)),
        torch.from_numpy(reconstructed["score"].to_numpy(np.float32)),
        raw_visible_error=raw_summary["visible_fidelity_normalized_rmse"],
        reconstructed_visible_error=reconstructed_summary[
            "visible_fidelity_normalized_rmse"
        ],
    )
    frame = raw[["candidate", "kind", "tvt_rmse"]].copy()
    frame["raw_percentile"] = fusion.raw_percentile.numpy()
    frame["reconstructed_percentile"] = fusion.reconstructed_percentile.numpy()
    frame["dual_score"] = fusion.score.numpy()
    frame["source_agreement"] = fusion.agreement.numpy()
    frame["confidence_proxy"] = fusion.confidence_proxy.numpy()
    frame.to_csv(args.out_dir / "dual_candidate_scores.csv", index=False)

    bank_count = len(frame) - 2
    truth_index = bank_count
    anchor_index = bank_count + 1
    operational = np.concatenate(
        [np.arange(bank_count, dtype=np.int64), np.array([anchor_index])]
    )
    dual_score = frame["dual_score"].to_numpy()
    selected = int(operational[np.argmax(dual_score[operational])])
    constrained = select_anchor_constrained_candidate(
        fusion.raw_percentile,
        fusion.score,
        anchor_index=anchor_index,
        candidate_indices=torch.from_numpy(operational),
    )
    constrained_selected = constrained.selected_index
    segment_archive_path = args.raw_audit_dir / "candidate_segment_scores_100ft.npz"
    statistical_selected = selected
    anchor_advantage_mean = float("nan")
    anchor_advantage_standard_error = float("nan")
    anchor_advantage_z = float("nan")
    anchor_advantage_segments = 0
    if segment_archive_path.exists():
        with np.load(segment_archive_path) as segment_archive:
            segment_score = np.asarray(segment_archive["score"], dtype=np.float64)
        difference = segment_score[anchor_index] - segment_score[selected]
        difference = difference[np.isfinite(difference)]
        anchor_advantage_segments = int(len(difference))
        if len(difference) >= 4:
            anchor_advantage_mean = float(np.mean(difference))
            anchor_advantage_standard_error = float(
                np.std(difference, ddof=1) / np.sqrt(len(difference))
            )
            anchor_advantage_z = anchor_advantage_mean / max(
                anchor_advantage_standard_error, 1.0e-8
            )
            if (
                anchor_advantage_mean > 0.0
                and anchor_advantage_z >= float(args.anchor_confidence_z)
            ):
                statistical_selected = anchor_index
    raw_operational_selected = int(
        operational[np.argmax(frame["raw_percentile"].to_numpy()[operational])]
    )
    summary = {
        "well_id": raw_summary["well_id"],
        "raw_weight": fusion.raw_weight,
        "reconstructed_weight": fusion.reconstructed_weight,
        "selected_candidate": selected,
        "selected_kind": str(frame.loc[selected, "kind"]),
        "selected_rmse": float(frame.loc[selected, "tvt_rmse"]),
        "selected_source_agreement": float(frame.loc[selected, "source_agreement"]),
        "truth_rank": descending_rank(dual_score, truth_index),
        "anchor_rank": descending_rank(dual_score, anchor_index),
        "raw_operational_selected_candidate": raw_operational_selected,
        "raw_operational_selected_kind": str(frame.loc[raw_operational_selected, "kind"]),
        "raw_operational_selected_rmse": float(
            frame.loc[raw_operational_selected, "tvt_rmse"]
        ),
        "anchor_constrained_selected_candidate": constrained_selected,
        "anchor_constrained_selected_kind": str(frame.loc[constrained_selected, "kind"]),
        "anchor_constrained_selected_rmse": float(
            frame.loc[constrained_selected, "tvt_rmse"]
        ),
        "anchor_constrained_admissible_count": int(constrained.admissible_mask.sum()),
        "anchor_constrained_anchor_easy_score": constrained.anchor_easy_score,
        "anchor_constrained_selected_easy_score": constrained.selected_easy_score,
        "anchor_constrained_selected_hard_score": constrained.selected_hard_score,
        "statistical_compromise_selected_candidate": statistical_selected,
        "statistical_compromise_selected_kind": str(frame.loc[statistical_selected, "kind"]),
        "statistical_compromise_selected_rmse": float(
            frame.loc[statistical_selected, "tvt_rmse"]
        ),
        "anchor_advantage_mean_100ft": anchor_advantage_mean,
        "anchor_advantage_standard_error_100ft": anchor_advantage_standard_error,
        "anchor_advantage_z_100ft": anchor_advantage_z,
        "anchor_advantage_segments_100ft": anchor_advantage_segments,
        "anchor_confidence_z_threshold": float(args.anchor_confidence_z),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    with np.load(args.bank) as archive:
        paths = np.asarray(archive["paths"], dtype=np.float32)
        md = np.asarray(archive["md"], dtype=np.float32)
        truth = np.asarray(archive["true_tvt"], dtype=np.float32)
    anchor = np.full_like(truth, truth[0])
    all_paths = np.concatenate([paths, truth[None], anchor[None]], axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    scatter = axes[0].scatter(
        frame["raw_percentile"],
        frame["reconstructed_percentile"],
        c=frame["tvt_rmse"],
        s=16,
        cmap="viridis_r",
        alpha=0.7,
    )
    axes[0].scatter(
        frame.loc[anchor_index, "raw_percentile"],
        frame.loc[anchor_index, "reconstructed_percentile"],
        marker="D",
        s=70,
        color="red",
        label="anchor",
    )
    axes[0].set_xlabel("percentile score GR brut")
    axes[0].set_ylabel("percentile score GR reconstruit")
    axes[0].legend()
    fig.colorbar(scatter, ax=axes[0], label="RMSE TVT (ft), audit")
    axes[1].plot(md, truth, color="black", linewidth=2, label="TVT true")
    axes[1].plot(
        md,
        all_paths[statistical_selected],
        linewidth=1.4,
        label=f"compromis segmente {frame.loc[statistical_selected, 'tvt_rmse']:.2f} ft",
    )
    axes[1].plot(md, anchor, linestyle="--", linewidth=1.0, label="anchor")
    axes[1].set_xlabel("MD (ft)")
    axes[1].set_ylabel("TVT (ft)")
    axes[1].legend()
    fig.savefig(args.out_dir / "dual_observation_diagnostic.png", dpi=180)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
