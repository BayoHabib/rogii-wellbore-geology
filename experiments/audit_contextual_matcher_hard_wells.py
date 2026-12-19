#!/usr/bin/env python3
"""Evaluate and visualize the contextual matcher on its hardest held-out wells."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_contextual_typewell_matcher import (  # noqa: E402
    load_denoiser,
    make_dataset,
    matcher_forward,
    move_batch,
    prepare_matcher_inputs,
)
from models.canonical_signal_data import split_real_well_fold  # noqa: E402
from models.contextual_typewell_candidates import ContextualCandidateConfig  # noqa: E402
from models.contextual_typewell_matcher import (  # noqa: E402
    ContextualTypewellMatcher,
    ContextualTypewellMatcherConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", type=Path, default=ROOT / "data/npz/rogii/train")
    parser.add_argument("--denoiser-checkpoint", type=Path, required=True)
    parser.add_argument("--matcher-checkpoint", type=Path, required=True)
    parser.add_argument("--per-well-metrics", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--hard-quantile", type=float, default=0.10)
    parser.add_argument("--n-md", type=int, default=384)
    parser.add_argument("--n-tvt", type=int, default=384)
    parser.add_argument("--visible-frac", type=float, default=0.05)
    parser.add_argument("--context-k", type=int, default=96)
    parser.add_argument("--rates-per-candidate", type=int, default=3)
    parser.add_argument("--candidate-chunk-size", type=int, default=16)
    parser.add_argument("--patch-derivative-weight", type=float, default=0.25)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def select_hard_wells(rows: list[dict[str, float | str]], quantile: float):
    top64 = np.asarray([float(row["recall_top64_5ft"]) for row in rows])
    top20 = np.asarray([float(row["recall_top20_5ft"]) for row in rows])
    threshold = float(np.quantile(top64, quantile))
    ranking_threshold = float(np.quantile(top20, quantile))
    selected = []
    for row in rows:
        is_coverage_hard = float(row["recall_top64_5ft"]) <= threshold
        is_ranking_hard = (
            float(row["recall_top96_5ft"]) >= 0.90
            and float(row["recall_top20_5ft"]) <= ranking_threshold
        )
        if not (is_coverage_hard or is_ranking_hard):
            continue
        top20 = float(row["recall_top20_5ft"])
        top96 = float(row["recall_top96_5ft"])
        if top96 < 0.85:
            failure = "support_limited"
        elif top20 < 0.50 and top96 >= 0.90:
            failure = "ranking_limited"
        else:
            failure = "mixed"
        selected.append({**row, "failure_type": failure})
    selected.sort(key=lambda row: float(row["recall_top64_5ft"]))
    return selected, threshold, ranking_threshold


def masked_rmse(error: torch.Tensor, mask: torch.Tensor) -> float:
    return float(error[mask].float().square().mean().sqrt().cpu())


def plot_well(destination: Path, data: dict[str, np.ndarray | float | str]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    md = np.asarray(data["md"])
    true_tvt = np.asarray(data["true_tvt"])
    future = np.asarray(data["future"], dtype=bool)
    ordered_tvt = np.asarray(data["ordered_tvt"])
    figure, axes = plt.subplots(4, 1, figsize=(16, 13), sharex=True)

    axes[0].plot(md, true_tvt, color="black", lw=1.6, label="TVT vrai")
    axes[0].plot(md, data["anchor"], color="0.55", lw=1.0, label="ancre visible")
    axes[0].plot(md, data["top1"], color="tab:red", lw=0.9, label="top-1 matcher")
    axes[0].plot(md, data["expected"], color="tab:blue", lw=0.9, label="esperance K=96")
    axes[0].plot(md, data["oracle64"], color="tab:green", lw=0.8, label="oracle top-64")
    axes[0].set_ylabel("TVT (ft)")
    axes[0].legend(loc="best", ncol=3)

    count = min(20, ordered_tvt.shape[1])
    for rank in range(count - 1, -1, -1):
        axes[1].scatter(
            md[future], ordered_tvt[future, rank], s=3.0,
            c=np.full(future.sum(), rank), cmap="viridis_r", vmin=0, vmax=count - 1,
            alpha=0.28,
        )
    axes[1].plot(md, true_tvt, color="black", lw=1.2)
    axes[1].set_ylabel("nuage top-20")

    axes[2].plot(md, data["rank5"], color="tab:orange", lw=0.9, label="rang premier <=5 ft")
    axes[2].plot(md, data["rank2"], color="tab:purple", lw=0.8, label="rang premier <=2 ft")
    axes[2].axhline(20, color="0.5", ls="--", lw=0.7)
    axes[2].axhline(64, color="0.5", ls=":", lw=0.7)
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("rang candidat")
    axes[2].legend(loc="best")

    axes[3].plot(md, data["h_gr"], color="tab:blue", lw=0.8, label="GR_h observe")
    axes[3].plot(md, data["denoised_gr"], color="tab:red", lw=0.8, label="GR denoise")
    axes[3].plot(md, data["clean_gr"], color="black", lw=0.9, label="Typewell(TVT vrai)")
    axes[3].set_ylabel("GR normalise")
    axes[3].set_xlabel("MD (ft)")
    axes[3].legend(loc="best")

    figure.suptitle(
        f"{data['well_id']} | {data['failure_type']} | "
        f"R64@5={data['recall_top64_5ft']:.3f} | R96@5={data['recall_top96_5ft']:.3f} | "
        f"top1 RMSE={data['top1_rmse_ft']:.1f} ft",
        fontsize=12,
    )
    figure.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = json.loads(args.per_well_metrics.read_text(encoding="utf-8"))
    selected, threshold, ranking_threshold = select_hard_wells(metric_rows, args.hard_quantile)
    selected_by_id = {str(row["well_id"]): row for row in selected}

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = torch.load(args.matcher_checkpoint, map_location="cpu", weights_only=False)
    model = ContextualTypewellMatcher(
        ContextualTypewellMatcherConfig(**checkpoint["model_config"])
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    denoiser = load_denoiser(args.denoiser_checkpoint, device)
    candidate_values = dict(checkpoint["candidate_config"])
    candidate_values["md_offsets_ft"] = tuple(candidate_values["md_offsets_ft"])
    candidate_values["rate_bank"] = tuple(candidate_values["rate_bank"])
    candidate_config = ContextualCandidateConfig(**candidate_values)
    args.coarse_k = candidate_config.coarse_top_k
    args.repeats = 1
    args.real_augmented_probability = 0.0
    args.real_tool_probability = 0.0
    args.geological_probability = 0.0
    args.tool_probability = 0.0

    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation_paths = split_real_well_fold(paths, args.fold, args.n_folds)
    dataset = make_dataset(args, validation_paths, False)
    dataset.base.cases = [
        case for case in dataset.base.cases if str(case["well_id"]) in selected_by_id
    ]
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    detailed_rows = []
    with torch.inference_mode():
        for raw in loader:
            batch = move_batch(raw, device)
            denoised = denoiser(
                batch["h_gr"], batch["t_gr"], batch["visible_position"], batch["visible_mask"]
            )["predicted_gr"]
            prepared = prepare_matcher_inputs(denoiser, batch, candidate_config, args)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                output = matcher_forward(model, prepared)
            logits = output["logits"].float().masked_fill(~output["valid_candidate"], -1.0e4)
            order = logits.argsort(dim=-1, descending=True)
            ordered_tvt = torch.gather(prepared["candidate_tvt"], 2, order)
            ordered_logits = torch.gather(logits, 2, order)
            probability = torch.softmax(ordered_logits, dim=-1)
            expected = (probability * ordered_tvt).sum(dim=-1)
            distance = (ordered_tvt - batch["true_tvt"][:, :, None]).abs()
            oracle64_index = distance[..., :64].argmin(dim=-1)
            oracle64 = torch.gather(ordered_tvt[..., :64], 2, oracle64_index[..., None]).squeeze(-1)
            for index, well_id in enumerate(batch["well_id"]):
                future = batch["future_mask"][index].bool()
                rank_values = {}
                for tolerance in (2.0, 5.0):
                    positive = distance[index] <= tolerance
                    rank_values[tolerance] = torch.where(
                        positive.any(dim=-1),
                        positive.float().argmax(dim=-1) + 1,
                        torch.full_like(positive[..., 0], args.context_k + 1, dtype=torch.long),
                    )
                top1 = ordered_tvt[index, :, 0]
                true = batch["true_tvt"][index]
                visible = batch["visible_mask"][index].bool()
                last_visible = int(torch.where(visible)[0][-1].item())
                anchor = torch.full_like(true, true[last_visible])
                probability_i = probability[index]
                entropy = -(probability_i * probability_i.clamp_min(1.0e-8).log()).sum(dim=-1)
                metadata = selected_by_id[str(well_id)]
                row = {
                    **metadata,
                    "top1_rmse_ft": masked_rmse(top1 - true, future),
                    "expected_rmse_ft": masked_rmse(expected[index] - true, future),
                    "oracle64_rmse_ft": masked_rmse(oracle64[index] - true, future),
                    "first_rank_5ft_median": float(rank_values[5.0][future].float().median().cpu()),
                    "first_rank_5ft_q90": float(torch.quantile(rank_values[5.0][future].float(), 0.90).cpu()),
                    "effective_candidates_median": float(entropy[future].exp().median().cpu()),
                    "anchor_rmse_ft": masked_rmse(anchor - true, future),
                    "max_anchor_deviation_ft": float((anchor - true)[future].abs().max().cpu()),
                    "observed_gr_rmse": masked_rmse(batch["h_gr"][index] - batch["clean_gr"][index], future),
                    "denoised_gr_rmse": masked_rmse(denoised[index] - batch["clean_gr"][index], future),
                }
                detailed_rows.append(row)
                plot_well(
                    args.out_dir / "figures" / f"{well_id}_{metadata['failure_type']}.png",
                    {
                        **row,
                        "well_id": str(well_id),
                        "failure_type": str(metadata["failure_type"]),
                        "md": batch["md"][index].cpu().numpy(),
                        "true_tvt": true.cpu().numpy(),
                        "future": future.cpu().numpy(),
                        "anchor": anchor.cpu().numpy(),
                        "top1": top1.cpu().numpy(),
                        "expected": expected[index].cpu().numpy(),
                        "oracle64": oracle64[index].cpu().numpy(),
                        "ordered_tvt": ordered_tvt[index].cpu().numpy(),
                        "rank2": rank_values[2.0].cpu().numpy(),
                        "rank5": rank_values[5.0].cpu().numpy(),
                        "h_gr": batch["h_gr"][index].cpu().numpy(),
                        "denoised_gr": denoised[index].cpu().numpy(),
                        "clean_gr": batch["clean_gr"][index].cpu().numpy(),
                    },
                )

    fieldnames = list(detailed_rows[0].keys()) if detailed_rows else []
    with (args.out_dir / "hard_wells.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(detailed_rows)
    summary = {
        "hard_quantile": args.hard_quantile,
        "top64_5ft_threshold": threshold,
        "top20_5ft_ranking_threshold": ranking_threshold,
        "selected_wells": len(detailed_rows),
        "failure_counts": {
            label: sum(row["failure_type"] == label for row in detailed_rows)
            for label in ("support_limited", "ranking_limited", "mixed")
        },
    }
    for key in (
        "top1_rmse_ft", "expected_rmse_ft", "oracle64_rmse_ft", "anchor_rmse_ft",
        "observed_gr_rmse", "denoised_gr_rmse",
    ):
        values = np.asarray([float(row[key]) for row in detailed_rows])
        summary[f"{key}_median"] = float(np.median(values))
        summary[f"{key}_mean"] = float(np.mean(values))
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
