#!/usr/bin/env python3
"""Diagnose failure modes of the GR/Typewell matcher.

The goal is not to produce another training metric. It compares the learned
retrieval scores against the raw GR similarity and candidate metadata so we can
see whether the model actually resolves the hard ambiguity around the true TVT.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.gr_typewell_dataloader import create_matching_dataloader, list_matching_shards, split_matching_indices_by_well
from models.gr_typewell_matcher import GRTypewellMatcher, MatcherConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="outputs/tvt_matching_candidate_dataset_full")
    parser.add_argument("--checkpoint", default="outputs/gr_typewell_matcher_run01/best.pt")
    parser.add_argument("--out-dir", default="outputs/gr_typewell_matcher_run01/diagnostics")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-examples", type=int, default=80)
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def rank_of_target(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target_scores = scores.gather(1, target[:, None])
    return (scores > target_scores).sum(dim=1) + 1


def summarize_ranks(prefix: str, ranks: np.ndarray) -> dict[str, float]:
    return {
        f"{prefix}_top1": float(np.mean(ranks <= 1)),
        f"{prefix}_top2": float(np.mean(ranks <= 2)),
        f"{prefix}_top3": float(np.mean(ranks <= 3)),
        f"{prefix}_top5": float(np.mean(ranks <= 5)),
        f"{prefix}_median_rank": float(np.median(ranks)),
        f"{prefix}_p90_rank": float(np.percentile(ranks, 90)),
        f"{prefix}_mean_rank": float(np.mean(ranks)),
    }


def candidate_type_summary(types: np.ndarray, correct: np.ndarray) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for value in sorted(np.unique(types).tolist()):
        mask = types == value
        result[str(int(value))] = {
            "count": int(mask.sum()),
            "share": float(mask.mean()),
            "top1_rate": float(correct[mask].mean()) if mask.any() else 0.0,
        }
    return result


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    train_cfg = checkpoint.get("config", {})
    model = GRTypewellMatcher(
        MatcherConfig(
            query_channels=1,
            candidate_channels=1,
            trajectory_dim=11,
            hidden=int(train_cfg.get("hidden", 96)),
            embedding_dim=int(train_cfg.get("embedding_dim", 128)),
            pair_hidden=int(train_cfg.get("pair_hidden", 128)),
            dropout=float(train_cfg.get("dropout", 0.10)),
            candidate_context_layers=int(train_cfg.get("candidate_context_layers", 1)),
            candidate_context_heads=int(train_cfg.get("candidate_context_heads", 4)),
            local_rerank_hidden=int(train_cfg.get("local_rerank_hidden", 0)),
            local_rerank_weight=float(train_cfg.get("local_rerank_weight", 0.0)),
        )
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    shards = list_matching_shards(args.dataset_dir)
    _, val_indices = split_matching_indices_by_well(
        shards,
        val_fraction=float(train_cfg.get("val_fraction", 0.20)),
        seed=int(train_cfg.get("seed", 1337)),
    )
    _, loader = create_matching_dataloader(
        args.dataset_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        shuffle=False,
        indices=val_indices,
    )

    rows: list[dict[str, object]] = []
    all_model_ranks: list[np.ndarray] = []
    all_pair_ranks: list[np.ndarray] = []
    all_raw_ranks: list[np.ndarray] = []
    all_model_margins: list[np.ndarray] = []
    all_raw_margins: list[np.ndarray] = []
    all_true_delta: list[np.ndarray] = []
    all_pred_delta_top: list[np.ndarray] = []
    all_top_tvt_error: list[np.ndarray] = []
    all_anchor_abs_delta: list[np.ndarray] = []
    all_true_type: list[np.ndarray] = []
    all_pred_type: list[np.ndarray] = []
    all_raw_pred_type: list[np.ndarray] = []
    all_model_correct: list[np.ndarray] = []
    all_raw_correct: list[np.ndarray] = []
    type_confusion: Counter[tuple[int, int]] = Counter()
    raw_type_confusion: Counter[tuple[int, int]] = Counter()
    near_offset_bins: defaultdict[str, Counter[str]] = defaultdict(Counter)
    examples: list[dict[str, object]] = []

    for batch in loader:
        query = batch["query"].to(device)
        candidates = batch["candidates"].to(device)
        query_mask = batch["query_mask"].to(device)
        candidate_mask = batch["candidate_mask"].to(device)
        trajectory = batch["trajectory"].to(device)
        candidate_valid = candidate_mask.any(dim=-1)
        target = batch["target_index"].to(device)
        outputs = model(
            query,
            candidates,
            query_mask=query_mask,
            candidate_mask=candidate_mask,
            candidate_valid=candidate_valid,
            trajectory=trajectory,
            candidate_features=batch["candidate_features"].to(device),
        )
        retrieval = outputs.get("score_logits", outputs["pair_score"]).float().cpu()
        pair_score = outputs["pair_score"].float().cpu()
        raw_score = batch["raw_gr_similarity"].float()
        target_cpu = batch["target_index"].long()
        model_pred = retrieval.argmax(dim=1)
        pair_pred = pair_score.argmax(dim=1)
        raw_pred = raw_score.argmax(dim=1)
        model_rank = rank_of_target(retrieval, target_cpu)
        pair_rank = rank_of_target(pair_score, target_cpu)
        raw_rank = rank_of_target(raw_score, target_cpu)

        model_sorted = retrieval.topk(k=min(2, retrieval.shape[1]), dim=1).values
        raw_sorted = raw_score.topk(k=min(2, raw_score.shape[1]), dim=1).values
        model_margin = model_sorted[:, 0] - model_sorted[:, 1]
        raw_margin = raw_sorted[:, 0] - raw_sorted[:, 1]

        cand_tvt = batch["candidate_tvt"].float()
        true_tvt = batch["true_tvt"].float()
        anchor_tvt = batch["anchor_tvt"].float()
        true_delta = true_tvt - anchor_tvt
        pred_delta_top = outputs["delta_tvt"].float().cpu().gather(1, model_pred[:, None]).squeeze(1)
        top_tvt_error = cand_tvt.gather(1, model_pred[:, None]).squeeze(1) - true_tvt
        candidate_type = batch["candidate_type"].long()
        true_type = candidate_type.gather(1, target_cpu[:, None]).squeeze(1)
        pred_type = candidate_type.gather(1, model_pred[:, None]).squeeze(1)
        raw_pred_type = candidate_type.gather(1, raw_pred[:, None]).squeeze(1)
        pred_tvt = cand_tvt.gather(1, model_pred[:, None]).squeeze(1)
        model_correct = model_pred == target_cpu
        raw_correct = raw_pred == target_cpu

        all_model_ranks.append(model_rank.numpy())
        all_pair_ranks.append(pair_rank.numpy())
        all_raw_ranks.append(raw_rank.numpy())
        all_model_margins.append(model_margin.numpy())
        all_raw_margins.append(raw_margin.numpy())
        all_true_delta.append(true_delta.numpy())
        all_pred_delta_top.append(pred_delta_top.numpy())
        all_top_tvt_error.append(top_tvt_error.numpy())
        all_anchor_abs_delta.append(true_delta.abs().numpy())
        all_true_type.append(true_type.numpy())
        all_pred_type.append(pred_type.numpy())
        all_raw_pred_type.append(raw_pred_type.numpy())
        all_model_correct.append(model_correct.numpy())
        all_raw_correct.append(raw_correct.numpy())

        for t, p in zip(true_type.tolist(), pred_type.tolist()):
            type_confusion[(int(t), int(p))] += 1
        for t, p in zip(true_type.tolist(), raw_pred_type.tolist()):
            raw_type_confusion[(int(t), int(p))] += 1
        for is_correct, ptype, err in zip(model_correct.tolist(), pred_type.tolist(), (pred_tvt - true_tvt).tolist()):
            if int(ptype) != 1:
                continue
            abs_err = abs(float(err))
            if abs_err <= 2.5:
                bucket = "0-2.5ft"
            elif abs_err <= 5.0:
                bucket = "2.5-5ft"
            elif abs_err <= 10.0:
                bucket = "5-10ft"
            elif abs_err <= 20.0:
                bucket = "10-20ft"
            else:
                bucket = ">20ft"
            near_offset_bins[bucket]["count"] += 1
            near_offset_bins[bucket]["correct" if bool(is_correct) else "wrong"] += 1

        for i in range(target_cpu.numel()):
            rows.append(
                {
                    "model_rank": int(model_rank[i]),
                    "pair_rank": int(pair_rank[i]),
                    "raw_rank": int(raw_rank[i]),
                    "model_margin": float(model_margin[i]),
                    "raw_margin": float(raw_margin[i]),
                    "true_tvt": float(true_tvt[i]),
                    "anchor_tvt": float(anchor_tvt[i]),
                    "true_delta": float(true_delta[i]),
                    "model_top_tvt": float(cand_tvt[i, model_pred[i]]),
                    "raw_top_tvt": float(cand_tvt[i, raw_pred[i]]),
                    "model_top_tvt_error": float(top_tvt_error[i]),
                    "true_type": int(true_type[i]),
                    "model_pred_type": int(pred_type[i]),
                    "raw_pred_type": int(raw_pred_type[i]),
                    "model_pred_index": int(model_pred[i]),
                    "raw_pred_index": int(raw_pred[i]),
                    "target_index": int(target_cpu[i]),
                }
            )

    model_ranks = np.concatenate(all_model_ranks)
    pair_ranks = np.concatenate(all_pair_ranks)
    raw_ranks = np.concatenate(all_raw_ranks)
    model_margins = np.concatenate(all_model_margins)
    raw_margins = np.concatenate(all_raw_margins)
    true_delta = np.concatenate(all_true_delta)
    pred_delta_top = np.concatenate(all_pred_delta_top)
    top_tvt_error = np.concatenate(all_top_tvt_error)
    anchor_abs_delta = np.concatenate(all_anchor_abs_delta)
    true_type = np.concatenate(all_true_type)
    pred_type = np.concatenate(all_pred_type)
    raw_pred_type = np.concatenate(all_raw_pred_type)
    model_correct = np.concatenate(all_model_correct)
    raw_correct = np.concatenate(all_raw_correct)

    summary: dict[str, object] = {}
    summary.update(summarize_ranks("model", model_ranks))
    summary.update(summarize_ranks("pair_head", pair_ranks))
    summary.update(summarize_ranks("raw_gr_similarity", raw_ranks))
    summary["n_val_rows"] = int(model_ranks.size)
    summary["checkpoint_metrics"] = checkpoint.get("metrics", {})
    summary["model_margin_median"] = float(np.median(model_margins))
    summary["model_margin_p10"] = float(np.percentile(model_margins, 10))
    summary["raw_margin_median"] = float(np.median(raw_margins))
    summary["delta_rmse_model_top_candidate_tvt"] = float(np.sqrt(np.mean(top_tvt_error**2)))
    summary["delta_rmse_model_delta_head_top"] = float(np.sqrt(np.mean((pred_delta_top - true_delta) ** 2)))
    summary["anchor_abs_delta_mean"] = float(np.mean(anchor_abs_delta))
    summary["anchor_abs_delta_p90"] = float(np.percentile(anchor_abs_delta, 90))
    summary["true_type_breakdown_model"] = candidate_type_summary(true_type, model_correct)
    summary["pred_type_breakdown_model"] = candidate_type_summary(pred_type, model_correct)
    summary["pred_type_breakdown_raw"] = candidate_type_summary(raw_pred_type, raw_correct)
    summary["model_type_confusion"] = {f"{k[0]}->{k[1]}": v for k, v in type_confusion.most_common()}
    summary["raw_type_confusion"] = {f"{k[0]}->{k[1]}": v for k, v in raw_type_confusion.most_common()}
    summary["near_pred_offset_bins"] = {
        key: dict(value) for key, value in sorted(near_offset_bins.items())
    }

    bins = [0, 2, 5, 10, 20, 50, np.inf]
    by_anchor_delta: list[dict[str, float]] = []
    for left, right in zip(bins[:-1], bins[1:]):
        mask = (anchor_abs_delta >= left) & (anchor_abs_delta < right)
        if not mask.any():
            continue
        by_anchor_delta.append(
            {
                "abs_delta_min": float(left),
                "abs_delta_max": float(right),
                "count": int(mask.sum()),
                "model_top1": float(np.mean(model_ranks[mask] <= 1)),
                "model_top5": float(np.mean(model_ranks[mask] <= 5)),
                "raw_top1": float(np.mean(raw_ranks[mask] <= 1)),
                "median_model_rank": float(np.median(model_ranks[mask])),
                "rmse_top_tvt": float(np.sqrt(np.mean(top_tvt_error[mask] ** 2))),
            }
        )
    summary["by_abs_anchor_delta"] = by_anchor_delta

    worst = sorted(rows, key=lambda row: (int(row["model_rank"]), abs(float(row["model_top_tvt_error"]))), reverse=True)
    examples = worst[: args.top_examples]
    with (out_dir / "worst_examples.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(examples[0].keys()) if examples else [])
        if examples:
            writer.writeheader()
            writer.writerows(examples)

    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
