#!/usr/bin/env python3
"""No-pandas OOF Viterbi evaluation for GR/Typewell matcher checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.gr_typewell_dataloader import (  # noqa: E402
    create_matching_dataloader,
    inspect_matching_shards,
    list_matching_shards,
    split_matching_indices_by_well_fold,
)
from models.gr_typewell_matcher import GRTypewellMatcher, MatcherConfig  # noqa: E402
from models.gr_typewell_viterbi import viterbi_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", default="outputs/tvt_matching_candidate_dataset_full")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--fold", type=int, required=True)
    p.add_argument("--transition-weights", default="0,0.02,0.05,0.1,0.2,0.5,1.0,2.0")
    p.add_argument("--penalty", choices=("l1", "l2"), default="l1")
    p.add_argument("--velocity-scale-ft-per-100ft", type=float, default=5.0)
    p.add_argument("--emission-temperature", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--viterbi-backend", choices=("numpy", "torch"), default="torch")
    p.add_argument("--viterbi-device", default="auto")
    return p.parse_args()


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_model(checkpoint_path: str | Path, device: torch.device) -> tuple[GRTypewellMatcher, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    cfg = checkpoint.get("config", {})
    model = GRTypewellMatcher(
        MatcherConfig(
            query_channels=1,
            candidate_channels=1,
            trajectory_dim=int(cfg.get("trajectory_dim", 8)),
            candidate_feature_dim=int(cfg.get("candidate_feature_dim", 12)),
            hidden=int(cfg.get("hidden", 96)),
            embedding_dim=int(cfg.get("embedding_dim", 128)),
            pair_hidden=int(cfg.get("pair_hidden", 128)),
            dropout=float(cfg.get("dropout", 0.10)),
            candidate_context_layers=int(cfg.get("candidate_context_layers", 1)),
            candidate_context_heads=int(cfg.get("candidate_context_heads", 4)),
            local_rerank_hidden=int(cfg.get("local_rerank_hidden", 64)),
            local_rerank_weight=float(cfg.get("local_rerank_weight", 0.25)),
            anchor_aware_score=bool(cfg.get("anchor_aware_score", False)),
            anchor_aware_hidden=int(cfg.get("anchor_aware_hidden", 32)),
        )
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, checkpoint


def load_metadata(shards: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    well_chunks: list[np.ndarray] = []
    md_chunks: list[np.ndarray] = []
    for info in inspect_matching_shards(shards):
        with np.load(info.path, allow_pickle=False) as archive:
            well_chunks.append(np.asarray(archive["well_id"]).astype(str))
            md_chunks.append(np.asarray(archive["md"], dtype=np.float32))
    return np.concatenate(well_chunks), np.concatenate(md_chunks)


def stable_softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    z = scores.astype(np.float64) / max(float(temperature), 1e-6)
    z -= np.max(z, axis=1, keepdims=True)
    p = np.exp(z)
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32)


def rmse_from_sse(sse: float, n: int) -> float:
    return float(np.sqrt(float(sse) / max(int(n), 1)))


@torch.no_grad()
def score_fold(args: argparse.Namespace) -> tuple[list[dict], dict]:
    device = resolve_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    cfg = checkpoint.get("config", {})
    shards = list_matching_shards(args.dataset_dir)
    well_ids, md_values = load_metadata(shards)
    _, val_indices = split_matching_indices_by_well_fold(
        shards,
        n_folds=int(args.n_folds),
        fold=int(args.fold),
        seed=int(cfg.get("seed", 1337)),
    )
    _, loader = create_matching_dataloader(
        args.dataset_dir,
        batch_size=int(args.batch_size),
        workers=int(args.workers),
        shuffle=False,
        indices=val_indices,
    )
    rows: list[dict] = []
    for batch in loader:
        candidate_mask = batch["candidate_mask"].to(device)
        outputs = model(
            batch["query"].to(device),
            batch["candidates"].to(device),
            query_mask=batch["query_mask"].to(device),
            candidate_mask=candidate_mask,
            candidate_valid=candidate_mask.any(dim=-1),
            trajectory=batch["trajectory"].to(device),
            candidate_features=batch["candidate_features"].to(device),
        )
        scores = outputs["score_logits"].detach().float().cpu().numpy()
        candidate_tvt = batch["candidate_tvt"].numpy()
        candidate_type = batch["candidate_type"].numpy()
        true_tvt = batch["true_tvt"].numpy()
        anchor_tvt = batch["anchor_tvt"].numpy()
        target = batch["target_index"].numpy()
        global_index = batch["global_index"].numpy()
        prob = stable_softmax(scores, float(args.emission_temperature))
        expected_tvt = np.sum(prob * candidate_tvt, axis=1)
        local_path = np.argmax(scores, axis=1)
        for i, gi_raw in enumerate(global_index):
            gi = int(gi_raw)
            rows.append(
                {
                    "global_index": gi,
                    "well_id": str(well_ids[gi]),
                    "md": float(md_values[gi]),
                    "scores": scores[i].astype(np.float32),
                    "candidate_tvt": candidate_tvt[i].astype(np.float32),
                    "candidate_type": candidate_type[i].astype(np.int16),
                    "true_tvt": float(true_tvt[i]),
                    "anchor_tvt": float(anchor_tvt[i]),
                    "target_index": int(target[i]),
                    "local_index": int(local_path[i]),
                    "expected_tvt": float(expected_tvt[i]),
                }
            )
    return rows, checkpoint


def evaluate(rows: list[dict], args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict]]:
    weights = parse_float_list(args.transition_weights)
    by_well: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_well[row["well_id"]].append(row)
    per_well: list[dict] = []
    predictions: list[dict] = []
    totals = {
        w: defaultdict(float)
        for w in weights
    }
    for well_id, group in by_well.items():
        group = sorted(group, key=lambda r: r["md"])
        if len(group) < 2:
            continue
        emissions = np.stack([r["scores"] for r in group])
        candidate_tvt = np.stack([r["candidate_tvt"] for r in group])
        candidate_type = np.stack([r["candidate_type"] for r in group])
        md = np.asarray([r["md"] for r in group], dtype=np.float32)
        true_tvt = np.asarray([r["true_tvt"] for r in group], dtype=np.float32)
        anchor_tvt = np.asarray([r["anchor_tvt"] for r in group], dtype=np.float32)
        target = np.asarray([r["target_index"] for r in group], dtype=np.int64)
        local_path = np.asarray([r["local_index"] for r in group], dtype=np.int64)
        expected_tvt = np.asarray([r["expected_tvt"] for r in group], dtype=np.float32)
        local_tvt = candidate_tvt[np.arange(len(group)), local_path]
        local_sse = float(np.sum(np.square(local_tvt - true_tvt)))
        expected_sse = float(np.sum(np.square(expected_tvt - true_tvt)))
        anchor_sse = float(np.sum(np.square(anchor_tvt - true_tvt)))
        local_hits = int(np.sum(local_path == target))
        n = int(len(group))
        for weight in weights:
            path = viterbi_path(
                emissions,
                candidate_tvt,
                md,
                transition_weight=float(weight),
                velocity_scale=float(args.velocity_scale_ft_per_100ft),
                penalty=args.penalty,
                backend=args.viterbi_backend,
                device=args.viterbi_device,
            )
            vit_tvt = candidate_tvt[np.arange(n), path]
            vit_type = candidate_type[np.arange(n), path]
            vit_sse = float(np.sum(np.square(vit_tvt - true_tvt)))
            vit_hits = int(np.sum(path == target))
            row = {
                "fold": int(args.fold),
                "well_id": well_id,
                "n": n,
                "transition_weight": float(weight),
                "local_recall_at_1": float(local_hits / n),
                "viterbi_recall_at_1": float(vit_hits / n),
                "local_rmse": rmse_from_sse(local_sse, n),
                "expected_rmse": rmse_from_sse(expected_sse, n),
                "viterbi_rmse": rmse_from_sse(vit_sse, n),
                "anchor_rmse": rmse_from_sse(anchor_sse, n),
                "local_sse": local_sse,
                "expected_sse": expected_sse,
                "viterbi_sse": vit_sse,
                "anchor_sse": anchor_sse,
                "local_hits": local_hits,
                "viterbi_hits": vit_hits,
                "viterbi_near_frac": float(np.mean(vit_type == 1)),
                "viterbi_anchor_frac": float(np.mean(vit_type == 4)),
                "viterbi_positive_frac": float(np.mean(vit_type == 0)),
            }
            per_well.append(row)
            total = totals[weight]
            for key in ["n", "local_sse", "expected_sse", "viterbi_sse", "anchor_sse", "local_hits", "viterbi_hits"]:
                total[key] += row[key]
            for key in ["viterbi_near_frac", "viterbi_anchor_frac", "viterbi_positive_frac"]:
                total[key] += row[key] * n
            if weight > 0:
                for i, r in enumerate(group):
                    predictions.append(
                        {
                            "fold": int(args.fold),
                            "well_id": well_id,
                            "global_index": r["global_index"],
                            "md": r["md"],
                            "true_tvt": true_tvt[i],
                            "anchor_tvt": anchor_tvt[i],
                            "local_argmax_tvt": local_tvt[i],
                            "expected_tvt": expected_tvt[i],
                            "viterbi_tvt": vit_tvt[i],
                            "target_index": target[i],
                            "local_index": local_path[i],
                            "viterbi_index": path[i],
                            "viterbi_type": vit_type[i],
                            "transition_weight": float(weight),
                        }
                    )
    summary: list[dict] = []
    for weight, t in totals.items():
        n = int(t["n"])
        if n <= 0:
            continue
        summary.append(
            {
                "fold": int(args.fold),
                "transition_weight": float(weight),
                "n": n,
                "local_recall_at_1": float(t["local_hits"] / n),
                "viterbi_recall_at_1": float(t["viterbi_hits"] / n),
                "local_rmse": rmse_from_sse(t["local_sse"], n),
                "expected_rmse": rmse_from_sse(t["expected_sse"], n),
                "viterbi_rmse": rmse_from_sse(t["viterbi_sse"], n),
                "anchor_rmse": rmse_from_sse(t["anchor_sse"], n),
                "viterbi_near_frac": float(t["viterbi_near_frac"] / n),
                "viterbi_anchor_frac": float(t["viterbi_anchor_frac"] / n),
                "viterbi_positive_frac": float(t["viterbi_positive_frac"] / n),
                "local_sse": float(t["local_sse"]),
                "expected_sse": float(t["expected_sse"]),
                "viterbi_sse": float(t["viterbi_sse"]),
                "anchor_sse": float(t["anchor_sse"]),
                "local_hits": int(t["local_hits"]),
                "viterbi_hits": int(t["viterbi_hits"]),
            }
        )
    return per_well, predictions, summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, checkpoint = score_fold(args)
    per_well, predictions, summary = evaluate(rows, args)
    write_csv(out_dir / "per_well_metrics.csv", per_well)
    write_csv(out_dir / "viterbi_predictions.csv", predictions)
    write_csv(out_dir / "summary_by_weight.csv", summary)
    best_rmse = min(summary, key=lambda r: r["viterbi_rmse"])
    best_recall = max(summary, key=lambda r: r["viterbi_recall_at_1"])
    payload = {
        "checkpoint": args.checkpoint,
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "best_by_viterbi_rmse": best_rmse,
        "best_by_recall": best_recall,
        "weights": summary,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
