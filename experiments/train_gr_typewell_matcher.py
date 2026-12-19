#!/usr/bin/env python3
"""Train the first multi-scale GR/Typewell matcher.

This script trains the retrieval and delta heads on candidate shards. The
current dataset has no trustworthy local slope label, so the sign head is
kept in the model but is deliberately excluded from the loss until such a
label is added.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.gr_typewell_dataloader import (
    create_matching_dataloader,
    list_matching_shards,
    split_matching_indices_by_well,
    split_matching_indices_by_well_fold,
)
from models.gr_typewell_matcher import GRTypewellMatcher, MatcherConfig, matcher_loss


@dataclass
class Config:
    dataset_dir: str = "outputs/tvt_matching_candidate_dataset_full"
    out_dir: str = "outputs/gr_typewell_matcher_first_run"
    epochs: int = 30
    batch_size: int = 128
    workers: int = 4
    val_fraction: float = 0.20
    n_folds: int = 0
    fold: int = 0
    seed: int = 1337
    hidden: int = 96
    embedding_dim: int = 128
    pair_hidden: int = 128
    dropout: float = 0.10
    candidate_context_layers: int = 1
    candidate_context_heads: int = 4
    local_rerank_hidden: int = 64
    local_rerank_weight: float = 0.25
    anchor_aware_score: bool = True
    anchor_aware_hidden: int = 32
    trajectory_dim: int = 8
    candidate_feature_dim: int = 12
    lr: float = 3e-4
    weight_decay: float = 1e-4
    delta_weight: float = 0.5
    retrieval_weight: float = 0.10
    hard_match_weight: float = 0.35
    margin_weight: float = 0.10
    margin: float = 0.25
    local_pairwise_weight: float = 0.20
    near_tvt_radius_ft: float = 16.0
    near_margin: float = 0.50
    ordinal_weight: float = 0.25
    ordinal_scale_ft: float = 100.0
    uncertainty_weight: float = 0.05
    grad_clip: float = 1.0
    patience: int = 12
    max_train_batches: int = 0
    max_val_batches: int = 0
    shuffle_candidates: bool = True
    checkpoint: str = ""
    freeze_non_local: bool = False
    hard_topk: int = 0
    smart_contrast: bool = False
    model_hard_topk: int = 4
    tvt_near_topk: int = 4
    gr_hard_topk: int = 4
    random_negative_topk: int = 0
    amp: bool = True
    device: str = "auto"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def _scatter_topk(mask: torch.Tensor, indices: torch.Tensor) -> None:
    if indices.numel() == 0:
        return
    mask.scatter_(1, indices.long(), True)


def build_smart_contrast_mask(
    *,
    score: torch.Tensor,
    target_index: torch.Tensor,
    candidate_tvt: torch.Tensor,
    true_tvt: torch.Tensor,
    raw_gr_similarity: torch.Tensor,
    candidate_valid: torch.Tensor,
    model_hard_topk: int,
    tvt_near_topk: int,
    gr_hard_topk: int,
    random_negative_topk: int = 0,
) -> torch.Tensor:
    """Select informative candidates for the ranking loss.

    The full candidate set is still used at validation time. During training,
    this mask keeps the target and a compact set of negatives that are hard for
    distinct reasons: high model score, close TVT offset, or high raw GR
    similarity. This targets exact candidate separation without injecting
    unavailable labels.
    """
    if score.ndim != 2:
        raise ValueError("score must be [B,K]")
    if candidate_tvt.shape != score.shape or raw_gr_similarity.shape != score.shape:
        raise ValueError("candidate_tvt and raw_gr_similarity must match score shape")
    if candidate_valid.shape != score.shape:
        raise ValueError("candidate_valid must match score shape")
    bsz, count = score.shape
    device = score.device
    target_index = target_index.long()
    candidate_ids = torch.arange(count, device=device)[None, :]
    target_mask = candidate_ids == target_index[:, None]
    valid_negative = candidate_valid.to(dtype=torch.bool) & ~target_mask
    mask = target_mask & candidate_valid.to(dtype=torch.bool)

    if model_hard_topk > 0:
        ranked = score.detach().masked_fill(~valid_negative, torch.finfo(score.dtype).min / 4)
        k = min(int(model_hard_topk), count)
        _scatter_topk(mask, ranked.topk(k, dim=1).indices)

    if tvt_near_topk > 0:
        tvt_distance = (candidate_tvt - true_tvt[:, None]).abs()
        ranked = (-tvt_distance).masked_fill(~valid_negative, torch.finfo(score.dtype).min / 4)
        k = min(int(tvt_near_topk), count)
        _scatter_topk(mask, ranked.topk(k, dim=1).indices)

    if gr_hard_topk > 0:
        ranked = raw_gr_similarity.masked_fill(~valid_negative, torch.finfo(raw_gr_similarity.dtype).min / 4)
        k = min(int(gr_hard_topk), count)
        _scatter_topk(mask, ranked.topk(k, dim=1).indices)

    if random_negative_topk > 0:
        random_score = torch.rand((bsz, count), device=device, dtype=score.dtype)
        random_score = random_score.masked_fill(~valid_negative, torch.finfo(score.dtype).min / 4)
        k = min(int(random_negative_topk), count)
        _scatter_topk(mask, random_score.topk(k, dim=1).indices)

    return mask & candidate_valid.to(dtype=torch.bool)


def forward_loss(model: GRTypewellMatcher, batch: dict[str, torch.Tensor], device: torch.device, cfg: Config):
    batch = move_batch(batch, device)
    candidate_valid = batch["candidate_mask"].any(dim=-1)
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=cfg.amp and device.type == "cuda"):
        outputs = model(
            batch["query"],
            batch["candidates"],
            query_mask=batch["query_mask"],
            candidate_mask=batch["candidate_mask"],
            candidate_valid=candidate_valid,
            trajectory=batch["trajectory"],
            candidate_features=batch["candidate_features"],
        )
        loss_candidate_mask = None
        if cfg.smart_contrast:
            loss_candidate_mask = build_smart_contrast_mask(
                score=outputs["score_logits"],
                target_index=batch["target_index"],
                candidate_tvt=batch["candidate_tvt"],
                true_tvt=batch["true_tvt"],
                raw_gr_similarity=batch["raw_gr_similarity"],
                candidate_valid=candidate_valid,
                model_hard_topk=cfg.model_hard_topk,
                tvt_near_topk=cfg.tvt_near_topk,
                gr_hard_topk=cfg.gr_hard_topk,
                random_negative_topk=cfg.random_negative_topk,
            )
        elif cfg.hard_topk > 0:
            rank_source = outputs["global_score"].detach()
            topk = rank_source.topk(min(int(cfg.hard_topk), rank_source.shape[1]), dim=1).indices
            loss_candidate_mask = torch.zeros_like(rank_source, dtype=torch.bool)
            loss_candidate_mask.scatter_(1, topk, True)
        losses = matcher_loss(
            outputs,
            batch["target_index"],
            delta_target=batch["true_tvt"] - batch["anchor_tvt"],
            labels=batch["labels"],
            candidate_tvt=batch["candidate_tvt"],
            true_tvt=batch["true_tvt"],
            loss_candidate_mask=loss_candidate_mask,
            retrieval_weight=cfg.retrieval_weight,
            hard_match_weight=cfg.hard_match_weight,
            margin_weight=cfg.margin_weight,
            margin=cfg.margin,
            local_pairwise_weight=cfg.local_pairwise_weight,
            near_tvt_radius_ft=cfg.near_tvt_radius_ft,
            near_margin=cfg.near_margin,
            delta_weight=cfg.delta_weight,
            ordinal_weight=cfg.ordinal_weight,
            ordinal_scale_ft=cfg.ordinal_scale_ft,
            uncertainty_weight=cfg.uncertainty_weight,
            sign_valid=torch.zeros_like(batch["target_index"], dtype=torch.bool),
        )
    return batch, outputs, losses


@torch.no_grad()
def evaluate(model, loader, device: torch.device, cfg: Config) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_rows = 0
    hit1 = hit2 = hit5 = 0
    delta_sq = 0.0
    top_tvt_sq = 0.0
    expected_tvt_sq = 0.0
    rank_sum = 0.0
    for batch_index, batch in enumerate(loader):
        if cfg.max_val_batches > 0 and batch_index >= cfg.max_val_batches:
            break
        batch, outputs, losses = forward_loss(model, batch, device, cfg)
        count = int(batch["target_index"].numel())
        score = outputs.get("score_logits", outputs["pair_score"])
        pred = score.argmax(dim=1)
        topk = score.topk(min(5, score.shape[1]), dim=1).indices
        target_scores = score.gather(1, batch["target_index"][:, None])
        ranks = (score > target_scores).sum(dim=1) + 1
        delta_pred = outputs["delta_tvt"].gather(1, pred[:, None]).squeeze(1)
        delta_true = batch["true_tvt"] - batch["anchor_tvt"]
        top_tvt = batch["candidate_tvt"].gather(1, pred[:, None]).squeeze(1)
        expected_tvt = (torch.softmax(score, dim=1) * batch["candidate_tvt"]).sum(dim=1)
        total_loss += float(losses["loss"].detach()) * count
        hit1 += int((pred == batch["target_index"]).sum())
        hit2 += int((ranks <= 2).sum())
        hit5 += int((topk == batch["target_index"][:, None]).any(dim=1).sum())
        delta_sq += float((delta_pred - delta_true).square().sum())
        top_tvt_sq += float((top_tvt - batch["true_tvt"]).square().sum())
        expected_tvt_sq += float((expected_tvt - batch["true_tvt"]).square().sum())
        rank_sum += float(ranks.float().sum())
        total_rows += count
    return {
        "loss": total_loss / max(total_rows, 1),
        "recall_at_1": hit1 / max(total_rows, 1),
        "recall_at_2": hit2 / max(total_rows, 1),
        "recall_at_5": hit5 / max(total_rows, 1),
        "mean_rank": rank_sum / max(total_rows, 1),
        "delta_rmse": (delta_sq / max(total_rows, 1)) ** 0.5,
        "top_tvt_rmse": (top_tvt_sq / max(total_rows, 1)) ** 0.5,
        "expected_tvt_rmse": (expected_tvt_sq / max(total_rows, 1)) ** 0.5,
    }


def parse_args() -> Config:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default=Config.dataset_dir)
    parser.add_argument("--out-dir", default=Config.out_dir)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    parser.add_argument("--batch-size", type=int, default=Config.batch_size)
    parser.add_argument("--workers", type=int, default=Config.workers)
    parser.add_argument("--n-folds", type=int, default=Config.n_folds)
    parser.add_argument("--fold", type=int, default=Config.fold)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--device", default=Config.device)
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--patience", type=int, default=Config.patience)
    parser.add_argument("--retrieval-weight", type=float, default=Config.retrieval_weight)
    parser.add_argument("--hard-match-weight", type=float, default=Config.hard_match_weight)
    parser.add_argument("--margin-weight", type=float, default=Config.margin_weight)
    parser.add_argument("--local-pairwise-weight", type=float, default=Config.local_pairwise_weight)
    parser.add_argument("--near-tvt-radius-ft", type=float, default=Config.near_tvt_radius_ft)
    parser.add_argument("--near-margin", type=float, default=Config.near_margin)
    parser.add_argument("--delta-weight", type=float, default=Config.delta_weight)
    parser.add_argument("--ordinal-weight", type=float, default=Config.ordinal_weight)
    parser.add_argument("--uncertainty-weight", type=float, default=Config.uncertainty_weight)
    parser.add_argument("--local-rerank-weight", type=float, default=Config.local_rerank_weight)
    parser.add_argument("--anchor-aware-score", action="store_true", default=Config.anchor_aware_score)
    parser.add_argument("--no-anchor-aware-score", action="store_false", dest="anchor_aware_score")
    parser.add_argument("--anchor-aware-hidden", type=int, default=Config.anchor_aware_hidden)
    parser.add_argument("--trajectory-dim", type=int, default=Config.trajectory_dim)
    parser.add_argument("--candidate-feature-dim", type=int, default=Config.candidate_feature_dim)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=Config.max_train_batches)
    parser.add_argument("--max-val-batches", type=int, default=Config.max_val_batches)
    parser.add_argument("--no-shuffle-candidates", action="store_true")
    parser.add_argument("--checkpoint", default=Config.checkpoint)
    parser.add_argument("--freeze-non-local", action="store_true")
    parser.add_argument("--hard-topk", type=int, default=Config.hard_topk)
    parser.add_argument("--smart-contrast", action="store_true")
    parser.add_argument("--model-hard-topk", type=int, default=Config.model_hard_topk)
    parser.add_argument("--tvt-near-topk", type=int, default=Config.tvt_near_topk)
    parser.add_argument("--gr-hard-topk", type=int, default=Config.gr_hard_topk)
    parser.add_argument("--random-negative-topk", type=int, default=Config.random_negative_topk)
    args = parser.parse_args()
    values = vars(args).copy()
    values.pop("no_amp", None)
    values.pop("no_shuffle_candidates", None)
    cfg = Config(
        **{
            **asdict(Config()),
            **values,
            "amp": not args.no_amp,
            "shuffle_candidates": not args.no_shuffle_candidates,
        }
    )
    return cfg


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shards = list_matching_shards(cfg.dataset_dir)
    if cfg.n_folds > 0:
        train_indices, val_indices = split_matching_indices_by_well_fold(
            shards,
            n_folds=cfg.n_folds,
            fold=cfg.fold,
            seed=cfg.seed,
        )
    else:
        train_indices, val_indices = split_matching_indices_by_well(
            shards, val_fraction=cfg.val_fraction, seed=cfg.seed
        )
    _, train_loader = create_matching_dataloader(
        cfg.dataset_dir,
        batch_size=cfg.batch_size,
        workers=cfg.workers,
        shuffle=True,
        drop_last=True,
        seed=cfg.seed,
        indices=train_indices,
        shuffle_candidates=cfg.shuffle_candidates,
    )
    _, val_loader = create_matching_dataloader(
        cfg.dataset_dir,
        batch_size=cfg.batch_size,
        workers=cfg.workers,
        shuffle=False,
        indices=val_indices,
        shuffle_candidates=False,
    )
    model = GRTypewellMatcher(
        MatcherConfig(
            query_channels=1,
            candidate_channels=1,
            trajectory_dim=cfg.trajectory_dim,
            candidate_feature_dim=cfg.candidate_feature_dim,
            hidden=cfg.hidden,
            embedding_dim=cfg.embedding_dim,
            pair_hidden=cfg.pair_hidden,
            dropout=cfg.dropout,
            candidate_context_layers=cfg.candidate_context_layers,
            candidate_context_heads=cfg.candidate_context_heads,
            local_rerank_hidden=cfg.local_rerank_hidden,
            local_rerank_weight=cfg.local_rerank_weight,
            anchor_aware_score=cfg.anchor_aware_score,
            anchor_aware_hidden=cfg.anchor_aware_hidden,
        )
    ).to(device)
    if cfg.checkpoint:
        checkpoint = torch.load(cfg.checkpoint, map_location="cpu")
        model.load_state_dict(checkpoint["model"], strict=True)
    if cfg.freeze_non_local:
        for parameter in model.parameters():
            parameter.requires_grad = False
        if model.local_reranker is None:
            raise ValueError("--freeze-non-local requires local_rerank_hidden > 0 and local_rerank_weight != 0")
        for parameter in model.local_reranker.parameters():
            parameter.requires_grad = True
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters remain")
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    best_loss = float("inf")
    best_recall_at_1 = float("-inf")
    best_top_tvt_rmse = float("inf")
    best_expected_tvt_rmse = float("inf")
    stale = 0
    history: list[dict[str, float]] = []
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        start = time.perf_counter()
        train_loss = 0.0
        train_rows = 0
        for batch_index, batch in enumerate(train_loader):
            if cfg.max_train_batches > 0 and batch_index >= cfg.max_train_batches:
                break
            optimizer.zero_grad(set_to_none=True)
            batch, _, losses = forward_loss(model, batch, device, cfg)
            scaler.scale(losses["loss"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            count = int(batch["target_index"].numel())
            train_loss += float(losses["loss"].detach()) * count
            train_rows += count
        metrics = evaluate(model, val_loader, device, cfg)
        metrics.update({"epoch": epoch, "train_loss": train_loss / max(train_rows, 1), "epoch_seconds": time.perf_counter() - start})
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            stale = 0
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "metrics": metrics}, out_dir / "best.pt")
        else:
            stale += 1
        if metrics["recall_at_1"] > best_recall_at_1:
            best_recall_at_1 = metrics["recall_at_1"]
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "metrics": metrics}, out_dir / "best_recall_at_1.pt")
        if metrics["top_tvt_rmse"] < best_top_tvt_rmse:
            best_top_tvt_rmse = metrics["top_tvt_rmse"]
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "metrics": metrics}, out_dir / "best_top_tvt_rmse.pt")
        if metrics["expected_tvt_rmse"] < best_expected_tvt_rmse:
            best_expected_tvt_rmse = metrics["expected_tvt_rmse"]
            torch.save({"model": model.state_dict(), "config": asdict(cfg), "metrics": metrics}, out_dir / "best_expected_tvt_rmse.pt")
        torch.save({"model": model.state_dict(), "config": asdict(cfg), "metrics": metrics}, out_dir / "last.pt")
        if stale >= cfg.patience:
            break
    (out_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
