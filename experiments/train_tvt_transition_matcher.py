#!/usr/bin/env python3
"""Train a local transition matcher over TVT candidate pairs.

The position matcher learns plausible TVT zones independently.  This script
changes the training data presentation: each example is a transition between
two adjacent MD samples, represented as a pair of previous/current Typewell
candidates.  The model is trained to score the physically correct transition
above targeted negatives such as anchor-stay, wrong-sign, too-flat, and random
pairs.

This is intentionally a first diagnostic stage.  If transition classification
works, the score can be inserted as a learned transition potential in Viterbi or
beam search.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from train_tvt_candidate_matcher import (
    TYPE_ANCHOR,
    TYPE_ANCHOR_NEAR,
    TYPE_FAR_NEG,
    TYPE_HARD_GR_NEG,
    TYPE_NEAR_NEG,
    TYPE_POSITIVE,
    candidate_scalar_features,
    load_dataset,
    robust_row_standardize,
    split_by_well,
)


@dataclass
class CFG:
    dataset_dir: str = "outputs/tvt_matching_candidate_dataset_v2_fine_anchor_priority"
    out_dir: str = "outputs/tvt_transition_matcher_v1"
    epochs: int = 40
    batch_size: int = 2048
    hidden: int = 96
    emb_dim: int = 96
    dropout: float = 0.10
    lr: float = 1.5e-3
    weight_decay: float = 1.0e-4
    val_frac: float = 0.20
    seed: int = 1337
    num_workers: int = 0
    pairs_per_transition: int = 12
    positive_sigma_ft: float = 2.0
    velocity_sigma_ft_per_100md: float = 0.8
    bce_weight: float = 1.0
    rank_weight: float = 1.0
    rank_margin: float = 0.75
    grad_clip: float = 5.0
    patience: int = 12
    device: str = "auto"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def normalize_train(train: np.ndarray, all_x: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = train.reshape(-1, train.shape[-1]) if train.ndim == 3 else train
    mean = np.nanmean(flat, axis=0).astype(np.float32)
    std = np.nanstd(flat, axis=0).astype(np.float32)
    mean[~np.isfinite(mean)] = 0.0
    std[~np.isfinite(std) | (std < eps)] = 1.0
    return ((all_x - mean) / std).astype(np.float32), mean, std

def query_stats(query_gr: np.ndarray) -> np.ndarray:
    x = np.asarray(query_gr, dtype=np.float32)
    mean = np.nanmean(x, axis=1)
    std = np.nanstd(x, axis=1)
    amp = np.nanpercentile(x, 95, axis=1) - np.nanpercentile(x, 5, axis=1)
    rough = np.nanmean(np.abs(np.diff(x, axis=1)), axis=1)
    return np.stack([mean, std, amp, rough], axis=1).astype(np.float32)


def build_transition_index(data: dict[str, np.ndarray], row_indices: np.ndarray) -> list[tuple[int, int]]:
    df = pd.DataFrame(
        {
            "idx": row_indices.astype(np.int64),
            "well_id": data["well_id"][row_indices].astype(str),
            "md": data["md"][row_indices].astype(np.float32),
        }
    )
    pairs: list[tuple[int, int]] = []
    for _, g in df.sort_values(["well_id", "md"]).groupby("well_id"):
        idx = g["idx"].to_numpy(np.int64)
        if len(idx) < 2:
            continue
        pairs.extend((int(a), int(b)) for a, b in zip(idx[:-1], idx[1:]))
    return pairs


def nearest_candidate(candidates: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(candidates.astype(np.float32) - float(value))))


def first_type(candidate_type: np.ndarray, type_id: int, fallback: int) -> int:
    hits = np.flatnonzero(candidate_type == int(type_id))
    return int(hits[0]) if len(hits) else int(fallback)


def transition_label(prev_tvt: float, cur_tvt: float, true_prev: float, true_cur: float, md_delta: float, cfg: CFG) -> float:
    e0 = abs(float(prev_tvt) - float(true_prev))
    e1 = abs(float(cur_tvt) - float(true_cur))
    true_v = (float(true_cur) - float(true_prev)) / max(float(md_delta), 1.0) * 100.0
    cand_v = (float(cur_tvt) - float(prev_tvt)) / max(float(md_delta), 1.0) * 100.0
    endpoint = math.exp(-0.5 * ((e0 * e0 + e1 * e1) ** 0.5 / max(cfg.positive_sigma_ft, 1e-6)) ** 2)
    vel = math.exp(-0.5 * ((cand_v - true_v) / max(cfg.velocity_sigma_ft_per_100md, 1e-6)) ** 2)
    return float(endpoint * vel)


def sample_transition_pairs(
    data: dict[str, np.ndarray],
    prev_idx: int,
    cur_idx: int,
    cfg: CFG,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prev_cand = data["candidate_tvt"][prev_idx].astype(np.float32)
    cur_cand = data["candidate_tvt"][cur_idx].astype(np.float32)
    prev_type = data["candidate_type"][prev_idx].astype(np.int64)
    cur_type = data["candidate_type"][cur_idx].astype(np.int64)
    true_prev = float(data["true_tvt"][prev_idx])
    true_cur = float(data["true_tvt"][cur_idx])
    anchor_prev = float(data["anchor_tvt"][prev_idx])
    anchor_cur = float(data["anchor_tvt"][cur_idx])
    md_delta = float(data["md"][cur_idx] - data["md"][prev_idx])

    pairs: list[tuple[int, int]] = []
    pos_prev = nearest_candidate(prev_cand, true_prev)
    pos_cur = nearest_candidate(cur_cand, true_cur)
    pairs.append((pos_prev, pos_cur))

    # Anchor-stay and near-anchor transitions test the failure mode we observed.
    anc_prev = first_type(prev_type, TYPE_ANCHOR, nearest_candidate(prev_cand, anchor_prev))
    anc_cur = first_type(cur_type, TYPE_ANCHOR, nearest_candidate(cur_cand, anchor_cur))
    pairs.append((anc_prev, anc_cur))
    an_prev = first_type(prev_type, TYPE_ANCHOR_NEAR, anc_prev)
    an_cur = first_type(cur_type, TYPE_ANCHOR_NEAR, anc_cur)
    pairs.append((an_prev, an_cur))

    # Too-flat: correct previous position, current stays near previous truth.
    flat_cur = nearest_candidate(cur_cand, true_prev)
    pairs.append((pos_prev, flat_cur))

    # Wrong sign: reflect the true displacement around previous true TVT.
    true_delta = true_cur - true_prev
    wrong_cur = nearest_candidate(cur_cand, true_prev - true_delta)
    pairs.append((pos_prev, wrong_cur))

    # Current-good but previous-bad tests whether the transition is coherent.
    wrong_prev = nearest_candidate(prev_cand, true_cur)
    pairs.append((wrong_prev, pos_cur))

    # Include locally confusing hard/near candidates when present.
    for type_id in (TYPE_NEAR_NEG, TYPE_HARD_GR_NEG, TYPE_FAR_NEG):
        p = first_type(prev_type, type_id, pos_prev)
        c = first_type(cur_type, type_id, pos_cur)
        pairs.append((p, c))

    k = prev_cand.shape[0]
    while len(pairs) < int(cfg.pairs_per_transition):
        pairs.append((int(rng.integers(0, k)), int(rng.integers(0, k))))

    # Deduplicate while preserving targeted negatives, then refill randomly.
    seen = set()
    uniq: list[tuple[int, int]] = []
    for p in pairs:
        if p in seen:
            continue
        seen.add(p)
        uniq.append(p)
    while len(uniq) < int(cfg.pairs_per_transition):
        p = (int(rng.integers(0, k)), int(rng.integers(0, k)))
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    pair_arr = np.asarray(uniq[: int(cfg.pairs_per_transition)], dtype=np.int64)
    labels = np.asarray(
        [
            transition_label(prev_cand[p], cur_cand[c], true_prev, true_cur, md_delta, cfg)
            for p, c in pair_arr
        ],
        dtype=np.float32,
    )
    labels[0] = max(float(labels[0]), 0.95)
    return pair_arr[:, 0], pair_arr[:, 1], labels


class TransitionDataset(Dataset):
    def __init__(self, data: dict[str, np.ndarray], transition_pairs: list[tuple[int, int]], cfg: CFG, seed: int):
        self.data = data
        self.transition_pairs = transition_pairs
        self.cfg = cfg
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.transition_pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        prev_idx, cur_idx = self.transition_pairs[idx]
        rng = np.random.default_rng(self.seed + idx)
        prev_k, cur_k, labels = sample_transition_pairs(self.data, prev_idx, cur_idx, self.cfg, rng)
        prev_q = np.repeat(self.data["query_gr"][prev_idx][None, :], len(prev_k), axis=0)
        cur_q = np.repeat(self.data["query_gr"][cur_idx][None, :], len(prev_k), axis=0)
        prev_c = self.data["candidate_gr"][prev_idx][prev_k]
        cur_c = self.data["candidate_gr"][cur_idx][cur_k]
        prev_tvt = self.data["candidate_tvt"][prev_idx][prev_k].astype(np.float32)
        cur_tvt = self.data["candidate_tvt"][cur_idx][cur_k].astype(np.float32)
        md_delta = float(self.data["md"][cur_idx] - self.data["md"][prev_idx])
        delta_tvt = cur_tvt - prev_tvt
        velocity = delta_tvt / max(md_delta, 1.0) * 100.0
        anchor_prev = float(self.data["anchor_tvt"][prev_idx])
        anchor_cur = float(self.data["anchor_tvt"][cur_idx])
        true_prev = float(self.data["true_tvt"][prev_idx])
        true_cur = float(self.data["true_tvt"][cur_idx])
        scalar_prev = self.data["candidate_scalar"][prev_idx][prev_k]
        scalar_cur = self.data["candidate_scalar"][cur_idx][cur_k]
        traj_prev = self.data["trajectory"][prev_idx]
        traj_cur = self.data["trajectory"][cur_idx]
        traj = np.repeat(
            np.concatenate([traj_prev, traj_cur, traj_cur - traj_prev]).astype(np.float32)[None, :],
            len(prev_k),
            axis=0,
        )
        qstats = np.repeat(
            np.concatenate(
                [
                    query_stats(self.data["query_gr"][prev_idx][None, :])[0],
                    query_stats(self.data["query_gr"][cur_idx][None, :])[0],
                    query_stats((self.data["query_gr"][cur_idx] - self.data["query_gr"][prev_idx])[None, :])[0],
                ]
            )[None, :].astype(np.float32),
            len(prev_k),
            axis=0,
        )
        numeric = np.concatenate(
            [
                ((prev_tvt - anchor_prev) / 100.0)[:, None],
                ((cur_tvt - anchor_cur) / 100.0)[:, None],
                (delta_tvt / 20.0)[:, None],
                (velocity / 5.0)[:, None],
                np.full((len(prev_k), 1), md_delta / 100.0, dtype=np.float32),
                scalar_prev,
                scalar_cur,
                traj,
                qstats,
            ],
            axis=1,
        )
        return {
            "prev_q": torch.from_numpy(prev_q.astype(np.float32)),
            "cur_q": torch.from_numpy(cur_q.astype(np.float32)),
            "prev_c": torch.from_numpy(prev_c.astype(np.float32)),
            "cur_c": torch.from_numpy(cur_c.astype(np.float32)),
            "numeric": torch.from_numpy(np.nan_to_num(numeric).astype(np.float32)),
            "labels": torch.from_numpy(labels.astype(np.float32)),
            "prev_tvt": torch.from_numpy(prev_tvt.astype(np.float32)),
            "cur_tvt": torch.from_numpy(cur_tvt.astype(np.float32)),
            "true_prev": torch.tensor(true_prev, dtype=torch.float32),
            "true_cur": torch.tensor(true_cur, dtype=torch.float32),
        }


def collate_transition(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    out = {}
    for key in batch[0]:
        vals = [b[key] for b in batch]
        if vals[0].ndim == 0:
            out[key] = torch.stack(vals)
        else:
            out[key] = torch.cat(vals, dim=0)
    return out


class WindowEncoder(nn.Module):
    def __init__(self, hidden: int, emb_dim: int, dropout: float):
        super().__init__()
        groups = 8 if hidden % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv1d(1, hidden, kernel_size=7, padding=3),
            nn.GroupNorm(groups, hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GroupNorm(groups, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.GroupNorm(groups, hidden),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(hidden * 2, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x.unsqueeze(1))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.proj(pooled)


class TVTTransitionMatcher(nn.Module):
    def __init__(self, numeric_dim: int, hidden: int, emb_dim: int, dropout: float):
        super().__init__()
        self.encoder = WindowEncoder(hidden, emb_dim, dropout)
        pair_dim = emb_dim * 10 + numeric_dim
        self.head = nn.Sequential(
            nn.Linear(pair_dim, hidden * 3),
            nn.LayerNorm(hidden * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        prev_q: torch.Tensor,
        cur_q: torch.Tensor,
        prev_c: torch.Tensor,
        cur_c: torch.Tensor,
        numeric: torch.Tensor,
    ) -> torch.Tensor:
        epq = self.encoder(prev_q)
        ecq = self.encoder(cur_q)
        epc = self.encoder(prev_c)
        ecc = self.encoder(cur_c)
        feat = torch.cat(
            [
                epq,
                ecq,
                epc,
                ecc,
                ecq - epq,
                ecc - epc,
                torch.abs(epq - epc),
                torch.abs(ecq - ecc),
                epq * epc,
                ecq * ecc,
                numeric,
            ],
            dim=-1,
        )
        return self.head(feat).squeeze(-1)


def transition_loss(scores: torch.Tensor, labels: torch.Tensor, cfg: CFG) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(scores, labels)
    # Each group is one adjacent MD transition with pairs_per_transition sampled candidates.
    k = int(cfg.pairs_per_transition)
    if scores.numel() % k != 0:
        return bce
    s = scores.reshape(-1, k)
    y = labels.reshape(-1, k)
    pos_idx = y.argmax(dim=1)
    pos_s = s.gather(1, pos_idx[:, None]).squeeze(1)
    neg_s = s.masked_fill(F.one_hot(pos_idx, k).bool(), -1e9).amax(dim=1)
    rank = F.relu(float(cfg.rank_margin) - (pos_s - neg_s)).mean()
    return cfg.bce_weight * bce + cfg.rank_weight * rank


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, cfg: CFG) -> dict[str, float]:
    model.eval()
    losses = []
    rows = []
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        scores = model(b["prev_q"], b["cur_q"], b["prev_c"], b["cur_c"], b["numeric"])
        losses.append(float(transition_loss(scores, b["labels"], cfg).detach().cpu()))
        k = int(cfg.pairs_per_transition)
        s = scores.reshape(-1, k)
        y = b["labels"].reshape(-1, k)
        prev_tvt = b["prev_tvt"].reshape(-1, k)
        cur_tvt = b["cur_tvt"].reshape(-1, k)
        true_prev = b["true_prev"][:, None]
        true_cur = b["true_cur"][:, None]
        pred = s.argmax(dim=1)
        oracle = y.argmax(dim=1)
        prob = torch.softmax(s, dim=1)
        pred_prev = prev_tvt.gather(1, pred[:, None]).squeeze(1)
        pred_cur = cur_tvt.gather(1, pred[:, None]).squeeze(1)
        oracle_prev = prev_tvt.gather(1, oracle[:, None]).squeeze(1)
        oracle_cur = cur_tvt.gather(1, oracle[:, None]).squeeze(1)
        exp_prev = torch.sum(prob * prev_tvt, dim=1)
        exp_cur = torch.sum(prob * cur_tvt, dim=1)
        pred_e = torch.sqrt((pred_prev - true_prev.squeeze(1)).pow(2) + (pred_cur - true_cur.squeeze(1)).pow(2))
        oracle_e = torch.sqrt((oracle_prev - true_prev.squeeze(1)).pow(2) + (oracle_cur - true_cur.squeeze(1)).pow(2))
        exp_e = torch.sqrt((exp_prev - true_prev.squeeze(1)).pow(2) + (exp_cur - true_cur.squeeze(1)).pow(2))
        rows.append(
            pd.DataFrame(
                {
                    "pred_pair_error": pred_e.cpu().numpy(),
                    "oracle_pair_error": oracle_e.cpu().numpy(),
                    "expected_pair_error": exp_e.cpu().numpy(),
                    "hit_oracle": (pred == oracle).cpu().numpy(),
                    "top_label": y.gather(1, pred[:, None]).squeeze(1).cpu().numpy(),
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    pred = df["pred_pair_error"].to_numpy(np.float32)
    exp = df["expected_pair_error"].to_numpy(np.float32)
    oracle = df["oracle_pair_error"].to_numpy(np.float32)
    return {
        "loss": float(np.mean(losses)),
        "pair_rmse": float(np.sqrt(np.mean(pred * pred))),
        "pair_mae": float(np.mean(pred)),
        "pair_median": float(np.median(pred)),
        "expected_pair_rmse": float(np.sqrt(np.mean(exp * exp))),
        "oracle_pair_rmse": float(np.sqrt(np.mean(oracle * oracle))),
        "oracle_hit": float(df["hit_oracle"].mean()),
        "top_label_mean": float(df["top_label"].mean()),
    }


def plot_training(history: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["epoch"], history["train_loss"], label="train")
    ax[0].plot(history["epoch"], history["val_loss"], label="val")
    ax[0].legend()
    ax[0].grid(alpha=0.2)
    ax[0].set_title("Loss")
    ax[1].plot(history["epoch"], history["val_pair_rmse"], label="top pair")
    ax[1].plot(history["epoch"], history["val_expected_pair_rmse"], label="expected pair")
    ax[1].plot(history["epoch"], history["val_oracle_pair_rmse"], label="oracle")
    ax[1].legend()
    ax[1].grid(alpha=0.2)
    ax[1].set_title("Pair transition RMSE")
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def parse_args() -> CFG:
    p = argparse.ArgumentParser(description=__doc__)
    for field, value in asdict(CFG()).items():
        name = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            p.add_argument(name, action=argparse.BooleanOptionalAction, default=value)
        else:
            p.add_argument(name, type=type(value), default=value)
    return CFG(**vars(p.parse_args()))


def main() -> None:
    cfg = parse_args()
    seed_everything(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else ("cpu" if cfg.device == "auto" else cfg.device))

    data = load_dataset(Path(cfg.dataset_dir))
    data["query_gr"] = robust_row_standardize(data["query_gr"])
    flat_c = data["candidate_gr"].reshape(-1, data["candidate_gr"].shape[-1])
    data["candidate_gr"] = robust_row_standardize(flat_c).reshape(data["candidate_gr"].shape)
    data["candidate_scalar"] = candidate_scalar_features(data)
    train_mask, val_mask = split_by_well(data["well_id"], cfg.val_frac, cfg.seed)
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)
    data["trajectory"], traj_mean, traj_std = normalize_train(data["trajectory"][train_idx], data["trajectory"])
    data["candidate_scalar"], scalar_mean, scalar_std = normalize_train(
        data["candidate_scalar"][train_idx], data["candidate_scalar"]
    )

    train_pairs = build_transition_index(data, train_idx)
    val_pairs = build_transition_index(data, val_idx)
    train_ds = TransitionDataset(data, train_pairs, cfg, cfg.seed)
    val_ds = TransitionDataset(data, val_pairs, cfg, cfg.seed + 99991)
    sample = train_ds[0]
    numeric_dim = int(sample["numeric"].shape[-1])
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_transition,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_transition,
        pin_memory=device.type == "cuda",
    )
    model = TVTTransitionMatcher(numeric_dim, cfg.hidden, cfg.emb_dim, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))

    print(
        json.dumps(
            {
                "device": str(device),
                "rows": int(len(data["true_tvt"])),
                "train_transitions": int(len(train_pairs)),
                "val_transitions": int(len(val_pairs)),
                "pairs_per_transition": int(cfg.pairs_per_transition),
                "numeric_dim": numeric_dim,
                "params": int(sum(p.numel() for p in model.parameters())),
            }
        ),
        flush=True,
    )

    best_metric = math.inf
    best_epoch = 0
    best_state = None
    best_metrics: dict[str, float] = {}
    history = []
    stale = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            b = {k: v.to(device) for k, v in batch.items()}
            scores = model(b["prev_q"], b["cur_q"], b["prev_c"], b["cur_c"], b["numeric"])
            loss = transition_loss(scores, b["labels"], cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        val_metrics = evaluate(model, val_loader, device, cfg)
        record = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": float(np.mean(losses)),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        metric = float(val_metrics["expected_pair_rmse"])
        if metric < best_metric:
            best_metric = metric
            best_epoch = epoch
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if cfg.patience > 0 and stale >= cfg.patience:
            print(f"[transition-matcher] early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "training_history.csv", index=False)
    plot_training(history_df, out_dir)
    final_metrics = evaluate(model, val_loader, device, cfg)
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": asdict(cfg),
            "trajectory_mean": traj_mean,
            "trajectory_std": traj_std,
            "scalar_mean": scalar_mean,
            "scalar_std": scalar_std,
            "numeric_dim": numeric_dim,
            "best_epoch": best_epoch,
            "best_val_metrics": best_metrics,
            "final_val_metrics": final_metrics,
        },
        out_dir / "best_transition_matcher.pt",
    )
    summary = {
        "best_epoch": best_epoch,
        "best_val_metric": best_metric,
        "best_val_metrics": best_metrics,
        "final_val_metrics": final_metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
