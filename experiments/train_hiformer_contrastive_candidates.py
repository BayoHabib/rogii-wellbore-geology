#!/usr/bin/env python3
"""Contrastive candidate training for a HiFormer-style GR/Typewell encoder.

The candidate dataset is used as data augmentation for HiFormer:
for each horizontal GR window, the generated Typewell candidate windows form
one positive/soft-positive set and several hard/easy negatives.  The objective
is InfoNCE over candidates, plus optional continuous TVT expected-value losses
used only to keep the embedding space calibrated.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from models.geology_informed_hiformer import CMTEnhancedHiFormer1DBackbone, GIHiFormerConfig
from train_tvt_candidate_matcher import (
    TYPE_ANCHOR,
    TYPE_ANCHOR_NEAR,
    TYPE_NAMES,
    TYPE_POSITIVE,
    candidate_scalar_features,
    load_dataset,
    normalize_train,
    robust_row_standardize,
    split_by_well,
)


@dataclass
class CFG:
    dataset_dir: str = "outputs/tvt_matching_candidate_dataset_v2_fine_anchor_priority"
    out_dir: str = "outputs/hiformer_contrastive_candidates_v1"
    epochs: int = 40
    batch_size: int = 256
    embed_dim: int = 64
    out_dim: int = 96
    heads: int = 4
    dropout: float = 0.08
    attn_dropout: float = 0.05
    kv_reduction: int = 2
    scalar_hidden: int = 96
    lr: float = 1.5e-3
    weight_decay: float = 1.0e-4
    val_frac: float = 0.20
    seed: int = 1337
    num_workers: int = 0
    score_temperature: float = 0.12
    expected_temperature: float = 2.0
    contrastive_weight: float = 1.0
    hard_ce_weight: float = 0.25
    tvt_expected_weight: float = 0.05
    pos_anchor_margin_weight: float = 0.25
    pos_anchor_margin: float = 0.50
    bias_weight: float = 0.25
    grad_clip: float = 5.0
    patience: int = 10
    device: str = "auto"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def standardize_with(mean: np.ndarray, std: np.ndarray, x: np.ndarray) -> np.ndarray:
    std = std.copy()
    std[~np.isfinite(std) | (std < 1e-6)] = 1.0
    y = (x - mean) / std
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def prepare_arrays(dataset_dir: Path, train_mask: np.ndarray) -> dict[str, np.ndarray]:
    data = load_dataset(dataset_dir)
    data["query_gr"] = robust_row_standardize(data["query_gr"])
    flat_c = data["candidate_gr"].reshape(-1, data["candidate_gr"].shape[-1])
    data["candidate_gr"] = robust_row_standardize(flat_c).reshape(data["candidate_gr"].shape)
    scalar = candidate_scalar_features(data)
    data["candidate_scalar"], scalar_mean, scalar_std = normalize_train(scalar[train_mask], scalar)
    data["trajectory"], trajectory_mean, trajectory_std = normalize_train(data["trajectory"][train_mask], data["trajectory"])
    labels = data["labels"].astype(np.float32)
    labels /= np.maximum(np.sum(labels, axis=1, keepdims=True), 1e-8)
    data["labels"] = labels
    data["_scalar_mean"] = scalar_mean
    data["_scalar_std"] = scalar_std
    data["_trajectory_mean"] = trajectory_mean
    data["_trajectory_std"] = trajectory_std
    return data


class ContrastiveCandidateDataset(Dataset):
    def __init__(self, data: dict[str, np.ndarray], indices: np.ndarray):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.query_gr = torch.from_numpy(data["query_gr"][self.indices].astype(np.float32))
        self.candidate_gr = torch.from_numpy(data["candidate_gr"][self.indices].astype(np.float32))
        self.trajectory = torch.from_numpy(data["trajectory"][self.indices].astype(np.float32))
        self.scalar = torch.from_numpy(data["candidate_scalar"][self.indices].astype(np.float32))
        self.labels = torch.from_numpy(data["labels"][self.indices].astype(np.float32))
        self.candidate_tvt = torch.from_numpy(data["candidate_tvt"][self.indices].astype(np.float32))
        self.true_tvt = torch.from_numpy(data["true_tvt"][self.indices].astype(np.float32))
        self.anchor_tvt = torch.from_numpy(data["anchor_tvt"][self.indices].astype(np.float32))
        self.raw_gr_similarity = torch.from_numpy(data["raw_gr_similarity"][self.indices].astype(np.float32))
        self.candidate_type = torch.from_numpy(data["candidate_type"][self.indices].astype(np.int64))

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "query_gr": self.query_gr[i],
            "candidate_gr": self.candidate_gr[i],
            "trajectory": self.trajectory[i],
            "scalar": self.scalar[i],
            "labels": self.labels[i],
            "candidate_tvt": self.candidate_tvt[i],
            "true_tvt": self.true_tvt[i],
            "anchor_tvt": self.anchor_tvt[i],
            "raw_gr_similarity": self.raw_gr_similarity[i],
            "candidate_type": self.candidate_type[i],
        }


class HiFormerContrastiveCandidateModel(nn.Module):
    def __init__(
        self,
        trajectory_dim: int,
        scalar_dim: int,
        cfg: CFG,
    ) -> None:
        super().__init__()
        hcfg = GIHiFormerConfig(
            in_channels=1,
            embed_dim=cfg.embed_dim,
            out_dim=cfg.out_dim,
            num_heads=cfg.heads,
            dropout=cfg.dropout,
            attn_dropout=cfg.attn_dropout,
            kv_reduction=cfg.kv_reduction,
        )
        tcfg = GIHiFormerConfig(
            in_channels=1,
            embed_dim=cfg.embed_dim,
            out_dim=cfg.out_dim,
            num_heads=cfg.heads,
            dropout=cfg.dropout,
            attn_dropout=cfg.attn_dropout,
            kv_reduction=cfg.kv_reduction,
        )
        self.horizontal_encoder = CMTEnhancedHiFormer1DBackbone(hcfg)
        self.typewell_encoder = CMTEnhancedHiFormer1DBackbone(tcfg)
        self.h_pool = nn.Sequential(
            nn.Linear(cfg.out_dim * 2 + trajectory_dim, cfg.out_dim),
            nn.LayerNorm(cfg.out_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.t_pool = nn.Sequential(
            nn.Linear(cfg.out_dim * 2, cfg.out_dim),
            nn.LayerNorm(cfg.out_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.bias_head = nn.Sequential(
            nn.Linear(trajectory_dim + scalar_dim + 1, cfg.scalar_hidden),
            nn.LayerNorm(cfg.scalar_hidden),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.scalar_hidden, 1),
        )

    @staticmethod
    def pool_sequence(x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=-1)

    def forward(
        self,
        query_gr: torch.Tensor,
        candidate_gr: torch.Tensor,
        trajectory: torch.Tensor,
        scalar: torch.Tensor,
        raw_gr_similarity: torch.Tensor,
        cfg: CFG,
    ) -> torch.Tensor:
        bsz, k, width = candidate_gr.shape
        h_seq = self.horizontal_encoder(query_gr[:, None, :], output_len=query_gr.shape[-1])
        h = self.h_pool(torch.cat([self.pool_sequence(h_seq), trajectory], dim=-1))
        t_seq = self.typewell_encoder(candidate_gr.reshape(bsz * k, 1, width), output_len=width)
        t = self.t_pool(self.pool_sequence(t_seq)).reshape(bsz, k, -1)
        h_norm = F.normalize(h, dim=-1)
        t_norm = F.normalize(t, dim=-1)
        scores = torch.einsum("bd,bkd->bk", h_norm, t_norm) / max(float(cfg.score_temperature), 1e-6)
        if cfg.bias_weight != 0:
            hb = trajectory[:, None, :].expand(bsz, k, trajectory.shape[-1])
            bias_in = torch.cat([hb, scalar, raw_gr_similarity[..., None]], dim=-1)
            scores = scores + float(cfg.bias_weight) * self.bias_head(bias_in).squeeze(-1)
        return scores


def soft_ce(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * F.log_softmax(scores, dim=-1)).sum(dim=-1).mean()


def hard_ce(scores: torch.Tensor, candidate_tvt: torch.Tensor, true_tvt: torch.Tensor) -> torch.Tensor:
    target = torch.argmin(torch.abs(candidate_tvt - true_tvt[:, None]), dim=-1)
    return F.cross_entropy(scores, target)


def typed_margin(scores: torch.Tensor, candidate_type: torch.Tensor, neg_types: tuple[int, ...], margin: float) -> torch.Tensor:
    pos = candidate_type == TYPE_POSITIVE
    neg = torch.zeros_like(pos)
    for type_id in neg_types:
        neg = neg | (candidate_type == int(type_id))
    valid = pos.any(dim=1) & neg.any(dim=1)
    if not bool(valid.any()):
        return scores.new_tensor(0.0)
    pos_score = scores.masked_fill(~pos, -1.0e9).amax(dim=1)
    neg_score = scores.masked_fill(~neg, -1.0e9).amax(dim=1)
    return F.relu(float(margin) - (pos_score[valid] - neg_score[valid])).mean()


def expected_tvt(scores: torch.Tensor, candidate_tvt: torch.Tensor, temperature: float) -> torch.Tensor:
    prob = torch.softmax(scores / max(float(temperature), 1e-6), dim=-1)
    return torch.sum(prob * candidate_tvt, dim=-1)


def loss_fn(scores: torch.Tensor, batch: dict[str, torch.Tensor], cfg: CFG) -> torch.Tensor:
    loss = cfg.contrastive_weight * soft_ce(scores, batch["labels"])
    if cfg.hard_ce_weight > 0:
        loss = loss + cfg.hard_ce_weight * hard_ce(scores, batch["candidate_tvt"], batch["true_tvt"])
    if cfg.tvt_expected_weight > 0:
        pred = expected_tvt(scores, batch["candidate_tvt"], cfg.expected_temperature)
        loss = loss + cfg.tvt_expected_weight * F.huber_loss(pred, batch["true_tvt"], delta=5.0)
    if cfg.pos_anchor_margin_weight > 0:
        loss = loss + cfg.pos_anchor_margin_weight * typed_margin(
            scores,
            batch["candidate_type"],
            (TYPE_ANCHOR, TYPE_ANCHOR_NEAR),
            cfg.pos_anchor_margin,
        )
    return loss


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, cfg: CFG) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    losses = []
    rows = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        scores = model(
            batch["query_gr"],
            batch["candidate_gr"],
            batch["trajectory"],
            batch["scalar"],
            batch["raw_gr_similarity"],
            cfg,
        )
        losses.append(float(loss_fn(scores, batch, cfg).detach().cpu()))
        prob = torch.softmax(scores / max(float(cfg.expected_temperature), 1e-6), dim=-1)
        pred = scores.argmax(dim=-1)
        raw_pred = batch["raw_gr_similarity"].argmax(dim=-1)
        oracle = torch.argmin(torch.abs(batch["candidate_tvt"] - batch["true_tvt"][:, None]), dim=-1)
        anchor_mask = batch["candidate_type"] == TYPE_ANCHOR
        anchor_idx = torch.where(anchor_mask.any(dim=1), anchor_mask.float().argmax(dim=1), raw_pred)
        pred_tvt = batch["candidate_tvt"].gather(1, pred[:, None]).squeeze(1)
        raw_tvt = batch["candidate_tvt"].gather(1, raw_pred[:, None]).squeeze(1)
        oracle_tvt = batch["candidate_tvt"].gather(1, oracle[:, None]).squeeze(1)
        anchor_tvt = batch["candidate_tvt"].gather(1, anchor_idx[:, None]).squeeze(1)
        exp_tvt = torch.sum(prob * batch["candidate_tvt"], dim=-1)
        pred_type = batch["candidate_type"].gather(1, pred[:, None]).squeeze(1)
        rows.append(
            pd.DataFrame(
                {
                    "pred_error_ft": torch.abs(pred_tvt - batch["true_tvt"]).cpu().numpy(),
                    "expected_error_ft": torch.abs(exp_tvt - batch["true_tvt"]).cpu().numpy(),
                    "raw_error_ft": torch.abs(raw_tvt - batch["true_tvt"]).cpu().numpy(),
                    "oracle_error_ft": torch.abs(oracle_tvt - batch["true_tvt"]).cpu().numpy(),
                    "anchor_error_ft": torch.abs(anchor_tvt - batch["true_tvt"]).cpu().numpy(),
                    "pred_type": pred_type.cpu().numpy(),
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    metrics = {"loss": float(np.mean(losses))}
    for name in ["pred", "expected", "raw", "oracle", "anchor"]:
        e = df[f"{name}_error_ft"].to_numpy(np.float32)
        metrics[f"{name}_rmse"] = float(np.sqrt(np.mean(e * e)))
        metrics[f"{name}_mae"] = float(np.mean(e))
        metrics[f"{name}_median_abs"] = float(np.median(e))
        metrics[f"{name}_hit5"] = float(np.mean(e <= 5.0))
        metrics[f"{name}_hit10"] = float(np.mean(e <= 10.0))
        metrics[f"{name}_hit20"] = float(np.mean(e <= 20.0))
    for type_id, name in TYPE_NAMES.items():
        metrics[f"pred_type_{name}_frac"] = float(np.mean(df["pred_type"].to_numpy() == type_id))
    return metrics, df


def plot_training(history: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["epoch"], history["train_loss"], label="train")
    ax[0].plot(history["epoch"], history["val_loss"], label="val")
    ax[0].legend()
    ax[0].grid(alpha=0.2)
    ax[0].set_title("Contrastive loss")
    for key in ["val_pred_rmse", "val_expected_rmse", "val_raw_rmse", "val_anchor_rmse", "val_oracle_rmse"]:
        if key in history:
            ax[1].plot(history["epoch"], history[key], label=key.replace("val_", "").replace("_rmse", ""))
    ax[1].legend()
    ax[1].grid(alpha=0.2)
    ax[1].set_title("Validation RMSE")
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

    raw = load_dataset(Path(cfg.dataset_dir))
    train_mask, val_mask = split_by_well(raw["well_id"], cfg.val_frac, cfg.seed)
    data = prepare_arrays(Path(cfg.dataset_dir), train_mask)
    train_idx = np.flatnonzero(train_mask)
    val_idx = np.flatnonzero(val_mask)
    train_ds = ContrastiveCandidateDataset(data, train_idx)
    val_ds = ContrastiveCandidateDataset(data, val_idx)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    model = HiFormerContrastiveCandidateModel(
        trajectory_dim=data["trajectory"].shape[-1],
        scalar_dim=data["candidate_scalar"].shape[-1],
        cfg=cfg,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    print(
        json.dumps(
            {
                "device": str(device),
                "rows": int(len(data["true_tvt"])),
                "train_rows": int(len(train_ds)),
                "val_rows": int(len(val_ds)),
                "params": int(sum(p.numel() for p in model.parameters())),
            }
        ),
        flush=True,
    )

    best_rmse = float("inf")
    best_epoch = -1
    best_state = None
    best_metrics: dict[str, float] = {}
    history = []
    stale = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            scores = model(
                batch["query_gr"],
                batch["candidate_gr"],
                batch["trajectory"],
                batch["scalar"],
                batch["raw_gr_similarity"],
                cfg,
            )
            loss = loss_fn(scores, batch, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        val_metrics, _ = evaluate(model, val_loader, device, cfg)
        record = {"epoch": epoch, "lr": float(scheduler.get_last_lr()[0]), "train_loss": float(np.mean(losses))}
        record.update({f"val_{k}": v for k, v in val_metrics.items()})
        history.append(record)
        print(json.dumps(record), flush=True)
        monitor = min(val_metrics["expected_rmse"], val_metrics["pred_rmse"])
        if monitor < best_rmse:
            best_rmse = float(monitor)
            best_epoch = epoch
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if cfg.patience > 0 and stale >= cfg.patience:
            print(f"[hiformer-contrastive] early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "training_history.csv", index=False)
    plot_training(history_df, out_dir)
    final_metrics, val_df = evaluate(model, val_loader, device, cfg)
    val_df.to_csv(out_dir / "val_metrics_rows.csv", index=False)
    summary = {
        "best_epoch": best_epoch,
        "best_val_metrics": best_metrics,
        "final_val_metrics": final_metrics,
        "config": asdict(cfg),
    }
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": asdict(cfg),
            "scalar_mean": data["_scalar_mean"],
            "scalar_std": data["_scalar_std"],
            "trajectory_mean": data["_trajectory_mean"],
            "trajectory_std": data["_trajectory_std"],
        },
        out_dir / "best_hiformer_contrastive.pt",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
