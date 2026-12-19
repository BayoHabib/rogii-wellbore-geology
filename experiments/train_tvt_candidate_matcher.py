#!/usr/bin/env python3
"""Train a local TVT/Typewell candidate matcher.

This consumes the NPZ shards produced by
``build_tvt_matching_candidate_dataset.py``.  Each training row is one
horizontal GR query window plus a small candidate set of Typewell windows:
positive, near negatives, hard GR negatives, far negatives, and the anchor
candidate.  The model is a local matcher, not a trajectory decoder.

The purpose is to test whether a learned comparator can rank the correct
Typewell candidate above hard GR-similar false matches.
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


TYPE_POSITIVE = 0
TYPE_NEAR_NEG = 1
TYPE_HARD_GR_NEG = 2
TYPE_FAR_NEG = 3
TYPE_ANCHOR = 4
TYPE_ANCHOR_NEAR = 5
TYPE_NAMES = {
    TYPE_POSITIVE: "positive",
    TYPE_NEAR_NEG: "near",
    TYPE_HARD_GR_NEG: "hard_gr",
    TYPE_FAR_NEG: "far",
    TYPE_ANCHOR: "anchor",
    TYPE_ANCHOR_NEAR: "anchor_near",
}


@dataclass
class CFG:
    dataset_dir: str = "outputs/tvt_matching_candidate_dataset_full"
    out_dir: str = "outputs/tvt_candidate_matcher"
    epochs: int = 40
    batch_size: int = 1024
    hidden: int = 96
    emb_dim: int = 128
    dropout: float = 0.10
    lr: float = 2.0e-3
    weight_decay: float = 1.0e-4
    val_frac: float = 0.20
    seed: int = 1337
    num_workers: int = 0
    ce_weight: float = 1.0
    hard_ce_weight: float = 0.35
    margin_weight: float = 0.25
    margin_ft: float = 1.0
    pos_anchor_margin_weight: float = 0.60
    pos_anchor_margin: float = 0.75
    pos_near_margin_weight: float = 0.35
    pos_near_margin: float = 0.35
    expected_temperatures: str = "0.5,1.0,2.0"
    score_raw_residual: bool = True
    raw_temperature: float = 0.35
    grad_clip: float = 5.0
    patience: int = 12
    plot_examples: int = 12
    device: str = "auto"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_float_list(value: str) -> tuple[float, ...]:
    out = []
    for part in str(value).split(","):
        part = part.strip()
        if part:
            out.append(float(part))
    return tuple(out)


def metric_key(prefix: str, value: float, suffix: str = "") -> str:
    token = f"{float(value):g}".replace("-", "m").replace(".", "p")
    return f"{prefix}_t{token}{suffix}"


def list_shards(dataset_dir: Path) -> list[Path]:
    shards = sorted(dataset_dir.glob("matching_candidates_shard*.npz"))
    if not shards:
        raise FileNotFoundError(f"No matching_candidates_shard*.npz found in {dataset_dir}")
    return shards


def load_dataset(dataset_dir: Path) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for shard in list_shards(dataset_dir):
        with np.load(shard, allow_pickle=False) as d:
            for k in d.files:
                parts.setdefault(k, []).append(d[k])
    return {k: np.concatenate(v, axis=0) for k, v in parts.items()}


def split_by_well(well_id: np.ndarray, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    wells = np.unique(well_id.astype(str))
    rng = np.random.default_rng(seed)
    rng.shuffle(wells)
    n_val = max(1, int(round(len(wells) * val_frac)))
    val_wells = set(wells[:n_val])
    val = np.asarray([str(w) in val_wells for w in well_id], dtype=bool)
    return ~val, val


def normalize_train(train: np.ndarray, all_x: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = train.reshape(-1, train.shape[-1]) if train.ndim == 3 else train
    mean = np.nanmean(flat, axis=0).astype(np.float32)
    std = np.nanstd(flat, axis=0).astype(np.float32)
    mean[~np.isfinite(mean)] = 0.0
    std[~np.isfinite(std) | (std < eps)] = 1.0
    return ((all_x - mean) / std).astype(np.float32), mean, std


def robust_row_standardize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    med = np.nanmedian(x, axis=-1, keepdims=True)
    mad = np.nanmedian(np.abs(x - med), axis=-1, keepdims=True)
    scale = 1.4826 * mad
    scale[~np.isfinite(scale) | (scale < 1e-6)] = 1.0
    z = (x - med) / scale
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def candidate_scalar_features(data: dict[str, np.ndarray]) -> np.ndarray:
    cand = data["candidate_tvt"].astype(np.float32)
    anchor = data["anchor_tvt"].astype(np.float32)[:, None]
    raw = data["raw_gr_similarity"].astype(np.float32)
    delta_anchor = cand - anchor
    abs_delta_anchor = np.abs(delta_anchor)
    raw_centered = raw - np.nanmean(raw, axis=1, keepdims=True)
    raw_rank = np.argsort(np.argsort(-raw, axis=1), axis=1).astype(np.float32)
    scalar = np.stack(
        [
            delta_anchor / 100.0,
            abs_delta_anchor / 100.0,
            raw,
            raw_centered,
            raw_rank / max(cand.shape[1] - 1, 1),
        ],
        axis=-1,
    )
    return np.nan_to_num(scalar, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class CandidateMatcherDataset(Dataset):
    def __init__(self, arrays: dict[str, np.ndarray], indices: np.ndarray):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.query_gr = torch.from_numpy(arrays["query_gr"][self.indices].astype(np.float32))
        self.candidate_gr = torch.from_numpy(arrays["candidate_gr"][self.indices].astype(np.float32))
        self.trajectory = torch.from_numpy(arrays["trajectory"][self.indices].astype(np.float32))
        self.scalar = torch.from_numpy(arrays["candidate_scalar"][self.indices].astype(np.float32))
        labels = arrays["labels"][self.indices].astype(np.float32)
        labels = labels / np.maximum(labels.sum(axis=1, keepdims=True), 1e-6)
        self.labels = torch.from_numpy(labels)
        self.candidate_tvt = torch.from_numpy(arrays["candidate_tvt"][self.indices].astype(np.float32))
        self.true_tvt = torch.from_numpy(arrays["true_tvt"][self.indices].astype(np.float32))
        self.anchor_tvt = torch.from_numpy(arrays["anchor_tvt"][self.indices].astype(np.float32))
        self.raw_gr_similarity = torch.from_numpy(arrays["raw_gr_similarity"][self.indices].astype(np.float32))
        self.candidate_type = torch.from_numpy(arrays["candidate_type"][self.indices].astype(np.int64))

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
        # x: [B, W]
        h = self.net(x.unsqueeze(1))
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.proj(pooled)


class TVTCandidateMatcher(nn.Module):
    def __init__(
        self,
        trajectory_dim: int,
        scalar_dim: int,
        hidden: int,
        emb_dim: int,
        dropout: float,
        score_raw_residual: bool,
        raw_temperature: float,
    ):
        super().__init__()
        self.query_encoder = WindowEncoder(hidden, emb_dim, dropout)
        self.candidate_encoder = WindowEncoder(hidden, emb_dim, dropout)
        self.score_raw_residual = bool(score_raw_residual)
        self.raw_temperature = float(raw_temperature)
        pair_dim = emb_dim * 4 + trajectory_dim + scalar_dim
        self.score_head = nn.Sequential(
            nn.Linear(pair_dim, hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        query_gr: torch.Tensor,
        candidate_gr: torch.Tensor,
        trajectory: torch.Tensor,
        scalar: torch.Tensor,
        raw_gr_similarity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, k, width = candidate_gr.shape
        q = self.query_encoder(query_gr)
        c = self.candidate_encoder(candidate_gr.reshape(bsz * k, width)).reshape(bsz, k, -1)
        qb = q[:, None, :].expand_as(c)
        tb = trajectory[:, None, :].expand(bsz, k, trajectory.shape[-1])
        feat = torch.cat([qb, c, torch.abs(qb - c), qb * c, tb, scalar], dim=-1)
        scores = self.score_head(feat).squeeze(-1)
        if self.score_raw_residual and raw_gr_similarity is not None:
            scores = scores + raw_gr_similarity / max(self.raw_temperature, 1e-6)
        return scores


def soft_ce(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * F.log_softmax(scores, dim=-1)).sum(dim=-1).mean()


def hard_ce(scores: torch.Tensor, candidate_tvt: torch.Tensor, true_tvt: torch.Tensor) -> torch.Tensor:
    target = torch.argmin(torch.abs(candidate_tvt - true_tvt[:, None]), dim=-1)
    return F.cross_entropy(scores, target)


def margin_loss(scores: torch.Tensor, candidate_type: torch.Tensor, margin: float) -> torch.Tensor:
    pos_mask = candidate_type == TYPE_POSITIVE
    if not bool(pos_mask.any()):
        return scores.new_tensor(0.0)
    pos_score = scores.masked_fill(~pos_mask, -1.0e9).amax(dim=1)
    neg_score = scores.masked_fill(pos_mask, -1.0e9).amax(dim=1)
    return F.relu(float(margin) - (pos_score - neg_score)).mean()


def typed_pairwise_margin_loss(
    scores: torch.Tensor,
    candidate_type: torch.Tensor,
    neg_type_ids: tuple[int, ...],
    margin: float,
) -> torch.Tensor:
    pos_mask = candidate_type == TYPE_POSITIVE
    neg_mask = torch.zeros_like(pos_mask)
    for type_id in neg_type_ids:
        neg_mask = neg_mask | (candidate_type == int(type_id))
    valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
    if not bool(valid.any()):
        return scores.new_tensor(0.0)
    pos_score = scores.masked_fill(~pos_mask, -1.0e9).amax(dim=1)
    neg_score = scores.masked_fill(~neg_mask, -1.0e9).amax(dim=1)
    return F.relu(float(margin) - (pos_score[valid] - neg_score[valid])).mean()


def loss_fn(scores: torch.Tensor, batch: dict[str, torch.Tensor], cfg: CFG) -> torch.Tensor:
    loss = cfg.ce_weight * soft_ce(scores, batch["labels"])
    if cfg.hard_ce_weight > 0:
        loss = loss + cfg.hard_ce_weight * hard_ce(scores, batch["candidate_tvt"], batch["true_tvt"])
    if cfg.margin_weight > 0:
        loss = loss + cfg.margin_weight * margin_loss(scores, batch["candidate_type"], cfg.margin_ft)
    if cfg.pos_anchor_margin_weight > 0:
        loss = loss + cfg.pos_anchor_margin_weight * typed_pairwise_margin_loss(
            scores,
            batch["candidate_type"],
            (TYPE_ANCHOR, TYPE_ANCHOR_NEAR),
            cfg.pos_anchor_margin,
        )
    if cfg.pos_near_margin_weight > 0:
        loss = loss + cfg.pos_near_margin_weight * typed_pairwise_margin_loss(
            scores,
            batch["candidate_type"],
            (TYPE_NEAR_NEG,),
            cfg.pos_near_margin,
        )
    return loss


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, cfg: CFG) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    rows = []
    losses = []
    expected_temperatures = parse_float_list(cfg.expected_temperatures)
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        scores = model(
            batch["query_gr"],
            batch["candidate_gr"],
            batch["trajectory"],
            batch["scalar"],
            batch["raw_gr_similarity"],
        )
        losses.append(float(loss_fn(scores, batch, cfg).detach().cpu()))
        prob = torch.softmax(scores, dim=-1)
        pred = scores.argmax(dim=-1)
        raw_pred = batch["raw_gr_similarity"].argmax(dim=-1)
        oracle = torch.argmin(torch.abs(batch["candidate_tvt"] - batch["true_tvt"][:, None]), dim=-1)
        anchor_mask = batch["candidate_type"] == TYPE_ANCHOR
        anchor_idx = torch.where(anchor_mask.any(dim=1), anchor_mask.float().argmax(dim=1), raw_pred)
        pred_tvt = batch["candidate_tvt"].gather(1, pred[:, None]).squeeze(1)
        raw_tvt = batch["candidate_tvt"].gather(1, raw_pred[:, None]).squeeze(1)
        oracle_tvt = batch["candidate_tvt"].gather(1, oracle[:, None]).squeeze(1)
        anchor_tvt = batch["candidate_tvt"].gather(1, anchor_idx[:, None]).squeeze(1)
        true = batch["true_tvt"]
        score_sorted = torch.sort(scores, descending=True, dim=1).values
        margin_top = score_sorted[:, 0] - score_sorted[:, 1]
        top_prob = prob.gather(1, pred[:, None]).squeeze(1)
        pred_type = batch["candidate_type"].gather(1, pred[:, None]).squeeze(1)
        pos_mask = batch["candidate_type"] == TYPE_POSITIVE
        pos_rank = (scores > scores.masked_fill(~pos_mask, -1.0e9).amax(dim=1, keepdim=True)).sum(dim=1) + 1
        frame = {
            "pred_error_ft": torch.abs(pred_tvt - true).cpu().numpy(),
            "raw_error_ft": torch.abs(raw_tvt - true).cpu().numpy(),
            "oracle_error_ft": torch.abs(oracle_tvt - true).cpu().numpy(),
            "anchor_error_ft": torch.abs(anchor_tvt - true).cpu().numpy(),
            "pred_type": pred_type.cpu().numpy(),
            "top_margin": margin_top.cpu().numpy(),
            "top_prob": top_prob.cpu().numpy(),
            "pos_rank": pos_rank.cpu().numpy(),
        }
        for temp in expected_temperatures:
            tprob = torch.softmax(scores / max(float(temp), 1e-6), dim=-1)
            expected_tvt = torch.sum(tprob * batch["candidate_tvt"], dim=1)
            expected_var = torch.sum(tprob * (batch["candidate_tvt"] - expected_tvt[:, None]).pow(2), dim=1)
            err = torch.abs(expected_tvt - true)
            frame[metric_key("expected_error_ft", temp)] = err.cpu().numpy()
            frame[metric_key("expected_std_ft", temp)] = torch.sqrt(torch.clamp(expected_var, min=0.0)).cpu().numpy()
        rows.append(
            pd.DataFrame(frame)
        )
    df = pd.concat(rows, ignore_index=True)
    e = df["pred_error_ft"].to_numpy(np.float32)
    raw = df["raw_error_ft"].to_numpy(np.float32)
    oracle = df["oracle_error_ft"].to_numpy(np.float32)
    anchor = df["anchor_error_ft"].to_numpy(np.float32)
    metrics = {
        "loss": float(np.mean(losses)),
        "rmse": float(np.sqrt(np.mean(e * e))),
        "mae": float(np.mean(e)),
        "median_abs": float(np.median(e)),
        "hit5": float(np.mean(e <= 5.0)),
        "hit10": float(np.mean(e <= 10.0)),
        "hit20": float(np.mean(e <= 20.0)),
        "raw_rmse": float(np.sqrt(np.mean(raw * raw))),
        "raw_mae": float(np.mean(raw)),
        "oracle_rmse": float(np.sqrt(np.mean(oracle * oracle))),
        "oracle_mae": float(np.mean(oracle)),
        "anchor_rmse": float(np.sqrt(np.mean(anchor * anchor))),
        "anchor_mae": float(np.mean(anchor)),
        "beats_raw_frac": float(np.mean(e < raw)),
        "beats_anchor_frac": float(np.mean(e < anchor)),
        "pos_rank_mean": float(df["pos_rank"].mean()),
        "pos_rank_median": float(df["pos_rank"].median()),
        "top_margin_mean": float(df["top_margin"].mean()),
        "top_prob_mean": float(df["top_prob"].mean()),
    }
    for temp in expected_temperatures:
        err_col = metric_key("expected_error_ft", temp)
        std_col = metric_key("expected_std_ft", temp)
        exp_err = df[err_col].to_numpy(np.float32)
        metrics[metric_key("expected_rmse", temp)] = float(np.sqrt(np.mean(exp_err * exp_err)))
        metrics[metric_key("expected_mae", temp)] = float(np.mean(exp_err))
        metrics[metric_key("expected_median_abs", temp)] = float(np.median(exp_err))
        metrics[metric_key("expected_hit5", temp)] = float(np.mean(exp_err <= 5.0))
        metrics[metric_key("expected_hit10", temp)] = float(np.mean(exp_err <= 10.0))
        metrics[metric_key("expected_hit20", temp)] = float(np.mean(exp_err <= 20.0))
        metrics[metric_key("expected_std_mean", temp)] = float(df[std_col].mean())
    for type_id, name in TYPE_NAMES.items():
        metrics[f"pred_type_{name}_frac"] = float(np.mean(df["pred_type"].to_numpy() == type_id))
    return metrics, df


def write_report(out_dir: Path, cfg: CFG, summary: dict[str, object]) -> None:
    lines = [
        "# TVT Candidate Matcher",
        "",
        f"- dataset: `{cfg.dataset_dir}`",
        f"- best epoch: {summary.get('best_epoch')}",
        f"- best val RMSE: {summary.get('best_val_rmse'):.4f}",
        "",
        "## Final validation",
        "",
    ]
    final = summary.get("best_val_metrics", {})
    if isinstance(final, dict):
        for k, v in final.items():
            if isinstance(v, float):
                lines.append(f"- {k}: {v:.6f}")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_training(history: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["epoch"], history["train_loss"], label="train")
    ax[0].plot(history["epoch"], history["val_loss"], label="val")
    ax[0].set_title("Loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    ax[1].plot(history["epoch"], history["val_rmse"], label="matcher")
    ax[1].plot(history["epoch"], history["val_raw_rmse"], label="raw GR")
    ax[1].plot(history["epoch"], history["val_anchor_rmse"], label="anchor candidate")
    ax[1].plot(history["epoch"], history["val_oracle_rmse"], label="oracle")
    ax[1].set_title("Validation RMSE")
    ax[1].set_xlabel("epoch")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def export_predictions(
    model: nn.Module,
    ds: CandidateMatcherDataset,
    loader: DataLoader,
    device: torch.device,
    out_path: Path,
) -> None:
    model.eval()
    rows = []
    offset = 0
    with torch.no_grad():
        for batch in loader:
            size = int(batch["query_gr"].shape[0])
            idx = ds.indices[offset : offset + size]
            offset += size
            bdev = {k: v.to(device) for k, v in batch.items()}
            scores = model(
                bdev["query_gr"],
                bdev["candidate_gr"],
                bdev["trajectory"],
                bdev["scalar"],
                bdev["raw_gr_similarity"],
            )
            pred = scores.argmax(dim=-1).cpu().numpy()
            score_np = scores.detach().cpu().numpy()
            cand = batch["candidate_tvt"].numpy()
            true = batch["true_tvt"].numpy()
            ctype = batch["candidate_type"].numpy()
            rows.append(
                pd.DataFrame(
                    {
                        "dataset_index": idx,
                        "pred_candidate": pred,
                        "pred_tvt": cand[np.arange(size), pred],
                        "true_tvt": true,
                        "pred_error_ft": np.abs(cand[np.arange(size), pred] - true),
                        "pred_type": ctype[np.arange(size), pred],
                        "top_score": score_np[np.arange(size), pred],
                    }
                )
            )
    pd.concat(rows, ignore_index=True).to_csv(out_path, index=False)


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

    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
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

    train_ds = CandidateMatcherDataset(data, train_idx)
    val_ds = CandidateMatcherDataset(data, val_idx)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = TVTCandidateMatcher(
        trajectory_dim=int(data["trajectory"].shape[-1]),
        scalar_dim=int(data["candidate_scalar"].shape[-1]),
        hidden=cfg.hidden,
        emb_dim=cfg.emb_dim,
        dropout=cfg.dropout,
        score_raw_residual=cfg.score_raw_residual,
        raw_temperature=cfg.raw_temperature,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))

    print(
        json.dumps(
            {
                "device": str(device),
                "rows": int(len(data["true_tvt"])),
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "wells": int(len(np.unique(data["well_id"].astype(str)))),
                "params": int(sum(p.numel() for p in model.parameters())),
            }
        ),
        flush=True,
    )

    best_rmse = math.inf
    best_epoch = 0
    best_state = None
    best_metrics: dict[str, float] = {}
    history = []
    stale = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            scores = model(
                batch["query_gr"],
                batch["candidate_gr"],
                batch["trajectory"],
                batch["scalar"],
                batch["raw_gr_similarity"],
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
        record = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": float(np.mean(losses)),
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if val_metrics["rmse"] < best_rmse:
            best_rmse = float(val_metrics["rmse"])
            best_epoch = epoch
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if cfg.patience > 0 and stale >= cfg.patience:
            print(f"[candidate-matcher] early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    hist.to_csv(out_dir / "training_history.csv", index=False)
    plot_training(hist, out_dir)
    final_metrics, val_detail = evaluate(model, val_loader, device, cfg)
    val_detail.to_csv(out_dir / "val_detail_metrics.csv", index=False)
    export_predictions(model, val_ds, val_loader, device, out_dir / "val_predictions.csv")
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": asdict(cfg),
            "trajectory_mean": traj_mean,
            "trajectory_std": traj_std,
            "scalar_mean": scalar_mean,
            "scalar_std": scalar_std,
            "best_epoch": best_epoch,
            "best_val_metrics": best_metrics,
            "final_val_metrics": final_metrics,
        },
        out_dir / "best_candidate_matcher.pt",
    )
    summary = {
        "best_epoch": best_epoch,
        "best_val_rmse": best_rmse,
        "best_val_metrics": best_metrics,
        "final_val_metrics": final_metrics,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_report(out_dir, cfg, summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
