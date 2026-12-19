#!/usr/bin/env python3
"""Train a full-well TVT belief model over inference-time candidates.

This model is the first integrated replacement for the separate local matcher
and transition matcher.  For every MD sample it scores the available Typewell
candidates, exchanges context along the whole well with a temporal convolution,
then predicts a belief distribution over candidates and the expected TVT.

By default the model is only allowed to use candidates available at inference:
hard GR matches, far negatives, anchor, and anchor-near.  Label-derived
positive/near candidates are used only to build diagnostics in other scripts,
not as selectable states here.
"""

from __future__ import annotations

import argparse
import json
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
    candidate_scalar_features,
    load_dataset,
    normalize_train,
    robust_row_standardize,
    split_by_well,
)


@dataclass
class CFG:
    dataset_dir: str = "outputs/tvt_matching_candidate_dataset_v2_fine_anchor_priority"
    out_dir: str = "outputs/tvt_belief_sequence_model_v1"
    epochs: int = 80
    batch_size: int = 8
    hidden: int = 96
    emb_dim: int = 96
    context_layers: int = 7
    kernel_size: int = 5
    dropout: float = 0.10
    lr: float = 1.5e-3
    weight_decay: float = 1.0e-4
    val_frac: float = 0.20
    seed: int = 1337
    num_workers: int = 0
    label_sigma_ft: float = 4.0
    expected_temperature: float = 1.5
    tvt_weight: float = 1.0
    ce_weight: float = 0.35
    velocity_weight: float = 0.45
    curvature_weight: float = 0.10
    smooth_curvature_weight: float = 0.01
    anchor_safe_weight: float = 0.20
    entropy_weight: float = 0.0
    huber_delta_ft: float = 5.0
    grad_clip: float = 5.0
    patience: int = 18
    plot_examples: int = 14
    device: str = "auto"


INFERENCE_TYPES = np.asarray([TYPE_HARD_GR_NEG, TYPE_FAR_NEG, TYPE_ANCHOR, TYPE_ANCHOR_NEAR], dtype=np.int64)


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


def soft_candidate_labels(candidate_tvt: np.ndarray, true_tvt: np.ndarray, valid: np.ndarray, sigma_ft: float) -> np.ndarray:
    dist = candidate_tvt.astype(np.float32) - true_tvt.astype(np.float32)[:, None]
    y = np.exp(-0.5 * (dist / max(float(sigma_ft), 1e-6)) ** 2).astype(np.float32)
    y = np.where(valid.astype(bool), y, 0.0)
    empty = np.sum(y, axis=1) <= 1e-8
    if np.any(empty):
        nearest = np.argmin(np.where(valid, np.abs(dist), np.inf), axis=1)
        y[empty, :] = 0.0
        y[np.where(empty)[0], nearest[empty]] = 1.0
    y /= np.maximum(np.sum(y, axis=1, keepdims=True), 1e-8)
    return y.astype(np.float32)


def prepare_arrays(dataset_dir: Path, train_mask: np.ndarray, cfg: CFG) -> dict[str, np.ndarray]:
    data = load_dataset(dataset_dir)
    data["query_gr"] = robust_row_standardize(data["query_gr"])
    flat_c = data["candidate_gr"].reshape(-1, data["candidate_gr"].shape[-1])
    data["candidate_gr"] = robust_row_standardize(flat_c).reshape(data["candidate_gr"].shape)
    scalar = candidate_scalar_features(data)
    data["candidate_scalar"], scalar_mean, scalar_std = normalize_train(scalar[train_mask], scalar)
    data["trajectory"], traj_mean, traj_std = normalize_train(data["trajectory"][train_mask], data["trajectory"])
    valid = np.isin(data["candidate_type"].astype(np.int64), INFERENCE_TYPES)
    empty = ~np.any(valid, axis=1)
    if np.any(empty):
        valid[empty, :] = True
    data["valid_candidate"] = valid.astype(bool)
    data["belief_labels"] = soft_candidate_labels(
        data["candidate_tvt"].astype(np.float32),
        data["true_tvt"].astype(np.float32),
        data["valid_candidate"],
        cfg.label_sigma_ft,
    )
    data["_scalar_mean"] = scalar_mean
    data["_scalar_std"] = scalar_std
    data["_trajectory_mean"] = traj_mean
    data["_trajectory_std"] = traj_std
    return data


class WellBeliefDataset(Dataset):
    def __init__(self, data: dict[str, np.ndarray], row_mask: np.ndarray):
        df = pd.DataFrame(
            {
                "idx": np.flatnonzero(row_mask).astype(np.int64),
                "well_id": data["well_id"][row_mask].astype(str),
                "md": data["md"][row_mask].astype(np.float32),
            }
        )
        self.items: list[dict[str, np.ndarray | str]] = []
        for well_id, g in df.sort_values(["well_id", "md"]).groupby("well_id"):
            idx = g["idx"].to_numpy(np.int64)
            if len(idx) < 4:
                continue
            self.items.append(
                {
                    "well_id": str(well_id),
                    "idx": idx,
                    "query_gr": data["query_gr"][idx].astype(np.float32),
                    "candidate_gr": data["candidate_gr"][idx].astype(np.float32),
                    "trajectory": data["trajectory"][idx].astype(np.float32),
                    "candidate_scalar": data["candidate_scalar"][idx].astype(np.float32),
                    "candidate_tvt": data["candidate_tvt"][idx].astype(np.float32),
                    "labels": data["belief_labels"][idx].astype(np.float32),
                    "valid_candidate": data["valid_candidate"][idx].astype(bool),
                    "true_tvt": data["true_tvt"][idx].astype(np.float32),
                    "anchor_tvt": data["anchor_tvt"][idx].astype(np.float32),
                    "md": data["md"][idx].astype(np.float32),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray | str]:
        return self.items[idx]


def collate_wells(batch: list[dict[str, np.ndarray | str]]) -> dict[str, torch.Tensor | list[str]]:
    bsz = len(batch)
    max_len = max(int(item["query_gr"].shape[0]) for item in batch)  # type: ignore[index]
    k = int(batch[0]["candidate_tvt"].shape[1])  # type: ignore[index]
    q_width = int(batch[0]["query_gr"].shape[-1])  # type: ignore[index]
    c_width = int(batch[0]["candidate_gr"].shape[-1])  # type: ignore[index]
    traj_dim = int(batch[0]["trajectory"].shape[-1])  # type: ignore[index]
    scalar_dim = int(batch[0]["candidate_scalar"].shape[-1])  # type: ignore[index]
    out = {
        "query_gr": torch.zeros(bsz, max_len, q_width, dtype=torch.float32),
        "candidate_gr": torch.zeros(bsz, max_len, k, c_width, dtype=torch.float32),
        "trajectory": torch.zeros(bsz, max_len, traj_dim, dtype=torch.float32),
        "candidate_scalar": torch.zeros(bsz, max_len, k, scalar_dim, dtype=torch.float32),
        "candidate_tvt": torch.zeros(bsz, max_len, k, dtype=torch.float32),
        "labels": torch.zeros(bsz, max_len, k, dtype=torch.float32),
        "valid_candidate": torch.zeros(bsz, max_len, k, dtype=torch.bool),
        "true_tvt": torch.zeros(bsz, max_len, dtype=torch.float32),
        "anchor_tvt": torch.zeros(bsz, max_len, dtype=torch.float32),
        "md": torch.zeros(bsz, max_len, dtype=torch.float32),
        "mask": torch.zeros(bsz, max_len, dtype=torch.bool),
    }
    well_ids: list[str] = []
    dataset_index = torch.full((bsz, max_len), -1, dtype=torch.long)
    for b, item in enumerate(batch):
        n = int(item["query_gr"].shape[0])  # type: ignore[index]
        for key in ["query_gr", "candidate_gr", "trajectory", "candidate_scalar", "candidate_tvt", "labels", "true_tvt", "anchor_tvt", "md"]:
            out[key][b, :n] = torch.from_numpy(item[key])  # type: ignore[arg-type,index]
        out["valid_candidate"][b, :n] = torch.from_numpy(item["valid_candidate"])  # type: ignore[arg-type,index]
        out["mask"][b, :n] = True
        dataset_index[b, :n] = torch.from_numpy(item["idx"].astype(np.int64))  # type: ignore[union-attr,index]
        well_ids.append(str(item["well_id"]))
    out["dataset_index"] = dataset_index
    out["well_id"] = well_ids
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
        self.proj = nn.Sequential(nn.Linear(hidden * 2, emb_dim), nn.LayerNorm(emb_dim), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x.unsqueeze(1))
        return self.proj(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1))


class ContextBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size // 2) * dilation
        groups = 8 if channels % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TVTBeliefSequenceModel(nn.Module):
    def __init__(
        self,
        trajectory_dim: int,
        scalar_dim: int,
        hidden: int,
        emb_dim: int,
        context_layers: int,
        kernel_size: int,
        dropout: float,
    ):
        super().__init__()
        self.query_encoder = WindowEncoder(hidden, emb_dim, dropout)
        self.candidate_encoder = WindowEncoder(hidden, emb_dim, dropout)
        pair_dim = emb_dim * 4 + trajectory_dim + scalar_dim
        self.candidate_proj = nn.Sequential(
            nn.Linear(pair_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.local_head = nn.Linear(emb_dim, 1)
        self.context_in = nn.Conv1d(emb_dim * 2, hidden, kernel_size=1)
        self.context_blocks = nn.ModuleList(
            [ContextBlock(hidden, kernel_size, dilation=2 ** (i % 5), dropout=dropout) for i in range(context_layers)]
        )
        self.context_proj = nn.Sequential(nn.Conv1d(hidden, emb_dim, kernel_size=1), nn.GELU())
        self.refine_head = nn.Sequential(
            nn.Linear(emb_dim * 3 + 1, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )
        self.regime_head = nn.Sequential(
            nn.Conv1d(emb_dim, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, 1, kernel_size=1),
        )

    def forward(self, batch: dict[str, torch.Tensor], temperature: float = 1.5) -> dict[str, torch.Tensor]:
        query = batch["query_gr"]
        cand = batch["candidate_gr"]
        traj = batch["trajectory"]
        scalar = batch["candidate_scalar"]
        valid = batch["valid_candidate"]
        bsz, length, k, width = cand.shape
        q_emb = self.query_encoder(query.reshape(bsz * length, query.shape[-1])).reshape(bsz, length, -1)
        c_emb = self.candidate_encoder(cand.reshape(bsz * length * k, width)).reshape(bsz, length, k, -1)
        q_exp = q_emb[:, :, None, :].expand_as(c_emb)
        traj_exp = traj[:, :, None, :].expand(bsz, length, k, traj.shape[-1])
        feat = torch.cat([q_exp, c_emb, torch.abs(q_exp - c_emb), q_exp * c_emb, traj_exp, scalar], dim=-1)
        cand_state = self.candidate_proj(feat)
        local_logits = self.local_head(cand_state).squeeze(-1).masked_fill(~valid, -1.0e4)
        local_prob = torch.softmax(local_logits / max(float(temperature), 1e-6), dim=-1)
        local_point = torch.sum(local_prob[..., None] * cand_state, dim=2)
        context_input = torch.cat([q_emb, local_point], dim=-1).transpose(1, 2)
        h = self.context_in(context_input)
        for block in self.context_blocks:
            h = block(h)
        context = self.context_proj(h).transpose(1, 2)
        ctx = context[:, :, None, :].expand_as(cand_state)
        refine_feat = torch.cat([cand_state, ctx, torch.abs(cand_state - ctx), local_logits[..., None]], dim=-1)
        refined_logits = (local_logits + self.refine_head(refine_feat).squeeze(-1)).masked_fill(~valid, -1.0e4)
        prob = torch.softmax(refined_logits / max(float(temperature), 1e-6), dim=-1)
        pred_tvt = torch.sum(prob * batch["candidate_tvt"], dim=-1)
        regime_logit = self.regime_head(context.transpose(1, 2)).squeeze(1)
        return {
            "local_logits": local_logits,
            "logits": refined_logits,
            "prob": prob,
            "pred_tvt": pred_tvt,
            "regime_logit": regime_logit,
        }


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if not bool(mask.any()):
        return x.new_tensor(0.0)
    return x[mask].mean()


def loss_fn(out: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], cfg: CFG) -> torch.Tensor:
    mask = batch["mask"]
    pred = out["pred_tvt"]
    true = batch["true_tvt"]
    diff = pred - true
    loss = cfg.tvt_weight * F.huber_loss(diff[mask], torch.zeros_like(diff[mask]), delta=cfg.huber_delta_ft, reduction="mean")
    if cfg.ce_weight > 0:
        logp = F.log_softmax(out["logits"], dim=-1)
        ce = -(batch["labels"] * logp).sum(dim=-1)
        loss = loss + cfg.ce_weight * masked_mean(ce, mask)
    pair_mask = mask[:, 1:] & mask[:, :-1]
    if bool(pair_mask.any()):
        dt = torch.clamp(batch["md"][:, 1:] - batch["md"][:, :-1], min=1.0)
        pv = (pred[:, 1:] - pred[:, :-1]) / dt * 100.0
        tv = (true[:, 1:] - true[:, :-1]) / dt * 100.0
        if cfg.velocity_weight > 0:
            loss = loss + cfg.velocity_weight * F.huber_loss((pv - tv)[pair_mask], torch.zeros_like((pv - tv)[pair_mask]), delta=1.0)
        curv_mask = pair_mask[:, 1:] & pair_mask[:, :-1]
        if bool(curv_mask.any()):
            pc = pv[:, 1:] - pv[:, :-1]
            tc = tv[:, 1:] - tv[:, :-1]
            if cfg.curvature_weight > 0:
                loss = loss + cfg.curvature_weight * F.huber_loss((pc - tc)[curv_mask], torch.zeros_like((pc - tc)[curv_mask]), delta=1.0)
            if cfg.smooth_curvature_weight > 0:
                loss = loss + cfg.smooth_curvature_weight * F.huber_loss(pc[curv_mask], torch.zeros_like(pc[curv_mask]), delta=1.0)
    if cfg.anchor_safe_weight > 0:
        # Hinge only activates when the model is worse than anchor on a sample.
        anchor_err = torch.abs(batch["anchor_tvt"] - true)
        model_err = torch.abs(diff)
        hinge = torch.relu(model_err - anchor_err)
        loss = loss + cfg.anchor_safe_weight * masked_mean(hinge, mask)
    if cfg.entropy_weight != 0:
        entropy = -(out["prob"] * torch.log(torch.clamp(out["prob"], min=1e-9))).sum(dim=-1)
        loss = loss + cfg.entropy_weight * masked_mean(entropy, mask)
    return loss


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, cfg: CFG) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    rows = []
    losses = []
    for batch in loader:
        tensor_batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        out = model(tensor_batch, temperature=cfg.expected_temperature)
        losses.append(float(loss_fn(out, tensor_batch, cfg).detach().cpu()))
        pred_idx = torch.argmax(out["logits"], dim=-1)
        argmax_tvt = tensor_batch["candidate_tvt"].gather(2, pred_idx[..., None]).squeeze(-1)
        local_idx = torch.argmax(out["local_logits"], dim=-1)
        local_tvt = tensor_batch["candidate_tvt"].gather(2, local_idx[..., None]).squeeze(-1)
        for b, well_id in enumerate(batch["well_id"]):  # type: ignore[index]
            m = tensor_batch["mask"][b].detach().cpu().numpy().astype(bool)
            rows.append(
                pd.DataFrame(
                    {
                        "well_id": str(well_id),
                        "dataset_index": tensor_batch["dataset_index"][b, m].detach().cpu().numpy(),
                        "md": tensor_batch["md"][b, m].detach().cpu().numpy(),
                        "true_tvt": tensor_batch["true_tvt"][b, m].detach().cpu().numpy(),
                        "anchor_tvt": tensor_batch["anchor_tvt"][b, m].detach().cpu().numpy(),
                        "pred_tvt": out["pred_tvt"][b, m].detach().cpu().numpy(),
                        "argmax_tvt": argmax_tvt[b, m].detach().cpu().numpy(),
                        "local_argmax_tvt": local_tvt[b, m].detach().cpu().numpy(),
                    }
                )
            )
    df = pd.concat(rows, ignore_index=True)
    metrics = {"loss": float(np.mean(losses))}
    for name, col in [("belief", "pred_tvt"), ("argmax", "argmax_tvt"), ("local_argmax", "local_argmax_tvt"), ("anchor", "anchor_tvt")]:
        err = np.abs(df[col].to_numpy(np.float32) - df["true_tvt"].to_numpy(np.float32))
        df[f"{name}_error_ft"] = err
        metrics[f"{name}_rmse"] = float(np.sqrt(np.mean(err * err)))
        metrics[f"{name}_mae"] = float(np.mean(err))
        metrics[f"{name}_median_abs"] = float(np.median(err))
        metrics[f"{name}_hit5"] = float(np.mean(err <= 5.0))
        metrics[f"{name}_hit10"] = float(np.mean(err <= 10.0))
        metrics[f"{name}_hit20"] = float(np.mean(err <= 20.0))
    return metrics, df


def plot_history(history: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["epoch"], history["train_loss"], label="train")
    ax[0].plot(history["epoch"], history["val_loss"], label="val")
    ax[0].legend()
    ax[0].set_title("Loss")
    ax[0].grid(alpha=0.2)
    for key in ["val_belief_rmse", "val_argmax_rmse", "val_local_argmax_rmse", "val_anchor_rmse"]:
        if key in history:
            ax[1].plot(history["epoch"], history[key], label=key.replace("val_", "").replace("_rmse", ""))
    ax[1].legend()
    ax[1].set_title("Validation RMSE")
    ax[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def plot_examples(pred_df: pd.DataFrame, out_dir: Path, n_examples: int) -> None:
    ex_dir = out_dir / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    well = (
        pred_df.groupby("well_id")
        .agg(
            belief_rmse=("belief_error_ft", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            anchor_rmse=("anchor_error_ft", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            n=("md", "size"),
        )
        .reset_index()
    )
    well["gain_vs_anchor"] = well["anchor_rmse"] - well["belief_rmse"]
    selected = pd.concat(
        [well.nlargest(max(1, n_examples // 2), "gain_vs_anchor"), well.nlargest(max(1, n_examples // 2), "belief_rmse")],
        ignore_index=True,
    ).drop_duplicates("well_id")
    selected.to_csv(ex_dir / "selected_examples.csv", index=False)
    for _, row in selected.iterrows():
        g = pred_df[pred_df["well_id"].astype(str) == str(row["well_id"])].sort_values("md")
        fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        ax[0].plot(g["md"], g["true_tvt"], color="black", lw=2, label="true")
        ax[0].plot(g["md"], g["anchor_tvt"], color="#1f77b4", ls="--", label="anchor")
        ax[0].plot(g["md"], g["pred_tvt"], color="#d62728", label="belief expected")
        ax[0].plot(g["md"], g["argmax_tvt"], color="#ff7f0e", alpha=0.7, label="belief argmax")
        ax[0].legend(ncol=4, fontsize=8)
        ax[0].grid(alpha=0.2)
        ax[0].set_ylabel("TVT")
        ax[1].plot(g["md"], g["belief_error_ft"], color="#d62728", label="belief error")
        ax[1].plot(g["md"], g["argmax_error_ft"], color="#ff7f0e", alpha=0.7, label="argmax error")
        ax[1].plot(g["md"], g["anchor_error_ft"], color="#1f77b4", ls="--", label="anchor error")
        ax[1].legend(ncol=3, fontsize=8)
        ax[1].grid(alpha=0.2)
        ax[1].set_xlabel("MD")
        ax[1].set_ylabel("|error| ft")
        fig.suptitle(f"{row['well_id']} belief={row['belief_rmse']:.2f} anchor={row['anchor_rmse']:.2f} gain={row['gain_vs_anchor']:.2f}")
        fig.tight_layout()
        fig.savefig(ex_dir / f"{row['well_id']}.png", dpi=150)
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
    data = prepare_arrays(Path(cfg.dataset_dir), train_mask, cfg)
    train_ds = WellBeliefDataset(data, train_mask)
    val_ds = WellBeliefDataset(data, val_mask)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, collate_fn=collate_wells)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, collate_fn=collate_wells)
    sample = train_ds[0]
    model = TVTBeliefSequenceModel(
        trajectory_dim=int(sample["trajectory"].shape[-1]),  # type: ignore[index]
        scalar_dim=int(sample["candidate_scalar"].shape[-1]),  # type: ignore[index]
        hidden=cfg.hidden,
        emb_dim=cfg.emb_dim,
        context_layers=cfg.context_layers,
        kernel_size=cfg.kernel_size,
        dropout=cfg.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    print(
        json.dumps(
            {
                "device": str(device),
                "train_wells": len(train_ds),
                "val_wells": len(val_ds),
                "params": int(sum(p.numel() for p in model.parameters())),
                "rows": int(len(data["true_tvt"])),
            }
        ),
        flush=True,
    )

    history = []
    best_rmse = float("inf")
    best_epoch = -1
    best_state = None
    best_metrics = {}
    stale = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            tensor_batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            out = model(tensor_batch, temperature=cfg.expected_temperature)
            loss = loss_fn(out, tensor_batch, cfg)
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
        if val_metrics["belief_rmse"] < best_rmse:
            best_rmse = float(val_metrics["belief_rmse"])
            best_epoch = epoch
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if cfg.patience > 0 and stale >= cfg.patience:
            print(f"[belief-sequence] early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "training_history.csv", index=False)
    plot_history(history_df, out_dir)
    final_metrics, pred_df = evaluate(model, val_loader, device, cfg)
    pred_df.to_csv(out_dir / "val_predictions.csv", index=False)
    plot_examples(pred_df, out_dir, cfg.plot_examples)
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
            "inference_types": INFERENCE_TYPES,
        },
        out_dir / "best_belief_sequence_model.pt",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
