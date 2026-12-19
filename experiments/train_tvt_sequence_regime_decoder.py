#!/usr/bin/env python3
"""Train a sequence decoder on top of local TVT candidate matcher emissions.

The candidate matcher solves a local ranking problem.  Its v2 behavior shows
that the useful signal is distributional: it identifies a plausible TVT zone,
but argmax is unstable around anchor/near candidates.  This script freezes the
local matcher, converts every query into distributional features, then trains a
temporal convolutional decoder to predict the residual trajectory:

    residual_i = true_tvt_i - anchor_tvt_i

The loss explicitly supervises position, velocity, and turning/curvature
regions so regime changes and oscillations are not treated as independent local
classification noise.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analyze_tvt_candidate_matcher_errors import load_model, score_indices, standardize_with, weighted_median  # noqa: E402
from train_tvt_candidate_matcher import (  # noqa: E402
    candidate_scalar_features,
    load_dataset,
    robust_row_standardize,
    split_by_well,
)


@dataclass
class CFG:
    dataset_dir: str = "outputs/tvt_matching_candidate_dataset_v2_fine_anchor_priority"
    matcher_run_dir: str = "outputs/tvt_candidate_matcher_v2_no_raw_hard"
    out_dir: str = "outputs/tvt_sequence_regime_decoder_v1"
    epochs: int = 120
    batch_size: int = 16
    hidden: int = 128
    layers: int = 7
    kernel_size: int = 5
    dropout: float = 0.10
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-4
    val_frac: float = 0.20
    seed: int = 1337
    num_workers: int = 0
    score_batch_size: int = 4096
    expected_temperature: float = 2.0
    target_scale_ft: float = 50.0
    huber_delta_ft: float = 5.0
    position_weight: float = 1.0
    velocity_weight: float = 0.75
    curvature_weight: float = 0.20
    turn_position_weight: float = 1.0
    smooth_curvature_weight: float = 0.02
    correction_l2_weight: float = 0.05
    grad_clip: float = 5.0
    patience: int = 24
    plot_examples: int = 16
    device: str = "auto"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def robust_feature_normalize(train: np.ndarray, all_x: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    med = np.nanmedian(train, axis=0).astype(np.float32)
    mad = np.nanmedian(np.abs(train - med), axis=0).astype(np.float32)
    scale = (1.4826 * mad).astype(np.float32)
    med[~np.isfinite(med)] = 0.0
    scale[~np.isfinite(scale) | (scale < eps)] = 1.0
    out = (all_x - med) / scale
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), med, scale


def query_gr_stats(raw_query_gr: np.ndarray) -> np.ndarray:
    x = np.asarray(raw_query_gr, dtype=np.float32)
    width = x.shape[-1]
    t = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    t = t[None, :]
    mean = np.nanmean(x, axis=1)
    std = np.nanstd(x, axis=1)
    p95 = np.nanpercentile(x, 95, axis=1)
    p05 = np.nanpercentile(x, 5, axis=1)
    p75 = np.nanpercentile(x, 75, axis=1)
    p25 = np.nanpercentile(x, 25, axis=1)
    centered = x - mean[:, None]
    denom = np.sum(t * t, axis=1)[0]
    slope = np.nansum(centered * t, axis=1) / max(float(denom), 1e-6)
    roughness = np.nanmean(np.abs(np.diff(x, axis=1)), axis=1)
    max_abs_jump = np.nanmax(np.abs(np.diff(x, axis=1)), axis=1)
    stats = np.stack(
        [
            mean,
            std,
            p95 - p05,
            p75 - p25,
            slope,
            roughness,
            max_abs_jump,
        ],
        axis=1,
    )
    return np.nan_to_num(stats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def softmax_np(x: np.ndarray, temperature: float) -> np.ndarray:
    z = x.astype(np.float64) / max(float(temperature), 1e-6)
    z = z - np.max(z, axis=1, keepdims=True)
    p = np.exp(z)
    p = p / np.maximum(np.sum(p, axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32)


def weighted_median_rows(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    out = np.empty(values.shape[0], dtype=np.float32)
    for i in range(values.shape[0]):
        out[i] = weighted_median(values[i], weights[i])
    return out


def prepare_matcher_arrays(dataset_dir: Path, ckpt: dict) -> tuple[dict[str, np.ndarray], np.ndarray]:
    data = load_dataset(dataset_dir)
    raw_query = data["query_gr"].astype(np.float32).copy()
    data["query_gr"] = robust_row_standardize(data["query_gr"])
    flat_c = data["candidate_gr"].reshape(-1, data["candidate_gr"].shape[-1])
    data["candidate_gr"] = robust_row_standardize(flat_c).reshape(data["candidate_gr"].shape)
    scalar = candidate_scalar_features(data)
    data["trajectory"] = standardize_with(
        np.asarray(ckpt["trajectory_mean"], dtype=np.float32),
        np.asarray(ckpt["trajectory_std"], dtype=np.float32),
        data["trajectory"].astype(np.float32),
    )
    data["candidate_scalar"] = standardize_with(
        np.asarray(ckpt["scalar_mean"], dtype=np.float32),
        np.asarray(ckpt["scalar_std"], dtype=np.float32),
        scalar,
    )
    return data, raw_query


def build_feature_table(
    data: dict[str, np.ndarray],
    raw_query_gr: np.ndarray,
    scores: np.ndarray,
    temperature: float,
) -> pd.DataFrame:
    cand = data["candidate_tvt"].astype(np.float32)
    true = data["true_tvt"].astype(np.float32)
    anchor = data["anchor_tvt"].astype(np.float32)
    md = data["md"].astype(np.float32)
    prob = softmax_np(scores, temperature)
    pred_idx = np.argmax(scores, axis=1)
    score_sorted = np.sort(scores, axis=1)[:, ::-1]
    top_margin = score_sorted[:, 0] - score_sorted[:, 1]
    top_prob = prob[np.arange(len(prob)), pred_idx]
    pred_tvt = cand[np.arange(len(cand)), pred_idx]
    expected_tvt = np.sum(prob * cand, axis=1)
    expected_std = np.sqrt(np.maximum(np.sum(prob * (cand - expected_tvt[:, None]) ** 2, axis=1), 0.0))
    median_tvt = weighted_median_rows(cand, prob)
    qstats = query_gr_stats(raw_query_gr)
    trajectory = data["trajectory"].astype(np.float32)
    features = np.concatenate(
        [
            ((expected_tvt - anchor) / 50.0)[:, None],
            ((median_tvt - anchor) / 50.0)[:, None],
            ((pred_tvt - anchor) / 50.0)[:, None],
            (expected_std / 50.0)[:, None],
            top_prob[:, None],
            top_margin[:, None],
            qstats,
            trajectory,
        ],
        axis=1,
    ).astype(np.float32)
    df = pd.DataFrame(
        {
            "dataset_index": np.arange(len(true), dtype=np.int64),
            "well_id": data["well_id"].astype(str),
            "md": md,
            "true_tvt": true,
            "anchor_tvt": anchor,
            "target_residual_ft": true - anchor,
            "pred_tvt": pred_tvt,
            "expected_tvt": expected_tvt.astype(np.float32),
            "weighted_median_tvt": median_tvt.astype(np.float32),
            "expected_std_ft": expected_std.astype(np.float32),
            "argmax_error_ft": np.abs(pred_tvt - true),
            "expected_error_ft": np.abs(expected_tvt - true),
            "weighted_median_error_ft": np.abs(median_tvt - true),
        }
    )
    for j in range(features.shape[1]):
        df[f"f{j:03d}"] = features[:, j]
    return df


class WellSequenceDataset(Dataset):
    def __init__(self, table: pd.DataFrame, well_ids: np.ndarray, feature_cols: list[str], target_scale_ft: float):
        self.items = []
        for well_id in well_ids:
            g = table[table["well_id"].astype(str) == str(well_id)].sort_values("md")
            if len(g) < 4:
                continue
            self.items.append(
                {
                    "well_id": str(well_id),
                    "x": g[feature_cols].to_numpy(np.float32),
                    "target": (g["target_residual_ft"].to_numpy(np.float32) / target_scale_ft),
                    "md": g["md"].to_numpy(np.float32),
                    "anchor_tvt": g["anchor_tvt"].to_numpy(np.float32),
                    "true_tvt": g["true_tvt"].to_numpy(np.float32),
                    "expected_tvt": g["expected_tvt"].to_numpy(np.float32),
                    "weighted_median_tvt": g["weighted_median_tvt"].to_numpy(np.float32),
                    "pred_tvt": g["pred_tvt"].to_numpy(np.float32),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray | str]:
        return self.items[idx]


def collate_sequences(batch: list[dict[str, np.ndarray | str]]) -> dict[str, torch.Tensor | list[str]]:
    bsz = len(batch)
    max_len = max(int(item["x"].shape[0]) for item in batch)  # type: ignore[index]
    feat_dim = int(batch[0]["x"].shape[1])  # type: ignore[index]
    x = torch.zeros(bsz, max_len, feat_dim, dtype=torch.float32)
    target = torch.zeros(bsz, max_len, dtype=torch.float32)
    md = torch.zeros(bsz, max_len, dtype=torch.float32)
    mask = torch.zeros(bsz, max_len, dtype=torch.bool)
    anchor_tvt = torch.zeros(bsz, max_len, dtype=torch.float32)
    true_tvt = torch.zeros(bsz, max_len, dtype=torch.float32)
    expected_tvt = torch.zeros(bsz, max_len, dtype=torch.float32)
    median_tvt = torch.zeros(bsz, max_len, dtype=torch.float32)
    pred_tvt = torch.zeros(bsz, max_len, dtype=torch.float32)
    well_ids = []
    for i, item in enumerate(batch):
        n = int(item["x"].shape[0])  # type: ignore[index]
        x[i, :n] = torch.from_numpy(item["x"])  # type: ignore[arg-type]
        target[i, :n] = torch.from_numpy(item["target"])  # type: ignore[arg-type]
        md[i, :n] = torch.from_numpy(item["md"])  # type: ignore[arg-type]
        anchor_tvt[i, :n] = torch.from_numpy(item["anchor_tvt"])  # type: ignore[arg-type]
        true_tvt[i, :n] = torch.from_numpy(item["true_tvt"])  # type: ignore[arg-type]
        expected_tvt[i, :n] = torch.from_numpy(item["expected_tvt"])  # type: ignore[arg-type]
        median_tvt[i, :n] = torch.from_numpy(item["weighted_median_tvt"])  # type: ignore[arg-type]
        pred_tvt[i, :n] = torch.from_numpy(item["pred_tvt"])  # type: ignore[arg-type]
        mask[i, :n] = True
        well_ids.append(str(item["well_id"]))
    return {
        "x": x,
        "target": target,
        "md": md,
        "mask": mask,
        "anchor_tvt": anchor_tvt,
        "true_tvt": true_tvt,
        "expected_tvt": expected_tvt,
        "weighted_median_tvt": median_tvt,
        "pred_tvt": pred_tvt,
        "well_id": well_ids,
    }


class ConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        pad = (kernel_size // 2) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation),
            nn.GroupNorm(8 if channels % 8 == 0 else 1, channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class SequenceRegimeDecoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, layers: int, kernel_size: int, dropout: float):
        super().__init__()
        self.in_proj = nn.Conv1d(in_dim, hidden, kernel_size=1)
        self.blocks = nn.ModuleList(
            [ConvBlock(hidden, kernel_size, dilation=2 ** (i % 5), dropout=dropout) for i in range(layers)]
        )
        self.out = nn.Sequential(
            nn.GroupNorm(8 if hidden % 8 == 0 else 1, hidden),
            nn.GELU(),
            nn.Conv1d(hidden, 1, kernel_size=1),
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, F]
        h = self.in_proj(x.transpose(1, 2))
        for block in self.blocks:
            h = block(h)
        return self.out(h).squeeze(1)


def apply_expected_base(x: torch.Tensor, correction: torch.Tensor) -> torch.Tensor:
    # f000 is (expected_tvt - anchor_tvt) / target_scale_ft by construction.
    return x[:, :, 0] + correction


def masked_huber(x: torch.Tensor, mask: torch.Tensor, delta: float) -> torch.Tensor:
    if not bool(mask.any()):
        return x.new_tensor(0.0)
    return F.huber_loss(x[mask], torch.zeros_like(x[mask]), delta=delta, reduction="mean")


def sequence_loss(pred: torch.Tensor, batch: dict[str, torch.Tensor], cfg: CFG) -> torch.Tensor:
    target = batch["target"]
    mask = batch["mask"]
    diff = pred - target
    loss = cfg.position_weight * masked_huber(diff, mask, cfg.huber_delta_ft / cfg.target_scale_ft)

    pair_mask = mask[:, 1:] & mask[:, :-1]
    dt = torch.clamp(batch["md"][:, 1:] - batch["md"][:, :-1], min=1.0)
    pred_v = (pred[:, 1:] - pred[:, :-1]) / dt * cfg.target_scale_ft * 100.0
    true_v = (target[:, 1:] - target[:, :-1]) / dt * cfg.target_scale_ft * 100.0
    if cfg.velocity_weight > 0:
        loss = loss + cfg.velocity_weight * masked_huber(pred_v - true_v, pair_mask, 1.0)

    curv_mask = pair_mask[:, 1:] & pair_mask[:, :-1]
    pred_c = pred_v[:, 1:] - pred_v[:, :-1]
    true_c = true_v[:, 1:] - true_v[:, :-1]
    if cfg.curvature_weight > 0:
        loss = loss + cfg.curvature_weight * masked_huber(pred_c - true_c, curv_mask, 1.0)
    if cfg.smooth_curvature_weight > 0:
        loss = loss + cfg.smooth_curvature_weight * masked_huber(pred_c, curv_mask, 1.0)
    if cfg.turn_position_weight > 0:
        sign_change = (torch.sign(true_v[:, 1:]) != torch.sign(true_v[:, :-1])) & curv_mask
        strong_curv = torch.abs(true_c) > 0.75
        turn_inner = sign_change | (strong_curv & curv_mask)
        turn_mask = torch.zeros_like(mask)
        turn_mask[:, 1:-1] = turn_inner
        loss = loss + cfg.turn_position_weight * masked_huber(diff, turn_mask, cfg.huber_delta_ft / cfg.target_scale_ft)
    return loss


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, cfg: CFG) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    rows = []
    for batch in loader:
        tensor_batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
        correction = model(tensor_batch["x"])
        pred_resid = apply_expected_base(tensor_batch["x"], correction) * cfg.target_scale_ft
        mask = tensor_batch["mask"]
        pred_tvt = tensor_batch["anchor_tvt"] + pred_resid
        true_tvt = tensor_batch["true_tvt"]
        for i, well_id in enumerate(batch["well_id"]):  # type: ignore[index]
            m = mask[i].detach().cpu().numpy().astype(bool)
            rows.append(
                pd.DataFrame(
                    {
                        "well_id": well_id,
                        "md": tensor_batch["md"][i, m].detach().cpu().numpy(),
                        "true_tvt": true_tvt[i, m].detach().cpu().numpy(),
                        "pred_tvt": pred_tvt[i, m].detach().cpu().numpy(),
                        "expected_tvt": tensor_batch["expected_tvt"][i, m].detach().cpu().numpy(),
                        "weighted_median_tvt": tensor_batch["weighted_median_tvt"][i, m].detach().cpu().numpy(),
                        "argmax_tvt": tensor_batch["pred_tvt"][i, m].detach().cpu().numpy(),
                        "anchor_tvt": tensor_batch["anchor_tvt"][i, m].detach().cpu().numpy(),
                    }
                )
            )
    df = pd.concat(rows, ignore_index=True)
    for name, col in [
        ("seq", "pred_tvt"),
        ("expected", "expected_tvt"),
        ("weighted_median", "weighted_median_tvt"),
        ("argmax", "argmax_tvt"),
        ("anchor", "anchor_tvt"),
    ]:
        df[f"{name}_error_ft"] = np.abs(df[col] - df["true_tvt"])
    metrics = {}
    for name in ["seq", "expected", "weighted_median", "argmax", "anchor"]:
        err = df[f"{name}_error_ft"].to_numpy(np.float32)
        metrics[f"{name}_rmse"] = float(np.sqrt(np.mean(err * err)))
        metrics[f"{name}_mae"] = float(np.mean(err))
        metrics[f"{name}_median_abs"] = float(np.median(err))
        metrics[f"{name}_hit5"] = float(np.mean(err <= 5.0))
        metrics[f"{name}_hit10"] = float(np.mean(err <= 10.0))
        metrics[f"{name}_hit20"] = float(np.mean(err <= 20.0))
    return metrics, df


def plot_training(history: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(history["epoch"], history["train_loss"], label="train")
    ax[0].plot(history["epoch"], history["val_seq_rmse"], label="seq")
    ax[0].set_title("Training")
    ax[0].legend()
    ax[0].grid(alpha=0.2)
    for key in ["val_seq_rmse", "val_expected_rmse", "val_weighted_median_rmse", "val_argmax_rmse", "val_anchor_rmse"]:
        if key in history:
            ax[1].plot(history["epoch"], history[key], label=key.replace("val_", "").replace("_rmse", ""))
    ax[1].set_title("Validation RMSE")
    ax[1].legend()
    ax[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curves.png", dpi=160)
    plt.close(fig)


def plot_examples(pred_df: pd.DataFrame, out_dir: Path, n_examples: int) -> None:
    ex_dir = out_dir / "examples"
    ex_dir.mkdir(parents=True, exist_ok=True)
    well_rmse = (
        pred_df.groupby("well_id")
        .agg(
            seq_rmse=("seq_error_ft", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            expected_rmse=("expected_error_ft", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            n=("md", "size"),
        )
        .reset_index()
    )
    well_rmse["gain_vs_expected"] = well_rmse["expected_rmse"] - well_rmse["seq_rmse"]
    selected = pd.concat(
        [
            well_rmse.nlargest(max(1, n_examples // 2), "gain_vs_expected"),
            well_rmse.nlargest(max(1, n_examples // 2), "seq_rmse"),
        ],
        ignore_index=True,
    ).drop_duplicates("well_id")
    selected.to_csv(ex_dir / "selected_examples.csv", index=False)
    for _, row in selected.iterrows():
        well_id = str(row["well_id"])
        g = pred_df[pred_df["well_id"].astype(str) == well_id].sort_values("md")
        fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        ax[0].plot(g["md"], g["true_tvt"], color="black", lw=2, label="true")
        ax[0].plot(g["md"], g["anchor_tvt"], color="#1f77b4", ls="--", label="anchor")
        ax[0].plot(g["md"], g["expected_tvt"], color="#2ca02c", label="expected")
        ax[0].plot(g["md"], g["pred_tvt"], color="#d62728", label="sequence")
        ax[0].legend(ncol=4, fontsize=8)
        ax[0].grid(alpha=0.2)
        ax[0].set_ylabel("TVT")
        ax[1].plot(g["md"], g["expected_error_ft"], color="#2ca02c", label="expected error")
        ax[1].plot(g["md"], g["seq_error_ft"], color="#d62728", label="sequence error")
        ax[1].plot(g["md"], g["anchor_error_ft"], color="#1f77b4", ls="--", label="anchor error")
        ax[1].legend(ncol=3, fontsize=8)
        ax[1].grid(alpha=0.2)
        ax[1].set_xlabel("MD")
        ax[1].set_ylabel("|error| ft")
        fig.suptitle(
            f"{well_id} seq_rmse={row['seq_rmse']:.2f} expected_rmse={row['expected_rmse']:.2f} "
            f"gain={row['gain_vs_expected']:.2f}"
        )
        fig.tight_layout()
        fig.savefig(ex_dir / f"{well_id}.png", dpi=150)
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

    matcher, ckpt = load_model(Path(cfg.matcher_run_dir), device)
    data, raw_query = prepare_matcher_arrays(Path(cfg.dataset_dir), ckpt)
    indices = np.arange(len(data["true_tvt"]), dtype=np.int64)
    scores = score_indices(matcher, data, indices, device, cfg.score_batch_size)
    table = build_feature_table(data, raw_query, scores, cfg.expected_temperature)

    train_mask, val_mask = split_by_well(table["well_id"].astype(str).to_numpy(), cfg.val_frac, cfg.seed)
    train_wells = np.unique(table.loc[train_mask, "well_id"].astype(str).to_numpy())
    val_wells = np.unique(table.loc[val_mask, "well_id"].astype(str).to_numpy())
    feature_cols = [c for c in table.columns if c.startswith("f")]
    train_row_mask = table["well_id"].astype(str).isin(train_wells).to_numpy()
    # Keep f000 unnormalized: it is the physical base prediction
    # (expected_tvt - anchor_tvt) / target_scale_ft used by apply_expected_base.
    normalized_feature_cols = [c for c in feature_cols if c != "f000"]
    feature_values, feat_med, feat_scale = robust_feature_normalize(
        table.loc[train_row_mask, normalized_feature_cols].to_numpy(np.float32),
        table[normalized_feature_cols].to_numpy(np.float32),
    )
    table.loc[:, normalized_feature_cols] = feature_values
    table.to_csv(out_dir / "sequence_feature_table.csv", index=False)

    train_ds = WellSequenceDataset(table, train_wells, feature_cols, cfg.target_scale_ft)
    val_ds = WellSequenceDataset(table, val_wells, feature_cols, cfg.target_scale_ft)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_sequences,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_sequences,
    )
    model = SequenceRegimeDecoder(
        in_dim=len(feature_cols),
        hidden=cfg.hidden,
        layers=cfg.layers,
        kernel_size=cfg.kernel_size,
        dropout=cfg.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))

    print(
        json.dumps(
            {
                "device": str(device),
                "rows": int(len(table)),
                "train_wells": int(len(train_ds)),
                "val_wells": int(len(val_ds)),
                "features": int(len(feature_cols)),
                "params": int(sum(p.numel() for p in model.parameters())),
            }
        ),
        flush=True,
    )

    initial_metrics, _ = evaluate(model, val_loader, device, cfg)
    best_rmse = float(initial_metrics["seq_rmse"])
    best_epoch = 0
    best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    best_metrics: dict[str, float] = initial_metrics
    history = [{"epoch": 0, "lr": float(cfg.lr), "train_loss": float("nan"), **{f"val_{k}": v for k, v in initial_metrics.items()}}]
    print(json.dumps(history[-1]), flush=True)
    stale = 0
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            tensor_batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}
            correction = model(tensor_batch["x"])
            pred = apply_expected_base(tensor_batch["x"], correction)
            loss = sequence_loss(pred, tensor_batch, cfg)
            if cfg.correction_l2_weight > 0:
                corr_mask = tensor_batch["mask"]
                loss = loss + cfg.correction_l2_weight * torch.mean(correction[corr_mask].pow(2))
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
        if val_metrics["seq_rmse"] < best_rmse:
            best_rmse = float(val_metrics["seq_rmse"])
            best_epoch = epoch
            best_metrics = val_metrics
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if cfg.patience > 0 and stale >= cfg.patience:
            print(f"[sequence-decoder] early_stop epoch={epoch} best_epoch={best_epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "training_history.csv", index=False)
    plot_training(history_df, out_dir)
    final_metrics, pred_df = evaluate(model, val_loader, device, cfg)
    pred_df.to_csv(out_dir / "val_sequence_predictions.csv", index=False)
    plot_examples(pred_df, out_dir, cfg.plot_examples)
    torch.save(
        {
            "model": model.state_dict(),
            "cfg": asdict(cfg),
            "feature_cols": feature_cols,
            "normalized_feature_cols": normalized_feature_cols,
            "feature_median": feat_med,
            "feature_scale": feat_scale,
            "best_epoch": best_epoch,
            "best_val_metrics": best_metrics,
            "final_val_metrics": final_metrics,
        },
        out_dir / "best_sequence_regime_decoder.pt",
    )
    summary = {
        "best_epoch": best_epoch,
        "best_val_rmse": best_rmse,
        "best_val_metrics": best_metrics,
        "final_val_metrics": final_metrics,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
