#!/usr/bin/env python3
"""Train a lightweight ranker over top-K TVT candidates.

This is a controlled probe before wiring a heavier sequential decoder into the
U-Net.  It consumes candidate features exported by
``analyze_topk_candidate_separability.py`` and learns to score the K candidates
for each MD row.  The target is a soft distribution over candidates based on
distance to the true TVT, so near-ties are handled as near-ties.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


LEAK_COLUMNS = {
    "well_id",
    "row",
    "md",
    "candidate_idx",
    "candidate_tvt_ft",
    "candidate_error_ft",
    "abs_error_ft",
    "is_oracle",
    "hit_radius",
    "label",
}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in LEAK_COLUMNS and pd.api.types.is_numeric_dtype(df[c])]


def make_row_groups(df: pd.DataFrame, top_k: int, features: list[str]) -> dict[str, np.ndarray]:
    df = df.copy()
    df["_group"] = df["well_id"].astype(str) + "::" + df["row"].astype(str)
    groups = []
    well_ids = []
    rows = []
    for group_id, g in df.sort_values(["well_id", "row", "rank"]).groupby("_group", sort=False):
        if len(g) < top_k:
            continue
        g = g.head(top_k)
        groups.append(g)
        well_ids.append(str(g["well_id"].iloc[0]))
        rows.append(int(g["row"].iloc[0]))
    if not groups:
        raise ValueError("No complete top-K groups found")
    x = np.stack([g[features].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32) for g in groups])
    abs_err = np.stack([g["abs_error_ft"].to_numpy(np.float32) for g in groups])
    ranks = np.stack([g["rank"].to_numpy(np.int64) for g in groups])
    base_score_col = "log_prob" if "log_prob" in df.columns else "logit"
    base_score = np.stack([g[base_score_col].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32) for g in groups])
    base_score = np.nan_to_num(base_score, nan=-30.0, posinf=30.0, neginf=-30.0)
    return {
        "x": x,
        "abs_error": abs_err,
        "rank": ranks,
        "base_score": base_score,
        "well_id": np.asarray(well_ids, dtype=object),
        "row": np.asarray(rows, dtype=np.int64),
    }


def split_by_well(wells: np.ndarray, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    unique = np.unique(wells.astype(str))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_val = max(1, int(round(len(unique) * val_frac)))
    val_wells = set(unique[:n_val])
    val = np.asarray([str(w) in val_wells for w in wells], dtype=bool)
    train = ~val
    return train, val


def impute_and_scale(train_x: np.ndarray, all_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat_train = train_x.reshape(-1, train_x.shape[-1])
    med = np.nanmedian(flat_train, axis=0).astype(np.float32)
    med[~np.isfinite(med)] = 0.0

    def fill(x: np.ndarray) -> np.ndarray:
        y = x.copy()
        bad = ~np.isfinite(y)
        if bad.any():
            y[bad] = np.take(med, np.flatnonzero(bad)[2::3] if False else np.where(bad)[-1])
        return y

    train_filled = fill(train_x)
    all_filled = fill(all_x)
    flat = train_filled.reshape(-1, train_filled.shape[-1])
    mean = flat.mean(axis=0).astype(np.float32)
    std = flat.std(axis=0).astype(np.float32)
    std[~np.isfinite(std) | (std < 1e-6)] = 1.0
    return ((all_filled - mean) / std).astype(np.float32), mean, std


class CandidateDataset(Dataset):
    def __init__(self, x: np.ndarray, abs_error: np.ndarray, base_score: np.ndarray, tau: float):
        self.x = torch.from_numpy(x.astype(np.float32))
        self.abs_error = torch.from_numpy(abs_error.astype(np.float32))
        self.base_score = torch.from_numpy(base_score.astype(np.float32))
        self.tau = float(tau)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"x": self.x[idx], "abs_error": self.abs_error[idx], "base_score": self.base_score[idx]}


class CandidateRanker(nn.Module):
    def __init__(
        self,
        n_features: int,
        hidden: int = 128,
        depth: int = 3,
        dropout: float = 0.1,
        residual_scale: float = 0.25,
        base_temperature: float = 1.0,
    ):
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.base_temperature = float(base_temperature)
        layers: list[nn.Module] = []
        in_dim = int(n_features)
        for _ in range(int(depth)):
            layers.extend([nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout)])
            in_dim = hidden
        self.candidate_mlp = nn.Sequential(*layers)
        self.context = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, base_score: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, K, F]
        h = self.candidate_mlp(x)
        pooled = h.mean(dim=1, keepdim=True).expand_as(h)
        correction = self.context(torch.cat([h, pooled], dim=-1)).squeeze(-1)
        if base_score is None:
            return correction
        return base_score / max(self.base_temperature, 1e-6) + self.residual_scale * correction


def soft_target(abs_error: torch.Tensor, tau: float) -> torch.Tensor:
    logits = -abs_error / max(float(tau), 1e-6)
    return torch.softmax(logits, dim=-1)


def soft_ce(scores: torch.Tensor, target_prob: torch.Tensor) -> torch.Tensor:
    return -(target_prob * torch.log_softmax(scores, dim=-1)).sum(dim=-1).mean()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, tau: float) -> dict[str, float]:
    model.eval()
    losses = []
    chosen_err = []
    rank1_err = []
    oracle_err = []
    chosen_rank = []
    for batch in loader:
        x = batch["x"].to(device)
        abs_error = batch["abs_error"].to(device)
        base_score = batch["base_score"].to(device)
        scores = model(x, base_score)
        target = soft_target(abs_error, tau)
        losses.append(float(soft_ce(scores, target).detach().cpu()))
        pred = scores.argmax(dim=-1)
        take = abs_error.gather(1, pred[:, None]).squeeze(1)
        chosen_err.append(take.detach().cpu().numpy())
        rank1_err.append(abs_error[:, 0].detach().cpu().numpy())
        oracle_err.append(abs_error.min(dim=-1).values.detach().cpu().numpy())
        chosen_rank.append((pred.detach().cpu().numpy() + 1).astype(float))
    chosen = np.concatenate(chosen_err)
    rank1 = np.concatenate(rank1_err)
    oracle = np.concatenate(oracle_err)
    ranks = np.concatenate(chosen_rank)
    return {
        "loss": float(np.mean(losses)),
        "chosen_mae_ft": float(np.mean(chosen)),
        "chosen_rmse_ft": float(np.sqrt(np.mean(chosen * chosen))),
        "chosen_hit5": float(np.mean(chosen <= 5.0)),
        "chosen_hit10": float(np.mean(chosen <= 10.0)),
        "chosen_rank_mean": float(np.mean(ranks)),
        "rank1_mae_ft": float(np.mean(rank1)),
        "rank1_rmse_ft": float(np.sqrt(np.mean(rank1 * rank1))),
        "rank1_hit5": float(np.mean(rank1 <= 5.0)),
        "rank1_hit10": float(np.mean(rank1 <= 10.0)),
        "oracle_mae_ft": float(np.mean(oracle)),
        "oracle_rmse_ft": float(np.sqrt(np.mean(oracle * oracle))),
        "oracle_hit5": float(np.mean(oracle <= 5.0)),
        "oracle_hit10": float(np.mean(oracle <= 10.0)),
    }


def write_predictions(
    model: nn.Module,
    x: np.ndarray,
    abs_error: np.ndarray,
    base_score: np.ndarray,
    well_id: np.ndarray,
    row: np.ndarray,
    split_mask: np.ndarray,
    out_path: Path,
    device: torch.device,
    batch_size: int,
) -> None:
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, int(split_mask.sum()), batch_size):
            idx = np.flatnonzero(split_mask)[start : start + batch_size]
            xb = torch.from_numpy(x[idx].astype(np.float32)).to(device)
            baseb = torch.from_numpy(base_score[idx].astype(np.float32)).to(device)
            score = model(xb, baseb).detach().cpu().numpy()
            pred = score.argmax(axis=1)
            preds.append(
                pd.DataFrame(
                    {
                        "well_id": well_id[idx],
                        "row": row[idx],
                        "pred_rank": pred + 1,
                        "pred_abs_error_ft": abs_error[idx, pred],
                        "rank1_abs_error_ft": abs_error[idx, 0],
                        "oracle_abs_error_ft": abs_error[idx].min(axis=1),
                    }
                )
            )
    pd.concat(preds, ignore_index=True).to_csv(out_path, index=False)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--val-frac", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--tau-start", type=float, default=10.0)
    ap.add_argument("--tau-end", type=float, default=3.0)
    ap.add_argument("--residual-scale", type=float, default=0.25)
    ap.add_argument("--base-temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)

    df = pd.read_csv(args.features_csv)
    features = feature_columns(df)
    groups = make_row_groups(df, int(args.top_k), features)
    train_mask, val_mask = split_by_well(groups["well_id"], float(args.val_frac), int(args.seed))
    x_scaled, mean, std = impute_and_scale(groups["x"][train_mask], groups["x"])
    train_ds = CandidateDataset(
        x_scaled[train_mask],
        groups["abs_error"][train_mask],
        groups["base_score"][train_mask],
        float(args.tau_start),
    )
    val_ds = CandidateDataset(
        x_scaled[val_mask],
        groups["abs_error"][val_mask],
        groups["base_score"][val_mask],
        float(args.tau_end),
    )
    train_loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=int(args.batch_size), shuffle=False, num_workers=0)

    model = CandidateRanker(
        len(features),
        int(args.hidden),
        int(args.depth),
        float(args.dropout),
        residual_scale=float(args.residual_scale),
        base_temperature=float(args.base_temperature),
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))

    best = math.inf
    best_state = None
    history = []
    for epoch in range(1, int(args.epochs) + 1):
        frac = 0.0 if args.epochs <= 1 else (epoch - 1) / (args.epochs - 1)
        tau = float(args.tau_start) * (1.0 - frac) + float(args.tau_end) * frac
        train_ds.tau = tau
        model.train()
        losses = []
        for batch in train_loader:
            x = batch["x"].to(device)
            abs_error = batch["abs_error"].to(device)
            base_score = batch["base_score"].to(device)
            target = soft_target(abs_error, tau)
            scores = model(x, base_score)
            loss = soft_ce(scores, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        train_metrics = evaluate(model, train_loader, device, tau)
        val_metrics = evaluate(model, val_loader, device, float(args.tau_end))
        record = {
            "epoch": epoch,
            "tau": tau,
            "train_loss_epoch": float(np.mean(losses)),
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        score = val_metrics["chosen_rmse_ft"]
        if score < best:
            best = score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(
        {
            "model": model.state_dict(),
            "features": features,
            "mean": mean,
            "std": std,
            "args": vars(args),
        },
        args.out_dir / "best_ranker.pt",
    )
    pd.DataFrame(history).to_csv(args.out_dir / "training_history.csv", index=False)
    write_predictions(
        model,
        x_scaled,
        groups["abs_error"],
        groups["base_score"],
        groups["well_id"],
        groups["row"],
        val_mask,
        args.out_dir / "val_predictions.csv",
        device,
        int(args.batch_size),
    )
    summary = {
        "features_csv": str(args.features_csv),
        "n_groups": int(groups["x"].shape[0]),
        "n_train": int(train_mask.sum()),
        "n_val": int(val_mask.sum()),
        "n_features": int(len(features)),
        "features": features,
        "best_val_chosen_rmse_ft": float(best),
        "final": history[-1] if history else {},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
