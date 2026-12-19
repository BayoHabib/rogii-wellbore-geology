#!/usr/bin/env python3
"""Train a sequential ranker over top-K TVT candidates.

The pointwise ranker can identify useful candidate features but overfits and
does not beat the U-Net rank-1 candidate on held-out wells.  This script tests
the next hypothesis: candidate choice requires sequence context along MD.

Input is the candidate CSV exported by ``analyze_topk_candidate_separability``.
For every hidden MD row, the top-K candidate features are grouped into a row.
A candidate encoder summarizes each row, a BiGRU reads the MD sequence, and a
residual candidate head reranks the K candidates at every row.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


LEAK_COLUMNS = {
    "well_id",
    "row",
    "candidate_idx",
    "candidate_error_ft",
    "abs_error_ft",
    "is_oracle",
    "hit_radius",
    "label",
}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in LEAK_COLUMNS and pd.api.types.is_numeric_dtype(df[c])]


def add_sequence_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pieces = []
    for _, g in out.groupby("well_id", sort=False):
        g = g.copy()
        md = g["md"].to_numpy(float)
        md_min = float(np.nanmin(md))
        md_max = float(np.nanmax(md))
        md_span = max(md_max - md_min, 1e-6)
        g["md_norm_seq"] = (g["md"].to_numpy(float) - md_min) / md_span
        pieces.append(g)
    return pd.concat(pieces, ignore_index=True)


@dataclass
class SequenceData:
    x: list[np.ndarray]
    abs_error: list[np.ndarray]
    base_score: list[np.ndarray]
    candidate_tvt_ft: list[np.ndarray]
    well_id: list[str]
    row: list[np.ndarray]
    features: list[str]


def build_sequences(df: pd.DataFrame, top_k: int, features: list[str]) -> SequenceData:
    x_seq: list[np.ndarray] = []
    err_seq: list[np.ndarray] = []
    base_seq: list[np.ndarray] = []
    tvt_seq: list[np.ndarray] = []
    wells: list[str] = []
    rows_seq: list[np.ndarray] = []
    base_col = "log_prob" if "log_prob" in df.columns else "logit"
    df = df.sort_values(["well_id", "row", "rank"]).copy()
    for well_id, wg in df.groupby("well_id", sort=False):
        xs = []
        errs = []
        bases = []
        tvts = []
        rows = []
        for row, rg in wg.groupby("row", sort=False):
            if len(rg) < top_k:
                continue
            rg = rg.head(top_k)
            xs.append(rg[features].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32))
            errs.append(rg["abs_error_ft"].to_numpy(np.float32))
            bases.append(rg[base_col].replace([np.inf, -np.inf], np.nan).to_numpy(np.float32))
            tvts.append(rg["candidate_tvt_ft"].to_numpy(np.float32))
            rows.append(int(row))
        if len(xs) < 8:
            continue
        x_seq.append(np.stack(xs))
        err_seq.append(np.stack(errs))
        base = np.nan_to_num(np.stack(bases), nan=-30.0, posinf=30.0, neginf=-30.0)
        base_seq.append(base.astype(np.float32))
        tvt_seq.append(np.stack(tvts).astype(np.float32))
        wells.append(str(well_id))
        rows_seq.append(np.asarray(rows, dtype=np.int64))
    return SequenceData(x_seq, err_seq, base_seq, tvt_seq, wells, rows_seq, features)


def split_wells(wells: list[str], val_frac: float, seed: int) -> tuple[list[int], list[int]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(len(wells))
    rng.shuffle(idx)
    n_val = max(1, int(round(len(idx) * val_frac)))
    val_idx = sorted(idx[:n_val].tolist())
    train_idx = sorted(idx[n_val:].tolist())
    return train_idx, val_idx


def fit_scaler(seqs: SequenceData, indices: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flat = np.concatenate([seqs.x[i].reshape(-1, seqs.x[i].shape[-1]) for i in indices], axis=0)
    med = np.nanmedian(flat, axis=0).astype(np.float32)
    med[~np.isfinite(med)] = 0.0
    filled = flat.copy()
    bad = ~np.isfinite(filled)
    if bad.any():
        filled[bad] = med[np.where(bad)[1]]
    mean = filled.mean(axis=0).astype(np.float32)
    std = filled.std(axis=0).astype(np.float32)
    std[~np.isfinite(std) | (std < 1e-6)] = 1.0
    return med, mean, std


def apply_scaler(x: np.ndarray, med: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    y = x.copy().astype(np.float32)
    bad = ~np.isfinite(y)
    if bad.any():
        y[bad] = med[np.where(bad)[2]]
    return ((y - mean) / std).astype(np.float32)


class TopKSequenceDataset(Dataset):
    def __init__(self, seqs: SequenceData, indices: list[int], med: np.ndarray, mean: np.ndarray, std: np.ndarray):
        self.seqs = seqs
        self.indices = list(indices)
        self.med = med
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> dict:
        idx = self.indices[item]
        x = apply_scaler(self.seqs.x[idx], self.med, self.mean, self.std)
        return {
            "x": torch.from_numpy(x),
            "abs_error": torch.from_numpy(self.seqs.abs_error[idx].astype(np.float32)),
            "base_score": torch.from_numpy(self.seqs.base_score[idx].astype(np.float32)),
            "candidate_tvt_ft": torch.from_numpy(self.seqs.candidate_tvt_ft[idx].astype(np.float32)),
            "well_id": self.seqs.well_id[idx],
            "row": torch.from_numpy(self.seqs.row[idx]),
        }


def collate(batch: list[dict]) -> dict:
    b = len(batch)
    max_t = max(int(x["x"].shape[0]) for x in batch)
    k = int(batch[0]["x"].shape[1])
    f = int(batch[0]["x"].shape[2])
    x = torch.zeros((b, max_t, k, f), dtype=torch.float32)
    abs_error = torch.zeros((b, max_t, k), dtype=torch.float32)
    base = torch.zeros((b, max_t, k), dtype=torch.float32)
    tvt = torch.zeros((b, max_t, k), dtype=torch.float32)
    mask = torch.zeros((b, max_t), dtype=torch.bool)
    rows = []
    wells = []
    lengths = []
    for i, item in enumerate(batch):
        t = int(item["x"].shape[0])
        x[i, :t] = item["x"]
        abs_error[i, :t] = item["abs_error"]
        base[i, :t] = item["base_score"]
        tvt[i, :t] = item["candidate_tvt_ft"]
        mask[i, :t] = True
        rows.append(item["row"])
        wells.append(item["well_id"])
        lengths.append(t)
    return {
        "x": x,
        "abs_error": abs_error,
        "base_score": base,
        "candidate_tvt_ft": tvt,
        "mask": mask,
        "rows": rows,
        "well_id": wells,
        "lengths": torch.tensor(lengths, dtype=torch.long),
    }


class SequenceCandidateRanker(nn.Module):
    def __init__(
        self,
        n_features: int,
        cand_hidden: int = 96,
        seq_hidden: int = 128,
        depth: int = 2,
        dropout: float = 0.1,
        residual_scale: float = 0.2,
        base_temperature: float = 1.0,
    ):
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.base_temperature = float(base_temperature)
        self.candidate_mlp = nn.Sequential(
            nn.Linear(n_features, cand_hidden),
            nn.LayerNorm(cand_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(cand_hidden, cand_hidden),
            nn.LayerNorm(cand_hidden),
            nn.GELU(),
        )
        self.row_gate = nn.Sequential(nn.Linear(cand_hidden, 1))
        self.gru = nn.GRU(
            input_size=cand_hidden,
            hidden_size=seq_hidden,
            num_layers=int(depth),
            batch_first=True,
            bidirectional=True,
            dropout=dropout if depth > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(cand_hidden + 2 * seq_hidden, seq_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(seq_hidden, 1),
        )

    def forward(self, x: torch.Tensor, base_score: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        b, t, k, f = x.shape
        cand = self.candidate_mlp(x.reshape(b * t * k, f)).reshape(b, t, k, -1)
        gate = torch.softmax(self.row_gate(cand).squeeze(-1), dim=-1)
        row = (cand * gate[..., None]).sum(dim=2)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(row, lengths.cpu(), batch_first=True, enforce_sorted=False)
            out, _ = self.gru(packed)
            ctx, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=t)
        else:
            ctx, _ = self.gru(row)
        ctx = ctx[:, :, None, :].expand(-1, -1, k, -1)
        correction = self.head(torch.cat([cand, ctx], dim=-1)).squeeze(-1)
        return base_score / max(self.base_temperature, 1e-6) + self.residual_scale * correction


def soft_target(abs_error: torch.Tensor, tau: float) -> torch.Tensor:
    return torch.softmax(-abs_error / max(float(tau), 1e-6), dim=-1)


def loss_fn(scores: torch.Tensor, abs_error: torch.Tensor, mask: torch.Tensor, tau: float, tvt: torch.Tensor, smooth_weight: float) -> torch.Tensor:
    target = soft_target(abs_error, tau)
    ce = -(target * torch.log_softmax(scores, dim=-1)).sum(dim=-1)
    loss = ce[mask].mean()
    if smooth_weight > 0:
        prob = torch.softmax(scores, dim=-1)
        pred_tvt = (prob * tvt).sum(dim=-1)
        dt = pred_tvt[:, 1:] - pred_tvt[:, :-1]
        smask = mask[:, 1:] & mask[:, :-1]
        if smask.any():
            # Robust smoothness: small local continuity preference, not a hard constraint.
            loss = loss + float(smooth_weight) * torch.log1p(torch.abs(dt[smask])).mean()
    return loss


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, tau: float, smooth_weight: float) -> dict[str, float]:
    model.eval()
    losses = []
    chosen = []
    rank1 = []
    oracle = []
    chosen_rank = []
    jump95 = []
    for batch in loader:
        x = batch["x"].to(device)
        abs_error = batch["abs_error"].to(device)
        base = batch["base_score"].to(device)
        tvt = batch["candidate_tvt_ft"].to(device)
        mask = batch["mask"].to(device)
        lengths = batch["lengths"].to(device)
        scores = model(x, base, lengths)
        losses.append(float(loss_fn(scores, abs_error, mask, tau, tvt, smooth_weight).detach().cpu()))
        pred = scores.argmax(dim=-1)
        take = abs_error.gather(2, pred[..., None]).squeeze(-1)
        pred_tvt = tvt.gather(2, pred[..., None]).squeeze(-1)
        chosen.append(take[mask].detach().cpu().numpy())
        rank1.append(abs_error[:, :, 0][mask].detach().cpu().numpy())
        oracle.append(abs_error.min(dim=-1).values[mask].detach().cpu().numpy())
        chosen_rank.append((pred[mask].detach().cpu().numpy() + 1).astype(float))
        for i, length in enumerate(batch["lengths"].tolist()):
            if length > 2:
                jump95.append(float(np.nanpercentile(np.abs(np.diff(pred_tvt[i, :length].detach().cpu().numpy())), 95)))
    ch = np.concatenate(chosen) if chosen else np.asarray([])
    r1 = np.concatenate(rank1) if rank1 else np.asarray([])
    ora = np.concatenate(oracle) if oracle else np.asarray([])
    cr = np.concatenate(chosen_rank) if chosen_rank else np.asarray([])
    return {
        "loss": float(np.mean(losses)) if losses else float("nan"),
        "chosen_mae_ft": float(np.mean(ch)) if len(ch) else float("nan"),
        "chosen_rmse_ft": float(np.sqrt(np.mean(ch * ch))) if len(ch) else float("nan"),
        "chosen_hit5": float(np.mean(ch <= 5.0)) if len(ch) else float("nan"),
        "chosen_hit10": float(np.mean(ch <= 10.0)) if len(ch) else float("nan"),
        "chosen_rank_mean": float(np.mean(cr)) if len(cr) else float("nan"),
        "chosen_jump95_ft": float(np.mean(jump95)) if jump95 else float("nan"),
        "rank1_mae_ft": float(np.mean(r1)) if len(r1) else float("nan"),
        "rank1_rmse_ft": float(np.sqrt(np.mean(r1 * r1))) if len(r1) else float("nan"),
        "rank1_hit5": float(np.mean(r1 <= 5.0)) if len(r1) else float("nan"),
        "rank1_hit10": float(np.mean(r1 <= 10.0)) if len(r1) else float("nan"),
        "oracle_mae_ft": float(np.mean(ora)) if len(ora) else float("nan"),
        "oracle_rmse_ft": float(np.sqrt(np.mean(ora * ora))) if len(ora) else float("nan"),
        "oracle_hit5": float(np.mean(ora <= 5.0)) if len(ora) else float("nan"),
        "oracle_hit10": float(np.mean(ora <= 10.0)) if len(ora) else float("nan"),
    }


@torch.no_grad()
def export_predictions(model: nn.Module, loader: DataLoader, out_path: Path, device: torch.device) -> None:
    rows = []
    model.eval()
    for batch in loader:
        x = batch["x"].to(device)
        base = batch["base_score"].to(device)
        lengths = batch["lengths"].to(device)
        abs_error = batch["abs_error"].cpu().numpy()
        scores = model(x, base, lengths).detach().cpu().numpy()
        pred = scores.argmax(axis=-1)
        for b, well in enumerate(batch["well_id"]):
            for j in range(int(batch["lengths"][b])):
                p = int(pred[b, j])
                rows.append(
                    {
                        "well_id": well,
                        "row": int(batch["rows"][b][j]),
                        "pred_rank": p + 1,
                        "pred_abs_error_ft": float(abs_error[b, j, p]),
                        "rank1_abs_error_ft": float(abs_error[b, j, 0]),
                        "oracle_abs_error_ft": float(np.min(abs_error[b, j])),
                    }
                )
    pd.DataFrame(rows).to_csv(out_path, index=False)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--val-frac", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--cand-hidden", type=int, default=96)
    ap.add_argument("--seq-hidden", type=int, default=128)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.12)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--tau-start", type=float, default=10.0)
    ap.add_argument("--tau-end", type=float, default=3.0)
    ap.add_argument("--residual-scale", type=float, default=0.2)
    ap.add_argument("--base-temperature", type=float, default=1.0)
    ap.add_argument("--smooth-weight", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)

    raw = add_sequence_features(pd.read_csv(args.features_csv))
    features = feature_columns(raw)
    seqs = build_sequences(raw, int(args.top_k), features)
    train_idx, val_idx = split_wells(seqs.well_id, float(args.val_frac), int(args.seed))
    med, mean, std = fit_scaler(seqs, train_idx)
    train_ds = TopKSequenceDataset(seqs, train_idx, med, mean, std)
    val_ds = TopKSequenceDataset(seqs, val_idx, med, mean, std)
    train_loader = DataLoader(train_ds, batch_size=int(args.batch_size), shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=int(args.batch_size), shuffle=False, collate_fn=collate)

    model = SequenceCandidateRanker(
        n_features=len(features),
        cand_hidden=int(args.cand_hidden),
        seq_hidden=int(args.seq_hidden),
        depth=int(args.depth),
        dropout=float(args.dropout),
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
        model.train()
        losses = []
        for batch in train_loader:
            x = batch["x"].to(device)
            abs_error = batch["abs_error"].to(device)
            base = batch["base_score"].to(device)
            tvt = batch["candidate_tvt_ft"].to(device)
            mask = batch["mask"].to(device)
            lengths = batch["lengths"].to(device)
            scores = model(x, base, lengths)
            loss = loss_fn(scores, abs_error, mask, tau, tvt, float(args.smooth_weight))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        train_metrics = evaluate(model, train_loader, device, tau, float(args.smooth_weight))
        val_metrics = evaluate(model, val_loader, device, float(args.tau_end), float(args.smooth_weight))
        record = {
            "epoch": epoch,
            "tau": tau,
            "train_epoch_loss": float(np.mean(losses)),
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if val_metrics["chosen_rmse_ft"] < best:
            best = val_metrics["chosen_rmse_ft"]
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(
        {
            "model": model.state_dict(),
            "features": features,
            "median": med,
            "mean": mean,
            "std": std,
            "args": vars(args),
        },
        args.out_dir / "best_sequence_ranker.pt",
    )
    pd.DataFrame(history).to_csv(args.out_dir / "training_history.csv", index=False)
    export_predictions(model, val_loader, args.out_dir / "val_predictions.csv", device)
    summary = {
        "features_csv": str(args.features_csv),
        "n_wells": int(len(seqs.well_id)),
        "train_wells": [seqs.well_id[i] for i in train_idx],
        "val_wells": [seqs.well_id[i] for i in val_idx],
        "n_train_wells": int(len(train_idx)),
        "n_val_wells": int(len(val_idx)),
        "n_features": int(len(features)),
        "features": features,
        "best_val_chosen_rmse_ft": float(best),
        "best_epoch": int(pd.DataFrame(history)["val_chosen_rmse_ft"].idxmin() + 1) if history else -1,
        "final": history[-1] if history else {},
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
