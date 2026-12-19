#!/usr/bin/env python3
"""Listwise neural ranker for horizontal/typewell GR event correspondence.

The pair matcher optimizes independent candidate pairs.  That is the wrong
inductive bias when several typewell events are plausible aliases for the same
horizontal event.  This script groups candidates by horizontal event and trains
one score distribution per candidate list.

Validation target:
    choose the best typewell event for each horizontal event.

Loss:
    listwise cross entropy against a soft TVT-distance target
    target_j ~= exp(-abs(TVT_candidate_j - TVT_true_event) / tau)

The synthetic mode is the first gate.  Real OOF is diagnostic and should be
compared directly against the scalar HGB scorer on the same pair tables.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments.run_event_pair_matcher import (  # noqa: E402
    PairArrays,
    build_synthetic_arrays,
    pair_metrics,
    prepare_arrays_from_pairs,
    rank_metrics,
    signal_channels,
)
from experiments.run_event_correspondence_scorer import as_bool_float  # noqa: E402
from rogii.config import CFG  # noqa: E402
from rogii.io import load_horizontal_well, load_typewell  # noqa: E402
from rogii.table_store import read_table, write_table  # noqa: E402


def append_jsonl(path: Path | None, record: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def masked_log_softmax(logits: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    return torch.log_softmax(logits.masked_fill(~valid, -1.0e9), dim=1)


def listwise_ce_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    logp = masked_log_softmax(logits, valid)
    return -(target * logp).sum(dim=1).mean()


def expected_abs_loss(logits: torch.Tensor, abs_error: torch.Tensor, valid: torch.Tensor, scale: float) -> torch.Tensor:
    if not torch.isfinite(abs_error[valid]).any():
        return logits.new_tensor(0.0)
    safe_abs = torch.where(torch.isfinite(abs_error), abs_error, torch.zeros_like(abs_error))
    prob = torch.softmax(logits.masked_fill(~valid, -1.0e9), dim=1)
    return (prob * safe_abs).sum(dim=1).mean() / max(float(scale), 1.0)


def masked_entropy(prob: np.ndarray, valid: np.ndarray) -> np.ndarray:
    p = np.where(valid, prob, 0.0)
    den = np.maximum(valid.sum(axis=1), 2)
    ent = -(p * np.log(np.clip(p, 1e-12, 1.0))).sum(axis=1)
    return ent / np.log(den)


@dataclass
class EventListArrays:
    pairs: pd.DataFrame
    event_keys: list[str]
    event_row_indices: list[np.ndarray]
    h_windows: np.ndarray
    t_windows: np.ndarray
    scalars: np.ndarray
    valid: np.ndarray
    targets: np.ndarray
    labels: np.ndarray
    abs_error: np.ndarray
    prior_logits: np.ndarray


def event_prior_logits(g: pd.DataFrame, score_col: str, scale: float) -> np.ndarray:
    if score_col not in g.columns:
        return np.zeros(len(g), dtype=np.float32)
    x = pd.to_numeric(g[score_col], errors="coerce").to_numpy(float)
    x = np.where(np.isfinite(x), x, np.nanmedian(x[np.isfinite(x)]) if np.isfinite(x).any() else 0.0)
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    denom = 1.4826 * mad
    if not np.isfinite(denom) or denom <= 1e-9:
        denom = float(np.nanstd(x))
    if not np.isfinite(denom) or denom <= 1e-9:
        return np.zeros(len(g), dtype=np.float32)
    z = (x - med) / (denom * max(float(scale), 1e-6))
    return np.clip(z, -8.0, 8.0).astype(np.float32)


def _event_key_series(df: pd.DataFrame) -> pd.Series:
    if "event_key" in df.columns:
        return df["event_key"].astype(str)
    key_left = df["well_id"].astype(str) if "well_id" in df.columns else df["case_id"].astype(str)
    return key_left + "::" + df["h_event_id"].astype(str)


def _event_target_distribution(g: pd.DataFrame, tau: float, positive_boost: float) -> np.ndarray:
    label = as_bool_float(g["is_positive"]).to_numpy(float) if "is_positive" in g.columns else np.zeros(len(g), dtype=float)
    if "abs_tvt_error" in g.columns:
        abs_err = pd.to_numeric(g["abs_tvt_error"], errors="coerce").to_numpy(float)
        finite = np.isfinite(abs_err)
        if finite.any():
            rel = abs_err.copy()
            rel[~finite] = float(np.nanmax(abs_err[finite]) + max(float(tau), 1.0))
            w = np.exp(-rel / max(float(tau), 1e-6))
            if float(positive_boost) != 0.0:
                w = w * (1.0 + float(positive_boost) * label)
            if np.isfinite(w).all() and float(w.sum()) > 0:
                return (w / w.sum()).astype(np.float32)
    if float(label.sum()) > 0:
        return (label / label.sum()).astype(np.float32)
    return np.full(len(g), 1.0 / max(len(g), 1), dtype=np.float32)


def _sort_event_candidates(g: pd.DataFrame, max_candidates: int) -> pd.DataFrame:
    if len(g) <= int(max_candidates):
        return g
    work = g.copy()
    score = pd.to_numeric(work.get("score", 0.0), errors="coerce").fillna(0.0)
    work["_sort_score"] = score
    if "is_positive" in work.columns:
        work["_positive_sort"] = as_bool_float(work["is_positive"]).fillna(0.0)
    else:
        work["_positive_sort"] = 0.0
    # The positive flag is available only in train/validation.  Keeping it here
    # prevents pathological truncation of labels; with current candidate tables
    # max_candidates is above the generator cap, so this branch is normally idle.
    out = work.sort_values(["_positive_sort", "_sort_score"], ascending=[False, False]).head(int(max_candidates))
    return out.drop(columns=["_sort_score", "_positive_sort"])


def build_event_list_arrays(
    arr: PairArrays,
    max_candidates: int,
    target_tau_ft: float,
    positive_boost: float,
    prior_score_col: str,
    prior_scale: float,
) -> EventListArrays:
    pairs = arr.pairs.copy().reset_index(drop=True)
    pairs["event_key"] = _event_key_series(pairs)
    groups = []
    for event_key, g in pairs.groupby("event_key", sort=False):
        if len(g) < 2:
            continue
        if "is_positive" in g.columns and int(as_bool_float(g["is_positive"]).sum()) == 0 and "abs_tvt_error" not in g.columns:
            continue
        groups.append((str(event_key), _sort_event_candidates(g, max_candidates)))

    if not groups:
        raise ValueError("No candidate lists could be built")

    n_events = len(groups)
    n = int(max_candidates)
    c = arr.h_windows.shape[1]
    l = arr.h_windows.shape[2]
    d = arr.scalars.shape[1]
    h = np.zeros((n_events, n, c, l), dtype=np.float32)
    t = np.zeros_like(h)
    s = np.zeros((n_events, n, d), dtype=np.float32)
    valid = np.zeros((n_events, n), dtype=bool)
    targets = np.zeros((n_events, n), dtype=np.float32)
    labels = np.zeros((n_events, n), dtype=np.float32)
    abs_error = np.full((n_events, n), np.nan, dtype=np.float32)
    prior_logits = np.zeros((n_events, n), dtype=np.float32)
    event_keys: list[str] = []
    event_row_indices: list[np.ndarray] = []

    for ei, (event_key, g) in enumerate(groups):
        idx = g.index.to_numpy(int)
        k = min(len(idx), n)
        idx = idx[:k]
        h[ei, :k] = arr.h_windows[idx]
        t[ei, :k] = arr.t_windows[idx]
        s[ei, :k] = arr.scalars[idx]
        valid[ei, :k] = True
        labels[ei, :k] = as_bool_float(pairs.loc[idx, "is_positive"]).to_numpy(np.float32)
        if "abs_tvt_error" in pairs.columns:
            abs_error[ei, :k] = pd.to_numeric(pairs.loc[idx, "abs_tvt_error"], errors="coerce").to_numpy(np.float32)
        target = _event_target_distribution(pairs.loc[idx], tau=target_tau_ft, positive_boost=positive_boost)
        targets[ei, :k] = target[:k]
        prior_logits[ei, :k] = event_prior_logits(pairs.loc[idx], prior_score_col, prior_scale)[:k]
        event_keys.append(event_key)
        event_row_indices.append(idx)

    return EventListArrays(
        pairs=pairs,
        event_keys=event_keys,
        event_row_indices=event_row_indices,
        h_windows=h,
        t_windows=t,
        scalars=s,
        valid=valid,
        targets=targets,
        labels=labels,
        abs_error=abs_error,
        prior_logits=prior_logits,
    )


class EventListDataset(Dataset):
    def __init__(self, arr: EventListArrays):
        self.arr = arr

    def __len__(self) -> int:
        return len(self.arr.event_keys)

    def __getitem__(self, idx: int) -> dict:
        return {
            "h": torch.from_numpy(self.arr.h_windows[idx]),
            "t": torch.from_numpy(self.arr.t_windows[idx]),
            "s": torch.from_numpy(self.arr.scalars[idx]),
            "valid": torch.from_numpy(self.arr.valid[idx]),
            "target": torch.from_numpy(self.arr.targets[idx]),
            "labels": torch.from_numpy(self.arr.labels[idx]),
            "abs_error": torch.from_numpy(self.arr.abs_error[idx]),
            "prior": torch.from_numpy(self.arr.prior_logits[idx]),
            "event_index": torch.tensor(idx, dtype=torch.long),
        }


class ConvWindowEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        return torch.cat([z.mean(dim=-1), z.max(dim=-1).values], dim=1)


class EventListRanker(nn.Module):
    def __init__(
        self,
        in_channels: int,
        scalar_dim: int,
        hidden: int = 96,
        heads: int = 4,
        layers: int = 2,
        dropout: float = 0.15,
        prior_weight: float = 1.0,
    ):
        super().__init__()
        self.prior_weight = float(prior_weight)
        self.window_encoder = ConvWindowEncoder(in_channels, hidden, dropout)
        pair_in = 8 * hidden + scalar_dim
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_in, hidden * 2),
            nn.LayerNorm(hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.list_encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.out = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        h: torch.Tensor,
        t: torch.Tensor,
        scalars: torch.Tensor,
        valid: torch.Tensor,
        prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, c, l = h.shape
        hf = self.window_encoder(h.reshape(b * n, c, l)).reshape(b, n, -1)
        tf = self.window_encoder(t.reshape(b * n, c, l)).reshape(b, n, -1)
        pair = torch.cat([hf, tf, torch.abs(hf - tf), hf * tf, scalars], dim=-1)
        z = self.pair_mlp(pair)
        z = self.list_encoder(z, src_key_padding_mask=~valid)
        logits = self.out(z).squeeze(-1)
        if prior is not None and self.prior_weight != 0.0:
            logits = logits + self.prior_weight * prior
        return logits.masked_fill(~valid, -1.0e9)


@torch.no_grad()
def predict_event_lists(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    n_events: int,
    max_candidates: int,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs = np.zeros((n_events, max_candidates), dtype=np.float32)
    logits_out = np.full((n_events, max_candidates), -np.inf, dtype=np.float32)
    for batch in loader:
        h = batch["h"].to(device)
        t = batch["t"].to(device)
        s = batch["s"].to(device)
        valid = batch["valid"].to(device)
        prior = batch["prior"].to(device)
        logits = model(h, t, s, valid, prior)
        p = torch.softmax(logits, dim=1)
        event_idx = batch["event_index"].numpy()
        probs[event_idx] = p.detach().cpu().numpy()
        logits_out[event_idx] = logits.detach().cpu().numpy()
    return probs, logits_out


def event_prediction_frame(arr: EventListArrays, probs: np.ndarray) -> pd.DataFrame:
    out = arr.pairs.copy()
    out["model_prob"] = np.nan
    out["model_logit"] = np.nan
    out["event_ranker_entropy"] = np.nan
    entropy = masked_entropy(probs, arr.valid)
    for ei, idx in enumerate(arr.event_row_indices):
        k = len(idx)
        out.loc[idx, "model_prob"] = probs[ei, :k]
        out.loc[idx, "model_logit"] = np.log(np.clip(probs[ei, :k], 1e-12, 1.0))
        out.loc[idx, "event_ranker_entropy"] = entropy[ei]
    return out


def list_metrics(pred_df: pd.DataFrame) -> dict:
    y = as_bool_float(pred_df["is_positive"]).to_numpy(int) if "is_positive" in pred_df.columns else np.zeros(len(pred_df), int)
    p = pd.to_numeric(pred_df["model_prob"], errors="coerce").fillna(0.0).to_numpy(float)
    out = pair_metrics(y, p)
    out.update(rank_metrics(pred_df, "model_prob"))
    if "score" in pred_df.columns:
        out.update(rank_metrics(pred_df, "score"))
    out.update(distance_rank_metrics(pred_df, "model_prob"))
    if "score" in pred_df.columns:
        out.update(distance_rank_metrics(pred_df, "score"))
    if "event_ranker_entropy" in pred_df.columns:
        e = pd.to_numeric(pred_df["event_ranker_entropy"], errors="coerce")
        out["model_prob_mean_event_entropy"] = float(e.groupby(pred_df["event_key"]).first().mean())
    return out


def distance_rank_metrics(df: pd.DataFrame, score_col: str) -> dict:
    if "abs_tvt_error" not in df.columns:
        return {}
    rows = []
    for event_key, g in df.groupby("event_key", sort=False):
        gg = g.copy()
        gg["abs_tvt_error"] = pd.to_numeric(gg["abs_tvt_error"], errors="coerce")
        gg[score_col] = pd.to_numeric(gg[score_col], errors="coerce")
        gg = gg[np.isfinite(gg["abs_tvt_error"]) & np.isfinite(gg[score_col])]
        if len(gg) == 0:
            continue
        ranked = gg.sort_values(score_col, ascending=False).reset_index(drop=True)
        top_abs = float(ranked.loc[0, "abs_tvt_error"])
        oracle_abs = float(ranked["abs_tvt_error"].min())
        top3_abs = float(ranked.head(min(3, len(ranked)))["abs_tvt_error"].min())
        top5_abs = float(ranked.head(min(5, len(ranked)))["abs_tvt_error"].min())
        rows.append(
            {
                "event_key": event_key,
                "top1_abs_tvt_error": top_abs,
                "oracle_abs_tvt_error": oracle_abs,
                "top3_best_abs_tvt_error": top3_abs,
                "top5_best_abs_tvt_error": top5_abs,
                "top1_within_30ft": float(top_abs <= 30.0),
                "top3_within_30ft": float(top3_abs <= 30.0),
                "top5_within_30ft": float(top5_abs <= 30.0),
            }
        )
    d = pd.DataFrame(rows)
    prefix = f"{score_col}_all"
    if len(d) == 0:
        return {
            f"{prefix}_events": 0,
            f"{prefix}_top1_abs_tvt_error": np.nan,
            f"{prefix}_oracle_abs_tvt_error": np.nan,
        }
    return {
        f"{prefix}_events": int(len(d)),
        f"{prefix}_top1_abs_tvt_error": float(d["top1_abs_tvt_error"].mean()),
        f"{prefix}_oracle_abs_tvt_error": float(d["oracle_abs_tvt_error"].mean()),
        f"{prefix}_oracle_gap": float((d["top1_abs_tvt_error"] - d["oracle_abs_tvt_error"]).mean()),
        f"{prefix}_top3_best_abs_tvt_error": float(d["top3_best_abs_tvt_error"].mean()),
        f"{prefix}_top5_best_abs_tvt_error": float(d["top5_best_abs_tvt_error"].mean()),
        f"{prefix}_top1_within_30ft": float(d["top1_within_30ft"].mean()),
        f"{prefix}_top3_within_30ft": float(d["top3_within_30ft"].mean()),
        f"{prefix}_top5_within_30ft": float(d["top5_within_30ft"].mean()),
    }


def train_one_split(
    train_lists: EventListArrays,
    val_lists: EventListArrays,
    args: argparse.Namespace,
    device: torch.device,
    fold: int | None,
    progress_path: Path | None,
) -> tuple[np.ndarray, dict]:
    train_loader = DataLoader(EventListDataset(train_lists), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(EventListDataset(val_lists), batch_size=args.batch_size_eval, shuffle=False, num_workers=0)
    model = EventListRanker(
        in_channels=train_lists.h_windows.shape[2],
        scalar_dim=train_lists.scalars.shape[2],
        hidden=args.hidden,
        heads=args.heads,
        layers=args.layers,
        dropout=args.dropout,
        prior_weight=args.prior_weight,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_metric = math.inf
    best_probs: np.ndarray | None = None
    best_state = None
    patience = 0
    history = []
    label = "synthetic" if fold is None else f"fold={fold}"
    print(
        (
            f"[list-ranker] start {label} device={device} "
            f"train_events={len(train_lists.event_keys)} val_events={len(val_lists.event_keys)} "
            f"train_pairs={int(train_lists.valid.sum())} val_pairs={int(val_lists.valid.sum())} "
            f"epochs={args.epochs} patience={args.patience}"
        ),
        flush=True,
    )
    append_jsonl(
        progress_path,
        {
            "stage": "fold_start",
            "fold": fold,
            "device": str(device),
            "train_events": int(len(train_lists.event_keys)),
            "val_events": int(len(val_lists.event_keys)),
            "train_pairs": int(train_lists.valid.sum()),
            "val_pairs": int(val_lists.valid.sum()),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
        },
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        losses = []
        for batch in train_loader:
            h = batch["h"].to(device)
            t = batch["t"].to(device)
            s = batch["s"].to(device)
            valid = batch["valid"].to(device)
            target = batch["target"].to(device)
            abs_error = batch["abs_error"].to(device)
            prior = batch["prior"].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(h, t, s, valid, prior)
            loss = listwise_ce_loss(logits, target, valid)
            if float(args.expected_abs_weight) > 0:
                loss = loss + float(args.expected_abs_weight) * expected_abs_loss(
                    logits,
                    abs_error,
                    valid,
                    scale=float(args.expected_abs_scale),
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))
            opt.step()
            losses.append(float(loss.detach().cpu()))

        val_probs, _ = predict_event_lists(
            model,
            val_loader,
            device,
            n_events=len(val_lists.event_keys),
            max_candidates=int(args.max_candidates),
        )
        pred_df = event_prediction_frame(val_lists, val_probs)
        metrics = list_metrics(pred_df)
        primary = float(
            metrics.get(
                "model_prob_all_top1_abs_tvt_error",
                metrics.get("model_prob_top1_abs_tvt_error", np.inf),
            )
        )
        improved = bool(primary < best_metric)
        if improved:
            best_metric = primary
            best_probs = val_probs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        record = {
            "stage": "epoch",
            "fold": fold,
            "epoch": int(epoch),
            "train_loss": float(np.mean(losses)) if losses else np.nan,
            **metrics,
            "primary_top1_abs_tvt_error": primary,
            "best_primary_before": None if not np.isfinite(best_metric) else float(best_metric),
            "improved": improved,
            "patience_after": int(patience),
            "epoch_seconds": float(time.perf_counter() - t0),
        }
        history.append(record)
        append_jsonl(progress_path, record)
        print(
            (
                f"[list-ranker] {label} epoch={epoch:03d}/{args.epochs:03d} "
                f"loss={record['train_loss']:.5f} "
                f"top1={metrics.get('model_prob_top1', np.nan):.4f} "
                f"top3={metrics.get('model_prob_top3', np.nan):.4f} "
                f"top5={metrics.get('model_prob_top5', np.nan):.4f} "
                f"all_top1_abs={primary:.2f} "
                f"all_oracle_gap={metrics.get('model_prob_all_oracle_gap', np.nan):.2f} "
                f"best_abs={best_metric:.2f} "
                f"entropy={metrics.get('model_prob_mean_event_entropy', np.nan):.3f} "
                f"patience={patience}/{args.patience} sec={record['epoch_seconds']:.1f}"
            ),
            flush=True,
        )
        if patience >= int(args.patience):
            append_jsonl(progress_path, {"stage": "early_stop", "fold": fold, "epoch": int(epoch), "best_top1_abs": float(best_metric)})
            print(f"[list-ranker] early_stop {label} epoch={epoch} best_top1_abs={best_metric:.2f}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        best_probs, _ = predict_event_lists(
            model,
            val_loader,
            device,
            n_events=len(val_lists.event_keys),
            max_candidates=int(args.max_candidates),
        )
    if best_probs is None:
        raise RuntimeError("Training produced no validation prediction")
    append_jsonl(progress_path, {"stage": "fold_end", "fold": fold, "best_top1_abs": float(best_metric), "epochs": len(history)})
    return best_probs, {"best_top1_abs_tvt_error": float(best_metric), "epochs": len(history), "history": history}


def load_real_channels_for_wells(data_root: Path, well_ids: list[str]) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    h_channels = {}
    t_channels = {}
    for w in well_ids:
        hp = data_root / "train" / f"{w}__horizontal_well.csv"
        tp = data_root / "train" / f"{w}__typewell.csv"
        if not hp.exists() or not tp.exists():
            continue
        h = load_horizontal_well(hp)
        tw = load_typewell(tp)
        if "GR" not in h.columns or "GR" not in tw.columns:
            continue
        h_channels[str(w)] = signal_channels(h["GR"].to_numpy(float), 20.0)
        t_channels[str(w)] = signal_channels(tw["GR"].to_numpy(float), 20.0)
    return h_channels, t_channels


def compact_fold_rows(rows: list[dict]) -> list[dict]:
    return [{k: v for k, v in row.items() if k != "history"} for row in rows]


def run_synthetic(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()
    case_ids = list(range(int(args.n_cases)))
    rng = np.random.default_rng(int(args.seed))
    rng.shuffle(case_ids)
    n_val = max(1, int(round(len(case_ids) * float(args.val_frac))))
    val_cases = sorted(case_ids[:n_val])
    train_cases = sorted(case_ids[n_val:])
    train_pairs, h_train, t_train = build_synthetic_arrays(args, train_cases)
    val_pairs, h_val, t_val = build_synthetic_arrays(args, val_cases)
    train_arr, scaler = prepare_arrays_from_pairs(train_pairs, h_train, t_train, args.window_radius)
    val_arr, _ = prepare_arrays_from_pairs(
        val_pairs,
        h_val,
        t_val,
        args.window_radius,
        scalar_columns=train_arr.scalar_columns,
        scaler=scaler,
    )
    train_lists = build_event_list_arrays(
        train_arr,
        args.max_candidates,
        args.target_tau_ft,
        args.positive_boost,
        args.prior_score_col,
        args.prior_scale,
    )
    val_lists = build_event_list_arrays(
        val_arr,
        args.max_candidates,
        args.target_tau_ft,
        args.positive_boost,
        args.prior_score_col,
        args.prior_scale,
    )
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    probs, info = train_one_split(train_lists, val_lists, args, device, fold=None, progress_path=progress_path)
    pred = event_prediction_frame(val_lists, probs)
    pred["is_positive"] = as_bool_float(pred["is_positive"]).astype(int)
    summary = {
        "mode": "synthetic",
        "device": str(device),
        "n_train_events": int(len(train_lists.event_keys)),
        "n_val_events": int(len(val_lists.event_keys)),
        "n_train_pairs": int(train_lists.valid.sum()),
        "n_val_pairs": int(val_lists.valid.sum()),
        **list_metrics(pred),
        "train_info": info,
    }
    write_table(pred, args.out_dir / f"synthetic_val_list_predictions.{args.prediction_format}")
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "train_info"}, indent=2), flush=True)


def run_real_oof(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()
    pairs = read_table(args.train_pairs)
    pairs["well_id"] = pairs["well_id"].astype(str)
    pairs["case_id"] = pairs["case_id"].astype(str)
    pairs["is_positive"] = as_bool_float(pairs["is_positive"]).astype(int)
    if args.max_wells > 0:
        keep = sorted(pairs["well_id"].unique().tolist())[: int(args.max_wells)]
        pairs = pairs[pairs["well_id"].isin(keep)].copy()
    pairs["event_key"] = _event_key_series(pairs)
    wells = sorted(pairs["well_id"].unique().tolist())
    n_splits = min(int(args.folds), len(wells))
    if n_splits < 2:
        raise ValueError("Need at least two wells for real OOF")
    h_channels, t_channels = load_real_channels_for_wells(args.data_root, wells)
    pairs = pairs[pairs["case_id"].isin(h_channels.keys()) & pairs["case_id"].isin(t_channels.keys())].copy().reset_index(drop=True)
    groups = pairs["well_id"].to_numpy(str)
    oof = np.full(len(pairs), np.nan, dtype=np.float32)
    fold_rows = []
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(
        (
            f"[list-ranker] real-oof setup device={device} wells={len(wells)} folds={n_splits} "
            f"pairs={len(pairs)} events={pairs['event_key'].nunique()} positive_rate={float(pairs['is_positive'].mean()):.4f}"
        ),
        flush=True,
    )
    append_jsonl(
        progress_path,
        {
            "stage": "run_start",
            "mode": "real-oof",
            "device": str(device),
            "n_wells": int(len(wells)),
            "folds": int(n_splits),
            "n_pairs": int(len(pairs)),
            "n_events": int(pairs["event_key"].nunique()),
            "positive_rate": float(pairs["is_positive"].mean()),
        },
    )

    for fold, (tr_idx, va_idx) in enumerate(GroupKFold(n_splits=n_splits).split(pairs, pairs["is_positive"], groups=groups)):
        fold_t0 = time.perf_counter()
        tr_pairs = pairs.iloc[tr_idx].copy()
        va_pairs = pairs.iloc[va_idx].copy()
        tr_arr, scaler = prepare_arrays_from_pairs(tr_pairs, h_channels, t_channels, args.window_radius)
        va_arr, _ = prepare_arrays_from_pairs(
            va_pairs,
            h_channels,
            t_channels,
            args.window_radius,
            scalar_columns=tr_arr.scalar_columns,
            scaler=scaler,
        )
        tr_lists = build_event_list_arrays(
            tr_arr,
            args.max_candidates,
            args.target_tau_ft,
            args.positive_boost,
            args.prior_score_col,
            args.prior_scale,
        )
        va_lists = build_event_list_arrays(
            va_arr,
            args.max_candidates,
            args.target_tau_ft,
            args.positive_boost,
            args.prior_score_col,
            args.prior_scale,
        )
        probs, info = train_one_split(tr_lists, va_lists, args, device, fold=fold, progress_path=progress_path)
        d = event_prediction_frame(va_lists, probs)
        for ei, idx in enumerate(va_lists.event_row_indices):
            original_idx = va_idx[idx]
            oof[original_idx] = probs[ei, : len(idx)]
        row = {
            "fold": int(fold),
            "n_pairs": int(len(d)),
            "n_events": int(d["event_key"].nunique()),
            "positive_rate": float(d["is_positive"].mean()),
            **info,
        }
        row.update(list_metrics(d))
        row["fold_seconds"] = float(time.perf_counter() - fold_t0)
        fold_rows.append(row)
        pd.DataFrame(compact_fold_rows(fold_rows)).to_csv(args.out_dir / "real_oof_fold_metrics_partial.csv", index=False)
        partial = {
            "mode": "real-oof",
            "completed_folds": int(len(fold_rows)),
            "total_folds": int(n_splits),
            "last_fold": int(fold),
            "last_fold_top1_abs": float(info["best_top1_abs_tvt_error"]),
            "last_fold_seconds": float(row["fold_seconds"]),
        }
        with open(args.out_dir / "summary_partial.json", "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=2)
        append_jsonl(progress_path, {"stage": "fold_metrics", **partial})

    pred = pairs.copy()
    pred["model_prob"] = oof
    pred["event_ranker_entropy"] = np.nan
    summary = {
        "mode": "real-oof",
        "device": str(device),
        "n_pairs": int(len(pred)),
        "n_wells": int(pred["well_id"].nunique()),
        "n_events": int(pred["event_key"].nunique()),
        "positive_rate": float(pred["is_positive"].mean()),
        **list_metrics(pred),
        "folds": compact_fold_rows(fold_rows),
    }
    write_table(pred, args.out_dir / f"real_oof_list_predictions.{args.prediction_format}")
    pd.DataFrame(compact_fold_rows(fold_rows)).to_csv(args.out_dir / "real_oof_fold_metrics.csv", index=False)
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    append_jsonl(progress_path, {"stage": "run_end", "summary": {k: v for k, v in summary.items() if k != "folds"}})
    print(json.dumps({k: v for k, v in summary.items() if k != "folds"}, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real-oof"], default="synthetic")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--train-pairs", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=CFG.SEED)
    ap.add_argument("--device", default="auto")

    # Synthetic/candidate generation parameters mirror the cascade script.
    ap.add_argument("--n-cases", type=int, default=80)
    ap.add_argument("--val-frac", type=float, default=0.20)
    ap.add_argument("--n-md", type=int, default=650)
    ap.add_argument("--n-tvt", type=int, default=900)
    ap.add_argument("--min-typewell-events", type=int, default=7)
    ap.add_argument("--max-typewell-events", type=int, default=15)
    ap.add_argument("--tvt-span-min", type=float, default=180.0)
    ap.add_argument("--tvt-span-max", type=float, default=420.0)
    ap.add_argument("--coarse-pad", type=float, default=80.0)
    ap.add_argument("--horizontal-noise", type=float, default=7.0)
    ap.add_argument("--lowfreq-noise", type=float, default=8.0)
    ap.add_argument("--gr-scale-min", type=float, default=0.85)
    ap.add_argument("--gr-scale-max", type=float, default=1.20)
    ap.add_argument("--missing-case-prob", type=float, default=0.45)
    ap.add_argument("--max-missing-gaps", type=int, default=3)
    ap.add_argument("--missing-len-min", type=int, default=25)
    ap.add_argument("--missing-len-max", type=int, default=90)
    ap.add_argument("--plateau-case-prob", type=float, default=0.25)
    ap.add_argument("--positive-tvt-tol", type=float, default=30.0)
    ap.add_argument("--h-min-distance", type=int, default=24)
    ap.add_argument("--h-max-events", type=int, default=24)
    ap.add_argument("--h-min-confidence", type=float, default=0.18)
    ap.add_argument("--t-min-distance", type=int, default=18)
    ap.add_argument("--t-max-events", type=int, default=80)
    ap.add_argument("--t-min-confidence", type=float, default=0.08)
    ap.add_argument("--window-radius", type=int, default=32)
    ap.add_argument("--low-sigma-channel", type=float, default=8.0)

    # Listwise training parameters.
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--max-candidates", type=int, default=96)
    ap.add_argument("--target-tau-ft", type=float, default=18.0)
    ap.add_argument("--positive-boost", type=float, default=0.5)
    ap.add_argument("--prior-score-col", default="score")
    ap.add_argument("--prior-scale", type=float, default=1.0)
    ap.add_argument("--prior-weight", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--batch-size-eval", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--expected-abs-weight", type=float, default=0.15)
    ap.add_argument("--expected-abs-scale", type=float, default=80.0)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--prediction-format", choices=["csv", "npz"], default="npz")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if args.mode == "synthetic":
        run_synthetic(args)
    else:
        if args.train_pairs is None:
            raise ValueError("--train-pairs is required for real-oof")
        run_real_oof(args)


if __name__ == "__main__":
    main()
