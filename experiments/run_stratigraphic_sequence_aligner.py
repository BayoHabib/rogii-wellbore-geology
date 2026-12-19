#!/usr/bin/env python3
"""Sequence-aware stratigraphic aligner built on EventListener candidates.

This prototype keeps EventListener as a lexer/candidate generator, then learns
pair scores after contextualizing the ordered horizontal and typewell event
streams.  It is intentionally sparse: the first gate is synthetic validation,
not full deployment.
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
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from experiments.run_event_correspondence_scorer import as_bool_float  # noqa: E402
from experiments.run_event_pair_matcher import (  # noqa: E402
    build_scalar_matrix,
    build_synthetic_arrays,
    extract_window,
    rank_metrics,
    signal_channels,
)
from rogii.config import CFG  # noqa: E402
from rogii.io import load_horizontal_well, load_typewell  # noqa: E402
from rogii.table_store import read_table, write_table  # noqa: E402


@dataclass
class SequenceCase:
    case_id: str
    pairs: pd.DataFrame
    h_windows: np.ndarray
    t_windows: np.ndarray
    pair_h: np.ndarray
    pair_t: np.ndarray
    scalars: np.ndarray
    labels: np.ndarray
    abs_error: np.ndarray


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def pair_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    out = {"pair_ap": np.nan, "pair_auc": np.nan}
    if len(y) and len(np.unique(y)) > 1:
        out["pair_ap"] = float(average_precision_score(y, p))
        out["pair_auc"] = float(roc_auc_score(y, p))
    return out


def normalize_pair_table(pairs: pd.DataFrame) -> pd.DataFrame:
    df = pairs.copy().reset_index(drop=True)
    df["case_id"] = df["case_id"].astype(str)
    if "well_id" not in df.columns:
        df["well_id"] = df["case_id"]
    df["well_id"] = df["well_id"].astype(str)
    if "is_positive" in df.columns:
        df["is_positive"] = as_bool_float(df["is_positive"]).astype(int)
    else:
        df["is_positive"] = 0
    df["event_key"] = df["case_id"].astype(str) + "::" + df["h_event_id"].astype(str)
    return df


def build_sequence_cases(
    pairs: pd.DataFrame,
    h_channels: dict[str, np.ndarray],
    t_channels: dict[str, np.ndarray],
    radius: int,
    scalar_columns: list[str] | None = None,
    scaler: StandardScaler | None = None,
) -> tuple[list[SequenceCase], StandardScaler, list[str]]:
    pairs = normalize_pair_table(pairs)
    scalar_raw, scalar_columns = build_scalar_matrix(pairs, scalar_columns)
    if scaler is None:
        scaler = StandardScaler()
        scalars_all = scaler.fit_transform(scalar_raw).astype(np.float32)
    else:
        scalars_all = scaler.transform(scalar_raw).astype(np.float32)

    cases: list[SequenceCase] = []
    for case_id, g in pairs.groupby("case_id", sort=False):
        cid = str(case_id)
        if cid not in h_channels or cid not in t_channels or len(g) == 0:
            continue
        row_idx = g.index.to_numpy(int)
        gg = g.copy()

        h_unique = (
            gg.sort_values(["h_md", "h_event_id"])
            .drop_duplicates("h_event_id", keep="first")
            .reset_index(drop=True)
        )
        t_unique = (
            gg.sort_values(["t_tvt", "t_event_id"])
            .drop_duplicates("t_event_id", keep="first")
            .reset_index(drop=True)
        )
        if len(h_unique) == 0 or len(t_unique) == 0:
            continue
        h_map = {int(v): i for i, v in enumerate(h_unique["h_event_id"].to_numpy(int))}
        t_map = {int(v): i for i, v in enumerate(t_unique["t_event_id"].to_numpy(int))}
        pair_h = gg["h_event_id"].astype(int).map(h_map).to_numpy(np.int64)
        pair_t = gg["t_event_id"].astype(int).map(t_map).to_numpy(np.int64)
        keep = np.isfinite(pair_h) & np.isfinite(pair_t)
        if int(keep.sum()) == 0:
            continue

        h_windows = np.stack(
            [
                extract_window(h_channels[cid], int(r["h_index"]), radius)
                for _, r in h_unique.iterrows()
            ],
            axis=0,
        )
        t_windows = np.stack(
            [
                extract_window(t_channels[cid], int(r["t_index"]), radius)
                for _, r in t_unique.iterrows()
            ],
            axis=0,
        )
        abs_error = (
            pd.to_numeric(gg.get("abs_tvt_error", np.nan), errors="coerce")
            .to_numpy(np.float32)
        )
        cases.append(
            SequenceCase(
                case_id=cid,
                pairs=gg.reset_index(drop=True),
                h_windows=h_windows.astype(np.float32),
                t_windows=t_windows.astype(np.float32),
                pair_h=pair_h.astype(np.int64),
                pair_t=pair_t.astype(np.int64),
                scalars=scalars_all[row_idx].astype(np.float32),
                labels=as_bool_float(gg["is_positive"]).to_numpy(np.float32),
                abs_error=abs_error,
            )
        )
    if not cases:
        raise ValueError("No sequence cases could be built")
    return cases, scaler, scalar_columns


class WindowEncoder(nn.Module):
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


class StratigraphicSequenceAligner(nn.Module):
    def __init__(
        self,
        in_channels: int,
        scalar_dim: int,
        hidden: int = 64,
        layers: int = 1,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.window_encoder = WindowEncoder(in_channels, hidden, dropout)
        self.project = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.h_seq = nn.GRU(
            hidden,
            hidden // 2,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.t_seq = nn.GRU(
            hidden,
            hidden // 2,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        pair_dim = hidden * 4 + scalar_dim
        self.pair_mlp = nn.Sequential(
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
        h_windows: torch.Tensor,
        t_windows: torch.Tensor,
        pair_h: torch.Tensor,
        pair_t: torch.Tensor,
        scalars: torch.Tensor,
    ) -> torch.Tensor:
        h_local = self.project(self.window_encoder(h_windows))
        t_local = self.project(self.window_encoder(t_windows))
        h_ctx, _ = self.h_seq(h_local.unsqueeze(0))
        t_ctx, _ = self.t_seq(t_local.unsqueeze(0))
        h_pair = h_ctx.squeeze(0)[pair_h]
        t_pair = t_ctx.squeeze(0)[pair_t]
        pair = torch.cat([h_pair, t_pair, torch.abs(h_pair - t_pair), h_pair * t_pair, scalars], dim=1)
        return self.pair_mlp(pair).squeeze(1)


def case_to_tensors(case: SequenceCase, device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "h_windows": torch.from_numpy(case.h_windows).to(device),
        "t_windows": torch.from_numpy(case.t_windows).to(device),
        "pair_h": torch.from_numpy(case.pair_h).to(device),
        "pair_t": torch.from_numpy(case.pair_t).to(device),
        "scalars": torch.from_numpy(case.scalars).to(device),
        "labels": torch.from_numpy(case.labels).to(device),
        "abs_error": torch.from_numpy(case.abs_error).to(device),
    }


def listwise_distance_loss(
    logits: torch.Tensor,
    pair_h: torch.Tensor,
    labels: torch.Tensor,
    abs_error: torch.Tensor,
    tau_ft: float,
) -> torch.Tensor:
    losses = []
    for h_id in pair_h.unique():
        m = pair_h == h_id
        if int(m.sum()) < 2:
            continue
        z = logits[m]
        e = abs_error[m]
        finite = torch.isfinite(e)
        if bool(finite.any()):
            safe = torch.where(finite, e, e[finite].max() + float(tau_ft))
            target = torch.exp(-safe / max(float(tau_ft), 1e-6))
        else:
            y = labels[m]
            if float(y.sum().detach().cpu()) <= 0.0:
                continue
            target = y
        target = target / torch.clamp(target.sum(), min=1e-8)
        losses.append(-(target * torch.log_softmax(z, dim=0)).sum())
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def hard_negative_rank_loss(logits: torch.Tensor, pair_h: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    losses = []
    for h_id in pair_h.unique():
        m = pair_h == h_id
        y = labels[m]
        if int(m.sum()) < 2 or float(y.sum().detach().cpu()) <= 0:
            continue
        z = logits[m]
        pos = z[y > 0.5]
        neg = z[y <= 0.5]
        if len(pos) == 0 or len(neg) == 0:
            continue
        losses.append(torch.relu(torch.tensor(float(margin), device=logits.device) - pos.max() + neg.max()))
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


@torch.no_grad()
def predict_cases(model: nn.Module, cases: list[SequenceCase], device: torch.device) -> pd.DataFrame:
    model.eval()
    frames = []
    for case in cases:
        b = case_to_tensors(case, device)
        logits = model(b["h_windows"], b["t_windows"], b["pair_h"], b["pair_t"], b["scalars"])
        out = case.pairs.copy()
        out["model_logit"] = logits.detach().cpu().numpy().astype(np.float32)
        out["model_prob"] = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)
        frames.append(out)
    pred = pd.concat(frames, ignore_index=True)
    pred = normalize_pair_table(pred)
    return pred


def evaluate_predictions(pred: pd.DataFrame) -> dict:
    y = as_bool_float(pred["is_positive"]).to_numpy(int)
    p = pd.to_numeric(pred["model_prob"], errors="coerce").fillna(0.0).to_numpy(float)
    out = pair_metrics(y, p)
    out.update(rank_metrics(pred, "model_prob"))
    if "score" in pred.columns:
        out.update(rank_metrics(pred, "score"))
    return out


def train_one_split(
    train_cases: list[SequenceCase],
    val_cases: list[SequenceCase],
    args: argparse.Namespace,
    device: torch.device,
    progress_path: Path,
) -> tuple[pd.DataFrame, dict]:
    in_channels = int(train_cases[0].h_windows.shape[1])
    scalar_dim = int(train_cases[0].scalars.shape[1])
    model = StratigraphicSequenceAligner(
        in_channels=in_channels,
        scalar_dim=scalar_dim,
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)

    all_labels = np.concatenate([c.labels for c in train_cases])
    pos = max(float(all_labels.sum()), 1.0)
    neg = max(float(len(all_labels) - all_labels.sum()), 1.0)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_metric = math.inf
    best_pred: pd.DataFrame | None = None
    best_state = None
    patience = 0
    history = []
    rng = np.random.default_rng(args.seed)
    print(
        (
            f"[seq-aligner] start device={device} train_cases={len(train_cases)} "
            f"val_cases={len(val_cases)} train_pairs={sum(len(c.labels) for c in train_cases)} "
            f"val_pairs={sum(len(c.labels) for c in val_cases)} pos_rate={float(all_labels.mean()):.4f}"
        ),
        flush=True,
    )
    append_jsonl(
        progress_path,
        {
            "stage": "start",
            "device": str(device),
            "train_cases": int(len(train_cases)),
            "val_cases": int(len(val_cases)),
            "train_pairs": int(sum(len(c.labels) for c in train_cases)),
            "val_pairs": int(sum(len(c.labels) for c in val_cases)),
            "positive_rate": float(all_labels.mean()),
        },
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        losses = []
        order = rng.permutation(len(train_cases))
        opt.zero_grad(set_to_none=True)
        for step, idx in enumerate(order, start=1):
            case = train_cases[int(idx)]
            b = case_to_tensors(case, device)
            logits = model(b["h_windows"], b["t_windows"], b["pair_h"], b["pair_t"], b["scalars"])
            loss = (
                float(args.bce_weight) * bce(logits, b["labels"])
                + float(args.list_weight)
                * listwise_distance_loss(logits, b["pair_h"], b["labels"], b["abs_error"], args.target_tau_ft)
                + float(args.rank_weight) * hard_negative_rank_loss(logits, b["pair_h"], b["labels"], args.rank_margin)
            )
            (loss / max(int(args.grad_accum), 1)).backward()
            if step % max(int(args.grad_accum), 1) == 0 or step == len(order):
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
            losses.append(float(loss.detach().cpu()))

        pred = predict_cases(model, val_cases, device)
        met = evaluate_predictions(pred)
        metric = met.get("model_prob_top1_abs_tvt_error", np.nan)
        if not np.isfinite(metric):
            metric = -met.get("pair_ap", -np.inf)
        improved = bool(metric < best_metric)
        if improved:
            best_metric = float(metric)
            best_pred = pred.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        row = {
            "stage": "epoch",
            "epoch": int(epoch),
            "train_loss": float(np.mean(losses)) if losses else np.nan,
            "metric_top1_abs": float(met.get("model_prob_top1_abs_tvt_error", np.nan)),
            "pair_ap": float(met.get("pair_ap", np.nan)),
            "top1": float(met.get("model_prob_top1", np.nan)),
            "top3": float(met.get("model_prob_top3", np.nan)),
            "score_top1_abs": float(met.get("score_top1_abs_tvt_error", np.nan)),
            "improved": improved,
            "patience": int(patience),
            "epoch_seconds": float(time.perf_counter() - t0),
        }
        history.append(row)
        append_jsonl(progress_path, row)
        print(
            (
                f"[seq-aligner] epoch={epoch:03d}/{args.epochs:03d} "
                f"loss={row['train_loss']:.5f} ap={row['pair_ap']:.5f} "
                f"top1_abs={row['metric_top1_abs']:.2f} top1={row['top1']:.4f} "
                f"top3={row['top3']:.4f} best={best_metric:.2f} "
                f"patience={patience}/{args.patience} sec={row['epoch_seconds']:.1f}"
            ),
            flush=True,
        )
        if patience >= args.patience:
            print(f"[seq-aligner] early_stop epoch={epoch} best_metric={best_metric:.4f}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        best_pred = predict_cases(model, val_cases, device)
    assert best_pred is not None
    return best_pred, {"best_metric": float(best_metric), "history": history}


def split_cases(case_ids: list[str], val_frac: float, seed: int) -> tuple[list[str], list[str]]:
    ids = list(case_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * float(val_frac))))
    return sorted(ids[n_val:]), sorted(ids[:n_val])


def run_synthetic(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()

    case_ids = list(range(int(args.n_cases)))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(case_ids)
    n_val = max(1, int(round(len(case_ids) * args.val_frac)))
    val_ids = sorted(case_ids[:n_val])
    train_ids = sorted(case_ids[n_val:])

    train_pairs, h_train, t_train = build_synthetic_arrays(args, train_ids)
    val_pairs, h_val, t_val = build_synthetic_arrays(args, val_ids)
    train_cases, scaler, scalar_columns = build_sequence_cases(train_pairs, h_train, t_train, args.window_radius)
    val_cases, _, _ = build_sequence_cases(
        val_pairs,
        h_val,
        t_val,
        args.window_radius,
        scalar_columns=scalar_columns,
        scaler=scaler,
    )

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    pred, info = train_one_split(train_cases, val_cases, args, device, progress_path)
    summary = {
        "mode": "synthetic",
        "device": str(device),
        "n_train_cases": int(len(train_cases)),
        "n_val_cases": int(len(val_cases)),
        "n_train_pairs": int(sum(len(c.labels) for c in train_cases)),
        "n_val_pairs": int(len(pred)),
        **evaluate_predictions(pred),
        "train_info": info,
    }
    write_table(pred, args.out_dir / f"synthetic_val_sequence_predictions.{args.prediction_format}")
    (args.out_dir / "scalar_columns.json").write_text(json.dumps(scalar_columns, indent=2), encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def load_real_channels_for_wells(data_root: Path, well_ids: list[str], low_sigma: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    h_channels = {}
    t_channels = {}
    for well in well_ids:
        hp = data_root / "train" / f"{well}__horizontal_well.csv"
        tp = data_root / "train" / f"{well}__typewell.csv"
        if not hp.exists() or not tp.exists():
            continue
        h = load_horizontal_well(hp)
        tw = load_typewell(tp)
        if "GR" not in h.columns or "GR" not in tw.columns:
            continue
        h_channels[str(well)] = signal_channels(h["GR"].to_numpy(float), low_sigma)
        t_channels[str(well)] = signal_channels(tw["GR"].to_numpy(float), low_sigma)
    return h_channels, t_channels


def run_real_oof(args: argparse.Namespace) -> None:
    if args.train_pairs is None:
        raise ValueError("--train-pairs is required for real-oof")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()
    t_load = time.perf_counter()
    print(f"[seq-aligner] loading pairs from {args.train_pairs}", flush=True)
    pairs = normalize_pair_table(read_table(args.train_pairs))
    print(
        (
            f"[seq-aligner] loaded pairs rows={len(pairs)} wells={pairs['well_id'].nunique()} "
            f"seconds={time.perf_counter() - t_load:.1f}"
        ),
        flush=True,
    )
    if args.max_wells > 0:
        keep = sorted(pairs["well_id"].unique().tolist())[: args.max_wells]
        pairs = pairs[pairs["well_id"].isin(keep)].copy()
        print(f"[seq-aligner] filtered max_wells={args.max_wells} rows={len(pairs)} wells={pairs['well_id'].nunique()}", flush=True)
    wells = sorted(pairs["well_id"].unique().tolist())
    t_channels_load = time.perf_counter()
    print(f"[seq-aligner] loading GR channels wells={len(wells)}", flush=True)
    h_channels, t_channels = load_real_channels_for_wells(args.data_root, wells, args.low_sigma_channel)
    print(
        (
            f"[seq-aligner] loaded GR channels h={len(h_channels)} t={len(t_channels)} "
            f"seconds={time.perf_counter() - t_channels_load:.1f}"
        ),
        flush=True,
    )
    pairs = pairs[pairs["case_id"].isin(h_channels.keys()) & pairs["case_id"].isin(t_channels.keys())].copy()
    wells = sorted(pairs["well_id"].unique().tolist())
    n_splits = min(args.folds, len(wells))
    if n_splits < 2:
        raise ValueError("Need at least two wells for OOF")

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_frames = []
    fold_rows = []
    groups = pairs["well_id"].to_numpy(str)
    print(f"[seq-aligner] real-oof wells={len(wells)} pairs={len(pairs)} folds={n_splits} device={device}", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(GroupKFold(n_splits=n_splits).split(pairs, pairs["is_positive"], groups=groups)):
        t0 = time.perf_counter()
        tr_pairs = pairs.iloc[tr_idx].copy()
        va_pairs = pairs.iloc[va_idx].copy()
        print(
            (
                f"[seq-aligner] prepare fold={fold} train_rows={len(tr_pairs)} "
                f"val_rows={len(va_pairs)} train_wells={tr_pairs['well_id'].nunique()} "
                f"val_wells={va_pairs['well_id'].nunique()}"
            ),
            flush=True,
        )
        t_prepare = time.perf_counter()
        tr_cases, scaler, scalar_columns = build_sequence_cases(tr_pairs, h_channels, t_channels, args.window_radius)
        va_cases, _, _ = build_sequence_cases(
            va_pairs,
            h_channels,
            t_channels,
            args.window_radius,
            scalar_columns=scalar_columns,
            scaler=scaler,
        )
        print(
            (
                f"[seq-aligner] prepared fold={fold} train_cases={len(tr_cases)} "
                f"val_cases={len(va_cases)} train_pairs={sum(len(c.labels) for c in tr_cases)} "
                f"val_pairs={sum(len(c.labels) for c in va_cases)} "
                f"seconds={time.perf_counter() - t_prepare:.1f}"
            ),
            flush=True,
        )
        pred, info = train_one_split(tr_cases, va_cases, args, device, progress_path)
        pred["fold"] = int(fold)
        out_frames.append(pred)
        row = {"fold": int(fold), "fold_seconds": float(time.perf_counter() - t0), **evaluate_predictions(pred)}
        row["best_metric"] = float(info["best_metric"])
        fold_rows.append(row)
        pd.DataFrame(fold_rows).to_csv(args.out_dir / "real_oof_fold_metrics_partial.csv", index=False)
        print(
            (
                f"[seq-aligner] fold_done fold={fold} top1_abs={row.get('model_prob_top1_abs_tvt_error', np.nan):.2f} "
                f"top1={row.get('model_prob_top1', np.nan):.4f} sec={row['fold_seconds']:.1f}"
            ),
            flush=True,
        )

    pred_df = pd.concat(out_frames, ignore_index=True)
    summary = {
        "mode": "real-oof",
        "device": str(device),
        "n_wells": int(pred_df["well_id"].nunique()),
        "n_pairs": int(len(pred_df)),
        **evaluate_predictions(pred_df),
        "folds": fold_rows,
    }
    write_table(pred_df, args.out_dir / f"real_oof_sequence_predictions.{args.prediction_format}")
    pd.DataFrame(fold_rows).to_csv(args.out_dir / "real_oof_fold_metrics.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real-oof"], default="synthetic")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--train-pairs", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=CFG.SEED)
    ap.add_argument("--device", default="auto")

    # Synthetic/EventListener candidate generation parameters.
    ap.add_argument("--n-cases", type=int, default=64)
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

    # Training.
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--bce-weight", type=float, default=0.20)
    ap.add_argument("--list-weight", type=float, default=1.00)
    ap.add_argument("--rank-weight", type=float, default=0.10)
    ap.add_argument("--target-tau-ft", type=float, default=18.0)
    ap.add_argument("--rank-margin", type=float, default=0.35)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--prediction-format", choices=["csv", "npz"], default="npz")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if args.mode == "synthetic":
        run_synthetic(args)
    else:
        run_real_oof(args)


if __name__ == "__main__":
    main()
