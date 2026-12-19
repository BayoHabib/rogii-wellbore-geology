#!/usr/bin/env python3
"""Neural event-pair matcher for horizontal/typewell GR correspondence.

This is the representation-learning replacement for hand-tuned event-pair
weights.  It learns whether a horizontal GR event corresponds to a candidate
typewell GR event from local windows plus scalar QC/geometry features.

The first validation target is synthetic data; real OOF is available but should
only be trusted after the synthetic benchmark is healthy.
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
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import average_precision_score, roc_auc_score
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

from experiments.run_event_correspondence_filter_cascade import (  # noqa: E402
    build_pair_table,
    detect_case_events,
    make_synthetic_case,
)
from experiments.run_event_correspondence_scorer import (  # noqa: E402
    BASE_NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    add_derived_features,
    as_bool_float,
)
from rogii.config import CFG  # noqa: E402
from rogii.gr_signal_processing import interpolate_internal  # noqa: E402
from rogii.io import load_horizontal_well, load_typewell  # noqa: E402
from rogii.table_store import read_table, write_table  # noqa: E402


def robust_z(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    y = np.asarray(x, dtype=float)
    out = np.zeros(len(y), dtype=np.float32)
    m = np.isfinite(y)
    if int(m.sum()) < 3:
        return out
    med = float(np.nanmedian(y[m]))
    mad = float(np.nanmedian(np.abs(y[m] - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale <= eps:
        scale = float(np.nanstd(y[m]))
    if not np.isfinite(scale) or scale <= eps:
        return out
    out[m] = ((y[m] - med) / scale).astype(np.float32)
    return out


def signal_channels(gr: np.ndarray, low_sigma: float) -> np.ndarray:
    raw = np.asarray(gr, dtype=float)
    sig = interpolate_internal(raw)
    x = sig.imputed.astype(float)
    raw_z = robust_z(x)
    low = gaussian_filter1d(raw_z, sigma=float(low_sigma), mode="nearest")
    high = raw_z - low
    d1 = robust_z(np.gradient(raw_z))
    observed = (~sig.missing_mask).astype(np.float32)
    return np.column_stack([raw_z, d1, low, high, observed]).astype(np.float32)


def extract_window(channels: np.ndarray, center: int, radius: int) -> np.ndarray:
    c = np.asarray(channels, dtype=np.float32)
    offsets = np.arange(-int(radius), int(radius) + 1, dtype=int)
    idx = np.clip(int(center) + offsets, 0, len(c) - 1)
    # Return [C, L] for Conv1d.
    return c[idx].T.astype(np.float32)


def build_scalar_matrix(df: pd.DataFrame, columns: list[str] | None = None) -> tuple[np.ndarray, list[str]]:
    work = add_derived_features(df)
    numeric = BASE_NUMERIC_FEATURES + [
        "tvt_rel_band",
        "band_edge_distance",
        "conf_product",
        "conf_min",
        "risk_max_nan",
        "risk_max_gap",
        "risk_max_plateau",
        "corr_mean",
        "corr_min",
    ]
    numeric = [c for c in numeric if c in work.columns]
    x_num = pd.DataFrame(index=work.index)
    for c in numeric:
        x_num[c] = pd.to_numeric(work[c], errors="coerce")
    cats = []
    for c in CATEGORICAL_FEATURES:
        if c in work.columns:
            cats.append(pd.get_dummies(work[c].fillna("NA").astype(str), prefix=c, dtype=float))
    x = pd.concat([x_num] + cats, axis=1) if cats else x_num
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if columns is None:
        columns = sorted(x.columns.tolist())
    x = x.reindex(columns=columns, fill_value=0.0)
    return x.to_numpy(np.float32), columns


@dataclass
class PairArrays:
    pairs: pd.DataFrame
    h_windows: np.ndarray
    t_windows: np.ndarray
    scalars: np.ndarray
    labels: np.ndarray
    event_codes: np.ndarray
    scalar_columns: list[str]


def prepare_arrays_from_pairs(
    pairs: pd.DataFrame,
    h_channel_by_case: dict[str, np.ndarray],
    t_channel_by_case: dict[str, np.ndarray],
    radius: int,
    scalar_columns: list[str] | None = None,
    scaler: StandardScaler | None = None,
) -> tuple[PairArrays, StandardScaler]:
    if len(pairs) == 0:
        raise ValueError("No pairs to prepare")
    df = pairs.copy().reset_index(drop=True)
    scalar_raw, scalar_columns = build_scalar_matrix(df, scalar_columns)
    if scaler is None:
        scaler = StandardScaler()
        scalars = scaler.fit_transform(scalar_raw).astype(np.float32)
    else:
        scalars = scaler.transform(scalar_raw).astype(np.float32)

    h_windows = np.empty((len(df), 5, 2 * int(radius) + 1), dtype=np.float32)
    t_windows = np.empty_like(h_windows)
    case_ids = df["case_id"].astype(str).to_numpy()
    h_idx = pd.to_numeric(df["h_index"], errors="coerce").fillna(0).to_numpy(int)
    t_idx = pd.to_numeric(df["t_index"], errors="coerce").fillna(0).to_numpy(int)
    for i, cid in enumerate(case_ids):
        h_windows[i] = extract_window(h_channel_by_case[cid], int(h_idx[i]), radius)
        t_windows[i] = extract_window(t_channel_by_case[cid], int(t_idx[i]), radius)

    y = as_bool_float(df["is_positive"]).to_numpy(np.float32)
    event_keys = (df["case_id"].astype(str) + "::" + df["h_event_id"].astype(str)).astype("category")
    event_codes = event_keys.cat.codes.to_numpy(np.int64)
    return (
        PairArrays(
            pairs=df,
            h_windows=h_windows,
            t_windows=t_windows,
            scalars=scalars,
            labels=y,
            event_codes=event_codes,
            scalar_columns=scalar_columns,
        ),
        scaler,
    )


class PairDataset(Dataset):
    def __init__(self, arr: PairArrays):
        self.arr = arr

    def __len__(self) -> int:
        return len(self.arr.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "h": torch.from_numpy(self.arr.h_windows[idx]),
            "t": torch.from_numpy(self.arr.t_windows[idx]),
            "s": torch.from_numpy(self.arr.scalars[idx]),
            "y": torch.tensor(self.arr.labels[idx], dtype=torch.float32),
            "event": torch.tensor(self.arr.event_codes[idx], dtype=torch.long),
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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, C, L]
        z = self.net(x)
        seq = z.transpose(1, 2)  # [B, L, H]
        avg = z.mean(dim=-1)
        mx = z.max(dim=-1).values
        return seq, torch.cat([avg, mx], dim=1)


class EventPairMatcher(nn.Module):
    def __init__(
        self,
        in_channels: int,
        scalar_dim: int,
        hidden: int = 64,
        heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.encoder = ConvWindowEncoder(in_channels, hidden, dropout)
        self.attn = nn.MultiheadAttention(hidden, num_heads=heads, dropout=dropout, batch_first=True)
        fusion_dim = 2 * hidden * 4 + 2 * hidden * 2 + scalar_dim
        self.mlp = nn.Sequential(
            nn.Linear(fusion_dim, hidden * 4),
            nn.LayerNorm(hidden * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 4, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, h: torch.Tensor, t: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        h_seq, h_pool = self.encoder(h)
        t_seq, t_pool = self.encoder(t)
        h_ctx, _ = self.attn(h_seq, t_seq, t_seq, need_weights=False)
        t_ctx, _ = self.attn(t_seq, h_seq, h_seq, need_weights=False)
        h_ctx_pool = torch.cat([h_ctx.mean(dim=1), h_ctx.max(dim=1).values], dim=1)
        t_ctx_pool = torch.cat([t_ctx.mean(dim=1), t_ctx.max(dim=1).values], dim=1)
        pair = torch.cat(
            [
                h_pool,
                t_pool,
                torch.abs(h_pool - t_pool),
                h_pool * t_pool,
                h_ctx_pool,
                t_ctx_pool,
                scalars,
            ],
            dim=1,
        )
        return self.mlp(pair).squeeze(1)


def ranking_loss(logits: torch.Tensor, labels: torch.Tensor, event_codes: torch.Tensor, margin: float) -> torch.Tensor:
    losses = []
    for code in event_codes.unique():
        m = event_codes == code
        if int(m.sum()) < 2:
            continue
        l = labels[m]
        z = logits[m]
        pos = z[l > 0.5]
        neg = z[l <= 0.5]
        if len(pos) == 0 or len(neg) == 0:
            continue
        # Use hardest positive and hardest negatives in the mini-batch.
        p = pos.min()
        n = neg.max()
        losses.append(torch.relu(torch.tensor(float(margin), device=logits.device) - p + n))
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def rank_metrics(df: pd.DataFrame, score_col: str) -> dict:
    rows = []
    for event_key, g in df.groupby("event_key", sort=False):
        if int(g["is_positive"].sum()) == 0:
            continue
        gg = g.sort_values(score_col, ascending=False).reset_index(drop=True)
        pos_idx = np.flatnonzero(gg["is_positive"].to_numpy(int) == 1)
        if len(pos_idx) == 0:
            continue
        rank = int(pos_idx[0]) + 1
        rows.append(
            {
                "rank": rank,
                "top1": float(rank <= 1),
                "top3": float(rank <= 3),
                "top5": float(rank <= 5),
                "top1_abs_tvt_error": float(pd.to_numeric(gg.loc[0, "abs_tvt_error"], errors="coerce"))
                if "abs_tvt_error" in gg.columns
                else np.nan,
                "best_abs_tvt_error": float(pd.to_numeric(gg["abs_tvt_error"], errors="coerce").min())
                if "abs_tvt_error" in gg.columns
                else np.nan,
            }
        )
    d = pd.DataFrame(rows)
    if len(d) == 0:
        return {
            f"{score_col}_events": 0,
            f"{score_col}_top1": np.nan,
            f"{score_col}_top3": np.nan,
            f"{score_col}_top5": np.nan,
            f"{score_col}_mean_rank": np.nan,
            f"{score_col}_top1_abs_tvt_error": np.nan,
        }
    return {
        f"{score_col}_events": int(len(d)),
        f"{score_col}_top1": float(d["top1"].mean()),
        f"{score_col}_top3": float(d["top3"].mean()),
        f"{score_col}_top5": float(d["top5"].mean()),
        f"{score_col}_mean_rank": float(d["rank"].mean()),
        f"{score_col}_median_rank": float(d["rank"].median()),
        f"{score_col}_top1_abs_tvt_error": float(d["top1_abs_tvt_error"].mean()),
        f"{score_col}_oracle_abs_tvt_error": float(d["best_abs_tvt_error"].mean()),
    }


def pair_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    out = {"pair_ap": np.nan, "pair_auc": np.nan}
    if len(np.unique(y.astype(int))) > 1:
        out["pair_ap"] = float(average_precision_score(y, p))
        out["pair_auc"] = float(roc_auc_score(y, p))
    return out


def append_jsonl(path: Path | None, record: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def compact_history_rows(fold_rows: list[dict]) -> list[dict]:
    rows = []
    for row in fold_rows:
        rows.append({k: v for k, v in row.items() if k != "history"})
    return rows


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds = []
    labels = []
    for batch in loader:
        h = batch["h"].to(device)
        t = batch["t"].to(device)
        s = batch["s"].to(device)
        logits = model(h, t, s)
        preds.append(torch.sigmoid(logits).detach().cpu().numpy())
        labels.append(batch["y"].numpy())
    return np.concatenate(preds), np.concatenate(labels)


def train_one_split(
    train_arr: PairArrays,
    val_arr: PairArrays,
    args: argparse.Namespace,
    device: torch.device,
    fold: int | None = None,
    progress_path: Path | None = None,
) -> tuple[np.ndarray, dict]:
    train_loader = DataLoader(PairDataset(train_arr), batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(PairDataset(val_arr), batch_size=args.batch_size_eval, shuffle=False, num_workers=0)
    model = EventPairMatcher(
        in_channels=train_arr.h_windows.shape[1],
        scalar_dim=train_arr.scalars.shape[1],
        hidden=args.hidden,
        heads=args.heads,
        dropout=args.dropout,
    ).to(device)
    y_train = train_arr.labels
    pos = max(float(y_train.sum()), 1.0)
    neg = max(float(len(y_train) - y_train.sum()), 1.0)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_ap = -np.inf
    best_pred = None
    best_state = None
    patience = 0
    history = []
    fold_label = "synthetic" if fold is None else f"fold={fold}"
    print(
        (
            f"[matcher] start {fold_label} device={device} "
            f"train_pairs={len(train_arr.labels)} val_pairs={len(val_arr.labels)} "
            f"train_pos={float(np.mean(train_arr.labels)):.4f} val_pos={float(np.mean(val_arr.labels)):.4f} "
            f"batch={args.batch_size}/{args.batch_size_eval} epochs={args.epochs} patience={args.patience}"
        ),
        flush=True,
    )
    append_jsonl(
        progress_path,
        {
            "stage": "fold_start",
            "fold": fold,
            "device": str(device),
            "train_pairs": int(len(train_arr.labels)),
            "val_pairs": int(len(val_arr.labels)),
            "train_positive_rate": float(np.mean(train_arr.labels)),
            "val_positive_rate": float(np.mean(val_arr.labels)),
            "epochs": int(args.epochs),
            "patience": int(args.patience),
            "batch_size": int(args.batch_size),
            "batch_size_eval": int(args.batch_size_eval),
        },
    )

    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.perf_counter()
        model.train()
        losses = []
        for batch in train_loader:
            h = batch["h"].to(device)
            t = batch["t"].to(device)
            s = batch["s"].to(device)
            y = batch["y"].to(device)
            event = batch["event"].to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(h, t, s)
            loss = bce(logits, y) + float(args.rank_weight) * ranking_loss(logits, y, event, args.rank_margin)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        val_pred, val_y = predict(model, val_loader, device)
        met = pair_metrics(val_y, val_pred)
        rank_met = {}
        if args.progress_rank_metrics:
            val_rank_df = val_arr.pairs.copy()
            val_rank_df["model_prob"] = val_pred
            rank_met = rank_metrics(val_rank_df, "model_prob")
        ap = met["pair_ap"] if np.isfinite(met["pair_ap"]) else -np.inf
        train_loss = float(np.mean(losses)) if len(losses) else np.nan
        improved = bool(ap > best_ap)
        record = {
            "stage": "epoch",
            "fold": fold,
            "epoch": int(epoch),
            "train_loss": train_loss,
            **met,
            **rank_met,
            "best_pair_ap_before": float(best_ap) if np.isfinite(best_ap) else None,
            "improved": improved,
            "patience_used": int(patience),
            "epoch_seconds": float(time.perf_counter() - epoch_t0),
        }
        history.append(record)
        if ap > best_ap:
            best_ap = ap
            best_pred = val_pred
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        record["best_pair_ap_after"] = float(best_ap) if np.isfinite(best_ap) else None
        record["patience_after"] = int(patience)
        append_jsonl(progress_path, record)
        msg = (
            f"[matcher] {fold_label} epoch={epoch:03d}/{args.epochs:03d} "
            f"loss={train_loss:.5f} ap={met['pair_ap']:.5f} auc={met['pair_auc']:.5f} "
            f"best_ap={best_ap:.5f} patience={patience}/{args.patience} "
            f"sec={record['epoch_seconds']:.1f}"
        )
        if rank_met:
            msg += (
                f" top1={rank_met.get('model_prob_top1', np.nan):.4f}"
                f" top3={rank_met.get('model_prob_top3', np.nan):.4f}"
                f" top5={rank_met.get('model_prob_top5', np.nan):.4f}"
                f" top1_abs={rank_met.get('model_prob_top1_abs_tvt_error', np.nan):.2f}"
            )
        print(msg, flush=True)
        if patience >= args.patience:
            append_jsonl(progress_path, {"stage": "early_stop", "fold": fold, "epoch": int(epoch), "best_pair_ap": float(best_ap)})
            print(f"[matcher] early_stop {fold_label} epoch={epoch} best_ap={best_ap:.5f}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        best_pred, _ = predict(model, val_loader, device)
    append_jsonl(progress_path, {"stage": "fold_end", "fold": fold, "best_pair_ap": float(best_ap), "epochs": len(history)})
    print(f"[matcher] end {fold_label} best_ap={best_ap:.5f} epochs={len(history)}", flush=True)
    return np.asarray(best_pred, dtype=np.float32), {"best_pair_ap": float(best_ap), "epochs": len(history), "history": history}


def build_synthetic_arrays(args: argparse.Namespace, case_ids: list[int]) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, np.ndarray]]:
    pair_frames = []
    h_channels = {}
    t_channels = {}
    for case_id in case_ids:
        rng = np.random.default_rng(int(args.seed) + 1009 * int(case_id))
        case = make_synthetic_case(args, case_id, rng)
        h_events, _, t_events, _ = detect_case_events(case.horizontal_gr, case.md, case.typewell_gr, case.tvt_grid, args)
        pairs = build_pair_table(
            case_id=case.case_id,
            h_events=h_events,
            t_events=t_events,
            h_signal=case.horizontal_gr,
            t_signal=case.typewell_gr,
            h_axis=case.md,
            t_axis=case.tvt_grid,
            coarse_min=case.coarse_min,
            coarse_max=case.coarse_max,
            args=args,
            true_tvt=case.true_tvt,
        )
        if len(pairs):
            pairs["well_id"] = str(case_id)
            pairs["event_key"] = pairs["case_id"].astype(str) + "::" + pairs["h_event_id"].astype(str)
            pair_frames.append(pairs)
            cid = str(case.case_id)
            h_channels[cid] = signal_channels(case.horizontal_gr, args.low_sigma_channel)
            t_channels[cid] = signal_channels(case.typewell_gr, args.low_sigma_channel)
    if not pair_frames:
        raise RuntimeError("No synthetic pair frames generated")
    return pd.concat(pair_frames, ignore_index=True), h_channels, t_channels


def run_synthetic(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()
    case_ids = list(range(int(args.n_cases)))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(case_ids)
    n_val = max(1, int(round(len(case_ids) * args.val_frac)))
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
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    val_pred, train_info = train_one_split(train_arr, val_arr, args, device, fold=None, progress_path=progress_path)
    out = val_arr.pairs.copy()
    out["model_prob"] = val_pred
    out["is_positive"] = as_bool_float(out["is_positive"]).astype(int)
    out["event_key"] = out["case_id"].astype(str) + "::" + out["h_event_id"].astype(str)

    summary = {
        "mode": "synthetic",
        "device": str(device),
        "n_train_pairs": int(len(train_arr.labels)),
        "n_val_pairs": int(len(val_arr.labels)),
        "positive_rate_train": float(np.mean(train_arr.labels)),
        "positive_rate_val": float(np.mean(val_arr.labels)),
        **pair_metrics(out["is_positive"].to_numpy(int), out["model_prob"].to_numpy(float)),
        **rank_metrics(out, "model_prob"),
        **rank_metrics(out, "score"),
        "train_info": train_info,
    }
    write_table(out, args.out_dir / f"synthetic_val_pair_predictions.{args.prediction_format}")
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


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
        keep = sorted(pairs["well_id"].unique().tolist())[: args.max_wells]
        pairs = pairs[pairs["well_id"].isin(keep)].copy()
    pairs["event_key"] = pairs["case_id"].astype(str) + "::" + pairs["h_event_id"].astype(str)
    wells = sorted(pairs["well_id"].unique().tolist())
    n_splits = min(args.folds, len(wells))
    if n_splits < 2:
        raise ValueError("Need at least two wells for real OOF")

    h_channels, t_channels = load_real_channels_for_wells(args.data_root, wells)
    pairs = pairs[pairs["case_id"].isin(h_channels.keys()) & pairs["case_id"].isin(t_channels.keys())].copy()
    groups = pairs["well_id"].to_numpy(str)
    oof = np.full(len(pairs), np.nan, dtype=np.float32)
    fold_rows = []
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(
        (
            f"[matcher] real-oof setup device={device} wells={len(wells)} folds={n_splits} "
            f"pairs={len(pairs)} positive_rate={float(pairs['is_positive'].mean()):.4f} "
            f"out_dir={args.out_dir}"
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
            "positive_rate": float(pairs["is_positive"].mean()),
            "out_dir": str(args.out_dir),
        },
    )

    for fold, (tr_idx, va_idx) in enumerate(GroupKFold(n_splits=n_splits).split(pairs, pairs["is_positive"], groups=groups)):
        fold_t0 = time.perf_counter()
        tr_pairs = pairs.iloc[tr_idx].copy()
        va_pairs = pairs.iloc[va_idx].copy()
        tr_fit_pairs = sample_training_pairs(tr_pairs, args.max_negatives_per_event, args.seed + fold)
        print(
            (
                f"[matcher] prepare fold={fold} train_pairs={len(tr_pairs)} "
                f"sampled_train_pairs={len(tr_fit_pairs)} val_pairs={len(va_pairs)} "
                f"val_wells={va_pairs['well_id'].nunique()}"
            ),
            flush=True,
        )
        tr_arr, scaler = prepare_arrays_from_pairs(tr_fit_pairs, h_channels, t_channels, args.window_radius)
        va_arr, _ = prepare_arrays_from_pairs(
            va_pairs,
            h_channels,
            t_channels,
            args.window_radius,
            scalar_columns=tr_arr.scalar_columns,
            scaler=scaler,
        )
        pred, info = train_one_split(tr_arr, va_arr, args, device, fold=fold, progress_path=progress_path)
        oof[va_idx] = pred
        d = va_pairs.copy()
        d["model_prob"] = pred
        row = {"fold": fold, "n_pairs": int(len(d)), "positive_rate": float(d["is_positive"].mean()), **info}
        row.update(pair_metrics(d["is_positive"].to_numpy(int), d["model_prob"].to_numpy(float)))
        row.update(rank_metrics(d, "model_prob"))
        row.update(rank_metrics(d, "score"))
        row["fold_seconds"] = float(time.perf_counter() - fold_t0)
        fold_rows.append(row)
        pd.DataFrame(compact_history_rows(fold_rows)).to_csv(args.out_dir / "real_oof_fold_metrics_partial.csv", index=False)
        partial = {
            "mode": "real-oof",
            "device": str(device),
            "completed_folds": int(len(fold_rows)),
            "total_folds": int(n_splits),
            "last_fold": int(fold),
            "last_fold_best_pair_ap": float(info["best_pair_ap"]),
            "last_fold_seconds": float(row["fold_seconds"]),
        }
        with open(args.out_dir / "summary_partial.json", "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=2)
        append_jsonl(progress_path, {"stage": "fold_metrics", **partial})
        print(
            (
                f"[matcher] fold_done fold={fold} best_ap={info['best_pair_ap']:.5f} "
                f"top1={row.get('model_prob_top1', np.nan):.4f} "
                f"top3={row.get('model_prob_top3', np.nan):.4f} "
                f"top5={row.get('model_prob_top5', np.nan):.4f} "
                f"sec={row['fold_seconds']:.1f}"
            ),
            flush=True,
        )

    pred_df = pairs.copy()
    pred_df["model_prob"] = oof
    summary = {
        "mode": "real-oof",
        "device": str(device),
        "n_pairs": int(len(pred_df)),
        "n_wells": int(pred_df["well_id"].nunique()),
        "positive_rate": float(pred_df["is_positive"].mean()),
        **pair_metrics(pred_df["is_positive"].to_numpy(int), pred_df["model_prob"].to_numpy(float)),
        **rank_metrics(pred_df, "model_prob"),
        **rank_metrics(pred_df, "score"),
        "folds": compact_history_rows(fold_rows),
    }
    write_table(pred_df, args.out_dir / f"real_oof_pair_predictions.{args.prediction_format}")
    pd.DataFrame(compact_history_rows(fold_rows)).to_csv(args.out_dir / "real_oof_fold_metrics.csv", index=False)
    with open(args.out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    append_jsonl(progress_path, {"stage": "run_end", "summary": {k: v for k, v in summary.items() if k != "folds"}})
    print(json.dumps(summary, indent=2), flush=True)


def sample_training_pairs(df: pd.DataFrame, max_negatives_per_event: int, seed: int) -> pd.DataFrame:
    if int(max_negatives_per_event) <= 0 or len(df) == 0:
        return df.copy()
    rng = np.random.default_rng(int(seed))
    frames = []
    for _, g in df.groupby("event_key", sort=False):
        pos = g[g["is_positive"].astype(int) == 1]
        neg = g[g["is_positive"].astype(int) == 0]
        if len(neg) > int(max_negatives_per_event):
            # Keep hard aliases first, then add stochastic variety if needed.
            hard = neg.sort_values("score", ascending=False).head(int(max_negatives_per_event))
            if len(hard) < int(max_negatives_per_event):
                rest = neg.drop(index=hard.index)
                take = min(int(max_negatives_per_event) - len(hard), len(rest))
                extra = rest.iloc[rng.choice(len(rest), size=take, replace=False)] if take > 0 else rest.iloc[:0]
                neg_keep = pd.concat([hard, extra], ignore_index=False)
            else:
                neg_keep = hard
        else:
            neg_keep = neg
        frames.append(pd.concat([pos, neg_keep], ignore_index=False))
    return pd.concat(frames, ignore_index=False).sample(frac=1.0, random_state=int(seed)).reset_index(drop=True)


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

    # Training parameters.
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--batch-size-eval", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--rank-weight", type=float, default=0.15)
    ap.add_argument("--rank-margin", type=float, default=0.4)
    ap.add_argument("--grad-clip", type=float, default=2.0)
    ap.add_argument("--max-negatives-per-event", type=int, default=0)
    ap.add_argument("--prediction-format", choices=["csv", "npz"], default="csv")
    ap.add_argument("--progress-rank-metrics", action=argparse.BooleanOptionalAction, default=True)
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
