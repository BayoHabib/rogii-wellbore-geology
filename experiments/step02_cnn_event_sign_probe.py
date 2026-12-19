"""Step 02: CNN probe for Vsh-event sign detectability.

This is deliberately not a TVT predictor.  It tests one question:

    Can a small 1D CNN infer the sign of d(TVT-anchor) around Vsh event
    segments from deployable GR/Vsh texture channels alone?

The script reuses Step01's Vsh event segmentation, then builds fixed windows
around each segment midpoint.  Inputs contain no future TVT and no delta TVT.
Labels are diagnostic targets from train truth:

    y_sign = 1 if d(TVT-anchor) > eps else 0 if < -eps

The result is a probe.  If this cannot beat simple baselines, a deeper TVT
model should not be expected to discover the phase logic by itself.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from step01_visual_vsh_tvt_event_audit import (
    CFG as Step01CFG,
    add_segment_state_and_amplitude,
    build_event_segments,
    choose_wells,
    topology_cfg,
)
from analyze_anchor_topology_events import assign_nearest_landmarks, build_sequence, build_topology_landmarks, build_vsh_events, landmark_coverage
from analyze_vsh_relative_anchor import CFG as VshCFG
from analyze_vsh_relative_anchor import analyze_well


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/step02_cnn_event_sign_probe"
    wells: str = "auto"
    seed: int = 42
    window_rows: int = 129
    min_abs_d_delta_ft: float = 0.05
    batch_size: int = 64
    epochs: int = 20
    n_folds: int = 5
    max_wells: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    hidden: int = 48
    vsh_smooth_half_width_md: float = 4.0
    gr_smooth_half_width_md: float = 4.0
    delta_smooth_half_width_md: float = 25.0
    min_vsh_event_separation_md: float = 5.0
    near_anchor_eps_ft: float = 2.0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.nanstd(x))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return ((x - med) / scale).astype(np.float32)


def build_step01_cfg(cfg: CFG, wells: str) -> Step01CFG:
    return Step01CFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=wells,
        vsh_smooth_half_width_md=cfg.vsh_smooth_half_width_md,
        gr_smooth_half_width_md=cfg.gr_smooth_half_width_md,
        delta_smooth_half_width_md=cfg.delta_smooth_half_width_md,
        min_vsh_event_separation_md=cfg.min_vsh_event_separation_md,
        near_anchor_eps_ft=cfg.near_anchor_eps_ft,
    )


def prepare_well_examples(well: str, cfg: CFG) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    step_cfg = build_step01_cfg(cfg, well)
    vsh_cfg = VshCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=well,
    )
    points, vsh_summary = analyze_well(well, vsh_cfg)
    top_cfg = topology_cfg(step_cfg)
    seq = build_sequence(points, vsh_summary, top_cfg)
    landmarks = build_topology_landmarks(seq, top_cfg)
    events = build_vsh_events(seq, vsh_summary, top_cfg)
    events = assign_nearest_landmarks(events, landmarks, float(step_cfg.match_window_md))
    _ = landmark_coverage(landmarks, events)
    segments = add_segment_state_and_amplitude(build_event_segments(events), step_cfg)
    if segments.empty:
        return np.empty((0, 7, cfg.window_rows), np.float32), np.empty((0,), np.int64), segments

    md = seq["MD"].to_numpy(float)
    gr = seq["GR_smooth"].to_numpy(float)
    vsh = seq["Vsh_smooth"].to_numpy(float)
    dgr = np.gradient(gr, md)
    dvsh = np.gradient(vsh, md)
    anchor_md = float(vsh_summary["anchor_md"])
    md_rel = (md - anchor_md) / max(1.0, float(np.nanmax(md) - anchor_md))
    peak_mask = np.zeros(len(seq), dtype=np.float32)
    trough_mask = np.zeros(len(seq), dtype=np.float32)
    event_amp = np.zeros(len(seq), dtype=np.float32)
    if len(events):
        ev = events.sort_values("MD").reset_index(drop=True)
        for i, row in ev.iterrows():
            j = int(np.argmin(np.abs(md - float(row["MD"]))))
            if str(row["event_type"]) == "peak":
                peak_mask[j] = 1.0
            elif str(row["event_type"]) == "trough":
                trough_mask[j] = 1.0
            if 0 < i < len(ev) - 1:
                prev_v = float(ev.iloc[i - 1]["Vsh_smooth"])
                next_v = float(ev.iloc[i + 1]["Vsh_smooth"])
                event_amp[j] = float(max(abs(float(row["Vsh_smooth"]) - prev_v), abs(float(row["Vsh_smooth"]) - next_v)))

    channels = np.stack(
        [
            robust_z(gr),
            robust_z(vsh),
            robust_z(dgr),
            robust_z(dvsh),
            peak_mask,
            trough_mask,
            robust_z(event_amp),
            md_rel.astype(np.float32),
        ],
        axis=0,
    )

    half = int(cfg.window_rows // 2)
    xs: list[np.ndarray] = []
    ys: list[int] = []
    kept_rows: list[dict[str, Any]] = []
    for _, seg in segments.iterrows():
        d = float(seg["d_delta_smooth"])
        if not np.isfinite(d) or abs(d) < float(cfg.min_abs_d_delta_ft):
            continue
        center = int(np.argmin(np.abs(md - float(seg["MD_mid"]))))
        left = center - half
        right = center + half + 1
        pad_l = max(0, -left)
        pad_r = max(0, right - len(md))
        sl = channels[:, max(0, left) : min(len(md), right)]
        if pad_l or pad_r:
            sl = np.pad(sl, ((0, 0), (pad_l, pad_r)), mode="edge")
        if sl.shape[1] != cfg.window_rows:
            continue
        xs.append(sl.astype(np.float32))
        ys.append(1 if d > 0.0 else 0)
        row = seg.to_dict()
        row["well"] = well
        row["label_up"] = int(d > 0.0)
        kept_rows.append(row)

    if not xs:
        return np.empty((0, channels.shape[0], cfg.window_rows), np.float32), np.empty((0,), np.int64), pd.DataFrame(kept_rows)
    return np.stack(xs), np.asarray(ys, dtype=np.int64), pd.DataFrame(kept_rows)


class EventWindowDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        # This local environment may pair torch built against NumPy 1.x with
        # NumPy 2.x.  Avoid torch.from_numpy so the probe remains runnable.
        self.x = torch.tensor(x.astype(np.float32).tolist(), dtype=torch.float32)
        self.y = torch.tensor(y.astype(np.int64).tolist(), dtype=torch.long)

    def __len__(self) -> int:
        return int(len(self.y))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class SmallEventCNN(nn.Module):
    def __init__(self, in_ch: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=7, padding=3),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=4, dilation=2),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=8, dilation=4),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x).squeeze(-1)
        return self.head(z)


def make_group_folds(wells: np.ndarray, n_folds: int, seed: int) -> list[tuple[int, np.ndarray, np.ndarray, list[str]]]:
    unique = np.asarray(list(dict.fromkeys(wells.tolist())), dtype=object)
    if len(unique) == 0:
        return []
    if int(n_folds) <= 0 or int(n_folds) >= len(unique):
        folds = []
        for i, w in enumerate(unique):
            val_wells = np.asarray([w], dtype=object)
            val_mask = np.isin(wells, val_wells)
            folds.append((i, ~val_mask, val_mask, [str(w)]))
        return folds
    rng = np.random.default_rng(int(seed))
    shuffled = unique.copy()
    rng.shuffle(shuffled)
    buckets = [list() for _ in range(int(n_folds))]
    for i, w in enumerate(shuffled):
        buckets[i % int(n_folds)].append(str(w))
    folds = []
    for fold, val_wells in enumerate(buckets):
        val_mask = np.isin(wells, np.asarray(val_wells, dtype=object))
        folds.append((fold, ~val_mask, val_mask, val_wells))
    return folds


def train_probe(x: np.ndarray, y: np.ndarray, wells: np.ndarray, cfg: CFG) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    pred_rows = []
    device = torch.device(cfg.device)
    for fold, train_mask, val_mask, val_wells in make_group_folds(wells, cfg.n_folds, cfg.seed):
        if int(train_mask.sum()) < 20 or int(val_mask.sum()) < 10:
            continue
        train_ds = EventWindowDataset(x[train_mask], y[train_mask])
        val_ds = EventWindowDataset(x[val_mask], y[val_mask])
        loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
        model = SmallEventCNN(x.shape[1], cfg.hidden).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        binc = np.bincount(y[train_mask], minlength=2).astype(float)
        weights = torch.tensor((binc.sum() / np.maximum(binc, 1.0)), dtype=torch.float32, device=device)
        best_acc = -1.0
        best_epoch = -1
        for ep in range(1, int(cfg.epochs) + 1):
            model.train()
            losses = []
            for xb, yb in loader:
                xb = xb.to(device)
                yb = yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb, weight=weights)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu()))
            model.eval()
            with torch.no_grad():
                vx = torch.tensor(x[val_mask].astype(np.float32).tolist(), dtype=torch.float32, device=device)
                logits = model(vx)
                prob = np.asarray(torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist(), dtype=float)
            pred = (prob >= 0.5).astype(np.int64)
            acc = float((pred == y[val_mask]).mean())
            if acc > best_acc:
                best_acc = acc
                best_epoch = ep
                best_prob = prob.copy()
        majority = int(np.bincount(y[train_mask], minlength=2).argmax())
        majority_acc = float((np.full(int(val_mask.sum()), majority, dtype=np.int64) == y[val_mask]).mean())
        rows.append(
            {
                "fold": int(fold),
                "val_wells": ",".join(val_wells),
                "n_val_wells": int(len(val_wells)),
                "n_train": int(train_mask.sum()),
                "n_val": int(val_mask.sum()),
                "val_up_frac": float(y[val_mask].mean()),
                "majority_acc": majority_acc,
                "cnn_best_acc": best_acc,
                "gain_vs_majority": best_acc - majority_acc,
                "best_epoch": int(best_epoch),
            }
        )
        for idx, p in zip(np.flatnonzero(val_mask), best_prob):
            pred_rows.append({"idx": int(idx), "fold": int(fold), "val_wells": ",".join(val_wells), "well": str(wells[idx]), "y": int(y[idx]), "prob_up": float(p)})
    return pd.DataFrame(rows), pd.DataFrame(pred_rows)


def plot_fold_metrics(metrics: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    if len(metrics):
        x = np.arange(len(metrics))
        ax.bar(x - 0.18, metrics["majority_acc"], width=0.36, label="majority")
        ax.bar(x + 0.18, metrics["cnn_best_acc"], width=0.36, label="CNN")
        ax.set_xticks(x)
        labels = metrics["val_wells"].astype(str).str.slice(0, 18)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("sign accuracy")
        ax.legend()
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    path = out_dir / "cnn_event_sign_probe_fold_metrics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def self_test() -> None:
    x = np.random.default_rng(0).normal(size=(16, 8, 33)).astype(np.float32)
    y = (x[:, 1, 16] > 0).astype(np.int64)
    ds = EventWindowDataset(x, y)
    model = SmallEventCNN(8, 12)
    logits = model(torch.tensor(x.tolist(), dtype=torch.float32))
    assert logits.shape == (16, 2)
    assert len(ds) == 16
    print("[self-test] passed CNN shape checks")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--epochs", type=int, default=CFG.epochs)
    parser.add_argument("--window-rows", type=int, default=CFG.window_rows)
    parser.add_argument("--min-abs-d-delta-ft", type=float, default=CFG.min_abs_d_delta_ft)
    parser.add_argument("--batch-size", type=int, default=CFG.batch_size)
    parser.add_argument("--n-folds", type=int, default=CFG.n_folds)
    parser.add_argument("--max-wells", type=int, default=CFG.max_wells)
    parser.add_argument("--hidden", type=int, default=CFG.hidden)
    parser.add_argument("--lr", type=float, default=CFG.lr)
    parser.add_argument("--weight-decay", type=float, default=CFG.weight_decay)
    parser.add_argument("--device", default=CFG.device)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        wells=args.wells,
        epochs=args.epochs,
        window_rows=args.window_rows if args.window_rows % 2 == 1 else args.window_rows + 1,
        min_abs_d_delta_ft=args.min_abs_d_delta_ft,
        batch_size=args.batch_size,
        n_folds=args.n_folds,
        max_wells=args.max_wells,
        hidden=args.hidden,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
    )
    set_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    wells = choose_wells(build_step01_cfg(cfg, cfg.wells))
    if int(cfg.max_wells) > 0:
        wells = wells[: int(cfg.max_wells)]
    print(f"[step02] wells={len(wells)} n_folds={cfg.n_folds} epochs={cfg.epochs} device={cfg.device}")
    xs = []
    ys = []
    meta = []
    for well in wells:
        print(f"[step02] preparing {well}")
        xw, yw, mw = prepare_well_examples(well, cfg)
        print(f"[step02] {well}: examples={len(yw)} up_frac={float(yw.mean()) if len(yw) else float('nan'):.3f}")
        if len(yw):
            xs.append(xw)
            ys.append(yw)
            meta.append(mw)
    if not xs:
        raise RuntimeError("No examples built.")
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    meta_df = pd.concat(meta, ignore_index=True)
    wells_arr = meta_df["well"].to_numpy(str)
    meta_df.to_csv(out_dir / "event_window_metadata.csv", index=False)
    np.savez_compressed(out_dir / "event_window_dataset.npz", x=x, y=y, wells=wells_arr)

    metrics, preds = train_probe(x, y, wells_arr, cfg)
    if len(preds):
        pred_meta = preds.merge(meta_df.reset_index().rename(columns={"index": "idx"}), on=["idx", "well"], how="left")
        per_well_rows = []
        for well, g in pred_meta.groupby("well"):
            pred = (g["prob_up"].to_numpy(float) >= 0.5).astype(int)
            yy = g["y"].to_numpy(int)
            train_majority = int((1.0 - g["y"].mean()) <= g["y"].mean())
            per_well_rows.append(
                {
                    "well": well,
                    "n": int(len(g)),
                    "up_frac": float(yy.mean()),
                    "cnn_acc": float((pred == yy).mean()),
                    "local_majority_acc": float(max(yy.mean(), 1.0 - yy.mean())),
                    "mean_prob_up": float(np.nanmean(g["prob_up"])),
                }
            )
        pd.DataFrame(per_well_rows).to_csv(out_dir / "per_well_metrics.csv", index=False)
    metrics.to_csv(out_dir / "fold_metrics.csv", index=False)
    preds.to_csv(out_dir / "predictions.csv", index=False)
    fig = plot_fold_metrics(metrics, out_dir)
    print(metrics.to_string(index=False))
    print(f"[step02] wrote {out_dir}")
    print(f"[step02] figure {fig}")


if __name__ == "__main__":
    main()
