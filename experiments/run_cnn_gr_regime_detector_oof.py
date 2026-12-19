#!/usr/bin/env python3
"""OOF CNN regime detector from pre-episode GR windows.

Inputs use only the signal observed before a TVT-deviation episode. The regime
label is future-derived and is used only as a diagnostic training target.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, TensorDataset


REGIMES = ["easy_q25", "middle", "hard", "oscillating"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med)) * 1.4826
    scale = max(float(mad), float(np.nanstd(x)), 1e-3)
    return ((np.nan_to_num(x, nan=med) - med) / scale).astype(np.float32)


def interp_grid(md: np.ndarray, y: np.ndarray, grid: np.ndarray) -> np.ndarray:
    ok = np.isfinite(md) & np.isfinite(y)
    if ok.sum() < 2:
        return np.zeros(len(grid), dtype=np.float32)
    order = np.argsort(md[ok])
    return np.interp(grid, md[ok][order], y[ok][order]).astype(np.float32)


def build_features(z: np.lib.npyio.NpzFile, md_start: float, window_ft: float, step_ft: float) -> np.ndarray:
    md = np.asarray(z["h_MD"], float)
    gr = np.asarray(z["h_GR"], float)
    inp = np.asarray(z["h_TVT_input"], float)
    tt, tg = np.asarray(z["t_TVT"], float), np.asarray(z["t_GR"], float)
    known = np.flatnonzero(np.isfinite(inp))
    anchor = float(inp[known[-1]]) if len(known) else float(np.nanmedian(np.asarray(z["h_TVT"], float)))
    ok = np.isfinite(tt) & np.isfinite(tg)
    order = np.argsort(tt[ok])
    x, y = tt[ok][order], tg[ok][order]
    keep = np.r_[True, np.diff(x) > 1e-8]
    anchor_gr = float(np.interp(anchor, x[keep], y[keep]))
    grid = np.arange(md_start - window_ft, md_start + 1e-4, step_ft, dtype=float)
    g = interp_grid(md, gr, grid)
    # Reference is intentionally constant after the last visible anchor.
    ref = np.full_like(g, anchor_gr)
    gs = np.convolve(g, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    residual = gs - ref
    grad = np.gradient(gs, step_ft)
    curvature = np.gradient(grad, step_ft)
    scale = max(float(np.std(gs)), 1e-3)
    peak_map = np.zeros_like(gs)
    trough_map = np.zeros_like(gs)
    amp_peak = np.zeros_like(gs)
    amp_trough = np.zeros_like(gs)
    density = np.zeros_like(gs)
    distance = max(1, int(round(8.0 / step_ft)))
    for i in range(distance, len(gs) - distance):
        local = gs[max(0, i - distance):min(len(gs), i + distance + 1)]
        if gs[i] >= np.max(local) and gs[i] - np.median(local) >= 0.15 * scale:
            amp = float((gs[i] - np.median(local)) / scale)
            peak_map[i] = 1.0; amp_peak[i] = amp
        if gs[i] <= np.min(local) and np.median(local) - gs[i] >= 0.15 * scale:
            amp = float((np.median(local) - gs[i]) / scale)
            trough_map[i] = 1.0; amp_trough[i] = amp
    event = (peak_map + trough_map).astype(np.float32)
    density = np.convolve(event, np.ones(9, dtype=np.float32) / 9.0, mode="same")
    channels = np.stack([robust_z(gs), robust_z(ref), robust_z(residual), robust_z(grad),
                         robust_z(curvature), peak_map, trough_map, amp_peak, amp_trough, density], axis=0)
    return channels.astype(np.float32)


class RegimeCNN(nn.Module):
    def __init__(self, channels: int, classes: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, 48, 7, padding=3), nn.GroupNorm(6, 48), nn.GELU(),
            nn.Conv1d(48, 64, 5, padding=2, dilation=1), nn.GroupNorm(8, 64), nn.GELU(),
            nn.Conv1d(64, 96, 5, padding=4, dilation=2), nn.GroupNorm(8, 96), nn.GELU(),
            nn.Conv1d(96, 96, 5, padding=8, dilation=4), nn.GroupNorm(8, 96), nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(96, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/npz/rogii/train"))
    ap.add_argument("--episodes", type=Path, default=Path("outputs/gr_before_after_tvt_episodes_v2/episodes_before_during_after.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/cnn_gr_regime_detector_oof"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--window-ft", type=float, default=512.0)
    ap.add_argument("--step-ft", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(); seed_all(args.seed); args.out_dir.mkdir(parents=True, exist_ok=True)
    episodes = pd.read_csv(args.episodes)
    episodes = episodes[episodes.regime.isin(REGIMES)].reset_index(drop=True)
    label = {r: i for i, r in enumerate(REGIMES)}
    xs, ys, groups, wells = [], [], [], []
    cache = {}
    for _, row in episodes.iterrows():
        well = str(row.well)
        if well not in cache:
            cache[well] = np.load(args.data_dir / f"{well}.npz", allow_pickle=True)
        start = float(row.episode_md_start)
        xs.append(build_features(cache[well], start, args.window_ft, args.step_ft))
        ys.append(label[str(row.regime)]); groups.append(well); wells.append(well)
    X = np.stack(xs); y = np.asarray(ys, dtype=np.int64); groups = np.asarray(groups)
    n_splits = min(args.folds, len(np.unique(groups))); gkf = GroupKFold(n_splits=n_splits)
    device = torch.device(args.device)
    records = []; predictions = np.full(len(y), -1, dtype=np.int64)
    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        model = RegimeCNN(X.shape[1], len(REGIMES)).to(device)
        counts = np.bincount(y[tr], minlength=len(REGIMES)); weights = counts.sum() / np.maximum(counts, 1); weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=weights); opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        train = DataLoader(TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y[tr])), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
        val_x = torch.from_numpy(X[va]).to(device)
        for epoch in range(args.epochs):
            model.train(); total = 0.0
            for xb, yb in train:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True); opt.zero_grad(set_to_none=True); loss = loss_fn(model(xb), yb); loss.backward(); opt.step(); total += float(loss.detach()) * len(yb)
            model.eval()
            with torch.no_grad(): pred = model(val_x).argmax(1).cpu().numpy()
            bal = balanced_accuracy_score(y[va], pred)
            records.append({"fold": fold, "epoch": epoch + 1, "train_loss": total / len(tr), "val_balanced_accuracy": bal})
        predictions[va] = pred
        torch.save({"model": model.state_dict(), "classes": REGIMES, "channels": int(X.shape[1])}, args.out_dir / f"fold{fold}_last.pt")
    report = classification_report(y, predictions, target_names=REGIMES, output_dict=True, zero_division=0)
    summary = {"device": str(device), "n_examples": int(len(y)), "n_wells": int(len(np.unique(groups))), "epochs_per_fold": args.epochs, "oof_balanced_accuracy": float(balanced_accuracy_score(y, predictions)), "confusion_matrix": confusion_matrix(y, predictions).tolist(), "classification_report": report}
    pd.DataFrame(records).to_csv(args.out_dir / "training_log.csv", index=False)
    pd.DataFrame({"well": wells, "true": [REGIMES[i] for i in y], "pred": [REGIMES[i] for i in predictions]}).to_csv(args.out_dir / "oof_predictions.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
