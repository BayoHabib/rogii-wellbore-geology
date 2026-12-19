#!/usr/bin/env python3
"""Visualize OOF TVT predictions by trajectory regime.

This script is intentionally tied to `run_geometry_delta_tvt_rnn.py` outputs:
it reloads fold checkpoints, reconstructs per-row TVT predictions, classifies
each well by hidden TVT behavior, and writes one PNG panel per regime.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.append(str(Path(__file__).resolve().parent))
from run_geometry_delta_tvt_rnn import (  # noqa: E402
    DeltaRNN,
    baseline_constant_anchor,
    fold_ids,
    load_index,
    load_well,
    predict_well,
    rmse,
)


def classify_regime(true_tvt: np.ndarray, anchor_tvt: float) -> str:
    delta = np.asarray(true_tvt, dtype=float) - float(anchor_tvt)
    delta = delta[np.isfinite(delta)]
    if len(delta) == 0:
        return "unknown"
    abs_p95 = float(np.percentile(np.abs(delta), 95))
    d_range = float(np.max(delta) - np.min(delta))
    grad = np.diff(delta)
    grad = grad[np.abs(grad) > 0.25]
    turns = int(np.sum(np.sign(grad[1:]) != np.sign(grad[:-1]))) if len(grad) > 1 else 0
    slope = float(delta[-1] - delta[0])
    if abs_p95 <= 8.0:
        return "anchor_safe"
    if turns >= 3 and d_range >= 18.0:
        return "oscillating"
    if slope >= 12.0:
        return "drift_up"
    if slope <= -12.0:
        return "drift_down"
    return "dynamic_mixed"


def load_model(run_dir: Path, fold: int, device: torch.device) -> tuple[DeltaRNN, dict]:
    ckpt = torch.load(run_dir / f"fold{fold}" / "best.pt", map_location=device)
    args = ckpt["args"]
    model = DeltaRNN(
        in_features=len(ckpt["x_mean"]),
        hidden=int(args["hidden"]),
        layers=int(args["layers"]),
        model=str(args["model"]),
        dropout=float(args["dropout"]),
        bidirectional=bool(args.get("bidirectional", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def select_examples(g: pd.DataFrame, per_regime: int) -> pd.DataFrame:
    if len(g) <= per_regime:
        return g.sort_values("gain", ascending=False)
    picks: list[int] = []
    ordered = g.sort_values("gain", ascending=False)
    picks.extend(ordered.head(max(1, per_regime // 3)).index.tolist())
    picks.extend(ordered.tail(max(1, per_regime // 3)).index.tolist())
    remaining = g.drop(index=set(picks), errors="ignore")
    if len(picks) < per_regime and not remaining.empty:
        qs = np.linspace(0.25, 0.75, per_regime - len(picks))
        for q in qs:
            target = float(g["gain"].quantile(q))
            idx = (remaining["gain"] - target).abs().idxmin()
            picks.append(int(idx))
            remaining = remaining.drop(index=idx)
            if remaining.empty:
                break
    return g.loc[picks].drop_duplicates("well_id")


def plot_regime(regime: str, rows: pd.DataFrame, curves: dict[str, dict], out_dir: Path) -> None:
    n = len(rows)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 1, figsize=(14, max(3.2, 3.0 * n)), sharex=False)
    if n == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, rows.iterrows()):
        c = curves[str(row["well_id"])]
        w = c["well"]
        visible = np.isfinite(w.tvt_input)
        eval_mask = w.eval_mask & np.isfinite(w.tvt)
        ax.plot(w.md, w.tvt, color="black", lw=1.15, label="true TVT")
        ax.plot(w.md, c["anchor"], color="0.55", lw=0.9, ls="--", label="anchor")
        ax.plot(w.md, c["pred"], color="#d7191c", lw=1.0, label="LSTM")
        ax.scatter(w.md[visible], w.tvt_input[visible], s=4, color="#2ca25f", alpha=0.65, label="TVT_input")
        if np.any(visible):
            ax.axvline(w.md[np.flatnonzero(visible)[-1]], color="0.45", ls=":", lw=1.0)
        if np.any(eval_mask):
            ax.axvspan(float(np.nanmin(w.md[eval_mask])), float(np.nanmax(w.md[eval_mask])), color="#f0f0f0", alpha=0.35, zorder=-2)
        ax.set_title(
            f"{row['well_id']} | fold={int(row['fold'])} | anchor={row['anchor_rmse']:.2f} "
            f"LSTM={row['rnn_rmse']:.2f} gain={row['gain']:.2f}"
        )
        ax.set_ylabel("TVT")
        ax.grid(alpha=0.18)
        ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("MD")
    fig.suptitle(f"TVT predictions - {regime} ({n} examples)", y=0.995)
    fig.tight_layout()
    fig.savefig(out_dir / f"{regime}_tvt_predictions.png", dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="outputs/geometry_delta_tvt_lstm_raw_codex_full")
    ap.add_argument("--npz-root", default="data/npz/rogii")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--per-regime", type=int, default=6)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "regime_visuals"
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    paths = load_index(Path(args.npz_root), "train")
    if cfg.get("max_wells"):
        paths = paths[: int(cfg["max_wells"])]
    wells = [load_well(p) for p in paths]
    fold_assign = fold_ids(len(wells), int(cfg["n_folds"]), int(cfg["seed"]))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))

    curves: dict[str, dict] = {}
    rows: list[dict] = []
    model_cache: dict[int, tuple[DeltaRNN, dict]] = {}
    for i, w in enumerate(wells):
        fold = int(fold_assign[i])
        if fold not in model_cache:
            model_cache[fold] = load_model(run_dir, fold, device)
        model, ckpt = model_cache[fold]
        clip = None
        pred = predict_well(
            model,
            w,
            ckpt["x_mean"],
            ckpt["x_std"],
            float(ckpt["y_mean"]),
            float(ckpt["y_std"]),
            device,
            clip,
            bool(cfg.get("include_gr", False)),
            bool(cfg.get("include_gr_amp", False)),
            bool(cfg.get("include_align", False)),
            bool(cfg.get("include_local_align", False)),
            bool(cfg.get("include_visible_dtvt", False)),
        )
        anchor = baseline_constant_anchor(w)
        visible = np.isfinite(w.tvt_input)
        if not np.any(visible):
            continue
        anchor_tvt = float(w.tvt_input[np.flatnonzero(visible)[-1]])
        regime = classify_regime(w.tvt[w.eval_mask], anchor_tvt)
        anchor_rmse = rmse(anchor, w.tvt, w.eval_mask)
        pred_rmse = rmse(pred, w.tvt, w.eval_mask)
        rows.append(
            {
                "well_id": w.well_id,
                "fold": fold,
                "regime": regime,
                "n_eval": int(np.sum(w.eval_mask)),
                "anchor_rmse": anchor_rmse,
                "rnn_rmse": pred_rmse,
                "gain": anchor_rmse - pred_rmse,
            }
        )
        curves[w.well_id] = {"well": w, "anchor": anchor, "pred": pred}

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "regime_prediction_manifest.csv", index=False)
    summary = (
        df.groupby("regime")
        .agg(
            n=("well_id", "count"),
            anchor_median=("anchor_rmse", "median"),
            rnn_median=("rnn_rmse", "median"),
            gain_median=("gain", "median"),
            win_rate=("gain", lambda x: float(np.mean(np.asarray(x) > 0))),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "regime_summary.csv", index=False)
    for regime, g in df.groupby("regime"):
        plot_regime(str(regime), select_examples(g, int(args.per_regime)), curves, out_dir)
    print(summary.round(3).to_string(index=False))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
