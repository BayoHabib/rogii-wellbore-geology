#!/usr/bin/env python3
"""Evaluate a hybrid TVT path: structural kriging near anchor, LSTM afterwards.

For each OOF well:

* use structural kriging prediction for eval rows within `switch_ft` after the
  last visible TVT_input anchor;
* after `switch_ft`, continue with the LSTM trajectory shape, shifted so it is
  continuous with the kriging value at the switch boundary.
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
    predict_well as predict_lstm_well,
    rmse,
)
from run_structural_kriging_oof import KrigingConfig, predict_well as predict_krig_well  # noqa: E402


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


def interp_like(md: np.ndarray, src_md: np.ndarray, src_y: np.ndarray) -> np.ndarray:
    out = np.full(len(md), np.nan, dtype=float)
    ok = np.isfinite(src_md) & np.isfinite(src_y)
    if ok.sum() < 2:
        return out
    order = np.argsort(src_md[ok])
    out[:] = np.interp(md, src_md[ok][order], src_y[ok][order], left=np.nan, right=np.nan)
    return out


def make_hybrid(md: np.ndarray, dist: np.ndarray, krig: np.ndarray, lstm: np.ndarray, switch_ft: float) -> np.ndarray:
    hybrid = np.asarray(lstm, dtype=float).copy()
    near = np.isfinite(krig) & (dist <= float(switch_ft))
    hybrid[near] = krig[near]

    far = dist > float(switch_ft)
    if not np.any(far):
        return hybrid
    boundary_candidates = np.flatnonzero(np.isfinite(krig) & (dist <= float(switch_ft)))
    if len(boundary_candidates) == 0:
        return hybrid
    b = int(boundary_candidates[-1])
    if not np.isfinite(lstm[b]) or not np.isfinite(krig[b]):
        return hybrid
    offset = float(krig[b] - lstm[b])
    hybrid[far] = lstm[far] + offset
    return hybrid


def plot_examples(df: pd.DataFrame, curves: dict[str, dict], out_dir: Path, n: int) -> None:
    if n <= 0 or df.empty:
        return
    fig_dir = out_dir / "examples"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for regime, g in df.groupby("regime"):
        g = g.copy()
        g["gain"] = g["lstm_rmse"] - g["hybrid_rmse"]
        picks = pd.concat([g.sort_values("gain", ascending=False).head(3), g.sort_values("gain").head(3)]).drop_duplicates("well_id").head(n)
        if picks.empty:
            continue
        fig, axes = plt.subplots(len(picks), 1, figsize=(14, max(3.2, 3.0 * len(picks))), sharex=False)
        if len(picks) == 1:
            axes = [axes]
        for ax, (_, row) in zip(axes, picks.iterrows()):
            c = curves[str(row["well_id"])]
            w = c["well"]
            visible = np.isfinite(w.tvt_input)
            ax.plot(w.md, w.tvt, color="black", lw=1.15, label="true")
            ax.plot(w.md, c["anchor"], color="0.55", lw=0.85, ls="--", label="anchor")
            ax.plot(w.md, c["lstm"], color="tab:red", lw=0.9, label="LSTM")
            ax.plot(w.md, c["krig"], color="tab:blue", lw=0.9, alpha=0.85, label="krig")
            ax.plot(w.md, c["hybrid"], color="tab:green", lw=1.1, label="krig->LSTM")
            ax.scatter(w.md[visible], w.tvt_input[visible], s=4, color="#2ca25f", alpha=0.6, label="TVT_input")
            ax.axvline(c["anchor_md"] + c["switch_ft"], color="0.35", ls=":", lw=1.0)
            ax.set_title(
                f"{row['well_id']} | {regime} | anchor={row['anchor_rmse']:.2f} "
                f"krig={row['krig_rmse']:.2f} LSTM={row['lstm_rmse']:.2f} hybrid={row['hybrid_rmse']:.2f}"
            )
            ax.grid(alpha=0.18)
            ax.legend(loc="best", fontsize=8)
        axes[-1].set_xlabel("MD")
        fig.tight_layout()
        fig.savefig(fig_dir / f"{regime}_hybrid_examples.png", dpi=160)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lstm-run-dir", default="outputs/geometry_delta_tvt_lstm_raw_codex_full")
    ap.add_argument("--krig-config", default="outputs/structural_kriging_blend_tail_clip003_full/config.json")
    ap.add_argument("--npz-root", default="data/npz/rogii")
    ap.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction/train")
    ap.add_argument("--out-dir", default="outputs/krig_then_lstm_hybrid_codex")
    ap.add_argument("--switch-ft", type=float, default=400.0)
    ap.add_argument("--plot-examples", type=int, default=6)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lstm_run = Path(args.lstm_run_dir)
    lstm_cfg = json.loads((lstm_run / "config.json").read_text(encoding="utf-8"))
    krig_raw = json.loads(Path(args.krig_config).read_text(encoding="utf-8"))
    allowed = set(KrigingConfig.__dataclass_fields__.keys())
    krig_cfg = {k: v for k, v in krig_raw.items() if k in allowed}
    krig_cfg["data_dir"] = args.data_dir
    krig_cfg["stride"] = 1
    krig_cfg["plot_examples"] = 0

    paths = load_index(Path(args.npz_root), "train")
    if lstm_cfg.get("max_wells"):
        paths = paths[: int(lstm_cfg["max_wells"])]
    wells = [load_well(p) for p in paths]
    fold_assign = fold_ids(len(wells), int(lstm_cfg["n_folds"]), int(lstm_cfg["seed"]))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))

    model_cache: dict[int, tuple[DeltaRNN, dict]] = {}
    rows: list[dict] = []
    curves: dict[str, dict] = {}
    for i, w in enumerate(wells, 1):
        fold = int(fold_assign[i - 1])
        if fold not in model_cache:
            model_cache[fold] = load_model(lstm_run, fold, device)
        model, ckpt = model_cache[fold]
        lstm = predict_lstm_well(
            model,
            w,
            ckpt["x_mean"],
            ckpt["x_std"],
            float(ckpt["y_mean"]),
            float(ckpt["y_std"]),
            device,
            None,
            bool(lstm_cfg.get("include_gr", False)),
            bool(lstm_cfg.get("include_gr_amp", False)),
            bool(lstm_cfg.get("include_align", False)),
            bool(lstm_cfg.get("include_local_align", False)),
            bool(lstm_cfg.get("include_visible_dtvt", False)),
        )
        kres = predict_krig_well(w.well_id, krig_cfg)
        if kres is None:
            continue
        krig = interp_like(w.md, np.asarray(kres["_md"], dtype=float), np.asarray(kres["_krig"], dtype=float))
        anchor = baseline_constant_anchor(w)
        visible = np.isfinite(w.tvt_input)
        if not np.any(visible):
            continue
        anchor_idx = int(np.flatnonzero(visible)[-1])
        dist = w.md - float(w.md[anchor_idx])
        hybrid = make_hybrid(w.md, dist, krig, lstm, args.switch_ft)
        anchor_tvt = float(w.tvt_input[anchor_idx])
        regime = classify_regime(w.tvt[w.eval_mask], anchor_tvt)
        row = {
            "well_id": w.well_id,
            "fold": fold,
            "regime": regime,
            "n_eval": int(np.sum(w.eval_mask)),
            "anchor_rmse": rmse(anchor, w.tvt, w.eval_mask),
            "krig_rmse": rmse(krig, w.tvt, w.eval_mask),
            "lstm_rmse": rmse(lstm, w.tvt, w.eval_mask),
            "hybrid_rmse": rmse(hybrid, w.tvt, w.eval_mask),
        }
        rows.append(row)
        curves[w.well_id] = {
            "well": w,
            "anchor": anchor,
            "krig": krig,
            "lstm": lstm,
            "hybrid": hybrid,
            "anchor_md": float(w.md[anchor_idx]),
            "switch_ft": float(args.switch_ft),
        }
        if i % 100 == 0:
            print(f"[hybrid] {i}/{len(wells)} rows={len(rows)}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "hybrid_by_well.csv", index=False)
    metrics = {}
    for name in ["anchor", "krig", "lstm", "hybrid"]:
        col = f"{name}_rmse"
        metrics[f"{name}_weighted"] = float(np.average(df[col], weights=df["n_eval"]))
        metrics[f"{name}_mean"] = float(df[col].mean())
        metrics[f"{name}_median"] = float(df[col].median())
    metrics["hybrid_win_vs_lstm"] = int((df["hybrid_rmse"] < df["lstm_rmse"]).sum())
    metrics["hybrid_win_vs_krig"] = int((df["hybrid_rmse"] < df["krig_rmse"]).sum())
    metrics["n_wells"] = int(len(df))
    (out_dir / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    regime = df.groupby("regime")[["anchor_rmse", "krig_rmse", "lstm_rmse", "hybrid_rmse"]].agg(["count", "median", "mean"])
    regime.to_csv(out_dir / "hybrid_by_regime.csv")
    plot_examples(df, curves, out_dir, args.plot_examples)
    print(pd.Series(metrics).round(4).to_string())
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
