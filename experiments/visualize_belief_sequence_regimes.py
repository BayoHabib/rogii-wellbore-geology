#!/usr/bin/env python3
"""Visualize full-well belief model predictions by TVT regime."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float32)))))


def sign_turns(delta: np.ndarray, md: np.ndarray, eps: float = 0.4) -> int:
    if len(delta) < 4:
        return 0
    dt = np.maximum(np.diff(md.astype(np.float32)), 1.0)
    v = np.diff(delta.astype(np.float32)) / dt * 100.0
    s = np.zeros_like(v, dtype=np.int8)
    s[v > eps] = 1
    s[v < -eps] = -1
    nz = s[s != 0]
    if len(nz) < 2:
        return 0
    return int(np.sum(nz[1:] != nz[:-1]))


def summarize_wells(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for well_id, g in pred.groupby("well_id"):
        g = g.sort_values("md")
        md = g["md"].to_numpy(np.float32)
        true = g["true_tvt"].to_numpy(np.float32)
        anchor = g["anchor_tvt"].to_numpy(np.float32)
        belief = g["pred_tvt"].to_numpy(np.float32)
        argmax = g["argmax_tvt"].to_numpy(np.float32)
        delta = true - anchor
        rows.append(
            {
                "well_id": str(well_id),
                "n": int(len(g)),
                "delta_min": float(np.min(delta)),
                "delta_max": float(np.max(delta)),
                "delta_range": float(np.max(delta) - np.min(delta)),
                "delta_end": float(delta[-1]),
                "delta_terminal_change": float(delta[-1] - delta[0]),
                "turns": sign_turns(delta, md),
                "anchor_rmse": rmse(anchor - true),
                "belief_rmse": rmse(belief - true),
                "argmax_rmse": rmse(argmax - true),
            }
        )
    out = pd.DataFrame(rows)
    out["gain_vs_anchor"] = out["anchor_rmse"] - out["belief_rmse"]
    out["regime"] = "mixed"
    out.loc[(out["delta_range"] <= 12.0) & (out["anchor_rmse"] <= 8.0), "regime"] = "stable"
    dominant = np.abs(out["delta_terminal_change"]) >= 0.65 * np.maximum(out["delta_range"], 1e-6)
    out.loc[(out["delta_terminal_change"] >= 20.0) & dominant, "regime"] = "drift_up"
    out.loc[(out["delta_terminal_change"] <= -20.0) & dominant, "regime"] = "drift_down"
    oscillatory = (out["delta_range"] >= 20.0) & (out["turns"] >= 3) & (out["regime"] == "mixed")
    out.loc[oscillatory, "regime"] = "oscillatory"
    return out


def select_examples(summary: pd.DataFrame, per_regime: int) -> pd.DataFrame:
    selected = []
    for regime in ["stable", "drift_up", "drift_down", "oscillatory", "mixed"]:
        sub = summary[summary["regime"] == regime].copy()
        if sub.empty:
            continue
        # Include both model wins and hard failures when possible.
        win = sub.sort_values(["gain_vs_anchor", "delta_range"], ascending=[False, False]).head(max(1, per_regime // 2))
        fail = sub.sort_values(["gain_vs_anchor", "belief_rmse"], ascending=[True, False]).head(max(1, per_regime - len(win)))
        selected.append(pd.concat([win, fail], ignore_index=True))
    if not selected:
        return summary.head(0)
    return pd.concat(selected, ignore_index=True).drop_duplicates("well_id")


def plot_well(g: pd.DataFrame, row: pd.Series, out_path: Path) -> None:
    g = g.sort_values("md")
    md = g["md"].to_numpy(np.float32)
    true = g["true_tvt"].to_numpy(np.float32)
    anchor = g["anchor_tvt"].to_numpy(np.float32)
    belief = g["pred_tvt"].to_numpy(np.float32)
    argmax = g["argmax_tvt"].to_numpy(np.float32)
    local = g["local_argmax_tvt"].to_numpy(np.float32)
    delta_true = true - anchor
    delta_belief = belief - anchor
    delta_argmax = argmax - anchor

    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    ax[0].plot(md, true, color="black", lw=2, label="true")
    ax[0].plot(md, anchor, color="#1f77b4", ls="--", label="anchor")
    ax[0].plot(md, belief, color="#d62728", lw=1.7, label="belief expected")
    ax[0].plot(md, argmax, color="#ff7f0e", alpha=0.75, label="belief argmax")
    ax[0].plot(md, local, color="#2ca02c", alpha=0.45, label="local argmax")
    ax[0].set_ylabel("TVT")
    ax[0].legend(ncol=5, fontsize=8)
    ax[0].grid(alpha=0.2)

    ax[1].plot(md, delta_true, color="black", lw=1.8, label="true-anchor")
    ax[1].plot(md, delta_belief, color="#d62728", lw=1.5, label="belief-anchor")
    ax[1].plot(md, delta_argmax, color="#ff7f0e", alpha=0.75, label="argmax-anchor")
    ax[1].axhline(0, color="#1f77b4", ls="--", lw=1)
    ax[1].set_ylabel("Delta TVT")
    ax[1].legend(ncol=3, fontsize=8)
    ax[1].grid(alpha=0.2)

    ax[2].plot(md, np.abs(belief - true), color="#d62728", label="belief error")
    ax[2].plot(md, np.abs(argmax - true), color="#ff7f0e", alpha=0.75, label="argmax error")
    ax[2].plot(md, np.abs(anchor - true), color="#1f77b4", ls="--", label="anchor error")
    ax[2].set_xlabel("MD")
    ax[2].set_ylabel("|error| ft")
    ax[2].legend(ncol=3, fontsize=8)
    ax[2].grid(alpha=0.2)

    fig.suptitle(
        f"{row['well_id']} | {row['regime']} | belief={row['belief_rmse']:.2f} "
        f"anchor={row['anchor_rmse']:.2f} gain={row['gain_vs_anchor']:.2f} "
        f"range={row['delta_range']:.1f} turns={int(row['turns'])}"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def contact_sheet(image_paths: list[Path], out_path: Path) -> None:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return
    thumbs = []
    for path in image_paths:
        im = Image.open(path).convert("RGB")
        im.thumbnail((620, 430))
        canvas = Image.new("RGB", (620, 455), "white")
        canvas.paste(im, ((620 - im.width) // 2, 0))
        ImageDraw.Draw(canvas).text((8, 435), path.name, fill=(0, 0, 0))
        thumbs.append(canvas)
    if not thumbs:
        return
    cols = 2
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 620, rows * 455), "white")
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * 620, (i // cols) * 455))
    sheet.save(out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pred-csv", type=Path, default=Path("outputs/tvt_belief_sequence_model_v1/val_predictions.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_belief_sequence_model_v1/regime_figures"))
    p.add_argument("--per-regime", type=int, default=4)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pred = pd.read_csv(args.pred_csv)
    summary = summarize_wells(pred)
    selected = select_examples(summary, args.per_regime)
    summary.to_csv(args.out_dir / "well_regime_summary.csv", index=False)
    selected.to_csv(args.out_dir / "selected_wells.csv", index=False)

    image_paths = []
    for _, row in selected.iterrows():
        well_id = str(row["well_id"])
        regime = str(row["regime"])
        regime_dir = args.out_dir / regime
        regime_dir.mkdir(parents=True, exist_ok=True)
        out_path = regime_dir / f"{well_id}.png"
        plot_well(pred[pred["well_id"].astype(str) == well_id], row, out_path)
        image_paths.append(out_path)
    contact_sheet(image_paths, args.out_dir / "contact_sheet.png")
    print(selected[["well_id", "regime", "belief_rmse", "anchor_rmse", "gain_vs_anchor", "delta_range", "turns"]].to_string(index=False))


if __name__ == "__main__":
    main()
