#!/usr/bin/env python3
"""Audit down/stay/up probabilities with a 2 ft geological tolerance.

This script separates two notions that were mixed in recent experiments:

1. Anchor-state classification:
   down/stay/up is defined by TVT_true - TVT_anchor with a +/- tolerance band.
   This answers: does the model know whether the anchor is already sufficient?

2. Local-transition classification:
   down/stay/up is defined by the change of delta between consecutive MD samples.
   This answers: does the model know whether the TVT correction should move
   down, stay, or move up locally?

The same predicted probabilities are audited against both targets because the
current sequential model emits p_down/p_stay/p_up as transition probabilities,
while some downstream decisions require anchor-state probabilities.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


CLASSES = ["down", "stay", "up"]


def prob_cols(prefix: str) -> list[str]:
    if prefix == "transition":
        return ["p_down", "p_stay", "p_up"]
    if prefix == "anchor":
        return ["p_anchor_down", "p_anchor_stay", "p_anchor_up"]
    raise ValueError(f"unknown probability prefix: {prefix}")


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yhat)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y[m] - yhat[m]) ** 2)))


def labels_from_delta(delta: np.ndarray, tol: float) -> np.ndarray:
    y = np.ones(len(delta), dtype=np.int64)
    y[delta < -tol] = 0
    y[delta > tol] = 2
    return y


def labels_from_transition(md: np.ndarray, delta: np.ndarray, tol_per_sample: float) -> np.ndarray:
    step = np.zeros(len(delta), dtype=np.float64)
    if len(delta) > 1:
        step[1:] = np.diff(delta)
    return labels_from_delta(step, tol_per_sample)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((3, 3), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < 3 and 0 <= p < 3:
            cm[int(t), int(p)] += 1
    return cm


def class_metrics(cm: np.ndarray) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(CLASSES):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - cm[i, i])
        fn = float(cm[i, :].sum() - cm[i, i])
        support = float(cm[i, :].sum())
        out[name] = {
            "support": support,
            "precision": tp / (tp + fp + 1e-12),
            "recall": tp / (tp + fn + 1e-12),
            "f1": 2 * tp / (2 * tp + fp + fn + 1e-12),
        }
    return out


def brier_score(probs: np.ndarray, y_true: np.ndarray) -> float:
    target = np.zeros_like(probs)
    target[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - target) ** 2, axis=1)))


def nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(y_true)), y_true], 1e-8, 1.0)
    return float(-np.mean(np.log(p)))


def ece(probs: np.ndarray, y_true: np.ndarray, bins: int = 10) -> float:
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = len(y_true)
    score = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if int(m.sum()) == 0:
            continue
        score += float(m.sum()) / total * abs(float(correct[m].mean()) - float(conf[m].mean()))
    return score


def expected_tvt_by_anchor_state(anchor: np.ndarray, probs: np.ndarray, tol: float) -> np.ndarray:
    # A deliberately simple expected-value proxy for checking whether the
    # probabilities alone can keep predictions within the tolerance band.
    offsets = np.array([-tol, 0.0, tol], dtype=np.float64)
    return anchor + probs @ offsets


def summarize_target(df: pd.DataFrame, target_name: str, y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_pred = probs.argmax(axis=1)
    cm = confusion_matrix(y_true, y_pred)
    metrics = {
        "target": target_name,
        "n_points": int(len(y_true)),
        "accuracy": float(np.mean(y_pred == y_true)),
        "balanced_accuracy": float(np.mean([cm[i, i] / (cm[i, :].sum() + 1e-12) for i in range(3)])),
        "brier": brier_score(probs, y_true),
        "nll": nll(probs, y_true),
        "ece": ece(probs, y_true),
        "mean_confidence": float(np.mean(probs.max(axis=1))),
        "mean_entropy": float(np.mean(-(probs * np.log(probs + 1e-12)).sum(axis=1))),
        "confusion_matrix": cm.tolist(),
        "class_metrics": class_metrics(cm),
    }
    return metrics


def per_well_metrics(df: pd.DataFrame, tol: float, step_tol: float, cols: list[str]) -> pd.DataFrame:
    rows = []
    for well, g0 in df.groupby("well", sort=False):
        g = g0[g0["eval_mask"].astype(bool)].copy()
        if len(g) == 0:
            continue
        delta = (g["TVT_true"].to_numpy(np.float64) - g["TVT_anchor"].to_numpy(np.float64))
        probs = g[cols].to_numpy(np.float64)
        pred = probs.argmax(axis=1)
        y_anchor = labels_from_delta(delta, tol)
        y_step = labels_from_transition(g["MD"].to_numpy(np.float64), delta, step_tol)
        tvt_prob_proxy = expected_tvt_by_anchor_state(g["TVT_anchor"].to_numpy(np.float64), probs, tol)
        rows.append(
            {
                "well": well,
                "n": int(len(g)),
                "anchor_state_acc": float(np.mean(pred == y_anchor)),
                "transition_state_acc": float(np.mean(pred == y_step)),
                "anchor_state_bal_acc": float(
                    np.mean(
                        [
                            np.mean(pred[y_anchor == i] == i) if int((y_anchor == i).sum()) else np.nan
                            for i in range(3)
                        ]
                    )
                ),
                "true_down_frac": float(np.mean(y_anchor == 0)),
                "true_stay_frac": float(np.mean(y_anchor == 1)),
                "true_up_frac": float(np.mean(y_anchor == 2)),
                "pred_down_frac": float(np.mean(pred == 0)),
                "pred_stay_frac": float(np.mean(pred == 1)),
                "pred_up_frac": float(np.mean(pred == 2)),
                "mean_p_down": float(np.mean(probs[:, 0])),
                "mean_p_stay": float(np.mean(probs[:, 1])),
                "mean_p_up": float(np.mean(probs[:, 2])),
                "rmse_anchor": rmse(g["TVT_true"].to_numpy(), g["TVT_anchor"].to_numpy()),
                "rmse_model": rmse(g["TVT_true"].to_numpy(), g["TVT_pred"].to_numpy()),
                "rmse_prob_proxy": rmse(g["TVT_true"].to_numpy(), tvt_prob_proxy),
                "delta_abs_mean": float(np.mean(np.abs(delta))),
                "delta_range_p95_p05": float(np.quantile(delta, 0.95) - np.quantile(delta, 0.05)),
            }
        )
    return pd.DataFrame(rows)


def plot_confusion(cm: np.ndarray, title: str, out_path: Path) -> None:
    row_sum = cm.sum(axis=1, keepdims=True)
    norm = cm / np.maximum(row_sum, 1)
    fig, ax = plt.subplots(figsize=(5, 4), constrained_layout=True)
    im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
    fig.colorbar(im, ax=ax, label="row-normalized")
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_reliability(probs: np.ndarray, y_true: np.ndarray, out_path: Path, title: str) -> None:
    pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, 11)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if int(m.sum()) == 0:
            continue
        xs.append(float(conf[m].mean()))
        ys.append(float(correct[m].mean()))
        ns.append(int(m.sum()))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot([0, 1], [0, 1], color="black", lw=1)
    axes[0].scatter(xs, ys, s=np.sqrt(np.asarray(ns)) * 8, alpha=0.85)
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("mean confidence")
    axes[0].set_ylabel("empirical accuracy")
    axes[0].set_title(title)
    axes[1].hist(conf, bins=20, color="0.35")
    axes[1].set_xlabel("confidence")
    axes[1].set_ylabel("count")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_well(g0: pd.DataFrame, row: pd.Series, tol: float, step_tol: float, cols: list[str], out_path: Path) -> None:
    g = g0[g0["eval_mask"].astype(bool)].copy()
    if len(g) == 0:
        return
    md = g["MD"].to_numpy(np.float64)
    delta = g["TVT_true"].to_numpy(np.float64) - g["TVT_anchor"].to_numpy(np.float64)
    probs = g[cols].to_numpy(np.float64)
    y_anchor = labels_from_delta(delta, tol)
    pred = probs.argmax(axis=1)

    fig, axes = plt.subplots(4, 1, figsize=(15, 10), sharex=True, constrained_layout=True)
    axes[0].plot(md, g["TVT_true"], color="black", lw=1.2, label="true")
    axes[0].plot(md, g["TVT_anchor"], color="#4c78a8", lw=1.0, label="anchor")
    axes[0].plot(md, g["TVT_pred"], color="#e45756", lw=1.0, label="model")
    axes[0].set_ylabel("TVT")
    axes[0].legend(ncol=3, loc="best")
    axes[0].set_title(
        f"{row.well} | anchor-state acc={row.anchor_state_acc:.2f} "
        f"transition acc={row.transition_state_acc:.2f} RMSE model={row.rmse_model:.2f} anchor={row.rmse_anchor:.2f}"
    )

    axes[1].axhline(0, color="0.2", lw=0.8)
    axes[1].fill_between(md, -tol, tol, color="#72b7b2", alpha=0.18, label=f"stay +/-{tol:g} ft")
    axes[1].plot(md, delta, color="black", lw=1.0, label="true-anchor")
    axes[1].plot(md, g["delta_pred"], color="#e45756", lw=1.0, label="pred-anchor")
    axes[1].set_ylabel("delta")
    axes[1].legend(ncol=3, loc="best")

    axes[2].plot(md, probs[:, 0], color="#4c78a8", lw=1.0, label="p_down")
    axes[2].plot(md, probs[:, 1], color="#54a24b", lw=1.0, label="p_stay")
    axes[2].plot(md, probs[:, 2], color="#e45756", lw=1.0, label="p_up")
    axes[2].set_ylim(-0.02, 1.02)
    axes[2].set_ylabel("probability")
    axes[2].legend(ncol=3, loc="best")

    axes[3].scatter(md, y_anchor, c=np.where(pred == y_anchor, "#54a24b", "#e45756"), s=5, alpha=0.8)
    axes[3].plot(md, pred + 0.08, color="black", lw=0.5, alpha=0.8, label="argmax + offset")
    axes[3].set_yticks([0, 1, 2], CLASSES)
    axes[3].set_ylabel("state")
    axes[3].set_xlabel("MD")
    axes[3].legend(loc="best")
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def write_report(out_dir: Path, summary: dict, per: pd.DataFrame) -> None:
    worst = per.sort_values("anchor_state_acc").head(10)
    best = per.sort_values("anchor_state_acc", ascending=False).head(10)
    report_cols = [
        "well",
        "anchor_state_acc",
        "transition_state_acc",
        "rmse_anchor",
        "rmse_model",
        "true_stay_frac",
        "pred_stay_frac",
    ]
    lines = [
        "# State Probability Audit",
        "",
        "## Definition",
        "",
        "- Anchor-state label: `down` if `TVT_true-anchor < -tol`, `stay` if `abs(TVT_true-anchor) <= tol`, `up` if `TVT_true-anchor > tol`.",
        "- Transition-state label: same rule applied to local changes of `TVT_true-anchor`.",
        "- Default tolerance used here: 2 ft for anchor state.",
        "",
        "## Summary",
        "",
    ]
    for k, v in summary.items():
        if isinstance(v, (dict, list)):
            continue
        lines.append(f"- `{k}`: {v}")
    lines += [
        "",
        "## Key finding",
        "",
        "If anchor-state accuracy is low, these probabilities cannot yet be used as a reliable geosteering policy.",
        "If transition-state accuracy is higher than anchor-state accuracy, the current head is learning local movement rather than anchor-validity.",
        "",
        "## Worst wells by anchor-state accuracy",
        "",
        "```text",
        worst[report_cols].to_string(index=False),
        "```",
        "",
        "## Best wells by anchor-state accuracy",
        "",
        "```text",
        best[report_cols].to_string(index=False),
        "```",
    ]
    (out_dir / "state_probability_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oof", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tol-ft", type=float, default=2.0)
    ap.add_argument("--step-tol-ft", type=float, default=0.02)
    ap.add_argument("--prob-prefix", choices=["transition", "anchor"], default="transition")
    ap.add_argument("--n-figures", type=int, default=12)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = args.out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    df = pd.read_csv(args.oof)
    df = df[df["eval_mask"].astype(bool)].copy()
    cols = prob_cols(args.prob_prefix)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing probability columns for --prob-prefix {args.prob_prefix}: {missing}")
    probs = df[cols].to_numpy(np.float64)
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    delta = df["TVT_true"].to_numpy(np.float64) - df["TVT_anchor"].to_numpy(np.float64)
    y_anchor = labels_from_delta(delta, args.tol_ft)
    y_step = np.concatenate(
        [
            labels_from_transition(
                g["MD"].to_numpy(np.float64),
                (g["TVT_true"].to_numpy(np.float64) - g["TVT_anchor"].to_numpy(np.float64)),
                args.step_tol_ft,
            )
            for _, g in df.groupby("well", sort=False)
        ]
    )

    anchor_summary = summarize_target(df, "anchor_state", y_anchor, probs)
    step_summary = summarize_target(df, "transition_state", y_step, probs)
    prob_proxy = expected_tvt_by_anchor_state(df["TVT_anchor"].to_numpy(np.float64), probs, args.tol_ft)
    summary = {
        "tol_ft": args.tol_ft,
        "step_tol_ft": args.step_tol_ft,
        "n_points": int(len(df)),
        "anchor_rmse": rmse(df["TVT_true"].to_numpy(), df["TVT_anchor"].to_numpy()),
        "model_rmse": rmse(df["TVT_true"].to_numpy(), df["TVT_pred"].to_numpy()),
        "probability_only_proxy_rmse": rmse(df["TVT_true"].to_numpy(), prob_proxy),
        "anchor_state": anchor_summary,
        "transition_state": step_summary,
    }

    per = per_well_metrics(df, args.tol_ft, args.step_tol_ft, cols)
    per.to_csv(args.out_dir / "per_well_state_probability_audit.csv", index=False)
    (args.out_dir / "state_probability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_confusion(np.asarray(anchor_summary["confusion_matrix"]), "Anchor-state confusion", fig_dir / "anchor_state_confusion.png")
    plot_confusion(np.asarray(step_summary["confusion_matrix"]), "Transition-state confusion", fig_dir / "transition_state_confusion.png")
    plot_reliability(probs, y_anchor, fig_dir / "anchor_state_reliability.png", "Anchor-state reliability")
    plot_reliability(probs, y_step, fig_dir / "transition_state_reliability.png", "Transition-state reliability")

    chosen = pd.concat(
        [
            per.sort_values("anchor_state_acc").head(args.n_figures // 2),
            per.sort_values("anchor_state_acc", ascending=False).head(args.n_figures // 2),
        ],
        ignore_index=True,
    ).drop_duplicates("well")
    for _, row in chosen.iterrows():
        g = df[df["well"] == row["well"]]
        plot_well(g, row, args.tol_ft, args.step_tol_ft, cols, fig_dir / f"{row['well']}_state_probs.png")

    flat_summary = {
        "tol_ft": args.tol_ft,
        "step_tol_ft": args.step_tol_ft,
        "prob_prefix": args.prob_prefix,
        "n_points": int(len(df)),
        "anchor_rmse": summary["anchor_rmse"],
        "model_rmse": summary["model_rmse"],
        "probability_only_proxy_rmse": summary["probability_only_proxy_rmse"],
        "anchor_state_accuracy": anchor_summary["accuracy"],
        "anchor_state_balanced_accuracy": anchor_summary["balanced_accuracy"],
        "anchor_state_brier": anchor_summary["brier"],
        "anchor_state_ece": anchor_summary["ece"],
        "transition_state_accuracy": step_summary["accuracy"],
        "transition_state_balanced_accuracy": step_summary["balanced_accuracy"],
        "transition_state_brier": step_summary["brier"],
        "transition_state_ece": step_summary["ece"],
    }
    write_report(args.out_dir, flat_summary, per)
    print(json.dumps(flat_summary, indent=2))
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
