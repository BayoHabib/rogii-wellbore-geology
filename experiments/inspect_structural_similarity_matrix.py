#!/usr/bin/env python3
"""Inspect structural MD x delta_S similarity matrices before U-Net training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualize_unet2d_structural_images import DATA_DEFAULT, build_structural_image


def row_softmax(x: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64) / max(float(temperature), 1e-6)
    z = z - np.nanmax(z, axis=1, keepdims=True)
    e = np.exp(np.nan_to_num(z, nan=-1e9))
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def separated_topk(row: np.ndarray, states: np.ndarray, k: int, sep: float) -> list[int]:
    order = np.argsort(row)[::-1]
    keep: list[int] = []
    for j in order:
        if not np.isfinite(row[j]):
            continue
        if all(abs(float(states[j] - states[p])) >= float(sep) for p in keep):
            keep.append(int(j))
        if len(keep) >= k:
            break
    return keep


def similarity_score(d: dict, gr_weight: float, dgr_weight: float, center_weight: float) -> np.ndarray:
    ch = d["channels"].astype(np.float32)
    score = gr_weight * ch[2] + dgr_weight * ch[5]
    if center_weight:
        delta_norm = ch[6]
        score = score - float(center_weight) * delta_norm * delta_norm
    valid = ch[8] > 0.5
    return np.where(valid, score, -1e6).astype(np.float32)


def true_indices(delta_s: np.ndarray, true_delta: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(delta_s, true_delta)
    idx = np.clip(idx, 1, len(delta_s) - 1)
    left = idx - 1
    choose_left = np.abs(delta_s[left] - true_delta) <= np.abs(delta_s[idx] - true_delta)
    return np.where(choose_left, left, idx).astype(int)


def probability_median(states: np.ndarray, prob: np.ndarray) -> np.ndarray:
    cdf = np.cumsum(prob, axis=1)
    idx = np.argmax(cdf >= 0.5, axis=1)
    return states[idx].astype(float)


def inspect_one(well: str, a: argparse.Namespace) -> tuple[dict | None, dict | None]:
    d = build_structural_image(well, a)
    if d is None:
        return None, None
    states = d["delta_s"].astype(float)
    score = similarity_score(d, a.gr_weight, a.dgr_weight, a.center_weight)
    prob = row_softmax(score, a.temperature)
    true_j = true_indices(states, d["true_delta_s"].astype(float))
    argmax_j = np.argmax(score, axis=1)
    rank_true = 1 + np.sum(score > score[np.arange(len(score)), true_j][:, None], axis=1)
    p_true = prob[np.arange(len(prob)), true_j]
    p_top = prob[np.arange(len(prob)), argmax_j]
    argmax_delta = states[argmax_j]
    expected_delta = prob @ states
    median_delta = probability_median(states, prob)
    true_delta = d["true_delta_s"].astype(float)
    topk_hit = {}
    topk_dist = {}
    for k in [1, 3, 5, 10, 20]:
        hit = []
        dist = []
        for i, row in enumerate(score):
            keep = separated_topk(row, states, k, a.nms_sep_ft)
            cand = states[keep] if keep else np.array([np.nan])
            err = np.abs(cand - true_delta[i])
            hit.append(bool(np.nanmin(err) <= a.hit_ft))
            dist.append(float(np.nanmin(err)))
        topk_hit[k] = float(np.mean(hit))
        topk_dist[k] = float(np.nanmedian(dist))
    metrics = {
        "well": d["well"],
        "regime": d["regime"],
        "reference_mode": d["reference_mode"],
        "n_rows": int(len(score)),
        "delta_s_rmse_ref": float(d["delta_s_rmse"]),
        "argmax_delta_rmse": float(np.sqrt(np.mean((argmax_delta - true_delta) ** 2))),
        "argmax_delta_mae": float(np.mean(np.abs(argmax_delta - true_delta))),
        "expected_delta_rmse": float(np.sqrt(np.mean((expected_delta - true_delta) ** 2))),
        "expected_delta_mae": float(np.mean(np.abs(expected_delta - true_delta))),
        "median_delta_rmse": float(np.sqrt(np.mean((median_delta - true_delta) ** 2))),
        "median_delta_mae": float(np.mean(np.abs(median_delta - true_delta))),
        "true_rank_median": float(np.median(rank_true)),
        "true_rank_p90": float(np.percentile(rank_true, 90)),
        "p_true_median": float(np.median(p_true)),
        "p_top_median": float(np.median(p_top)),
        "top1_hit": topk_hit[1],
        "top3_hit": topk_hit[3],
        "top5_hit": topk_hit[5],
        "top10_hit": topk_hit[10],
        "top20_hit": topk_hit[20],
        "top1_med_abs_delta_err": topk_dist[1],
        "top5_med_abs_delta_err": topk_dist[5],
        "top20_med_abs_delta_err": topk_dist[20],
    }
    payload = {
        **d,
        "score": score,
        "prob": prob.astype(np.float32),
        "true_j": true_j,
        "argmax_delta": argmax_delta,
        "expected_delta": expected_delta.astype(np.float32),
        "median_delta": median_delta.astype(np.float32),
        "rank_true": rank_true,
        "p_true": p_true,
        "p_top": p_top,
    }
    return metrics, payload


def plot_payload(payload: dict, metrics: dict, out_dir: Path, a: argparse.Namespace) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = payload["md_eval"]
    states = payload["delta_s"]
    ext = [float(md[0]), float(md[-1]), float(states[0]), float(states[-1])]
    true_delta = payload["true_delta_s"]
    score = payload["score"]
    prob = payload["prob"]
    argmax_delta = payload["argmax_delta"]
    expected_delta = payload["expected_delta"]
    median_delta = payload["median_delta"]
    fig, axes = plt.subplots(5, 1, figsize=(15, 15), sharex=True)
    axes[0].imshow(score.T, aspect="auto", origin="lower", extent=ext, cmap="magma")
    axes[0].plot(md, true_delta, color="cyan", lw=1.2, label="true delta_S")
    axes[0].plot(md, argmax_delta, color="white", lw=0.8, alpha=0.8, label="argmax")
    axes[0].set_ylabel("delta_S")
    axes[0].set_title("Composite similarity score")
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].imshow(prob.T, aspect="auto", origin="lower", extent=ext, cmap="magma")
    axes[1].plot(md, true_delta, color="cyan", lw=1.2)
    axes[1].plot(md, argmax_delta, color="white", lw=0.8, alpha=0.8)
    axes[1].plot(md, expected_delta, color="#22c55e", lw=0.9, alpha=0.95, label="expected")
    axes[1].plot(md, median_delta, color="#f97316", lw=0.9, alpha=0.95, label="median")
    axes[1].set_ylabel("delta_S")
    axes[1].set_title("Row-softmax probability")
    axes[1].legend(fontsize=8, ncol=4)

    plot_stride = max(1, int(a.plot_stride))
    for i, row in enumerate(score):
        if i % plot_stride != 0:
            continue
        keep = separated_topk(row, states, a.topk_plot, a.nms_sep_ft)
        for r, j in enumerate(keep):
            axes[2].scatter(md[i], states[j], s=8 if r == 0 else 3, c="tab:purple", alpha=0.85 if r == 0 else 0.25)
    axes[2].plot(md, true_delta, color="black", lw=1.2, label="true delta_S")
    axes[2].set_ylim(states[0], states[-1])
    axes[2].set_ylabel("delta_S")
    axes[2].set_title(f"Separated top-{a.topk_plot} candidates")
    axes[2].legend(fontsize=8)

    axes[3].plot(md, payload["rank_true"], color="#7c3aed", lw=0.9, label="true rank")
    axes[3].axhline(5, color="gray", ls="--", lw=0.8)
    axes[3].axhline(20, color="gray", ls=":", lw=0.8)
    axes[3].set_ylabel("rank")
    axes[3].set_yscale("log")
    axes[3].legend(fontsize=8)

    axes[4].plot(md, payload["true_tvt"], color="black", lw=1.1, label="true TVT")
    axes[4].plot(md, payload["reference_s"] - payload["z_eval"], color="#4c78a8", lw=0.9, label="reference TVT")
    axes[4].plot(md, payload["argmax_delta"] + payload["reference_s"] - payload["z_eval"], color="#f58518", lw=0.8, alpha=0.8, label="argmax TVT")
    axes[4].plot(md, payload["expected_delta"] + payload["reference_s"] - payload["z_eval"], color="#22c55e", lw=0.9, alpha=0.95, label="expected TVT")
    axes[4].plot(md, payload["median_delta"] + payload["reference_s"] - payload["z_eval"], color="#ef4444", lw=0.9, alpha=0.95, label="median TVT")
    axes[4].set_ylabel("TVT")
    axes[4].set_xlabel("MD")
    axes[4].legend(fontsize=8, ncol=3)

    fig.suptitle(
        f"{payload['well']} | {payload['regime']} | "
        f"argmax={metrics['argmax_delta_rmse']:.1f}ft | "
        f"exp={metrics['expected_delta_rmse']:.1f} med={metrics['median_delta_rmse']:.1f} | "
        f"rank50={metrics['true_rank_median']:.1f} rank90={metrics['true_rank_p90']:.1f} | "
        f"top20_hit={100*metrics['top20_hit']:.1f}%",
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig(out_dir / f"{payload['regime']}__{payload['well']}__similarity.png", dpi=145)
    plt.close(fig)


def select_wells(a: argparse.Namespace) -> list[str]:
    if a.wells.strip().lower() != "auto":
        return [w.strip() for w in a.wells.split(",") if w.strip()]
    meta_path = Path(a.from_meta)
    if meta_path.exists():
        df = pd.read_csv(meta_path)
        return df["well"].dropna().astype(str).head(a.n_examples).tolist()
    root = Path(a.data_dir)
    return [p.name.replace("__horizontal_well.csv", "") for p in sorted(root.glob("*__horizontal_well.csv"))[: a.n_examples]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DEFAULT)
    ap.add_argument("--out-dir", default="outputs/structural_similarity_matrix_inspection")
    ap.add_argument("--from-meta", default="outputs/unet2d_structural_visual_hard_blend/meta.csv")
    ap.add_argument("--wells", default="auto")
    ap.add_argument("--n-examples", type=int, default=12)
    ap.add_argument("--reference-mode", choices=["hold_s", "dip_s", "blend_s"], default="blend_s")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--tail-ft", type=float, default=800.0)
    ap.add_argument("--max-visible", type=int, default=256)
    ap.add_argument("--blend-ft", type=float, default=1200.0)
    ap.add_argument("--blend-power", type=float, default=1.0)
    ap.add_argument("--delta-s-half-width", type=float, default=100.0)
    ap.add_argument("--delta-s-step", type=float, default=1.0)
    ap.add_argument("--smooth-win", type=int, default=7)
    ap.add_argument("--gr-weight", type=float, default=1.0)
    ap.add_argument("--dgr-weight", type=float, default=0.35)
    ap.add_argument("--center-weight", type=float, default=0.0)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--hit-ft", type=float, default=5.0)
    ap.add_argument("--nms-sep-ft", type=float, default=6.0)
    ap.add_argument("--topk-plot", type=int, default=8)
    ap.add_argument("--plot-stride", type=int, default=8)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--max-figures", type=int, default=12)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True), encoding="utf-8")
    rows = []
    plotted = 0
    for well in select_wells(args):
        metrics, payload = inspect_one(well, args)
        if metrics is None or payload is None:
            continue
        rows.append(metrics)
        if not args.no_figures and plotted < int(args.max_figures):
            plot_payload(payload, metrics, out_dir / "figures", args)
            plotted += 1
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "similarity_metrics.csv", index=False)
    if len(df):
        lines = [
            "# Structural Similarity Matrix Inspection",
            "",
            f"- examples: {len(df)}",
            f"- score: `{args.gr_weight}*GRcompat + {args.dgr_weight}*dGRcompat - {args.center_weight}*delta_norm^2`",
            "",
            "## Summary",
            "",
            df[[
                "argmax_delta_rmse",
                "expected_delta_rmse",
                "median_delta_rmse",
                "true_rank_median",
                "true_rank_p90",
                "top1_hit",
                "top5_hit",
                "top20_hit",
            ]].agg(["mean", "median"]).round(3).to_string(),
            "",
            "## By Regime",
            "",
            df.groupby("regime")[[
               "argmax_delta_rmse",
                "expected_delta_rmse",
                "median_delta_rmse",
                "true_rank_median",
                "true_rank_p90",
                "top1_hit",
                "top5_hit",
                "top20_hit",
            ]].agg(["count", "mean", "median"]).round(3).to_string(),
        ]
        (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(df.to_string(index=False))
    else:
        print("no cases inspected")


if __name__ == "__main__":
    main()
