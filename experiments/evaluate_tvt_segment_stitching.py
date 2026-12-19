#!/usr/bin/env python3
"""Evaluate local segment stitching without global Viterbi decoding.

Each adjacent pair of MD samples defines a segment.  The transition matcher
scores candidate pairs for that segment, then each endpoint receives estimates
from its adjacent segments.  Shared endpoints are averaged, optionally blended
with the local candidate matcher expectation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_tvt_transition_viterbi import (  # noqa: E402
    load_candidate_model,
    load_transition_model,
    normalize_score,
    prepare_base_arrays,
    prepared_for_candidate,
    prepared_for_transition,
    rmse,
    score_candidate_rows,
    score_transition_matrix,
    softmax_np,
    well_indices,
)
from train_tvt_candidate_matcher import (  # noqa: E402
    TYPE_ANCHOR,
    TYPE_ANCHOR_NEAR,
    TYPE_FAR_NEG,
    TYPE_HARD_GR_NEG,
    TYPE_NEAR_NEG,
    TYPE_POSITIVE,
    split_by_well,
)


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def softmax_flat(x: np.ndarray, temperature: float) -> np.ndarray:
    z = x.astype(np.float64).reshape(-1) / max(float(temperature), 1e-6)
    z -= np.max(z)
    p = np.exp(z)
    p /= max(float(np.sum(p)), 1e-12)
    return p.reshape(x.shape).astype(np.float32)


def segment_pair_distribution(
    emission_prev: np.ndarray,
    emission_cur: np.ndarray,
    transition_mat: np.ndarray,
    prev_tvt: np.ndarray,
    cur_tvt: np.ndarray,
    md_delta: float,
    transition_weight: float,
    emission_weight: float,
    velocity_penalty: float,
    temperature: float,
    prev_valid: np.ndarray | None = None,
    cur_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    trans = normalize_score(transition_mat)
    ep = normalize_score(emission_prev)
    ec = normalize_score(emission_cur)
    dt = max(float(md_delta), 1.0)
    vel = (cur_tvt[None, :] - prev_tvt[:, None]) / dt * 100.0
    penalty = float(velocity_penalty) * (vel / 5.0) ** 2
    score = (
        float(transition_weight) * trans
        + float(emission_weight) * (ep[:, None] + ec[None, :])
        - penalty
    )
    if prev_valid is not None:
        score = np.where(prev_valid[:, None].astype(bool), score, -1.0e6)
    if cur_valid is not None:
        score = np.where(cur_valid[None, :].astype(bool), score, -1.0e6)
    prob = softmax_flat(score, temperature=temperature)
    expected_prev = float(np.sum(prob * prev_tvt[:, None]))
    expected_cur = float(np.sum(prob * cur_tvt[None, :]))
    flat_top = int(np.argmax(score))
    top_prev_k, top_cur_k = np.unravel_index(flat_top, score.shape)
    info = {
        "top_prev": float(prev_tvt[top_prev_k]),
        "top_cur": float(cur_tvt[top_cur_k]),
        "top_score": float(score[top_prev_k, top_cur_k]),
        "top_prob": float(prob[top_prev_k, top_cur_k]),
        "entropy": float(-np.sum(prob.reshape(-1) * np.log(np.clip(prob.reshape(-1), 1e-9, None)))),
    }
    return np.asarray([expected_prev, expected_cur], dtype=np.float32), np.asarray(
        [prev_tvt[top_prev_k], cur_tvt[top_cur_k]], dtype=np.float32
    ), score.astype(np.float32), info


def stitch_endpoint_estimates(n: int, segment_values: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Average segment endpoint estimates into one pointwise trajectory."""
    sums = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)
    if weights is None:
        weights = np.ones(len(segment_values), dtype=np.float32)
    for s, endpoints in enumerate(segment_values):
        w = max(float(weights[s]), 1e-6)
        sums[s] += float(endpoints[0]) * w
        counts[s] += w
        sums[s + 1] += float(endpoints[1]) * w
        counts[s + 1] += w
    return (sums / np.maximum(counts, 1e-12)).astype(np.float32)


def plot_well(df: pd.DataFrame, out_path: Path, title: str) -> None:
    md = df["md"].to_numpy()
    true = df["true_tvt"].to_numpy()
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    ax[0].plot(md, true, color="black", lw=2, label="true")
    ax[0].plot(md, df["anchor_tvt"], color="#1f77b4", ls="--", label="anchor")
    ax[0].plot(md, df["local_expected"], color="#2ca02c", label="local expected")
    ax[0].plot(md, df["stitched_expected"], color="#d62728", label="stitched expected")
    ax[0].plot(md, df["best_blend"], color="#9467bd", label="best blend")
    ax[0].legend(ncol=5, fontsize=8)
    ax[0].set_ylabel("TVT")
    ax[0].grid(alpha=0.2)

    ax[1].plot(md, true - df["anchor_tvt"], color="black", lw=1.7, label="true-anchor")
    ax[1].plot(md, df["local_expected"] - df["anchor_tvt"], color="#2ca02c", label="local-anchor")
    ax[1].plot(md, df["stitched_expected"] - df["anchor_tvt"], color="#d62728", label="stitched-anchor")
    ax[1].plot(md, df["best_blend"] - df["anchor_tvt"], color="#9467bd", label="blend-anchor")
    ax[1].axhline(0, color="#1f77b4", ls="--", lw=1)
    ax[1].legend(ncol=4, fontsize=8)
    ax[1].set_ylabel("Delta TVT")
    ax[1].grid(alpha=0.2)

    ax[2].plot(md, np.abs(df["local_expected"] - true), color="#2ca02c", label="local error")
    ax[2].plot(md, np.abs(df["stitched_expected"] - true), color="#d62728", label="stitched error")
    ax[2].plot(md, np.abs(df["best_blend"] - true), color="#9467bd", label="blend error")
    ax[2].plot(md, np.abs(df["anchor_tvt"] - true), color="#1f77b4", ls="--", label="anchor error")
    ax[2].legend(ncol=4, fontsize=8)
    ax[2].set_xlabel("MD")
    ax[2].set_ylabel("|error| ft")
    ax[2].grid(alpha=0.2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def make_contact_sheet(out_dir: Path) -> None:
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return
    imgs = sorted(out_dir.glob("well_*.png"))
    if not imgs:
        return
    thumbs = []
    for imgp in imgs:
        im = Image.open(imgp).convert("RGB")
        im.thumbnail((620, 430))
        canvas = Image.new("RGB", (620, 455), "white")
        canvas.paste(im, ((620 - im.width) // 2, 0))
        ImageDraw.Draw(canvas).text((8, 435), imgp.name, fill=(0, 0, 0))
        thumbs.append(canvas)
    cols = 2
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 620, rows * 455), "white")
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * 620, (i // cols) * 455))
    sheet.save(out_dir / "contact_sheet.png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, default=Path("outputs/tvt_matching_candidate_dataset_v2_fine_anchor_priority"))
    p.add_argument("--candidate-run-dir", type=Path, default=Path("outputs/tvt_candidate_matcher_v2_no_raw_hard"))
    p.add_argument("--transition-run-dir", type=Path, default=Path("outputs/tvt_transition_matcher_v2_noleak_fast"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_segment_stitching_eval_v1"))
    p.add_argument("--transition-weights", default="0,0.25,0.5,0.75,1.0")
    p.add_argument("--emission-weights", default="0,0.25,0.5,1.0")
    p.add_argument("--blend-alphas", default="0,0.25,0.5,0.75,1.0")
    p.add_argument("--velocity-penalty", type=float, default=0.02)
    p.add_argument("--pair-temperature", type=float, default=2.0)
    p.add_argument("--expected-temperature", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--plot-wells", type=int, default=12)
    p.add_argument("--max-wells", type=int, default=0)
    p.add_argument(
        "--candidate-policy",
        choices=("inference", "no_positive", "all"),
        default="inference",
        help="inference excludes label-derived positive/near candidates.",
    )
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device)
    )
    cand_model, cand_ckpt, cand_cfg = load_candidate_model(args.candidate_run_dir, device)
    trans_model, trans_ckpt, _ = load_transition_model(args.transition_run_dir, device)
    base_data, standardized_query, raw_scalar = prepare_base_arrays(args.dataset_dir)
    cand_data = prepared_for_candidate(base_data, raw_scalar, cand_ckpt)
    trans_data = prepared_for_transition(base_data, raw_scalar, trans_ckpt)

    _, val_mask = split_by_well(base_data["well_id"], cand_cfg.val_frac, cand_cfg.seed)
    val_idx = np.flatnonzero(val_mask)
    emissions_all = score_candidate_rows(cand_model, cand_data, val_idx, device, args.batch_size)
    emissions_by_idx = {int(idx): emissions_all[i] for i, idx in enumerate(val_idx)}

    wells = well_indices(base_data, val_idx)
    transition_weights = parse_float_list(args.transition_weights)
    emission_weights = parse_float_list(args.emission_weights)
    blend_alphas = parse_float_list(args.blend_alphas)
    metrics_rows = []
    best_rows = []
    pred_rows = []

    for n_well, (well_id, idx) in enumerate(wells.items(), start=1):
        if args.max_wells > 0 and n_well > args.max_wells:
            break
        if len(idx) < 2:
            continue
        emission = np.vstack([emissions_by_idx[int(i)] for i in idx]).astype(np.float32)
        cand_tvt = base_data["candidate_tvt"][idx].astype(np.float32)
        valid_cand = np.ones_like(cand_tvt, dtype=bool)
        ctype = base_data["candidate_type"][idx].astype(np.int64)
        if args.candidate_policy == "no_positive":
            valid_cand = ctype != int(TYPE_POSITIVE)
        elif args.candidate_policy == "inference":
            valid_cand = np.isin(
                ctype,
                np.asarray([TYPE_HARD_GR_NEG, TYPE_FAR_NEG, TYPE_ANCHOR, TYPE_ANCHOR_NEAR], dtype=np.int64),
            )
        if np.any(~np.any(valid_cand, axis=1)):
            valid_cand[np.where(~np.any(valid_cand, axis=1))[0], :] = True
        emission_masked = np.where(valid_cand, emission, -1.0e6).astype(np.float32)
        true = base_data["true_tvt"][idx].astype(np.float32)
        anchor = base_data["anchor_tvt"][idx].astype(np.float32)
        md = base_data["md"][idx].astype(np.float32)
        local_prob = softmax_np(emission_masked, args.expected_temperature)
        local_expected = np.sum(local_prob * cand_tvt, axis=1)
        argmax_tvt = cand_tvt[np.arange(len(idx)), np.argmax(emission_masked, axis=1)]

        transition_mats = [
            score_transition_matrix(trans_model, trans_data, standardized_query, int(idx[i - 1]), int(idx[i]), device, args.batch_size)
            for i in range(1, len(idx))
        ]
        base = {
            "well_id": well_id,
            "n": int(len(idx)),
            "anchor_rmse": rmse(anchor - true),
            "local_expected_rmse": rmse(local_expected - true),
            "local_argmax_rmse": rmse(argmax_tvt - true),
        }
        best = None
        for tw in transition_weights:
            for ew in emission_weights:
                exp_segments = []
                top_segments = []
                conf = []
                for s, tmat in enumerate(transition_mats):
                    e_seg, top_seg, _, info = segment_pair_distribution(
                        emission[s],
                        emission[s + 1],
                        tmat,
                        cand_tvt[s],
                        cand_tvt[s + 1],
                        float(md[s + 1] - md[s]),
                        transition_weight=tw,
                        emission_weight=ew,
                        velocity_penalty=args.velocity_penalty,
                        temperature=args.pair_temperature,
                        prev_valid=valid_cand[s],
                        cur_valid=valid_cand[s + 1],
                    )
                    exp_segments.append(e_seg)
                    top_segments.append(top_seg)
                    conf.append(info["top_prob"])
                stitched_expected = stitch_endpoint_estimates(len(idx), np.vstack(exp_segments))
                stitched_conf_expected = stitch_endpoint_estimates(len(idx), np.vstack(exp_segments), np.asarray(conf, dtype=np.float32))
                stitched_top = stitch_endpoint_estimates(len(idx), np.vstack(top_segments))
                candidates = {
                    "stitched_expected": stitched_expected,
                    "stitched_conf_expected": stitched_conf_expected,
                    "stitched_top": stitched_top,
                }
                for method, pred in candidates.items():
                    row = dict(base)
                    row.update(
                        {
                            "transition_weight": float(tw),
                            "emission_weight": float(ew),
                            "blend_alpha": 1.0,
                            "method": method,
                            "pred_rmse": rmse(pred - true),
                            "pred_mae": float(np.mean(np.abs(pred - true))),
                        }
                    )
                    metrics_rows.append(row)
                    if best is None or row["pred_rmse"] < best["pred_rmse"]:
                        best = {**row, "pred": pred.copy(), "stitched_expected": stitched_expected.copy()}
                for alpha in blend_alphas:
                    pred = (1.0 - float(alpha)) * local_expected + float(alpha) * stitched_expected
                    row = dict(base)
                    row.update(
                        {
                            "transition_weight": float(tw),
                            "emission_weight": float(ew),
                            "blend_alpha": float(alpha),
                            "method": "blend_local_stitched_expected",
                            "pred_rmse": rmse(pred - true),
                            "pred_mae": float(np.mean(np.abs(pred - true))),
                        }
                    )
                    metrics_rows.append(row)
                    if best is None or row["pred_rmse"] < best["pred_rmse"]:
                        best = {**row, "pred": pred.copy(), "stitched_expected": stitched_expected.copy()}
        assert best is not None
        best_rows.append({k: v for k, v in best.items() if k not in {"pred", "stitched_expected"}})
        well_df = pd.DataFrame(
            {
                "well_id": well_id,
                "dataset_index": idx,
                "md": md,
                "true_tvt": true,
                "anchor_tvt": anchor,
                "local_expected": local_expected,
                "local_argmax": argmax_tvt,
                "stitched_expected": best["stitched_expected"],
                "best_blend": best["pred"],
                "best_method": best["method"],
                "best_transition_weight": best["transition_weight"],
                "best_emission_weight": best["emission_weight"],
                "best_blend_alpha": best["blend_alpha"],
            }
        )
        pred_rows.append(well_df)
        if n_well <= int(args.plot_wells):
            fig_name = f"well_{n_well:02d}_{well_id}_{best['method']}_tw{best['transition_weight']}_ew{best['emission_weight']}_a{best['blend_alpha']}.png"
            fig_name = fig_name.replace(".", "p")
            title = (
                f"{well_id} | {best['method']} tw={best['transition_weight']:g} ew={best['emission_weight']:g} "
                f"a={best['blend_alpha']:g} | pred={best['pred_rmse']:.2f} "
                f"local={base['local_expected_rmse']:.2f} anchor={base['anchor_rmse']:.2f}"
            )
            plot_well(well_df, args.out_dir / fig_name, title)
        if n_well % 25 == 0:
            print(f"[stitch] wells={n_well}/{len(wells)}", flush=True)

    metric_df = pd.DataFrame(metrics_rows)
    best_df = pd.DataFrame(best_rows)
    pred_df = pd.concat(pred_rows, ignore_index=True)
    metric_df.to_csv(args.out_dir / "per_well_method_metrics.csv", index=False)
    best_df.to_csv(args.out_dir / "best_per_well.csv", index=False)
    pred_df.to_csv(args.out_dir / "stitched_predictions.csv", index=False)

    summary = []
    group_cols = ["method", "transition_weight", "emission_weight", "blend_alpha"]
    for key, g in metric_df.groupby(group_cols):
        method, tw, ew, alpha = key
        summary.append(
            {
                "method": method,
                "transition_weight": float(tw),
                "emission_weight": float(ew),
                "blend_alpha": float(alpha),
                "mean_pred_rmse": float(g["pred_rmse"].mean()),
                "median_pred_rmse": float(g["pred_rmse"].median()),
                "mean_local_expected_rmse": float(g["local_expected_rmse"].mean()),
                "median_local_expected_rmse": float(g["local_expected_rmse"].median()),
                "mean_anchor_rmse": float(g["anchor_rmse"].mean()),
                "median_anchor_rmse": float(g["anchor_rmse"].median()),
                "win_vs_local_frac": float(np.mean(g["pred_rmse"] < g["local_expected_rmse"])),
                "win_vs_anchor_frac": float(np.mean(g["pred_rmse"] < g["anchor_rmse"])),
            }
        )
    summary_df = pd.DataFrame(summary).sort_values(["mean_pred_rmse", "median_pred_rmse"])
    summary_df.to_csv(args.out_dir / "summary_by_method.csv", index=False)
    payload = {
        "top_methods": summary_df.head(20).to_dict(orient="records"),
        "best_per_well_mean_rmse": float(best_df["pred_rmse"].mean()),
        "best_per_well_median_rmse": float(best_df["pred_rmse"].median()),
        "best_per_well_win_vs_local": float(np.mean(best_df["pred_rmse"] < best_df["local_expected_rmse"])),
        "best_per_well_win_vs_anchor": float(np.mean(best_df["pred_rmse"] < best_df["anchor_rmse"])),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    make_contact_sheet(args.out_dir)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
