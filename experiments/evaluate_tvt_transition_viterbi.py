#!/usr/bin/env python3
"""Decode TVT trajectories with local emissions plus learned transition scores."""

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

from train_tvt_candidate_matcher import (  # noqa: E402
    CFG as CandidateCFG,
    TVTCandidateMatcher,
    candidate_scalar_features,
    load_dataset,
    robust_row_standardize,
    split_by_well,
)
from train_tvt_transition_matcher import (  # noqa: E402
    CFG as TransitionCFG,
    TVTTransitionMatcher,
    query_stats,
)


def standardize_with(mean: np.ndarray, std: np.ndarray, x: np.ndarray) -> np.ndarray:
    std = std.copy()
    std[~np.isfinite(std) | (std < 1e-6)] = 1.0
    y = (x - mean) / std
    return np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def load_candidate_model(run_dir: Path, device: torch.device) -> tuple[TVTCandidateMatcher, dict, CandidateCFG]:
    ckpt = torch.load(run_dir / "best_candidate_matcher.pt", map_location=device, weights_only=False)
    cfg = CandidateCFG(**ckpt["cfg"])
    model = TVTCandidateMatcher(
        trajectory_dim=int(np.asarray(ckpt["trajectory_mean"]).shape[-1]),
        scalar_dim=int(np.asarray(ckpt["scalar_mean"]).shape[-1]),
        hidden=cfg.hidden,
        emb_dim=cfg.emb_dim,
        dropout=cfg.dropout,
        score_raw_residual=cfg.score_raw_residual,
        raw_temperature=cfg.raw_temperature,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt, cfg


def load_transition_model(run_dir: Path, device: torch.device) -> tuple[TVTTransitionMatcher, dict, TransitionCFG]:
    ckpt = torch.load(run_dir / "best_transition_matcher.pt", map_location=device, weights_only=False)
    cfg = TransitionCFG(**ckpt["cfg"])
    model = TVTTransitionMatcher(
        numeric_dim=int(ckpt["numeric_dim"]),
        hidden=cfg.hidden,
        emb_dim=cfg.emb_dim,
        dropout=cfg.dropout,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt, cfg


def prepare_base_arrays(dataset_dir: Path) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    data = load_dataset(dataset_dir)
    data["query_gr"] = robust_row_standardize(data["query_gr"])
    standardized_query = data["query_gr"].astype(np.float32).copy()
    flat_c = data["candidate_gr"].reshape(-1, data["candidate_gr"].shape[-1])
    data["candidate_gr"] = robust_row_standardize(flat_c).reshape(data["candidate_gr"].shape)
    raw_scalar = candidate_scalar_features(data)
    return data, standardized_query, raw_scalar


def prepared_for_candidate(data: dict[str, np.ndarray], scalar: np.ndarray, ckpt: dict) -> dict[str, np.ndarray]:
    out = dict(data)
    out["trajectory"] = standardize_with(
        np.asarray(ckpt["trajectory_mean"], dtype=np.float32),
        np.asarray(ckpt["trajectory_std"], dtype=np.float32),
        data["trajectory"].astype(np.float32),
    )
    out["candidate_scalar"] = standardize_with(
        np.asarray(ckpt["scalar_mean"], dtype=np.float32),
        np.asarray(ckpt["scalar_std"], dtype=np.float32),
        scalar.astype(np.float32),
    )
    return out


def prepared_for_transition(data: dict[str, np.ndarray], scalar: np.ndarray, ckpt: dict) -> dict[str, np.ndarray]:
    out = dict(data)
    out["trajectory"] = standardize_with(
        np.asarray(ckpt["trajectory_mean"], dtype=np.float32),
        np.asarray(ckpt["trajectory_std"], dtype=np.float32),
        data["trajectory"].astype(np.float32),
    )
    out["candidate_scalar"] = standardize_with(
        np.asarray(ckpt["scalar_mean"], dtype=np.float32),
        np.asarray(ckpt["scalar_std"], dtype=np.float32),
        scalar.astype(np.float32),
    )
    return out


@torch.no_grad()
def score_candidate_rows(
    model: TVTCandidateMatcher,
    data: dict[str, np.ndarray],
    indices: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    scores = []
    for start in range(0, len(indices), batch_size):
        idx = indices[start : start + batch_size]
        q = torch.from_numpy(data["query_gr"][idx].astype(np.float32)).to(device)
        c = torch.from_numpy(data["candidate_gr"][idx].astype(np.float32)).to(device)
        tr = torch.from_numpy(data["trajectory"][idx].astype(np.float32)).to(device)
        sc = torch.from_numpy(data["candidate_scalar"][idx].astype(np.float32)).to(device)
        raw = torch.from_numpy(data["raw_gr_similarity"][idx].astype(np.float32)).to(device)
        scores.append(model(q, c, tr, sc, raw).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(scores, axis=0)


def softmax_np(scores: np.ndarray, temperature: float = 2.0) -> np.ndarray:
    z = scores.astype(np.float64) / max(float(temperature), 1e-6)
    z -= np.max(z, axis=1, keepdims=True)
    p = np.exp(z)
    p /= np.maximum(np.sum(p, axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32)


def normalize_score(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = x.astype(np.float32)
    return (x - np.mean(x)) / max(float(np.std(x)), eps)


def transition_numeric_features(
    data: dict[str, np.ndarray],
    raw_query: np.ndarray,
    prev_idx: int,
    cur_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    prev_cand = data["candidate_tvt"][prev_idx].astype(np.float32)
    cur_cand = data["candidate_tvt"][cur_idx].astype(np.float32)
    k = len(prev_cand)
    pp, cc = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    prev_k = pp.reshape(-1)
    cur_k = cc.reshape(-1)

    prev_tvt = prev_cand[prev_k]
    cur_tvt = cur_cand[cur_k]
    md_delta = float(data["md"][cur_idx] - data["md"][prev_idx])
    delta_tvt = cur_tvt - prev_tvt
    velocity = delta_tvt / max(md_delta, 1.0) * 100.0
    anchor_prev = float(data["anchor_tvt"][prev_idx])
    anchor_cur = float(data["anchor_tvt"][cur_idx])
    scalar_prev = data["candidate_scalar"][prev_idx][prev_k]
    scalar_cur = data["candidate_scalar"][cur_idx][cur_k]
    traj_prev = data["trajectory"][prev_idx]
    traj_cur = data["trajectory"][cur_idx]
    traj = np.repeat(
        np.concatenate([traj_prev, traj_cur, traj_cur - traj_prev]).astype(np.float32)[None, :],
        len(prev_k),
        axis=0,
    )
    qstats = np.repeat(
        np.concatenate(
            [
                query_stats(raw_query[prev_idx][None, :])[0],
                query_stats(raw_query[cur_idx][None, :])[0],
                query_stats((raw_query[cur_idx] - raw_query[prev_idx])[None, :])[0],
            ]
        )[None, :].astype(np.float32),
        len(prev_k),
        axis=0,
    )
    numeric = np.concatenate(
        [
            ((prev_tvt - anchor_prev) / 100.0)[:, None],
            ((cur_tvt - anchor_cur) / 100.0)[:, None],
            (delta_tvt / 20.0)[:, None],
            (velocity / 5.0)[:, None],
            np.full((len(prev_k), 1), md_delta / 100.0, dtype=np.float32),
            scalar_prev,
            scalar_cur,
            traj,
            qstats,
        ],
        axis=1,
    )
    return prev_k, cur_k, np.nan_to_num(numeric).astype(np.float32), prev_tvt, cur_tvt


@torch.no_grad()
def score_transition_matrix(
    model: TVTTransitionMatcher,
    data: dict[str, np.ndarray],
    raw_query: np.ndarray,
    prev_idx: int,
    cur_idx: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    prev_k, cur_k, numeric, _, _ = transition_numeric_features(data, raw_query, prev_idx, cur_idx)
    q_prev = np.repeat(data["query_gr"][prev_idx][None, :], len(prev_k), axis=0)
    q_cur = np.repeat(data["query_gr"][cur_idx][None, :], len(prev_k), axis=0)
    c_prev = data["candidate_gr"][prev_idx][prev_k]
    c_cur = data["candidate_gr"][cur_idx][cur_k]
    scores = []
    for start in range(0, len(prev_k), batch_size):
        sl = slice(start, start + batch_size)
        out = model(
            torch.from_numpy(q_prev[sl].astype(np.float32)).to(device),
            torch.from_numpy(q_cur[sl].astype(np.float32)).to(device),
            torch.from_numpy(c_prev[sl].astype(np.float32)).to(device),
            torch.from_numpy(c_cur[sl].astype(np.float32)).to(device),
            torch.from_numpy(numeric[sl].astype(np.float32)).to(device),
        )
        scores.append(out.detach().cpu().numpy().astype(np.float32))
    k = data["candidate_tvt"].shape[1]
    return np.concatenate(scores, axis=0).reshape(k, k)


def viterbi_decode(
    emission: np.ndarray,
    transition_mats: list[np.ndarray],
    candidate_tvt: np.ndarray,
    md: np.ndarray,
    transition_weight: float,
    velocity_penalty: float,
) -> np.ndarray:
    n, k = emission.shape
    emit = np.vstack([normalize_score(row) for row in emission])
    dp = emit[0].copy()
    back = np.zeros((n, k), dtype=np.int16)
    for i in range(1, n):
        trans = normalize_score(transition_mats[i - 1])
        prev = candidate_tvt[i - 1][:, None]
        cur = candidate_tvt[i][None, :]
        dt = max(float(md[i] - md[i - 1]), 1.0)
        vel = (cur - prev) / dt * 100.0
        penalty = float(velocity_penalty) * (vel / 5.0) ** 2
        score = dp[:, None] + emit[i][None, :] + float(transition_weight) * trans - penalty
        back[i] = np.argmax(score, axis=0).astype(np.int16)
        dp = np.max(score, axis=0)
    path = np.zeros(n, dtype=np.int64)
    path[-1] = int(np.argmax(dp))
    for i in range(n - 1, 0, -1):
        path[i - 1] = int(back[i, path[i]])
    return path


def transition_rows(data: dict[str, np.ndarray], indices: np.ndarray) -> list[tuple[int, int]]:
    df = pd.DataFrame(
        {
            "idx": indices,
            "well_id": data["well_id"][indices].astype(str),
            "md": data["md"][indices].astype(np.float32),
        }
    )
    pairs = []
    for _, g in df.sort_values(["well_id", "md"]).groupby("well_id"):
        idx = g["idx"].to_numpy(np.int64)
        pairs.extend((int(a), int(b)) for a, b in zip(idx[:-1], idx[1:]))
    return pairs


def well_indices(data: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    df = pd.DataFrame(
        {
            "idx": indices,
            "well_id": data["well_id"][indices].astype(str),
            "md": data["md"][indices].astype(np.float32),
        }
    )
    return {str(w): g.sort_values("md")["idx"].to_numpy(np.int64) for w, g in df.groupby("well_id")}


def rmse(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x.astype(np.float32)))))


def plot_well(df: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    md = df["md"].to_numpy()
    true = df["true_tvt"].to_numpy()
    ax[0].plot(md, true, color="black", lw=2, label="true")
    ax[0].plot(md, df["anchor_tvt"], color="#1f77b4", ls="--", label="anchor")
    ax[0].plot(md, df["expected_tvt"], color="#2ca02c", label="local expected")
    ax[0].plot(md, df["viterbi_tvt"], color="#d62728", label="transition Viterbi")
    ax[0].plot(md, df["argmax_tvt"], color="#ff7f0e", alpha=0.6, label="local argmax")
    ax[0].legend(ncol=5, fontsize=8)
    ax[0].set_ylabel("TVT")
    ax[0].grid(alpha=0.2)

    ax[1].plot(md, true - df["anchor_tvt"], color="black", lw=1.7, label="true-anchor")
    ax[1].plot(md, df["expected_tvt"] - df["anchor_tvt"], color="#2ca02c", label="expected-anchor")
    ax[1].plot(md, df["viterbi_tvt"] - df["anchor_tvt"], color="#d62728", label="viterbi-anchor")
    ax[1].axhline(0, color="#1f77b4", ls="--", lw=1)
    ax[1].legend(ncol=3, fontsize=8)
    ax[1].set_ylabel("Delta TVT")
    ax[1].grid(alpha=0.2)

    ax[2].plot(md, np.abs(df["expected_tvt"] - true), color="#2ca02c", label="expected error")
    ax[2].plot(md, np.abs(df["viterbi_tvt"] - true), color="#d62728", label="viterbi error")
    ax[2].plot(md, np.abs(df["anchor_tvt"] - true), color="#1f77b4", ls="--", label="anchor error")
    ax[2].legend(ncol=3, fontsize=8)
    ax[2].set_xlabel("MD")
    ax[2].set_ylabel("|error| ft")
    ax[2].grid(alpha=0.2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, default=Path("outputs/tvt_matching_candidate_dataset_v2_fine_anchor_priority"))
    p.add_argument("--candidate-run-dir", type=Path, default=Path("outputs/tvt_candidate_matcher_v2_no_raw_hard"))
    p.add_argument("--transition-run-dir", type=Path, default=Path("outputs/tvt_transition_matcher_v2_noleak_fast"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_transition_viterbi_eval_v1"))
    p.add_argument("--transition-weights", default="0,0.5,1,2,4")
    p.add_argument("--velocity-penalty", type=float, default=0.02)
    p.add_argument("--expected-temperature", type=float, default=2.0)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--plot-wells", type=int, default=12)
    p.add_argument("--max-wells", type=int, default=0)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    cand_model, cand_ckpt, cand_cfg = load_candidate_model(args.candidate_run_dir, device)
    trans_model, trans_ckpt, trans_cfg = load_transition_model(args.transition_run_dir, device)
    base_data, raw_query, raw_scalar = prepare_base_arrays(args.dataset_dir)
    cand_data = prepared_for_candidate(base_data, raw_scalar, cand_ckpt)
    trans_data = prepared_for_transition(base_data, raw_scalar, trans_ckpt)

    _, val_mask = split_by_well(base_data["well_id"], cand_cfg.val_frac, cand_cfg.seed)
    val_idx = np.flatnonzero(val_mask)
    emissions_all = score_candidate_rows(cand_model, cand_data, val_idx, device, args.batch_size)
    emissions_by_idx = {int(idx): emissions_all[i] for i, idx in enumerate(val_idx)}

    wells = well_indices(base_data, val_idx)
    transition_weights = parse_float_list(args.transition_weights)
    all_rows = []
    metrics_rows = []
    figure_rows = []

    for n_well, (well_id, idx) in enumerate(wells.items(), start=1):
        if args.max_wells > 0 and n_well > args.max_wells:
            break
        if len(idx) < 2:
            continue
        emission = np.vstack([emissions_by_idx[int(i)] for i in idx])
        cand_tvt = base_data["candidate_tvt"][idx].astype(np.float32)
        true = base_data["true_tvt"][idx].astype(np.float32)
        anchor = base_data["anchor_tvt"][idx].astype(np.float32)
        md = base_data["md"][idx].astype(np.float32)
        prob = softmax_np(emission, args.expected_temperature)
        expected = np.sum(prob * cand_tvt, axis=1)
        argmax_path = np.argmax(emission, axis=1)
        argmax_tvt = cand_tvt[np.arange(len(idx)), argmax_path]
        oracle_path = np.argmin(np.abs(cand_tvt - true[:, None]), axis=1)
        oracle_tvt = cand_tvt[np.arange(len(idx)), oracle_path]
        transition_mats = [
            score_transition_matrix(
                trans_model,
                trans_data,
                raw_query,
                int(idx[i - 1]),
                int(idx[i]),
                device,
                args.batch_size,
            )
            for i in range(1, len(idx))
        ]
        base_row = {
            "well_id": well_id,
            "n": int(len(idx)),
            "anchor_rmse": rmse(anchor - true),
            "argmax_rmse": rmse(argmax_tvt - true),
            "expected_rmse": rmse(expected - true),
            "oracle_rmse": rmse(oracle_tvt - true),
        }
        best_tvt = None
        best_path = None
        best_weight = None
        best_rmse = float("inf")
        for tw in transition_weights:
            path = viterbi_decode(emission, transition_mats, cand_tvt, md, tw, args.velocity_penalty)
            vtvt = cand_tvt[np.arange(len(idx)), path]
            cur_rmse = rmse(vtvt - true)
            row = dict(base_row)
            row["transition_weight"] = float(tw)
            row["viterbi_rmse"] = cur_rmse
            metrics_rows.append(row)
            if cur_rmse < best_rmse:
                best_rmse = cur_rmse
                best_tvt = vtvt
                best_path = path
                best_weight = float(tw)
        assert best_tvt is not None
        well_df = pd.DataFrame(
            {
                "well_id": well_id,
                "dataset_index": idx,
                "md": md,
                "true_tvt": true,
                "anchor_tvt": anchor,
                "argmax_tvt": argmax_tvt,
                "expected_tvt": expected,
                "oracle_tvt": oracle_tvt,
                "viterbi_tvt": best_tvt,
                "best_transition_weight": best_weight,
            }
        )
        all_rows.append(well_df)
        if n_well <= int(args.plot_wells):
            fig_name = f"well_{n_well:02d}_{well_id}_w{str(best_weight).replace('.', 'p')}.png"
            title = (
                f"{well_id} best_w={best_weight:g} | vit={best_rmse:.2f} "
                f"expected={base_row['expected_rmse']:.2f} anchor={base_row['anchor_rmse']:.2f}"
            )
            plot_well(well_df, args.out_dir / fig_name, title)
            figure_rows.append({"well_id": well_id, "figure": fig_name, **base_row, "best_weight": best_weight, "best_viterbi_rmse": best_rmse})
        if n_well % 25 == 0:
            print(f"[viterbi] wells={n_well}/{len(wells)}", flush=True)

    pred_df = pd.concat(all_rows, ignore_index=True)
    metric_df = pd.DataFrame(metrics_rows)
    pred_df.to_csv(args.out_dir / "viterbi_predictions.csv", index=False)
    metric_df.to_csv(args.out_dir / "per_well_weight_metrics.csv", index=False)
    pd.DataFrame(figure_rows).to_csv(args.out_dir / "figure_wells.csv", index=False)

    summary_rows = []
    for tw, g in metric_df.groupby("transition_weight"):
        summary_rows.append(
            {
                "transition_weight": float(tw),
                "mean_viterbi_rmse": float(g["viterbi_rmse"].mean()),
                "median_viterbi_rmse": float(g["viterbi_rmse"].median()),
                "mean_expected_rmse": float(g["expected_rmse"].mean()),
                "median_expected_rmse": float(g["expected_rmse"].median()),
                "mean_anchor_rmse": float(g["anchor_rmse"].mean()),
                "median_anchor_rmse": float(g["anchor_rmse"].median()),
                "win_vs_expected_frac": float(np.mean(g["viterbi_rmse"] < g["expected_rmse"])),
                "win_vs_anchor_frac": float(np.mean(g["viterbi_rmse"] < g["anchor_rmse"])),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out_dir / "summary_by_transition_weight.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(json.dumps(summary_rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
