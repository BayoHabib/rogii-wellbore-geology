#!/usr/bin/env python3
"""Evaluate TVT-continuity Viterbi reranking for GR/Typewell matcher logits.

The matcher scores each MD row independently. This script keeps those local
scores as emissions and adds a sequence-level continuity prior:

    score(path) = sum_i emission_i[k_i]
                - lambda * rho((TVT_i[k_i] - TVT_{i-1}[k_{i-1]) / dMD_i)

where rho is either L1 or L2. The goal is to test whether near/anchor
confusions are reduced when isolated local wins must remain coherent along the
well.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover - runtime dependent
    plt = None

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.gr_typewell_dataloader import (  # noqa: E402
    create_matching_dataloader,
    inspect_matching_shards,
    list_matching_shards,
    split_matching_indices_by_well,
    split_matching_indices_by_well_fold,
)
from models.gr_typewell_matcher import GRTypewellMatcher, MatcherConfig  # noqa: E402
from models.gr_typewell_viterbi import viterbi_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="outputs/tvt_matching_candidate_dataset_full")
    parser.add_argument("--checkpoint", default="outputs/gr_typewell_matcher_v11_smart_contrast_run01/best_recall_at_1.pt")
    parser.add_argument("--out-dir", default="outputs/gr_typewell_matcher_v11_smart_contrast_run01/viterbi_coherence")
    parser.add_argument("--transition-weights", default="0,0.02,0.05,0.1,0.2,0.5,1.0,2.0")
    parser.add_argument("--penalty", choices=("l1", "l2"), default="l1")
    parser.add_argument("--velocity-scale-ft-per-100ft", type=float, default=5.0)
    parser.add_argument("--emission-temperature", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--viterbi-backend", choices=("numpy", "torch"), default="numpy")
    parser.add_argument("--viterbi-device", default="auto")
    parser.add_argument("--n-folds", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--plot-wells", type=int, default=16)
    parser.add_argument("--max-wells", type=int, default=0)
    return parser.parse_args()


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_model(checkpoint_path: str | Path, device: torch.device) -> tuple[GRTypewellMatcher, dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    cfg = checkpoint.get("config", {})
    model = GRTypewellMatcher(
        MatcherConfig(
            query_channels=1,
            candidate_channels=1,
            trajectory_dim=int(cfg.get("trajectory_dim", 8)),
            candidate_feature_dim=int(cfg.get("candidate_feature_dim", 12)),
            hidden=int(cfg.get("hidden", 96)),
            embedding_dim=int(cfg.get("embedding_dim", 128)),
            pair_hidden=int(cfg.get("pair_hidden", 128)),
            dropout=float(cfg.get("dropout", 0.10)),
            candidate_context_layers=int(cfg.get("candidate_context_layers", 1)),
            candidate_context_heads=int(cfg.get("candidate_context_heads", 4)),
            local_rerank_hidden=int(cfg.get("local_rerank_hidden", 64)),
            local_rerank_weight=float(cfg.get("local_rerank_weight", 0.25)),
            anchor_aware_score=bool(cfg.get("anchor_aware_score", False)),
            anchor_aware_hidden=int(cfg.get("anchor_aware_hidden", 32)),
        )
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, checkpoint


def load_row_metadata(shards: list[Path]) -> dict[str, np.ndarray]:
    chunks: dict[str, list[np.ndarray]] = {key: [] for key in ["well_id", "md"]}
    for info in inspect_matching_shards(shards):
        with np.load(info.path, allow_pickle=False) as archive:
            chunks["well_id"].append(np.asarray(archive["well_id"]).astype(str))
            chunks["md"].append(np.asarray(archive["md"], dtype=np.float32))
    return {key: np.concatenate(value, axis=0) for key, value in chunks.items()}


def stable_softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    z = scores.astype(np.float64) / max(float(temperature), 1e-6)
    z -= np.max(z, axis=1, keepdims=True)
    p = np.exp(z)
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32)


@torch.no_grad()
def score_validation(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[int, dict[str, np.ndarray]], dict]:
    device = resolve_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    cfg = checkpoint.get("config", {})
    shards = list_matching_shards(args.dataset_dir)
    metadata = load_row_metadata(shards)
    if int(args.n_folds) > 0:
        _, val_indices = split_matching_indices_by_well_fold(
            shards,
            n_folds=int(args.n_folds),
            fold=int(args.fold),
            seed=int(cfg.get("seed", 1337)),
        )
    else:
        _, val_indices = split_matching_indices_by_well(
            shards,
            val_fraction=float(cfg.get("val_fraction", 0.20)),
            seed=int(cfg.get("seed", 1337)),
        )
    if int(args.max_wells) > 0:
        val_set = set(np.asarray(val_indices, dtype=np.int64).tolist())
        val_meta = pd.DataFrame(
            {
                "global_index": np.arange(len(metadata["well_id"]), dtype=np.int64),
                "well_id": metadata["well_id"],
                "md": metadata["md"],
            }
        )
        val_meta = val_meta[val_meta["global_index"].isin(val_set)].sort_values(["well_id", "md"])
        chosen = val_meta["well_id"].drop_duplicates().head(int(args.max_wells)).to_numpy()
        val_indices = val_meta[val_meta["well_id"].isin(set(chosen.tolist()))]["global_index"].to_numpy(np.int64)
    _, loader = create_matching_dataloader(
        args.dataset_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        shuffle=False,
        indices=val_indices,
    )

    rows: list[dict] = []
    arrays: dict[int, dict[str, np.ndarray]] = {}
    for batch in loader:
        candidate_mask = batch["candidate_mask"].to(device)
        candidate_valid = candidate_mask.any(dim=-1)
        outputs = model(
            batch["query"].to(device),
            batch["candidates"].to(device),
            query_mask=batch["query_mask"].to(device),
            candidate_mask=candidate_mask,
            candidate_valid=candidate_valid,
            trajectory=batch["trajectory"].to(device),
            candidate_features=batch["candidate_features"].to(device),
        )
        scores = outputs["score_logits"].detach().float().cpu().numpy()
        candidate_tvt = batch["candidate_tvt"].numpy()
        true_tvt = batch["true_tvt"].numpy()
        anchor_tvt = batch["anchor_tvt"].numpy()
        target = batch["target_index"].numpy()
        candidate_type = batch["candidate_type"].numpy()
        global_index = batch["global_index"].numpy()
        prob = stable_softmax(scores, args.emission_temperature)
        expected_tvt = np.sum(prob * candidate_tvt, axis=1)
        pred = np.argmax(scores, axis=1)
        target_score = scores[np.arange(scores.shape[0]), target]
        ranks = np.sum(scores > target_score[:, None], axis=1) + 1
        for local_i, global_i in enumerate(global_index):
            gi = int(global_i)
            arrays[gi] = {
                "scores": scores[local_i].astype(np.float32),
                "candidate_tvt": candidate_tvt[local_i].astype(np.float32),
                "candidate_type": candidate_type[local_i].astype(np.int16),
            }
            rows.append(
                {
                    "global_index": gi,
                    "well_id": str(metadata["well_id"][gi]),
                    "md": float(metadata["md"][gi]),
                    "true_tvt": float(true_tvt[local_i]),
                    "anchor_tvt": float(anchor_tvt[local_i]),
                    "local_argmax_index": int(pred[local_i]),
                    "target_index": int(target[local_i]),
                    "local_argmax_tvt": float(candidate_tvt[local_i, pred[local_i]]),
                    "expected_tvt": float(expected_tvt[local_i]),
                    "target_rank": int(ranks[local_i]),
                    "local_pred_type": int(candidate_type[local_i, pred[local_i]]),
                }
            )
    return pd.DataFrame(rows), arrays, checkpoint


def rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(error.astype(np.float32)))))


def evaluate_paths(rows: pd.DataFrame, arrays: dict[int, dict[str, np.ndarray]], args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    weights = parse_float_list(args.transition_weights)
    prediction_rows: list[pd.DataFrame] = []
    metric_rows: list[dict] = []
    for well_id, group in rows.sort_values(["well_id", "md"]).groupby("well_id", sort=False):
        if len(group) < 2:
            continue
        idx = group["global_index"].to_numpy(np.int64)
        emissions = np.stack([arrays[int(i)]["scores"] for i in idx], axis=0)
        candidate_tvt = np.stack([arrays[int(i)]["candidate_tvt"] for i in idx], axis=0)
        candidate_type = np.stack([arrays[int(i)]["candidate_type"] for i in idx], axis=0)
        true_tvt = group["true_tvt"].to_numpy(np.float32)
        anchor_tvt = group["anchor_tvt"].to_numpy(np.float32)
        md = group["md"].to_numpy(np.float32)
        target = group["target_index"].to_numpy(np.int64)
        local_path = group["local_argmax_index"].to_numpy(np.int64)
        expected_tvt = group["expected_tvt"].to_numpy(np.float32)
        for weight in weights:
            path = viterbi_path(
                emissions,
                candidate_tvt,
                md,
                transition_weight=weight,
                velocity_scale=args.velocity_scale_ft_per_100ft,
                penalty=args.penalty,
                backend=args.viterbi_backend,
                device=args.viterbi_device,
            )
            vtvt = candidate_tvt[np.arange(len(path)), path]
            vtype = candidate_type[np.arange(len(path)), path]
            metric_rows.append(
                {
                    "well_id": well_id,
                    "n": int(len(path)),
                    "transition_weight": float(weight),
                    "local_recall_at_1": float(np.mean(local_path == target)),
                    "viterbi_recall_at_1": float(np.mean(path == target)),
                    "local_rmse": rmse(candidate_tvt[np.arange(len(path)), local_path] - true_tvt),
                    "expected_rmse": rmse(expected_tvt - true_tvt),
                    "viterbi_rmse": rmse(vtvt - true_tvt),
                    "anchor_rmse": rmse(anchor_tvt - true_tvt),
                    "local_sse": float(np.sum(np.square(candidate_tvt[np.arange(len(path)), local_path] - true_tvt))),
                    "expected_sse": float(np.sum(np.square(expected_tvt - true_tvt))),
                    "viterbi_sse": float(np.sum(np.square(vtvt - true_tvt))),
                    "anchor_sse": float(np.sum(np.square(anchor_tvt - true_tvt))),
                    "local_hits": int(np.sum(local_path == target)),
                    "viterbi_hits": int(np.sum(path == target)),
                    "viterbi_near_frac": float(np.mean(vtype == 1)),
                    "viterbi_anchor_frac": float(np.mean(vtype == 4)),
                    "viterbi_positive_frac": float(np.mean(vtype == 0)),
                }
            )
            if weight == weights[0]:
                continue
            prediction_rows.append(
                pd.DataFrame(
                    {
                        "well_id": well_id,
                        "global_index": idx,
                        "md": md,
                        "true_tvt": true_tvt,
                        "anchor_tvt": anchor_tvt,
                        "local_argmax_tvt": candidate_tvt[np.arange(len(path)), local_path],
                        "expected_tvt": expected_tvt,
                        "viterbi_tvt": vtvt,
                        "target_index": target,
                        "local_index": local_path,
                        "viterbi_index": path,
                        "viterbi_type": vtype,
                        "transition_weight": float(weight),
                    }
                )
            )
    pred = pd.concat(prediction_rows, ignore_index=True) if prediction_rows else pd.DataFrame()
    metrics = pd.DataFrame(metric_rows)
    return pred, metrics


def summarize_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for weight, group in metrics.groupby("transition_weight"):
        n = group["n"].to_numpy(np.float64)
        total_n = max(float(n.sum()), 1.0)
        w = n / total_n
        rows.append(
            {
                "transition_weight": float(weight),
                "local_recall_at_1": float(group["local_hits"].sum() / total_n),
                "viterbi_recall_at_1": float(group["viterbi_hits"].sum() / total_n),
                "local_rmse": float(np.sqrt(group["local_sse"].sum() / total_n)),
                "expected_rmse": float(np.sqrt(group["expected_sse"].sum() / total_n)),
                "viterbi_rmse": float(np.sqrt(group["viterbi_sse"].sum() / total_n)),
                "anchor_rmse": float(np.sqrt(group["anchor_sse"].sum() / total_n)),
                "viterbi_near_frac": float(np.sum(w * group["viterbi_near_frac"])),
                "viterbi_anchor_frac": float(np.sum(w * group["viterbi_anchor_frac"])),
                "viterbi_positive_frac": float(np.sum(w * group["viterbi_positive_frac"])),
            }
        )
    return pd.DataFrame(rows).sort_values("transition_weight")


def plot_examples(pred: pd.DataFrame, metrics: pd.DataFrame, summary: pd.DataFrame, out_dir: Path, plot_wells: int) -> None:
    if plt is None:
        return
    best_weight = float(summary.sort_values("viterbi_rmse").iloc[0]["transition_weight"])
    best_pred = pred[pred["transition_weight"] == best_weight].copy()
    best_metrics = metrics[metrics["transition_weight"] == best_weight].copy()
    best_metrics["gain"] = best_metrics["local_rmse"] - best_metrics["viterbi_rmse"]
    chosen = pd.concat(
        [
            best_metrics.sort_values("gain", ascending=False).head(plot_wells // 2),
            best_metrics.sort_values("viterbi_rmse", ascending=False).head(plot_wells - plot_wells // 2),
        ],
        ignore_index=True,
    ).drop_duplicates("well_id")
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for _, row in chosen.iterrows():
        well_id = row["well_id"]
        wdf = best_pred[best_pred["well_id"] == well_id].sort_values("md")
        if wdf.empty:
            continue
        fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
        md = wdf["md"].to_numpy()
        true = wdf["true_tvt"].to_numpy()
        ax[0].plot(md, true, color="black", lw=2, label="true")
        ax[0].plot(md, wdf["anchor_tvt"], color="#1f77b4", ls="--", label="anchor")
        ax[0].plot(md, wdf["local_argmax_tvt"], color="#ff7f0e", alpha=0.75, label="local argmax")
        ax[0].plot(md, wdf["expected_tvt"], color="#2ca02c", alpha=0.75, label="local expected")
        ax[0].plot(md, wdf["viterbi_tvt"], color="#d62728", lw=1.8, label="viterbi")
        ax[0].legend(ncol=5, fontsize=8)
        ax[0].set_ylabel("TVT")
        ax[0].grid(alpha=0.25)

        ax[1].plot(md, wdf["local_argmax_tvt"] - true, color="#ff7f0e", label="local error")
        ax[1].plot(md, wdf["expected_tvt"] - true, color="#2ca02c", label="expected error")
        ax[1].plot(md, wdf["viterbi_tvt"] - true, color="#d62728", label="viterbi error")
        ax[1].axhline(0, color="black", lw=1)
        ax[1].legend(ncol=3, fontsize=8)
        ax[1].set_ylabel("error ft")
        ax[1].grid(alpha=0.25)

        ax[2].plot(md, wdf["local_index"], color="#ff7f0e", label="local candidate idx")
        ax[2].plot(md, wdf["viterbi_index"], color="#d62728", label="viterbi candidate idx")
        ax[2].plot(md, wdf["target_index"], color="black", alpha=0.6, label="target idx")
        ax[2].legend(ncol=3, fontsize=8)
        ax[2].set_xlabel("MD")
        ax[2].set_ylabel("candidate index")
        ax[2].grid(alpha=0.25)

        title = (
            f"{well_id} w={best_weight:g} | local={row['local_rmse']:.2f} "
            f"vit={row['viterbi_rmse']:.2f} gain={row['gain']:.2f}"
        )
        fig.suptitle(title)
        fig.tight_layout()
        path = fig_dir / f"{well_id}_viterbi_w{str(best_weight).replace('.', 'p')}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        manifest.append({"well_id": well_id, "figure": path.as_posix(), **row.to_dict()})
    pd.DataFrame(manifest).to_csv(out_dir / "figure_manifest.csv", index=False)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, arrays, checkpoint = score_validation(args)
    rows.to_csv(out_dir / "local_rows.csv", index=False)
    pred, metrics = evaluate_paths(rows, arrays, args)
    metrics.to_csv(out_dir / "per_well_metrics.csv", index=False)
    pred.to_csv(out_dir / "viterbi_predictions.csv", index=False)
    summary = summarize_metrics(metrics)
    summary.to_csv(out_dir / "summary_by_weight.csv", index=False)
    payload = {
        "checkpoint": args.checkpoint,
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "best_by_viterbi_rmse": summary.sort_values("viterbi_rmse").iloc[0].to_dict(),
        "best_by_recall": summary.sort_values("viterbi_recall_at_1", ascending=False).iloc[0].to_dict(),
        "weights": summary.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.plot_wells > 0 and not pred.empty and plt is not None:
        plot_examples(pred, metrics, summary, out_dir, args.plot_wells)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
