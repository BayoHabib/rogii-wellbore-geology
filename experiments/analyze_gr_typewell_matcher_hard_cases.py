#!/usr/bin/env python3
"""Analyze hard validation cases for the GR/Typewell matcher.

This is an error-analysis tool, not a training script. It scores the validation
split used by a checkpoint, writes a row-level CSV, summarizes failure modes,
and plots representative examples where the model's exact candidate ranking
breaks down.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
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
)
from models.gr_typewell_matcher import GRTypewellMatcher, MatcherConfig  # noqa: E402


TYPE_NAMES = {
    0: "positive",
    1: "near",
    2: "hard_gr",
    3: "far",
    4: "anchor",
    5: "anchor_near",
}

TYPE_COLORS = {
    0: "#2ca02c",
    1: "#ff7f0e",
    2: "#d62728",
    3: "#9467bd",
    4: "#1f77b4",
    5: "#17becf",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="outputs/tvt_matching_candidate_dataset_full")
    parser.add_argument("--checkpoint", default="outputs/gr_typewell_matcher_v11_smart_contrast_run01/best_recall_at_1.pt")
    parser.add_argument("--out-dir", default="outputs/gr_typewell_matcher_v11_smart_contrast_run01/hard_case_audit")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--figures-per-group", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--no-figures", action="store_true")
    return parser.parse_args()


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
        )
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, checkpoint


def build_global_well_lookup(shards: list[Path]) -> dict[int, str]:
    lookup: dict[int, str] = {}
    offset = 0
    for info in inspect_matching_shards(shards):
        with np.load(info.path, allow_pickle=False) as archive:
            well_ids = np.asarray(archive["well_id"]).astype(str)
        for local, well_id in enumerate(well_ids.tolist()):
            lookup[offset + local] = str(well_id)
        offset += info.length
    return lookup


def rank_of_target(scores: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    target_scores = scores.gather(1, target[:, None])
    return (scores > target_scores).sum(dim=1) + 1


def stable_softmax_np(x: np.ndarray) -> np.ndarray:
    y = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(y)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def classify_case(row: dict[str, float | int | str]) -> str:
    if int(row["pred_index"]) == int(row["target_index"]):
        if float(row["top2_gap"]) >= 1.0:
            return "best_confident_correct"
        return "correct_low_margin"
    if int(row["target_rank"]) <= 2 and abs(float(row["top_tvt_error"])) <= 5.0:
        return "near_miss"
    if abs(float(row["top_tvt_error"])) >= 20.0:
        return "large_tvt_error"
    if float(row["pred_prob"]) >= 0.60:
        return "confident_wrong"
    if int(row["raw_pred_index"]) != int(row["target_index"]) and int(row["raw_pred_index"]) == int(row["pred_index"]):
        return "raw_gr_misleading"
    if abs(float(row["pred_tvt"]) - float(row["anchor_tvt"])) <= 2.5:
        return "anchor_attractor"
    return "wrong_other"


@torch.no_grad()
def collect_cases(args: argparse.Namespace) -> tuple[pd.DataFrame, list[dict], dict]:
    device = resolve_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    train_cfg = checkpoint.get("config", {})
    shards = list_matching_shards(args.dataset_dir)
    well_lookup = build_global_well_lookup(shards)
    _, val_indices = split_matching_indices_by_well(
        shards,
        val_fraction=float(train_cfg.get("val_fraction", 0.20)),
        seed=int(train_cfg.get("seed", 1337)),
    )
    _, loader = create_matching_dataloader(
        args.dataset_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        shuffle=False,
        indices=val_indices,
    )

    rows: list[dict] = []
    examples: list[dict] = []
    for batch_id, batch in enumerate(loader):
        if args.max_batches > 0 and batch_id >= args.max_batches:
            break
        query = batch["query"].to(device)
        candidates = batch["candidates"].to(device)
        candidate_mask = batch["candidate_mask"].to(device)
        candidate_valid = candidate_mask.any(dim=-1)
        outputs = model(
            query,
            candidates,
            query_mask=batch["query_mask"].to(device),
            candidate_mask=candidate_mask,
            candidate_valid=candidate_valid,
            trajectory=batch["trajectory"].to(device),
            candidate_features=batch["candidate_features"].to(device),
        )
        score = outputs["score_logits"].float().cpu()
        global_score = outputs["global_score"].float().cpu()
        local_score = outputs["local_score"].float().cpu()
        raw_score = batch["raw_gr_similarity"].float()
        probs = torch.softmax(score, dim=1)
        target = batch["target_index"].long()
        pred = score.argmax(dim=1)
        raw_pred = raw_score.argmax(dim=1)
        target_rank = rank_of_target(score, target)
        raw_rank = rank_of_target(raw_score, target)
        top2 = score.topk(min(2, score.shape[1]), dim=1).values
        top2_gap = top2[:, 0] - top2[:, 1] if top2.shape[1] > 1 else torch.zeros_like(pred, dtype=torch.float32)
        candidate_tvt = batch["candidate_tvt"].float()
        true_tvt = batch["true_tvt"].float()
        anchor_tvt = batch["anchor_tvt"].float()
        expected_tvt = (probs * candidate_tvt).sum(dim=1)
        candidate_type = batch["candidate_type"].long()

        for i in range(score.shape[0]):
            target_i = int(target[i])
            pred_i = int(pred[i])
            raw_i = int(raw_pred[i])
            global_i = int(batch["global_index"][i])
            row = {
                "global_index": global_i,
                "well_id": well_lookup.get(global_i, ""),
                "target_index": target_i,
                "pred_index": pred_i,
                "raw_pred_index": raw_i,
                "target_rank": int(target_rank[i]),
                "raw_target_rank": int(raw_rank[i]),
                "true_tvt": float(true_tvt[i]),
                "anchor_tvt": float(anchor_tvt[i]),
                "pred_tvt": float(candidate_tvt[i, pred_i]),
                "raw_pred_tvt": float(candidate_tvt[i, raw_i]),
                "expected_tvt": float(expected_tvt[i]),
                "top_tvt_error": float(candidate_tvt[i, pred_i] - true_tvt[i]),
                "expected_tvt_error": float(expected_tvt[i] - true_tvt[i]),
                "anchor_error": float(anchor_tvt[i] - true_tvt[i]),
                "pred_type": int(candidate_type[i, pred_i]),
                "target_type": int(candidate_type[i, target_i]),
                "raw_pred_type": int(candidate_type[i, raw_i]),
                "pred_type_name": TYPE_NAMES.get(int(candidate_type[i, pred_i]), str(int(candidate_type[i, pred_i]))),
                "target_score": float(score[i, target_i]),
                "pred_score": float(score[i, pred_i]),
                "raw_target_similarity": float(raw_score[i, target_i]),
                "raw_pred_similarity": float(raw_score[i, raw_i]),
                "score_gap_pred_target": float(score[i, pred_i] - score[i, target_i]),
                "raw_gap_pred_target": float(raw_score[i, raw_i] - raw_score[i, target_i]),
                "top2_gap": float(top2_gap[i]),
                "pred_prob": float(probs[i, pred_i]),
                "target_prob": float(probs[i, target_i]),
            }
            row["category"] = classify_case(row)
            rows.append(row)
            examples.append(
                {
                    **row,
                    "query": batch["query"][i, 0].numpy(),
                    "candidates": batch["candidates"][i, :, 0].numpy(),
                    "candidate_tvt": candidate_tvt[i].numpy(),
                    "candidate_type": candidate_type[i].numpy(),
                    "score": score[i].numpy(),
                    "global_score": global_score[i].numpy(),
                    "local_score": local_score[i].numpy(),
                    "raw_similarity": raw_score[i].numpy(),
                    "prob": probs[i].numpy(),
                }
            )

    return pd.DataFrame(rows), examples, checkpoint


def summarize(rows: pd.DataFrame, checkpoint: dict, out_dir: Path) -> dict:
    summary: dict[str, object] = {
        "checkpoint_metrics": checkpoint.get("metrics", {}),
        "n_rows": int(len(rows)),
        "recall_at_1": float((rows["target_rank"] <= 1).mean()),
        "recall_at_2": float((rows["target_rank"] <= 2).mean()),
        "recall_at_5": float((rows["target_rank"] <= 5).mean()),
        "top_tvt_rmse": float(np.sqrt(np.mean(np.square(rows["top_tvt_error"])))),
        "expected_tvt_rmse": float(np.sqrt(np.mean(np.square(rows["expected_tvt_error"])))),
        "anchor_rmse": float(np.sqrt(np.mean(np.square(rows["anchor_error"])))),
    }
    by_category = (
        rows.groupby("category")
        .agg(
            n=("global_index", "size"),
            recall_at_1=("target_rank", lambda x: float((x <= 1).mean())),
            top_tvt_rmse=("top_tvt_error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            expected_tvt_rmse=("expected_tvt_error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            pred_prob_mean=("pred_prob", "mean"),
            top2_gap_mean=("top2_gap", "mean"),
            score_gap_pred_target_mean=("score_gap_pred_target", "mean"),
        )
        .reset_index()
        .sort_values("n", ascending=False)
    )
    by_category["frac"] = by_category["n"] / max(len(rows), 1)
    by_category.to_csv(out_dir / "summary_by_category.csv", index=False)
    summary["by_category"] = by_category.to_dict(orient="records")

    by_type = (
        rows.groupby("pred_type_name")
        .agg(
            n=("global_index", "size"),
            recall_at_1=("target_rank", lambda x: float((x <= 1).mean())),
            top_tvt_rmse=("top_tvt_error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            pred_prob_mean=("pred_prob", "mean"),
        )
        .reset_index()
        .sort_values("n", ascending=False)
    )
    by_type["frac"] = by_type["n"] / max(len(rows), 1)
    by_type.to_csv(out_dir / "summary_by_pred_type.csv", index=False)
    summary["by_pred_type"] = by_type.to_dict(orient="records")

    return summary


def select_examples(rows: pd.DataFrame, examples: list[dict], per_group: int) -> dict[str, list[dict]]:
    by_index = {int(ex["global_index"]): ex for ex in examples}
    groups: dict[str, pd.DataFrame] = {
        "best_confident_correct": rows[rows["category"] == "best_confident_correct"].sort_values("top2_gap", ascending=False),
        "near_miss": rows[rows["category"] == "near_miss"].sort_values("score_gap_pred_target", ascending=False),
        "confident_wrong": rows[rows["category"] == "confident_wrong"].sort_values("pred_prob", ascending=False),
        "large_tvt_error": rows[rows["category"] == "large_tvt_error"].sort_values("top_tvt_error", key=lambda s: s.abs(), ascending=False),
        "raw_gr_misleading": rows[rows["category"] == "raw_gr_misleading"].sort_values("raw_gap_pred_target", ascending=False),
        "anchor_attractor": rows[rows["category"] == "anchor_attractor"].sort_values("score_gap_pred_target", ascending=False),
        "low_margin_wrong": rows[(rows["target_rank"] > 1) & (rows["top2_gap"] < 0.25)].sort_values("top2_gap"),
    }
    selected: dict[str, list[dict]] = {}
    for name, frame in groups.items():
        chosen: list[dict] = []
        seen_wells: set[str] = set()
        for _, row in frame.iterrows():
            ex = by_index.get(int(row["global_index"]))
            if ex is None:
                continue
            well = str(ex["well_id"])
            if well in seen_wells and len(chosen) < max(2, per_group // 2):
                continue
            chosen.append(ex)
            seen_wells.add(well)
            if len(chosen) >= per_group:
                break
        selected[name] = chosen
    return selected


def plot_case(example: dict, out_path: Path, title: str) -> None:
    if plt is None:
        raise RuntimeError("matplotlib is required to generate figures")
    query = np.asarray(example["query"])
    candidates = np.asarray(example["candidates"])
    tvt = np.asarray(example["candidate_tvt"])
    ctype = np.asarray(example["candidate_type"])
    score = np.asarray(example["score"])
    global_score = np.asarray(example["global_score"])
    local_score = np.asarray(example["local_score"])
    raw = np.asarray(example["raw_similarity"])
    prob = np.asarray(example["prob"])
    target = int(example["target_index"])
    pred = int(example["pred_index"])
    raw_pred = int(example["raw_pred_index"])
    order = np.argsort(-score)
    selected = list(dict.fromkeys([target, pred, raw_pred, *[int(x) for x in order[:5]]]))
    x = np.arange(query.shape[0])

    fig = plt.figure(figsize=(14, 10))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.6, 1.3])
    ax0 = fig.add_subplot(grid[0, :])
    ax1 = fig.add_subplot(grid[1, 0])
    ax2 = fig.add_subplot(grid[1, 1])
    ax3 = fig.add_subplot(grid[2, 0])
    ax4 = fig.add_subplot(grid[2, 1])

    ax0.plot(x, query, color="black", lw=1.5)
    ax0.set_title(title)
    ax0.set_ylabel("GR_h")
    ax0.grid(alpha=0.25)

    for idx in selected:
        labels = []
        if idx == target:
            labels.append("target")
        if idx == pred:
            labels.append("pred")
        if idx == raw_pred:
            labels.append("raw")
        name = TYPE_NAMES.get(int(ctype[idx]), str(int(ctype[idx])))
        label = f"k={idx} {name} tvt={tvt[idx]:.1f}"
        if labels:
            label += " [" + ",".join(labels) + "]"
        ax1.plot(x, candidates[idx], lw=1.1 if idx not in (target, pred) else 1.8, label=label)
    ax1.plot(x, query, color="black", lw=0.9, alpha=0.35, label="query")
    ax1.set_title("GR_h vs selected typewell reads")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7)

    colors = [TYPE_COLORS.get(int(t), "#666666") for t in ctype]
    ax2.scatter(tvt, score, c=colors, s=70, label="final")
    ax2.axvline(float(example["true_tvt"]), color="#2ca02c", lw=2, label="true")
    ax2.axvline(float(example["anchor_tvt"]), color="#1f77b4", lw=1.5, ls="--", label="anchor")
    for k in order[:8]:
        ax2.annotate(str(int(k)), (tvt[k], score[k]), fontsize=8)
    ax2.set_xlabel("candidate TVT")
    ax2.set_ylabel("final score")
    ax2.set_title("Score landscape over TVT")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    top = order[: min(8, len(order))][::-1]
    y = np.arange(len(top))
    ax3.barh(y - 0.24, global_score[top], height=0.22, label="global")
    ax3.barh(y, local_score[top], height=0.22, label="local")
    ax3.barh(y + 0.24, score[top], height=0.22, label="final")
    ax3.set_yticks(y, [f"k={k} {TYPE_NAMES.get(int(ctype[k]), str(int(ctype[k])))}" for k in top])
    ax3.set_title("Top score decomposition")
    ax3.grid(axis="x", alpha=0.25)
    ax3.legend(fontsize=8)

    ax4.plot(tvt, prob, marker="o", lw=1.0, label="model prob")
    raw_prob = stable_softmax_np(raw[None, :])[0]
    ax4.plot(tvt, raw_prob, marker="x", lw=1.0, label="raw GR softmax")
    ax4.axvline(float(example["true_tvt"]), color="#2ca02c", lw=2)
    ax4.axvline(float(example["anchor_tvt"]), color="#1f77b4", lw=1.5, ls="--")
    ax4.set_xlabel("candidate TVT")
    ax4.set_ylabel("probability")
    ax4.set_title("Probability mass")
    ax4.grid(alpha=0.25)
    ax4.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_report(summary: dict, out_dir: Path) -> None:
    lines = [
        "# GR/Typewell Matcher Hard Case Audit",
        "",
        f"- rows: {summary['n_rows']}",
        f"- recall@1: {summary['recall_at_1']:.4f}",
        f"- recall@2: {summary['recall_at_2']:.4f}",
        f"- recall@5: {summary['recall_at_5']:.4f}",
        f"- top TVT RMSE: {summary['top_tvt_rmse']:.3f} ft",
        f"- expected TVT RMSE: {summary['expected_tvt_rmse']:.3f} ft",
        f"- anchor RMSE: {summary['anchor_rmse']:.3f} ft",
        "",
        "## Failure Categories",
        "",
    ]
    for row in summary["by_category"]:
        lines.append(
            f"- {row['category']}: n={int(row['n'])}, frac={row['frac']:.3f}, "
            f"recall@1={row['recall_at_1']:.3f}, top_rmse={row['top_tvt_rmse']:.2f}, "
            f"expected_rmse={row['expected_tvt_rmse']:.2f}, prob={row['pred_prob_mean']:.3f}"
        )
    lines.extend(["", "## Predicted Candidate Types", ""])
    for row in summary["by_pred_type"]:
        lines.append(
            f"- {row['pred_type_name']}: n={int(row['n'])}, frac={row['frac']:.3f}, "
            f"recall@1={row['recall_at_1']:.3f}, top_rmse={row['top_tvt_rmse']:.2f}, "
            f"prob={row['pred_prob_mean']:.3f}"
        )
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_selected_examples_npz(selected: dict[str, list[dict]], out_dir: Path) -> None:
    flat: list[dict] = []
    for group, examples in selected.items():
        for index, example in enumerate(examples):
            flat.append({"group": group, "group_index": index, **example})
    metadata = []
    arrays: dict[str, list[np.ndarray]] = defaultdict(list)
    array_keys = [
        "query",
        "candidates",
        "candidate_tvt",
        "candidate_type",
        "score",
        "global_score",
        "local_score",
        "raw_similarity",
        "prob",
    ]
    for example in flat:
        meta = {key: value for key, value in example.items() if key not in array_keys}
        metadata.append(meta)
        for key in array_keys:
            arrays[key].append(np.asarray(example[key]))
    if flat:
        np.savez_compressed(
            out_dir / "selected_examples.npz",
            **{key: np.stack(value, axis=0) for key, value in arrays.items()},
        )
    else:
        np.savez_compressed(out_dir / "selected_examples.npz")
    (out_dir / "selected_examples_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, examples, checkpoint = collect_cases(args)
    rows.to_csv(out_dir / "hard_cases.csv", index=False)
    summary = summarize(rows, checkpoint, out_dir)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_report(summary, out_dir)

    selected = select_examples(rows, examples, args.figures_per_group)
    save_selected_examples_npz(selected, out_dir)
    manifest: dict[str, list[str]] = defaultdict(list)
    if args.no_figures or plt is None:
        manifest["figures_skipped"] = ["disabled_by_flag" if args.no_figures else "matplotlib_missing"]
    else:
        for group, group_examples in selected.items():
            group_dir = out_dir / group
            group_dir.mkdir(parents=True, exist_ok=True)
            for i, example in enumerate(group_examples):
                title = (
                    f"{group} #{i} | {example['well_id']} | "
                    f"rank={example['target_rank']} pred_type={example['pred_type_name']} "
                    f"err={example['top_tvt_error']:.1f}ft prob={example['pred_prob']:.2f}"
                )
                path = group_dir / f"{group}_{i:02d}_idx{int(example['global_index'])}.png"
                plot_case(example, path, title)
                manifest[group].append(path.as_posix())
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": out_dir.as_posix(), "summary": summary}, indent=2))


if __name__ == "__main__":
    main()
