#!/usr/bin/env python3
"""Visualize GR/Typewell matcher decisions on validation candidate sets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.gr_typewell_dataloader import create_matching_dataloader, list_matching_shards, split_matching_indices_by_well
from models.gr_typewell_matcher import GRTypewellMatcher, MatcherConfig


TYPE_NAMES = {
    0: "positive",
    1: "near",
    2: "hard",
    3: "far",
    4: "anchor",
    5: "anchor_near",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="outputs/tvt_matching_candidate_dataset_full")
    parser.add_argument("--checkpoint", default="outputs/gr_typewell_matcher_v4_run01/best.pt")
    parser.add_argument("--out-dir", default="outputs/gr_typewell_matcher_v4_run01/figures")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--figures-per-group", type=int, default=4)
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
            trajectory_dim=11,
            candidate_feature_dim=4,
            hidden=int(cfg.get("hidden", 96)),
            embedding_dim=int(cfg.get("embedding_dim", 128)),
            pair_hidden=int(cfg.get("pair_hidden", 128)),
            dropout=float(cfg.get("dropout", 0.10)),
            candidate_context_layers=int(cfg.get("candidate_context_layers", 1)),
            candidate_context_heads=int(cfg.get("candidate_context_heads", 4)),
            local_rerank_hidden=int(cfg.get("local_rerank_hidden", 0)),
            local_rerank_weight=float(cfg.get("local_rerank_weight", 0.0)),
        )
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, cfg


def to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def collect_examples(args: argparse.Namespace) -> tuple[list[dict], dict]:
    device = resolve_device(args.device)
    model, train_cfg = load_model(args.checkpoint, device)
    shards = list_matching_shards(args.dataset_dir)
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
    examples: list[dict] = []
    with torch.no_grad():
        for batch_id, batch in enumerate(loader):
            if args.max_batches > 0 and batch_id >= args.max_batches:
                break
            query = batch["query"].to(device)
            candidates = batch["candidates"].to(device)
            query_mask = batch["query_mask"].to(device)
            candidate_mask = batch["candidate_mask"].to(device)
            candidate_valid = candidate_mask.any(dim=-1)
            outputs = model(
                query,
                candidates,
                query_mask=query_mask,
                candidate_mask=candidate_mask,
                candidate_valid=candidate_valid,
                trajectory=batch["trajectory"].to(device),
                candidate_features=batch["candidate_features"].to(device),
            )
            final = to_numpy(outputs["score_logits"])
            global_score = to_numpy(outputs["global_score"])
            local_score = to_numpy(outputs["local_score"])
            probs = torch.softmax(outputs["score_logits"], dim=1)
            expected_tvt = to_numpy((probs.cpu() * batch["candidate_tvt"]).sum(dim=1))
            pred = final.argmax(axis=1)
            target = batch["target_index"].numpy()
            for i in range(final.shape[0]):
                pred_i = int(pred[i])
                target_i = int(target[i])
                top = np.argsort(final[i])[::-1]
                top2_gap = float(final[i, top[0]] - final[i, top[1]]) if len(top) > 1 else 0.0
                true_tvt = float(batch["true_tvt"][i])
                anchor_tvt = float(batch["anchor_tvt"][i])
                pred_tvt = float(batch["candidate_tvt"][i, pred_i])
                pred_type = int(batch["candidate_type"][i, pred_i])
                examples.append(
                    {
                        "query": batch["query"][i, 0].numpy(),
                        "candidates": batch["candidates"][i, :, 0].numpy(),
                        "candidate_tvt": batch["candidate_tvt"][i].numpy(),
                        "candidate_type": batch["candidate_type"][i].numpy(),
                        "labels": batch["labels"][i].numpy(),
                        "raw_similarity": batch["raw_gr_similarity"][i].numpy(),
                        "final_score": final[i],
                        "global_score": global_score[i],
                        "local_score": local_score[i],
                        "target": target_i,
                        "pred": pred_i,
                        "top_order": top,
                        "top2_gap": top2_gap,
                        "true_tvt": true_tvt,
                        "anchor_tvt": anchor_tvt,
                        "pred_tvt": pred_tvt,
                        "expected_tvt": float(expected_tvt[i]),
                        "pred_type": pred_type,
                        "abs_anchor_delta": abs(true_tvt - anchor_tvt),
                        "top_tvt_error": pred_tvt - true_tvt,
                        "expected_tvt_error": float(expected_tvt[i] - true_tvt),
                    }
                )
    return examples, train_cfg


def select_groups(examples: list[dict], n: int) -> dict[str, list[dict]]:
    correct = [ex for ex in examples if ex["pred"] == ex["target"]]
    wrong = [ex for ex in examples if ex["pred"] != ex["target"]]
    near = [ex for ex in wrong if ex["pred_type"] == 1]
    anchor = [ex for ex in wrong if ex["pred_type"] == 4]
    large = [ex for ex in examples if ex["abs_anchor_delta"] >= 20.0]
    groups = {
        "correct_high_conf": sorted(correct, key=lambda ex: ex["top2_gap"], reverse=True)[:n],
        "wrong_near": sorted(near, key=lambda ex: abs(ex["top_tvt_error"]), reverse=True)[:n],
        "wrong_anchor": sorted(anchor, key=lambda ex: ex["abs_anchor_delta"], reverse=True)[:n],
        "large_drift_best": sorted(large, key=lambda ex: abs(ex["top_tvt_error"]))[:n],
        "large_drift_worst": sorted(large, key=lambda ex: abs(ex["top_tvt_error"]), reverse=True)[:n],
    }
    return groups


def plot_example(example: dict, path: Path, title: str) -> None:
    top = example["top_order"][:5]
    target = int(example["target"])
    pred = int(example["pred"])
    selected = list(dict.fromkeys([target, pred, *[int(x) for x in top]]))
    x = np.arange(len(example["query"]))

    fig = plt.figure(figsize=(13, 9))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.4, 1.8, 1.2])
    ax_query = fig.add_subplot(grid[0, :])
    ax_curves = fig.add_subplot(grid[1, 0])
    ax_scores = fig.add_subplot(grid[1, 1])
    ax_table = fig.add_subplot(grid[2, :])

    ax_query.plot(x, example["query"], color="black", lw=1.4)
    ax_query.set_title(title)
    ax_query.set_ylabel("GR_h")
    ax_query.grid(alpha=0.25)

    colors = plt.cm.tab10(np.linspace(0, 1, max(len(selected), 3)))
    for color, idx in zip(colors, selected):
        label = f"k={idx} {TYPE_NAMES.get(int(example['candidate_type'][idx]), str(example['candidate_type'][idx]))}"
        suffix = []
        if idx == target:
            suffix.append("true")
        if idx == pred:
            suffix.append("pred")
        if suffix:
            label += " [" + ",".join(suffix) + "]"
        ax_curves.plot(x, example["candidates"][idx], lw=1.2, color=color, label=label)
    ax_curves.plot(x, example["query"], lw=1.0, color="black", alpha=0.35, label="query")
    ax_curves.set_ylabel("GR typewell candidates")
    ax_curves.grid(alpha=0.25)
    ax_curves.legend(fontsize=8, loc="best")

    order = top[::-1]
    y = np.arange(len(order))
    ax_scores.barh(y - 0.25, example["global_score"][order], height=0.22, label="global")
    ax_scores.barh(y, example["local_score"][order], height=0.22, label="local")
    ax_scores.barh(y + 0.25, example["final_score"][order], height=0.22, label="final")
    labels = []
    for idx in order:
        marker = ""
        if idx == target:
            marker += " T"
        if idx == pred:
            marker += " P"
        labels.append(f"k={idx} tvt={example['candidate_tvt'][idx]:.1f}{marker}")
    ax_scores.set_yticks(y, labels)
    ax_scores.set_xlabel("logit")
    ax_scores.grid(axis="x", alpha=0.25)
    ax_scores.legend(fontsize=8)

    ax_table.axis("off")
    rows = [
        ["true_tvt", f"{example['true_tvt']:.2f}", "anchor_tvt", f"{example['anchor_tvt']:.2f}"],
        ["pred_tvt", f"{example['pred_tvt']:.2f}", "expected_tvt", f"{example['expected_tvt']:.2f}"],
        ["top_err", f"{example['top_tvt_error']:.2f}", "expected_err", f"{example['expected_tvt_error']:.2f}"],
        ["pred_type", TYPE_NAMES.get(example["pred_type"], str(example["pred_type"])), "anchor_delta", f"{example['abs_anchor_delta']:.2f}"],
        ["target_idx", str(target), "pred_idx", str(pred)],
    ]
    table = ax_table.table(cellText=rows, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.35)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    examples, train_cfg = collect_examples(args)
    groups = select_groups(examples, args.figures_per_group)
    manifest = {"checkpoint": args.checkpoint, "n_examples": len(examples), "groups": {}, "config": train_cfg}
    for group, selected in groups.items():
        group_dir = out_dir / group
        group_dir.mkdir(parents=True, exist_ok=True)
        manifest["groups"][group] = []
        for i, example in enumerate(selected):
            status = "correct" if example["pred"] == example["target"] else "wrong"
            title = (
                f"{group} #{i} | {status} | pred={TYPE_NAMES.get(example['pred_type'], example['pred_type'])} "
                f"| true={example['true_tvt']:.1f} pred={example['pred_tvt']:.1f} "
                f"| anchor_delta={example['abs_anchor_delta']:.1f}"
            )
            path = group_dir / f"{group}_{i:02d}.png"
            plot_example(example, path, title)
            manifest["groups"][group].append(
                {
                    "path": path.as_posix(),
                    "pred_type": TYPE_NAMES.get(example["pred_type"], str(example["pred_type"])),
                    "top_tvt_error": example["top_tvt_error"],
                    "expected_tvt_error": example["expected_tvt_error"],
                    "abs_anchor_delta": example["abs_anchor_delta"],
                    "top2_gap": example["top2_gap"],
                }
            )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": out_dir.as_posix(), "n_examples": len(examples), "groups": list(groups)}, indent=2))


if __name__ == "__main__":
    main()
