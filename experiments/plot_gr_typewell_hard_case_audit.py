#!/usr/bin/env python3
"""Render hard-case audit figures from selected_examples.npz.

This script intentionally avoids importing torch so it can run in lightweight
local environments after the scoring step was done elsewhere.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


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
    parser.add_argument("--audit-dir", default="outputs/gr_typewell_matcher_v11_smart_contrast_run01/hard_case_audit")
    return parser.parse_args()


def stable_softmax_np(x: np.ndarray) -> np.ndarray:
    y = x - np.max(x)
    e = np.exp(y)
    return e / max(float(e.sum()), 1e-12)


def plot_case(meta: dict, arrays: dict[str, np.ndarray], row: int, out_path: Path) -> None:
    query = arrays["query"][row]
    candidates = arrays["candidates"][row]
    tvt = arrays["candidate_tvt"][row]
    ctype = arrays["candidate_type"][row]
    score = arrays["score"][row]
    global_score = arrays["global_score"][row]
    local_score = arrays["local_score"][row]
    raw = arrays["raw_similarity"][row]
    prob = arrays["prob"][row]
    target = int(meta["target_index"])
    pred = int(meta["pred_index"])
    raw_pred = int(meta["raw_pred_index"])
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

    title = (
        f"{meta['group']} #{meta['group_index']} | {meta.get('well_id', '')} | "
        f"rank={meta['target_rank']} pred_type={meta['pred_type_name']} "
        f"err={float(meta['top_tvt_error']):.1f}ft prob={float(meta['pred_prob']):.2f}"
    )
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
    ax2.scatter(tvt, score, c=colors, s=70)
    ax2.axvline(float(meta["true_tvt"]), color="#2ca02c", lw=2, label="true")
    ax2.axvline(float(meta["anchor_tvt"]), color="#1f77b4", lw=1.5, ls="--", label="anchor")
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
    ax4.plot(tvt, stable_softmax_np(raw), marker="x", lw=1.0, label="raw GR softmax")
    ax4.axvline(float(meta["true_tvt"]), color="#2ca02c", lw=2)
    ax4.axvline(float(meta["anchor_tvt"]), color="#1f77b4", lw=1.5, ls="--")
    ax4.set_xlabel("candidate TVT")
    ax4.set_ylabel("probability")
    ax4.set_title("Probability mass")
    ax4.grid(alpha=0.25)
    ax4.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    audit_dir = Path(args.audit_dir)
    metadata = json.loads((audit_dir / "selected_examples_metadata.json").read_text(encoding="utf-8"))
    with np.load(audit_dir / "selected_examples.npz", allow_pickle=False) as archive:
        arrays = {key: np.asarray(archive[key]) for key in archive.files}
    manifest: dict[str, list[str]] = defaultdict(list)
    for row, meta in enumerate(metadata):
        group = str(meta["group"])
        group_dir = audit_dir / group
        group_dir.mkdir(parents=True, exist_ok=True)
        path = group_dir / f"{group}_{int(meta['group_index']):02d}_idx{int(meta['global_index'])}.png"
        plot_case(meta, arrays, row, path)
        manifest[group].append(path.as_posix())
    (audit_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"audit_dir": audit_dir.as_posix(), "figures": sum(len(v) for v in manifest.values())}, indent=2))


if __name__ == "__main__":
    main()
