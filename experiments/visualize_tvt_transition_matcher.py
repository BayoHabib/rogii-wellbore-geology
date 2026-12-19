#!/usr/bin/env python3
"""Visual diagnostics for the TVT transition matcher."""

from __future__ import annotations

import argparse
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

from train_tvt_candidate_matcher import candidate_scalar_features, load_dataset, robust_row_standardize, split_by_well  # noqa: E402
from train_tvt_transition_matcher import (  # noqa: E402
    CFG,
    TVTTransitionMatcher,
    TransitionDataset,
    build_transition_index,
    collate_transition,
    normalize_train,
)


def prepare_data(dataset_dir: Path, ckpt: dict) -> dict[str, np.ndarray]:
    data = load_dataset(dataset_dir)
    data["query_gr"] = robust_row_standardize(data["query_gr"])
    flat_c = data["candidate_gr"].reshape(-1, data["candidate_gr"].shape[-1])
    data["candidate_gr"] = robust_row_standardize(flat_c).reshape(data["candidate_gr"].shape)
    data["candidate_scalar"] = candidate_scalar_features(data)
    data["trajectory"] = ((data["trajectory"] - ckpt["trajectory_mean"]) / ckpt["trajectory_std"]).astype(np.float32)
    data["candidate_scalar"] = ((data["candidate_scalar"] - ckpt["scalar_mean"]) / ckpt["scalar_std"]).astype(np.float32)
    data["trajectory"] = np.nan_to_num(data["trajectory"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    data["candidate_scalar"] = np.nan_to_num(data["candidate_scalar"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return data


def load_transition_model(run_dir: Path, device: torch.device) -> tuple[TVTTransitionMatcher, dict, CFG]:
    ckpt = torch.load(run_dir / "best_transition_matcher.pt", map_location=device, weights_only=False)
    cfg = CFG(**ckpt["cfg"])
    model = TVTTransitionMatcher(
        numeric_dim=int(ckpt["numeric_dim"]),
        hidden=cfg.hidden,
        emb_dim=cfg.emb_dim,
        dropout=cfg.dropout,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt, cfg


@torch.no_grad()
def score_item(model: TVTTransitionMatcher, item: dict[str, torch.Tensor], device: torch.device, pairs_per_transition: int) -> dict:
    batch = collate_transition([item])
    b = {k: v.to(device) for k, v in batch.items()}
    scores = model(b["prev_q"], b["cur_q"], b["prev_c"], b["cur_c"], b["numeric"])
    prob = torch.softmax(scores.reshape(1, pairs_per_transition), dim=1).squeeze(0)
    labels = b["labels"].reshape(pairs_per_transition)
    prev_tvt = b["prev_tvt"].reshape(pairs_per_transition)
    cur_tvt = b["cur_tvt"].reshape(pairs_per_transition)
    top = int(torch.argmax(scores).item())
    oracle = int(torch.argmax(labels).item())
    exp_prev = float(torch.sum(prob * prev_tvt).item())
    exp_cur = float(torch.sum(prob * cur_tvt).item())
    true_prev = float(b["true_prev"][0].item())
    true_cur = float(b["true_cur"][0].item())
    return {
        "scores": scores.detach().cpu().numpy(),
        "prob": prob.detach().cpu().numpy(),
        "labels": labels.detach().cpu().numpy(),
        "prev_tvt": prev_tvt.detach().cpu().numpy(),
        "cur_tvt": cur_tvt.detach().cpu().numpy(),
        "top": top,
        "oracle": oracle,
        "exp_prev": exp_prev,
        "exp_cur": exp_cur,
        "true_prev": true_prev,
        "true_cur": true_cur,
        "top_error": float(np.hypot(prev_tvt[top].item() - true_prev, cur_tvt[top].item() - true_cur)),
        "expected_error": float(np.hypot(exp_prev - true_prev, exp_cur - true_cur)),
        "oracle_error": float(np.hypot(prev_tvt[oracle].item() - true_prev, cur_tvt[oracle].item() - true_cur)),
        "oracle_hit": top == oracle,
    }


def select_items(ds: TransitionDataset, model: TVTTransitionMatcher, device: torch.device, n_scan: int, n_each: int) -> list[tuple[int, dict]]:
    rows = []
    for idx in range(min(n_scan, len(ds))):
        item = ds[idx]
        res = score_item(model, item, device, ds.cfg.pairs_per_transition)
        rows.append({"idx": idx, **{k: v for k, v in res.items() if isinstance(v, (int, float, bool))}})
    df = pd.DataFrame(rows)
    picks = []
    for sub in [
        df.nsmallest(n_each, "expected_error"),
        df.nlargest(n_each, "expected_error"),
        df[df["oracle_hit"]].nsmallest(n_each, "top_error"),
        df[~df["oracle_hit"]].nlargest(n_each, "top_error"),
    ]:
        picks.extend(int(x) for x in sub["idx"].tolist())
    seen = set()
    out = []
    for idx in picks:
        if idx in seen:
            continue
        seen.add(idx)
        out.append((idx, score_item(model, ds[idx], device, ds.cfg.pairs_per_transition)))
    return out


def plot_transition_case(case_id: int, result: dict, out_path: Path) -> None:
    prev = result["prev_tvt"]
    cur = result["cur_tvt"]
    prob = result["prob"]
    labels = result["labels"]
    scores = result["scores"]
    top = result["top"]
    oracle = result["oracle"]

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    sc = ax[0].scatter(prev, cur, c=prob, s=70 + 240 * labels, cmap="viridis", edgecolor="black", linewidth=0.4)
    ax[0].scatter([result["true_prev"]], [result["true_cur"]], c="lime", s=180, marker="*", edgecolor="black", label="true")
    ax[0].scatter([prev[top]], [cur[top]], c="red", s=120, marker="x", label="top")
    ax[0].scatter([prev[oracle]], [cur[oracle]], c="white", s=120, marker="o", edgecolor="black", label="oracle cand")
    ax[0].scatter([result["exp_prev"]], [result["exp_cur"]], c="cyan", s=110, marker="D", edgecolor="black", label="expected")
    lo = min(float(prev.min()), float(cur.min()), result["true_prev"], result["true_cur"]) - 5
    hi = max(float(prev.max()), float(cur.max()), result["true_prev"], result["true_cur"]) + 5
    ax[0].plot([lo, hi], [lo, hi], color="gray", lw=0.8, ls="--", alpha=0.5)
    ax[0].set_xlim(lo, hi)
    ax[0].set_ylim(lo, hi)
    ax[0].set_xlabel("TVT previous candidate")
    ax[0].set_ylabel("TVT current candidate")
    ax[0].set_title("Transition candidates")
    ax[0].legend(fontsize=8)
    fig.colorbar(sc, ax=ax[0], label="model probability")

    order = np.argsort(-scores)
    x = np.arange(len(scores))
    ax[1].bar(x, scores[order], color="#1f77b4", alpha=0.75, label="score")
    ax2 = ax[1].twinx()
    ax2.plot(x, labels[order], color="#2ca02c", marker="o", label="soft label")
    for rank, j in enumerate(order):
        if j == top:
            ax[1].axvline(rank, color="red", lw=2, alpha=0.7)
        if j == oracle:
            ax[1].axvline(rank, color="green", lw=2, alpha=0.7, ls="--")
    ax[1].set_title("Ranked transition scores")
    ax[1].set_xlabel("rank")
    ax[1].set_ylabel("score")
    ax2.set_ylabel("label")
    ax[1].grid(alpha=0.2)

    fig.suptitle(
        f"case={case_id} top_err={result['top_error']:.2f} expected_err={result['expected_error']:.2f} "
        f"oracle_err={result['oracle_error']:.2f} hit={result['oracle_hit']}"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=Path("outputs/tvt_transition_matcher_v2_noleak_fast"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_transition_matcher_v2_noleak_fast/figures"))
    p.add_argument("--n-scan", type=int, default=800)
    p.add_argument("--n-each", type=int, default=4)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    model, ckpt, cfg = load_transition_model(args.run_dir, device)
    data = prepare_data(Path(cfg.dataset_dir), ckpt)
    _, val_mask = split_by_well(data["well_id"], cfg.val_frac, cfg.seed)
    val_pairs = build_transition_index(data, np.flatnonzero(val_mask))
    ds = TransitionDataset(data, val_pairs, cfg, cfg.seed + 99991)
    selected = select_items(ds, model, device, args.n_scan, args.n_each)
    rows = []
    for n, (idx, result) in enumerate(selected):
        out_path = args.out_dir / f"transition_case_{n:02d}_idx{idx}.png"
        plot_transition_case(idx, result, out_path)
        rows.append(
            {
                "figure": out_path.name,
                "dataset_transition_index": idx,
                "top_error": result["top_error"],
                "expected_error": result["expected_error"],
                "oracle_error": result["oracle_error"],
                "oracle_hit": result["oracle_hit"],
            }
        )
    pd.DataFrame(rows).to_csv(args.out_dir / "selected_transition_cases.csv", index=False)
    print({"out_dir": str(args.out_dir), "n_figures": len(rows)}, flush=True)


if __name__ == "__main__":
    main()
