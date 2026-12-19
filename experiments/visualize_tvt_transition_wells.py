#!/usr/bin/env python3
"""Plot transition matcher behavior along full validation wells."""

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
)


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
def score_transition_item(model: TVTTransitionMatcher, item: dict[str, torch.Tensor], device: torch.device, k: int) -> dict:
    batch = collate_transition([item])
    b = {name: value.to(device) for name, value in batch.items()}
    scores = model(b["prev_q"], b["cur_q"], b["prev_c"], b["cur_c"], b["numeric"]).reshape(1, k)
    prob = torch.softmax(scores, dim=1).squeeze(0)
    labels = b["labels"].reshape(k)
    prev_tvt = b["prev_tvt"].reshape(k)
    cur_tvt = b["cur_tvt"].reshape(k)
    top = int(torch.argmax(scores, dim=1).item())
    oracle = int(torch.argmax(labels).item())
    return {
        "top_prev": float(prev_tvt[top].item()),
        "top_cur": float(cur_tvt[top].item()),
        "expected_prev": float(torch.sum(prob * prev_tvt).item()),
        "expected_cur": float(torch.sum(prob * cur_tvt).item()),
        "oracle_prev": float(prev_tvt[oracle].item()),
        "oracle_cur": float(cur_tvt[oracle].item()),
        "true_prev": float(b["true_prev"][0].item()),
        "true_cur": float(b["true_cur"][0].item()),
        "top_prob": float(prob[top].item()),
        "entropy": float((-(prob * torch.log(torch.clamp(prob, min=1e-9))).sum()).item()),
        "top_label": float(labels[top].item()),
        "oracle_hit": bool(top == oracle),
    }


def transition_rows_for_val(data: dict[str, np.ndarray], val_pairs: list[tuple[int, int]], ds: TransitionDataset) -> pd.DataFrame:
    rows = []
    for local_idx, (prev_idx, cur_idx) in enumerate(val_pairs):
        rows.append(
            {
                "local_idx": local_idx,
                "well_id": str(data["well_id"][cur_idx]),
                "prev_dataset_index": prev_idx,
                "cur_dataset_index": cur_idx,
                "prev_md": float(data["md"][prev_idx]),
                "cur_md": float(data["md"][cur_idx]),
                "true_prev": float(data["true_tvt"][prev_idx]),
                "true_cur": float(data["true_tvt"][cur_idx]),
                "anchor_prev": float(data["anchor_tvt"][prev_idx]),
                "anchor_cur": float(data["anchor_tvt"][cur_idx]),
            }
        )
    return pd.DataFrame(rows)


def characterize_wells(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for well_id, g in rows.groupby("well_id"):
        g = g.sort_values("cur_md")
        true = np.r_[g["true_prev"].iloc[0], g["true_cur"].to_numpy()]
        anchor = np.r_[g["anchor_prev"].iloc[0], g["anchor_cur"].to_numpy()]
        delta = true - anchor
        turns = np.sum(np.sign(np.diff(delta[1:])) != np.sign(np.diff(delta[:-1]))) if len(delta) > 3 else 0
        out.append(
            {
                "well_id": well_id,
                "n_transitions": int(len(g)),
                "delta_range": float(np.max(delta) - np.min(delta)),
                "delta_end": float(delta[-1]),
                "turns": int(turns),
                "anchor_rmse": float(np.sqrt(np.mean((anchor - true) ** 2))),
            }
        )
    s = pd.DataFrame(out)
    s["regime"] = "mixed"
    s.loc[(s["delta_range"] <= 12.0) & (s["anchor_rmse"] <= 8.0), "regime"] = "stable"
    s.loc[(s["delta_range"] >= 25.0) & (s["turns"] >= 3), "regime"] = "oscillatory"
    s.loc[(s["delta_end"] <= -20.0) & (s["turns"] <= 2), "regime"] = "drift_down"
    s.loc[(s["delta_end"] >= 20.0) & (s["turns"] <= 2), "regime"] = "drift_up"
    return s


def select_wells(summary: pd.DataFrame, per_regime: int) -> list[str]:
    selected: list[str] = []
    for regime in ["stable", "drift_up", "drift_down", "oscillatory", "mixed"]:
        sub = summary[summary["regime"] == regime].copy()
        if sub.empty:
            continue
        sub = sub.sort_values(["delta_range", "n_transitions"], ascending=[False, False])
        selected.extend(sub.head(per_regime)["well_id"].astype(str).tolist())
    return selected


def score_well(model: TVTTransitionMatcher, ds: TransitionDataset, local_indices: list[int], device: torch.device) -> pd.DataFrame:
    rows = []
    for local_idx in local_indices:
        res = score_transition_item(model, ds[local_idx], device, ds.cfg.pairs_per_transition)
        res["local_idx"] = local_idx
        rows.append(res)
    return pd.DataFrame(rows)


def plot_well(well_rows: pd.DataFrame, score_rows: pd.DataFrame, well_id: str, regime: str, out_path: Path) -> None:
    g = well_rows.sort_values("cur_md").merge(score_rows, on="local_idx", how="left")
    md = np.r_[g["prev_md"].iloc[0], g["cur_md"].to_numpy()]
    true = np.r_[g["true_prev_x"].iloc[0], g["true_cur_x"].to_numpy()]
    anchor = np.r_[g["anchor_prev"].iloc[0], g["anchor_cur"].to_numpy()]
    top = np.r_[g["top_prev"].iloc[0], g["top_cur"].to_numpy()]
    expected = np.r_[g["expected_prev"].iloc[0], g["expected_cur"].to_numpy()]
    oracle = np.r_[g["oracle_prev"].iloc[0], g["oracle_cur"].to_numpy()]
    top_prob = g["top_prob"].to_numpy()
    entropy = g["entropy"].to_numpy()
    top_label = g["top_label"].to_numpy()
    cur_md = g["cur_md"].to_numpy()

    fig, ax = plt.subplots(4, 1, figsize=(13, 11), sharex=False)
    ax[0].plot(md, true, color="black", lw=2.0, label="true TVT")
    ax[0].plot(md, anchor, color="#1f77b4", ls="--", lw=1.2, label="anchor")
    ax[0].plot(md, expected, color="#2ca02c", lw=1.6, label="transition expected")
    ax[0].plot(md, top, color="#d62728", lw=1.0, alpha=0.8, label="transition top")
    ax[0].plot(md, oracle, color="#9467bd", lw=1.0, alpha=0.7, label="oracle sampled pair")
    ax[0].set_ylabel("TVT")
    ax[0].legend(ncol=5, fontsize=8)
    ax[0].grid(alpha=0.2)

    ax[1].plot(md, true - anchor, color="black", lw=1.8, label="true-anchor")
    ax[1].plot(md, expected - anchor, color="#2ca02c", lw=1.4, label="expected-anchor")
    ax[1].plot(md, top - anchor, color="#d62728", lw=1.0, alpha=0.8, label="top-anchor")
    ax[1].axhline(0, color="#1f77b4", ls="--", lw=1)
    ax[1].set_ylabel("Delta TVT")
    ax[1].legend(ncol=3, fontsize=8)
    ax[1].grid(alpha=0.2)

    ax[2].plot(md, np.abs(expected - true), color="#2ca02c", label="expected error")
    ax[2].plot(md, np.abs(top - true), color="#d62728", alpha=0.8, label="top error")
    ax[2].plot(md, np.abs(anchor - true), color="#1f77b4", ls="--", label="anchor error")
    ax[2].set_ylabel("|error| ft")
    ax[2].legend(ncol=3, fontsize=8)
    ax[2].grid(alpha=0.2)

    ax[3].plot(cur_md, top_prob, color="#ff7f0e", label="top probability")
    ax[3].plot(cur_md, entropy, color="#7f7f7f", label="transition entropy")
    ax[3].plot(cur_md, top_label, color="#2ca02c", label="top soft label")
    ax[3].set_xlabel("MD")
    ax[3].set_ylabel("belief")
    ax[3].legend(ncol=3, fontsize=8)
    ax[3].grid(alpha=0.2)

    exp_rmse = float(np.sqrt(np.mean((expected - true) ** 2)))
    top_rmse = float(np.sqrt(np.mean((top - true) ** 2)))
    anchor_rmse = float(np.sqrt(np.mean((anchor - true) ** 2)))
    fig.suptitle(
        f"{well_id} | {regime} | transition expected RMSE={exp_rmse:.2f} | "
        f"top RMSE={top_rmse:.2f} | anchor RMSE={anchor_rmse:.2f}"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return exp_rmse, top_rmse, anchor_rmse


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, default=Path("outputs/tvt_transition_matcher_v2_noleak_fast"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_transition_matcher_v2_noleak_fast/well_figures"))
    p.add_argument("--per-regime", type=int, default=3)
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
    trans_rows = transition_rows_for_val(data, val_pairs, ds)
    well_summary = characterize_wells(trans_rows)
    well_summary.to_csv(args.out_dir / "well_summary.csv", index=False)
    selected = select_wells(well_summary, args.per_regime)
    rows = []
    for well_id in selected:
        wr = trans_rows[trans_rows["well_id"].astype(str) == str(well_id)].copy()
        sr = score_well(model, ds, wr["local_idx"].astype(int).tolist(), device)
        regime = str(well_summary.loc[well_summary["well_id"].astype(str) == str(well_id), "regime"].iloc[0])
        out_path = args.out_dir / f"{regime}_{well_id}.png"
        exp_rmse, top_rmse, anchor_rmse = plot_well(wr, sr, str(well_id), regime, out_path)
        rows.append(
            {
                "well_id": well_id,
                "regime": regime,
                "figure": out_path.name,
                "transition_expected_rmse": exp_rmse,
                "transition_top_rmse": top_rmse,
                "anchor_rmse": anchor_rmse,
            }
        )
    pd.DataFrame(rows).to_csv(args.out_dir / "selected_wells.csv", index=False)
    print({"out_dir": str(args.out_dir), "n_wells": len(rows)}, flush=True)


if __name__ == "__main__":
    main()
