#!/usr/bin/env python3
"""Visualize HiFormer contrastive candidate similarity matrices.

The candidate dataset is sparse: each horizontal point has K generated
Typewell candidates rather than a full dense Typewell grid.  This script
therefore plots a sparse similarity/probability matrix in (horizontal point,
candidate TVT) space and overlays true/anchor/expected/argmax trajectories.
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
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_hiformer_contrastive_candidates import (  # noqa: E402
    CFG,
    ContrastiveCandidateDataset,
    HiFormerContrastiveCandidateModel,
    prepare_arrays,
)
from train_tvt_candidate_matcher import TYPE_NAMES, load_dataset, split_by_well  # noqa: E402


MD_KEYS = (
    "md",
    "MD",
    "query_md",
    "horizontal_md",
    "measured_depth",
    "mwd_md",
    "row_md",
    "station_md",
)


def load_cfg(run_dir: Path, checkpoint: dict) -> CFG:
    cfg_dict = {}
    config_path = run_dir / "config.json"
    if config_path.exists():
        cfg_dict.update(json.loads(config_path.read_text(encoding="utf-8")))
    cfg_dict.update(checkpoint.get("cfg", {}))
    base = CFG()
    valid = set(base.__dataclass_fields__.keys())
    return CFG(**{k: v for k, v in cfg_dict.items() if k in valid})


def md_axis(raw: dict[str, np.ndarray], indices: np.ndarray) -> np.ndarray:
    for key in MD_KEYS:
        if key in raw:
            return raw[key][indices].astype(np.float32)
    well_id = raw["well_id"][indices].astype(str)
    x = np.zeros(len(indices), dtype=np.float32)
    for well in np.unique(well_id):
        mask = well_id == well
        x[mask] = np.arange(mask.sum(), dtype=np.float32)
    return x


@torch.no_grad()
def predict(
    model: torch.nn.Module,
    ds: ContrastiveCandidateDataset,
    batch_size: int,
    device: torch.device,
    cfg: CFG,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())
    scores = []
    probs = []
    model.eval()
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        s = model(
            batch["query_gr"],
            batch["candidate_gr"],
            batch["trajectory"],
            batch["scalar"],
            batch["raw_gr_similarity"],
            cfg,
        )
        p = torch.softmax(s / max(float(cfg.expected_temperature), 1e-6), dim=-1)
        scores.append(s.cpu().numpy())
        probs.append(p.cpu().numpy())
    return np.concatenate(scores, axis=0), np.concatenate(probs, axis=0)


def well_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for well, g in df.groupby("well_id", sort=False):
        true = g["true_tvt"].to_numpy(np.float32)
        exp = g["expected_tvt"].to_numpy(np.float32)
        pred = g["argmax_tvt"].to_numpy(np.float32)
        anchor = g["anchor_tvt"].to_numpy(np.float32)
        delta = true - anchor
        d = np.diff(true)
        signs = np.sign(d[np.abs(d) > 1.0])
        turns = int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0
        rows.append(
            {
                "well_id": well,
                "n": int(len(g)),
                "range_ft": float(np.nanmax(true) - np.nanmin(true)),
                "terminal_delta_ft": float(delta[-1]),
                "turns": turns,
                "expected_rmse": float(np.sqrt(np.mean((exp - true) ** 2))),
                "argmax_rmse": float(np.sqrt(np.mean((pred - true) ** 2))),
                "anchor_rmse": float(np.sqrt(np.mean((anchor - true) ** 2))),
                "expected_gain_vs_anchor": float(
                    np.sqrt(np.mean((anchor - true) ** 2)) - np.sqrt(np.mean((exp - true) ** 2))
                ),
            }
        )
    return pd.DataFrame(rows)


def select_wells(stats: pd.DataFrame, max_wells: int) -> list[str]:
    selected: list[str] = []

    def add(ids: list[str]) -> None:
        for item in ids:
            if item not in selected:
                selected.append(item)

    add(stats.sort_values("expected_gain_vs_anchor", ascending=False).head(max(2, max_wells // 4))["well_id"].tolist())
    add(stats.sort_values("expected_gain_vs_anchor", ascending=True).head(max(2, max_wells // 4))["well_id"].tolist())
    add(stats.sort_values(["turns", "range_ft"], ascending=False).head(max(2, max_wells // 4))["well_id"].tolist())
    add(stats.sort_values("range_ft", ascending=False).head(max(2, max_wells // 4))["well_id"].tolist())
    return selected[:max_wells]


def plot_well(well_df: pd.DataFrame, out_path: Path, title: str, score_kind: str) -> None:
    g = well_df.sort_values(["x", "row_order"]).reset_index(drop=True)
    x = g["x"].to_numpy(np.float32)
    if np.unique(x).size < len(x):
        x = np.arange(len(g), dtype=np.float32)
    cand_tvt = np.stack(g["candidate_tvt"].to_numpy())
    scores = np.stack(g[score_kind].to_numpy())
    candidate_type = np.stack(g["candidate_type"].to_numpy())

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, values, name in [
        (axes[0], scores, score_kind),
        (axes[1], np.stack(g["raw_gr_similarity"].to_numpy()), "raw_gr_similarity"),
    ]:
        flat_x = np.repeat(x, cand_tvt.shape[1])
        flat_y = cand_tvt.reshape(-1)
        flat_v = values.reshape(-1)
        sc = ax.scatter(flat_x, flat_y, c=flat_v, s=12, cmap="viridis", alpha=0.88, linewidths=0)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label(name)
        ax.plot(x, g["true_tvt"].to_numpy(np.float32), color="white", lw=2.6, label="true TVT")
        ax.plot(x, g["true_tvt"].to_numpy(np.float32), color="black", lw=1.1)
        ax.plot(x, g["expected_tvt"].to_numpy(np.float32), color="#ff2d55", lw=1.8, label="expected")
        ax.plot(x, g["argmax_tvt"].to_numpy(np.float32), color="#00a6d6", lw=1.2, label="argmax")
        ax.plot(x, g["anchor_tvt"].to_numpy(np.float32), color="#ffcc00", lw=1.4, ls="--", label="anchor")
        anchor_mask = candidate_type == 4
        if anchor_mask.any():
            ax.scatter(
                np.repeat(x, cand_tvt.shape[1])[anchor_mask.reshape(-1)],
                cand_tvt.reshape(-1)[anchor_mask.reshape(-1)],
                marker="x",
                s=14,
                color="orange",
                alpha=0.7,
                label="anchor cand",
            )
        ax.grid(alpha=0.15)
        ax.set_xlabel("MD/order")
        ax.set_title(name)
    axes[0].set_ylabel("Candidate TVT")
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", default="outputs/tvt_matching_candidate_dataset_v2_fine_anchor_priority")
    p.add_argument("--run-dir", default="outputs/hiformer_contrastive_candidates_v1")
    p.add_argument("--checkpoint", default="")
    p.add_argument("--out-dir", default="")
    p.add_argument("--max-wells", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", default="auto")
    p.add_argument("--score-kind", choices=("score", "prob"), default="prob")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else run_dir / "best_hiformer_contrastive.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "similarity_matrices"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = load_cfg(run_dir, ckpt)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))

    raw = load_dataset(Path(args.dataset_dir))
    train_mask, val_mask = split_by_well(raw["well_id"], cfg.val_frac, cfg.seed)
    data = prepare_arrays(Path(args.dataset_dir), train_mask)
    val_idx = np.flatnonzero(val_mask)
    val_ds = ContrastiveCandidateDataset(data, val_idx)
    model = HiFormerContrastiveCandidateModel(
        trajectory_dim=data["trajectory"].shape[-1],
        scalar_dim=data["candidate_scalar"].shape[-1],
        cfg=cfg,
    ).to(device)
    model.load_state_dict(ckpt["model"])

    scores, probs = predict(model, val_ds, args.batch_size, device, cfg)
    pred_idx = np.argmax(scores, axis=1)
    expected = np.sum(probs * raw["candidate_tvt"][val_idx], axis=1)
    x = md_axis(raw, val_idx)
    rows = []
    for local_i, global_i in enumerate(val_idx):
        rows.append(
            {
                "global_row": int(global_i),
                "row_order": int(local_i),
                "well_id": str(raw["well_id"][global_i]),
                "x": float(x[local_i]),
                "true_tvt": float(raw["true_tvt"][global_i]),
                "anchor_tvt": float(raw["anchor_tvt"][global_i]),
                "expected_tvt": float(expected[local_i]),
                "argmax_tvt": float(raw["candidate_tvt"][global_i, pred_idx[local_i]]),
                "candidate_tvt": raw["candidate_tvt"][global_i].astype(np.float32),
                "candidate_type": raw["candidate_type"][global_i].astype(np.int64),
                "raw_gr_similarity": raw["raw_gr_similarity"][global_i].astype(np.float32),
                "score": scores[local_i].astype(np.float32),
                "prob": probs[local_i].astype(np.float32),
            }
        )
    df = pd.DataFrame(rows)
    stats = well_stats(df)
    stats.to_csv(out_dir / "well_similarity_matrix_stats.csv", index=False)
    selected = select_wells(stats, args.max_wells)
    pd.DataFrame({"well_id": selected}).to_csv(out_dir / "selected_wells.csv", index=False)

    manifest = []
    for rank, well in enumerate(selected, 1):
        g = df[df["well_id"] == well].copy()
        s = stats[stats["well_id"] == well].iloc[0].to_dict()
        title = (
            f"{rank:02d} {well} | exp_rmse={s['expected_rmse']:.2f} "
            f"anchor={s['anchor_rmse']:.2f} gain={s['expected_gain_vs_anchor']:.2f} "
            f"range={s['range_ft']:.1f} turns={int(s['turns'])}"
        )
        safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(well))
        out_path = out_dir / f"{rank:02d}_{safe}_similarity.png"
        plot_well(g, out_path, title, args.score_kind)
        manifest.append({"well_id": well, "figure": str(out_path), **s})
    pd.DataFrame(manifest).to_csv(out_dir / "manifest.csv", index=False)
    print(json.dumps({"out_dir": str(out_dir), "figures": len(manifest)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
