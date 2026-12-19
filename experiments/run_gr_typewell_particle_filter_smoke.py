#!/usr/bin/env python3
"""Short GPU/CPU smoke run for GR/Typewell particle filtering on real wells."""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    MatchingShardDataset,
    inspect_matching_shards,
    list_matching_shards,
    split_matching_indices_by_well,
    split_matching_indices_by_well_fold,
)
from models.gr_typewell_matcher import GRTypewellMatcher, MatcherConfig  # noqa: E402
from models.gr_typewell_particle_filter import ParticleFilterConfig, run_gr_typewell_particle_filter  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="outputs/tvt_matching_candidate_dataset_full")
    parser.add_argument("--well-npz-dir", default="data/npz/rogii/train")
    parser.add_argument("--checkpoint", default="outputs/gr_typewell_matcher_v11_smart_contrast_run01/best_recall_at_1.pt")
    parser.add_argument("--out-dir", default="outputs/gr_typewell_particle_filter_smoke")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--max-wells", type=int, default=3)
    parser.add_argument("--max-rows-per-well", type=int, default=160)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--n-particles", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--sigma-x", type=float, default=1.0)
    parser.add_argument("--sigma-v", type=float, default=0.02)
    parser.add_argument("--rho", type=float, default=0.95)
    parser.add_argument("--window-half-width-tvt", type=float, default=40.0)
    parser.add_argument("--max-candidates-per-forward", type=int, default=128)
    parser.add_argument("--seed", type=int, default=1337)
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
            anchor_aware_score=bool(cfg.get("anchor_aware_score", False)),
            anchor_aware_hidden=int(cfg.get("anchor_aware_hidden", 32)),
        )
    ).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return model, checkpoint


def load_row_metadata(shards: list[Path]) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    offset = 0
    for info in inspect_matching_shards(shards):
        with np.load(info.path, allow_pickle=False) as archive:
            count = int(archive["md"].shape[0])
            rows.append(
                pd.DataFrame(
                    {
                        "global_index": np.arange(offset, offset + count, dtype=np.int64),
                        "well_id": np.asarray(archive["well_id"]).astype(str),
                        "md": np.asarray(archive["md"], dtype=np.float32),
                    }
                )
            )
        offset += int(info.length)
    return pd.concat(rows, ignore_index=True)


def select_well_indices(metadata: pd.DataFrame, val_indices: np.ndarray, max_wells: int, max_rows: int, stride: int) -> dict[str, np.ndarray]:
    val = metadata.loc[metadata["global_index"].isin(set(np.asarray(val_indices, dtype=np.int64).tolist()))].copy()
    selected: dict[str, np.ndarray] = {}
    for well_id, group in val.sort_values(["well_id", "md"]).groupby("well_id", sort=False):
        idx = group["global_index"].to_numpy(np.int64)
        idx = idx[:: max(1, int(stride))]
        if idx.size < 8:
            continue
        if max_rows > 0:
            idx = idx[:max_rows]
        selected[str(well_id)] = idx
        if len(selected) >= max_wells:
            break
    if not selected:
        raise RuntimeError("No validation wells selected for PF smoke run")
    return selected


def load_typewell(well_npz_dir: Path, well_id: str) -> tuple[np.ndarray, np.ndarray]:
    path = well_npz_dir / f"{well_id}.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing typewell NPZ for well {well_id}: {path}")
    with np.load(path, allow_pickle=False) as archive:
        tvt = np.asarray(archive["t_TVT"], dtype=np.float32)
        gr = np.asarray(archive["t_GR"], dtype=np.float32)
    order = np.argsort(tvt, kind="mergesort")
    tvt = tvt[order]
    gr = gr[order]
    valid = np.isfinite(tvt) & np.isfinite(gr)
    return tvt[valid], gr[valid]


def gather_well_rows(dataset: MatchingShardDataset, global_indices: np.ndarray) -> dict[str, np.ndarray]:
    by_global = {int(dataset[i]["global_index"]): i for i in range(len(dataset))}
    rows = [dataset[by_global[int(global_i)]] for global_i in global_indices]
    return {
        "query": torch.stack([row["query"] for row in rows], dim=0).numpy(),
        "trajectory": torch.stack([row["trajectory"] for row in rows], dim=0).numpy(),
        "md": np.asarray([float(row["global_index"]) for row in rows], dtype=np.float32),
        "true_tvt": np.asarray([float(row["true_tvt"]) for row in rows], dtype=np.float32),
        "anchor_tvt": np.asarray([float(row["anchor_tvt"]) for row in rows], dtype=np.float32),
    }


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(pred, dtype=np.float32) - np.asarray(true, dtype=np.float32)))))


def save_well_diagnostics(out_dir: Path, well_id: str, well_rows: dict[str, np.ndarray], result) -> None:
    pred = result.tvt_estimate.numpy()
    true = np.asarray(well_rows["true_tvt"], dtype=np.float32)
    anchor = np.asarray(well_rows["anchor_tvt"], dtype=np.float32)
    md = np.asarray(well_rows["md"], dtype=np.float32)
    table = pd.DataFrame(
        {
            "well_id": well_id,
            "md": md,
            "true_tvt": true,
            "anchor_tvt": anchor,
            "pf_estimate": pred,
            "pf_mean": result.tvt_mean.numpy(),
            "pf_median": result.tvt_median.numpy(),
            "pf_map": result.tvt_map.numpy(),
            "ess": result.ess.numpy(),
            "resampled": result.resampled.numpy().astype(bool),
            "pf_error": pred - true,
            "anchor_error": anchor - true,
        }
    )
    csv_path = out_dir / f"{well_id}_path.csv"
    table.to_csv(csv_path, index=False)
    if plt is None:
        return
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2, 1.0]})
    axes[0].plot(md, true, color="black", lw=1.6, label="true TVT")
    axes[0].plot(md, anchor, color="tab:blue", lw=1.1, alpha=0.85, label="anchor")
    axes[0].plot(md, table["pf_median"], color="tab:red", lw=1.2, label="PF median")
    axes[0].plot(md, table["pf_mean"], color="tab:orange", lw=0.9, alpha=0.75, label="PF mean")
    axes[0].plot(md, table["pf_map"], color="tab:purple", lw=0.8, alpha=0.65, label="PF MAP")
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best", ncol=3, fontsize=9)
    axes[0].grid(alpha=0.25)

    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].plot(md, table["pf_error"], color="tab:red", lw=1.1, label="PF - true")
    axes[1].plot(md, table["anchor_error"], color="tab:blue", lw=1.0, alpha=0.85, label="anchor - true")
    axes[1].set_ylabel("Error ft")
    axes[1].legend(loc="best", fontsize=9)
    axes[1].grid(alpha=0.25)

    axes[2].plot(md, table["ess"], color="tab:green", lw=1.0, label="ESS")
    resampled = table["resampled"].to_numpy(bool)
    if np.any(resampled):
        axes[2].scatter(md[resampled], table["ess"].to_numpy()[resampled], s=18, color="tab:red", label="resample")
    axes[2].set_ylabel("ESS")
    axes[2].set_xlabel("MD")
    axes[2].legend(loc="best", fontsize=9)
    axes[2].grid(alpha=0.25)
    fig.suptitle(f"GR/Typewell Particle Filter diagnostic - {well_id}")
    fig.tight_layout()
    fig.savefig(out_dir / f"{well_id}_path.png", dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    shards = list_matching_shards(args.dataset_dir)
    model, checkpoint = load_model(args.checkpoint, device)
    seed = int(checkpoint.get("config", {}).get("seed", args.seed))
    if args.n_folds > 0:
        _, val_indices = split_matching_indices_by_well_fold(shards, n_folds=args.n_folds, fold=args.fold, seed=seed)
    else:
        _, val_indices = split_matching_indices_by_well(shards, seed=seed)
    metadata = load_row_metadata(shards)
    selected = select_well_indices(metadata, val_indices, args.max_wells, args.max_rows_per_well, args.stride)
    dataset = MatchingShardDataset(shards, indices=np.concatenate(list(selected.values())), cache_size=1)
    selected_local = select_well_indices(
        metadata.loc[metadata["global_index"].isin(set(dataset._row_indices.tolist()))],
        dataset._row_indices,
        args.max_wells,
        args.max_rows_per_well,
        1,
    )

    cfg = ParticleFilterConfig(
        n_particles=args.n_particles,
        rho=args.rho,
        sigma_v=args.sigma_v,
        sigma_x=args.sigma_x,
        temperature=args.temperature,
        window_half_width_tvt=args.window_half_width_tvt,
        max_candidates_per_forward=args.max_candidates_per_forward,
        store_particles=False,
    )
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    rows: list[dict] = []
    start_time = time.perf_counter()
    print(f"device={device} wells={len(selected_local)} particles={args.n_particles}", flush=True)
    for well_id, global_indices in selected_local.items():
        well_rows = gather_well_rows(dataset, global_indices)
        md_lookup = metadata.set_index("global_index").loc[global_indices, "md"].to_numpy(np.float32)
        well_rows["md"] = md_lookup
        typewell_tvt, typewell_gr = load_typewell(Path(args.well_npz_dir), well_id)
        t0 = time.perf_counter()
        result = run_gr_typewell_particle_filter(
            model,
            well_rows["query"],
            typewell_tvt,
            typewell_gr,
            well_rows["md"],
            well_rows["anchor_tvt"],
            trajectory=well_rows["trajectory"],
            cfg=cfg,
            device=device,
            generator=generator,
        )
        save_well_diagnostics(out_dir, well_id, well_rows, result)
        elapsed = time.perf_counter() - t0
        pred = result.tvt_estimate.numpy()
        true = well_rows["true_tvt"]
        anchor = well_rows["anchor_tvt"]
        rows.append(
            {
                "well_id": well_id,
                "n_rows": int(len(true)),
                "pf_rmse": rmse(pred, true),
                "anchor_rmse": rmse(anchor, true),
                "pf_minus_anchor_rmse": rmse(pred, true) - rmse(anchor, true),
                "median_ess": float(result.ess.median().item()),
                "min_ess": float(result.ess.min().item()),
                "resample_count": int(result.resampled.sum().item()),
                "elapsed_sec": float(elapsed),
            }
        )
        print(
            f"{well_id}: n={len(true)} pf_rmse={rows[-1]['pf_rmse']:.3f} "
            f"anchor_rmse={rows[-1]['anchor_rmse']:.3f} median_ess={rows[-1]['median_ess']:.1f} "
            f"time={elapsed:.1f}s",
            flush=True,
        )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    summary = {
        "device": str(device),
        "cuda_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "checkpoint": str(args.checkpoint),
        "dataset_dir": str(args.dataset_dir),
        "well_npz_dir": str(args.well_npz_dir),
        "n_wells": int(len(metrics)),
        "mean_pf_rmse": float(metrics["pf_rmse"].mean()),
        "mean_anchor_rmse": float(metrics["anchor_rmse"].mean()),
        "mean_elapsed_sec": float(metrics["elapsed_sec"].mean()),
        "total_elapsed_sec": float(time.perf_counter() - start_time),
        "args": vars(args),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
