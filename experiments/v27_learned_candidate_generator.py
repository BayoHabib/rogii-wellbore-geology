#!/usr/bin/env python3
"""Audit supervised data for a learned candidate generator.

Intention
---------
The v25/v26 chain learns too late: v25 generates candidates with a hand-built
GR motif score, then v26 tries to rerank a candidate list that is often badly
ordered.  This first v27 step moves learning into candidate generation.

This script does not train a model yet.  It builds the exact supervised rows
that a learned generator should see:

    horizontal MD row -> true TVT bin as positive
                      -> hard negative TVT bins from the current v25 score
                      -> random negative TVT bins for coverage

The output is an audit table.  If this data construction is wrong, every model
trained on top of it will be wrong too.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v25_multiscale_candidate_generator import (  # noqa: E402
    CFG as V25CFG,
    combined_score_matrix,
    load_index,
    parse_scale_pairs,
    resample_well,
    split_fold,
    topk_separated,
)


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    out_dir: str = "outputs/v27_learned_candidate_generator"
    split: str = "train"
    n_folds: int = 5
    fold: int = 0
    max_wells: int = 0
    n_md: int = 512
    n_tvt: int = 512
    patch_points: int = 64
    raw_top_k: int = 64
    nms_sep_ft: float = 2.0
    scale_pairs: str = "80:8,160:16,320:32,640:64,1200:96"
    min_patch_valid: float = 0.70
    hard_negatives: int = 31
    random_negatives: int = 32
    negative_gap_ft: float = 25.0
    max_rows_per_well: int = 0
    seed: int = 42


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap


def generator_cfg(cfg: CFG) -> V25CFG:
    return V25CFG(
        npz_root=cfg.npz_root,
        out_dir=cfg.out_dir,
        split=cfg.split,
        n_folds=cfg.n_folds,
        fold=cfg.fold,
        max_wells=cfg.max_wells,
        n_md=cfg.n_md,
        n_tvt=cfg.n_tvt,
        patch_points=cfg.patch_points,
        top_k=cfg.raw_top_k,
        nms_sep_ft=cfg.nms_sep_ft,
        scale_pairs=cfg.scale_pairs,
        min_patch_valid=cfg.min_patch_valid,
        diagnostic_plots=0,
        save_candidates=False,
        seed=cfg.seed,
    )


def nearest_grid_index(grid: np.ndarray, value: float) -> int:
    return int(np.clip(np.searchsorted(grid, value), 0, len(grid) - 1))


def nearest_grid_error(grid: np.ndarray, value: float) -> tuple[int, float]:
    right = nearest_grid_index(grid, value)
    left = max(0, right - 1)
    idx = left if abs(float(grid[left]) - value) <= abs(float(grid[right]) - value) else right
    return int(idx), abs(float(grid[idx]) - value)


def unique_preserve_order(values: list[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for value in values:
        ivalue = int(value)
        if ivalue in seen:
            continue
        seen.add(ivalue)
        out.append(ivalue)
    return out


def sample_negative_bins(
    rng: np.random.Generator,
    tvt_grid: np.ndarray,
    true_tvt: float,
    forbidden: set[int],
    count: int,
    negative_gap_ft: float,
) -> list[int]:
    if count <= 0:
        return []
    far = np.flatnonzero(np.abs(tvt_grid.astype(float) - float(true_tvt)) >= float(negative_gap_ft))
    far = np.asarray([int(x) for x in far if int(x) not in forbidden], dtype=np.int64)
    if len(far) == 0:
        return []
    take = min(int(count), len(far))
    return [int(x) for x in rng.choice(far, size=take, replace=False)]


def audit_case(path: Path, cfg: CFG, rng: np.random.Generator) -> list[dict[str, Any]]:
    gen_cfg = generator_cfg(cfg)
    case = resample_well(path, cfg.n_md, cfg.n_tvt)
    score = combined_score_matrix(case, gen_cfg, parse_scale_pairs(cfg.scale_pairs))
    top_idx, top_score = topk_separated(score, case["tvt_grid"], cfg.raw_top_k, cfg.nms_sep_ft)

    tvt_grid = case["tvt_grid"].astype(np.float32)
    true = case["tvt_true"].astype(np.float32)
    mask = case["eval_mask"].astype(bool) & np.isfinite(true)
    row_ids = np.flatnonzero(mask)
    if cfg.max_rows_per_well > 0 and len(row_ids) > cfg.max_rows_per_well:
        row_ids = np.sort(rng.choice(row_ids, size=cfg.max_rows_per_well, replace=False))

    rows: list[dict[str, Any]] = []
    for row_id in row_ids:
        true_tvt = float(true[row_id])
        positive_idx, positive_quant_err = nearest_grid_error(tvt_grid, true_tvt)

        raw_tvt = tvt_grid[top_idx[row_id]]
        raw_err = np.abs(raw_tvt.astype(float) - true_tvt)
        raw_oracle_pos = int(np.argmin(raw_err))
        raw_oracle_err = float(raw_err[raw_oracle_pos])

        hard = [
            int(idx)
            for idx in top_idx[row_id]
            if abs(float(tvt_grid[int(idx)]) - true_tvt) >= float(cfg.negative_gap_ft)
        ][: int(cfg.hard_negatives)]

        chosen = unique_preserve_order([positive_idx] + hard)
        random_neg = sample_negative_bins(
            rng,
            tvt_grid,
            true_tvt,
            forbidden=set(chosen),
            count=int(cfg.random_negatives),
            negative_gap_ft=float(cfg.negative_gap_ft),
        )
        chosen = unique_preserve_order(chosen + random_neg)

        rows.append(
            {
                "well": str(case["well_id"]),
                "row_id": int(row_id),
                "MD": float(case["md"][row_id]),
                "TVT_true": true_tvt,
                "positive_tvt": float(tvt_grid[positive_idx]),
                "positive_quant_abs_err": float(positive_quant_err),
                "n_training_candidates": int(len(chosen)),
                "n_hard_negatives": int(min(len(hard), cfg.hard_negatives)),
                "n_random_negatives": int(max(0, len(chosen) - 1 - min(len(hard), cfg.hard_negatives))),
                "raw_top1_tvt": float(raw_tvt[0]),
                "raw_top1_abs_err": float(raw_err[0]),
                "raw_oracle_abs_err": raw_oracle_err,
                "raw_oracle_rank": raw_oracle_pos + 1,
                "raw_recall_10ft": int(raw_oracle_err <= 10.0),
                "raw_recall_20ft": int(raw_oracle_err <= 20.0),
                "raw_recall_25ft": int(raw_oracle_err <= 25.0),
                "raw_recall_50ft": int(raw_oracle_err <= 50.0),
                "raw_top1_score": float(top_score[row_id, 0]),
                "raw_oracle_score": float(top_score[row_id, raw_oracle_pos]),
            }
        )
    return rows


def summarize(df: pd.DataFrame, cfg: CFG) -> dict[str, Any]:
    if df.empty:
        return {"rows": 0, "wells": 0}
    out: dict[str, Any] = {
        "rows": int(len(df)),
        "wells": int(df["well"].nunique()),
        "n_md": int(cfg.n_md),
        "n_tvt": int(cfg.n_tvt),
        "raw_top_k": int(cfg.raw_top_k),
        "negative_gap_ft": float(cfg.negative_gap_ft),
        "mean_positive_quant_abs_err": float(df["positive_quant_abs_err"].mean()),
        "p95_positive_quant_abs_err": float(df["positive_quant_abs_err"].quantile(0.95)),
        "mean_raw_top1_abs_err": float(df["raw_top1_abs_err"].mean()),
        "median_raw_top1_abs_err": float(df["raw_top1_abs_err"].median()),
        "mean_raw_oracle_abs_err": float(df["raw_oracle_abs_err"].mean()),
        "median_raw_oracle_abs_err": float(df["raw_oracle_abs_err"].median()),
        "mean_raw_oracle_rank": float(df["raw_oracle_rank"].mean()),
        "median_raw_oracle_rank": float(df["raw_oracle_rank"].median()),
    }
    for threshold in (10, 20, 25, 50):
        out[f"raw_recall_{threshold}ft"] = float(df[f"raw_recall_{threshold}ft"].mean())
    return out


def main() -> None:
    cfg = CFG(**vars(build_argparser().parse_args()))
    rng = np.random.default_rng(int(cfg.seed))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    paths = split_fold(load_index(Path(cfg.npz_root), cfg.split), cfg.fold, cfg.n_folds)
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]

    print(
        f"[v27] audit learned generator data wells={len(paths)} "
        f"n_md={cfg.n_md} n_tvt={cfg.n_tvt} raw_top_k={cfg.raw_top_k}",
        flush=True,
    )

    all_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for i, path in enumerate(paths, start=1):
        rows = audit_case(path, cfg, rng)
        all_rows.extend(rows)
        if i == 1 or i % 25 == 0 or i == len(paths):
            print(f"[v27] {i}/{len(paths)} wells rows={len(all_rows)} sec={time.perf_counter()-t0:.1f}", flush=True)

    df = pd.DataFrame(all_rows)
    summary = summarize(df, cfg)
    df.to_csv(out_dir / "candidate_training_audit.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(out_dir / "summary.csv", index=False)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
