#!/usr/bin/env python3
"""Evaluate HiFormer contrastive checkpoint under candidate-type policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_hiformer_contrastive_candidates import CFG, HiFormerContrastiveCandidateModel, prepare_arrays  # noqa: E402
from train_tvt_candidate_matcher import (  # noqa: E402
    TYPE_ANCHOR,
    TYPE_ANCHOR_NEAR,
    TYPE_FAR_NEG,
    TYPE_HARD_GR_NEG,
    TYPE_NEAR_NEG,
    TYPE_POSITIVE,
    load_dataset,
    split_by_well,
)


POLICIES = {
    "all": (TYPE_POSITIVE, TYPE_NEAR_NEG, TYPE_HARD_GR_NEG, TYPE_FAR_NEG, TYPE_ANCHOR, TYPE_ANCHOR_NEAR),
    "inference": (TYPE_HARD_GR_NEG, TYPE_FAR_NEG, TYPE_ANCHOR, TYPE_ANCHOR_NEAR),
    "no_positive": (TYPE_NEAR_NEG, TYPE_HARD_GR_NEG, TYPE_FAR_NEG, TYPE_ANCHOR, TYPE_ANCHOR_NEAR),
}


def metrics(errors: list[np.ndarray]) -> dict[str, float]:
    e = np.concatenate(errors).astype(np.float32)
    return {
        "rmse": float(np.sqrt(np.mean(e * e))),
        "mae": float(np.mean(e)),
        "median_abs": float(np.median(e)),
        "hit5": float(np.mean(e <= 5.0)),
        "hit10": float(np.mean(e <= 10.0)),
        "hit20": float(np.mean(e <= 20.0)),
    }


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", default="outputs/hiformer_contrastive_candidates_v1")
    p.add_argument("--policy", choices=tuple(POLICIES), default="inference")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    ckpt = torch.load(run_dir / "best_hiformer_contrastive.pt", map_location="cpu", weights_only=False)
    cfg = CFG(**{k: v for k, v in ckpt["cfg"].items() if k in CFG.__dataclass_fields__})
    raw = load_dataset(Path(cfg.dataset_dir))
    train_mask, val_mask = split_by_well(raw["well_id"], cfg.val_frac, cfg.seed)
    data = prepare_arrays(Path(cfg.dataset_dir), train_mask)
    val_idx = np.flatnonzero(val_mask)
    keep = np.isin(raw["candidate_type"][val_idx], np.asarray(POLICIES[args.policy], dtype=np.int64))
    counts = keep.sum(axis=1)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cpu" if args.device == "auto" else args.device))
    model = HiFormerContrastiveCandidateModel(
        trajectory_dim=data["trajectory"].shape[-1],
        scalar_dim=data["candidate_scalar"].shape[-1],
        cfg=cfg,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    err: dict[str, list[np.ndarray]] = {k: [] for k in ("expected", "argmax", "raw", "anchor", "oracle")}
    for start in range(0, len(val_idx), args.batch_size):
        sl = slice(start, min(start + args.batch_size, len(val_idx)))
        gi = val_idx[sl]
        query = torch.from_numpy(data["query_gr"][gi].astype(np.float32)).to(device)
        traj = torch.from_numpy(data["trajectory"][gi].astype(np.float32)).to(device)
        cand_gr = torch.from_numpy(data["candidate_gr"][gi].astype(np.float32)).to(device)
        scalar = torch.from_numpy(data["candidate_scalar"][gi].astype(np.float32)).to(device)
        raw_sim_np = raw["raw_gr_similarity"][gi].astype(np.float32)
        raw_sim = torch.from_numpy(raw_sim_np).to(device)
        cand_tvt_np = raw["candidate_tvt"][gi].astype(np.float32)
        cand_tvt = torch.from_numpy(cand_tvt_np).to(device)
        cand_type_np = raw["candidate_type"][gi].astype(np.int64)
        keep_mask = torch.from_numpy(keep[sl]).to(device)
        true = torch.from_numpy(raw["true_tvt"][gi].astype(np.float32)).to(device)

        scores = model(query, cand_gr, traj, scalar, raw_sim, cfg)
        masked_scores = scores.masked_fill(~keep_mask, -1.0e9)
        masked_raw = raw_sim.masked_fill(~keep_mask, -1.0e9)
        prob = torch.softmax(masked_scores / max(float(cfg.expected_temperature), 1e-6), dim=-1)
        pred_expected = torch.sum(prob * cand_tvt, dim=-1)
        pred_argmax = cand_tvt.gather(1, masked_scores.argmax(dim=1)[:, None]).squeeze(1)
        pred_raw = cand_tvt.gather(1, masked_raw.argmax(dim=1)[:, None]).squeeze(1)
        oracle_dist = torch.abs(cand_tvt - true[:, None]).masked_fill(~keep_mask, 1.0e9)
        oracle_idx = torch.argmin(oracle_dist, dim=1)
        pred_oracle = cand_tvt.gather(1, oracle_idx[:, None]).squeeze(1)
        anchor_mask = torch.from_numpy(cand_type_np == TYPE_ANCHOR).to(device)
        anchor_idx = torch.where(anchor_mask.any(dim=1), anchor_mask.float().argmax(dim=1), masked_raw.argmax(dim=1))
        pred_anchor = cand_tvt.gather(1, anchor_idx[:, None]).squeeze(1)

        for name, pred in (
            ("expected", pred_expected),
            ("argmax", pred_argmax),
            ("raw", pred_raw),
            ("anchor", pred_anchor),
            ("oracle", pred_oracle),
        ):
            err[name].append(torch.abs(pred - true).cpu().numpy())

    out = {
        "policy": args.policy,
        "candidate_count_min": int(np.min(counts)),
        "candidate_count_median": float(np.median(counts)),
        "candidate_count_max": int(np.max(counts)),
        "rows": int(len(val_idx)),
        **{name: metrics(values) for name, values in err.items()},
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
