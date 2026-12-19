#!/usr/bin/env python3
"""Build whole-well listwise banks from saved complete PF lineage outputs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import split_real_well_typewell_grouped_fold  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    anchored_micro_offset_paths,
    build_global_curve_bank,
    select_diverse_curve_indices,
)
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pf-root", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=64)
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument(
        "--inject-validation-truth",
        action="store_true",
        help="controlled diagnostic only; operational validation leaves truth out",
    )
    parser.add_argument(
        "--pilot-validation-wells",
        type=int,
        default=0,
        help="debug only: split the available PF files locally instead of using grouped OOF",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _well_id(result_path: Path) -> str:
    summary = result_path.parent / "summary.json"
    if summary.exists():
        return str(json.loads(summary.read_text(encoding="utf-8"))["well_id"])
    return result_path.parent.name


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    source_wells = sorted(args.npz_root.glob("*.npz"))
    _, validation = split_real_well_typewell_grouped_fold(
        source_wells, args.fold, args.n_folds, args.split_seed
    )
    validation_ids = {path.stem for path in validation}
    result_paths = sorted(args.pf_root.rglob("full_pf_shape_scores.npz"))
    if args.pilot_validation_wells > 0:
        pilot_count = min(max(args.pilot_validation_wells, 1), max(len(result_paths) - 1, 1))
        effective_validation_ids = {
            _well_id(path) for path in result_paths[-pilot_count:]
        }
    else:
        effective_validation_ids = validation_ids
    records: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for result_path in result_paths:
        well_id = _well_id(result_path)
        source = args.npz_root / f"{well_id}.npz"
        destination = args.out_dir / f"{well_id}.pt"
        try:
            if not source.exists():
                raise FileNotFoundError(source)
            if destination.exists() and not args.overwrite:
                payload = torch.load(destination, map_location="cpu", weights_only=True)
                count = int(payload["bank"]["candidates"].shape[0])
            else:
                case = load_pf_real_case(source)
                visible = np.asarray(case["visible"], dtype=bool)
                anchor_index = int(np.flatnonzero(visible)[-1])
                with np.load(result_path, allow_pickle=False) as archive:
                    paths = np.asarray(archive["paths"], dtype=np.float32)
                    scores = np.asarray(archive["cumulative_pf_score"], dtype=np.float32)
                md = np.asarray(case["md"], dtype=np.float32)[anchor_index:]
                observed = np.asarray(case["gr"], dtype=np.float32)[anchor_index:]
                truth = np.asarray(case["true_tvt"], dtype=np.float32)[anchor_index:]
                if paths.shape[1] != len(md):
                    raise ValueError("saved PF paths and source future MD have different lengths")
                validation_case = well_id in effective_validation_ids
                inject_truth = not validation_case or args.inject_validation_truth
                if inject_truth:
                    reserved = 1 + len(anchored_micro_offset_paths(truth))
                    operational_count = max(args.candidate_count - reserved, 1)
                    indices = select_diverse_curve_indices(paths, scores, operational_count)
                    candidates = np.concatenate(
                        [truth[None], anchored_micro_offset_paths(truth), paths[indices]], axis=0
                    )
                    prior = np.concatenate(
                        [np.full(reserved, np.nan, dtype=np.float32), scores[indices]]
                    )
                else:
                    indices = select_diverse_curve_indices(paths, scores, args.candidate_count)
                    candidates = paths[indices]
                    prior = scores[indices]
                bank = build_global_curve_bank(
                    md=md,
                    observed_gr=observed,
                    candidate_tvt=candidates,
                    typewell_tvt=np.asarray(case["typewell_tvt"]),
                    typewell_gr=np.asarray(case["typewell_gr"]),
                    true_tvt=truth,
                    candidate_prior_score=prior,
                    max_points=args.max_points,
                )
                torch.save({"bank": bank, "well_id": well_id}, destination)
                count = int(bank["candidates"].shape[0])
            records.append(
                {
                    "well_id": well_id,
                    "file": destination.name,
                    "split": "validation" if well_id in effective_validation_ids else "train",
                    "candidates": count,
                    "truth_injected": bool(
                        well_id not in effective_validation_ids or args.inject_validation_truth
                    ),
                }
            )
            print(f"cached {well_id}: K={count}", flush=True)
        except Exception as error:  # keep resumable cache construction
            failures.append({"well_id": well_id, "error": repr(error)})
            print(f"failed {well_id}: {error}", flush=True)
    manifest = {
        "format": "global_pf_curve_bank_v1",
        "fold": args.fold,
        "candidate_count": args.candidate_count,
        "max_points": args.max_points,
        "split_mode": (
            "pilot_not_oof" if args.pilot_validation_wells > 0 else "grouped_typewell_oof"
        ),
        "wells": records,
        "failures": failures,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        f"complete: {len(records)} wells, {len(failures)} failures, "
        f"manifest={args.out_dir / 'manifest.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
