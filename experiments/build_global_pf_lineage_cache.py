#!/usr/bin/env python3
"""Generate complete PF lineages and cache whole-well global-ranking banks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.typewell_grouped_split import split_real_well_typewell_grouped_fold  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    FLAT_ALIAS_CANDIDATE,
    MICRO_OFFSET_CANDIDATE,
    PF_CANDIDATE,
    TRUTH_CANDIDATE,
    anchored_micro_offset_paths,
    build_global_curve_bank,
    flattened_pf_alias_paths,
    select_diverse_curve_indices,
)
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    run_segment_typewell_particle_filter,
)
from models.typewell_path_mcmc import reconstruct_pf_lineages  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=2048)
    parser.add_argument("--candidate-count", type=int, default=64)
    parser.add_argument(
        "--validation-candidate-count",
        type=int,
        default=0,
        help="operational OOF bank size; 0 reuses candidate-count",
    )
    parser.add_argument("--train-pool-count", type=int, default=256)
    parser.add_argument("--flat-alias-count", type=int, default=12)
    parser.add_argument("--segment-ft", type=float, default=128.0)
    parser.add_argument("--segment-overlap-ft", type=float, default=0.0)
    parser.add_argument("--max-points", type=int, default=2048)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-validation", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--manifest-name", default="manifest.json")
    return parser.parse_args()


def _even_subset(paths: list[Path], limit: int) -> list[Path]:
    if limit <= 0 or limit >= len(paths):
        return paths
    indices = np.linspace(0, len(paths) - 1, limit).round().astype(int)
    return [paths[int(index)] for index in indices]


def _write_manifest(
    path: Path,
    args: argparse.Namespace,
    config: SegmentParticleFilterConfig,
    records: list[dict[str, object]],
    failures: list[dict[str, str]],
) -> None:
    payload = {
        "format": "global_pf_curve_bank_v2_dynamic_train_pool",
        "split_mode": "grouped_typewell_oof",
        "fold": args.fold,
        "n_folds": args.n_folds,
        "split_seed": args.split_seed,
        "particles": args.particles,
        "candidate_count": args.candidate_count,
        "validation_candidate_count": (
            args.validation_candidate_count or args.candidate_count
        ),
        "train_pool_count": args.train_pool_count,
        "flat_alias_count": args.flat_alias_count,
        "max_points": args.max_points,
        "pf_config": asdict(config),
        "wells": records,
        "failures": failures,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, validation_paths = split_real_well_typewell_grouped_fold(
        all_paths, args.fold, args.n_folds, args.split_seed
    )
    train_paths = _even_subset(train_paths, args.limit_train)
    validation_paths = _even_subset(validation_paths, args.limit_validation)
    if args.skip_train:
        train_paths = []
    if args.skip_validation:
        validation_paths = []
    work = [("train", path) for path in train_paths] + [
        ("validation", path) for path in validation_paths
    ]
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")
    work = work[args.shard_index :: args.num_shards]
    device = torch.device(args.device)
    config = SegmentParticleFilterConfig(
        n_particles=args.particles,
        segment_length_ft=args.segment_ft,
        segment_overlap_ft=args.segment_overlap_ft,
        include_anchor_candidate=True,
        store_segment_particles=True,
    )
    records: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    manifest_path = args.out_dir / args.manifest_name
    if manifest_path.exists() and (args.skip_train or args.skip_validation):
        previous = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        preserved_splits = set()
        if args.skip_train:
            preserved_splits.add("train")
        if args.skip_validation:
            preserved_splits.add("validation")
        records.extend(
            record
            for record in previous.get("wells", [])
            if record.get("split") in preserved_splits
        )
        failures.extend(
            failure
            for failure in previous.get("failures", [])
            if failure.get("split") in preserved_splits
        )
    started_all = time.perf_counter()
    for work_index, (split, source_path) in enumerate(work):
        well_id = source_path.stem
        destination = args.out_dir / f"{well_id}.pt"
        started = time.perf_counter()
        try:
            if destination.exists() and not args.overwrite:
                payload = torch.load(destination, map_location="cpu", weights_only=True)
                bank = payload["bank"]
                metadata = payload.get("metadata", {})
            else:
                case = load_pf_real_case(source_path)
                visible = np.asarray(case["visible"], dtype=bool)
                anchor_index = int(np.flatnonzero(visible)[-1])
                anchor_tvt = float(np.asarray(case["input_tvt"])[anchor_index])
                generator = torch.Generator(device=device).manual_seed(
                    args.seed + int(well_id[:8], 16)
                )
                result = run_segment_typewell_particle_filter(
                    case["md"],
                    case["z"],
                    case["gr"],
                    case["typewell_tvt"],
                    case["typewell_gr"],
                    case["input_tvt"],
                    visible,
                    cfg=config,
                    device=device,
                    generator=generator,
                )
                lineages, cumulative_score = reconstruct_pf_lineages(result, anchor_tvt)
                paths = lineages.numpy().astype(np.float32)
                scores = cumulative_score.numpy().astype(np.float32)
                md = np.asarray(case["md"], dtype=np.float32)[anchor_index:]
                observed = np.asarray(case["gr"], dtype=np.float32)[anchor_index:]
                truth = np.asarray(case["true_tvt"], dtype=np.float32)[anchor_index:]
                if split == "train":
                    micro = anchored_micro_offset_paths(truth)
                    flat = flattened_pf_alias_paths(
                        paths,
                        scores,
                        args.flat_alias_count,
                        seed=args.seed + int(well_id[:8], 16) + 17,
                    )
                    reserved = 1 + len(micro) + len(flat)
                    pool_count = max(args.train_pool_count, args.candidate_count, reserved + 1)
                    indices = select_diverse_curve_indices(
                        paths, scores, max(pool_count - reserved, 1)
                    )
                    candidates = np.concatenate(
                        [truth[None], micro, flat, paths[indices]], axis=0
                    )
                    prior = np.concatenate(
                        [np.full(reserved, np.nan, dtype=np.float32), scores[indices]]
                    )
                    kinds = np.concatenate(
                        [
                            np.full(1, TRUTH_CANDIDATE, dtype=np.int64),
                            np.full(len(micro), MICRO_OFFSET_CANDIDATE, dtype=np.int64),
                            np.full(len(flat), FLAT_ALIAS_CANDIDATE, dtype=np.int64),
                            np.full(len(indices), PF_CANDIDATE, dtype=np.int64),
                        ]
                    )
                    truth_injected = True
                else:
                    validation_count = (
                        args.validation_candidate_count or args.candidate_count
                    )
                    indices = select_diverse_curve_indices(
                        paths, scores, validation_count
                    )
                    candidates = paths[indices]
                    prior = scores[indices]
                    kinds = np.full(len(indices), PF_CANDIDATE, dtype=np.int64)
                    truth_injected = False
                bank = build_global_curve_bank(
                    md=md,
                    observed_gr=observed,
                    candidate_tvt=candidates,
                    typewell_tvt=np.asarray(case["typewell_tvt"]),
                    typewell_gr=np.asarray(case["typewell_gr"]),
                    true_tvt=truth,
                    candidate_prior_score=prior,
                    candidate_kind=kinds,
                    max_points=args.max_points,
                )
                full_error = np.sqrt(np.mean((paths - truth[None]) ** 2, axis=1))
                metadata = {
                    "pf_selected_rmse_ft": float(full_error[int(np.argmax(scores))]),
                    "full_bank_oracle_rmse_ft": float(np.min(full_error)),
                    "truth_injected": truth_injected,
                    "prediction_length_ft": float(md[-1] - md[0]),
                    "segments": len(result.segment_start_index),
                }
                torch.save(
                    {"bank": bank, "well_id": well_id, "metadata": metadata},
                    destination,
                )
            record = {
                "well_id": well_id,
                "file": destination.name,
                "split": split,
                "candidates": int(bank["candidates"].shape[0]),
                "points": int(bank["candidates"].shape[-1]),
                **metadata,
            }
            records.append(record)
            status = (
                f"oracle={float(bank['candidate_error_ft'].min()):.2f}ft "
                f"elapsed={time.perf_counter() - started:.1f}s"
            )
            print(
                f"[{work_index + 1}/{len(work)}] {split} {well_id} {status}",
                flush=True,
            )
        except Exception as error:  # resumable long cache construction
            failures.append({"well_id": well_id, "split": split, "error": repr(error)})
            print(f"[{work_index + 1}/{len(work)}] failed {well_id}: {error}", flush=True)
        _write_manifest(manifest_path, args, config, records, failures)
    print(
        json.dumps(
            {
                "completed": len(records),
                "failures": len(failures),
                "elapsed_sec": time.perf_counter() - started_all,
                "manifest": str(manifest_path),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
