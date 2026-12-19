#!/usr/bin/env python3
"""Build native-MD PF particle caches for the causal sequential observer.

Unlike ``build_global_pf_lineage_cache.py``, this script never resamples an
MD trajectory.  Each particle path is retained at the original samples of its
PF segment; ``GR_h`` stays at its original 1-ft resolution.
"""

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

from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402
from models.raw_pf_sequential_cache import build_raw_pf_sequential_payload  # noqa: E402
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    run_segment_typewell_particle_filter,
)
from models.typewell_grouped_split import split_real_well_typewell_grouped_fold  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=1024)
    parser.add_argument("--retain-particles", type=int, default=0,
                        help="0 retains every PF particle; otherwise keep a quality/diversity subset per segment")
    parser.add_argument("--segment-ft", type=float, default=128.0)
    parser.add_argument("--segment-overlap-ft", type=float, default=0.0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-validation", type=int, default=0)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--seed", type=int, default=20260726)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--manifest-name", default="manifest.json")
    return parser.parse_args()


def _even_subset(paths: list[Path], limit: int) -> list[Path]:
    if limit <= 0 or limit >= len(paths):
        return paths
    indices = np.linspace(0, len(paths) - 1, limit).round().astype(int)
    return [paths[int(index)] for index in indices]


def _write_manifest(path: Path, args: argparse.Namespace, config: SegmentParticleFilterConfig,
                    records: list[dict[str, object]], failures: list[dict[str, str]]) -> None:
    path.write_text(json.dumps({
        "format": "raw_pf_sequential_cache_v1",
        "split_mode": "grouped_typewell_oof",
        "fold": args.fold,
        "n_folds": args.n_folds,
        "split_seed": args.split_seed,
        "pf_config": asdict(config),
        "retain_particles": args.retain_particles,
        "wells": records,
        "failures": failures,
    }, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_paths = sorted(args.npz_root.glob("*.npz"))
    train_paths, validation_paths = split_real_well_typewell_grouped_fold(
        all_paths, args.fold, args.n_folds, args.split_seed
    )
    train_paths = [] if args.skip_train else _even_subset(train_paths, args.limit_train)
    validation_paths = [] if args.skip_validation else _even_subset(validation_paths, args.limit_validation)
    work = [("train", path) for path in train_paths] + [("validation", path) for path in validation_paths]
    config = SegmentParticleFilterConfig(
        n_particles=args.particles,
        segment_length_ft=args.segment_ft,
        segment_overlap_ft=args.segment_overlap_ft,
        include_anchor_candidate=True,
        store_segment_particles=True,
    )
    manifest_path = args.out_dir / args.manifest_name
    records: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    started_all = time.perf_counter()
    for number, (split, source) in enumerate(work, start=1):
        destination = args.out_dir / f"{source.stem}.pt"
        started = time.perf_counter()
        try:
            if destination.exists() and not args.overwrite:
                payload = torch.load(destination, map_location="cpu", weights_only=True)
            else:
                case = load_pf_real_case(source)
                generator = torch.Generator(device=args.device).manual_seed(args.seed + int(source.stem[:8], 16))
                result = run_segment_typewell_particle_filter(
                    case["md"], case["z"], case["gr"], case["typewell_tvt"], case["typewell_gr"],
                    case["input_tvt"], case["visible"], cfg=config, device=args.device, generator=generator,
                )
                if result.segment_particle_paths is None or result.segment_particle_scores is None or result.segment_parent_indices is None:
                    raise RuntimeError("PF did not retain native segment particle histories")
                payload = build_raw_pf_sequential_payload(
                    well_id=str(case["well_id"]),
                    md=torch.as_tensor(case["md"]), horizontal_gr=torch.as_tensor(case["gr"]),
                    input_tvt=torch.as_tensor(case["input_tvt"]), visible_mask=torch.as_tensor(case["visible"]),
                    true_tvt=torch.as_tensor(case["true_tvt"]), typewell_tvt=torch.as_tensor(case["typewell_tvt"]),
                    typewell_gr=torch.as_tensor(case["typewell_gr"]),
                    segment_starts=result.segment_start_index,
                    segment_context_starts=result.segment_context_start_index,
                    segment_ends=result.segment_end_index,
                    segment_paths=result.segment_particle_paths,
                    segment_scores=result.segment_particle_scores,
                    segment_parents=result.segment_parent_indices,
                    retain_particles=args.retain_particles,
                )
                torch.save(payload, destination)
            raw = payload["raw"]
            record = {
                "well_id": str(payload["well_id"]), "file": destination.name, "split": split,
                "native_points": int(raw["md"].numel()), "segments": len(payload["segments"]),
                "median_md_step_ft": float(payload["metadata"]["median_md_step_ft"]),
                "particles_first_segment": int(payload["segments"][0]["particle_tvt"].shape[0]),
            }
            records.append(record)
            print(f"[{number}/{len(work)}] {split} {record['well_id']} native={record['native_points']} "
                  f"step={record['median_md_step_ft']:.3f}ft segments={record['segments']} "
                  f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
        except Exception as error:
            failures.append({"well_id": source.stem, "split": split, "error": repr(error)})
            print(f"[{number}/{len(work)}] failed {source.stem}: {error}", flush=True)
        _write_manifest(manifest_path, args, config, records, failures)
    print(f"complete wells={len(records)} failures={len(failures)} elapsed={time.perf_counter() - started_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
