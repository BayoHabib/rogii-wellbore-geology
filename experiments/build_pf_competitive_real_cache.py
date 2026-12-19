#!/usr/bin/env python3
"""Build compact real PF candidate banks for competitive training."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.train_geological_signal_encoder import (  # noqa: E402
    _finite_unique_curve,
    typewell_family_labels,
)
from models.pf_competitive_bank_data import (  # noqa: E402
    build_well_competitive_banks,
    load_pf_real_case,
)
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    run_segment_typewell_particle_filter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--particles", type=int, default=512)
    parser.add_argument("--segment-ft", type=float, default=256.0)
    parser.add_argument("--candidate-count", type=int, default=64)
    parser.add_argument("--points", type=int, default=256)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--max-wells", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def grouped_split(paths: list[Path], validation_fraction: float, seed: int) -> tuple[dict[str, int], set[int]]:
    tvt_curves, gr_curves = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            tvt, gr = _finite_unique_curve(archive["t_TVT"], archive["t_GR"])
        tvt_curves.append(tvt)
        gr_curves.append(gr)
    labels = typewell_family_labels(tvt_curves, gr_curves)
    families = np.unique(labels)
    rng = np.random.default_rng(seed)
    families = families[rng.permutation(len(families))]
    count = min(len(families) - 1, max(1, int(round(len(families) * validation_fraction))))
    validation = set(int(value) for value in families[-count:])
    return {path.stem: int(label) for path, label in zip(paths, labels)}, validation


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = args.out_dir / "wells"
    shard_dir.mkdir(exist_ok=True)
    paths = sorted(args.npz_root.glob("*.npz"))
    family_by_well, validation_families = grouped_split(paths, args.validation_fraction, args.seed)
    if args.max_wells is not None:
        rng = np.random.default_rng(args.seed)
        validation_paths = [path for path in paths if family_by_well[path.stem] in validation_families]
        train_paths = [path for path in paths if family_by_well[path.stem] not in validation_families]
        total = min(int(args.max_wells), len(paths))
        validation_count = min(
            len(validation_paths),
            max(1, int(round(total * float(args.validation_fraction)))),
        )
        train_count = min(len(train_paths), total - validation_count)
        validation_paths = [validation_paths[index] for index in rng.permutation(len(validation_paths))[:validation_count]]
        train_paths = [train_paths[index] for index in rng.permutation(len(train_paths))[:train_count]]
        paths = train_paths + validation_paths
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    cfg = SegmentParticleFilterConfig(
        n_particles=args.particles,
        segment_length_ft=args.segment_ft,
        include_anchor_candidate=True,
        store_segment_particles=True,
    )
    records: list[dict[str, object]] = []
    manifest_path = args.out_dir / "manifest.json"
    existing = {}
    if args.resume and manifest_path.exists():
        existing = {row["well_id"]: row for row in json.loads(manifest_path.read_text())["wells"]}
    for number, path in enumerate(paths, start=1):
        well_id = path.stem
        relative = f"wells/{well_id}.pt"
        output_path = args.out_dir / relative
        if well_id in existing and output_path.exists():
            records.append(existing[well_id])
            continue
        case = load_pf_real_case(path)
        well_seed = (args.seed + int.from_bytes(hashlib.blake2b(well_id.encode(), digest_size=8).digest(), "little")) % (2**63 - 1)
        result = run_segment_typewell_particle_filter(
            case["md"], case["z"], case["gr"], case["typewell_tvt"], case["typewell_gr"],
            case["input_tvt"], case["visible"], cfg=cfg, device=device,
            generator=torch.Generator(device=device).manual_seed(well_seed),
        )
        banks = build_well_competitive_banks(
            case, result, candidate_count=args.candidate_count, points=args.points, pf_config=cfg
        )
        torch.save({"well_id": well_id, "segments": banks}, output_path)
        family = family_by_well[well_id]
        records.append({
            "well_id": well_id,
            "file": relative,
            "segments": len(banks),
            "family": family,
            "split": "validation" if family in validation_families else "train",
        })
        payload = {"configuration": vars(args), "wells": records}
        payload["configuration"] = {key: str(value) if isinstance(value, Path) else value for key, value in payload["configuration"].items()}
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"{number}/{len(paths)} {well_id}: segments={len(banks)} split={records[-1]['split']}", flush=True)
    train_segments = sum(int(row["segments"]) for row in records if row["split"] == "train")
    validation_segments = sum(int(row["segments"]) for row in records if row["split"] == "validation")
    print(json.dumps({"wells": len(records), "train_segments": train_segments, "validation_segments": validation_segments}), flush=True)


if __name__ == "__main__":
    main()
