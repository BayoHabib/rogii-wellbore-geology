#!/usr/bin/env python3
"""Run resumable complete-PF evaluation on one grouped OOF fold."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import split_real_well_typewell_grouped_fold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--particles", type=int, default=2048)
    parser.add_argument("--segment-ft", type=float, default=128.0)
    parser.add_argument("--smooth-ft", type=float, default=4.0)
    parser.add_argument("--patch-batch-size", type=int, default=16)
    parser.add_argument("--amp", choices=("off", "bf16", "fp16"), default="bf16")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def aggregate(out_dir: Path, expected: int) -> dict[str, object]:
    rows = []
    for summary_path in sorted(out_dir.glob("*/summary.json")):
        row = json.loads(summary_path.read_text(encoding="utf-8"))
        rows.append(row)
    total_weight = sum(max(float(row["prediction_length_ft"]), 1.0) for row in rows)

    def pooled(key: str) -> float | None:
        if not rows:
            return None
        return math.sqrt(
            sum(
                float(row[key]) ** 2 * max(float(row["prediction_length_ft"]), 1.0)
                for row in rows
            )
            / total_weight
        )

    result = {
        "completed_wells": len(rows),
        "expected_wells": int(expected),
        "pooled_shape_selected_rmse_ft": pooled("shape_selected_rmse_ft"),
        "pooled_pf_lineage_rmse_ft": pooled("pf_lineage_selected_rmse_ft"),
        "pooled_bank_oracle_rmse_ft": pooled("bank_oracle_rmse_ft"),
        "truth_rank_1_fraction": (
            sum(int(row["truth_shape_rank"]) == 1 for row in rows) / len(rows)
            if rows
            else None
        ),
        "shape_beats_pf_fraction": (
            sum(
                float(row["shape_selected_rmse_ft"])
                < float(row["pf_lineage_selected_rmse_ft"])
                for row in rows
            )
            / len(rows)
            if rows
            else None
        ),
        "rows": rows,
    }
    (out_dir / "aggregate.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    training = argparse.Namespace(**checkpoint["training_args"])
    paths = sorted(args.npz_root.glob("*.npz"))
    _, validation = split_real_well_typewell_grouped_fold(
        paths, training.fold, training.n_folds, training.split_seed
    )
    if args.limit > 0:
        validation = validation[: args.limit]
    print(
        json.dumps(
            {
                "checkpoint_epoch": int(checkpoint["epoch"]),
                "validation_wells": len(validation),
                "particles": int(args.particles),
            }
        ),
        flush=True,
    )
    runner = ROOT / "experiments" / "run_full_pf_with_canonical_shape_score.py"
    failures = []
    for index, well_path in enumerate(validation, start=1):
        case_dir = args.out_dir / well_path.stem
        summary_path = case_dir / "summary.json"
        if summary_path.exists():
            status = "cached"
        else:
            command = [
                sys.executable,
                str(runner),
                "--checkpoint",
                str(args.checkpoint),
                "--well-npz",
                str(well_path),
                "--out-dir",
                str(case_dir),
                "--particles",
                str(args.particles),
                "--segment-ft",
                str(args.segment_ft),
                "--smooth-ft",
                str(args.smooth_ft),
                "--patch-batch-size",
                str(args.patch_batch_size),
                "--amp",
                args.amp,
                "--device",
                args.device,
            ]
            completed = subprocess.run(command, cwd=ROOT, check=False)
            status = "ok" if completed.returncode == 0 else f"failed:{completed.returncode}"
            if completed.returncode != 0:
                failures.append(well_path.stem)
        current = aggregate(args.out_dir, len(validation))
        print(
            json.dumps(
                {
                    "progress": f"{index}/{len(validation)}",
                    "well_id": well_path.stem,
                    "status": status,
                    "pooled_shape_rmse_ft": current["pooled_shape_selected_rmse_ft"],
                    "failures": len(failures),
                }
            ),
            flush=True,
        )
    final = aggregate(args.out_dir, len(validation))
    final["failures"] = failures
    (args.out_dir / "aggregate.json").write_text(
        json.dumps(final, indent=2), encoding="utf-8"
    )
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
