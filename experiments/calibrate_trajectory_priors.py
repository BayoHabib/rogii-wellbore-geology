"""Calibrate empirical TVT-velocity priors from real NPZ wells."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.trajectory_typewell_signal import (
    aggregate_velocity_summaries,
    summarize_velocity_profile,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/npz/rogii/train")
    parser.add_argument("--pattern", default="*.npz")
    parser.add_argument("--smooth-length-ft", type=float, default=20.0)
    parser.add_argument("--out", default="outputs/trajectory_priors/velocity_priors.json")
    args = parser.parse_args()

    files = sorted(Path(args.data_dir).glob(args.pattern))
    if not files:
        raise FileNotFoundError(f"no NPZ files found under {args.data_dir!r}")

    summaries = []
    failures = []
    for path in files:
        try:
            with np.load(path, allow_pickle=False) as data:
                summary = summarize_velocity_profile(
                    data["h_MD"],
                    data["h_TVT"],
                    smooth_length_ft=args.smooth_length_ft,
                )
            summary["well_id"] = path.stem
            summaries.append(summary)
        except (KeyError, ValueError, OSError) as exc:
            failures.append({"well_id": path.stem, "error": str(exc)})

    if not summaries:
        raise RuntimeError("no valid wells could be calibrated")
    aggregate = aggregate_velocity_summaries(summaries)
    output = {
        "config": {
            "data_dir": str(args.data_dir),
            "pattern": args.pattern,
            "smooth_length_ft": float(args.smooth_length_ft),
        },
        "population": aggregate,
        "wells": summaries,
        "failures": failures,
    }
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"calibrated={len(summaries)} failed={len(failures)}")
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
