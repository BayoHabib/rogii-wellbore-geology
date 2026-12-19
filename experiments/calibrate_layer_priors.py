"""Calibrate empirical layer-boundary priors from real TVT trajectories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.trajectory_typewell_signal import detect_velocity_change_points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/npz/rogii/train")
    parser.add_argument("--smooth-length-ft", type=float, default=40.0)
    parser.add_argument("--min-spacing-ft", type=float, default=300.0)
    parser.add_argument("--out", default="outputs/trajectory_priors/layer_priors.json")
    args = parser.parse_args()

    records = []
    failures = []
    for path in sorted(Path(args.data_dir).glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                md = np.asarray(data["h_MD"], dtype=float)
                tvt = np.asarray(data["h_TVT"], dtype=float)
            boundaries = detect_velocity_change_points(
                md,
                tvt,
                smooth_length_ft=args.smooth_length_ft,
                min_spacing_ft=args.min_spacing_ft,
            )
            finite_md = md[np.isfinite(md)]
            finite_md.sort()
            edges = np.r_[finite_md[0], boundaries, finite_md[-1]]
            thickness = np.diff(edges)
            records.append({
                "well_id": path.stem,
                "n_layers": int(len(thickness)),
                "md_length_ft": float(finite_md[-1] - finite_md[0]),
                "thickness_ft": thickness.tolist(),
            })
        except (KeyError, ValueError, OSError) as exc:
            failures.append({"well_id": path.stem, "error": str(exc)})

    if not records:
        raise RuntimeError("no layer priors could be calibrated")
    all_thickness = np.concatenate([np.asarray(r["thickness_ft"], dtype=float) for r in records])
    n_layers = np.asarray([r["n_layers"] for r in records], dtype=float)
    population = {
        "n_wells": int(len(records)),
        "n_layers": {k: float(v) for k, v in zip(("p10", "p50", "p90"), np.quantile(n_layers, [0.10, 0.50, 0.90]))},
        "thickness_ft": {k: float(v) for k, v in zip(("p10", "p50", "p90"), np.quantile(all_thickness, [0.10, 0.50, 0.90]))},
    }
    output = {
        "config": vars(args),
        "population": population,
        "wells": records,
        "failures": failures,
    }
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"calibrated={len(records)} failed={len(failures)}")
    print(f"population={population}")
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
