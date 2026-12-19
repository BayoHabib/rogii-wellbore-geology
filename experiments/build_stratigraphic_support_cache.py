#!/usr/bin/env python3
"""Build compact training-only stratigraphic labels from raw CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from run_hiformer_stratigraphic_support_oof import (
    SURFACES,
    stratigraphic_targets,
    typewell_unit_ranges,
)


def run(args: argparse.Namespace) -> None:
    root = Path(args.data_dir) / "train"
    output = Path(args.out_dir) / "train"
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(root.glob("*__horizontal_well.csv"))
    for number, horizontal_path in enumerate(paths, 1):
        well = horizontal_path.name.split("__")[0]
        typewell_path = root / f"{well}__typewell.csv"
        horizontal = pd.read_csv(horizontal_path, usecols=["MD", "Z", *SURFACES])
        typewell = pd.read_csv(typewell_path, usecols=["TVT", "Geology"])
        units, boundaries = stratigraphic_targets(horizontal, args.boundary_radius_ft)
        np.savez_compressed(
            output / f"{well}.npz",
            units=units.astype(np.int8),
            boundaries=boundaries.astype(np.int8),
            typewell_ranges=typewell_unit_ranges(typewell).astype(np.float32),
            boundary_radius_ft=np.float32(args.boundary_radius_ft),
        )
        if number % 100 == 0 or number == len(paths):
            print(f"[strat-cache] {number}/{len(paths)}", flush=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--out-dir", default="data/npz/stratigraphic_support_v1")
    p.add_argument("--boundary-radius-ft", type=float, default=3.0)
    return p


if __name__ == "__main__":
    run(parser().parse_args())

