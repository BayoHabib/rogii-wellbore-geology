"""Input/output helpers for ROGII well bundles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class WellPaths:
    well_id: str
    horizontal_path: Path
    typewell_path: Path
    image_path: Path | None = None


@dataclass
class WellBundle:
    well_id: str
    horizontal: pd.DataFrame
    typewell: pd.DataFrame
    split: str


def discover_wells(root: Path, split: str) -> list[WellPaths]:
    """Discover all wells in a train or test directory."""

    split_dir = root / split
    if not split_dir.exists():
        return []

    out: list[WellPaths] = []
    for horizontal_path in sorted(split_dir.glob("*__horizontal_well.csv")):
        well_id = horizontal_path.name.split("__")[0]
        typewell_path = split_dir / f"{well_id}__typewell.csv"
        if not typewell_path.exists():
            continue
        image_path = split_dir / f"{well_id}.png"
        out.append(
            WellPaths(
                well_id=well_id,
                horizontal_path=horizontal_path,
                typewell_path=typewell_path,
                image_path=image_path if image_path.exists() else None,
            )
        )
    return out


def load_horizontal_well(path: Path) -> pd.DataFrame:
    """Load and sort a horizontal-well CSV while preserving source row order."""

    df = pd.read_csv(path)
    df["row_index"] = np.arange(len(df), dtype=int)
    if "MD" in df.columns:
        df = df.sort_values("MD", kind="mergesort").reset_index(drop=True)
    return df


def load_typewell(path: Path) -> pd.DataFrame:
    """Load and sort a typewell CSV by TVT when available."""

    df = pd.read_csv(path)
    df["row_index"] = np.arange(len(df), dtype=int)
    if "TVT" in df.columns:
        df = df.sort_values("TVT", kind="mergesort").reset_index(drop=True)
    return df


def load_well_bundle(root: Path, split: str, well_id: str) -> WellBundle:
    """Load horizontal and typewell tables for one well."""

    split_dir = root / split
    horizontal_path = split_dir / f"{well_id}__horizontal_well.csv"
    typewell_path = split_dir / f"{well_id}__typewell.csv"
    return WellBundle(
        well_id=well_id,
        horizontal=load_horizontal_well(horizontal_path),
        typewell=load_typewell(typewell_path),
        split=split,
    )


def find_prediction_start(df: pd.DataFrame) -> int:
    """Return first row where TVT_input is NaN, or len(df) if fully known."""

    if "TVT_input" not in df.columns:
        return len(df)
    missing = df["TVT_input"].isna().to_numpy()
    idx = np.flatnonzero(missing)
    return int(idx[0]) if len(idx) else len(df)

