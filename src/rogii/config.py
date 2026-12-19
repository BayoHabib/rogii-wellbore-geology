"""Project configuration for local ROGII experiments."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _default_data_root() -> Path:
    for env_name in ("ROGII_DATA_ROOT", "DATA_ROOT"):
        value = os.environ.get(env_name)
        if value:
            path = Path(value)
            if (path / "train").exists() and (path / "test").exists():
                return path
    candidates = [
        Path("/kaggle/input/rogii-wellbore-geology-prediction"),
        Path("/workspace/rogii-wellbore-geology-prediction"),
        Path("/workspace/data/raw/rogii-wellbore-geology-prediction"),
        Path("/runpod-volume/rogii-wellbore-geology-prediction"),
        Path("/runpod-volume/data/raw/rogii-wellbore-geology-prediction"),
        Path("data/raw/rogii-wellbore-geology-prediction"),
    ]
    for path in candidates:
        if (path / "train").exists() and (path / "test").exists():
            return path
    return candidates[-1]


def _default_output_dir() -> Path:
    value = os.environ.get("ROGII_OUTPUT_DIR")
    if value:
        return Path(value)
    kaggle_working = Path("/kaggle/working")
    if kaggle_working.exists():
        return kaggle_working
    for path in (Path("/runpod-volume"), Path("/workspace")):
        if path.exists():
            return path / "outputs"
    return Path("outputs")


@dataclass(frozen=True)
class CFG:
    """Default local paths and constants."""

    DATA_ROOT: Path = _default_data_root()
    TRAIN_DIR: Path = DATA_ROOT / "train"
    TEST_DIR: Path = DATA_ROOT / "test"
    OUTPUT_DIR: Path = _default_output_dir()

    SEED: int = 42
    N_FOLDS: int = 5

    SURFACE_COLS = (
        "ANCC",
        "ASTNU",
        "ASTNL",
        "EGFDU",
        "EGFDL",
        "BUDA",
    )
