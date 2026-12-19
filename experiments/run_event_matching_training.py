#!/usr/bin/env python3
"""Compatibility entrypoint for the portable event matching training pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_kaggle_event_matching_training import main


if __name__ == "__main__":
    main()
