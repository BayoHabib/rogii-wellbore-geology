#!/usr/bin/env python3
"""Convert ROGII CSV wells to compact per-well NPZ files.

The training code should not depend on pandas or repeatedly parse CSVs.  This
script performs the one-time conversion using only the Python standard library
and NumPy, preserving the raw arrays needed by the readers and audits.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np


DEFAULT_DATA_ROOT = "data/raw/rogii-wellbore-geology-prediction"
DEFAULT_OUT_ROOT = "data/npz/rogii"


def read_numeric_csv(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"empty CSV: {path}")
        columns: dict[str, list[float]] = {name: [] for name in reader.fieldnames}
        for row in reader:
            for name in columns:
                value = row.get(name, "")
                if value == "" or value is None:
                    columns[name].append(float("nan"))
                else:
                    try:
                        columns[name].append(float(value))
                    except ValueError:
                        columns[name].append(float("nan"))
    return {k: np.asarray(v, dtype=np.float32) for k, v in columns.items()}


def sorted_by(values: dict[str, np.ndarray], key: str) -> dict[str, np.ndarray]:
    if key not in values:
        return values
    order = np.argsort(values[key], kind="mergesort")
    return {k: v[order] for k, v in values.items()}


def arr(values: dict[str, np.ndarray], key: str, length: int, dtype=np.float32) -> np.ndarray:
    if key in values:
        return np.asarray(values[key], dtype=dtype)
    fill = False if dtype == bool else np.nan
    return np.full(length, fill, dtype=dtype)


def convert_split(data_root: Path, out_root: Path, split: str, max_wells: int = 0) -> dict:
    split_dir = data_root / split
    out_dir = out_root / split
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    totals = {"n_wells": 0, "n_horizontal": 0, "n_typewell": 0, "n_eval": 0}
    h_paths = sorted(split_dir.glob("*__horizontal_well.csv"))
    if max_wells > 0:
        h_paths = h_paths[: int(max_wells)]
    for h_path in h_paths:
        well_id = h_path.name.replace("__horizontal_well.csv", "")
        t_path = split_dir / f"{well_id}__typewell.csv"
        if not t_path.exists():
            continue
        h = sorted_by(read_numeric_csv(h_path), "MD")
        t = sorted_by(read_numeric_csv(t_path), "TVT")
        n_h = len(next(iter(h.values()))) if h else 0
        n_t = len(next(iter(t.values()))) if t else 0
        h_tvt = arr(h, "TVT", n_h)
        h_tvt_input = arr(h, "TVT_input", n_h)
        visible = np.isfinite(h_tvt_input)
        has_target = np.isfinite(h_tvt)
        eval_mask = (~visible) & has_target
        out_path = out_dir / f"{well_id}.npz"
        np.savez_compressed(
            out_path,
            well_id=np.asarray(well_id),
            split=np.asarray(split),
            h_row_index=np.arange(n_h, dtype=np.int32),
            h_MD=arr(h, "MD", n_h),
            h_X=arr(h, "X", n_h),
            h_Y=arr(h, "Y", n_h),
            h_Z=arr(h, "Z", n_h),
            h_GR=arr(h, "GR", n_h),
            h_TVT=h_tvt,
            h_TVT_input=h_tvt_input,
            h_visible_mask=visible.astype(bool),
            h_eval_mask=eval_mask.astype(bool),
            t_row_index=np.arange(n_t, dtype=np.int32),
            t_TVT=arr(t, "TVT", n_t),
            t_GR=arr(t, "GR", n_t),
        )
        row = {
            "well_id": well_id,
            "split": split,
            "path": str(out_path),
            "n_horizontal": int(n_h),
            "n_typewell": int(n_t),
            "n_visible": int(visible.sum()),
            "n_eval": int(eval_mask.sum()),
            "has_train_target": bool(has_target.any()),
        }
        rows.append(row)
        totals["n_wells"] += 1
        totals["n_horizontal"] += int(n_h)
        totals["n_typewell"] += int(n_t)
        totals["n_eval"] += int(eval_mask.sum())
    (out_root / f"{split}_index.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return totals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out-root", default=DEFAULT_OUT_ROOT)
    parser.add_argument("--splits", default="train,test")
    parser.add_argument("--max-wells", type=int, default=0)
    args = parser.parse_args()
    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {"data_root": str(data_root), "splits": {}, "created_at_unix": time.time()}
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        summary["splits"][split] = convert_split(data_root, out_root, split, args.max_wells)
        print(f"[convert_npz] {split}: {summary['splits'][split]}", flush=True)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
