#!/usr/bin/env python3
"""Convert ROGII CSV well bundles to fast per-well NPZ files.

The dense aligner repeatedly reads horizontal/typewell arrays.  CSV parsing is
unnecessary overhead on RunPod, so this script creates an uncompressed NPZ cache
with a compact JSON index.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rogii.config import CFG  # noqa: E402
from rogii.io import discover_wells, load_horizontal_well, load_typewell  # noqa: E402


H_COLUMNS = ["MD", "X", "Y", "Z", "GR", "TVT", "TVT_input"]
T_COLUMNS = ["TVT", "GR"]


def numeric_array(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float32)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(np.float32)


def convert_one(args: tuple[str, str, str, str]) -> dict:
    split, well_id, h_path_s, t_path_s, out_path_s = args
    h_path = Path(h_path_s)
    t_path = Path(t_path_s)
    out_path = Path(out_path_s)
    h = load_horizontal_well(h_path)
    t = load_typewell(t_path)

    arrays: dict[str, np.ndarray] = {
        "well_id": np.asarray(str(well_id)),
        "split": np.asarray(str(split)),
        "h_row_index": h["row_index"].to_numpy(np.int32),
        "t_row_index": t["row_index"].to_numpy(np.int32),
    }
    for col in H_COLUMNS:
        arrays[f"h_{col}"] = numeric_array(h, col)
    for col in T_COLUMNS:
        arrays[f"t_{col}"] = numeric_array(t, col)

    visible = np.isfinite(arrays["h_TVT_input"])
    eval_mask = (~visible) & np.isfinite(arrays["h_TVT"])
    arrays["h_visible_mask"] = visible.astype(np.bool_)
    arrays["h_eval_mask"] = eval_mask.astype(np.bool_)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)
    return {
        "well_id": str(well_id),
        "split": str(split),
        "path": str(out_path),
        "n_horizontal": int(len(h)),
        "n_typewell": int(len(t)),
        "n_visible": int(visible.sum()),
        "n_eval": int(eval_mask.sum()),
        "has_train_target": bool(np.isfinite(arrays["h_TVT"]).any()),
    }


def run_split(split: str, data_root: Path, out_dir: Path, jobs: int, max_wells: int) -> list[dict]:
    wells = discover_wells(data_root, split)
    if max_wells > 0:
        wells = wells[: int(max_wells)]
    tasks = []
    for w in wells:
        out_path = out_dir / split / f"{w.well_id}.npz"
        tasks.append((split, w.well_id, str(w.horizontal_path), str(w.typewell_path), str(out_path)))

    rows = []
    t0 = time.perf_counter()
    if int(jobs) <= 1:
        for i, task in enumerate(tasks, start=1):
            rows.append(convert_one(task))
            if i % 100 == 0:
                print(f"[npz-cache] split={split} converted={i}/{len(tasks)} sec={time.perf_counter() - t0:.1f}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=int(jobs)) as ex:
            futs = [ex.submit(convert_one, task) for task in tasks]
            for i, fut in enumerate(as_completed(futs), start=1):
                rows.append(fut.result())
                if i % 100 == 0:
                    print(f"[npz-cache] split={split} converted={i}/{len(tasks)} sec={time.perf_counter() - t0:.1f}", flush=True)
    rows = sorted(rows, key=lambda r: r["well_id"])
    (out_dir / f"{split}_index.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=CFG.DATA_ROOT)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--splits", default="train,test")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--max-wells", type=int, default=0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"data_root": str(args.data_root), "splits": {}, "created_at_unix": time.time()}
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        rows = run_split(split, args.data_root, args.out_dir, args.jobs, args.max_wells)
        payload["splits"][split] = {
            "n_wells": int(len(rows)),
            "n_horizontal": int(sum(r["n_horizontal"] for r in rows)),
            "n_typewell": int(sum(r["n_typewell"] for r in rows)),
            "n_eval": int(sum(r["n_eval"] for r in rows)),
        }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
