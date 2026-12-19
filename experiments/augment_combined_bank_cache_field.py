#!/usr/bin/env python3
"""Augment the combined bank cache with FIELD conditioning features.

Adds to every cached bank (no PF rerun, seconds per well):

  candidate_extra [K,3] -- basin position of each candidate relative to the
    kriging center (candidate 0), in repeat units Delta:
      e1 = mean correction / Delta        (which basin)
      e2 = correction at TD / Delta       (terminal basin)
      e3 = std of correction / Delta      (drift vs constant shift)
  field_context [3] -- per-well field evidence, leak-safe:
      f1 = Delta / 25
      f2 = r_boundary / Delta   (deviation of the well's anchor level C_est
                                 from the median C_est of its NEIGHBORS --
                                 visible zones only, the documented
                                 11.01->9.32 prior signal)
      f3 = |r_boundary| / Delta

The right candidate is the one whose correction is consistent with the
field; this is the evidence the ranker never had. Truth is not used.

Usage:
  .venv_gpu\\Scripts\\python.exe -u experiments/augment_combined_bank_cache_field.py ^
      --cache-dir outputs/combined_bank_cache_v1 ^
      --data-dir data/raw/rogii-wellbore-geology-prediction/train
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from invertible_projection.fixed_shape import AnccSurfacePool  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path,
                   default=Path("data/raw/rogii-wellbore-geology-prediction/train"))
    p.add_argument("--stride", type=int, default=4)
    return p.parse_args()


def anchor_level_for(pool: AnccSurfacePool, data_dir: Path, wid: str,
                     stride: int) -> tuple[float, float, float] | None:
    """(C_est, centroid_x, centroid_y) from the visible zone only."""
    try:
        hw = pd.read_csv(data_dir / f"{wid}__horizontal_well.csv",
                         usecols=lambda c: c in ("MD", "X", "Y", "Z",
                                                 "TVT_input"))
    except Exception:
        return None
    if not {"MD", "X", "Y", "Z", "TVT_input"}.issubset(hw.columns):
        return None
    hw = hw.sort_values("MD").reset_index(drop=True)
    ti = hw.TVT_input.values.astype(float)
    vis = np.isfinite(ti)
    if vis.sum() < 20:
        return None
    x = hw.X.values.astype(float)
    y = hw.Y.values.astype(float)
    z = hw.Z.values.astype(float)
    visi = np.where(vis)[0]
    tail = visi[visi >= np.quantile(visi, 0.75)][::stride]
    if len(tail) < 4:
        return None
    cx, cy = float(np.median(x[vis])), float(np.median(y[vis]))
    bad = pool.bad_wells_for(wid, cx, cy)
    anc = pool.predict(np.c_[x[tail], y[tail]], bad)
    c_est = float(np.median(ti[tail] - (anc - z[tail])))
    return c_est, cx, cy


def neighbor_residual(levels: dict[str, tuple[float, float, float]],
                      wid: str, radius_ft: float = 12000.0,
                      datum_window_ft: float = 100.0) -> float:
    """C_est deviation from the median C_est of neighboring wells.

    TVT datums differ between typewell families, so only neighbors within
    `datum_window_ft` of the well's own level are comparable (repeat shifts
    are ~25-60 ft, well inside the window; datum jumps are hundreds of ft).
    """
    if wid not in levels:
        return 0.0
    c_own, cx, cy = levels[wid]
    neighbors = [c for w, (c, x, y) in levels.items()
                 if w != wid and np.hypot(x - cx, y - cy) < radius_ft
                 and abs(c - c_own) < datum_window_ft]
    if len(neighbors) < 3:
        neighbors = [c for w, (c, _, _) in levels.items()
                     if w != wid and abs(c - c_own) < datum_window_ft]
    if not neighbors:
        return 0.0
    return float(c_own - np.median(neighbors))


def main() -> int:
    args = parse_args()
    manifest_path = args.cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print("building leak-safe ANCC pool...", flush=True)
    pool = AnccSurfacePool(str(args.data_dir))
    print("pool: %d samples" % len(pool.PX), flush=True)
    t0 = time.time()
    print("computing anchor levels for all wells...", flush=True)
    levels: dict[str, tuple[float, float, float]] = {}
    for wid in pool.wids:
        result = anchor_level_for(pool, args.data_dir, wid, args.stride)
        if result is not None:
            levels[wid] = result
    print("levels: %d wells in %.0fs" % (len(levels), time.time() - t0),
          flush=True)
    done = 0
    for rec in manifest["wells"]:
        path = args.cache_dir / rec["file"]
        if not path.exists():
            continue
        payload = torch.load(path, weights_only=False)
        bank = payload["bank"]
        tvt = bank["candidate_tvt"].float()                  # [K,L]
        mask = bank["candidate_mask"].bool()
        delta = float(bank.get("repeat_delta",
                               torch.tensor(25.0)).item())
        kriging = tvt[0]
        corr = tvt - kriging[None]
        # eval zone := points where any candidate deviates from the center
        ev = (corr.abs() > 1.0e-3).any(dim=0) & mask[0]
        if int(ev.sum()) < 8:
            ev = mask[0]
        c = corr[:, ev]
        extra = torch.stack(
            [c.mean(dim=1) / delta,
             c[:, -1] / delta,
             c.std(dim=1) / delta], dim=-1)
        rb = neighbor_residual(levels, payload["well_id"])
        rbn = max(min(rb / delta, 4.0), -4.0)
        context = torch.tensor([delta / 25.0, rbn, abs(rbn)],
                               dtype=torch.float32)
        bank["candidate_extra"] = extra.to(torch.float32)
        bank["field_context"] = context
        payload["metadata"]["r_boundary_ft"] = rb
        torch.save(payload, path)
        rec["r_boundary_ft"] = rb
        done += 1
        if done % 25 == 0:
            print("[%d] %.0fs" % (done, time.time() - t0), flush=True)
    manifest["augmented"] = "field_context_v1"
    manifest_path.write_text(json.dumps(manifest, indent=2),
                             encoding="utf-8")
    print("augmented %d wells in %.0fs" % (done, time.time() - t0),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
