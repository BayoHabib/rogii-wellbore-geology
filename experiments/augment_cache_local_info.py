#!/usr/bin/env python3
"""Add the leak-safe LOCAL GR informativeness map w(MD) to each cached bank.

w is computed from the bank's own horizontal GR + repeat_delta (no truth,
no candidate, no bank stats) -> self-contained, fast, and compatible with
the pure per-curve scorer. Stored as bank["local_info"] [L].

Usage:
  python -u experiments/augment_cache_local_info.py \
    --cache-dir outputs/combined_bank_cache_v1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.gr_local_informativeness import local_informativeness  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--window-ft", type=float, default=48.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    manifest_path = args.cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    t0 = time.time()
    done = 0
    stats = []
    for rec in manifest["wells"]:
        path = args.cache_dir / rec["file"]
        if not path.exists():
            continue
        payload = torch.load(path, weights_only=False)
        bank = payload["bank"]
        md = bank["md"].float().numpy()
        gr = bank["horizontal"][0].float().numpy()      # GR channel
        valid = bank["mask"].bool().numpy()
        delta = float(bank.get("repeat_delta", torch.tensor(25.0)).item())
        w = local_informativeness(md, np.where(valid, gr, np.nan), delta,
                                  window_ft=args.window_ft)
        w = np.where(valid, w, 0.0).astype(np.float32)
        bank["local_info"] = torch.from_numpy(w)
        torch.save(payload, path)
        stats.append((w[valid].mean() if valid.any() else 0.0,
                      w[valid].std() if valid.any() else 0.0))
        done += 1
        if done % 50 == 0:
            print("[%d] %.0fs" % (done, time.time() - t0), flush=True)
    manifest["augmented_local_info"] = {"window_ft": args.window_ft}
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    st = np.asarray(stats)
    print("augmented %d wells in %.0fs | w mean %.3f (well-mean std %.3f) | "
          "within-well std %.3f"
          % (done, time.time() - t0, st[:, 0].mean(), st[:, 0].std(),
             st[:, 1].mean()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
