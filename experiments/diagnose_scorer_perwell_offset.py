#!/usr/bin/env python3
"""Is the scorer's cross-well miscalibration a per-well OFFSET (datum-like,
removable by anchor-relative Delta-u reparameterization) or residual GR
difficulty?

For each validation bank: score s_j and error e_j. Compute pooled
Spearman(s, -e) three ways:
  raw       : scores as-is (the run F number, ~0.51);
  centered  : subtract each well's mean score (removes a per-well OFFSET);
  z-scored  : subtract mean AND divide by each well's score std (removes a
              per-well offset AND scale).
If centering/standardizing pulls pooled toward the per-well median (~0.66),
the cross-well gap is a per-well affine artifact that Delta-u scoring kills.

Usage:
  python -u experiments/diagnose_scorer_perwell_offset.py \
    --cache outputs/combined_bank_cache_v1 \
    --checkpoint outputs/ranker_v4_runF_scorer/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.geological_signal_encoder import (  # noqa: E402
    GeologicalSignalEncoder, GeologicalSignalEncoderConfig)
from models.global_pf_curve_data import (  # noqa: E402
    CachedGlobalCurveBankDataset, collate_global_curve_banks)
from models.global_pf_curve_ranker import (  # noqa: E402
    GlobalPFCurveRanker, GlobalCurveRankerConfig)


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() < 1e-9 or ry.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    enc = GeologicalSignalEncoder(
        GeologicalSignalEncoderConfig(**ckpt["encoder_config"]))
    model = GlobalPFCurveRanker(
        enc, GlobalCurveRankerConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    model.to(dev).eval()

    ds = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", "validation",
        shuffle_candidates=False, cache_wells=2)

    s_raw, s_ctr, s_z, e_all, per_well = [], [], [], [], []
    for i in range(len(ds)):
        b = collate_global_curve_banks([ds[i]])
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        with torch.inference_mode():
            s = model(b)["score"][0].float().cpu().numpy()
        e = b["candidate_error_ft"][0].float().cpu().numpy()
        ok = np.isfinite(e)
        s, e = s[ok], e[ok]
        mu, sd = s.mean(), s.std() + 1e-9
        s_raw.append(s); s_ctr.append(s - mu); s_z.append((s - mu) / sd)
        e_all.append(e)
        per_well.append(spearman(s, -e))
    s_raw = np.concatenate(s_raw); s_ctr = np.concatenate(s_ctr)
    s_z = np.concatenate(s_z); e_all = np.concatenate(e_all)

    print("wells:", len(ds), "| pooled curves:", len(e_all))
    print("per-well spearman median: %.3f" % np.nanmedian(per_well))
    print("== pooled spearman(score, -err) ==")
    print("  raw        : %.3f" % spearman(s_raw, -e_all))
    print("  centered   : %.3f  (per-well mean removed = datum offset)"
          % spearman(s_ctr, -e_all))
    print("  z-scored   : %.3f  (per-well mean+scale removed)"
          % spearman(s_z, -e_all))
    return 0


if __name__ == "__main__":
    sys.exit(main())
