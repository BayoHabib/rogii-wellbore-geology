#!/usr/bin/env python3
"""Calibration + selection quality of the trained pure curve scorer.

Loads a scorer checkpoint, runs the (injection-free) validation banks, and
answers the operational question: does a HIGH score reliably mean a curve
CLOSE to the truth, consistently across wells?

Reports:
  - pooled Spearman(score, -error) and per-well median;
  - reliability table: sigmoid(score) decile -> mean actual error (ft) and
    mean target exp(-e/tau) (should decrease monotonically);
  - high-score precision: among the top-decile scored curves, fraction with
    error <= 2/5 ft;
  - selection: top-1 error per well -> pooled RMSE, top1-within-2ft-of-oracle.

Usage:
  python -u experiments/eval_scorer_calibration.py \
    --cache outputs/combined_bank_cache_v1 \
    --checkpoint outputs/ranker_v4_runF_scorer/best.pt --tau-ft 8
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
    ap.add_argument("--tau-ft", type=float, default=8.0)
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
    print("loaded epoch", ckpt["epoch"], "| absolute_scoring",
          ckpt["model_config"].get("absolute_scoring"))

    ds = CachedGlobalCurveBankDataset(
        args.cache / "manifest.json", "validation",
        shuffle_candidates=False, cache_wells=2)
    pooled_q, pooled_e = [], []
    per_well_sp, top1_err, oracle_err, within2 = [], [], [], []
    for i in range(len(ds)):
        b = collate_global_curve_banks([ds[i]])
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        with torch.inference_mode():
            out = model(b)
        s = out["score"][0].float().cpu().numpy()
        e = b["candidate_error_ft"][0].float().cpu().numpy()
        ok = np.isfinite(e)
        s, e = s[ok], e[ok]
        q = 1.0 / (1.0 + np.exp(-s))
        pooled_q.append(q); pooled_e.append(e)
        per_well_sp.append(spearman(s, -e))
        j = int(s.argmax())
        top1_err.append(float(e[j])); oracle_err.append(float(e.min()))
        within2.append(int(e[j] <= e.min() + 2.0))
    q = np.concatenate(pooled_q); e = np.concatenate(pooled_e)
    top1_err = np.array(top1_err); oracle_err = np.array(oracle_err)

    print("\n== rank agreement ==")
    print("  pooled spearman(score,-err): %.3f" % spearman(q, -e))
    print("  per-well spearman: median %.3f  p25 %.3f  p75 %.3f"
          % (np.nanmedian(per_well_sp),
             np.nanpercentile(per_well_sp, 25),
             np.nanpercentile(per_well_sp, 75)))

    print("\n== calibration (sigmoid(score) decile -> actual error) ==")
    print("  q_bin   n   mean_q  target_exp  mean_err_ft  med_err_ft")
    order = np.argsort(q)
    for d in range(10):
        lo = int(d * len(q) / 10); hi = int((d + 1) * len(q) / 10)
        idx = order[lo:hi]
        tgt = np.exp(-e[idx] / args.tau_ft)
        print("  d%d   %5d   %.3f    %.3f      %6.2f      %6.2f"
              % (d, len(idx), q[idx].mean(), tgt.mean(),
                 e[idx].mean(), np.median(e[idx])))

    print("\n== high-score precision (top decile by score) ==")
    hi_idx = order[int(0.9 * len(q)):]
    print("  n=%d  err<=2ft: %.2f  err<=5ft: %.2f  mean_err %.2f"
          % (len(hi_idx), (e[hi_idx] <= 2).mean(),
             (e[hi_idx] <= 5).mean(), e[hi_idx].mean()))

    print("\n== selection (scorer argmax on 50 OOF banks) ==")
    print("  pooled top1 RMSE: %.2f ft   (oracle %.2f)"
          % (np.sqrt(np.mean(top1_err ** 2)), np.sqrt(np.mean(oracle_err ** 2))))
    print("  top1 within 2ft of oracle: %.2f (%d/%d)"
          % (np.mean(within2), int(np.sum(within2)), len(within2)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
