#!/usr/bin/env python3
"""Audit the QUALITY OF GENERATED CURVES of the segment PF bank generator.

Runs the candidate generator config (default L=96 ft, O=32 ft, retained by
the overlap/length ablation of docs/global_pf_curve_ranker.md) on the same
50 grouped-typewell OOF validation wells as the v2 lineage cache, and
measures bank quality per well:

  all_oracle    : best RMSE over all reconstructed lineages
  bank64_oracle : best RMSE within the 64-curve diverse bank (deployed size)
  bank128_oracle: idem with 128 curves (capacity headroom)
  recall64_5ft / recall64_2ft : does the 64-bank contain a curve <=5/2 ft
  pf_map_rmse   : MAP path error (generator's own pick)
  anchor_rmse   : anchor-hold baseline
  ref128_oracle : cached 128/0 full-bank oracle from the v2 manifest

Truth is used for MEASUREMENT only, never inside the generator.

Usage:
  .venv_gpu\\Scripts\\python.exe -u experiments/audit_pf_bank_generation_quality.py \
      --max-wells 0 --out-dir outputs/pf_bank_quality_9632_oof50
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

from models.global_pf_curve_data import select_diverse_curve_indices  # noqa: E402
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    run_segment_typewell_particle_filter,
)
from models.typewell_path_mcmc import reconstruct_pf_lineages  # noqa: E402

MANIFEST = ROOT / "outputs/global_pf_lineage_cache_oof250_v2/manifest.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    p.add_argument("--manifest", type=Path, default=MANIFEST)
    p.add_argument("--out-dir", type=Path,
                   default=Path("outputs/pf_bank_quality_9632_oof50"))
    p.add_argument("--particles", type=int, default=2048)
    p.add_argument("--segment-ft", type=float, default=96.0)
    p.add_argument("--overlap-ft", type=float, default=32.0)
    p.add_argument("--max-wells", type=int, default=0,
                   help="0 = all validation wells from the manifest")
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def rmse_rows(paths: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(paths - truth[None]), axis=1))


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    val = [w for w in manifest["wells"] if w["split"] == "validation"]
    if args.max_wells > 0:
        val = val[: args.max_wells]
    device = torch.device(args.device)
    print("validation wells: %d | generator L=%.0f O=%.0f particles=%d"
          % (len(val), args.segment_ft, args.overlap_ft, args.particles),
          flush=True)

    rows = []
    t_all = time.time()
    for wi, rec in enumerate(val):
        wid = rec["well_id"]
        npz = args.npz_root / (wid + ".npz")
        try:
            case = load_pf_real_case(npz)
        except Exception as e:
            print("SKIP %s: %r" % (wid, e), flush=True)
            continue
        visible = np.asarray(case["visible"], dtype=bool)
        anchor_index = int(np.flatnonzero(visible)[-1])
        anchor_tvt = float(np.asarray(case["input_tvt"])[anchor_index])
        truth = np.asarray(case["true_tvt"], dtype=np.float32)[anchor_index:]
        cfg = SegmentParticleFilterConfig(
            n_particles=args.particles,
            segment_length_ft=float(args.segment_ft),
            segment_overlap_ft=float(args.overlap_ft),
            include_anchor_candidate=True,
            store_segment_particles=True,
        )
        generator = torch.Generator(device=device).manual_seed(
            args.seed + int(wid[:8], 16))
        t0 = time.perf_counter()
        try:
            result = run_segment_typewell_particle_filter(
                case["md"], case["z"], case["gr"],
                case["typewell_tvt"], case["typewell_gr"],
                case["input_tvt"], visible,
                cfg=cfg, device=device, generator=generator,
            )
        except Exception as e:
            print("FAIL %s: %r" % (wid, e), flush=True)
            continue
        paths, cum_score = reconstruct_pf_lineages(result, anchor_tvt)
        path_array = paths.numpy().astype(np.float32)
        score_array = cum_score.numpy().astype(np.float32)
        errors = rmse_rows(path_array, truth)
        sel64 = select_diverse_curve_indices(path_array, score_array, 64)
        sel128 = select_diverse_curve_indices(path_array, score_array, 128)
        map_path = result.tvt_map.numpy()[anchor_index:]
        row = {
            "well_id": wid,
            "n_lineages": int(len(errors)),
            "n_points": int(len(truth)),
            "all_oracle": float(errors.min()),
            "bank64_oracle": float(errors[sel64].min()),
            "bank128_oracle": float(errors[sel128].min()),
            "recall64_5ft": int(errors[sel64].min() <= 5.0),
            "recall64_2ft": int(errors[sel64].min() <= 2.0),
            "pf_map_rmse": float(np.sqrt(np.mean((map_path - truth) ** 2))),
            "anchor_rmse": float(np.sqrt(np.mean((anchor_tvt - truth) ** 2))),
            "ref128_0_oracle": float(rec.get("full_bank_oracle_rmse_ft",
                                             float("nan"))),
            "ref_pf_selected": float(rec.get("pf_selected_rmse_ft",
                                             float("nan"))),
            "elapsed_sec": float(time.perf_counter() - t0),
        }
        rows.append(row)
        print("[%d/%d] %s | bank64 %.2f (ref128/0 %.2f) all %.2f "
              "map %.2f anchor %.2f | %.0fs"
              % (wi + 1, len(val), wid, row["bank64_oracle"],
                 row["ref128_0_oracle"], row["all_oracle"],
                 row["pf_map_rmse"], row["anchor_rmse"],
                 row["elapsed_sec"]), flush=True)
        # incremental save
        import pandas as pd
        pd.DataFrame(rows).to_csv(args.out_dir / "bank_quality.csv",
                                  index=False)

    import pandas as pd
    df = pd.DataFrame(rows)
    if not len(df):
        print("no wells audited")
        return 1

    def pooled(col):
        w = df["n_points"]
        return float(np.sqrt(np.sum(df[col] ** 2 * w) / np.sum(w)))

    summary = {
        "generator": "L=%.0f O=%.0f" % (args.segment_ft, args.overlap_ft),
        "n_wells": int(len(df)),
        "pooled": {c: round(pooled(c), 3)
                   for c in ("all_oracle", "bank64_oracle", "bank128_oracle",
                             "pf_map_rmse", "anchor_rmse", "ref128_0_oracle")},
        "median_bank64_oracle": round(float(df.bank64_oracle.median()), 3),
        "recall64_5ft": int(df.recall64_5ft.sum()),
        "recall64_2ft": int(df.recall64_2ft.sum()),
        "wells_improved_vs_ref": int((df.bank64_oracle
                                      < df.ref128_0_oracle - 0.5).sum()),
        "wells_degraded_vs_ref": int((df.bank64_oracle
                                      > df.ref128_0_oracle + 0.5).sum()),
        "total_elapsed_sec": round(time.time() - t_all, 1),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
