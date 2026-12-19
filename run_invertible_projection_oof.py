# -*- coding: ascii -*-
"""Per-well OOF evaluation of the invertible stratigraphic projection.

Fits the typewell->GR projection warp per well (inference-safe: GR +
TVT_input anchor only), scores against TVT truth on train wells, and
compares to the deployed baseline `final` from _final_pipeline_cache.csv.

Usage (Windows, project venv):
  .venv_gpu\\Scripts\\python.exe -u run_invertible_projection_oof.py ^
      --smoke-wells 8 --warp velocity
  .venv_gpu\\Scripts\\python.exe -u run_invertible_projection_oof.py ^
      --warp both --out-csv invertible_projection_oof.csv

Notes:
  - ASCII-only prints (cp1252 console).
  - No leakage: the target well's TVT truth is used for scoring only.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import sys
import time

import pandas as pd
import torch

from invertible_projection import FitConfig, fit_well

DATA_DIR = os.path.join("data", "raw", "rogii-wellbore-geology-prediction", "train")
CACHE_CSV = "_final_pipeline_cache.csv"


def list_wells(data_dir: str) -> list[str]:
    files = sorted(glob.glob(os.path.join(data_dir, "*__horizontal_well.csv")))
    return [os.path.basename(f).split("__")[0] for f in files]


def load_well(data_dir: str, wid: str):
    hw = pd.read_csv(os.path.join(data_dir, wid + "__horizontal_well.csv"))
    tw = pd.read_csv(os.path.join(data_dir, wid + "__typewell.csv"))
    return hw, tw


def rmse(a, b) -> float:
    d = [(x - y) for x, y in zip(a, b)]
    return math.sqrt(sum(x * x for x in d) / max(len(d), 1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--cache-csv", default=CACHE_CSV)
    ap.add_argument("--smoke-wells", type=int, default=0,
                    help="if >0, evaluate only the first N wells")
    ap.add_argument("--warp", choices=["velocity", "spline", "both"],
                    default="velocity")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--n-knots", type=int, default=24)
    ap.add_argument("--k-starts", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-csv", default="invertible_projection_oof.csv")
    ap.add_argument("-v", "--verbose", action="count", default=0,
                    help="-v: per-start summary, -vv: per-iteration losses")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--stride", type=int, default=4,
                    help="MD subsampling stride for the fit (speed)")
    ap.add_argument("--gr-loss", choices=["ncc", "huber"], default="ncc")
    args = ap.parse_args()

    wells = list_wells(args.data_dir)
    if not wells:
        print("ERROR: no wells found under " + args.data_dir)
        return 2
    if args.smoke_wells > 0:
        wells = wells[: args.smoke_wells]
    print("wells to evaluate: %d | device=%s" % (len(wells), args.device))

    baseline = None
    if os.path.exists(args.cache_csv):
        baseline = pd.read_csv(args.cache_csv)
        print("baseline cache loaded: %d rows" % len(baseline))
    else:
        print("WARNING: baseline cache %s not found, skipping comparison"
              % args.cache_csv)

    kinds = ["velocity", "spline"] if args.warp == "both" else [args.warp]
    rows = []
    t_start = time.time()
    for wi, wid in enumerate(wells):
        try:
            hw, tw = load_well(args.data_dir, wid)
        except Exception as e:
            print("SKIP %s: load error %s" % (wid, e))
            continue
        need = {"MD", "GR", "TVT_input"}
        if not need.issubset(hw.columns):
            print("SKIP %s: missing columns" % wid)
            continue
        has_truth = "TVT" in hw.columns
        row = {"well": wid}
        for kind in kinds:
            cfg = FitConfig(warp_kind=kind, iters=args.iters,
                            n_knots=args.n_knots, k_starts=args.k_starts,
                            device=args.device, verbose=args.verbose,
                            log_every=args.log_every,
                            md_stride=args.stride, gr_loss=args.gr_loss)
            try:
                res = fit_well(cfg,
                               hw["MD"].tolist(), hw["GR"].tolist(),
                               hw["TVT_input"].tolist(),
                               tw["TVT"].tolist(), tw["GR"].tolist(),
                               well_id=wid)
            except Exception as e:
                import traceback
                print("FAIL %s [%s]: %r" % (wid, kind, e))
                traceback.print_exc(limit=2)
                res = None
            if res is None:
                continue
            pred = res["tvt_pred_eval"].cpu().tolist()
            row[kind + "_best_k"] = res["best_k"]
            row[kind + "_delta"] = round(res["delta"], 2)
            row[kind + "_obj"] = round(res["best_obj"], 5)
            if has_truth:
                truth = hw.loc[hw["TVT_input"].isna(), "TVT"].tolist()
                pairs = [(p, t) for p, t in zip(pred, truth)
                         if t == t]  # keep finite truth only (test wells: none)
                if pairs:
                    row[kind + "_rmse"] = round(
                        rmse([p for p, _ in pairs], [t for _, t in pairs]), 4)
                    row["n_eval"] = len(pairs)
                    if args.verbose:
                        print("  well %s [%s] RMSE=%.3f (best_k=%+d, obj=%.4f)"
                              % (wid, kind, row[kind + "_rmse"],
                                 res["best_k"], res["best_obj"]))
        # baseline comparison on the same rows
        if baseline is not None and has_truth:
            bw = baseline[baseline["well"] == wid]
            if len(bw):
                ev = hw["TVT_input"].isna()
                md_eval = set(round(v, 3) for v in hw.loc[ev, "MD"].tolist())
                bw2 = bw[bw["MD"].round(3).isin(md_eval)]
                if len(bw2):
                    row["final_rmse"] = round(
                        rmse(bw2["final"].tolist(), bw2["y"].tolist()), 4)
        rows.append(row)
        if (wi + 1) % 10 == 0 or wi == len(wells) - 1:
            el = time.time() - t_start
            print("[%d/%d] %.1fs elapsed" % (wi + 1, len(wells), el))

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print("saved: %s (%d wells)" % (args.out_csv, len(df)))

    # summary
    for kind in kinds:
        col = kind + "_rmse"
        if col in df.columns and df[col].notna().any():
            sub = df[df[col].notna()]
            print("== %s ==" % kind)
            print("  per-well RMSE mean=%.3f median=%.3f p90=%.3f (n=%d)"
                  % (sub[col].mean(), sub[col].median(),
                     sub[col].quantile(0.9), len(sub)))
            if "final_rmse" in sub.columns and sub["final_rmse"].notna().any():
                both = sub[sub["final_rmse"].notna()]
                wins = int((both[col] < both["final_rmse"]).sum())
                print("  vs deployed final: mean=%.3f | wins=%d/%d"
                      % (both["final_rmse"].mean(), wins, len(both)))
            ks = kind + "_best_k"
            if ks in sub.columns:
                print("  multi-start picked k!=0 on %d/%d wells"
                      % (int((sub[ks] != 0).sum()), len(sub)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
