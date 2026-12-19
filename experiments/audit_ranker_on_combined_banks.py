#!/usr/bin/env python3
"""Per-candidate audit of the v3 ranker on the combined kriging-centered
banks (the new generation family it was never trained on).

Regenerates the exact banks of audit_combined_bank_kriging_ranker.py
(same seed -> same directions) and dumps, for every candidate of every
well: TVT error, neural score, neural rank, angle energy, membership of
the top-16 shortlist, v3 selection flag, candidate kind (kriging /
dir128 / dir96) and alpha, plus a windowed-NCC GR-matching score of the
projected candidate against the observed GR.

Questions answered downstream:
  1. Is the oracle inside the neural top-16 shortlist? (conditional recall)
  2. Does the angle tie-break help or hurt on this bank family?
  3. Is the structural GR ambiguity present here too (chosen candidate
     matching GR better than the oracle)?

Usage:
  .venv_gpu\\Scripts\\python.exe -u experiments/audit_ranker_on_combined_banks.py ^
      --checkpoint outputs/global_pf_curve_ranker_oof250_v3/best.pt ^
      --npz-root data/npz/rogii/train ^
      --kriging-config outputs/kriging_gr_similarity_correction_smoke20_v2/config.json ^
      --out-dir outputs/ranker_audit_combined_oof50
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
for location in (ROOT, ROOT / "experiments"):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

from audit_kriging_gr_similarity_correction import AuditConfig, build_kriging_trajectory  # noqa: E402
from audit_combined_bank_kriging_ranker import generate_directions  # noqa: E402
from experiments.visualize_global_pf_curve_ranker import _load_model, _move  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    build_global_curve_bank,
    collate_global_curve_banks,
)
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path,
                   default=Path("outputs/global_pf_lineage_cache_oof250_v2/manifest.json"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--npz-root", type=Path, required=True)
    p.add_argument("--kriging-config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--directions-128", type=int, default=11)
    p.add_argument("--directions-96", type=int, default=10)
    p.add_argument("--alphas", type=float, nargs="+", default=(0.25, 0.50, 0.75))
    p.add_argument("--particles", type=int, default=2048)
    p.add_argument("--max-wells", type=int, default=0)
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--ncc-win", type=int, default=64)
    return p.parse_args()


def windowed_ncc(observed: np.ndarray, projected: np.ndarray,
                 valid: np.ndarray, win: int) -> float:
    """Mean windowed NCC restricted to mostly-valid windows."""
    n = (len(observed) // win) * win
    if n < win:
        return float("nan")
    o = observed[:n].reshape(-1, win)
    h = projected[:n].reshape(-1, win)
    v = valid[:n].reshape(-1, win).mean(axis=1) > 0.5
    if not v.any():
        return float("nan")
    oc = o - o.mean(axis=1, keepdims=True)
    hc = h - h.mean(axis=1, keepdims=True)
    denom = np.linalg.norm(oc, axis=1) * np.linalg.norm(hc, axis=1)
    corr = (oc * hc).sum(axis=1) / np.clip(denom, 1e-6, None)
    return float(corr[v].mean())


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, checkpoint = _load_model(args.checkpoint, device)
    shortlist = int(getattr(model.config, "angle_tiebreak_shortlist", 0))
    print("checkpoint epoch=%s | angle shortlist=%d"
          % (checkpoint.get("epoch"), shortlist), flush=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    val = [w for w in manifest["wells"] if w["split"] == "validation"]
    if args.max_wells > 0:
        val = val[: args.max_wells]
    kcfg = json.loads(args.kriging_config.read_text(encoding="utf-8"))
    fields = AuditConfig.__dataclass_fields__
    kriging_config = AuditConfig(**{k: v for k, v in kcfg.items() if k in fields})

    rows = []
    t0 = time.time()
    for index, rec in enumerate(val):
        wid = rec["well_id"]
        npz_path = args.npz_root / f"{wid}.npz"
        try:
            with np.load(npz_path, allow_pickle=False) as archive:
                baseline = build_kriging_trajectory(archive, kriging_config)
        except Exception as exc:
            print(f"SKIP {wid}: kriging {exc!r}", flush=True)
            continue
        if baseline is None:
            continue
        case = load_pf_real_case(npz_path)
        md = np.asarray(case["md"], dtype=np.float64)
        truth = np.asarray(case["true_tvt"], dtype=np.float64)
        visible = np.asarray(case["visible"], dtype=bool)
        anchor_index = int(np.flatnonzero(visible)[-1])
        try:
            dirs_128 = generate_directions(case, wid, 128.0, 0.0,
                                           args.directions_128,
                                           args.particles, args.seed, device)
            dirs_96 = generate_directions(case, wid, 96.0, 32.0,
                                          args.directions_96,
                                          args.particles, args.seed, device)
        except Exception as exc:
            print(f"FAIL {wid}: {exc!r}", flush=True)
            continue
        directions = np.concatenate([dirs_128, dirs_96], axis=0)
        kriging = np.interp(
            md, baseline["md"][baseline["eval_idx"]], baseline["tvt_krig"],
            left=float(baseline["anchor_tvt"]),
            right=float(baseline["tvt_krig"][-1])).astype(np.float32)
        kriging[:anchor_index + 1] = np.asarray(
            case["input_tvt"], dtype=np.float32)[:anchor_index + 1]
        candidates, kinds, alphas = [kriging], ["kriging"], [0.0]
        for d_i, direction in enumerate(directions):
            kind = "dir128" if d_i < args.directions_128 else "dir96"
            for alpha in args.alphas:
                candidates.append(
                    kriging + np.float32(alpha) * (direction - kriging))
                kinds.append(kind)
                alphas.append(float(alpha))
        candidate_array = np.asarray(candidates[:64], dtype=np.float32)
        kinds, alphas = kinds[:64], alphas[:64]
        bank = build_global_curve_bank(
            md=md, observed_gr=np.asarray(case["gr"], dtype=np.float64),
            candidate_tvt=candidate_array,
            typewell_tvt=case["typewell_tvt"],
            typewell_gr=case["typewell_gr"],
            true_tvt=truth, max_points=2048)
        batch = _move(collate_global_curve_banks([bank]), device)
        with torch.inference_mode():
            output = model(batch)
        score = output["score"][0].float().cpu().numpy()
        sel_score = output["selection_score"][0].float().cpu().numpy()
        angle = output["angle_energy"][0].float().cpu().numpy()
        error = bank["candidate_error_ft"].float().numpy()
        k = len(error)
        neural_rank = np.empty(k, dtype=int)
        neural_rank[np.argsort(-score)] = np.arange(k)
        selected = int(sel_score.argmax())
        raw_selected = int(score.argmax())
        # GR matching NCC on the eval zone (case grid)
        ev = ~visible
        obs = np.asarray(case["gr"], dtype=np.float64)[ev]
        obs_ok = np.isfinite(obs)
        tw_tvt = np.asarray(case["typewell_tvt"], dtype=np.float64)
        tw_gr = np.asarray(case["typewell_gr"], dtype=np.float64)
        tw_ok = np.isfinite(tw_tvt) & np.isfinite(tw_gr)
        order = np.argsort(tw_tvt[tw_ok])
        tw_tvt_s = tw_tvt[tw_ok][order]
        tw_gr_s = tw_gr[tw_ok][order]
        oracle = int(error.argmin())
        ncc_cache = {}
        for j in set([selected, raw_selected, oracle, 0]):
            proj = np.interp(candidate_array[j][ev], tw_tvt_s, tw_gr_s)
            inside = ((candidate_array[j][ev] >= tw_tvt_s[0])
                      & (candidate_array[j][ev] <= tw_tvt_s[-1]) & obs_ok)
            ncc_cache[j] = windowed_ncc(np.nan_to_num(obs), proj,
                                        inside, args.ncc_win)
        for j in range(k):
            rows.append({
                "well_id": wid, "cand": j, "kind": kinds[j],
                "alpha": alphas[j], "error_ft": float(error[j]),
                "score": float(score[j]), "neural_rank": int(neural_rank[j]),
                "angle_energy": float(angle[j]),
                "in_top16": int(neural_rank[j] < 16),
                "is_v3_selected": int(j == selected),
                "is_raw_selected": int(j == raw_selected),
                "is_oracle": int(j == oracle),
                "ncc_eval": float(ncc_cache.get(j, float("nan"))),
            })
        print("[%d/%d] %s | oracle rank %d (err %.2f) | raw pick err %.2f | "
              "v3 pick err %.2f" % (index + 1, len(val), wid,
                                    int(neural_rank[oracle]),
                                    float(error[oracle]),
                                    float(error[raw_selected]),
                                    float(error[selected])), flush=True)
        pd.DataFrame(rows).to_csv(args.out_dir / "per_candidate.csv",
                                  index=False)
    print("saved %s (%d rows) in %.0fs"
          % (args.out_dir / "per_candidate.csv", len(rows), time.time() - t0),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
