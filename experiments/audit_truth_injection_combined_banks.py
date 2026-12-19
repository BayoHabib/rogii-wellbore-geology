#!/usr/bin/env python3
"""Calibrate the reranker's LIMITS: inject the true trajectory, its
micro-perturbations and REALISTIC aliases into the combined bank, and
measure exactly what the model confuses.

Injected on top of the 64 combined candidates (kriging-centered, both PF
generators, same seed as production audits):
  truth family : truth + offsets {+-0.5, +-1, +-2, +-5 ft}          (9)
  repeat alias : truth +- k*Delta, k in {1,2}, Delta from detrended
                 typewell GR autocorrelation (the geological confuser) (4)
  flat alias   : contraction of the best PF direction toward the anchor
                 level, lambda in {0.08, 0.28}, + smooth <0.45 ft sine
                 (training recipe of the v2 dynamic bank)              (2)

Measured per well (50 OOF):
  - rank of truth, rank of best truth-family member;
  - kind of the argmax (truth_family / repeat_alias / flat_alias /
    pf_candidate / kriging);
  - score margin truth vs best repeat alias (repeat discrimination);
  - Spearman(score, -|offset|) within the truth family (fine gradation).

Truth is used ONLY to build diagnostic candidates; this is a feasibility/
confusion audit, not an operational bank.

Usage:
  .venv_gpu\\Scripts\\python.exe -u experiments/audit_truth_injection_combined_banks.py ^
      --checkpoint outputs/global_pf_curve_ranker_oof250_v3/best.pt ^
      --npz-root data/npz/rogii/train ^
      --kriging-config outputs/kriging_gr_similarity_correction_smoke20_v2/config.json ^
      --out-dir outputs/truth_injection_combined_oof50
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
from invertible_projection.fit import estimate_repeat_delta  # noqa: E402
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
    return p.parse_args()


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    if rx.std() < 1e-9 or ry.std() < 1e-9:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, checkpoint = _load_model(args.checkpoint, device)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    val = [w for w in manifest["wells"] if w["split"] == "validation"]
    if args.max_wells > 0:
        val = val[: args.max_wells]
    kcfg = json.loads(args.kriging_config.read_text(encoding="utf-8"))
    fields = AuditConfig.__dataclass_fields__
    kriging_config = AuditConfig(**{k: v for k, v in kcfg.items()
                                    if k in fields})
    micro = (0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 5.0, -5.0)
    rows, well_rows = [], []
    t0 = time.time()
    for wi, rec in enumerate(val):
        wid = rec["well_id"]
        npz_path = args.npz_root / f"{wid}.npz"
        try:
            with np.load(npz_path, allow_pickle=False) as archive:
                baseline = build_kriging_trajectory(archive, kriging_config)
        except Exception as exc:
            print(f"SKIP {wid}: {exc!r}", flush=True)
            continue
        if baseline is None:
            continue
        case = load_pf_real_case(npz_path)
        md = np.asarray(case["md"], dtype=np.float64)
        truth = np.asarray(case["true_tvt"], dtype=np.float64)
        visible = np.asarray(case["visible"], dtype=bool)
        anchor_index = int(np.flatnonzero(visible)[-1])
        input_tvt = np.asarray(case["input_tvt"], dtype=np.float64)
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
            right=float(baseline["tvt_krig"][-1])).astype(np.float64)
        kriging[:anchor_index + 1] = input_tvt[:anchor_index + 1]
        ev = ~visible
        n = len(md)
        s_ramp = np.zeros(n)
        s_ramp[anchor_index:] = (md[anchor_index:] - md[anchor_index]) / max(
            md[-1] - md[anchor_index], 1.0)

        def with_visible(curve_eval_only: np.ndarray) -> np.ndarray:
            out = input_tvt.copy()
            out[ev] = curve_eval_only
            return out

        candidates, kinds = [kriging.astype(np.float32)], ["kriging"]
        for direction in directions:
            for alpha in args.alphas:
                candidates.append((kriging + alpha * (direction - kriging)
                                   ).astype(np.float32))
                kinds.append("pf_candidate")
        candidates, kinds = candidates[:64], kinds[:64]

        # truth family (offsets ramped in from the anchor to keep continuity)
        truth_full = with_visible(truth[ev])
        candidates.append(truth_full.astype(np.float32)); kinds.append("truth")
        for off in micro:
            candidates.append((truth_full + off * s_ramp).astype(np.float32))
            kinds.append("micro")
        # repeat aliases
        delta = estimate_repeat_delta(
            np.asarray(case["typewell_tvt"]).tolist(),
            np.asarray(case["typewell_gr"]).tolist())
        for k in (-2, -1, 1, 2):
            candidates.append((truth_full + k * delta * s_ramp
                               ).astype(np.float32))
            kinds.append("repeat_alias")
        # flat aliases: contraction of the first PF direction toward anchor
        rng = np.random.default_rng(args.seed + wi)
        tau0 = float(input_tvt[anchor_index])
        base_dir = directions[0].astype(np.float64)
        for lam in (0.08, 0.28):
            phase = float(rng.uniform(0, 2 * np.pi))
            freq = float(rng.uniform(1.0, 3.0))
            osc = 0.4 * (np.sin(2 * np.pi * freq * s_ramp + phase)
                         - np.sin(phase)) * s_ramp
            flat = tau0 + lam * (base_dir - tau0) + osc
            flat[:anchor_index + 1] = input_tvt[:anchor_index + 1]
            candidates.append(flat.astype(np.float32))
            kinds.append("flat_alias")

        candidate_array = np.asarray(candidates, dtype=np.float32)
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
        error = bank["candidate_error_ft"].float().numpy()
        kinds = np.asarray(kinds)
        rank = np.empty(len(score), dtype=int)
        rank[np.argsort(-score)] = np.arange(len(score))
        i_truth = int(np.flatnonzero(kinds == "truth")[0])
        fam = np.isin(kinds, ("truth", "micro"))
        rep = kinds == "repeat_alias"
        argmax = int(score.argmax())
        margin_repeat = float(score[i_truth] - score[rep].max())
        off_abs = np.array([0.0] + [abs(o) for o in micro])
        rho = spearman(score[fam], -off_abs)
        well_rows.append({
            "well_id": wid,
            "truth_rank": int(rank[i_truth]),
            "best_family_rank": int(rank[fam].min()),
            "argmax_kind": str(kinds[argmax]),
            "argmax_error": float(error[argmax]),
            "truth_top1": int(rank[i_truth] == 0),
            "family_top1": int(rank[fam].min() == 0),
            "repeat_margin": margin_repeat,
            "repeat_beats_truth": int(margin_repeat < 0),
            "gradation_spearman": rho,
            "delta_ft": float(delta),
        })
        for j in range(len(score)):
            rows.append({"well_id": wid, "kind": str(kinds[j]),
                         "score": float(score[j]), "rank": int(rank[j]),
                         "error_ft": float(error[j])})
        print("[%d/%d] %s | truth rank %d | argmax=%s (err %.2f) | "
              "repeat margin %+.3f"
              % (wi + 1, len(val), wid, rank[i_truth], kinds[argmax],
                 float(error[argmax]), margin_repeat), flush=True)
        pd.DataFrame(well_rows).to_csv(args.out_dir / "per_well.csv",
                                       index=False)
        pd.DataFrame(rows).to_csv(args.out_dir / "per_candidate.csv",
                                  index=False)
    dfw = pd.DataFrame(well_rows)
    summary = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "wells": len(dfw),
        "truth_top1": int(dfw.truth_top1.sum()),
        "family_top1": int(dfw.family_top1.sum()),
        "truth_rank_median": float(dfw.truth_rank.median()),
        "argmax_kind_counts": dfw.argmax_kind.value_counts().to_dict(),
        "repeat_beats_truth_wells": int(dfw.repeat_beats_truth.sum()),
        "repeat_margin_median": round(float(dfw.repeat_margin.median()), 4),
        "gradation_spearman_median": round(
            float(dfw.gradation_spearman.median()), 3),
        "argmax_error_pooled": round(
            float(np.sqrt(np.mean(dfw.argmax_error ** 2))), 3),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
