#!/usr/bin/env python3
"""Build the training/validation cache of COMBINED kriging-centered banks
for the recalibrated ranker training (2026-07-25 strategy).

Per well (same 200 train / 50 validation wells as the v2 lineage cache):
  directions : 64 x PF(128/0) + 64 x PF(96/32), regenerated (same seed as
               the production audits);
  train bank : kriging + 21 dirs x alpha {0.15,0.30,0.45,0.60,0.80,1.00}
               (fine grid, family ablation of 2026-07-25) + repeat-shifted
               hard negatives (4 diverse candidates shifted +-1*Delta,
               ramped from the anchor;  built from CANDIDATES, not truth)
               -> mode-diverse-capped to 512 curves before supervised controls.
  val bank   : up to 512 strictly operational candidates.  Since K_bank > 64,
               top-64 retrieval and homogeneity are now ranker-dependent.
  extras     : per-well "repeat_delta" (typewell autocorrelation) stored in
               the bank for the strat-position channels.

Output format matches build_global_pf_lineage_cache.py:
  torch.save({"bank": ..., "well_id": ..., "metadata": ...}, <wid>.pt)
  + manifest.json.

Usage:
  .venv_gpu\\Scripts\\python.exe -u experiments/build_combined_bank_cache.py ^
      --npz-root data/npz/rogii/train ^
      --kriging-config outputs/kriging_gr_similarity_correction_smoke20_v2/config.json ^
      --out-dir outputs/combined_bank_cache_v1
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
for location in (ROOT, ROOT / "experiments"):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

from audit_kriging_gr_similarity_correction import AuditConfig, build_kriging_trajectory  # noqa: E402
from audit_combined_bank_kriging_ranker import generate_scored_directions  # noqa: E402
from invertible_projection.fit import estimate_repeat_delta  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    FLAT_ALIAS_CANDIDATE,
    MICRO_OFFSET_CANDIDATE,
    PF_CANDIDATE,
    TRUTH_CANDIDATE,
    build_global_curve_bank,
    curve_mode_descriptors,
    select_mode_diverse_curve_indices,
)

MICRO_OFFSETS_FT = (-5.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 5.0)
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402

TRAIN_ALPHAS = (0.20, 0.40, 0.60, 0.80, 1.00)
VAL_ALPHAS = TRAIN_ALPHAS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path,
                   default=Path("outputs/global_pf_lineage_cache_oof250_v2/manifest.json"))
    p.add_argument("--npz-root", type=Path, required=True)
    p.add_argument("--kriging-config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--directions-128", type=int, default=64)
    p.add_argument("--directions-96", type=int, default=64)
    p.add_argument("--particles", type=int, default=2048)
    p.add_argument("--train-bank-size", type=int, default=512)
    p.add_argument("--validation-bank-size", type=int, default=512)
    p.add_argument("--mode-bin-ft", type=float, default=2.0)
    p.add_argument("--pruning-quality-weight", type=float, default=0.35)
    p.add_argument("--repeat-shift-candidates", type=int, default=4)
    p.add_argument("--max-points", type=int, default=2048)
    p.add_argument("--max-wells", type=int, default=0,
                   help="0 = all; >0 limits PER SPLIT (smoke)")
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--skip-existing", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.train_bank_size <= 64 or args.validation_bank_size <= 64:
        raise ValueError(
            "train and validation banks must exceed 64 candidates so top-64 "
            "retrieval remains a learned selection problem"
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    source = json.loads(args.manifest.read_text(encoding="utf-8"))
    wells = source["wells"]
    if args.max_wells > 0:
        by_split: dict[str, list] = {}
        for w in wells:
            by_split.setdefault(w["split"], []).append(w)
        wells = sum((v[: args.max_wells] for v in by_split.values()), [])
    kcfg = json.loads(args.kriging_config.read_text(encoding="utf-8"))
    fields = AuditConfig.__dataclass_fields__
    kriging_config = AuditConfig(**{k: v for k, v in kcfg.items()
                                    if k in fields})
    records = []
    t0 = time.time()
    for wi, rec in enumerate(wells):
        wid, split = rec["well_id"], rec["split"]
        destination = args.out_dir / f"{wid}.pt"
        if args.skip_existing and destination.exists():
            payload = torch.load(destination, weights_only=False)
            records.append({"well_id": wid, "file": destination.name,
                            "split": split, **payload["metadata"]})
            continue
        npz_path = args.npz_root / f"{wid}.npz"
        try:
            with np.load(npz_path, allow_pickle=False) as archive:
                baseline = build_kriging_trajectory(archive, kriging_config)
        except Exception as exc:
            print(f"SKIP {wid}: kriging {exc!r}", flush=True)
            continue
        if baseline is None:
            print(f"SKIP {wid}: no kriging baseline", flush=True)
            continue
        case = load_pf_real_case(npz_path)
        md = np.asarray(case["md"], dtype=np.float64)
        truth = np.asarray(case["true_tvt"], dtype=np.float64)
        visible = np.asarray(case["visible"], dtype=bool)
        anchor_index = int(np.flatnonzero(visible)[-1])
        input_tvt = np.asarray(case["input_tvt"], dtype=np.float64)
        try:
            dirs_128, scores_128 = generate_scored_directions(
                case, wid, 128.0, 0.0, args.directions_128,
                args.particles, args.seed, device)
            dirs_96, scores_96 = generate_scored_directions(
                case, wid, 96.0, 32.0, args.directions_96,
                args.particles, args.seed, device)
        except Exception as exc:
            print(f"FAIL {wid}: {exc!r}", flush=True)
            continue
        directions = np.concatenate([dirs_128, dirs_96], axis=0)
        direction_scores = np.concatenate([scores_128, scores_96], axis=0)
        kriging = np.interp(
            md, baseline["md"][baseline["eval_idx"]], baseline["tvt_krig"],
            left=float(baseline["anchor_tvt"]),
            right=float(baseline["tvt_krig"][-1])).astype(np.float64)
        kriging[:anchor_index + 1] = input_tvt[:anchor_index + 1]
        delta = float(estimate_repeat_delta(
            np.asarray(case["typewell_tvt"]).tolist(),
            np.asarray(case["typewell_gr"]).tolist()))
        s_ramp = np.zeros(len(md))
        s_ramp[anchor_index:] = (md[anchor_index:] - md[anchor_index]) / max(
            md[-1] - md[anchor_index], 1.0)

        alphas = TRAIN_ALPHAS if split == "train" else VAL_ALPHAS
        finite_direction_scores = direction_scores[np.isfinite(direction_scores)]
        kriging_prior = (
            float(np.median(finite_direction_scores))
            if len(finite_direction_scores) else 0.0
        )
        candidates, kinds = [kriging.astype(np.float32)], [PF_CANDIDATE]
        prior_scores = [kriging_prior]
        for direction, direction_score in zip(directions, direction_scores):
            for alpha in alphas:
                candidates.append((kriging + alpha * (direction - kriging)
                                   ).astype(np.float32))
                kinds.append(PF_CANDIDATE)
                prior_scores.append(float(direction_score))
        if split == "train" and args.repeat_shift_candidates > 0:
            # repeat-shifted hard negatives, built from CANDIDATES (safe)
            base = np.asarray(candidates[1:], dtype=np.float64)
            sel = select_mode_diverse_curve_indices(
                base.astype(np.float32),
                np.asarray(prior_scores[1:], dtype=np.float32),
                args.repeat_shift_candidates,
                anchor_index=anchor_index,
                mode_bin_ft=args.mode_bin_ft,
                quality_weight=args.pruning_quality_weight)
            for j in sel:
                for k in (-1, 1):
                    shifted = base[j] + k * delta * s_ramp
                    candidates.append(shifted.astype(np.float32))
                    kinds.append(FLAT_ALIAS_CANDIDATE)
                    prior_scores.append(float(prior_scores[j + 1]))
        candidate_array = np.asarray(candidates, dtype=np.float32)
        kind_array = np.asarray(kinds, dtype=np.int64)
        prior_array = np.asarray(prior_scores, dtype=np.float32)
        raw_candidate_count = len(candidate_array)

        def diverse_cap(arr, kinds_in, priors_in, cap):
            if len(arr) <= cap:
                return arr, kinds_in, priors_in
            # Candidate zero is the kriging baseline and is protected.  The
            # remaining prefix is a nested operational quality/diversity order.
            selected = select_mode_diverse_curve_indices(
                arr[1:], priors_in[1:], cap - 1,
                anchor_index=anchor_index,
                mode_bin_ft=args.mode_bin_ft,
                quality_weight=args.pruning_quality_weight,
            ) + 1
            keep = np.concatenate([np.asarray([0], dtype=np.int64), selected])
            return arr[keep], kinds_in[keep], priors_in[keep]

        if split == "train":
            # Bake truth + micro-offsets so the dataloader (truth_probability /
            # micro_offset_probability) has candidates to keep. An absolute
            # scorer needs error~0 curves to anchor the top of the quality
            # scale; the dataloader only KEEPS baked truth, it never
            # synthesizes it. Reserve slots, cap the PF family, then append.
            ev = ~visible
            truth_full = input_tvt.astype(np.float64).copy()
            truth_full[ev] = truth[ev]
            extra = [truth_full] + [truth_full + o * s_ramp
                                    for o in MICRO_OFFSETS_FT]
            extra_kinds = np.asarray(
                [TRUTH_CANDIDATE] + [MICRO_OFFSET_CANDIDATE]
                * len(MICRO_OFFSETS_FT), dtype=np.int64)
            cap_pf = max(args.train_bank_size - len(extra), 2)
            candidate_array, kind_array, prior_array = diverse_cap(
                candidate_array, kind_array, prior_array, cap_pf)
            candidate_array = np.concatenate(
                [candidate_array, np.asarray(extra, dtype=np.float32)])
            kind_array = np.concatenate([kind_array, extra_kinds])
            prior_array = np.concatenate([
                prior_array,
                np.full(len(extra), np.nan, dtype=np.float32),
            ])
        else:
            # validation: no injection, honest measurement
            candidate_array, kind_array, prior_array = diverse_cap(
                candidate_array, kind_array, prior_array,
                args.validation_bank_size)
        bank = build_global_curve_bank(
            md=md, observed_gr=np.asarray(case["gr"], dtype=np.float64),
            candidate_tvt=candidate_array,
            typewell_tvt=case["typewell_tvt"],
            typewell_gr=case["typewell_gr"],
            true_tvt=truth,
            candidate_prior_score=prior_array,
            candidate_kind=kind_array,
            max_points=args.max_points)
        bank["repeat_delta"] = torch.tensor(delta, dtype=torch.float32)
        error = bank["candidate_error_ft"]
        descriptors = curve_mode_descriptors(
            candidate_array, anchor_index=anchor_index, samples=16
        )
        mode_count = len(np.unique(
            np.rint(descriptors[:, ::2] / max(args.mode_bin_ft, 1.0e-3)).astype(np.int32),
            axis=0,
        ))
        metadata = {
            "full_bank_oracle_rmse_ft": float(error.min()),
            "kriging_rmse_ft": float(error[0]),
            "candidates": int(candidate_array.shape[0]),
            "raw_candidates": int(raw_candidate_count),
            "trajectory_modes": int(mode_count),
            "repeat_delta_ft": delta,
            "truth_injected": bool(split == "train"),
            "prediction_length_ft": float(md[-1] - md[0]),
        }
        torch.save({"bank": bank, "well_id": wid, "metadata": metadata},
                   destination)
        records.append({"well_id": wid, "file": destination.name,
                        "split": split, **metadata})
        print("[%d/%d] %s %s | %d cand | oracle %.2f | krig %.2f | %.0fs"
              % (wi + 1, len(wells), wid, split, metadata["candidates"],
                 metadata["full_bank_oracle_rmse_ft"],
                 metadata["kriging_rmse_ft"], time.time() - t0), flush=True)
        manifest = {
            "format": "combined_kriging_centered_bank_v2_mode_diverse",
            "source_manifest": str(args.manifest),
            "train_alphas": list(TRAIN_ALPHAS),
            "val_alphas": list(VAL_ALPHAS),
            "directions": [args.directions_128, args.directions_96],
            "train_bank_size": args.train_bank_size,
            "validation_bank_size": args.validation_bank_size,
            "mode_bin_ft": args.mode_bin_ft,
            "pruning_quality_weight": args.pruning_quality_weight,
            "particles": args.particles,
            "seed": args.seed,
            "wells": records,
        }
        (args.out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
    print("done: %d wells in %.0fs" % (len(records), time.time() - t0),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
