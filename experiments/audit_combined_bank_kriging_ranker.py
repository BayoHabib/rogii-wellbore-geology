#!/usr/bin/env python3
"""Fix the PF bank generation: kriging center + directions from BOTH
segment-PF generators (128/0 and 96/32), regenerated fresh per well.

Addresses the two measured limits of the current PF
(docs/global_pf_curve_ranker.md, audit of 2026-07-25):
  1. generation: single-generator banks miss complementary wells
     (union oracle 8.07 vs 9.12/9.89 individually);
  2. scoring: the PF score cannot select, so the bank is centered on the
     kriging prior and the v3 ranker does the selection, as in
     audit_kriging_centered_pf_ranker.py (reference: v3 12.21, oracle 6.85).

The v2 lineage-cache payloads were purged (manifest only), so both
generators are re-run here (2048 particles each, ~20 s/well total).
Per well: candidates = [kriging] + 21 diverse directions (11 from 128/0 +
10 from 96/32) x alphas (0.25, 0.50, 0.75) = 64 curves, same bank size as
the reference. An extended alpha=1.0 variant is measured for ORACLE only.
Truth is never used to build candidates.

Usage:
  .venv_gpu\\Scripts\\python.exe -u experiments/audit_combined_bank_kriging_ranker.py ^
      --manifest outputs/global_pf_lineage_cache_oof250_v2/manifest.json ^
      --checkpoint outputs/global_pf_curve_ranker_oof250_v3/best.pt ^
      --npz-root data/npz/rogii/train ^
      --kriging-config outputs/kriging_gr_similarity_correction_smoke20_v2/config.json ^
      --out-dir outputs/combined_bank_kriging_ranker_oof50
"""

from __future__ import annotations

import argparse
import csv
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
from experiments.visualize_global_pf_curve_ranker import _load_model, _move  # noqa: E402
from models.global_pf_curve_data import (  # noqa: E402
    build_global_curve_bank,
    collate_global_curve_banks,
    select_mode_diverse_curve_indices,
)
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402
from models.segment_typewell_particle_filter import (  # noqa: E402
    SegmentParticleFilterConfig,
    run_segment_typewell_particle_filter,
)
from models.typewell_path_mcmc import reconstruct_pf_lineages  # noqa: E402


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


def _pooled(rows: list[dict], key: str) -> float:
    values = np.asarray([float(r[key]) for r in rows], dtype=np.float64)
    return float(np.sqrt(np.mean(values**2)))


def generate_scored_directions(case: dict, wid: str, segment_ft: float,
                               overlap_ft: float, count: int, particles: int,
                               seed: int, device: torch.device
                               ) -> tuple[np.ndarray, np.ndarray]:
    """Run one segment-PF config and return `count` diverse full-well curves
    (visible zone = TVT_input, eval zone = lineage path)."""
    visible = np.asarray(case["visible"], dtype=bool)
    anchor_index = int(np.flatnonzero(visible)[-1])
    anchor_tvt = float(np.asarray(case["input_tvt"])[anchor_index])
    cfg = SegmentParticleFilterConfig(
        n_particles=particles,
        segment_length_ft=float(segment_ft),
        segment_overlap_ft=float(overlap_ft),
        include_anchor_candidate=True,
        store_segment_particles=True,
    )
    generator = torch.Generator(device=device).manual_seed(
        seed + int(wid[:8], 16) + int(segment_ft))
    result = run_segment_typewell_particle_filter(
        case["md"], case["z"], case["gr"],
        case["typewell_tvt"], case["typewell_gr"],
        case["input_tvt"], visible,
        cfg=cfg, device=device, generator=generator,
    )
    paths, cum_score = reconstruct_pf_lineages(result, anchor_tvt)
    path_array = paths.numpy().astype(np.float32)
    score_array = cum_score.numpy().astype(np.float32)
    sel = select_mode_diverse_curve_indices(
        path_array,
        score_array,
        count,
        anchor_index=0,
        mode_bin_ft=2.0,
        quality_weight=0.35,
    )
    input_tvt = np.asarray(case["input_tvt"], dtype=np.float64)
    n = len(input_tvt)
    full = np.empty((len(sel), n), dtype=np.float32)
    for row, j in enumerate(sel):
        curve = input_tvt.copy()
        curve[anchor_index:] = path_array[j]
        full[row] = curve.astype(np.float32)
    return full, score_array[sel]


def generate_directions(case: dict, wid: str, segment_ft: float,
                        overlap_ft: float, count: int, particles: int,
                        seed: int, device: torch.device) -> np.ndarray:
    """Compatibility wrapper returning only the trajectory paths."""
    paths, _ = generate_scored_directions(
        case, wid, segment_ft, overlap_ft, count, particles, seed, device
    )
    return paths


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, checkpoint = _load_model(args.checkpoint, device)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    val = [w for w in manifest["wells"] if w["split"] == "validation"]
    if args.max_wells > 0:
        val = val[: args.max_wells]
    kcfg_payload = json.loads(args.kriging_config.read_text(encoding="utf-8"))
    fields = AuditConfig.__dataclass_fields__
    kriging_config = AuditConfig(**{k: v for k, v in kcfg_payload.items()
                                    if k in fields})
    print("validation wells: %d" % len(val), flush=True)
    rows: list[dict] = []
    t0 = time.time()
    for index, rec in enumerate(val):
        well_id = rec["well_id"]
        npz_path = args.npz_root / f"{well_id}.npz"
        try:
            with np.load(npz_path, allow_pickle=False) as archive:
                baseline = build_kriging_trajectory(archive, kriging_config)
        except Exception as exc:
            print(f"SKIP {well_id}: kriging load error {exc!r}", flush=True)
            continue
        if baseline is None:
            print(f"SKIP {well_id}: kriging baseline unavailable", flush=True)
            continue
        case = load_pf_real_case(npz_path)
        md = np.asarray(case["md"], dtype=np.float64)
        truth = np.asarray(case["true_tvt"], dtype=np.float64)
        try:
            dirs_128 = generate_directions(case, well_id, 128.0, 0.0,
                                           args.directions_128,
                                           args.particles, args.seed, device)
            dirs_96 = generate_directions(case, well_id, 96.0, 32.0,
                                          args.directions_96,
                                          args.particles, args.seed, device)
        except Exception as exc:
            print(f"FAIL {well_id}: PF generation {exc!r}", flush=True)
            continue
        directions = np.concatenate([dirs_128, dirs_96], axis=0)
        kriging = np.interp(
            md,
            baseline["md"][baseline["eval_idx"]],
            baseline["tvt_krig"],
            left=float(baseline["anchor_tvt"]),
            right=float(baseline["tvt_krig"][-1]),
        ).astype(np.float32)
        # visible zone: kriging trajectory is eval-only; keep TVT_input there
        visible = np.asarray(case["visible"], dtype=bool)
        anchor_index = int(np.flatnonzero(visible)[-1])
        kriging[:anchor_index + 1] = np.asarray(
            case["input_tvt"], dtype=np.float32)[:anchor_index + 1]
        candidates = [kriging]
        for direction in directions:
            for alpha in args.alphas:
                candidates.append(
                    kriging + np.float32(alpha) * (direction - kriging))
        candidate_array = np.asarray(candidates[:64], dtype=np.float32)
        extended = np.concatenate(
            [candidate_array, directions.astype(np.float32)], axis=0)
        bank = build_global_curve_bank(
            md=md,
            observed_gr=np.asarray(case["gr"], dtype=np.float64),
            candidate_tvt=candidate_array,
            typewell_tvt=case["typewell_tvt"],
            typewell_gr=case["typewell_gr"],
            true_tvt=truth,
            max_points=2048,
        )
        batch = _move(collate_global_curve_banks([bank]), device)
        with torch.inference_mode():
            output = model(batch)
        selected = int(output["selection_score"][0].argmax())
        error = bank["candidate_error_ft"].float().numpy()
        # eval-zone rmse for extended bank (same rows the cache used)
        ev = ~visible
        ext_error = np.sqrt(np.mean(
            (extended[:, ev] - truth[None, ev]) ** 2, axis=1))
        krig_rmse = float(np.sqrt(np.mean((kriging[ev] - truth[ev]) ** 2)))
        rows.append(
            {
                "well_id": well_id,
                "kriging_rmse_ft": krig_rmse,
                "combined_v3_rmse_ft": float(error[selected]),
                "combined_oracle_rmse_ft": float(np.min(error)),
                "extended_oracle_rmse_ft": float(np.min(ext_error)),
                "recall_5ft": int(float(np.min(error)) <= 5.0),
                "selected_is_kriging": int(selected == 0),
                "selected_is_96": int(
                    selected > 0
                    and ((selected - 1) // len(args.alphas))
                    >= args.directions_128
                ),
                "ref128_0_oracle": float(rec.get("full_bank_oracle_rmse_ft",
                                                 float("nan"))),
            }
        )
        print("[%d/%d] %s | v3 %.2f oracle %.2f (ext %.2f) krig %.2f "
              "| ref128 oracle %.2f"
              % (index + 1, len(val), well_id,
                 rows[-1]["combined_v3_rmse_ft"],
                 rows[-1]["combined_oracle_rmse_ft"],
                 rows[-1]["extended_oracle_rmse_ft"], krig_rmse,
                 rows[-1]["ref128_0_oracle"]), flush=True)
        with (args.out_dir / "per_well.csv").open(
                "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    summary = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "wells": len(rows),
        "kriging_rmse_ft": _pooled(rows, "kriging_rmse_ft"),
        "combined_v3_rmse_ft": _pooled(rows, "combined_v3_rmse_ft"),
        "combined_oracle_rmse_ft": _pooled(rows, "combined_oracle_rmse_ft"),
        "extended_oracle_rmse_ft": _pooled(rows, "extended_oracle_rmse_ft"),
        "recall_5ft": int(sum(r["recall_5ft"] for r in rows)),
        "selected_kriging_count": int(sum(r["selected_is_kriging"] for r in rows)),
        "selected_96_count": int(sum(r["selected_is_96"] for r in rows)),
        "reference": {
            "krig_pf_v3_rmse_ft_128_0_only": 12.215,
            "krig_pf_oracle_rmse_ft_128_0_only": 6.847,
            "kriging_rmse_ft_reference": 15.385,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
