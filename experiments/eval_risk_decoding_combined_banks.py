#!/usr/bin/env python3
"""Step 1 of the reranker reformulation: risk-aware DECODING (no retraining).

Replaces the argmax selection of the v3 ranker on combined kriging-centered
banks with:
  bayes  : medoid under the model posterior -- pick the candidate minimizing
           sum_l p_l * mean((tau_j - tau_l)^2) over the eval zone;
  gate   : entropy-based fallback -- if the ranking is too flat
           (confidence < threshold), return the kriging center (candidate 0);
  bayes+gate : both.

The softmax temperature (for bayes) and the gate threshold are calibrated on
TRAIN wells only, then applied FROZEN to the 50 OOF validation wells
(overfit_law). Banks are regenerated deterministically (same seed as
audit_combined_bank_kriging_ranker.py).

Usage:
  .venv_gpu\\Scripts\\python.exe -u experiments/eval_risk_decoding_combined_banks.py ^
      --checkpoint outputs/global_pf_curve_ranker_oof250_v3/best.pt ^
      --npz-root data/npz/rogii/train ^
      --kriging-config outputs/kriging_gr_similarity_correction_smoke20_v2/config.json ^
      --out-dir outputs/risk_decoding_combined_oof50 --train-wells 60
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
    p.add_argument("--train-wells", type=int, default=60)
    p.add_argument("--max-val-wells", type=int, default=0)
    p.add_argument("--seed", type=int, default=20260725)
    p.add_argument("--temperatures", type=float, nargs="+",
                   default=(0.25, 0.5, 1.0, 2.0, 4.0))
    p.add_argument("--gate-thresholds", type=float, nargs="+",
                   default=(0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30))
    return p.parse_args()


def collect_well(rec: dict, args, kriging_config, model,
                 device) -> dict | None:
    """Generate the bank, run the model, return decode-ready arrays."""
    wid = rec["well_id"]
    npz_path = args.npz_root / f"{wid}.npz"
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            baseline = build_kriging_trajectory(archive, kriging_config)
    except Exception as exc:
        print(f"SKIP {wid}: kriging {exc!r}", flush=True)
        return None
    if baseline is None:
        return None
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
        return None
    directions = np.concatenate([dirs_128, dirs_96], axis=0)
    kriging = np.interp(
        md, baseline["md"][baseline["eval_idx"]], baseline["tvt_krig"],
        left=float(baseline["anchor_tvt"]),
        right=float(baseline["tvt_krig"][-1])).astype(np.float32)
    kriging[:anchor_index + 1] = np.asarray(
        case["input_tvt"], dtype=np.float32)[:anchor_index + 1]
    candidates = [kriging]
    for direction in directions:
        for alpha in args.alphas:
            candidates.append(
                kriging + np.float32(alpha) * (direction - kriging))
    candidate_array = np.asarray(candidates[:64], dtype=np.float32)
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
    ev = ~visible
    # pairwise mean squared distances between candidates on the eval zone
    curves = candidate_array[:, ev][:, ::8].astype(np.float64)
    diff = curves[:, None, :] - curves[None, :, :]
    pair_msd = np.mean(diff * diff, axis=2)
    return {"well_id": wid, "score": score, "error": error,
            "pair_msd": pair_msd}


def decode(data: dict, temperature: float, gate: float,
           use_bayes: bool) -> float:
    """Return the error of the decoded candidate for one well."""
    score = data["score"]
    k = len(score)
    z = (score - score.max()) / max(temperature, 1e-6)
    p = np.exp(z)
    p /= p.sum()
    entropy = float(-(p * np.log(np.clip(p, 1e-12, None))).sum())
    confidence = 1.0 - entropy / np.log(max(k, 2))
    if gate > 0.0 and confidence < gate:
        return float(data["error"][0])          # kriging fallback
    if use_bayes:
        risk = data["pair_msd"] @ p
        return float(data["error"][int(np.argmin(risk))])
    return float(data["error"][int(np.argmax(score))])


def pooled_errors(datas: list[dict], temperature: float, gate: float,
                  use_bayes: bool) -> float:
    errs = [decode(d, temperature, gate, use_bayes) for d in datas]
    return float(np.sqrt(np.mean(np.square(errs))))


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, checkpoint = _load_model(args.checkpoint, device)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    train = [w for w in manifest["wells"] if w["split"] == "train"]
    val = [w for w in manifest["wells"] if w["split"] == "validation"]
    if args.train_wells > 0:
        step = max(len(train) // args.train_wells, 1)
        train = train[::step][: args.train_wells]
    if args.max_val_wells > 0:
        val = val[: args.max_val_wells]
    print("calibration wells (train): %d | eval wells (OOF): %d"
          % (len(train), len(val)), flush=True)
    kcfg = json.loads(args.kriging_config.read_text(encoding="utf-8"))
    fields = AuditConfig.__dataclass_fields__
    kriging_config = AuditConfig(**{k: v for k, v in kcfg.items()
                                    if k in fields})

    t0 = time.time()
    train_data = []
    for i, rec in enumerate(train):
        d = collect_well(rec, args, kriging_config, model, device)
        if d is not None:
            train_data.append(d)
        if (i + 1) % 10 == 0:
            print("[train %d/%d] %.0fs" % (i + 1, len(train),
                                           time.time() - t0), flush=True)

    # --- calibration on train only ---
    results = {}
    for temp in args.temperatures:
        for gate in args.gate_thresholds:
            for bayes in (False, True):
                results[(temp, gate, bayes)] = pooled_errors(
                    train_data, temp, gate, bayes)
    argmax_train = pooled_errors(train_data, 1.0, 0.0, False)
    best_key = min(results, key=results.get)
    temp_star, gate_star, bayes_star = best_key
    print("TRAIN pooled: argmax %.3f | best (T=%.2f gate=%.2f bayes=%s) %.3f"
          % (argmax_train, temp_star, gate_star, bayes_star,
             results[best_key]), flush=True)

    # --- frozen evaluation on OOF ---
    val_data = []
    for i, rec in enumerate(val):
        d = collect_well(rec, args, kriging_config, model, device)
        if d is not None:
            val_data.append(d)
        if (i + 1) % 10 == 0:
            print("[oof %d/%d] %.0fs" % (i + 1, len(val),
                                         time.time() - t0), flush=True)
    summary = {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "train_wells": len(train_data),
        "oof_wells": len(val_data),
        "calibrated": {"temperature": temp_star, "gate": gate_star,
                       "bayes": bool(bayes_star),
                       "train_pooled": round(results[best_key], 3),
                       "train_argmax_pooled": round(argmax_train, 3)},
        "oof_pooled": {
            "argmax": round(pooled_errors(val_data, 1.0, 0.0, False), 3),
            "kriging_always": round(float(np.sqrt(np.mean(
                [d["error"][0] ** 2 for d in val_data]))), 3),
            "calibrated_decoder": round(pooled_errors(
                val_data, temp_star, gate_star, bayes_star), 3),
            "bayes_T1_nogate": round(pooled_errors(val_data, 1.0, 0.0, True), 3),
            "gate_only": round(pooled_errors(
                val_data, 1.0, gate_star, False), 3) if gate_star > 0 else None,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
