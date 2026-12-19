#!/usr/bin/env python3
"""Can the bank ORACLE be improved? Generation-family ablation, oracle only.

Same 50 OOF wells, same regenerated directions (11x128/0 + 10x96/32, same
seed) and the same kriging center as audit_combined_bank_kriging_ranker.py.
No ranker involved: this measures the CEILING each candidate family allows.

Families (banks capped by greedy-diverse selection where needed):
  base64      : kriging + 21 dirs x alpha {0.25,0.50,0.75}   (reference 5.34)
  alpha6_128  : kriging + 21 dirs x alpha {0.15..1.0, 6 pts}, diverse to 128
  ramp128     : kriging + 21 dirs x MD-linear ramp alpha0->alpha1,
                (a0,a1) in {0,0.5,1}^2 \\ {(0,0)}, diverse to 128
Truth-fitted CEILINGS (per direction, closed form, oracle of the continuous
family -- upper bounds for any discrete grid):
  const_star  : best constant alpha per direction
  ramp_star   : best linear ramp (a0,a1) per direction

Usage:
  .venv_gpu\\Scripts\\python.exe -u experiments/ablate_bank_family_oracle.py ^
      --npz-root data/npz/rogii/train ^
      --kriging-config outputs/kriging_gr_similarity_correction_smoke20_v2/config.json ^
      --out-dir outputs/bank_family_oracle_oof50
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
from models.global_pf_curve_data import select_diverse_curve_indices  # noqa: E402
from models.pf_competitive_bank_data import load_pf_real_case  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path,
                   default=Path("outputs/global_pf_lineage_cache_oof250_v2/manifest.json"))
    p.add_argument("--npz-root", type=Path, required=True)
    p.add_argument("--kriging-config", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--directions-128", type=int, default=11)
    p.add_argument("--directions-96", type=int, default=10)
    p.add_argument("--particles", type=int, default=2048)
    p.add_argument("--max-wells", type=int, default=0)
    p.add_argument("--seed", type=int, default=20260725)
    return p.parse_args()


def rmse_rows(paths: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.square(paths - truth[None]), axis=1))


def oracle_of(bank_eval: np.ndarray, truth_eval: np.ndarray,
              cap: int | None) -> tuple[float, int]:
    errs = rmse_rows(bank_eval, truth_eval)
    if cap is not None and len(errs) > cap:
        sel = select_diverse_curve_indices(
            bank_eval, -errs * 0.0, cap)  # geometry-only diversity
        errs = errs[sel]
    return float(errs.min()), int((errs <= 5.0).min() <= 5.0)


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    val = [w for w in manifest["wells"] if w["split"] == "validation"]
    if args.max_wells > 0:
        val = val[: args.max_wells]
    kcfg = json.loads(args.kriging_config.read_text(encoding="utf-8"))
    fields = AuditConfig.__dataclass_fields__
    kriging_config = AuditConfig(**{k: v for k, v in kcfg.items()
                                    if k in fields})
    alphas_base = (0.25, 0.50, 0.75)
    alphas_fine = (0.15, 0.30, 0.45, 0.60, 0.80, 1.00)
    ramp_pairs = [(a0, a1) for a0 in (0.0, 0.5, 1.0) for a1 in (0.0, 0.5, 1.0)
                  if (a0, a1) != (0.0, 0.0)]
    rows = []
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
        kriging[:anchor_index + 1] = np.asarray(
            case["input_tvt"], dtype=np.float64)[:anchor_index + 1]
        ev = ~visible
        t_e = truth[ev]
        k_e = kriging[ev]
        d_e = directions[:, ev].astype(np.float64)
        md_e = md[ev]
        s = (md_e - md_e[0]) / max(md_e[-1] - md_e[0], 1.0)  # 0..1 ramp

        def bank_from(alphas) -> np.ndarray:
            out = [k_e]
            for d in d_e:
                for a in alphas:
                    out.append(k_e + a * (d - k_e))
            return np.asarray(out)

        base = bank_from(alphas_base)[:64]
        fine = bank_from(alphas_fine)
        ramp = [k_e]
        for d in d_e:
            delta = d - k_e
            for a0, a1 in ramp_pairs:
                ramp.append(k_e + (a0 + (a1 - a0) * s) * delta)
        ramp = np.asarray(ramp)

        # truth-fitted continuous ceilings, per direction
        best_const, best_ramp = np.inf, np.inf
        r = k_e - t_e
        for d in d_e:
            delta = d - k_e
            denom = float(delta @ delta)
            if denom < 1e-9:
                continue
            a_star = float(np.clip(-(r @ delta) / denom, 0.0, 1.5))
            e_const = float(np.sqrt(np.mean((r + a_star * delta) ** 2)))
            best_const = min(best_const, e_const)
            # linear ramp: residual r + (a0*(1-s)+a1*s)*delta, lsq in (a0,a1)
            A = np.stack([(1.0 - s) * delta, s * delta], axis=1)
            coef, *_ = np.linalg.lstsq(A, -r, rcond=None)
            coef = np.clip(coef, -0.25, 1.5)
            e_ramp = float(np.sqrt(np.mean((r + A @ coef) ** 2)))
            best_ramp = min(best_ramp, e_ramp)

        def cap_oracle(bank: np.ndarray, cap: int) -> float:
            if len(bank) > cap:
                errs_all = rmse_rows(bank, t_e)
                sel = select_diverse_curve_indices(
                    bank.astype(np.float32),
                    np.zeros(len(bank), dtype=np.float32), cap)
                return float(errs_all[sel].min())
            return float(rmse_rows(bank, t_e).min())

        row = {
            "well_id": wid,
            "kriging": float(np.sqrt(np.mean(r ** 2))),
            "base64": float(rmse_rows(base, t_e).min()),
            "alpha6_full": float(rmse_rows(fine, t_e).min()),
            "alpha6_128": cap_oracle(fine, 128),
            "ramp_full": float(rmse_rows(ramp, t_e).min()),
            "ramp_128": cap_oracle(ramp, 128),
            "const_star": best_const,
            "ramp_star": best_ramp,
        }
        rows.append(row)
        print("[%d/%d] %s | base64 %.2f | a6 %.2f | ramp128 %.2f | "
              "const* %.2f | ramp* %.2f"
              % (wi + 1, len(val), wid, row["base64"], row["alpha6_128"],
                 row["ramp_128"], row["const_star"], row["ramp_star"]),
              flush=True)
        pd.DataFrame(rows).to_csv(args.out_dir / "per_well.csv", index=False)

    df = pd.DataFrame(rows)
    def pooled(c):
        return float(np.sqrt(np.mean(df[c] ** 2)))
    summary = {c: round(pooled(c), 3) for c in
               ("kriging", "base64", "alpha6_full", "alpha6_128",
                "ramp_full", "ramp_128", "const_star", "ramp_star")}
    summary["recall5_base64"] = int((df.base64 <= 5).sum())
    summary["recall5_ramp128"] = int((df.ramp_128 <= 5).sum())
    summary["recall2_ramp128"] = int((df.ramp_128 <= 2).sum())
    summary["wells"] = len(df)
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
