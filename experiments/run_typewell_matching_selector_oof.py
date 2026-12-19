#!/usr/bin/env python3
"""Run an honest fold-level audit of the PF-bank matching selector.

The denoiser checkpoint is fold-specific.  Consequently this runner only uses
the validation wells assigned to that checkpoint's grouped Typewell fold.  It
freezes candidate generation before comparing raw-GR, reconstructed-GR, and
the S5 anchor compromise on the exact same candidate bank.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.canonical_signal_data import (  # noqa: E402
    split_real_well_typewell_grouped_fold,
)


DEFAULT_CHECKPOINT = Path(
    "outputs/conditional_grouped_warp_denoiser_fold0_100ep/best_rmse_model.pt"
)
DEFAULT_DIFFICULTY = Path(
    "outputs/anchor_rmse_by_dtvt_regime/per_well_anchor_rmse_by_regime.csv"
)
TUNING_PILOTS = {"1b1eba53", "283269ac"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz-root", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/typewell_selector_oof_fold0_p16k"))
    parser.add_argument("--denoiser-checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--difficulty-csv", type=Path, default=DEFAULT_DIFFICULTY)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=1931)
    parser.add_argument("--max-wells", type=int, default=0, help="0 evaluates the complete validation fold.")
    parser.add_argument(
        "--well-ids",
        nargs="*",
        default=(),
        help="Optional explicit subset; every requested well must belong to the validation fold.",
    )
    parser.add_argument("--exclude-wells", nargs="*", default=sorted(TUNING_PILOTS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pf-particles", type=int, default=16384)
    parser.add_argument("--segment-ft", type=float, default=256.0)
    parser.add_argument("--n-curves", type=int, default=1000)
    parser.add_argument("--n-chains", type=int, default=1024)
    parser.add_argument("--burn-in", type=int, default=40)
    parser.add_argument("--iterations", type=int, default=240)
    parser.add_argument("--thin", type=int, default=2)
    parser.add_argument("--score-batch-size", type=int, default=512)
    parser.add_argument("--anchor-confidence-z", type=float, default=1.282)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def representative_order(wells: list[str], difficulty_csv: Path) -> tuple[list[str], pd.DataFrame]:
    """Interleave anchor-error quintiles so every prefix remains representative."""
    frame = pd.DataFrame({"well_id": wells})
    if difficulty_csv.exists():
        difficulty = pd.read_csv(difficulty_csv, dtype={"well_id": str})
        difficulty = difficulty.loc[difficulty["regime"].eq("all_eval_valid"), ["well_id", "n", "rmse"]]
        frame = frame.merge(difficulty, how="left", on="well_id")
    if "rmse" not in frame or frame["rmse"].notna().sum() < 5:
        frame["rmse"] = np.nan
        frame["n"] = np.nan
        frame["difficulty_bin"] = 0
        return sorted(wells), frame
    ranked = frame["rmse"].rank(method="first", pct=True).fillna(0.5)
    frame["difficulty_bin"] = np.minimum((ranked * 5).astype(int), 4)
    groups = {
        int(level): group.sort_values(["rmse", "well_id"])["well_id"].tolist()
        for level, group in frame.groupby("difficulty_bin")
    }
    ordered: list[str] = []
    while any(groups.values()):
        for level in range(5):
            if groups.get(level):
                ordered.append(groups[level].pop(len(groups[level]) // 2))
    return ordered, frame


def run_command(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write("\n$ " + " ".join(command) + "\n")
        stream.flush()
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)


def aggregate(out_dir: Path, cohort: pd.DataFrame) -> dict[str, object]:
    rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    for well_id in cohort["well_id"]:
        summary_path = out_dir / "audits" / well_id / "s5" / "summary.json"
        bank_summary_path = out_dir / "banks" / well_id / "summary.json"
        bank_path = out_dir / "banks" / well_id / f"{well_id}_mcmc_bank.npz"
        if not summary_path.exists() or not bank_summary_path.exists() or not bank_path.exists():
            failures.append({"well_id": well_id, "reason": "missing output"})
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        bank_summary = json.loads(bank_summary_path.read_text(encoding="utf-8"))
        with np.load(bank_path) as archive:
            count = max(int(len(archive["true_tvt"])) - 1, 1)
        rows.append(
            {
                "well_id": well_id,
                "n_eval": count,
                "anchor_rmse": float(bank_summary["anchor_rmse"]),
                "pf_map_rmse": float(bank_summary["pf_map_rmse"]),
                "bank_oracle_rmse": float(bank_summary["mcmc_oracle_rmse"]),
                "dual_rmse": float(summary["selected_rmse"]),
                "s5_rmse": float(summary["statistical_compromise_selected_rmse"]),
                "s5_kind": summary["statistical_compromise_selected_kind"],
                "anchor_z": float(summary["anchor_advantage_z_100ft"]),
                "curves": int(bank_summary["n_curves_retained"]),
                "elapsed_sec": float(bank_summary["elapsed_sec"]),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(out_dir / "per_well_results.csv", index=False)
    pd.DataFrame(failures).to_csv(out_dir / "failures.csv", index=False)
    pooled: dict[str, float] = {}
    if not result.empty:
        weight = result["n_eval"].to_numpy(dtype=np.float64)
        for name in ("anchor_rmse", "pf_map_rmse", "bank_oracle_rmse", "dual_rmse", "s5_rmse"):
            error = result[name].to_numpy(dtype=np.float64)
            pooled[name] = float(np.sqrt(np.sum(weight * error**2) / np.sum(weight)))
    payload: dict[str, object] = {
        "completed_wells": int(len(result)),
        "failed_wells": int(len(failures)),
        "pooled_rmse_ft": pooled,
        "anchor_selected_fraction": (
            float(result["s5_kind"].eq("anchor").mean()) if not result.empty else None
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.npz_root.glob("*.npz"))
    if not paths:
        raise FileNotFoundError(f"no NPZ wells found under {args.npz_root}")
    _, validation = split_real_well_typewell_grouped_fold(
        paths, args.fold, args.n_folds, args.split_seed
    )
    excluded = set(args.exclude_wells)
    wells = [path.stem for path in validation if path.stem not in excluded]
    if args.well_ids:
        validation_set = set(wells)
        requested = list(dict.fromkeys(args.well_ids))
        invalid = sorted(set(requested).difference(validation_set))
        if invalid:
            raise ValueError(
                "requested wells are excluded or outside the checkpoint validation fold: "
                + ", ".join(invalid)
            )
        wells = requested
    wells, metadata = representative_order(wells, args.difficulty_csv)
    if args.max_wells > 0:
        wells = wells[: args.max_wells]
    cohort = pd.DataFrame({"well_id": wells})
    cohort = cohort.merge(metadata, how="left", on="well_id")
    cohort.insert(1, "order", np.arange(len(cohort)))
    cohort.to_csv(args.out_dir / "cohort.csv", index=False)
    config = vars(args).copy()
    config.update(
        {
            "npz_root": str(args.npz_root),
            "out_dir": str(args.out_dir),
            "denoiser_checkpoint": str(args.denoiser_checkpoint),
            "difficulty_csv": str(args.difficulty_csv),
            "validation_fold_wells_before_exclusion": len(validation),
            "selected_wells": len(wells),
        }
    )
    (args.out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    for position, well_id in enumerate(wells, start=1):
        started = time.perf_counter()
        bank_dir = args.out_dir / "banks" / well_id
        audit_root = args.out_dir / "audits" / well_id
        bank_path = bank_dir / f"{well_id}_mcmc_bank.npz"
        s5_summary = audit_root / "s5" / "summary.json"
        print(f"[oof] well {position}/{len(wells)} {well_id}", flush=True)
        try:
            if not (args.resume and bank_path.exists()):
                command = [
                    sys.executable,
                    "experiments/run_typewell_path_mcmc_real.py",
                    "--npz-root", str(args.npz_root),
                    "--well-id", well_id,
                    "--out-dir", str(bank_dir),
                    "--device", args.device,
                    "--denoiser-checkpoint", str(args.denoiser_checkpoint),
                    "--pf-particles", str(args.pf_particles),
                    "--segment-ft", str(args.segment_ft),
                    "--n-curves", str(args.n_curves),
                    "--n-chains", str(args.n_chains),
                    "--burn-in", str(args.burn_in),
                    "--iterations", str(args.iterations),
                    "--thin", str(args.thin),
                    "--score-batch-size", str(args.score_batch_size),
                    "--seed", str(args.seed + position * 104729),
                ]
                run_command(command, bank_dir / "run.log")
            for target, name in (("raw_gr", "raw"), ("frozen_bank", "recon")):
                destination = audit_root / name
                if args.resume and (destination / "summary.json").exists():
                    continue
                run_command(
                    [
                        sys.executable,
                        "experiments/evaluate_atomic_typewell_matching_loss.py",
                        "--npz-root", str(args.npz_root),
                        "--well-id", well_id,
                        "--bank", str(bank_path),
                        "--out-dir", str(destination),
                        "--denoiser-checkpoint", str(args.denoiser_checkpoint),
                        "--device", args.device,
                        "--evaluation-target", target,
                        "--score-name", "s1_huber",
                        "--batch-size", str(args.score_batch_size),
                    ],
                    destination / "run.log",
                )
            if not (args.resume and s5_summary.exists()):
                run_command(
                    [
                        sys.executable,
                        "experiments/evaluate_dual_observation_matching.py",
                        "--raw-audit-dir", str(audit_root / "raw"),
                        "--reconstructed-audit-dir", str(audit_root / "recon"),
                        "--bank", str(bank_path),
                        "--out-dir", str(audit_root / "s5"),
                        "--anchor-confidence-z", str(args.anchor_confidence_z),
                    ],
                    audit_root / "s5" / "run.log",
                )
        except Exception as error:
            (audit_root / "failure.txt").parent.mkdir(parents=True, exist_ok=True)
            (audit_root / "failure.txt").write_text(repr(error), encoding="utf-8")
            print(f"[oof] FAILED {well_id}: {error}", flush=True)
        payload = aggregate(args.out_dir, cohort)
        print(
            f"[oof] completed {payload['completed_wells']}/{len(wells)} "
            f"in {time.perf_counter() - started:.1f}s; pooled={payload['pooled_rmse_ft']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
