#!/usr/bin/env python3
"""Portable event matching training pipeline for Kaggle or RunPod.

This script orchestrates the current event-correspondence stack:

1. generate horizontal/typewell event-pair candidates on train;
2. train the scalar HGB scorer with OOF validation;
3. optionally generate test candidates and score them with the full HGB model;
4. optionally run the neural EventPairMatcher OOF training;
5. optionally run the neural EventListRanker OOF training.

The subprocess calls are intentionally explicit so the same commands can be
copied into notebook cells when a stage needs to be rerun manually.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def detect_data_root(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for env_name in ("ROGII_DATA_ROOT", "DATA_ROOT"):
        value = os.environ.get(env_name)
        if value:
            path = Path(value)
            if (path / "train").exists() and (path / "test").exists():
                return path
    candidates = [
        Path("/kaggle/input/rogii-wellbore-geology-prediction"),
        Path("/workspace/rogii-wellbore-geology-prediction"),
        Path("/workspace/data/raw/rogii-wellbore-geology-prediction"),
        Path("/runpod-volume/rogii-wellbore-geology-prediction"),
        Path("/runpod-volume/data/raw/rogii-wellbore-geology-prediction"),
        ROOT / "data/raw/rogii-wellbore-geology-prediction",
    ]
    for path in candidates:
        if (path / "train").exists() and (path / "test").exists():
            return path
    raise FileNotFoundError("Could not find ROGII data root with train/ and test/")


def default_out_root() -> Path:
    value = os.environ.get("ROGII_OUT_ROOT")
    if value:
        return Path(value)
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/event_matching_training")
    for base in (Path("/runpod-volume"), Path("/workspace")):
        if base.exists():
            return base / "event_matching_training"
    return ROOT / "outputs/event_matching_training"


def run_cmd(cmd: list[str], dry_run: bool = False) -> None:
    print("\n" + " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def maybe_skip(path: Path, reuse: bool) -> bool:
    return bool(reuse and path.exists() and path.stat().st_size > 0)


def print_summary(path: Path) -> None:
    if not path.exists():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return
    print(f"\nsummary: {path}")
    print(json.dumps(payload, indent=2)[:6000], flush=True)


def common_pair_args(args: argparse.Namespace) -> list[str]:
    return [
        "--jobs",
        str(args.jobs),
        "--max-wells",
        str(args.max_wells),
        "--positive-tvt-tol",
        str(args.positive_tvt_tol),
        "--h-max-events",
        str(args.h_max_events),
        "--h-min-confidence",
        str(args.h_min_confidence),
        "--t-max-events",
        str(args.t_max_events),
        "--t-min-confidence",
        str(args.t_min_confidence),
        "--real-coarse-half-width",
        str(args.real_coarse_half_width),
        "--sequence-min-shape-score",
        str(args.sequence_min_shape_score),
    ]


def generate_pairs(split: str, data_root: Path, out_dir: Path, args: argparse.Namespace) -> Path:
    pair_path = out_dir / f"real_pair_candidates.{args.pair_format}"
    if maybe_skip(pair_path, args.reuse):
        print(f"reusing {pair_path}", flush=True)
        return pair_path
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "experiments/run_event_correspondence_filter_cascade.py"),
        "--mode",
        "real",
        "--split",
        split,
        "--data-root",
        str(data_root),
        "--out-dir",
        str(out_dir),
        "--pair-format",
        args.pair_format,
        *common_pair_args(args),
    ]
    run_cmd(cmd, args.dry_run)
    print_summary(out_dir / "summary.json")
    return pair_path


def train_hgb(train_pairs: Path, test_pairs: Path | None, out_dir: Path, args: argparse.Namespace) -> None:
    if maybe_skip(out_dir / "summary.json", args.reuse):
        print(f"reusing {out_dir}", flush=True)
        return
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "experiments/run_event_correspondence_scorer.py"),
        "--train-pairs",
        str(train_pairs),
        "--out-dir",
        str(out_dir),
        "--folds",
        str(args.folds),
        "--max-iter",
        str(args.hgb_max_iter),
        "--learning-rate",
        str(args.hgb_learning_rate),
        "--importance-max-rows",
        str(args.importance_max_rows),
        "--prediction-format",
        args.prediction_format,
    ]
    if test_pairs is not None:
        cmd.extend(["--test-pairs", str(test_pairs)])
    run_cmd(cmd, args.dry_run)
    print_summary(out_dir / "summary.json")


def train_neural_oof(train_pairs: Path, data_root: Path, out_dir: Path, args: argparse.Namespace) -> None:
    if maybe_skip(out_dir / "summary.json", args.reuse):
        print(f"reusing {out_dir}", flush=True)
        return
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "experiments/run_event_pair_matcher.py"),
        "--mode",
        "real-oof",
        "--data-root",
        str(data_root),
        "--train-pairs",
        str(train_pairs),
        "--out-dir",
        str(out_dir),
        "--folds",
        str(args.folds),
        "--max-wells",
        str(args.max_wells),
        "--epochs",
        str(args.neural_epochs),
        "--patience",
        str(args.neural_patience),
        "--batch-size",
        str(args.neural_batch_size),
        "--batch-size-eval",
        str(args.neural_batch_size_eval),
        "--hidden",
        str(args.neural_hidden),
        "--dropout",
        str(args.neural_dropout),
        "--rank-weight",
        str(args.neural_rank_weight),
        "--max-negatives-per-event",
        str(args.max_negatives_per_event),
        "--prediction-format",
        args.prediction_format,
    ]
    run_cmd(cmd, args.dry_run)
    print_summary(out_dir / "summary.json")


def train_list_ranker_oof(train_pairs: Path, data_root: Path, out_dir: Path, args: argparse.Namespace) -> None:
    if maybe_skip(out_dir / "summary.json", args.reuse):
        print(f"reusing {out_dir}", flush=True)
        return
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "experiments/run_event_list_ranker.py"),
        "--mode",
        "real-oof",
        "--data-root",
        str(data_root),
        "--train-pairs",
        str(train_pairs),
        "--out-dir",
        str(out_dir),
        "--folds",
        str(args.folds),
        "--max-wells",
        str(args.max_wells),
        "--epochs",
        str(args.list_epochs),
        "--patience",
        str(args.list_patience),
        "--batch-size",
        str(args.list_batch_size),
        "--batch-size-eval",
        str(args.list_batch_size_eval),
        "--hidden",
        str(args.list_hidden),
        "--layers",
        str(args.list_layers),
        "--dropout",
        str(args.list_dropout),
        "--max-candidates",
        str(args.list_max_candidates),
        "--target-tau-ft",
        str(args.list_target_tau_ft),
        "--expected-abs-weight",
        str(args.list_expected_abs_weight),
        "--prior-score-col",
        args.list_prior_score_col,
        "--prior-weight",
        str(args.list_prior_weight),
        "--prior-scale",
        str(args.list_prior_scale),
        "--prediction-format",
        args.prediction_format,
    ]
    run_cmd(cmd, args.dry_run)
    print_summary(out_dir / "summary.json")


def decode_event_anchors_viterbi(list_predictions: Path, data_root: Path, out_dir: Path, args: argparse.Namespace) -> None:
    if maybe_skip(out_dir / "summary.json", args.reuse):
        print(f"reusing {out_dir}", flush=True)
        return
    cmd = [
        sys.executable,
        "-u",
        str(ROOT / "experiments/run_event_anchor_viterbi_decoder.py"),
        "--mode",
        "real",
        "--predictions",
        str(list_predictions),
        "--data-root",
        str(data_root),
        "--split",
        "train",
        "--out-dir",
        str(out_dir),
        "--jobs",
        str(args.jobs),
        "--max-wells",
        str(args.max_wells),
        "--prediction-format",
        args.prediction_format,
        "--score-col",
        args.viterbi_score_col,
        "--top-k",
        str(args.viterbi_top_k),
        "--event-weight-values",
        args.viterbi_event_weight_values,
        "--baseline-weight-values",
        args.viterbi_baseline_weight_values,
        "--transition-sigma-values",
        args.viterbi_transition_sigma_values,
        "--correction-caps",
        args.viterbi_correction_caps,
        "--gate-delta-thresholds",
        args.viterbi_gate_delta_thresholds,
        "--grid-step-ft",
        str(args.viterbi_grid_step_ft),
        "--max-states",
        str(args.viterbi_max_states),
    ]
    run_cmd(cmd, args.dry_run)
    print_summary(out_dir / "summary.json")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, default=default_out_root())
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--max-wells", type=int, default=0, help="0 means all wells")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--reuse", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--with-test", action="store_true")
    ap.add_argument("--run-neural", action="store_true")
    ap.add_argument("--run-list-ranker", action="store_true")
    ap.add_argument("--run-anchor-viterbi", action="store_true")
    ap.add_argument("--pair-format", choices=["csv", "npz"], default="npz")
    ap.add_argument("--prediction-format", choices=["csv", "npz"], default="npz")

    ap.add_argument("--positive-tvt-tol", type=float, default=30.0)
    ap.add_argument("--h-max-events", type=int, default=24)
    ap.add_argument("--h-min-confidence", type=float, default=0.18)
    ap.add_argument("--t-max-events", type=int, default=80)
    ap.add_argument("--t-min-confidence", type=float, default=0.08)
    ap.add_argument("--real-coarse-half-width", type=float, default=220.0)
    ap.add_argument("--sequence-min-shape-score", type=float, default=0.48)

    ap.add_argument("--hgb-max-iter", type=int, default=300)
    ap.add_argument("--hgb-learning-rate", type=float, default=0.045)
    ap.add_argument("--importance-max-rows", type=int, default=60000)

    ap.add_argument("--neural-epochs", type=int, default=10)
    ap.add_argument("--neural-patience", type=int, default=3)
    ap.add_argument("--neural-batch-size", type=int, default=512)
    ap.add_argument("--neural-batch-size-eval", type=int, default=1024)
    ap.add_argument("--neural-hidden", type=int, default=48)
    ap.add_argument("--neural-dropout", type=float, default=0.15)
    ap.add_argument("--neural-rank-weight", type=float, default=0.15)
    ap.add_argument("--max-negatives-per-event", type=int, default=8)

    ap.add_argument("--list-epochs", type=int, default=12)
    ap.add_argument("--list-patience", type=int, default=4)
    ap.add_argument("--list-batch-size", type=int, default=24)
    ap.add_argument("--list-batch-size-eval", type=int, default=48)
    ap.add_argument("--list-hidden", type=int, default=64)
    ap.add_argument("--list-layers", type=int, default=1)
    ap.add_argument("--list-dropout", type=float, default=0.15)
    ap.add_argument("--list-max-candidates", type=int, default=96)
    ap.add_argument("--list-target-tau-ft", type=float, default=18.0)
    ap.add_argument("--list-expected-abs-weight", type=float, default=0.15)
    ap.add_argument("--list-prior-score-col", default="score")
    ap.add_argument("--list-prior-weight", type=float, default=1.0)
    ap.add_argument("--list-prior-scale", type=float, default=1.0)

    ap.add_argument("--viterbi-score-col", default="model_prob")
    ap.add_argument("--viterbi-top-k", type=int, default=5)
    ap.add_argument("--viterbi-event-weight-values", default="5,10")
    ap.add_argument("--viterbi-baseline-weight-values", default="0")
    ap.add_argument("--viterbi-transition-sigma-values", default="1,2")
    ap.add_argument("--viterbi-correction-caps", default="10,20,40,80")
    ap.add_argument("--viterbi-gate-delta-thresholds", default="7.5,9,12")
    ap.add_argument("--viterbi-grid-step-ft", type=float, default=1.0)
    ap.add_argument("--viterbi-max-states", type=int, default=241)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    data_root = detect_data_root(args.data_root)
    args.out_root.mkdir(parents=True, exist_ok=True)
    print(f"data_root={data_root}", flush=True)
    print(f"out_root={args.out_root}", flush=True)

    train_pairs = generate_pairs("train", data_root, args.out_root / "event_pairs_train", args)
    test_pairs = None
    if args.with_test:
        test_pairs = generate_pairs("test", data_root, args.out_root / "event_pairs_test", args)

    train_hgb(train_pairs, test_pairs, args.out_root / "hgb_event_scorer", args)
    if args.run_neural:
        train_neural_oof(train_pairs, data_root, args.out_root / "event_pair_matcher_oof", args)
    if args.run_list_ranker:
        train_list_ranker_oof(train_pairs, data_root, args.out_root / "event_list_ranker_oof", args)
    if args.run_anchor_viterbi:
        list_predictions = args.out_root / "event_list_ranker_oof" / f"real_oof_list_predictions.{args.prediction_format}"
        if not list_predictions.exists():
            raise FileNotFoundError(
                f"EventListRanker predictions not found: {list_predictions}. "
                "Run with --run-list-ranker first or place the predictions there."
            )
        decode_event_anchors_viterbi(list_predictions, data_root, args.out_root / "event_anchor_viterbi_oof", args)

    print("\nDone.", flush=True)
    print(f"Outputs: {args.out_root}", flush=True)


if __name__ == "__main__":
    main()
