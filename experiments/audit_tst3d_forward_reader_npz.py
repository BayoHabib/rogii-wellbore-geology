#!/usr/bin/env python3
"""Audit a TST3D-inspired forward-model Typewell reader on real NPZ wells.

This is not a training script.  It answers a narrower scientific question:

    If we generate local structural reading hypotheses around the current
    geometry/anchor path, can Typewell GR forward modeling select a trajectory
    close to the true horizontal TVT?

The audit keeps ambiguity explicit through a probability over trajectory
hypotheses and reports both expected-path and best-path metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_geological_feature_pyramid_real_npz_audit import (  # noqa: E402
    RealWellStore,
    append_jsonl,
    gather_targets,
    mean_rows,
    set_seed,
    split_indices,
)
from experiments.run_hiformer_typewell_reader_npz import (  # noqa: E402
    build_gpu_well_cache,
    linear_sample_axis,
    make_cached_same_well_batch,
    make_same_well_batch,
)
from models.tst3d_neural_reader import TST3DForwardModelReader, TST3DForwardReaderConfig  # noqa: E402


def parse_float_tuple(text: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in text.split(",") if x.strip())


def gather_points(sample: dict[str, torch.Tensor | str]) -> dict[str, torch.Tensor]:
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    horizontal_gr = sample["horizontal_gr"]
    geometry_index = sample["geometry_index"]
    path_index = sample["path_index"]
    typewell_gr = sample["typewell_gr"]
    assert isinstance(horizontal_gr, torch.Tensor)
    assert isinstance(geometry_index, torch.Tensor)
    assert isinstance(path_index, torch.Tensor)
    assert isinstance(typewell_gr, torch.Tensor)
    gather = h_indices
    return {
        "horizontal_gr_points": horizontal_gr[:, 0].gather(1, gather),
        "geometry_index_points": geometry_index.gather(1, gather),
        "target_index_points": path_index.gather(1, gather).float(),
        "typewell_gr": typewell_gr,
    }


def rmse(x: torch.Tensor) -> float:
    return float(torch.sqrt(torch.mean(x.float().square())))


def index_metrics(prefix: str, pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    err = (pred.float() - target.float()).abs()
    return {
        f"{prefix}_index_rmse": rmse(pred.float() - target.float()),
        f"{prefix}_index_mae": float(err.mean()),
        f"{prefix}_index_median_abs": float(err.median()),
        f"{prefix}_within_5_bins": float((err <= 5).float().mean()),
        f"{prefix}_within_10_bins": float((err <= 10).float().mean()),
        f"{prefix}_within_25_bins": float((err <= 25).float().mean()),
    }


def tvt_metrics(prefix: str, pred_index: torch.Tensor, sample: dict[str, torch.Tensor | str]) -> dict[str, float]:
    _, true_tvt, anchor_tvt = gather_targets(sample)
    type_tvt = sample["type_tvt"]
    assert isinstance(type_tvt, torch.Tensor)
    if prefix == "anchor":
        err = anchor_tvt - true_tvt
    else:
        pred_tvt = linear_sample_axis(type_tvt, pred_index)
        err = pred_tvt - true_tvt
    return {
        f"{prefix}_tvt_rmse": rmse(err),
        f"{prefix}_tvt_mae": float(err.abs().mean()),
        f"{prefix}_tvt_median_abs": float(err.abs().median()),
    }


@torch.no_grad()
def evaluate_batch(
    model: TST3DForwardModelReader,
    sample: dict[str, torch.Tensor | str],
) -> dict[str, float]:
    pts = gather_points(sample)
    out = model(pts["horizontal_gr_points"], pts["typewell_gr"], pts["geometry_index_points"])
    target_index = pts["target_index_points"]
    geometry_index = pts["geometry_index_points"]
    probability = out["hypothesis_probability"]
    entropy = out["hypothesis_entropy"]
    max_entropy = float(np.log(probability.shape[-1]))
    best_prob = probability.max(dim=-1).values
    expected_gr = out["expected_gr"]
    best_gr = out["best_gr"]
    hgr = pts["horizontal_gr_points"]

    row: dict[str, float] = {}
    row.update(index_metrics("geometry", geometry_index, target_index))
    row.update(index_metrics("expected", out["expected_index"], target_index))
    row.update(index_metrics("best", out["best_index"], target_index))
    row.update(tvt_metrics("anchor", geometry_index, sample))
    row.update(tvt_metrics("expected", out["expected_index"], sample))
    row.update(tvt_metrics("best", out["best_index"], sample))
    row["hypothesis_entropy"] = float(entropy.mean())
    row["hypothesis_entropy_fraction"] = float((entropy / max_entropy).mean())
    row["best_hypothesis_probability"] = float(best_prob.mean())
    row["expected_gr_rmse"] = rmse(expected_gr - hgr)
    row["best_gr_rmse"] = rmse(best_gr - hgr)
    return row


@torch.no_grad()
def write_debug_figure(
    path: Path,
    model: TST3DForwardModelReader,
    sample: dict[str, torch.Tensor | str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = gather_points(sample)
    out = model(pts["horizontal_gr_points"], pts["typewell_gr"], pts["geometry_index_points"])
    h_indices = sample["h_indices"]
    _, true_tvt, anchor_tvt = gather_targets(sample)
    type_tvt = sample["type_tvt"]
    assert isinstance(h_indices, torch.Tensor)
    assert isinstance(type_tvt, torch.Tensor)

    x = h_indices[0].detach().cpu().numpy()
    true = true_tvt[0].detach().cpu().numpy()
    anchor = anchor_tvt[0].detach().cpu().numpy()
    expected_tvt = linear_sample_axis(type_tvt, out["expected_index"])[0].detach().cpu().numpy()
    best_tvt = linear_sample_axis(type_tvt, out["best_index"])[0].detach().cpu().numpy()
    hgr = pts["horizontal_gr_points"][0].detach().cpu().numpy()
    expected_gr = out["expected_gr"][0].detach().cpu().numpy()
    best_gr = out["best_gr"][0].detach().cpu().numpy()
    prob = out["hypothesis_probability"][0].detach().cpu().numpy()
    candidates = out["candidate_index"][0].detach().cpu().numpy()

    fig, axes = plt.subplots(4, 1, figsize=(12, 11), constrained_layout=True)
    axes[0].plot(x, true, label="true", color="black", linewidth=2)
    axes[0].plot(x, anchor, label="anchor/input", color="tab:gray")
    axes[0].plot(x, expected_tvt, label="expected hypothesis", color="tab:blue")
    axes[0].plot(x, best_tvt, label="best hypothesis", color="tab:orange")
    axes[0].set_title(f"TST3D forward-reader TVT path - well {sample['well_id']}")
    axes[0].legend(loc="best")

    axes[1].plot(x, hgr, label="horizontal GR", color="black", linewidth=2)
    axes[1].plot(x, expected_gr, label="expected forward GR", color="tab:blue")
    axes[1].plot(x, best_gr, label="best forward GR", color="tab:orange")
    axes[1].set_title("Forward-modeled GR from Typewell trajectories")
    axes[1].legend(loc="best")

    top = np.argsort(prob)[-12:][::-1]
    for rank, idx in enumerate(top):
        alpha = 0.85 if rank == 0 else 0.25
        axes[2].plot(x, candidates[idx], color="tab:purple", alpha=alpha, linewidth=1)
    axes[2].plot(x, pts["target_index_points"][0].detach().cpu().numpy(), color="cyan", linewidth=2, label="true index")
    axes[2].set_title("Top candidate Typewell-index trajectories")
    axes[2].legend(loc="best")

    axes[3].bar(np.arange(prob.shape[0]), prob, color="tab:brown")
    axes[3].set_title("Hypothesis probability distribution")
    axes[3].set_xlabel("hypothesis id")
    axes[3].set_ylabel("probability")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "audit_metrics.jsonl"
    if progress_path.exists() and not args.append:
        progress_path.unlink()

    store = RealWellStore(Path(args.data_root), max_cache=args.cache_wells)
    _, val_indices = split_indices(len(store), args.val_fraction, args.seed, args.max_train_wells, args.max_val_wells)
    gpu_cache = None
    if args.gpu_data_cache:
        gpu_cache = build_gpu_well_cache(store, val_indices, device=device)

    model = TST3DForwardModelReader(
        TST3DForwardReaderConfig(
            offsets=parse_float_tuple(args.offsets),
            residual_rates=parse_float_tuple(args.residual_rates),
            trajectory_family=args.trajectory_family,
            curvatures=parse_float_tuple(args.curvatures),
            break_positions=parse_float_tuple(args.break_positions),
            post_rate_deltas=parse_float_tuple(args.post_rate_deltas),
            rupture_jumps=parse_float_tuple(args.rupture_jumps),
            spline_knot_values=parse_float_tuple(args.spline_knot_values),
            oscillation_amplitudes=parse_float_tuple(args.oscillation_amplitudes),
            oscillation_frequencies=parse_float_tuple(args.oscillation_frequencies),
            oscillation_phases=parse_float_tuple(args.oscillation_phases),
            evidence_temperature=args.evidence_temperature,
            geometry_prior_sigma_bins=args.geometry_prior_sigma_bins,
            normalize_gr=not args.no_normalize_gr,
            score_mode=args.score_mode,
            primitive_weights=parse_float_tuple(args.primitive_weights),
        )
    ).to(device)
    rows = []
    rng = np.random.default_rng(args.seed + 3000)
    remaining = int(args.val_samples)
    step = 0
    while remaining > 0:
        step += 1
        bsz = min(int(args.batch_size), remaining)
        well_index = int(rng.choice(val_indices))
        if gpu_cache is not None:
            sample = make_cached_same_well_batch(gpu_cache, well_index, bsz, args.crop_len, args.points, device=device)
        else:
            sample = make_same_well_batch(store, well_index, bsz, args.crop_len, args.points, rng, device=device)
        row = evaluate_batch(model, sample)
        row["well_index"] = well_index
        row["batch_size"] = bsz
        rows.append(row)
        append_jsonl(progress_path, row)
        remaining -= bsz
        if args.figure_count > 0 and step <= args.figure_count:
            write_debug_figure(out_dir / "debug" / f"batch_{step:03d}.png", model, sample)

    summary = {
        "metrics": mean_rows(rows),
        "n_batches": len(rows),
        "val_samples": args.val_samples,
        "config": vars(args),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(
        "[tst3d_forward] "
        f"anchor={summary['metrics'].get('anchor_tvt_rmse', float('nan')):.2f} "
        f"expected={summary['metrics'].get('expected_tvt_rmse', float('nan')):.2f} "
        f"best={summary['metrics'].get('best_tvt_rmse', float('nan')):.2f} "
        f"entropy_frac={summary['metrics'].get('hypothesis_entropy_fraction', float('nan')):.3f}",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/npz/rogii")
    p.add_argument("--out-dir", default="outputs/audit_tst3d_forward_reader_npz")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1207)
    p.add_argument("--append", action="store_true")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--max-train-wells", type=int, default=512)
    p.add_argument("--max-val-wells", type=int, default=128)
    p.add_argument("--cache-wells", type=int, default=256)
    p.add_argument("--gpu-data-cache", action="store_true")
    p.add_argument("--crop-len", type=int, default=512)
    p.add_argument("--points", type=int, default=64)
    p.add_argument("--val-samples", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--offsets", default="-64,-48,-32,-24,-16,-8,0,8,16,24,32,48,64")
    p.add_argument("--residual-rates", default="-2,-1.5,-1,-0.5,-0.25,0,0.25,0.5,1,1.5,2")
    p.add_argument("--trajectory-family", choices=["affine", "quadratic", "piecewise", "spline", "oscillatory", "all"], default="affine")
    p.add_argument("--curvatures", default="-0.5,0,0.5")
    p.add_argument("--break-positions", default="-0.5,0,0.5")
    p.add_argument("--post-rate-deltas", default="-0.5,0,0.5")
    p.add_argument("--rupture-jumps", default="0")
    p.add_argument("--spline-knot-values", default="-24,-12,0,12,24")
    p.add_argument("--oscillation-amplitudes", default="0,8,16")
    p.add_argument("--oscillation-frequencies", default="1,2")
    p.add_argument("--oscillation-phases", default="0,1.57079632679")
    p.add_argument("--evidence-temperature", type=float, default=0.08)
    p.add_argument("--geometry-prior-sigma-bins", type=float, default=96.0)
    p.add_argument("--no-normalize-gr", action="store_true")
    p.add_argument("--score-mode", choices=("gr", "primitive"), default="gr")
    p.add_argument("--primitive-weights", default="0.5,0.5,1.0,0.75,1.25,1.25,0.75,0.75,0.35,0.35")
    p.add_argument("--figure-count", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
