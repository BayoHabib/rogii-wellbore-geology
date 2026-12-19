#!/usr/bin/env python3
"""Visualize TST3D learned Typewell readings by anchor-deviation regime."""

from __future__ import annotations

import argparse
import csv
import json
import math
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

from experiments.audit_tst3d_forward_reader_npz import gather_points, parse_float_tuple  # noqa: E402
from experiments.run_geological_feature_pyramid_real_npz_audit import (  # noqa: E402
    RealWellStore,
    gather_targets,
    set_seed,
    split_indices,
)
from experiments.run_hiformer_typewell_reader_npz import (  # noqa: E402
    build_gpu_well_cache,
    linear_sample_axis,
    make_cached_same_well_batch,
    make_same_well_batch,
)
from experiments.train_tst3d_learned_matcher_npz import candidate_path_distance, candidate_path  # noqa: E402
from models.tst3d_neural_reader import TST3DLearnedMatcher, TST3DLearnedMatcherConfig  # noqa: E402


def rmse(x: torch.Tensor) -> float:
    return float(torch.sqrt(x.float().square().mean()))


def load_model(checkpoint_path: Path, device: torch.device) -> TST3DLearnedMatcher:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = TST3DLearnedMatcherConfig(**checkpoint["config"])
    model = TST3DLearnedMatcher(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def slice_sample(sample: dict[str, torch.Tensor | str], row: int) -> dict[str, torch.Tensor | str]:
    out: dict[str, torch.Tensor | str] = {"well_id": str(sample["well_id"])}
    for key, value in sample.items():
        if key == "well_id":
            continue
        if not isinstance(value, torch.Tensor):
            out[key] = value
            continue
        if key in {"typewell_gr", "type_axis", "type_tvt"} and value.shape[0] == 1:
            out[key] = value
        elif value.shape[0] > row:
            out[key] = value[row : row + 1]
        else:
            out[key] = value
    return out


def sign_changes(x: np.ndarray, eps: float = 0.25) -> int:
    y = np.asarray(x, dtype=np.float32)
    y = y - np.nanmedian(y)
    signs = np.sign(np.where(np.abs(y) < eps, 0.0, y))
    signs = signs[signs != 0]
    if signs.size < 2:
        return 0
    return int(np.sum(signs[1:] != signs[:-1]))


def row_metrics(
    model: TST3DLearnedMatcher,
    sample: dict[str, torch.Tensor | str],
) -> dict[str, Any]:
    pts = gather_points(sample)
    out = model(pts["horizontal_gr_points"], pts["typewell_gr"], pts["geometry_index_points"])
    target_index, true_tvt, anchor_tvt = gather_targets(sample)
    type_tvt = sample["type_tvt"]
    assert isinstance(type_tvt, torch.Tensor)
    distance = candidate_path_distance(out["candidate_index"], pts["target_index_points"])
    oracle_id = distance.argmin(dim=-1)
    oracle_index = candidate_path(out["candidate_index"], oracle_id)
    expected_tvt = linear_sample_axis(type_tvt, out["expected_index"])
    best_tvt = linear_sample_axis(type_tvt, out["best_index"])
    oracle_tvt = linear_sample_axis(type_tvt, oracle_index)
    delta = (true_tvt - anchor_tvt)[0].detach().cpu().numpy()
    probability = out["hypothesis_probability"]

    return {
        "sample": sample,
        "out": out,
        "pts": pts,
        "oracle_id": oracle_id,
        "oracle_index": oracle_index,
        "expected_tvt": expected_tvt,
        "best_tvt": best_tvt,
        "oracle_tvt": oracle_tvt,
        "anchor_rmse": rmse(anchor_tvt - true_tvt),
        "expected_rmse": rmse(expected_tvt - true_tvt),
        "best_rmse": rmse(best_tvt - true_tvt),
        "oracle_rmse": rmse(oracle_tvt - true_tvt),
        "delta_slope": float(delta[-1] - delta[0]),
        "delta_range": float(np.nanpercentile(delta, 95) - np.nanpercentile(delta, 5)),
        "delta_sign_changes": sign_changes(delta),
        "entropy_frac": float(
            out["hypothesis_entropy"][0]
            / math.log(float(out["hypothesis_probability"].shape[-1]))
        ),
        "best_probability": float(probability.max(dim=-1).values[0]),
        "belief_mass_10": float((probability * (distance <= 10.0)).sum(dim=-1)[0]),
        "belief_mass_25": float((probability * (distance <= 25.0)).sum(dim=-1)[0]),
        "well_id": str(sample["well_id"]),
    }


def select_regime_examples(rows: list[dict[str, Any]], per_regime: int) -> dict[str, list[dict[str, Any]]]:
    anchor = np.array([r["anchor_rmse"] for r in rows], dtype=np.float32)
    slope = np.array([r["delta_slope"] for r in rows], dtype=np.float32)
    changes = np.array([r["delta_sign_changes"] for r in rows], dtype=np.float32)
    spread = np.array([r["delta_range"] for r in rows], dtype=np.float32)
    anchor_q30 = float(np.quantile(anchor, 0.30))
    up_q70 = float(np.quantile(slope, 0.70))
    down_q30 = float(np.quantile(slope, 0.30))
    changes_q75 = float(np.quantile(changes, 0.75))
    spread_q50 = float(np.quantile(spread, 0.50))

    def diverse_top(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        used_wells: set[str] = set()
        for r in candidates:
            if r["well_id"] in used_wells:
                continue
            selected.append(r)
            used_wells.add(r["well_id"])
            if len(selected) >= per_regime:
                return selected
        for r in candidates:
            if r in selected:
                continue
            selected.append(r)
            if len(selected) >= per_regime:
                return selected
        return selected

    regimes: dict[str, list[dict[str, Any]]] = {}
    regimes["anchor_safe"] = diverse_top(sorted(rows, key=lambda r: (r["anchor_rmse"], r["expected_rmse"])))
    regimes["drift_up"] = diverse_top(sorted(
        [r for r in rows if r["delta_slope"] >= up_q70],
        key=lambda r: (-r["delta_slope"], r["delta_sign_changes"], r["anchor_rmse"]),
    ))
    regimes["drift_down"] = diverse_top(sorted(
        [r for r in rows if r["delta_slope"] <= down_q30],
        key=lambda r: (r["delta_slope"], r["delta_sign_changes"], r["anchor_rmse"]),
    ))
    regimes["strong_oscillation"] = diverse_top(sorted(
        [
            r
            for r in rows
            if r["delta_sign_changes"] >= max(2.0, changes_q75) and r["delta_range"] >= spread_q50
        ],
        key=lambda r: (-r["delta_sign_changes"], -r["delta_range"], r["anchor_rmse"]),
    ))
    if len(regimes["strong_oscillation"]) < per_regime:
        regimes["strong_oscillation"] = diverse_top(sorted(
            rows,
            key=lambda r: (-r["delta_sign_changes"], -r["delta_range"], r["anchor_rmse"]),
        ))

    thresholds = {
        "anchor_q30": anchor_q30,
        "up_q70": up_q70,
        "down_q30": down_q30,
        "changes_q75": changes_q75,
        "spread_q50": spread_q50,
    }
    for selected in regimes.values():
        for r in selected:
            r["selection_thresholds"] = thresholds
    return regimes


def plot_example(
    row: dict[str, Any],
    model: TST3DLearnedMatcher,
    regime: str,
    ordinal: int,
    out_dir: Path,
) -> Path:
    sample = row["sample"]
    out = row["out"]
    pts = row["pts"]
    target_index, true_tvt, anchor_tvt = gather_targets(sample)
    h_indices = sample["h_indices"]
    type_tvt = sample["type_tvt"]
    assert isinstance(h_indices, torch.Tensor)
    assert isinstance(type_tvt, torch.Tensor)

    x = h_indices[0].detach().cpu().numpy()
    true = true_tvt[0].detach().cpu().numpy()
    anchor = anchor_tvt[0].detach().cpu().numpy()
    expected = row["expected_tvt"][0].detach().cpu().numpy()
    best = row["best_tvt"][0].detach().cpu().numpy()
    oracle = row["oracle_tvt"][0].detach().cpu().numpy()
    target_idx = target_index[0].float().detach().cpu().numpy()
    geometry_idx = pts["geometry_index_points"][0].detach().cpu().numpy()
    expected_idx = out["expected_index"][0].detach().cpu().numpy()
    best_idx = out["best_index"][0].detach().cpu().numpy()
    oracle_idx = row["oracle_index"][0].detach().cpu().numpy()
    hgr = pts["horizontal_gr_points"][0].detach().cpu().numpy()
    expected_gr = out["expected_gr"][0].detach().cpu().numpy()
    best_gr = out["best_gr"][0].detach().cpu().numpy()
    oracle_gr = out["candidate_gr"][0, int(row["oracle_id"][0])].detach().cpu().numpy()
    probability = out["hypothesis_probability"][0].detach().cpu().numpy()
    candidates = out["candidate_index"][0].detach().cpu().numpy()
    logits = out["hypothesis_logits"][0].detach().cpu().numpy()
    distance = candidate_path_distance(out["candidate_index"], pts["target_index_points"])[0].detach().cpu().numpy()

    offsets = np.asarray(model.cfg.offsets, dtype=np.float32)
    rates = np.asarray(model.cfg.residual_rates, dtype=np.float32)
    if probability.size == len(offsets) * len(rates):
        heat = probability.reshape(len(offsets), len(rates))
        heat_xlabels = [f"{v:g}" for v in rates]
        heat_ylabels = [f"{v:g}" for v in offsets]
        heat_xlabel = "residual rate"
        heat_ylabel = "offset"
    else:
        heat = probability[None, :]
        stride = max(1, probability.size // 12)
        heat_xlabels = [str(i) if i % stride == 0 else "" for i in range(probability.size)]
        heat_ylabels = ["candidate bank"]
        heat_xlabel = "candidate id"
        heat_ylabel = "family"
    best_id = int(probability.argmax())
    oracle_id = int(row["oracle_id"][0])
    best_oi, best_ri = np.unravel_index(best_id, heat.shape)
    oracle_oi, oracle_ri = np.unravel_index(oracle_id, heat.shape)

    fig, axes = plt.subplots(3, 2, figsize=(18, 14), constrained_layout=True)
    axes = axes.reshape(3, 2)

    ax = axes[0, 0]
    ax.plot(x, true, color="black", lw=2.0, label="true TVT")
    ax.plot(x, anchor, color="tab:green", lw=1.1, label="anchor/input")
    ax.plot(x, expected, color="tab:blue", lw=1.2, label="expected")
    ax.plot(x, best, color="tab:orange", lw=1.1, label="best")
    ax.plot(x, oracle, color="tab:red", lw=1.0, ls="--", label="oracle candidate")
    ax.set_title(
        f"{regime} | {row['well_id']} | anchor={row['anchor_rmse']:.2f} "
        f"expected={row['expected_rmse']:.2f} best={row['best_rmse']:.2f} oracle={row['oracle_rmse']:.2f}"
    )
    ax.set_ylabel("TVT")
    ax.legend(loc="best", ncols=3, fontsize=8)

    ax = axes[0, 1]
    ax.plot(x, true - anchor, color="black", lw=1.3, label="true-anchor")
    ax.plot(x, expected - anchor, color="tab:blue", lw=1.0, label="expected-anchor")
    ax.plot(x, best - anchor, color="tab:orange", lw=1.0, label="best-anchor")
    ax.plot(x, oracle - anchor, color="tab:red", lw=0.9, ls="--", label="oracle-anchor")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_title(
        f"Deviation regime: slope={row['delta_slope']:.2f}, "
        f"range={row['delta_range']:.2f}, sign_changes={row['delta_sign_changes']}"
    )
    ax.set_ylabel("TVT delta")
    ax.legend(loc="best", ncols=2, fontsize=8)

    ax = axes[1, 0]
    ax.plot(x, hgr, color="black", lw=1.4, label="horizontal GR")
    ax.plot(x, expected_gr, color="tab:blue", lw=1.0, label="expected Typewell read")
    ax.plot(x, best_gr, color="tab:orange", lw=1.0, label="best Typewell read")
    ax.plot(x, oracle_gr, color="tab:red", lw=0.9, ls="--", label="oracle Typewell read")
    ax.set_title("Forward GR read from Typewell candidates")
    ax.legend(loc="best", ncols=2, fontsize=8)

    ax = axes[1, 1]
    top = np.argsort(probability)[-12:][::-1]
    for rank, idx in enumerate(top):
        ax.plot(x, candidates[idx], color="tab:purple", alpha=0.85 if rank == 0 else 0.22, lw=1.2)
    ax.plot(x, target_idx, color="black", lw=2.0, label="true Typewell index")
    ax.plot(x, geometry_idx, color="tab:green", lw=1.0, label="geometry/anchor index")
    ax.plot(x, expected_idx, color="tab:blue", lw=1.1, label="expected index")
    ax.plot(x, best_idx, color="tab:orange", lw=1.0, label="best index")
    ax.plot(x, oracle_idx, color="tab:red", lw=1.0, ls="--", label="oracle index")
    ax.set_title("Top probability candidate trajectories")
    ax.set_ylabel("Typewell index")
    ax.legend(loc="best", ncols=2, fontsize=8)

    ax = axes[2, 0]
    im = ax.imshow(heat, aspect="auto", origin="lower", cmap="magma")
    ax.scatter([best_ri], [best_oi], marker="o", s=90, facecolors="none", edgecolors="cyan", label="best")
    ax.scatter([oracle_ri], [oracle_oi], marker="x", s=90, color="lime", label="oracle")
    ax.set_xticks(np.arange(len(heat_xlabels)))
    ax.set_xticklabels(heat_xlabels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(heat_ylabels)))
    ax.set_yticklabels(heat_ylabels)
    ax.set_xlabel(heat_xlabel)
    ax.set_ylabel(heat_ylabel)
    ax.set_title(
        f"Hypothesis probability heatmap | entropy={row['entropy_frac']:.3f} "
        f"p10={row['belief_mass_10']:.3f} p25={row['belief_mass_25']:.3f}"
    )
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax = axes[2, 1]
    ax.scatter(distance, probability, c=logits, cmap="viridis", s=35, alpha=0.85)
    ax.axvline(10, color="0.4", lw=0.8, ls="--")
    ax.axvline(25, color="0.6", lw=0.8, ls=":")
    ax.scatter([distance[best_id]], [probability[best_id]], s=120, facecolors="none", edgecolors="cyan")
    ax.scatter([distance[oracle_id]], [probability[oracle_id]], s=120, marker="x", color="lime")
    ax.set_xlabel("candidate path RMSE to true index (bins)")
    ax.set_ylabel("model probability")
    ax.set_title("Calibration: probability vs true candidate quality")

    path = out_dir / regime / f"{ordinal:02d}_{row['well_id']}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def run(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(Path(args.checkpoint), device)

    store = RealWellStore(Path(args.data_root), max_cache=args.cache_wells)
    _, val_indices = split_indices(len(store), args.val_fraction, args.seed, args.max_train_wells, args.max_val_wells)
    gpu_cache = None
    if args.gpu_data_cache:
        gpu_cache = build_gpu_well_cache(store, val_indices, device=device)

    rng = np.random.default_rng(args.seed + 5100)
    rows: list[dict[str, Any]] = []
    remaining = int(args.samples)
    with torch.no_grad():
        while remaining > 0:
            bsz = min(int(args.batch_size), remaining)
            well_index = int(rng.choice(val_indices))
            if gpu_cache is not None:
                sample = make_cached_same_well_batch(gpu_cache, well_index, bsz, args.crop_len, args.points, device=device)
            else:
                sample = make_same_well_batch(store, well_index, bsz, args.crop_len, args.points, rng, device=device)
            for i in range(bsz):
                one = slice_sample(sample, i)
                row = row_metrics(model, one)
                row["well_index"] = well_index
                rows.append(row)
            remaining -= bsz

    regimes = select_regime_examples(rows, args.per_regime)
    records = []
    figure_paths = []
    for regime, selected in regimes.items():
        for i, row in enumerate(selected, 1):
            fig_path = plot_example(row, model, regime, i, out_dir / "figures")
            figure_paths.append(fig_path)
            records.append(
                {
                    "regime": regime,
                    "figure": fig_path.as_posix(),
                    "well_id": row["well_id"],
                    "well_index": row["well_index"],
                    "anchor_rmse": row["anchor_rmse"],
                    "expected_rmse": row["expected_rmse"],
                    "best_rmse": row["best_rmse"],
                    "oracle_rmse": row["oracle_rmse"],
                    "delta_slope": row["delta_slope"],
                    "delta_range": row["delta_range"],
                    "delta_sign_changes": row["delta_sign_changes"],
                    "entropy_frac": row["entropy_frac"],
                    "best_probability": row["best_probability"],
                    "belief_mass_10": row["belief_mass_10"],
                    "belief_mass_25": row["belief_mass_25"],
                }
            )

    csv_path = out_dir / "selected_regime_examples.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary = {
        "checkpoint": str(args.checkpoint),
        "samples_scanned": len(rows),
        "selected_count": len(records),
        "figures": [p.as_posix() for p in figure_paths],
        "regime_counts": {k: len(v) for k, v in regimes.items()},
        "selection_thresholds": regimes[next(iter(regimes))][0].get("selection_thresholds", {}) if records else {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/npz/rogii")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", default="outputs/tst3d_regime_visualizations")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=1207)
    p.add_argument("--val-fraction", type=float, default=0.20)
    p.add_argument("--max-train-wells", type=int, default=512)
    p.add_argument("--max-val-wells", type=int, default=128)
    p.add_argument("--cache-wells", type=int, default=256)
    p.add_argument("--gpu-data-cache", action="store_true")
    p.add_argument("--crop-len", type=int, default=512)
    p.add_argument("--points", type=int, default=64)
    p.add_argument("--samples", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--per-regime", type=int, default=4)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
