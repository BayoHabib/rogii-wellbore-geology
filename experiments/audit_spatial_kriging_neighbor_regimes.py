#!/usr/bin/env python3
"""Audit hidden source regimes behind a spatial-kriging neighbor selection.

The source truth computed here is diagnostic only. It must never enter neighbor
selection or prediction because the analogous target values are unavailable.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def source_regime(path: Path) -> dict[str, float]:
    with np.load(path, allow_pickle=False) as data:
        md = np.asarray(data["h_MD"], dtype=np.float64)
        z = np.asarray(data["h_Z"], dtype=np.float64)
        tvt = np.asarray(data["h_TVT"], dtype=np.float64)
        tvt_input = np.asarray(data["h_TVT_input"], dtype=np.float64)
        visible = np.asarray(data["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
        evaluation = np.asarray(data["h_eval_mask"], dtype=bool) & np.isfinite(tvt)

    anchor = int(np.flatnonzero(visible)[-1])
    future = np.flatnonzero(evaluation & (np.arange(len(md)) > anchor))
    if len(future) < 10:
        return {name: np.nan for name in (
            "source_future_length_ft", "source_delta_a_tail_ft", "source_delta_a_p05_ft",
            "source_delta_a_p95_ft", "source_delta_a_slope", "source_delta_a_sign_changes",
        )}

    distance = md[future] - md[anchor]
    anchor_a = tvt_input[anchor] + z[anchor]
    delta_a = tvt[future] + z[future] - anchor_a
    valid = np.isfinite(distance) & np.isfinite(delta_a)
    distance, delta_a = distance[valid], delta_a[valid]
    tail_start = max(0, int(0.9 * len(delta_a)))
    smooth = pd.Series(delta_a).rolling(21, center=True, min_periods=1).median().to_numpy()
    signs = np.sign(np.diff(smooth))
    signs = signs[signs != 0]
    return {
        "source_future_length_ft": float(distance[-1] - distance[0]),
        "source_delta_a_tail_ft": float(np.median(delta_a[tail_start:])),
        "source_delta_a_p05_ft": float(np.quantile(delta_a, 0.05)),
        "source_delta_a_p95_ft": float(np.quantile(delta_a, 0.95)),
        "source_delta_a_slope": float(np.polyfit(distance, delta_a, 1)[0]),
        "source_delta_a_sign_changes": float(np.count_nonzero(signs[1:] != signs[:-1])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--neighbor-csv", required=True)
    parser.add_argument("--data-dir", default="data/npz/rogii/train")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    neighbor_path = Path(args.neighbor_csv)
    data_dir, out_dir = Path(args.data_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(neighbor_path)
    regimes = []
    for well in frame["source_well"]:
        values = source_regime(data_dir / f"{well}.npz")
        regimes.append({"source_well": well, **values})
    audit = frame.merge(pd.DataFrame(regimes), on="source_well", how="left")
    audit.to_csv(out_dir / "neighbor_regime_audit.csv", index=False)

    weights = audit["mean_abs_kriging_weight"].to_numpy(dtype=float)
    tails = audit["source_delta_a_tail_ft"].to_numpy(dtype=float)
    valid = np.isfinite(weights) & np.isfinite(tails)
    weighted_tail = float(np.sum(weights[valid] * tails[valid]) / np.sum(weights[valid]))

    ranked = audit.sort_values("mean_abs_kriging_weight", ascending=False).head(12).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    colors = np.where(ranked["source_delta_a_tail_ft"] >= 0.0, "#2a9d8f", "#e76f51")
    axes[0].barh(ranked["source_well"], ranked["mean_abs_kriging_weight"], color=colors)
    axes[0].set_xlabel("Mean absolute kriging influence")
    axes[0].set_title("Dominant selected sources")
    scatter = axes[1].scatter(
        audit["source_delta_a_tail_ft"], audit["trajectory_coverage_q95_ft"],
        s=30.0 + 300.0 * audit["mean_abs_kriging_weight"],
        c=audit["typewell_similarity_abs"], cmap="viridis", alpha=0.85,
    )
    axes[1].axvline(0.0, color="black", linewidth=1)
    axes[1].set_xlabel("Source hidden tail delta A (ft), audit-only")
    axes[1].set_ylabel("Trajectory q95 coverage distance (ft)")
    axes[1].set_title(f"Regime mismatch; influence-weighted tail={weighted_tail:+.2f} ft")
    fig.colorbar(scatter, ax=axes[1], label="|Typewell cosine similarity|")
    fig.savefig(out_dir / "neighbor_regime_audit.png", dpi=170)
    plt.close(fig)

    print(f"neighbors={len(audit)}")
    print(f"influence_weighted_source_tail_delta_a_ft={weighted_tail:.6f}")
    for row in audit.sort_values("mean_abs_kriging_weight", ascending=False).head(8).itertuples():
        print(
            f"{row.source_well} influence={row.mean_abs_kriging_weight:.4f} "
            f"tail_dA={row.source_delta_a_tail_ft:+.2f} slope={row.source_delta_a_slope:+.5f} "
            f"coverage={row.trajectory_coverage_q95_ft:.1f} tw={row.typewell_similarity_abs:.3f}"
        )


if __name__ == "__main__":
    main()
