#!/usr/bin/env python3
"""Recover latent Typewell families by crop- and TVT-shift-invariant matching."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


SURFACE = "ASTNL"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data/raw/rogii-wellbore-geology-prediction/train"),
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--grid-step-ft", type=float, default=1.0)
    parser.add_argument("--window-ft", type=float, default=128.0)
    parser.add_argument("--window-stride-ft", type=float, default=32.0)
    parser.add_argument("--descriptor-points", type=int, default=64)
    parser.add_argument("--pca-dim", type=int, default=32)
    parser.add_argument("--neighbors", type=int, default=96)
    parser.add_argument("--offset-bin-ft", type=float, default=5.0)
    parser.add_argument("--minimum-window-correlation", type=float, default=0.55)
    parser.add_argument("--target-clusters", type=int, default=56)
    parser.add_argument("--max-wells", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1931)
    return parser.parse_args()


def robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1.0e-6:
        scale = np.nanstd(values)
    if not np.isfinite(scale) or scale < 1.0e-6:
        scale = 1.0
    return np.nan_to_num((values - median) / scale).astype(np.float32)


def finite_unique_curve(tvt: np.ndarray, gr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(tvt) & np.isfinite(gr)
    tvt = np.asarray(tvt[valid], dtype=np.float64)
    gr = np.asarray(gr[valid], dtype=np.float64)
    order = np.argsort(tvt, kind="stable")
    tvt, gr = tvt[order], gr[order]
    tvt, index = np.unique(tvt, return_index=True)
    return tvt, gr[index]


def load_wells(root: Path, maximum: int) -> tuple[pd.DataFrame, list[np.ndarray], list[np.ndarray]]:
    horizontal_paths = sorted(root.glob("*__horizontal_well.csv"))
    if maximum > 0:
        horizontal_paths = horizontal_paths[:maximum]
    rows: list[dict[str, float | str]] = []
    tvt_curves: list[np.ndarray] = []
    gr_curves: list[np.ndarray] = []
    for horizontal_path in horizontal_paths:
        well = horizontal_path.name.split("__")[0]
        typewell_path = horizontal_path.with_name(f"{well}__typewell.csv")
        horizontal = pd.read_csv(horizontal_path, usecols=["Z", "TVT", SURFACE])
        typewell = pd.read_csv(typewell_path, usecols=["TVT", "GR"])
        tvt, gr = finite_unique_curve(
            typewell["TVT"].to_numpy(float), typewell["GR"].to_numpy(float)
        )
        invariant = (
            np.abs(horizontal[SURFACE].to_numpy(float))
            + horizontal["TVT"].to_numpy(float)
            - np.abs(horizontal["Z"].to_numpy(float))
        )
        rows.append(
            {
                "well_id": well,
                "k_astnl": float(np.nanmedian(invariant)),
                "k_group": float(np.round(np.nanmedian(invariant), 1)),
                "tvt_min": float(tvt[0]),
                "tvt_max": float(tvt[-1]),
                "tvt_width": float(tvt[-1] - tvt[0]),
            }
        )
        tvt_curves.append(tvt)
        gr_curves.append(gr)
    return pd.DataFrame(rows), tvt_curves, gr_curves


def normalized_window(window: np.ndarray) -> np.ndarray:
    centered = window - float(np.mean(window))
    scale = float(np.linalg.norm(centered))
    return (centered / max(scale, 1.0e-6)).astype(np.float32)


def build_windows(
    metadata: pd.DataFrame,
    tvt_curves: list[np.ndarray],
    gr_curves: list[np.ndarray],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    window_samples = int(round(args.window_ft / args.grid_step_ft)) + 1
    stride_samples = max(1, int(round(args.window_stride_ft / args.grid_step_ft)))
    sample_position = np.linspace(0, window_samples - 1, args.descriptor_points)
    rows: list[dict[str, float | int]] = []
    shapes: list[np.ndarray] = []
    descriptors: list[np.ndarray] = []
    for well_index, (tvt, gr) in enumerate(zip(tvt_curves, gr_curves)):
        grid = np.arange(
            math.ceil(float(tvt[0]) / args.grid_step_ft) * args.grid_step_ft,
            math.floor(float(tvt[-1]) / args.grid_step_ft) * args.grid_step_ft + 0.5 * args.grid_step_ft,
            args.grid_step_ft,
        )
        if len(grid) < window_samples:
            continue
        signal = robust_z(np.interp(grid, tvt, gr))
        for start in range(0, len(grid) - window_samples + 1, stride_samples):
            window = signal[start : start + window_samples]
            downsampled = np.interp(sample_position, np.arange(window_samples), window)
            shape = normalized_window(downsampled)
            derivative = normalized_window(np.gradient(downsampled))
            descriptor = np.concatenate((shape, 0.5 * derivative))
            rows.append(
                {
                    "well_index": well_index,
                    "window_index": len(rows),
                    "center_tvt": float(grid[start] + 0.5 * args.window_ft),
                    "start_tvt": float(grid[start]),
                }
            )
            shapes.append(shape)
            descriptors.append(descriptor)
    return pd.DataFrame(rows), np.stack(shapes), np.stack(descriptors)


def alignment_edges(
    windows: pd.DataFrame,
    shapes: np.ndarray,
    descriptors: np.ndarray,
    args: argparse.Namespace,
) -> pd.DataFrame:
    pca_dim = min(args.pca_dim, descriptors.shape[0] - 1, descriptors.shape[1])
    embedding = PCA(n_components=pca_dim, whiten=True, random_state=args.seed).fit_transform(descriptors)
    embedding = robust_z(embedding)
    tree = cKDTree(embedding)
    neighbors = min(args.neighbors + 1, len(embedding))
    _, neighbor_index = tree.query(embedding, k=neighbors, workers=-1)
    well_index = windows["well_index"].to_numpy(np.int32)
    centers = windows["center_tvt"].to_numpy(np.float32)
    votes: dict[tuple[int, int, int], dict[tuple[int, int], tuple[float, float]]] = defaultdict(dict)
    for source in range(len(windows)):
        for target in np.atleast_1d(neighbor_index[source])[1:]:
            target = int(target)
            left_well, right_well = int(well_index[source]), int(well_index[target])
            if left_well == right_well:
                continue
            correlation = float(np.dot(shapes[source], shapes[target]))
            if correlation < args.minimum_window_correlation:
                continue
            if left_well < right_well:
                pair = (left_well, right_well)
                offset = float(centers[target] - centers[source])
                window_pair = (source, target)
                left_center = float(centers[source])
            else:
                pair = (right_well, left_well)
                offset = float(centers[source] - centers[target])
                window_pair = (target, source)
                left_center = float(centers[target])
            offset_bin = int(round(offset / args.offset_bin_ft))
            key = (*pair, offset_bin)
            previous = votes[key].get(window_pair)
            if previous is None or correlation > previous[0]:
                votes[key][window_pair] = (correlation, left_center)

    best: dict[tuple[int, int], dict[str, float | int]] = {}
    for (left, right, offset_bin), matches in votes.items():
        correlations = np.asarray([value[0] for value in matches.values()])
        left_centers = np.asarray([value[1] for value in matches.values()])
        left_windows = {pair[0] for pair in matches}
        right_windows = {pair[1] for pair in matches}
        unique_votes = min(len(left_windows), len(right_windows))
        span = float(np.ptp(left_centers)) if len(left_centers) > 1 else 0.0
        median_correlation = float(np.median(correlations))
        score = unique_votes * max(median_correlation, 0.0) * math.log1p(span / args.window_stride_ft)
        row = {
            "left_index": left,
            "right_index": right,
            "offset_ft": float(offset_bin * args.offset_bin_ft),
            "votes": unique_votes,
            "span_ft": span,
            "median_correlation": median_correlation,
            "score": score,
        }
        pair = (left, right)
        if pair not in best or score > float(best[pair]["score"]):
            best[pair] = row
    return pd.DataFrame(best.values())


def absolute_overlap_edges(
    metadata: pd.DataFrame,
    tvt_curves: list[np.ndarray],
    gr_curves: list[np.ndarray],
    grid_step_ft: float,
) -> pd.DataFrame:
    """Correlate every pair only on its shared absolute-TVT interval."""
    lower = math.floor(min(float(curve[0]) for curve in tvt_curves) / grid_step_ft) * grid_step_ft
    upper = math.ceil(max(float(curve[-1]) for curve in tvt_curves) / grid_step_ft) * grid_step_ft
    grid = np.arange(lower, upper + 0.5 * grid_step_ft, grid_step_ft)
    # Pairwise centering subtracts large, close sums; float64 avoids catastrophic
    # cancellation for nearly constant overlap intervals.
    values = np.zeros((len(metadata), len(grid)), dtype=np.float64)
    valid = np.zeros_like(values)
    for index, (tvt, gr) in enumerate(zip(tvt_curves, gr_curves)):
        inside = (grid >= tvt[0]) & (grid <= tvt[-1])
        values[index, inside] = np.interp(grid[inside], tvt, gr)
        valid[index, inside] = 1.0

    overlap_samples = valid @ valid.T
    sum_left = values @ valid.T
    sum_right = sum_left.T
    square_left = (values * values) @ valid.T
    square_right = square_left.T
    product = values @ values.T
    denominator = np.maximum(overlap_samples, 1.0)
    covariance = product - sum_left * sum_right / denominator
    variance_left = square_left - sum_left * sum_left / denominator
    variance_right = square_right - sum_right * sum_right / denominator
    correlation = covariance / np.sqrt(np.maximum(variance_left * variance_right, 1.0e-8))
    correlation = np.clip(correlation, -1.0, 1.0)
    left, right = np.triu_indices(len(metadata), 1)
    return pd.DataFrame(
        {
            "left_index": left,
            "right_index": right,
            "overlap_ft": overlap_samples[left, right] * float(grid_step_ft),
            "correlation": correlation[left, right],
            "score": correlation[left, right],
        }
    )


class UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = np.arange(size, dtype=np.int32)
        self.rank = np.zeros(size, dtype=np.int8)

    def find(self, value: int) -> int:
        root = value
        while self.parent[root] != root:
            root = int(self.parent[root])
        while self.parent[value] != value:
            parent = int(self.parent[value])
            self.parent[value] = root
            value = parent
        return root

    def union(self, left: int, right: int) -> None:
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.rank[left] < self.rank[right]:
            left, right = right, left
        self.parent[right] = left
        if self.rank[left] == self.rank[right]:
            self.rank[left] += 1

    def labels(self) -> np.ndarray:
        roots = np.asarray([self.find(i) for i in range(len(self.parent))])
        return np.unique(roots, return_inverse=True)[1]


def cluster_labels(edges: pd.DataFrame, size: int, votes: int, correlation: float, span: float) -> tuple[np.ndarray, int]:
    selected = edges[
        (edges["votes"] >= votes)
        & (edges["median_correlation"] >= correlation)
        & (edges["span_ft"] >= span)
    ]
    union = UnionFind(size)
    for row in selected.itertuples(index=False):
        union.union(int(row.left_index), int(row.right_index))
    return union.labels(), len(selected)


def cluster_purity(truth: np.ndarray, predicted: np.ndarray) -> float:
    table = pd.crosstab(predicted, truth)
    return float(table.max(axis=1).sum() / max(table.to_numpy().sum(), 1))


def threshold_sweep(edges: pd.DataFrame, metadata: pd.DataFrame, args: argparse.Namespace) -> tuple[pd.DataFrame, np.ndarray]:
    truth = pd.factorize(metadata["k_group"], sort=True)[0]
    rows: list[dict[str, float | int]] = []
    stored: list[np.ndarray] = []
    for votes in (2, 3, 4, 6, 8, 12):
        for correlation in (0.65, 0.75, 0.82, 0.88, 0.92):
            for span in (32.0, 64.0, 128.0, 256.0):
                labels, selected_edges = cluster_labels(
                    edges, len(metadata), votes, correlation, span
                )
                stored.append(labels)
                rows.append(
                    {
                        "votes": votes,
                        "correlation": correlation,
                        "span_ft": span,
                        "selected_edges": selected_edges,
                        "clusters": int(len(np.unique(labels))),
                        "ari": float(adjusted_rand_score(truth, labels)),
                        "nmi": float(normalized_mutual_info_score(truth, labels)),
                        "purity": cluster_purity(truth, labels),
                    }
                )
    sweep = pd.DataFrame(rows)
    distance = (sweep["clusters"] - int(args.target_clusters)).abs()
    chosen = sweep.index[distance == distance.min()]
    # Threshold selection is label-free: among equally close cluster counts,
    # retain the graph with the most evidence rather than the best ARI.
    chosen_index = int(sweep.loc[chosen, "selected_edges"].idxmax())
    return sweep, stored[chosen_index]


def overlap_threshold_sweep(
    edges: pd.DataFrame, metadata: pd.DataFrame, args: argparse.Namespace
) -> tuple[pd.DataFrame, np.ndarray]:
    truth = pd.factorize(metadata["k_group"], sort=True)[0]
    rows: list[dict[str, float | int]] = []
    stored: list[np.ndarray] = []
    thresholds = (0.70, 0.75, 0.80, 0.825, 0.85, 0.875, 0.90, 0.925, 0.95, 0.975, 0.99)
    for overlap_ft in (128.0, 256.0, 384.0, 512.0):
        for correlation in thresholds:
            selected = edges[
                (edges["overlap_ft"] >= overlap_ft)
                & (edges["correlation"] >= correlation)
            ]
            union = UnionFind(len(metadata))
            for row in selected.itertuples(index=False):
                union.union(int(row.left_index), int(row.right_index))
            labels = union.labels()
            stored.append(labels)
            rows.append(
                {
                    "minimum_overlap_ft": overlap_ft,
                    "correlation": correlation,
                    "selected_edges": len(selected),
                    "clusters": int(len(np.unique(labels))),
                    "ari": float(adjusted_rand_score(truth, labels)),
                    "nmi": float(normalized_mutual_info_score(truth, labels)),
                    "purity": cluster_purity(truth, labels),
                }
            )
    sweep = pd.DataFrame(rows)
    distance = (sweep["clusters"] - int(args.target_clusters)).abs()
    candidates = sweep.index[distance == distance.min()]
    chosen_index = int(
        sweep.loc[candidates]
        .sort_values(
            ["correlation", "minimum_overlap_ft", "selected_edges"],
            ascending=[False, True, False],
        )
        .index[0]
    )
    return sweep, stored[chosen_index]


def plot_results(metadata: pd.DataFrame, edges: pd.DataFrame, sweep: pd.DataFrame, labels: np.ndarray, out_dir: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    axes[0].scatter(sweep["clusters"], sweep["ari"], c=sweep["correlation"], s=28, alpha=0.75)
    axes[0].axvline(metadata["k_group"].nunique(), color="black", ls="--", lw=1)
    axes[0].set_xlabel("Composantes prédites")
    axes[0].set_ylabel("ARI contre groupes k")
    axes[0].set_title("Stabilité selon les seuils")

    left_k = metadata.loc[edges["left_index"].to_numpy(int), "k_group"].to_numpy()
    right_k = metadata.loc[edges["right_index"].to_numpy(int), "k_group"].to_numpy()
    same = left_k == right_k
    correlation_bins = np.linspace(-1.0, 1.0, 81)
    axes[1].hist(edges.loc[same, "score"], bins=correlation_bins, alpha=0.65, density=True, label="même k")
    axes[1].hist(edges.loc[~same, "score"], bins=correlation_bins, alpha=0.55, density=True, label="k différent")
    axes[1].set_xlabel("Corrélation sur le chevauchement TVT")
    axes[1].set_title("Séparation des paires")
    axes[1].legend()

    truth = pd.factorize(metadata["k_group"], sort=True)[0]
    table = pd.crosstab(labels, truth).to_numpy()
    order = np.argsort(-table.max(axis=1))
    axes[2].imshow(table[order], aspect="auto", interpolation="nearest", cmap="viridis")
    axes[2].set_xlabel("Groupe k réel")
    axes[2].set_ylabel("Composante d’alignement")
    axes[2].set_title("Matrice de correspondance")
    figure.tight_layout()
    figure.savefig(out_dir / "typewell_family_audit.png", dpi=170)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata, tvt_curves, gr_curves = load_wells(args.data_root, args.max_wells)
    print(f"[typewell-family] wells={len(metadata)}", flush=True)
    edges = absolute_overlap_edges(
        metadata, tvt_curves, gr_curves, float(args.grid_step_ft)
    )
    print(f"[typewell-family] pairwise_overlaps={len(edges)}", flush=True)
    sweep, labels = overlap_threshold_sweep(edges, metadata, args)
    metadata["predicted_family"] = labels
    distance = (sweep["clusters"] - args.target_clusters).abs()
    candidates = sweep.index[distance == distance.min()]
    chosen_index = int(
        sweep.loc[candidates]
        .sort_values(
            ["correlation", "minimum_overlap_ft", "selected_edges"],
            ascending=[False, True, False],
        )
        .index[0]
    )
    chosen_row = sweep.loc[chosen_index]
    truth = pd.factorize(metadata["k_group"], sort=True)[0]
    summary = {
        "wells": len(metadata),
        "pairwise_overlaps": len(edges),
        "true_k_groups": int(metadata["k_group"].nunique()),
        "chosen_threshold": chosen_row.to_dict(),
        "chosen_ari": float(adjusted_rand_score(truth, labels)),
        "chosen_nmi": float(normalized_mutual_info_score(truth, labels)),
        "chosen_purity": cluster_purity(truth, labels),
        "best_posthoc_ari": float(sweep["ari"].max()),
    }
    metadata.to_csv(args.out_dir / "per_well_families.csv", index=False)
    edges.to_csv(args.out_dir / "alignment_edges.csv", index=False)
    sweep.to_csv(args.out_dir / "threshold_sweep.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_results(metadata, edges, sweep, labels, args.out_dir)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
