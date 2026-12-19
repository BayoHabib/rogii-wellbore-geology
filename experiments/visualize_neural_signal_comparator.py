#!/usr/bin/env python3
"""Visual audit for a neural signal comparator checkpoint."""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.neural_signal_comparator import (  # noqa: E402
    NeuralSignalComparator,
    SignalComparatorConfig,
    SyntheticSignalPairDataset,
)
from models.synthetic_typewell_scenarios import FAMILY_NAMES, load_scenario_bank  # noqa: E402


def load_typewells(directory: Path, limit: int | None, seed: int) -> list[np.ndarray]:
    paths = sorted(directory.glob("*.npz"))
    rng = np.random.default_rng(seed)
    if limit is not None:
        paths = [paths[i] for i in rng.choice(len(paths), min(limit, len(paths)), replace=False)]
    result: list[np.ndarray] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            values = np.asarray(archive["t_GR"], dtype=np.float32)
        if len(values) >= 32 and np.isfinite(values).all():
            result.append(values)
    if not result:
        raise RuntimeError(f"no usable Typewell found in {directory}")
    return result


def load_model(checkpoint: Path, device: torch.device) -> tuple[NeuralSignalComparator, dict[str, object]]:
    if sys.platform == "win32":
        pathlib.PosixPath = pathlib.WindowsPath  # type: ignore[misc,assignment]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = NeuralSignalComparator(SignalComparatorConfig())
    model.load_state_dict(payload["model"])
    model.to(device).eval()
    return model, dict(payload.get("config", {}))


def raw_ncc(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    denom = math.sqrt(float(np.sum(a0 * a0) * np.sum(b0 * b0)))
    return float(np.sum(a0 * b0) / max(denom, 1.0e-8))


@torch.inference_mode()
def score_dataset(
    model: NeuralSignalComparator,
    dataset: SyntheticSignalPairDataset,
    device: torch.device,
    scan: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index in range(min(scan, len(dataset))):
        item = dataset[index]
        x = item["x"][None].to(device)
        yp = item["y_positive"][None].to(device)
        yn = item["y_negative"][None].to(device)
        out_pos = model(x, yp)
        out_neg = model(x, yn)
        x_np = item["x"][0].numpy()
        yp_np = item["y_positive"][0].numpy()
        yn_np = item["y_negative"][0].numpy()
        pos_score = float(out_pos["score"].item())
        neg_score = float(out_neg["score"].item())
        rows.append(
            {
                "index": index,
                "family_id": int(item["family_id"].item()),
                "x": x_np,
                "positive": yp_np,
                "negative": yn_np,
                "pos_score": pos_score,
                "neg_score": neg_score,
                "gap": pos_score - neg_score,
                "pos_ncc": raw_ncc(x_np, yp_np),
                "neg_ncc": raw_ncc(x_np, yn_np),
                "pos_corr": out_pos["correlation"][0].detach().cpu().numpy(),
                "neg_corr": out_neg["correlation"][0].detach().cpu().numpy(),
            }
        )
    return rows


def select_cases(rows: list[dict[str, object]], count: int) -> list[dict[str, object]]:
    ordered = sorted(rows, key=lambda row: float(row["gap"]))
    if len(ordered) <= count:
        return ordered
    quantiles = np.linspace(0.0, 1.0, count)
    indices = sorted(set(int(round(q * (len(ordered) - 1))) for q in quantiles))
    return [ordered[index] for index in indices]


def plot_cases(cases: list[dict[str, object]], out_path: Path) -> None:
    rows = len(cases)
    fig, axes = plt.subplots(rows, 2, figsize=(14, max(2.2 * rows, 4.0)), squeeze=False)
    x_axis = None
    for row_index, case in enumerate(cases):
        observed = np.asarray(case["x"])
        positive = np.asarray(case["positive"])
        negative = np.asarray(case["negative"])
        if x_axis is None:
            x_axis = np.arange(len(observed))
        ax = axes[row_index, 0]
        ax.plot(x_axis, observed, color="black", linewidth=1.2, label="GR observe")
        ax.plot(x_axis, positive, color="#1f77b4", linewidth=1.1, label="GR clean positif")
        ax.plot(x_axis, negative, color="#d62728", linewidth=0.9, alpha=0.85, label="GR negatif")
        family = FAMILY_NAMES[int(case["family_id"])]
        ax.set_title(
            f"idx={case['index']} {family} | gap={float(case['gap']):.3f} "
            f"| s+={float(case['pos_score']):.2f} s-={float(case['neg_score']):.2f} "
            f"| NCC+={float(case['pos_ncc']):.2f} NCC-={float(case['neg_ncc']):.2f}",
            fontsize=9,
        )
        ax.grid(alpha=0.2)
        if row_index == 0:
            ax.legend(loc="upper right", fontsize=8, ncol=3)

        ax = axes[row_index, 1]
        shifts = np.arange(len(np.asarray(case["pos_corr"]))) - (len(np.asarray(case["pos_corr"])) // 2)
        ax.plot(shifts, case["pos_corr"], color="#1f77b4", linewidth=1.1, label="corr positif")
        ax.plot(shifts, case["neg_corr"], color="#d62728", linewidth=1.1, label="corr negatif")
        ax.axvline(0, color="black", linewidth=0.7, alpha=0.35)
        ax.set_title("Correlation apprise par shift", fontsize=9)
        ax.grid(alpha=0.2)
        if row_index == 0:
            ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_histogram(rows: list[dict[str, object]], out_path: Path) -> None:
    gaps = np.asarray([float(row["gap"]) for row in rows], dtype=np.float32)
    pos_ncc = np.asarray([float(row["pos_ncc"]) for row in rows], dtype=np.float32)
    neg_ncc = np.asarray([float(row["neg_ncc"]) for row in rows], dtype=np.float32)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(gaps, bins=40, color="#4c78a8", alpha=0.85)
    axes[0].axvline(0.0, color="black", linewidth=0.9)
    axes[0].set_title("Distribution du score gap")
    axes[0].set_xlabel("score positif - score negatif")
    axes[0].grid(alpha=0.2)
    axes[1].scatter(pos_ncc - neg_ncc, gaps, s=12, alpha=0.55, color="#f58518")
    axes[1].axhline(0.0, color="black", linewidth=0.9)
    axes[1].axvline(0.0, color="black", linewidth=0.9)
    axes[1].set_title("Gap appris vs ecart NCC brut")
    axes[1].set_xlabel("NCC positif - NCC negatif")
    axes[1].set_ylabel("score gap")
    axes[1].grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def write_summary(rows: list[dict[str, object]], out_path: Path) -> None:
    gaps = np.asarray([float(row["gap"]) for row in rows], dtype=np.float32)
    pos_ncc = np.asarray([float(row["pos_ncc"]) for row in rows], dtype=np.float32)
    neg_ncc = np.asarray([float(row["neg_ncc"]) for row in rows], dtype=np.float32)
    lines = [
        "# Neural Signal Comparator Visual Audit",
        "",
        f"scanned_examples: {len(rows)}",
        f"gap_mean: {float(gaps.mean()):.6f}",
        f"gap_median: {float(np.median(gaps)):.6f}",
        f"gap_p10: {float(np.quantile(gaps, 0.10)):.6f}",
        f"gap_p90: {float(np.quantile(gaps, 0.90)):.6f}",
        f"gap_negative_fraction: {float(np.mean(gaps <= 0.0)):.6f}",
        f"positive_ncc_mean: {float(pos_ncc.mean()):.6f}",
        f"negative_ncc_mean: {float(neg_ncc.mean()):.6f}",
        "",
        "A negative gap means the model prefers the hard negative over the clean target.",
    ]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--typewell-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--scenario-bank", type=Path, default=Path("data/scenarios/typewell_pretrain_scenarios_v5.npz"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scan", type=int, default=512)
    parser.add_argument("--cases", type=int, default=12)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--max-typewells", type=int, default=773)
    parser.add_argument("--window-points", type=int, default=256)
    parser.add_argument("--window-length-ft", type=float, default=256.0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, config = load_model(args.checkpoint, device)
    seed = int(config.get("seed", args.seed))
    max_typewells = int(config.get("max_typewells", args.max_typewells))
    window_points = int(config.get("window_points", args.window_points))
    window_length_ft = float(config.get("window_length_ft", args.window_length_ft))
    bank = load_scenario_bank(args.scenario_bank)
    typewells = load_typewells(args.typewell_dir, max_typewells, seed)
    split = max(1, int(round(0.8 * len(typewells))))
    split = min(split, len(typewells) - 1)
    dataset = SyntheticSignalPairDataset(
        typewells[split:],
        bank,
        max(args.scan, args.cases),
        window_points,
        window_length_ft,
        seed + 99991,
    )
    rows = score_dataset(model, dataset, device, args.scan)
    cases = select_cases(rows, args.cases)
    plot_cases(cases, args.out_dir / "signal_comparator_cases.png")
    plot_histogram(rows, args.out_dir / "signal_comparator_score_hist.png")
    write_summary(rows, args.out_dir / "summary.md")
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
