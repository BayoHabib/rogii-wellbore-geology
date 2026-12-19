#!/usr/bin/env python3
"""Identity and perturbation sanity checks for the neural signal comparator."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from pathlib import Path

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
from models.synthetic_typewell_scenarios import load_scenario_bank  # noqa: E402


def load_typewells(directory: Path, limit: int | None, seed: int) -> list[np.ndarray]:
    paths = sorted(directory.glob("*.npz"))
    rng = np.random.default_rng(seed)
    if limit is not None:
        chosen = rng.choice(len(paths), min(limit, len(paths)), replace=False)
        paths = [paths[int(index)] for index in chosen]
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


def make_pair(signal: torch.Tensor) -> torch.Tensor:
    ones = torch.ones_like(signal)
    return torch.stack([signal, ones], dim=0)


@torch.inference_mode()
def score(model: NeuralSignalComparator, x: torch.Tensor, y: torch.Tensor, device: torch.device) -> float:
    out = model(x[None].to(device), y[None].to(device))
    return float(out["score"].item())


def shifted(signal: torch.Tensor, amount: int) -> torch.Tensor:
    result = torch.roll(signal, shifts=int(amount), dims=0)
    if amount > 0:
        result[:amount] = signal[0]
    elif amount < 0:
        result[amount:] = signal[-1]
    return result


def audit(model: NeuralSignalComparator, dataset: SyntheticSignalPairDataset, device: torch.device, scan: int) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    rng = torch.Generator(device="cpu").manual_seed(71321)
    for index in range(min(int(scan), len(dataset))):
        item = dataset[index]
        observed = item["x"][0].float()
        positive = item["y_positive"][0].float()
        negative = item["y_negative"][0].float()
        x = make_pair(observed)
        identity = make_pair(observed.clone())
        shift4 = make_pair(shifted(observed, 4))
        shift12 = make_pair(shifted(observed, 12))
        noisy = make_pair(observed + 0.20 * torch.randn(observed.shape, generator=rng))
        smooth = make_pair(torch.nn.functional.avg_pool1d(
            torch.nn.functional.pad(observed[None, None], (4, 4), mode="replicate"),
            kernel_size=9,
            stride=1,
        )[0, 0])
        y_positive = make_pair(positive)
        y_negative = make_pair(negative)
        rows.append(
            {
                "index": float(index),
                "identity": score(model, x, identity, device),
                "shift4": score(model, x, shift4, device),
                "shift12": score(model, x, shift12, device),
                "noise020": score(model, x, noisy, device),
                "smooth9": score(model, x, smooth, device),
                "clean": score(model, x, y_positive, device),
                "negative": score(model, x, y_negative, device),
            }
        )
    return rows


def plot_summary(rows: list[dict[str, float]], out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    keys = ["identity", "shift4", "shift12", "noise020", "smooth9", "clean", "negative"]
    values = [np.asarray([row[key] for row in rows], dtype=np.float32) for key in keys]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    axes[0].boxplot(values, labels=keys, showfliers=False)
    axes[0].set_title("Scores par type de comparaison")
    axes[0].set_ylabel("score")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(alpha=0.2)
    identity = values[0]
    for key, vals in zip(keys[1:], values[1:]):
        axes[1].hist(identity - vals, bins=40, alpha=0.55, label=f"id - {key}")
    axes[1].axvline(0.0, color="black", linewidth=0.8)
    axes[1].set_title("Marge du signal contre lui-meme")
    axes[1].set_xlabel("score(identity) - score(autre)")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.savefig(out_dir / "identity_score_distributions.png", dpi=170)
    plt.close(fig)


def write_summary(rows: list[dict[str, float]], out_dir: Path) -> None:
    keys = ["identity", "shift4", "shift12", "noise020", "smooth9", "clean", "negative"]
    identity = np.asarray([row["identity"] for row in rows], dtype=np.float32)
    summary: dict[str, object] = {"scanned_examples": len(rows), "scores": {}, "identity_win_rate": {}}
    for key in keys:
        vals = np.asarray([row[key] for row in rows], dtype=np.float32)
        summary["scores"][key] = {
            "mean": float(vals.mean()),
            "median": float(np.median(vals)),
            "p10": float(np.quantile(vals, 0.10)),
            "p90": float(np.quantile(vals, 0.90)),
        }
        if key != "identity":
            summary["identity_win_rate"][key] = float(np.mean(identity > vals))
            summary["identity_margin_mean_" + key] = float(np.mean(identity - vals))
    (out_dir / "identity_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--typewell-dir", type=Path, default=Path("data/npz/rogii/train"))
    parser.add_argument("--scenario-bank", type=Path, default=Path("data/scenarios/typewell_pretrain_scenarios_v5.npz"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scan", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, config = load_model(args.checkpoint, device)
    seed = int(config.get("seed", 20260721))
    max_typewells = int(config.get("max_typewells", 773))
    window_points = int(config.get("window_points", 256))
    window_length_ft = float(config.get("window_length_ft", 256.0))
    typewells = load_typewells(args.typewell_dir, max_typewells, seed)
    split = min(max(1, int(round(0.8 * len(typewells)))), len(typewells) - 1)
    dataset = SyntheticSignalPairDataset(
        typewells[split:],
        load_scenario_bank(args.scenario_bank),
        int(args.scan),
        window_points,
        window_length_ft,
        seed + 99991,
    )
    rows = audit(model, dataset, device, args.scan)
    if not args.no_plot:
        plot_summary(rows, args.out_dir)
    write_summary(rows, args.out_dir)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    main()
