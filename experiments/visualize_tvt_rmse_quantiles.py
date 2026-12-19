#!/usr/bin/env python3
"""Visualize real-well TVT predictions selected by per-well RMSE quantile."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_quantiles(value: str) -> list[float]:
    quantiles = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not quantiles or any(item < 0.0 or item > 1.0 for item in quantiles):
        raise argparse.ArgumentTypeError("quantiles must lie in [0, 1]")
    return quantiles


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"no rows in {path}")
    return rows


def select_quantiles(
    rows: list[dict[str, str]], quantiles: list[float]
) -> list[tuple[float, float, dict[str, str]]]:
    rmse = np.asarray([float(row["tvt_rmse"]) for row in rows], dtype=np.float64)
    selected: list[tuple[float, float, dict[str, str]]] = []
    used: set[int] = set()
    for quantile in quantiles:
        target = float(np.quantile(rmse, quantile))
        order = np.argsort(np.abs(rmse - target), kind="stable")
        index = next((int(item) for item in order if int(item) not in used), int(order[0]))
        used.add(index)
        selected.append((quantile, target, rows[index]))
    return selected


def anchor_md(data: np.lib.npyio.NpzFile) -> float:
    visible = data["visible_mask"].astype(bool)
    md = data["md"]
    return float(md[np.flatnonzero(visible)[-1]]) if np.any(visible) else float(md[0])


def plot_distribution(
    rows: list[dict[str, str]],
    selected: list[tuple[float, float, dict[str, str]]],
    output: Path,
) -> None:
    rmse = np.asarray([float(row["tvt_rmse"]) for row in rows], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(11, 5.5), constrained_layout=True)
    ax.hist(rmse, bins=28, color="#d7dde5", edgecolor="white", linewidth=0.7)
    colors = plt.cm.viridis(np.linspace(0.08, 0.92, len(selected)))
    for color, (quantile, target, row) in zip(colors, selected):
        value = float(row["tvt_rmse"])
        ax.axvline(value, color=color, linewidth=1.7)
        ax.text(
            value,
            ax.get_ylim()[1] * 0.96,
            f"Q{quantile:.2f}\n{value:.1f} ft",
            color=color,
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
        )
    ax.set_xlabel("RMSE TVT par puits (ft)")
    ax.set_ylabel("Nombre de puits")
    ax.set_title(f"Distribution des erreurs et cas selectionnes (n={len(rows)})")
    ax.grid(axis="y", color="0.9", linewidth=0.8)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_tvt_panel(
    selected: list[tuple[float, float, dict[str, str]]], prediction_dir: Path, output: Path
) -> None:
    columns = 2
    rows_count = int(np.ceil(len(selected) / columns))
    fig, axes = plt.subplots(rows_count, columns, figsize=(15, 3.7 * rows_count))
    axes = np.atleast_1d(axes).reshape(-1)
    for ax, (quantile, target, row) in zip(axes, selected):
        with np.load(prediction_dir / f"{row['well_id']}.npz") as data:
            md = data["md"]
            true_tvt = data["true_tvt"]
            pred_tvt = data["pred_tvt"]
            future = data["future_mask"].astype(bool)
            anchor = anchor_md(data)
        ax.plot(md, true_tvt, color="black", linewidth=1.5, label="TVT vrai")
        ax.plot(md, pred_tvt, color="#d92353", linewidth=1.2, label="TVT predit")
        ax.fill_between(
            md,
            true_tvt,
            pred_tvt,
            where=future,
            color="#f2a3b6",
            alpha=0.35,
            linewidth=0,
            label="erreur future",
        )
        ax.axvline(anchor, color="#2563b8", linestyle="--", linewidth=1.0, label="anchor")
        ax.set_title(
            f"Q{quantile:.2f} | {row['well_id']} | RMSE={float(row['tvt_rmse']):.2f} ft | "
            f"biais={float(row['tvt_bias']):+.2f} ft",
            fontsize=10,
        )
        ax.set_xlabel("MD (ft)")
        ax.set_ylabel("TVT (ft)")
        ax.grid(color="0.92", linewidth=0.7)
    for ax in axes[len(selected) :]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=4, frameon=False
    )
    fig.suptitle("Predictions TVT stratifiees par quantile de RMSE", fontsize=15, y=0.992)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.045, top=0.96, hspace=0.42, wspace=0.14)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_signal_panel(
    selected: list[tuple[float, float, dict[str, str]]], prediction_dir: Path, output: Path
) -> None:
    columns = 2
    rows_count = int(np.ceil(len(selected) / columns))
    fig, axes = plt.subplots(rows_count, columns, figsize=(15, 3.5 * rows_count))
    axes = np.atleast_1d(axes).reshape(-1)
    for ax, (quantile, target, row) in zip(axes, selected):
        with np.load(prediction_dir / f"{row['well_id']}.npz") as data:
            md = data["md"]
            anchor = anchor_md(data)
            h_gr = data["h_gr"]
            oracle_gr = data["oracle_gr"]
            pred_gr = data["pred_gr"]
        ax.plot(md, h_gr, color="0.55", linewidth=0.8, label="GR_h reel")
        ax.plot(md, oracle_gr, color="#2563b8", linewidth=1.1, label="Typewell au TVT vrai")
        ax.plot(md, pred_gr, color="#d92353", linewidth=1.0, label="Typewell reconstruit")
        ax.axvline(anchor, color="#111827", linestyle="--", linewidth=0.9)
        ax.set_title(
            f"Q{quantile:.2f} | {row['well_id']} | TVT RMSE={float(row['tvt_rmse']):.2f} ft | "
            f"GR RMSE={float(row['reconstruction_rmse']):.3f}",
            fontsize=10,
        )
        ax.set_xlabel("MD (ft)")
        ax.set_ylabel("GR robuste normalise")
        ax.grid(color="0.92", linewidth=0.7)
    for ax in axes[len(selected) :]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=3, frameon=False
    )
    fig.suptitle("Qualite de reconstruction du signal aux memes quantiles", fontsize=15, y=0.992)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.045, top=0.96, hspace=0.42, wspace=0.14)
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--quantiles", type=parse_quantiles, default=parse_quantiles("0,0.1,0.25,0.5,0.75,0.9,0.95,1")
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.metrics)
    selected = select_quantiles(rows, args.quantiles)
    with (args.out_dir / "selected_quantiles.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["quantile", "target_rmse", *rows[0].keys()]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for quantile, target, row in selected:
            writer.writerow({"quantile": quantile, "target_rmse": target, **row})
    plot_distribution(rows, selected, args.out_dir / "rmse_distribution.png")
    plot_tvt_panel(selected, args.prediction_dir, args.out_dir / "tvt_by_rmse_quantile.png")
    plot_signal_panel(selected, args.prediction_dir, args.out_dir / "signals_by_rmse_quantile.png")
    print(args.out_dir)


if __name__ == "__main__":
    main()
