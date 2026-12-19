#!/usr/bin/env python3
"""Plot fold-0 comparisons between attention v6 and aligned dense-TCN v11."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


V6_COLOR = "#667085"
ALIGNED_COLOR = "#087E5B"
TRUE_COLOR = "#111111"


def load_comparison(v6_dir: Path, aligned_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    v6_summary = pd.read_csv(v6_dir / "summary.csv").rename(
        columns={"rmse_pred": "rmse_v6", "sign_accuracy": "sign_v6"}
    )
    aligned_summary = pd.read_csv(aligned_dir / "summary.csv").rename(
        columns={"rmse_pred": "rmse_aligned", "sign_accuracy": "sign_aligned"}
    )
    summary = v6_summary[["well", "rmse_hold", "rmse_v6", "sign_v6"]].merge(
        aligned_summary[["well", "rmse_aligned", "sign_aligned"]], on="well", validate="one_to_one"
    )
    summary["gain_vs_v6"] = summary["rmse_v6"] - summary["rmse_aligned"]

    v6_predictions = pd.read_csv(v6_dir / "predictions.csv", usecols=["well", "MD", "TVT", "TVT_pred", "TVT_hold"])
    v6_predictions = v6_predictions.rename(columns={"TVT_pred": "TVT_pred_v6"})
    aligned_predictions = pd.read_csv(
        aligned_dir / "predictions.csv", usecols=["well", "MD", "TVT_pred", "DeltaTVT", "DeltaTVT_pred"]
    ).rename(columns={"TVT_pred": "TVT_pred_aligned"})
    predictions = v6_predictions.merge(aligned_predictions, on=["well", "MD"], validate="one_to_one")
    return summary, predictions


def select_cases(summary: pd.DataFrame) -> pd.DataFrame:
    best = summary.nlargest(3, "gain_vs_v6").assign(group="largest improvements")
    worst = summary.nsmallest(3, "gain_vs_v6").assign(group="largest regressions")
    excluded = set(best["well"]) | set(worst["well"])
    available = summary[~summary["well"].isin(excluded)]
    typical_rows = []
    for quantile in (0.25, 0.50, 0.75):
        target = float(summary["gain_vs_v6"].quantile(quantile))
        index = (available["gain_vs_v6"] - target).abs().idxmin()
        typical_rows.append(available.loc[index])
        available = available.drop(index)
    typical = pd.DataFrame(typical_rows).assign(group="representative cases")
    return pd.concat([best, typical, worst], ignore_index=True)


def style_axis(axis: plt.Axes) -> None:
    axis.grid(alpha=0.22, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)


def plot_overview(summary: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))

    limit = float(max(summary["rmse_v6"].max(), summary["rmse_aligned"].max()) * 1.04)
    axes[0, 0].scatter(summary["rmse_v6"], summary["rmse_aligned"], s=24, alpha=0.7, color=ALIGNED_COLOR)
    axes[0, 0].plot([0, limit], [0, limit], color=V6_COLOR, linestyle="--", linewidth=1.2)
    axes[0, 0].set(xlabel="RMSE v6 (ft)", ylabel="RMSE aligned dense-TCN (ft)", xlim=(0, limit), ylim=(0, limit))
    axes[0, 0].set_title("Per-well RMSE")

    gains = summary["gain_vs_v6"]
    axes[0, 1].hist(gains, bins=30, color=ALIGNED_COLOR, alpha=0.82)
    axes[0, 1].axvline(0, color=TRUE_COLOR, linewidth=1)
    axes[0, 1].axvline(gains.mean(), color="#B54708", linestyle="--", label=f"mean {gains.mean():.2f} ft")
    axes[0, 1].axvline(gains.median(), color="#175CD3", linestyle=":", label=f"median {gains.median():.2f} ft")
    axes[0, 1].set(xlabel="RMSE gain over v6 (ft)", ylabel="Wells")
    axes[0, 1].set_title("Paired gain distribution")
    axes[0, 1].legend(frameon=False)

    axes[1, 0].scatter(summary["sign_v6"], summary["sign_aligned"], s=24, alpha=0.7, color=ALIGNED_COLOR)
    axes[1, 0].plot([0, 1], [0, 1], color=V6_COLOR, linestyle="--", linewidth=1.2)
    axes[1, 0].set(xlabel="Slope-sign accuracy v6", ylabel="Slope-sign accuracy aligned", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    axes[1, 0].set_title("Slope-sign accuracy")

    ordered = np.sort(gains.to_numpy())
    axes[1, 1].plot(np.arange(len(ordered)), ordered, color=ALIGNED_COLOR, linewidth=2)
    axes[1, 1].axhline(0, color=TRUE_COLOR, linewidth=1)
    axes[1, 1].fill_between(np.arange(len(ordered)), 0, ordered, where=ordered >= 0, color=ALIGNED_COLOR, alpha=0.18)
    axes[1, 1].fill_between(np.arange(len(ordered)), 0, ordered, where=ordered < 0, color="#D92D20", alpha=0.15)
    axes[1, 1].set(xlabel="Wells sorted by paired gain", ylabel="RMSE gain over v6 (ft)")
    axes[1, 1].set_title(f"Aligned model wins on {(gains > 0).mean():.1%} of wells")

    for axis in axes.flat:
        style_axis(axis)
    fig.suptitle("Aligned dense-TCN baseline: fold 0 OOF", fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_case_panel(cases: pd.DataFrame, predictions: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(17, 11), sharex=False)
    for axis, case in zip(axes.flat, cases.itertuples()):
        data = predictions[predictions["well"].eq(case.well)].sort_values("MD")
        anchor = data["TVT_hold"].iloc[0]
        axis.plot(data["MD"], data["TVT"] - anchor, color=TRUE_COLOR, linewidth=2, label="true")
        axis.plot(data["MD"], data["TVT_pred_v6"] - anchor, color=V6_COLOR, linewidth=1.5, linestyle="--", label="v6")
        axis.plot(data["MD"], data["TVT_pred_aligned"] - anchor, color=ALIGNED_COLOR, linewidth=1.8, label="aligned")
        axis.axhline(0, color="#98A2B3", linewidth=0.8)
        axis.set_title(
            f"{case.well} | v6 {case.rmse_v6:.1f}, aligned {case.rmse_aligned:.1f}\n"
            f"gain {case.gain_vs_v6:+.1f} ft | {case.group}",
            fontsize=10,
        )
        axis.set_xlabel("MD (ft)")
        axis.set_ylabel("Delta TVT (ft)")
        style_axis(axis)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.suptitle("Representative OOF predictions", fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_individual_cases(cases: pd.DataFrame, predictions: pd.DataFrame, output_dir: Path) -> None:
    case_dir = output_dir / "cases"
    case_dir.mkdir(parents=True, exist_ok=True)
    for case in cases.itertuples():
        data = predictions[predictions["well"].eq(case.well)].sort_values("MD")
        anchor = data["TVT_hold"].iloc[0]
        fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
        axes[0].plot(data["MD"], data["TVT"], color=TRUE_COLOR, linewidth=2, label="true TVT")
        axes[0].plot(data["MD"], data["TVT_pred_v6"], color=V6_COLOR, linestyle="--", label=f"v6 RMSE {case.rmse_v6:.2f}")
        axes[0].plot(data["MD"], data["TVT_pred_aligned"], color=ALIGNED_COLOR, label=f"aligned RMSE {case.rmse_aligned:.2f}")
        axes[0].axhline(anchor, color="#98A2B3", linestyle=":", label="anchor")
        axes[0].set_ylabel("TVT (ft)")
        axes[0].legend(frameon=False, ncol=4, fontsize=9)

        axes[1].plot(data["MD"], data["TVT"] - anchor, color=TRUE_COLOR, linewidth=2, label="true")
        axes[1].plot(data["MD"], data["TVT_pred_v6"] - anchor, color=V6_COLOR, linestyle="--", label="v6")
        axes[1].plot(data["MD"], data["TVT_pred_aligned"] - anchor, color=ALIGNED_COLOR, label="aligned")
        axes[1].axhline(0, color="#98A2B3", linewidth=0.8)
        axes[1].set(xlabel="MD (ft)", ylabel="Delta TVT (ft)")
        for axis in axes:
            style_axis(axis)
        fig.suptitle(f"{case.well} | aligned gain over v6 {case.gain_vs_v6:+.2f} ft")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(case_dir / f"{case.well}_v6_vs_aligned.png", dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v6-dir", type=Path, default=Path("outputs/tvt_hierarchical_well_attention_fold0_v6_rbf"))
    parser.add_argument(
        "--aligned-dir", type=Path, default=Path("outputs/tvt_hierarchical_well_attention_aligned_tcn_fold0_v11")
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/tvt_aligned_baseline_figures_fold0"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary, predictions = load_comparison(args.v6_dir, args.aligned_dir)
    cases = select_cases(summary)
    cases.to_csv(args.out_dir / "selected_cases.csv", index=False)
    plot_overview(summary, args.out_dir / "baseline_comparison_overview.png")
    plot_case_panel(cases, predictions, args.out_dir / "representative_predictions.png")
    plot_individual_cases(cases, predictions, args.out_dir)
    print(cases[["well", "group", "rmse_v6", "rmse_aligned", "gain_vs_v6"]].round(3).to_string(index=False))
    print(f"[figures] wrote {args.out_dir}")


if __name__ == "__main__":
    main()
