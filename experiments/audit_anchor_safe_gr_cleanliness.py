#!/usr/bin/env python3
"""Audit inference-safe GR properties that distinguish anchor-safe wells."""

from __future__ import annotations

import argparse
import hashlib
import json
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/anchor_safe_gr_cleanliness_audit"
    jobs: int = 12
    max_wells: int = 0
    grid_step_ft: float = 2.0
    smoothing_ft: float = 4.0
    copy_window_ft: float = 100.0
    copy_stride_ft: float = 20.0
    maximum_visible_windows: int = 64
    maximum_future_windows: int = 96
    anchor_safe_rmse_ft: float = 8.0
    n_folds: int = 5
    seed: int = 20260722


FEATURES = [
    "noise_ratio_visible",
    "noise_ratio_future",
    "stability_4_8_future",
    "stability_8_24_future",
    "stability_24_64_future",
    "spectral_entropy_visible",
    "spectral_entropy_future",
    "autocorr_4ft_future",
    "autocorr_16ft_future",
    "autocorr_64ft_future",
    "copy_direct_corr_median",
    "copy_direct_corr_p10",
    "copy_reverse_corr_median",
    "copy_best_orientation_corr_median",
    "copy_best_orientation_corr_p10",
    "copy_coverage_corr_0p8",
    "copy_coverage_corr_0p9",
    "copy_direct_minus_reverse_median",
    "copy_top1_top2_margin_median",
    "visible_recurrence_corr_median",
    "future_recurrence_corr_median",
]


def robust_mad(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    center = np.median(values)
    return float(1.4826 * np.median(np.abs(values - center)))


def finite_fill(axis: np.ndarray, values: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(axis) & np.isfinite(values)
    if finite.sum() < 2:
        raise ValueError("signal has fewer than two finite samples")
    return np.interp(axis, axis[finite], values[finite]).astype(np.float64)


def smooth(values: np.ndarray, width_ft: float, step_ft: float) -> np.ndarray:
    rows = max(1, int(round(float(width_ft) / float(step_ft))))
    return uniform_filter1d(values, size=rows, mode="nearest") if rows > 1 else values.copy()


def spectral_entropy(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    if values.size < 16:
        return float("nan")
    centered = values - np.mean(values)
    spectrum = np.abs(np.fft.rfft(centered))[1:] ** 2
    total = float(spectrum.sum())
    if total <= 1.0e-12 or spectrum.size < 2:
        return 0.0
    probability = spectrum / total
    return float(-np.sum(probability * np.log(probability + 1.0e-12)) / np.log(len(probability)))


def autocorrelation(values: np.ndarray, lag_rows: int) -> float:
    values = np.asarray(values, dtype=np.float64)
    lag_rows = max(1, int(lag_rows))
    if values.size <= lag_rows + 8:
        return float("nan")
    left = values[:-lag_rows] - np.mean(values[:-lag_rows])
    right = values[lag_rows:] - np.mean(values[lag_rows:])
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 1.0e-10 else 0.0


def typewell_digest(tvt: np.ndarray, gr: np.ndarray) -> str:
    digest = hashlib.sha1()
    for values in (tvt, gr):
        array = np.ascontiguousarray(values)
        digest.update(str(array.shape).encode("ascii"))
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def bounded_indices(indices: np.ndarray, maximum: int) -> np.ndarray:
    if indices.size <= maximum:
        return indices
    positions = np.linspace(0, indices.size - 1, int(maximum))
    return indices[np.rint(positions).astype(np.int64)]


def standardized_windows(
    signal: np.ndarray,
    centers: np.ndarray,
    half_window: int,
) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.arange(-half_window, half_window + 1)
    matrix = signal[centers[:, None] + offsets[None, :]]
    matrix = matrix - matrix.mean(axis=1, keepdims=True)
    scale = matrix.std(axis=1, keepdims=True)
    valid = scale[:, 0] > 1.0e-6
    matrix = matrix[valid] / scale[valid]
    return matrix.astype(np.float32), centers[valid]


def nonlocal_recurrence(windows: np.ndarray, centers: np.ndarray, exclusion_rows: int) -> float:
    if len(windows) < 3:
        return float("nan")
    correlation = windows @ windows.T / windows.shape[1]
    allowed = np.abs(centers[:, None] - centers[None, :]) > exclusion_rows
    correlation = np.where(allowed, correlation, -np.inf)
    best = np.max(correlation, axis=1)
    best = best[np.isfinite(best)]
    return float(np.median(best)) if best.size else float("nan")


def copy_metrics(
    signal: np.ndarray,
    visible_end: int,
    window_rows: int,
    stride_rows: int,
    maximum_visible: int,
    maximum_future: int,
) -> dict[str, float]:
    half = window_rows // 2
    visible_centers = np.arange(half, visible_end - half + 1, stride_rows, dtype=np.int64)
    future_centers = np.arange(
        visible_end + half + 1, len(signal) - half, stride_rows, dtype=np.int64
    )
    visible_centers = bounded_indices(visible_centers, maximum_visible)
    future_centers = bounded_indices(future_centers, maximum_future)
    if visible_centers.size < 3 or future_centers.size < 3:
        return {name: float("nan") for name in FEATURES if name.startswith("copy_")} | {
            "visible_recurrence_corr_median": float("nan"),
            "future_recurrence_corr_median": float("nan"),
        }
    visible_windows, visible_centers = standardized_windows(signal, visible_centers, half)
    future_windows, future_centers = standardized_windows(signal, future_centers, half)
    if len(visible_windows) < 3 or len(future_windows) < 3:
        return {name: float("nan") for name in FEATURES if name.startswith("copy_")} | {
            "visible_recurrence_corr_median": float("nan"),
            "future_recurrence_corr_median": float("nan"),
        }
    direct = future_windows @ visible_windows.T / visible_windows.shape[1]
    reverse = future_windows @ visible_windows[:, ::-1].T / visible_windows.shape[1]
    direct_best = np.max(direct, axis=1)
    reverse_best = np.max(reverse, axis=1)
    best = np.maximum(direct_best, reverse_best)
    top_two = np.partition(direct, kth=max(0, direct.shape[1] - 2), axis=1)[:, -2:]
    margin = top_two[:, 1] - top_two[:, 0]
    return {
        "copy_direct_corr_median": float(np.median(direct_best)),
        "copy_direct_corr_p10": float(np.quantile(direct_best, 0.10)),
        "copy_reverse_corr_median": float(np.median(reverse_best)),
        "copy_best_orientation_corr_median": float(np.median(best)),
        "copy_best_orientation_corr_p10": float(np.quantile(best, 0.10)),
        "copy_coverage_corr_0p8": float(np.mean(best >= 0.80)),
        "copy_coverage_corr_0p9": float(np.mean(best >= 0.90)),
        "copy_direct_minus_reverse_median": float(np.median(direct_best - reverse_best)),
        "copy_top1_top2_margin_median": float(np.median(margin)),
        "visible_recurrence_corr_median": nonlocal_recurrence(
            visible_windows, visible_centers, window_rows
        ),
        "future_recurrence_corr_median": nonlocal_recurrence(
            future_windows, future_centers, window_rows
        ),
    }


def process_file(path_string: str, config_values: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    cfg = Config(**config_values)
    try:
        path = Path(path_string)
        with np.load(path) as archive:
            md_native = np.asarray(archive["h_MD"], dtype=np.float64)
            gr_native = finite_fill(md_native, archive["h_GR"])
            tvt_native = np.asarray(archive["h_TVT"], dtype=np.float64)
            tvt_input = np.asarray(archive["h_TVT_input"], dtype=np.float64)
            visible_native = np.asarray(archive["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input)
            typewell_group = typewell_digest(archive["t_TVT"], archive["t_GR"])
            well = str(archive["well_id"]) if "well_id" in archive.files else path.stem
        anchor_native = int(np.flatnonzero(visible_native)[-1])
        anchor_md = float(md_native[anchor_native])
        anchor_tvt = float(tvt_input[anchor_native])
        hidden_native = np.arange(len(md_native)) > anchor_native
        hidden_native &= np.isfinite(tvt_native)
        if hidden_native.sum() < 20:
            return None, "not enough hidden TVT rows"
        anchor_rmse = float(np.sqrt(np.mean((tvt_native[hidden_native] - anchor_tvt) ** 2)))

        grid = np.arange(md_native[0], md_native[-1] + 0.5 * cfg.grid_step_ft, cfg.grid_step_ft)
        gr = np.interp(grid, md_native, gr_native)
        visible_end = int(np.searchsorted(grid, anchor_md, side="right") - 1)
        if visible_end < 64 or len(grid) - visible_end < 64:
            return None, "insufficient physical support around anchor"
        visible = slice(0, visible_end + 1)
        future = slice(visible_end + 1, len(grid))
        smooth4 = smooth(gr, cfg.smoothing_ft, cfg.grid_step_ft)
        smooth8 = smooth(gr, 8.0, cfg.grid_step_ft)
        smooth24 = smooth(gr, 24.0, cfg.grid_step_ft)
        smooth64 = smooth(gr, 64.0, cfg.grid_step_ft)

        def noise_ratio(region: slice) -> float:
            return robust_mad((gr - smooth4)[region]) / max(robust_mad(smooth4[region]), 1.0e-6)

        def stability(left: np.ndarray, right: np.ndarray) -> float:
            return robust_mad((left - right)[future]) / max(robust_mad(left[future]), 1.0e-6)

        window_rows = max(15, int(round(cfg.copy_window_ft / cfg.grid_step_ft)))
        if window_rows % 2 == 0:
            window_rows += 1
        stride_rows = max(1, int(round(cfg.copy_stride_ft / cfg.grid_step_ft)))
        copies = copy_metrics(
            smooth4,
            visible_end,
            window_rows,
            stride_rows,
            cfg.maximum_visible_windows,
            cfg.maximum_future_windows,
        )
        row: dict[str, Any] = {
            "well": well,
            "typewell_group": typewell_group,
            "anchor_md": anchor_md,
            "future_md_span": float(md_native[-1] - anchor_md),
            "anchor_rmse": anchor_rmse,
            "anchor_safe": int(anchor_rmse <= cfg.anchor_safe_rmse_ft),
            "noise_ratio_visible": noise_ratio(visible),
            "noise_ratio_future": noise_ratio(future),
            "stability_4_8_future": stability(smooth4, smooth8),
            "stability_8_24_future": stability(smooth8, smooth24),
            "stability_24_64_future": stability(smooth24, smooth64),
            "spectral_entropy_visible": spectral_entropy(smooth4[visible]),
            "spectral_entropy_future": spectral_entropy(smooth4[future]),
            "autocorr_4ft_future": autocorrelation(smooth4[future], round(4.0 / cfg.grid_step_ft)),
            "autocorr_16ft_future": autocorrelation(smooth4[future], round(16.0 / cfg.grid_step_ft)),
            "autocorr_64ft_future": autocorrelation(smooth4[future], round(64.0 / cfg.grid_step_ft)),
            **copies,
        }
        return row, None
    except Exception:
        return None, traceback.format_exc()


def univariate_audit(frame: pd.DataFrame) -> pd.DataFrame:
    target = frame["anchor_safe"].to_numpy(np.int64)
    rows = []
    for feature in FEATURES:
        values = pd.to_numeric(frame[feature], errors="coerce").to_numpy(np.float64)
        finite = np.isfinite(values)
        auc = roc_auc_score(target[finite], values[finite]) if finite.sum() else float("nan")
        direction = 1 if auc >= 0.5 else -1
        rows.append(
            {
                "feature": feature,
                "auc": float(auc),
                "separation_auc": float(max(auc, 1.0 - auc)),
                "anchor_safe_direction": direction,
                "spearman_anchor_rmse": float(
                    pd.Series(values).corr(frame["anchor_rmse"], method="spearman")
                ),
                "finite_fraction": float(finite.mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("separation_auc", ascending=False)


def grouped_oof_probe(frame: pd.DataFrame, cfg: Config) -> tuple[np.ndarray, pd.DataFrame]:
    x = frame[FEATURES].to_numpy(np.float64)
    y = frame["anchor_safe"].to_numpy(np.int64)
    groups = frame["typewell_group"].to_numpy()
    splits = min(cfg.n_folds, len(np.unique(groups)))
    prediction = np.full(len(frame), np.nan, dtype=np.float64)
    fold_rows = []
    splitter = GroupKFold(n_splits=splits)
    for fold, (train, validation) in enumerate(splitter.split(x, y, groups)):
        model = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced", random_state=cfg.seed),
        )
        model.fit(x[train], y[train])
        prediction[validation] = model.predict_proba(x[validation])[:, 1]
        fold_rows.append(
            {
                "fold": fold,
                "n_validation": int(len(validation)),
                "prevalence": float(y[validation].mean()),
                "auc": float(roc_auc_score(y[validation], prediction[validation])),
            }
        )
    return prediction, pd.DataFrame(fold_rows)


def coverage_metrics(frame: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    order = np.argsort(-prediction)
    rows = []
    for coverage in (0.10, 0.20, 0.30):
        count = max(1, int(round(coverage * len(frame))))
        selected = order[:count]
        rows.append(
            {
                "coverage": coverage,
                "n": count,
                "precision_anchor_safe": float(frame["anchor_safe"].to_numpy()[selected].mean()),
                "anchor_rmse": float(np.sqrt(np.mean(frame["anchor_rmse"].to_numpy()[selected] ** 2))),
                "median_anchor_rmse": float(np.median(frame["anchor_rmse"].to_numpy()[selected])),
            }
        )
    return pd.DataFrame(rows)


def save_figures(frame: pd.DataFrame, features: pd.DataFrame, coverage: pd.DataFrame, out_dir: Path) -> None:
    top = features.head(6)["feature"].tolist()
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), constrained_layout=True)
    for ax, feature in zip(axes.ravel(), top):
        safe = frame.loc[frame["anchor_safe"] == 1, feature].dropna()
        dynamic = frame.loc[frame["anchor_safe"] == 0, feature].dropna()
        ax.boxplot([safe, dynamic], tick_labels=["anchor-safe", "dynamic"], showfliers=False)
        ax.set_title(feature)
        ax.grid(axis="y", alpha=0.2)
    fig.savefig(out_dir / "top_feature_distributions.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    ordered = features.sort_values("separation_auc").tail(15)
    axes[0].barh(ordered["feature"], ordered["separation_auc"], color="0.3")
    axes[0].axvline(0.5, color="tab:red", linewidth=1)
    axes[0].set_xlabel("univariate separation AUC")
    axes[0].grid(axis="x", alpha=0.2)
    axes[1].plot(coverage["coverage"], coverage["precision_anchor_safe"], marker="o", label="precision")
    axes[1].axhline(frame["anchor_safe"].mean(), color="0.4", linestyle="--", label="prevalence")
    axes[1].set_xlabel("coverage")
    axes[1].set_ylabel("anchor-safe precision")
    axes[1].set_ylim(0, 1)
    axes[1].grid(alpha=0.2)
    axes[1].legend()
    fig.savefig(out_dir / "feature_auc_and_oof_coverage.png", dpi=170)
    plt.close(fig)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(cfg.data_dir).glob("*.npz"))
    if cfg.max_wells > 0:
        files = files[: cfg.max_wells]
    rows: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=max(1, cfg.jobs)) as executor:
        futures = {
            executor.submit(process_file, str(path), asdict(cfg)): path for path in files
        }
        for completed, future in enumerate(as_completed(futures), 1):
            row, error = future.result()
            if row is not None:
                rows.append(row)
            if error is not None:
                errors[futures[future].stem] = error
            if completed % 50 == 0:
                print(f"[clean-gr] {completed}/{len(files)} rows={len(rows)} errors={len(errors)}", flush=True)
    frame = pd.DataFrame(rows).sort_values("well").reset_index(drop=True)
    if frame.empty or frame["anchor_safe"].nunique() < 2:
        raise RuntimeError("audit requires both anchor-safe and dynamic wells")
    feature_audit = univariate_audit(frame)
    prediction, folds = grouped_oof_probe(frame, cfg)
    frame["oof_anchor_safe_probability"] = prediction
    coverage = coverage_metrics(frame, prediction)
    frame.to_csv(out_dir / "per_well_metrics.csv", index=False)
    feature_audit.to_csv(out_dir / "univariate_feature_audit.csv", index=False)
    folds.to_csv(out_dir / "grouped_oof_folds.csv", index=False)
    coverage.to_csv(out_dir / "oof_coverage_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2))
    save_figures(frame, feature_audit, coverage, out_dir)
    summary = {
        "config": asdict(cfg),
        "n_wells": int(len(frame)),
        "n_errors": int(len(errors)),
        "n_typewell_groups": int(frame["typewell_group"].nunique()),
        "anchor_safe_prevalence": float(frame["anchor_safe"].mean()),
        "grouped_oof_auc": float(roc_auc_score(frame["anchor_safe"], prediction)),
        "top_univariate_features": feature_audit.head(10).to_dict(orient="records"),
        "coverage": coverage.to_dict(orient="records"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    report = [
        "# Anchor-Safe GR Cleanliness Audit",
        "",
        "All descriptors use GR and MD available at inference. Hidden TVT is used only for the audit label.",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps({k: v for k, v in summary.items() if k != "top_univariate_features"}, indent=2),
        "```",
        "",
        "## Top Atomic Features",
        "",
        "```csv",
        feature_audit.head(12).to_csv(index=False),
        "```",
        "",
        "## OOF Coverage",
        "",
        "```csv",
        coverage.to_csv(index=False),
        "```",
    ]
    (out_dir / "report.md").write_text("\n".join(report))
    print("\n".join(report), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name, value in asdict(Config()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    run(Config(**vars(parser.parse_args())))


if __name__ == "__main__":
    main()
