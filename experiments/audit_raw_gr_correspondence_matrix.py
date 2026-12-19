"""Build raw GR correspondence matrices without learned embeddings.

This is an audit tool for v24-style dense alignment.  It deliberately avoids
the neural encoder and constructs MD x TVT score matrices from explicit GR
rules:

1. point:      pointwise robust-z GR amplitude agreement.
2. patch_corr: local robust-z patch correlation around each MD/TVT center.

The goal is not to create a final expert.  It is to expose what signal exists
in the raw horizontal/typewell GR correspondence before the model learns a
representation.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v24_dense_gr_typewell_alignment import finite_interp, load_index, nearest_interp, robust_z  # noqa: E402


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/audit_raw_gr_correspondence_matrix"
    n_md: int = 512
    n_tvt: int = 512
    max_wells: int = 24
    diagnostic_wells: int = 8
    patch_points: int = 65
    md_window_ft: float = 180.0
    tvt_window_ft: float = 80.0
    min_patch_valid: float = 0.65
    softmax_temperature: float = 0.20
    use_derivative: bool = True
    derivative_weight: float = 0.35
    anchor_boost: float = 0.0
    anchor_sigma_bins: float = 2.0


def fill_nan_1d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.arange(len(y), dtype=float)
    out = finite_interp(x, x, y)
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(y), dtype=np.float32)
    out[: int(finite[0])] = out[int(finite[0])]
    out[int(finite[-1]) + 1 :] = out[int(finite[-1])]
    return out.astype(np.float32)


def nearest_bool(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return nearest_interp(x_new, x, np.asarray(y, dtype=np.float32), fill=0.0).astype(np.float32) > 0.5


def load_resampled_case(path: Path, cfg: CFG) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        well_id = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_row_index = z["h_row_index"].astype(float)
        h_md = z["h_MD"].astype(float)
        h_gr = z["h_GR"].astype(float)
        h_tvt = z["h_TVT"].astype(float) if "h_TVT" in z.files else np.full(len(h_md), np.nan)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt = z["t_TVT"].astype(float)
        t_gr = z["t_GR"].astype(float)

    src = np.arange(len(h_md), dtype=float)
    row_pos = np.linspace(0, len(h_md) - 1, int(cfg.n_md), dtype=np.float32)
    md = finite_interp(row_pos, src, h_md)
    row_index = np.rint(finite_interp(row_pos, src, h_row_index, fill=0)).astype(np.int64)
    h_gr_s = finite_interp(row_pos, src, h_gr)
    h_valid = np.isfinite(h_gr_s).astype(np.float32)
    h_gr_f = fill_nan_1d(h_gr_s)
    tvt_true = finite_interp(row_pos, src, h_tvt)
    tvt_input = finite_interp(row_pos, src, h_tvt_input)
    eval_mask = nearest_bool(row_pos, src, h_eval_mask)

    t_finite = np.isfinite(t_tvt) & np.isfinite(t_gr)
    if int(t_finite.sum()) < 2:
        raise ValueError(f"{well_id}: not enough finite typewell samples")
    order = np.argsort(t_tvt[t_finite])
    t_axis = t_tvt[t_finite][order]
    t_signal = t_gr[t_finite][order]
    keep = np.concatenate([[True], np.diff(t_axis) > 1e-9])
    t_axis = t_axis[keep]
    t_signal = t_signal[keep]
    if len(t_axis) < 2:
        raise ValueError(f"{well_id}: not enough unique typewell TVT samples")

    tvt_grid = np.linspace(float(t_axis[0]), float(t_axis[-1]), int(cfg.n_tvt), dtype=np.float32)
    t_gr_s = finite_interp(tvt_grid, t_axis, t_signal)
    t_valid = np.isfinite(t_gr_s).astype(np.float32)
    t_gr_f = fill_nan_1d(t_gr_s)

    return {
        "well_id": well_id,
        "row_index": row_index,
        "md": md.astype(np.float32),
        "h_gr": h_gr_f.astype(np.float32),
        "h_valid": h_valid.astype(np.float32),
        "tvt_true": tvt_true.astype(np.float32),
        "tvt_input": tvt_input.astype(np.float32),
        "eval_mask": eval_mask.astype(bool),
        "tvt_grid": tvt_grid.astype(np.float32),
        "t_gr": t_gr_f.astype(np.float32),
        "t_valid": t_valid.astype(np.float32),
    }


def sample_patches(
    axis: np.ndarray,
    signal: np.ndarray,
    valid: np.ndarray,
    centers: np.ndarray,
    window_ft: float,
    patch_points: int,
) -> tuple[np.ndarray, np.ndarray]:
    rel = np.linspace(-0.5 * float(window_ft), 0.5 * float(window_ft), int(patch_points), dtype=np.float32)
    patches = np.empty((len(centers), int(patch_points)), dtype=np.float32)
    valid_patches = np.empty_like(patches)
    for i, center in enumerate(centers.astype(float)):
        x = center + rel
        patches[i] = finite_interp(x, axis, signal)
        valid_patches[i] = finite_interp(x, axis, valid, fill=0.0)
    valid_frac = np.nanmean(valid_patches > 0.5, axis=1).astype(np.float32)
    return patches, valid_frac


def robust_patch_descriptor(patches: np.ndarray, use_derivative: bool, derivative_weight: float) -> np.ndarray:
    patches = np.asarray(patches, dtype=np.float32)
    med = np.nanmedian(patches, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(patches - med), axis=1, keepdims=True)
    scale = 1.4826 * mad
    std = np.nanstd(patches, axis=1, keepdims=True)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, std)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0)
    z = np.nan_to_num((patches - med) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    parts = [z]
    if use_derivative:
        dz = np.gradient(z, axis=1).astype(np.float32)
        dz = dz - dz.mean(axis=1, keepdims=True)
        dz_norm = np.linalg.norm(dz, axis=1, keepdims=True)
        dz = dz / np.maximum(dz_norm, 1e-6)
        parts.append(float(derivative_weight) * dz)
    desc = np.concatenate(parts, axis=1).astype(np.float32)
    desc = desc - desc.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    return desc / np.maximum(norm, 1e-6)


def point_score_matrix(case: dict[str, Any]) -> np.ndarray:
    h = robust_z(case["h_gr"]).astype(np.float32)
    t = robust_z(case["t_gr"]).astype(np.float32)
    score = -np.abs(h[:, None] - t[None, :]).astype(np.float32)
    score[case["h_valid"] < 0.5, :] = -1e6
    score[:, case["t_valid"] < 0.5] = -1e6
    return score


def patch_corr_matrix(case: dict[str, Any], cfg: CFG) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h_patches, h_frac = sample_patches(
        case["md"],
        robust_z(case["h_gr"]),
        case["h_valid"],
        case["md"],
        cfg.md_window_ft,
        cfg.patch_points,
    )
    t_patches, t_frac = sample_patches(
        case["tvt_grid"],
        robust_z(case["t_gr"]),
        case["t_valid"],
        case["tvt_grid"],
        cfg.tvt_window_ft,
        cfg.patch_points,
    )
    h_desc = robust_patch_descriptor(h_patches, cfg.use_derivative, cfg.derivative_weight)
    t_desc = robust_patch_descriptor(t_patches, cfg.use_derivative, cfg.derivative_weight)
    score = (h_desc @ t_desc.T).astype(np.float32)
    score[h_frac < float(cfg.min_patch_valid), :] = -1e6
    score[:, t_frac < float(cfg.min_patch_valid)] = -1e6
    return score, h_frac, t_frac


def add_anchor_boost(score: np.ndarray, case: dict[str, Any], cfg: CFG) -> np.ndarray:
    if cfg.anchor_boost <= 0:
        return score
    tvt_input = np.asarray(case["tvt_input"], dtype=float)
    tvt_grid = np.asarray(case["tvt_grid"], dtype=float)
    visible = np.isfinite(tvt_input)
    if not np.any(visible):
        return score
    out = score.copy()
    idx_float = (tvt_input[visible] - tvt_grid[0]) / max(tvt_grid[-1] - tvt_grid[0], 1e-6) * (len(tvt_grid) - 1)
    rows = np.flatnonzero(visible)
    j = np.arange(len(tvt_grid), dtype=np.float32)[None, :]
    centers = idx_float.astype(np.float32)[:, None]
    out[rows] += float(cfg.anchor_boost) * np.exp(-0.5 * ((j - centers) / max(float(cfg.anchor_sigma_bins), 1e-3)) ** 2)
    return out


def stable_softmax(score: np.ndarray, temperature: float) -> np.ndarray:
    x = np.asarray(score, dtype=np.float32) / max(float(temperature), 1e-6)
    x = np.where(np.isfinite(x), x, -1e6)
    x = x - np.max(x, axis=1, keepdims=True)
    p = np.exp(np.clip(x, -80.0, 0.0))
    p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32)


def decode_score(score: np.ndarray, tvt_grid: np.ndarray, temperature: float) -> dict[str, np.ndarray]:
    prob = stable_softmax(score, temperature)
    argmax_idx = np.argmax(prob, axis=1).astype(np.int32)
    expected = prob @ tvt_grid.astype(np.float32)
    entropy = -(prob * np.log(np.maximum(prob, 1e-12))).sum(axis=1) / math.log(max(prob.shape[1], 2))
    return {
        "prob": prob,
        "argmax_idx": argmax_idx,
        "argmax_tvt": tvt_grid[argmax_idx],
        "expected_tvt": expected.astype(np.float32),
        "confidence": prob[np.arange(len(argmax_idx)), argmax_idx].astype(np.float32),
        "entropy": entropy.astype(np.float32),
    }


def rmse(y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> float:
    m = np.asarray(mask, dtype=bool) & np.isfinite(y) & np.isfinite(p)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean((p[m] - y[m]) ** 2)))


def valid_score_rows(score: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    return np.isfinite(score).any(axis=1) & (np.nanmax(score, axis=1) > -1e5)


def rank_true(score: np.ndarray, tvt_grid: np.ndarray, tvt_true: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    true_idx = np.clip(np.searchsorted(tvt_grid, tvt_true), 0, len(tvt_grid) - 1)
    left = np.clip(true_idx - 1, 0, len(tvt_grid) - 1)
    use_left = np.abs(tvt_grid[left] - tvt_true) < np.abs(tvt_grid[true_idx] - tvt_true)
    true_idx = true_idx.copy()
    true_idx[use_left] = left[use_left]
    ranks = np.full(len(tvt_true), np.nan, dtype=np.float32)
    true_score = score[np.arange(len(tvt_true)), true_idx]
    valid = np.asarray(mask, dtype=bool) & valid_score_rows(score) & np.isfinite(tvt_true) & np.isfinite(true_score)
    # rank 1 means best score.
    ranks[valid] = 1.0 + np.sum(score[valid] > true_score[valid, None], axis=1).astype(np.float32)
    return true_idx.astype(np.int32), ranks


def summarize_case(case: dict[str, Any], score: np.ndarray, decoded: dict[str, np.ndarray], method: str) -> dict[str, Any]:
    eval_mask = np.asarray(case["eval_mask"], dtype=bool) & np.isfinite(case["tvt_true"])
    score_mask = valid_score_rows(score)
    mask = eval_mask & score_mask
    true_idx, ranks = rank_true(score, case["tvt_grid"], case["tvt_true"], mask)
    true_tvt = np.asarray(case["tvt_true"], dtype=np.float32)
    grid = np.asarray(case["tvt_grid"], dtype=np.float32)
    arg_err = np.abs(decoded["argmax_tvt"] - true_tvt)
    exp_err = np.abs(decoded["expected_tvt"] - true_tvt)
    top10 = ranks <= 10
    top25 = ranks <= 25
    top50 = ranks <= 50
    return {
        "well": str(case["well_id"]),
        "method": method,
        "n_eval": int(eval_mask.sum()),
        "n_scored_eval": int(mask.sum()),
        "scored_eval_frac": float(mask.sum() / max(int(eval_mask.sum()), 1)),
        "bin_width_ft": float(np.nanmedian(np.diff(grid))) if len(grid) > 1 else float("nan"),
        "rmse_argmax": rmse(true_tvt, decoded["argmax_tvt"], mask),
        "rmse_expected": rmse(true_tvt, decoded["expected_tvt"], mask),
        "mae_argmax": float(np.nanmean(arg_err[mask])) if mask.any() else float("nan"),
        "mae_expected": float(np.nanmean(exp_err[mask])) if mask.any() else float("nan"),
        "median_abs_argmax": float(np.nanmedian(arg_err[mask])) if mask.any() else float("nan"),
        "median_abs_expected": float(np.nanmedian(exp_err[mask])) if mask.any() else float("nan"),
        "median_true_rank": float(np.nanmedian(ranks[mask])) if mask.any() else float("nan"),
        "mean_true_rank": float(np.nanmean(ranks[mask])) if mask.any() else float("nan"),
        "recall_true_top10": float(np.nanmean(top10[mask])) if mask.any() else float("nan"),
        "recall_true_top25": float(np.nanmean(top25[mask])) if mask.any() else float("nan"),
        "recall_true_top50": float(np.nanmean(top50[mask])) if mask.any() else float("nan"),
        "mean_entropy": float(np.nanmean(decoded["entropy"][mask])) if mask.any() else float("nan"),
        "mean_confidence": float(np.nanmean(decoded["confidence"][mask])) if mask.any() else float("nan"),
        "mean_true_score": float(np.nanmean(score[np.arange(len(true_idx))[mask], true_idx[mask]])) if mask.any() else float("nan"),
    }


def export_diagnostic(out_dir: Path, case: dict[str, Any], score: np.ndarray, decoded: dict[str, np.ndarray], method: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    well_id = str(case["well_id"])
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in well_id)
    md = np.asarray(case["md"], dtype=float)
    tvt_grid = np.asarray(case["tvt_grid"], dtype=float)
    eval_mask = np.asarray(case["eval_mask"], dtype=bool)
    visible = np.isfinite(case["tvt_input"])

    finite_score = score[np.isfinite(score) & (score > -1e5)]
    if finite_score.size:
        lo, hi = np.percentile(finite_score, [2, 98])
    else:
        lo, hi = -1.0, 1.0

    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    axes[0, 0].imshow(
        score.T,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=float(lo),
        vmax=float(hi),
        extent=[float(md[0]), float(md[-1]), float(tvt_grid[0]), float(tvt_grid[-1])],
    )
    axes[0, 0].plot(md, case["tvt_true"], color="white", lw=1.2, label="true")
    axes[0, 0].plot(md, decoded["argmax_tvt"], color="tab:orange", lw=0.8, label="argmax")
    axes[0, 0].set_title(f"{well_id} raw {method} score")
    axes[0, 0].set_xlabel("MD")
    axes[0, 0].set_ylabel("TVT")
    axes[0, 0].legend(loc="best")

    axes[0, 1].plot(md, case["tvt_true"], color="black", lw=1.2, label="true")
    axes[0, 1].plot(md, decoded["expected_tvt"], color="tab:blue", lw=1.0, label="expected")
    axes[0, 1].plot(md, decoded["argmax_tvt"], color="tab:orange", lw=0.8, alpha=0.8, label="argmax")
    if np.any(visible):
        axes[0, 1].scatter(md[visible], np.asarray(case["tvt_input"])[visible], s=6, color="tab:green", alpha=0.7, label="anchors")
    if np.any(eval_mask):
        idx = np.flatnonzero(eval_mask)
        axes[0, 1].axvspan(float(md[idx[0]]), float(md[idx[-1]]), color="0.9", zorder=-1)
    axes[0, 1].set_title("decoded from raw matrix")
    axes[0, 1].set_xlabel("MD")
    axes[0, 1].set_ylabel("TVT")
    axes[0, 1].legend(loc="best")

    axes[1, 0].plot(md, robust_z(case["h_gr"]), color="black", lw=0.8, label="horizontal GR z")
    axes[1, 0].set_title("horizontal GR")
    axes[1, 0].set_xlabel("MD")
    axes[1, 0].set_ylabel("robust z")

    axes[1, 1].plot(tvt_grid, robust_z(case["t_gr"]), color="tab:green", lw=0.8, label="typewell GR z")
    axes[1, 1].set_title("typewell GR")
    axes[1, 1].set_xlabel("TVT")
    axes[1, 1].set_ylabel("robust z")

    fig.savefig(out_dir / f"{safe}__{method}.png", dpi=150)
    plt.close(fig)


def run_synthetic_self_test() -> dict[str, Any]:
    cfg = CFG(n_md=96, n_tvt=128, patch_points=33, md_window_ft=12.0, tvt_window_ft=12.0, min_patch_valid=0.9)
    tvt_grid = np.linspace(0, 127, cfg.n_tvt, dtype=np.float32)
    md = np.linspace(0, 95, cfg.n_md, dtype=np.float32)
    rng = np.random.default_rng(123)
    raw = rng.normal(0.0, 1.0, len(tvt_grid)).astype(np.float32)
    kernel_x = np.arange(-10, 11, dtype=np.float32)
    kernel = np.exp(-0.5 * (kernel_x / 3.0) ** 2)
    kernel = kernel / kernel.sum()
    t_gr = np.convolve(raw, kernel, mode="same")
    t_gr += 0.4 * np.sin(tvt_grid / 17.0) + 0.002 * (tvt_grid - tvt_grid.mean())
    true_tvt = md + 16.0
    h_gr = finite_interp(true_tvt, tvt_grid, t_gr)
    case = {
        "well_id": "synthetic",
        "md": md,
        "h_gr": h_gr.astype(np.float32),
        "h_valid": np.ones_like(md, dtype=np.float32),
        "tvt_true": true_tvt.astype(np.float32),
        "tvt_input": np.full_like(md, np.nan, dtype=np.float32),
        "eval_mask": np.ones_like(md, dtype=bool),
        "tvt_grid": tvt_grid,
        "t_gr": t_gr.astype(np.float32),
        "t_valid": np.ones_like(tvt_grid, dtype=np.float32),
    }
    score, _, _ = patch_corr_matrix(case, cfg)
    decoded = decode_score(score, tvt_grid, temperature=0.10)
    metrics = summarize_case(case, score, decoded, "patch_corr")
    if not np.isfinite(metrics["rmse_argmax"]) or metrics["rmse_argmax"] > 6.0:
        raise AssertionError(f"synthetic raw correspondence failed: {metrics}")
    return metrics


def summarize_all(per_case: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {"n_rows": int(len(per_case))}
    for method, g in per_case.groupby("method"):
        prefix = str(method)
        summary[f"{prefix}_n_wells"] = int(len(g))
        for col in [
            "rmse_argmax",
            "rmse_expected",
            "mae_argmax",
            "mae_expected",
            "median_true_rank",
            "recall_true_top10",
            "recall_true_top25",
            "recall_true_top50",
            "mean_entropy",
            "mean_confidence",
        ]:
            vals = g[col].to_numpy(dtype=float)
            vals = vals[np.isfinite(vals)]
            if len(vals):
                summary[f"{prefix}_mean_{col}"] = float(np.mean(vals))
                summary[f"{prefix}_median_{col}"] = float(np.median(vals))
                summary[f"{prefix}_p90_{col}"] = float(np.percentile(vals, 90))
    return summary


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    self_test = run_synthetic_self_test()
    print(f"[raw-gr] synthetic self-test rmse_argmax={self_test['rmse_argmax']:.3f}", flush=True)

    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: int(cfg.max_wells)]
    rows: list[dict[str, Any]] = []
    for i, path in enumerate(paths, start=1):
        try:
            case = load_resampled_case(path, cfg)
            point_score = add_anchor_boost(point_score_matrix(case), case, cfg)
            patch_score, _, _ = patch_corr_matrix(case, cfg)
            patch_score = add_anchor_boost(patch_score, case, cfg)
            for method, score in [("point", point_score), ("patch_corr", patch_score)]:
                decoded = decode_score(score, case["tvt_grid"], cfg.softmax_temperature)
                row = summarize_case(case, score, decoded, method)
                rows.append(row)
                if i <= int(cfg.diagnostic_wells):
                    export_diagnostic(out_dir / "diagnostics", case, score, decoded, method)
            print(f"[raw-gr] {i:04d}/{len(paths)} {case['well_id']} done", flush=True)
        except Exception as exc:
            rows.append({"well": path.stem, "method": "error", "error": repr(exc)})
            print(f"[raw-gr] {i:04d}/{len(paths)} {path.stem} ERROR {exc}", flush=True)

    per_case = pd.DataFrame(rows)
    per_case.to_csv(out_dir / "per_well_raw_gr_metrics.csv", index=False)
    good = per_case[per_case["method"].isin(["point", "patch_corr"])].copy()
    summary = summarize_all(good)
    summary["synthetic_self_test"] = self_test
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    defaults = CFG()
    for field, value in asdict(defaults).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true" if not value else "store_false", default=value)
        else:
            ap.add_argument(arg, type=type(value), default=value)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    run(CFG(**vars(args)))


if __name__ == "__main__":
    main()
