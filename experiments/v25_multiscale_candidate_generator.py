#!/usr/bin/env python3
"""Multiscale GR motif candidate generator for TVT alignment.

Stage A of the revised paradigm:

    1. Compare horizontal GR motifs against typewell GR motifs at multiple
       physical scales.
    2. For each horizontal MD position, keep only top-K plausible TVT
       candidates.
    3. Audit whether true TVT is present in the generated candidate set.

This script does not train a neural model.  It tests the data-generation
question: can we construct a compact candidate set with high oracle recall?
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_anisotropic_unet_alignment import robust_z, smooth1d  # noqa: E402


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    out_dir: str = "outputs/v25_multiscale_candidate_generator"
    split: str = "train"
    n_folds: int = 5
    fold: int = -1
    max_wells: int = 0
    n_md: int = 512
    n_tvt: int = 512
    patch_points: int = 64
    top_k: int = 32
    nms_sep_ft: float = 2.0
    scale_pairs: str = "80:8,160:16,320:32,640:64,1200:96"
    use_derivative: bool = True
    derivative_weight: float = 0.35
    low_weight: float = 0.20
    min_patch_valid: float = 0.70
    diagnostic_plots: int = 6
    save_candidates: bool = False
    seed: int = 42


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    out: list[Path] = []
    for row in rows:
        if split == "train" and not row.get("has_train_target", True):
            continue
        p = Path(row["path"])
        out.append(p if p.is_absolute() or p.exists() else npz_root / p)
    return out


def split_fold(paths: list[Path], fold: int, n_folds: int) -> list[Path]:
    paths = sorted(paths, key=lambda p: p.stem)
    if fold < 0:
        return paths
    return [p for i, p in enumerate(paths) if i % int(n_folds) == int(fold)]


def parse_scale_pairs(text: str) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for part in str(text).split(","):
        if not part.strip():
            continue
        a, b = part.split(":")
        out.append((float(a), float(b)))
    if not out:
        raise ValueError("empty scale_pairs")
    return out


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = np.nan) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full(len(x_new), fill, dtype=np.float32)
    order = np.argsort(x[m])
    xp = x[m][order]
    fp = y[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full(len(x_new), fill, dtype=np.float32)
    return np.interp(x_new, xp, fp, left=np.nan, right=np.nan).astype(np.float32)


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


def resample_well(path: Path, n_md: int, n_tvt: int) -> dict[str, np.ndarray | str]:
    with np.load(path, allow_pickle=False) as z:
        well_id = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_md = z["h_MD"].astype(float)
        h_gr = z["h_GR"].astype(float)
        h_tvt = z["h_TVT"].astype(float) if "h_TVT" in z.files else np.full(len(h_md), np.nan)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt = z["t_TVT"].astype(float)
        t_gr = z["t_GR"].astype(float)

    src = np.arange(len(h_md), dtype=float)
    row_pos = np.linspace(0, len(h_md) - 1, int(n_md), dtype=np.float32)
    md = finite_interp(row_pos, src, h_md)
    h_gr_s = finite_interp(row_pos, src, h_gr)
    h_valid = np.isfinite(h_gr_s).astype(np.float32)
    h_gr_s = fill_nan_1d(h_gr_s)
    h_tvt_s = finite_interp(row_pos, src, h_tvt)
    eval_s = nearest_bool(row_pos, src, h_eval_mask)

    t_min = float(np.nanmin(t_tvt))
    t_max = float(np.nanmax(t_tvt))
    tvt_grid = np.linspace(t_min, t_max, int(n_tvt), dtype=np.float32)
    t_gr_s = finite_interp(tvt_grid, t_tvt, t_gr)
    t_valid = np.isfinite(t_gr_s).astype(np.float32)
    t_gr_s = fill_nan_1d(t_gr_s)

    return {
        "well_id": well_id,
        "md": md.astype(np.float32),
        "h_gr": h_gr_s.astype(np.float32),
        "h_valid": h_valid.astype(np.float32),
        "tvt_true": h_tvt_s.astype(np.float32),
        "eval_mask": eval_s.astype(bool),
        "tvt_grid": tvt_grid.astype(np.float32),
        "t_gr": t_gr_s.astype(np.float32),
        "t_valid": t_valid.astype(np.float32),
    }


def nearest_bool(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y).astype(bool)
    x_new = np.asarray(x_new, dtype=float)
    idx = np.searchsorted(x, x_new, side="left")
    idx = np.clip(idx, 0, len(x) - 1)
    left = np.clip(idx - 1, 0, len(x) - 1)
    use_left = np.abs(x_new - x[left]) < np.abs(x_new - x[idx])
    out = y[idx].copy()
    out[use_left] = y[left[use_left]]
    return out


def robust_patch_z(patches: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    med = np.nanmedian(patches, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(patches - med), axis=1, keepdims=True)
    scale = 1.4826 * mad
    std = np.nanstd(patches, axis=1, keepdims=True)
    scale = np.where(np.isfinite(scale) & (scale >= eps), scale, std)
    scale = np.where(np.isfinite(scale) & (scale >= eps), scale, 1.0)
    out = (patches - med) / scale
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def patch_matrix(
    axis: np.ndarray,
    signal: np.ndarray,
    valid: np.ndarray,
    centers: np.ndarray,
    window_ft: float,
    patch_points: int,
    min_valid: float,
    use_derivative: bool,
    derivative_weight: float,
    low_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    rel = np.linspace(-0.5 * float(window_ft), 0.5 * float(window_ft), int(patch_points), dtype=np.float32)
    sample_x = centers[:, None].astype(np.float32) + rel[None, :]
    patches = np.empty((len(centers), int(patch_points)), dtype=np.float32)
    valid_patches = np.empty_like(patches)
    for i in range(len(centers)):
        patches[i] = finite_interp(sample_x[i], axis, signal)
        valid_patches[i] = finite_interp(sample_x[i], axis, valid, fill=0.0)
    valid_frac = np.nanmean(valid_patches > 0.5, axis=1)
    patches = np.where(np.isfinite(patches), patches, np.nan)
    z = robust_patch_z(patches)
    parts = [z]

    if use_derivative:
        dz = robust_patch_z(np.gradient(z, axis=1))
        parts.append(float(derivative_weight) * dz)

    if low_weight > 0:
        low = np.stack([smooth1d(row, sigma=max(1.0, patch_points / 16)) for row in z], axis=0)
        parts.append(float(low_weight) * robust_patch_z(low))

    desc = np.concatenate(parts, axis=1).astype(np.float32)
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = desc / np.maximum(norm, 1e-6)
    desc[valid_frac < float(min_valid)] = 0.0
    return desc, valid_frac.astype(np.float32)


def score_matrix_for_scale(
    md: np.ndarray,
    h_gr: np.ndarray,
    h_valid: np.ndarray,
    tvt_grid: np.ndarray,
    t_gr: np.ndarray,
    t_valid: np.ndarray,
    md_window_ft: float,
    tvt_window_ft: float,
    cfg: CFG,
) -> np.ndarray:
    h_desc, h_frac = patch_matrix(
        md,
        robust_z(h_gr),
        h_valid,
        md,
        md_window_ft,
        cfg.patch_points,
        cfg.min_patch_valid,
        cfg.use_derivative,
        cfg.derivative_weight,
        cfg.low_weight,
    )
    t_desc, t_frac = patch_matrix(
        tvt_grid,
        robust_z(t_gr),
        t_valid,
        tvt_grid,
        tvt_window_ft,
        cfg.patch_points,
        cfg.min_patch_valid,
        cfg.use_derivative,
        cfg.derivative_weight,
        cfg.low_weight,
    )
    score = h_desc @ t_desc.T
    score[h_frac < cfg.min_patch_valid, :] = -1e6
    score[:, t_frac < cfg.min_patch_valid] = -1e6
    return score.astype(np.float32)


def combined_score_matrix(case: dict[str, np.ndarray | str], cfg: CFG, scale_pairs: list[tuple[float, float]]) -> np.ndarray:
    md = case["md"]
    h_gr = case["h_gr"]
    h_valid = case["h_valid"]
    tvt_grid = case["tvt_grid"]
    t_gr = case["t_gr"]
    t_valid = case["t_valid"]
    assert isinstance(md, np.ndarray)
    acc = np.zeros((len(md), len(tvt_grid)), dtype=np.float32)
    count = 0
    for md_win, tvt_win in scale_pairs:
        score = score_matrix_for_scale(md, h_gr, h_valid, tvt_grid, t_gr, t_valid, md_win, tvt_win, cfg)
        finite = np.isfinite(score) & (score > -1e5)
        if finite.any():
            vals = score[finite]
            med = float(np.median(vals))
            sd = float(np.std(vals))
            if sd > 1e-6:
                score = (score - med) / sd
        acc += score
        count += 1
    return acc / max(count, 1)


def topk_separated(score: np.ndarray, tvt_grid: np.ndarray, top_k: int, sep_ft: float) -> tuple[np.ndarray, np.ndarray]:
    n, m = score.shape
    top_idx = np.zeros((n, int(top_k)), dtype=np.int32)
    top_score = np.full((n, int(top_k)), -np.inf, dtype=np.float32)
    sep_bins = max(1, int(round(float(sep_ft) / max(float(np.nanmedian(np.diff(tvt_grid))), 1e-6))))
    for i in range(n):
        row = score[i].copy()
        chosen: list[int] = []
        for k in range(int(top_k)):
            j = int(np.argmax(row))
            if not np.isfinite(row[j]) or row[j] < -1e5:
                j = chosen[-1] if chosen else 0
            chosen.append(j)
            top_idx[i, k] = j
            top_score[i, k] = score[i, j]
            lo = max(0, j - sep_bins)
            hi = min(m, j + sep_bins + 1)
            row[lo:hi] = -np.inf
    return top_idx, top_score


def candidate_metrics(case: dict[str, np.ndarray | str], top_idx: np.ndarray, score: np.ndarray, thresholds: tuple[float, ...] = (2.5, 5.0, 10.0, 20.0)) -> dict:
    tvt_grid = case["tvt_grid"]
    true = case["tvt_true"]
    mask = case["eval_mask"]
    assert isinstance(tvt_grid, np.ndarray)
    assert isinstance(true, np.ndarray)
    assert isinstance(mask, np.ndarray)
    mask = mask.astype(bool) & np.isfinite(true)
    cand_tvt = tvt_grid[top_idx]
    abs_err = np.abs(cand_tvt - true[:, None])
    min_err = np.nanmin(abs_err, axis=1)
    metrics: dict[str, float | int | str] = {
        "well": str(case["well_id"]),
        "n_eval": int(mask.sum()),
        "oracle_rmse": float(np.sqrt(np.mean(min_err[mask] ** 2))) if mask.any() else float("nan"),
        "oracle_mae": float(np.mean(min_err[mask])) if mask.any() else float("nan"),
        "oracle_median_abs": float(np.median(min_err[mask])) if mask.any() else float("nan"),
        "top1_rmse": float(np.sqrt(np.mean(abs_err[mask, 0] ** 2))) if mask.any() else float("nan"),
        "top1_mae": float(np.mean(abs_err[mask, 0])) if mask.any() else float("nan"),
        "score_true_percentile_median": score_true_percentile(case, score),
    }
    for th in thresholds:
        metrics[f"recall_top{top_idx.shape[1]}_{th:g}ft"] = float(np.mean(min_err[mask] <= th)) if mask.any() else float("nan")
        metrics[f"top1_{th:g}ft"] = float(np.mean(abs_err[mask, 0] <= th)) if mask.any() else float("nan")
    for k in (4, 8, 16, 32, 64):
        if k <= top_idx.shape[1]:
            me = np.nanmin(abs_err[:, :k], axis=1)
            metrics[f"recall_top{k}_10ft"] = float(np.mean(me[mask] <= 10.0)) if mask.any() else float("nan")
            metrics[f"recall_top{k}_20ft"] = float(np.mean(me[mask] <= 20.0)) if mask.any() else float("nan")
    return metrics


def score_true_percentile(case: dict[str, np.ndarray | str], score: np.ndarray) -> float:
    tvt_grid = case["tvt_grid"]
    true = case["tvt_true"]
    mask = case["eval_mask"]
    assert isinstance(tvt_grid, np.ndarray)
    assert isinstance(true, np.ndarray)
    assert isinstance(mask, np.ndarray)
    target_idx = np.searchsorted(tvt_grid, true)
    target_idx = np.clip(target_idx, 0, len(tvt_grid) - 1)
    vals = []
    for i in np.flatnonzero(mask.astype(bool) & np.isfinite(true)):
        s = score[i]
        rank = float(np.mean(s <= s[int(target_idx[i])]))
        vals.append(rank)
    if not vals:
        return float("nan")
    return float(np.median(vals))


def plot_case(case: dict[str, np.ndarray | str], score: np.ndarray, top_idx: np.ndarray, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    well = str(case["well_id"])
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in well)
    md = case["md"]
    tvt_grid = case["tvt_grid"]
    true = case["tvt_true"]
    mask = case["eval_mask"]
    h_gr = case["h_gr"]
    t_gr = case["t_gr"]
    assert isinstance(md, np.ndarray)
    assert isinstance(tvt_grid, np.ndarray)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    vmin = float(np.nanpercentile(score[score > -1e5], 2)) if np.any(score > -1e5) else -1
    vmax = float(np.nanpercentile(score[score > -1e5], 98)) if np.any(score > -1e5) else 1
    axes[0].imshow(
        score.T,
        aspect="auto",
        origin="lower",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        extent=[float(md[0]), float(md[-1]), float(tvt_grid[0]), float(tvt_grid[-1])],
    )
    axes[0].plot(md, true, color="white", lw=1.0, label="true TVT")
    axes[0].scatter(md[::8], tvt_grid[top_idx[::8, 0]], s=4, c="red", alpha=0.7, label="top1")
    axes[0].set_title(f"{well} multiscale score")
    axes[0].set_xlabel("MD")
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best")

    cand_tvt = tvt_grid[top_idx]
    min_err = np.nanmin(np.abs(cand_tvt - true[:, None]), axis=1)
    axes[1].plot(md, min_err, color="tab:blue", lw=1)
    axes[1].axhline(10, color="tab:orange", ls="--", lw=1)
    if np.any(mask):
        idx = np.flatnonzero(mask)
        axes[1].axvspan(float(md[idx[0]]), float(md[idx[-1]]), color="0.9", zorder=-1)
    axes[1].set_title("oracle abs error to top-K")
    axes[1].set_xlabel("MD")
    axes[1].set_ylabel("ft")

    axes[2].plot(md, robust_z(h_gr), color="black", lw=0.8, label="GR_h")
    axes[2].plot(tvt_grid, robust_z(t_gr), color="tab:green", lw=0.8, label="GR_typewell")
    axes[2].set_title("resampled GR signals")
    axes[2].legend(loc="best")
    fig.savefig(out_dir / f"{safe}_candidate_generator.png", dpi=150)
    plt.close(fig)


def process_one(path: Path, cfg: CFG, scale_pairs: list[tuple[float, float]], plot: bool, out_dir: Path) -> tuple[dict, dict[str, np.ndarray] | None]:
    case = resample_well(path, cfg.n_md, cfg.n_tvt)
    score = combined_score_matrix(case, cfg, scale_pairs)
    top_idx, top_score = topk_separated(score, case["tvt_grid"], cfg.top_k, cfg.nms_sep_ft)
    met = candidate_metrics(case, top_idx, score)
    if plot:
        plot_case(case, score, top_idx, out_dir / "diagnostics")
    payload = None
    if cfg.save_candidates:
        payload = {
            "well_id": np.asarray(str(case["well_id"])),
            "md": case["md"],
            "tvt_true": case["tvt_true"],
            "eval_mask": case["eval_mask"].astype(np.bool_),
            "tvt_grid": case["tvt_grid"],
            "top_idx": top_idx.astype(np.int32),
            "top_tvt": case["tvt_grid"][top_idx].astype(np.float32),
            "top_score": top_score.astype(np.float32),
        }
    return met, payload


def summarize(df: pd.DataFrame) -> dict:
    out: dict[str, float | int] = {"n_wells": int(len(df))}
    for col in df.columns:
        if col == "well" or col == "n_eval":
            continue
        vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals):
            out[f"mean_{col}"] = float(np.mean(vals))
            out[f"median_{col}"] = float(np.median(vals))
            out[f"p10_{col}"] = float(np.percentile(vals, 10))
            out[f"p90_{col}"] = float(np.percentile(vals, 90))
    return out


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        arg = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true" if not value else "store_false", default=value)
        else:
            ap.add_argument(arg, type=type(value), default=value)
    return ap


def main() -> None:
    cfg = CFG(**vars(build_argparser().parse_args()))
    np.random.seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = load_index(Path(cfg.npz_root), cfg.split)
    paths = split_fold(paths, cfg.fold, cfg.n_folds)
    if cfg.max_wells:
        paths = paths[: cfg.max_wells]
    scale_pairs = parse_scale_pairs(cfg.scale_pairs)
    print(
        f"[v25] wells={len(paths)} split={cfg.split} fold={cfg.fold} "
        f"n_md={cfg.n_md} n_tvt={cfg.n_tvt} top_k={cfg.top_k} scales={scale_pairs}",
        flush=True,
    )
    t0 = time.perf_counter()
    rows = []
    payloads: dict[str, np.ndarray] = {}
    for i, path in enumerate(paths, start=1):
        met, payload = process_one(path, cfg, scale_pairs, i <= cfg.diagnostic_plots, out_dir)
        rows.append(met)
        if payload is not None:
            prefix = str(payload["well_id"].item())
            for k, v in payload.items():
                payloads[f"{prefix}/{k}"] = v
        if i == 1 or i % 25 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"[v25] processed={i}/{len(paths)} "
                f"oracle_rmse={met.get('oracle_rmse', float('nan')):.2f} "
                f"r10={met.get(f'recall_top{cfg.top_k}_10ft', float('nan')):.3f} "
                f"r20={met.get(f'recall_top{cfg.top_k}_20ft', float('nan')):.3f} "
                f"sec={elapsed:.1f}",
                flush=True,
            )
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "candidate_generator_per_well.csv", index=False)
    summary = summarize(df)
    (out_dir / "candidate_generator_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(out_dir / "candidate_generator_summary.csv", index=False)
    if payloads:
        np.savez_compressed(out_dir / "candidate_sets.npz", **payloads)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[v25] done out_dir={out_dir}", flush=True)


if __name__ == "__main__":
    main()
