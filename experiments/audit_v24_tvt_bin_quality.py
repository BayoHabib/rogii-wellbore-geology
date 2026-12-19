#!/usr/bin/env python3
"""Audit the TVT binning used by v24 dense alignment.

The model trains on a uniform TVT grid per well:

    tvt_grid = linspace(typewell_tvt_min, typewell_tvt_max, n_tvt)

This script measures whether that discretization is faithful enough:

1. Typewell TVT validity, monotonicity, duplicates, and native step size.
2. Uniform bin size in feet for the configured n_tvt.
3. Coverage of horizontal target TVT by the typewell TVT range.
4. Quantization error induced by target_float -> round(target_idx).
5. CE sigma and expected-loss Huber beta converted from bins to feet.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v24_dense_gr_typewell_alignment import finite_interp, load_index, nearest_interp  # noqa: E402


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    out_dir: str = "outputs/audit_v24_tvt_bin_quality"
    split: str = "train"
    n_md: int = 512
    n_tvt: int = 512
    soft_sigma_bins: float = 2.0
    expected_huber_beta_bins: float = 2.0
    max_wells: int = 0


def assert_true(condition: bool, message: str) -> None:
    if not bool(condition):
        raise AssertionError(message)


def finite_stats(x: np.ndarray) -> dict[str, float]:
    y = np.asarray(x, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "p90": float("nan"),
            "p95": float("nan"),
            "p99": float("nan"),
            "max": float("nan"),
        }
    return {
        "mean": float(np.mean(y)),
        "median": float(np.median(y)),
        "p90": float(np.percentile(y, 90)),
        "p95": float(np.percentile(y, 95)),
        "p99": float(np.percentile(y, 99)),
        "max": float(np.max(y)),
    }


def audit_one(path: Path, cfg: CFG) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        h_tvt = z["h_TVT"].astype(float)
        h_tvt_input = z["h_TVT_input"].astype(float)
        h_eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(h_tvt_input)
        t_tvt = z["t_TVT"].astype(float)

    t_finite = t_tvt[np.isfinite(t_tvt)]
    rec: dict[str, Any] = {
        "well": well,
        "n_horizontal": int(len(h_tvt)),
        "n_typewell": int(len(t_tvt)),
        "n_typewell_finite": int(len(t_finite)),
    }
    if len(t_finite) < 2:
        rec.update(
            {
                "valid_typewell": False,
                "tvt_min": float("nan"),
                "tvt_max": float("nan"),
                "tvt_span": float("nan"),
                "bin_size_ft": float("nan"),
                "loss_rows": 0,
                "target_outside_frac_eval": float("nan"),
            }
        )
        return rec

    raw_d = np.diff(t_finite)
    sorted_unique = np.unique(np.sort(t_finite))
    sorted_d = np.diff(sorted_unique)
    t_min = float(np.nanmin(t_finite))
    t_max = float(np.nanmax(t_finite))
    span = t_max - t_min
    bin_size = span / max(cfg.n_tvt - 1, 1)

    src = np.arange(len(h_tvt), dtype=float)
    row_pos = np.linspace(0, len(h_tvt) - 1, cfg.n_md, dtype=np.float32)
    tvt_true = finite_interp(row_pos, src, h_tvt)
    eval_mask = nearest_interp(row_pos, src, h_eval_mask.astype(np.float32), fill=0.0).astype(np.float32) > 0.5
    target_float = (tvt_true - t_min) / max(span, 1e-6) * float(cfg.n_tvt - 1)
    target_ok = np.isfinite(tvt_true) & (target_float >= 0.0) & (target_float <= cfg.n_tvt - 1)
    loss_mask = target_ok & eval_mask
    eval_count = int(np.sum(eval_mask & np.isfinite(tvt_true)))
    loss_count = int(np.sum(loss_mask))

    idx = np.clip(np.rint(np.nan_to_num(target_float, nan=0.0)), 0, cfg.n_tvt - 1).astype(np.int64)
    tvt_grid = np.linspace(t_min, t_max, cfg.n_tvt, dtype=np.float32)
    quant_err = np.abs(tvt_grid[idx] - tvt_true)
    quant_err_loss = quant_err[loss_mask]

    outside_eval = eval_mask & np.isfinite(tvt_true) & ~target_ok
    native_median_step = float(np.nanmedian(np.abs(sorted_d))) if len(sorted_d) else float("nan")
    native_p95_step = float(np.nanpercentile(np.abs(sorted_d), 95)) if len(sorted_d) else float("nan")
    rec.update(
        {
            "valid_typewell": True,
            "raw_tvt_nonincreasing_steps": int(np.sum(raw_d <= 0)),
            "typewell_duplicate_tvt_count": int(len(t_finite) - len(sorted_unique)),
            "tvt_min": t_min,
            "tvt_max": t_max,
            "tvt_span": float(span),
            "bin_size_ft": float(bin_size),
            "ce_sigma_ft": float(cfg.soft_sigma_bins * bin_size),
            "ce_3sigma_ft": float(3.0 * cfg.soft_sigma_bins * bin_size),
            "expected_huber_beta_ft": float(cfg.expected_huber_beta_bins * bin_size),
            "native_tvt_step_median_ft": native_median_step,
            "native_tvt_step_p95_ft": native_p95_step,
            "bin_to_native_median_ratio": float(bin_size / native_median_step) if native_median_step > 0 else float("nan"),
            "eval_rows": eval_count,
            "loss_rows": loss_count,
            "target_outside_count_eval": int(np.sum(outside_eval)),
            "target_outside_frac_eval": float(np.sum(outside_eval) / max(eval_count, 1)),
            "quant_error_mean_ft": finite_stats(quant_err_loss)["mean"],
            "quant_error_median_ft": finite_stats(quant_err_loss)["median"],
            "quant_error_p95_ft": finite_stats(quant_err_loss)["p95"],
            "quant_error_max_ft": finite_stats(quant_err_loss)["max"],
        }
    )
    return rec


def summarize(df: pd.DataFrame) -> dict[str, Any]:
    assert_true(not df.empty, "empty bin-quality dataframe")
    valid = df[df["valid_typewell"].astype(bool)].copy()
    assert_true(not valid.empty, "no valid typewell rows")
    out: dict[str, Any] = {
        "n_wells": int(len(df)),
        "n_valid_typewell": int(len(valid)),
        "n_with_raw_nonincreasing_tvt": int((valid["raw_tvt_nonincreasing_steps"] > 0).sum()),
        "n_with_duplicate_tvt": int((valid["typewell_duplicate_tvt_count"] > 0).sum()),
        "total_eval_rows": int(valid["eval_rows"].sum()),
        "total_loss_rows": int(valid["loss_rows"].sum()),
        "total_target_outside_eval": int(valid["target_outside_count_eval"].sum()),
        "target_outside_frac_eval_global": float(valid["target_outside_count_eval"].sum() / max(valid["eval_rows"].sum(), 1)),
    }
    for col in [
        "tvt_span",
        "bin_size_ft",
        "ce_sigma_ft",
        "ce_3sigma_ft",
        "expected_huber_beta_ft",
        "native_tvt_step_median_ft",
        "native_tvt_step_p95_ft",
        "bin_to_native_median_ratio",
        "quant_error_mean_ft",
        "quant_error_median_ft",
        "quant_error_p95_ft",
        "quant_error_max_ft",
    ]:
        vals = valid[col].to_numpy(dtype=float)
        stats = finite_stats(vals)
        for key, value in stats.items():
            out[f"{col}_{key}"] = value
    return out


def main() -> None:
    cfg = CFG(**vars(build_argparser().parse_args()))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(Path(cfg.npz_root), cfg.split)
    if cfg.max_wells:
        paths = paths[: cfg.max_wells]
    rows = [audit_one(Path(p), cfg) for p in paths]
    df = pd.DataFrame(rows)
    summary = summarize(df)
    df.to_csv(out_dir / "per_well_bin_quality.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap


if __name__ == "__main__":
    main()
