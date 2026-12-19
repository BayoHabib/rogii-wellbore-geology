#!/usr/bin/env python3
"""Audit a trajectory-only correction of GR_h against the typewell.

The audit uses true TVT only to construct an oracle reference. It applies:
1) typewell projection on the well trajectory;
2) effective tool smoothing along MD;
3) robust affine calibration on the visible prefix.

No predicted TVT, model training, blend, or future target is used to fit the
calibration. The hidden-zone metrics are therefore an oracle diagnostic.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d


def robust_location_scale(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    med = float(np.nanmedian(x))
    q25, q75 = np.nanpercentile(x, [25.0, 75.0])
    scale = max(float(q75 - q25), 1.0e-6)
    return med, scale


def robust_affine(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    ok = mask & np.isfinite(pred) & np.isfinite(obs)
    if int(ok.sum()) < 8:
        return 1.0, 0.0
    x = pred[ok]
    y = obs[ok]
    x0, sx = robust_location_scale(x)
    y0, sy = robust_location_scale(y)
    # Quantile scaling avoids letting GR spikes determine the calibration.
    gain = sy / sx
    offset = y0 - gain * x0
    return float(gain), float(offset)


def corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    ok = mask & np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 8:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def rmse(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    ok = mask & np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return float("nan")
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


def process(path: Path, sigma_ft: float) -> dict[str, float | str] | None:
    with np.load(path, allow_pickle=False) as z:
        tvt = z["h_TVT"].astype(float)
        gr = z["h_GR"].astype(float)
        visible = np.isfinite(z["h_TVT_input"].astype(float))
        type_tvt = z["t_TVT"].astype(float)
        type_gr = z["t_GR"].astype(float)

    ok_type = np.isfinite(type_tvt) & np.isfinite(type_gr)
    if int(ok_type.sum()) < 3:
        return None
    order = np.argsort(type_tvt[ok_type])
    type_tvt = type_tvt[ok_type][order]
    type_gr = type_gr[ok_type][order]
    reference = np.interp(tvt, type_tvt, type_gr, left=np.nan, right=np.nan)
    finite = np.isfinite(reference)
    if not finite.any():
        return None
    first, last = np.flatnonzero(finite)[[0, -1]]
    filled = reference.copy()
    filled[:first] = filled[first]
    filled[last + 1 :] = filled[last]
    filtered = gaussian_filter1d(filled, float(sigma_ft), mode="nearest")

    valid = np.isfinite(gr) & np.isfinite(filtered)
    fit_mask = valid & visible
    eval_mask = valid & ~visible
    gain, offset = robust_affine(filtered, gr, fit_mask)
    corrected = gain * filtered + offset
    return {
        "well": path.stem,
        "n_visible": int(fit_mask.sum()),
        "n_eval": int(eval_mask.sum()),
        "gain": gain,
        "offset": offset,
        "visible_corr": corr(gr, corrected, fit_mask),
        "visible_rmse": rmse(gr, corrected, fit_mask),
        "eval_corr": corr(gr, corrected, eval_mask),
        "eval_rmse": rmse(gr, corrected, eval_mask),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/npz/rogii/train")
    parser.add_argument("--out-dir", default="outputs/grh_trajectory_correction_audit")
    parser.add_argument("--sigma-ft", type=float, default=2.0)
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(Path(args.data_dir).glob("*.npz")):
        row = process(path, args.sigma_ft)
        if row is not None:
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_well.csv", index=False)
    summary = df[["visible_corr", "visible_rmse", "eval_corr", "eval_rmse", "gain", "offset"]].agg(
        ["median", "mean", "count"]
    )
    summary.to_csv(out / "summary.csv")
    print(summary.round(4).to_string())
    print(f"wells={len(df)} sigma_ft={args.sigma_ft:g} out={out}")


if __name__ == "__main__":
    main()
