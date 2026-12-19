#!/usr/bin/env python3
"""Scientific audit for v24 dense alignment data preparation.

This script checks the assumptions behind the similarity-matrix notebook before
we change the model. It is intentionally focused on data preparation:

1. Real CSV TVT_input must be a prefix-only anchor, not scattered labels.
2. Real MD must be regular enough for row-index resampling to be defensible.
3. DenseAlignmentDataset must not leak h_TVT into h_feat/t_feat.
4. Masks, target bins, anchor bins, and tensor shapes must match the intended
   mathematical definitions on a controlled synthetic well.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from v24_dense_gr_typewell_alignment import DenseAlignmentDataset, finite_interp  # noqa: E402


@dataclass
class CFG:
    raw_train_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/audit_v24_data_preparation"
    n_md: int = 16
    n_tvt: int = 32
    min_visible: int = 1
    min_eval: int = 1


def assert_true(condition: bool, message: str) -> None:
    if not bool(condition):
        raise AssertionError(message)


def real_csv_audit(raw_train_dir: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for hp in sorted(raw_train_dir.glob("*__horizontal_well.csv")):
        h = pd.read_csv(hp, usecols=["MD", "TVT", "TVT_input"])
        md = pd.to_numeric(h["MD"], errors="coerce").to_numpy(float)
        tvt = pd.to_numeric(h["TVT"], errors="coerce").to_numpy(float)
        tvt_input = pd.to_numeric(h["TVT_input"], errors="coerce").to_numpy(float)
        visible = np.isfinite(tvt_input)
        missing = ~visible
        finite_idx = np.flatnonzero(visible)
        if len(finite_idx):
            first, last = int(finite_idx[0]), int(finite_idx[-1])
            internal_missing = int(missing[first : last + 1].sum())
            first_missing = int(np.flatnonzero(missing)[0]) if missing.any() else len(visible)
            visible_after_first_missing = bool(visible[first_missing:].any())
        else:
            first, last = -1, -1
            internal_missing = 0
            visible_after_first_missing = False
        md_step = np.diff(md[np.isfinite(md)])
        rows.append(
            {
                "well": hp.name.split("__")[0],
                "n": int(len(h)),
                "n_visible": int(visible.sum()),
                "n_eval": int(((~visible) & np.isfinite(tvt)).sum()),
                "first_visible": first,
                "last_visible": last,
                "internal_missing_visible_span": internal_missing,
                "visible_after_first_missing": visible_after_first_missing,
                "md_nonincreasing": int(np.sum(md_step <= 0)),
                "md_step_median": float(np.nanmedian(md_step)) if len(md_step) else float("nan"),
                "md_step_p95": float(np.nanpercentile(md_step, 95)) if len(md_step) else float("nan"),
            }
        )
    df = pd.DataFrame(rows)
    assert_true(not df.empty, f"no horizontal CSV found under {raw_train_dir}")
    summary = {
        "n_wells": int(len(df)),
        "total_rows": int(df["n"].sum()),
        "total_visible": int(df["n_visible"].sum()),
        "total_eval": int(df["n_eval"].sum()),
        "wells_with_internal_tvt_input_gaps": int((df["internal_missing_visible_span"] > 0).sum()),
        "wells_with_visible_after_first_missing": int(df["visible_after_first_missing"].sum()),
        "wells_with_nonincreasing_md": int((df["md_nonincreasing"] > 0).sum()),
        "md_step_median_global": float(df["md_step_median"].median()),
        "md_step_p95_global": float(df["md_step_p95"].median()),
    }
    assert_true(summary["wells_with_internal_tvt_input_gaps"] == 0, "TVT_input has internal gaps in train")
    assert_true(summary["wells_with_visible_after_first_missing"] == 0, "TVT_input is not prefix-only in train")
    assert_true(summary["wells_with_nonincreasing_md"] == 0, "MD is not strictly increasing for at least one well")
    return {"summary": summary, "per_well": df}


def write_synthetic_npz(path: Path, target_tvt_offset: float = 0.0) -> None:
    n_h = 33
    n_t = 41
    h_md = np.arange(n_h, dtype=np.float32)
    base_tvt = (1000.0 + 2.0 * h_md).astype(np.float32)
    h_tvt = (base_tvt + target_tvt_offset).astype(np.float32)
    h_tvt_input = base_tvt.copy()
    h_tvt_input[10:] = np.nan
    h_gr = (70.0 + np.sin(h_md / 3.0) * 15.0).astype(np.float32)
    t_tvt = np.linspace(980.0, 1080.0, n_t, dtype=np.float32)
    t_gr = (68.0 + np.sin((t_tvt - 1000.0) / 6.0) * 15.0).astype(np.float32)
    np.savez(
        path,
        well_id=np.asarray("synthetic_v24_audit"),
        split=np.asarray("train"),
        h_row_index=np.arange(n_h, dtype=np.int32),
        t_row_index=np.arange(n_t, dtype=np.int32),
        h_MD=h_md,
        h_X=(100.0 + h_md).astype(np.float32),
        h_Y=(200.0 - 0.5 * h_md).astype(np.float32),
        h_Z=(-5000.0 + 0.25 * h_md).astype(np.float32),
        h_GR=h_gr,
        h_TVT=h_tvt,
        h_TVT_input=h_tvt_input,
        h_visible_mask=np.isfinite(h_tvt_input).astype(np.bool_),
        h_eval_mask=((~np.isfinite(h_tvt_input)) & np.isfinite(h_tvt)).astype(np.bool_),
        t_TVT=t_tvt,
        t_GR=t_gr,
    )


def synthetic_dataset_audit(cfg: CFG) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix="v24_audit_"))
    try:
        p1 = tmp / "case_a.npz"
        p2 = tmp / "case_b_target_shifted.npz"
        write_synthetic_npz(p1, target_tvt_offset=0.0)
        write_synthetic_npz(p2, target_tvt_offset=123.0)
        ds = DenseAlignmentDataset([p1], cfg.n_md, cfg.n_tvt, cfg.min_visible, cfg.min_eval, return_meta=True)
        ds_shift = DenseAlignmentDataset([p2], cfg.n_md, cfg.n_tvt, cfg.min_visible, cfg.min_eval, return_meta=True)
        assert_true(len(ds) == 1, "synthetic dataset should contain one case")
        a = ds[0]
        b = ds_shift[0]

        h_feat = a["h_feat"].numpy()
        t_feat = a["t_feat"].numpy()
        assert_true(h_feat.shape == (17, cfg.n_md), f"unexpected h_feat shape {h_feat.shape}")
        assert_true(t_feat.shape == (7, cfg.n_tvt), f"unexpected t_feat shape {t_feat.shape}")

        # h_TVT target must not influence model inputs.
        np.testing.assert_allclose(a["h_feat"].numpy(), b["h_feat"].numpy(), atol=0.0, rtol=0.0)
        np.testing.assert_allclose(a["t_feat"].numpy(), b["t_feat"].numpy(), atol=0.0, rtol=0.0)

        loss_mask = a["loss_mask"].numpy().astype(bool)
        eval_mask = a["eval_mask"].numpy().astype(bool)
        anchor_mask = a["anchor_mask"].numpy().astype(bool)
        visible_channel = h_feat[14]
        anchor_value_channel = h_feat[15]
        anchor_distance_channel = h_feat[16]
        tvt_true = a["target_tvt_ft"].numpy()
        t_grid = a["tvt_grid"].numpy()
        target_float = (tvt_true - float(t_grid[0])) / max(float(t_grid[-1] - t_grid[0]), 1e-6) * float(cfg.n_tvt - 1)
        expected_loss_mask = eval_mask & np.isfinite(tvt_true) & (target_float >= 0.0) & (target_float <= cfg.n_tvt - 1)
        assert_true(np.array_equal(loss_mask, expected_loss_mask), "loss_mask does not match target_ok & eval_mask")
        assert_true(np.all(~(loss_mask & anchor_mask)), "loss and anchor masks overlap")
        assert_true(int(loss_mask.sum()) > 0, "synthetic loss mask is empty")
        assert_true(int(anchor_mask.sum()) > 0, "synthetic anchor mask is empty")

        target_idx = a["target_idx"].numpy()
        target_bin_float = a["target_bin_float"].numpy()
        expected_target_idx = np.clip(np.rint(np.nan_to_num(target_float, nan=0.0)), 0, cfg.n_tvt - 1).astype(np.int64)
        assert_true(np.array_equal(target_idx, expected_target_idx), "target_idx formula mismatch")
        np.testing.assert_allclose(target_bin_float, np.nan_to_num(target_float, nan=0.0).astype(np.float32), rtol=1e-6, atol=1e-6)

        # Anchor extrapolation must come only from TVT_input, not from h_TVT.
        md = a["md"].numpy()
        tvt_input_native = np.load(p1)["h_TVT_input"].astype(float)
        h_md_native = np.load(p1)["h_MD"].astype(float)
        row_pos = np.linspace(0, len(h_md_native) - 1, cfg.n_md, dtype=np.float32)
        tvt_input_resampled = finite_interp(row_pos, np.arange(len(h_md_native), dtype=float), tvt_input_native)
        visible_resampled = np.isfinite(tvt_input_resampled)
        assert_true(np.array_equal(anchor_mask, visible_resampled), "anchor_mask is not finite(TVT_input_resampled)")
        assert_true(np.all(np.isfinite(md)), "resampled MD contains NaNs")
        assert_true(np.array_equal(visible_channel > 0.5, anchor_mask), "visible feature channel does not match anchor_mask")
        assert_true(np.all(anchor_value_channel[~anchor_mask] == 0.0), "anchor TVT feature leaks a filled horizontal line after anchor")
        assert_true(np.all(anchor_distance_channel[anchor_mask] == 0.0), "anchor distance should be zero on visible anchor rows")
        if np.any(~anchor_mask):
            assert_true(float(np.nanmax(anchor_distance_channel[~anchor_mask])) > 0.0, "anchor distance does not increase after anchor")

        return {
            "h_feat_shape": list(h_feat.shape),
            "t_feat_shape": list(t_feat.shape),
            "loss_rows": int(loss_mask.sum()),
            "anchor_rows": int(anchor_mask.sum()),
            "target_idx_min": int(np.nanmin(target_idx)),
            "target_idx_max": int(np.nanmax(target_idx)),
            "target_bin_float_min": float(np.nanmin(target_bin_float)),
            "target_bin_float_max": float(np.nanmax(target_bin_float)),
            "leakage_h_tvt_into_features": False,
            "anchor_value_after_anchor_is_zero": True,
            "anchor_distance_after_anchor_max": float(np.nanmax(anchor_distance_channel[~anchor_mask])) if np.any(~anchor_mask) else 0.0,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    cfg = CFG(**vars(build_argparser().parse_args()))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    real = real_csv_audit(Path(cfg.raw_train_dir))
    synthetic = synthetic_dataset_audit(cfg)
    real["per_well"].to_csv(out_dir / "real_tvt_input_mask_audit.csv", index=False)
    summary = {"real_csv": real["summary"], "synthetic_dataset": synthetic}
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
