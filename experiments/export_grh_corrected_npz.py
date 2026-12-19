#!/usr/bin/env python3
"""Export learned GR_h correction into NPZ files for downstream readers."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.audit_grcorr_typewell_similarity import load_checkpoint  # noqa: E402
from experiments.train_grh_signal_reconstruction import (  # noqa: E402
    finite_fill,
    load_npz_well,
    parse_ints,
    predict_well,
    robust_center_scale,
    robust_z_with,
)


def interp_typewell(tvt: np.ndarray, t_tvt: np.ndarray, values: np.ndarray) -> np.ndarray:
    ok = np.isfinite(t_tvt) & np.isfinite(values)
    if ok.sum() < 2:
        return np.full_like(tvt, np.nan, dtype=np.float32)
    order = np.argsort(t_tvt[ok])
    return np.interp(tvt, t_tvt[ok][order], values[ok][order], left=np.nan, right=np.nan).astype(np.float32)


def fold_wells(data_dir: Path, n_folds: int, fold: int) -> set[str]:
    wells = sorted(p.stem for p in data_dir.glob("*.npz"))
    return {w for i, w in enumerate(wells) if i % int(n_folds) == int(fold)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-dir", default="data/npz/rogii/train")
    p.add_argument("--out-dir", default="outputs/grh_corrected_npz/fold0")
    p.add_argument("--device", default="cpu")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--split", choices=["val", "all"], default="val")
    args = p.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg = load_checkpoint(Path(args.checkpoint), device)
    cfg = replace(cfg, data_dir=str(data_dir))
    smooth_wins = parse_ints(cfg.input_smooth_wins)
    val_wells = fold_wells(data_dir, args.n_folds, args.fold)

    rows = []
    for path in sorted(data_dir.glob("*.npz")):
        if args.split == "val" and path.stem not in val_wells:
            continue
        well = load_npz_well(path, smooth_wins, cfg.target_smooth_win)
        if well is None:
            continue
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
            h_gr = finite_fill(z["h_GR"])
            h_tvt = np.asarray(z["h_TVT"], dtype=np.float32)
            t_tvt = np.asarray(z["t_TVT"], dtype=np.float32)
            t_gr = finite_fill(z["t_GR"])
        t_center, t_scale = robust_center_scale(t_gr)
        t_gr_z = robust_z_with(t_gr, t_center, t_scale)
        raw_typewell_z = robust_z_with(h_gr, t_center, t_scale)
        corrected_z = predict_well(model, well, device).astype(np.float32)
        target_z = interp_typewell(h_tvt, t_tvt, t_gr_z)

        arrays["h_GR_corrected_z"] = corrected_z
        arrays["h_GR_raw_typewell_z"] = raw_typewell_z.astype(np.float32)
        arrays["h_GR_target_typewell_z"] = target_z.astype(np.float32)
        arrays["grcorr_fold"] = np.array(args.fold, dtype=np.int32)
        arrays["grcorr_is_oof"] = np.array(path.stem in val_wells, dtype=bool)
        arrays["grcorr_typewell_center"] = np.array(t_center, dtype=np.float32)
        arrays["grcorr_typewell_scale"] = np.array(t_scale, dtype=np.float32)
        np.savez_compressed(out_dir / path.name, **arrays)

        ok = well.eval_mask & np.isfinite(target_z) & np.isfinite(corrected_z)
        raw_err = raw_typewell_z[ok] - target_z[ok]
        corr_err = corrected_z[ok] - target_z[ok]
        rows.append(
            {
                "well_id": path.stem,
                "n_eval": int(ok.sum()),
                "gr_raw_rmse": float(np.sqrt(np.mean(raw_err * raw_err))) if ok.any() else float("nan"),
                "gr_corr_rmse": float(np.sqrt(np.mean(corr_err * corr_err))) if ok.any() else float("nan"),
                "is_oof": bool(path.stem in val_wells),
            }
        )

    import pandas as pd

    pd.DataFrame(rows).to_csv(out_dir / "export_metrics.csv", index=False)
    (out_dir / "export_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(f"exported={len(rows)} out_dir={out_dir}")


if __name__ == "__main__":
    main()
