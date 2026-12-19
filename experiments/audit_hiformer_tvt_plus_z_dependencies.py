#!/usr/bin/env python3
"""Ablate input families of a trained HiFormer TVT+Z checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import run_hiformer_tvt_plus_z_oof as runner  # noqa: E402
from models.hiformer_tvt_plus_z_regressor import HiFormerTVTPlusZConfig, HiFormerTVTPlusZRegressor  # noqa: E402


def ablate(well: dict, mode: str) -> dict:
    out = dict(well)
    out["h_x"] = well["h_x"].copy()
    out["t_x"] = well["t_x"].copy()
    if mode == "no_horizontal_gr":
        out["h_x"][0] = 0.0
    elif mode == "no_typewell_gr":
        out["t_x"][0] = 0.0
    elif mode == "no_geometry":
        # Relative MD/XYZ, absolute XY and trajectory derivatives.
        out["h_x"][1:9] = 0.0
    elif mode != "full":
        raise ValueError(mode)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--wells", type=int, default=24)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = json.loads(Path(args.config).read_text(encoding="utf-8"))
    saved.pop("model", None)
    run_args = SimpleNamespace(**saved)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = HiFormerTVTPlusZRegressor(HiFormerTVTPlusZConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    all_wells = runner.available_wells(run_args)
    folds = runner.load_fold_map(run_args, all_wells)
    val_wells = [w for w in all_wells if folds.get(w) == run_args.fold][: args.wells]
    store = runner.Store(run_args)
    rows = []
    for well in val_wells:
        base = store.get(well)
        for mode in ["full", "no_horizontal_gr", "no_typewell_gr", "no_geometry"]:
            w = ablate(base, mode)
            delta = runner.predict_well(model, w, run_args, device)
            pred_tvt = w["anchor_s"] + delta - w["z"]
            mask = w["eval_mask"]
            rows.append({"well": well, "mode": mode, "rmse": runner.rmse(pred_tvt[mask] - w["tvt"][mask])})
    frame = pd.DataFrame(rows)
    summary = frame.groupby("mode").rmse.agg(["mean", "median", "count"]).reset_index()
    full = frame[frame["mode"].eq("full")].set_index("well").rmse
    summary["mean_degradation_vs_full"] = summary["mode"].map(
        lambda mode: float((frame[frame["mode"].eq(mode)].set_index("well").rmse - full).mean())
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out.with_suffix(".csv"), index=False)
    out.write_text(summary.to_string(index=False) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
