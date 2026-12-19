#!/usr/bin/env python3
"""Input dependency audit for the shared multi-scale GR extractor."""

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
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "experiments"))

import run_hiformer_gr_multiscale_oof as runner  # noqa: E402
import run_hiformer_tvt_plus_z_oof as base  # noqa: E402
from models.hiformer_gr_multiscale_regressor import (  # noqa: E402
    HiFormerGRMultiScaleConfig,
    HiFormerGRMultiScaleRegressor,
)


def apply_mode(horizontal: torch.Tensor, typewell: torch.Tensor, gr_channels: int,
               mode: str) -> tuple[torch.Tensor, torch.Tensor]:
    h, t = horizontal.clone(), typewell.clone()
    if mode == "no_horizontal_gr":
        h[:, :gr_channels].zero_()
    elif mode == "no_typewell_gr":
        t[:, :gr_channels].zero_()
    elif mode == "raw_gr_only":
        h[:, 1:gr_channels].zero_(); t[:, 1:gr_channels].zero_()
    elif mode == "no_geometry":
        h[:, gr_channels:].zero_()
    elif mode == "no_type_axis":
        t[:, gr_channels:].zero_()
    elif mode != "full":
        raise ValueError(mode)
    return h, t


@torch.no_grad()
def predict_modes(model: HiFormerGRMultiScaleRegressor, well: dict, args: SimpleNamespace,
                  device: torch.device, modes: list[str]) -> dict[str, np.ndarray]:
    n = len(well["md"]); total = {mode: np.zeros(n, np.float64) for mode in modes}
    weight = np.zeros(n, np.float64); stride = max(1, args.val_chunk_len - args.val_overlap)
    starts = list(range(0, max(n - args.val_chunk_len + 1, 1), stride)); starts.append(max(0, n - args.val_chunk_len))
    for lo in sorted(set(starts)):
        hi = min(n, lo + args.val_chunk_len)
        h = torch.tensor(well["h_x"][:, lo:hi][None], device=device)
        t = torch.tensor(well["t_x"][None], device=device)
        win = np.ones(hi - lo); edge = min(args.val_overlap // 2, (hi - lo) // 4)
        if edge:
            ramp = np.linspace(0.1, 1.0, edge)
            if lo > 0: win[:edge] = ramp
            if hi < n: win[-edge:] = ramp[::-1]
        for mode in modes:
            mh, mt = apply_mode(h, t, model.cfg.gr_channels, mode)
            total[mode][lo:hi] += model(mh, mt)["delta_s"][0].float().cpu().numpy() * win
        weight[lo:hi] += win
    return {mode: (values / np.maximum(weight, 1e-8)).astype(np.float32) for mode, values in total.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True); parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True); parser.add_argument("--wells", type=int, default=155)
    cli = parser.parse_args(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = json.loads(Path(cli.config).read_text(encoding="utf-8")); cfg = HiFormerGRMultiScaleConfig(**saved.pop("model"))
    args = SimpleNamespace(**saved); all_wells = base.available_wells(args); folds = base.load_fold_map(args, all_wells)
    val_wells = [well for well in all_wells if folds.get(well) == args.fold][:cli.wells]
    store = runner.Store(args); checkpoint = torch.load(cli.checkpoint, map_location=device, weights_only=False)
    model = HiFormerGRMultiScaleRegressor(cfg).to(device); model.load_state_dict(checkpoint["model_state_dict"]); model.eval()
    modes = ["full", "no_horizontal_gr", "no_typewell_gr", "raw_gr_only", "no_geometry", "no_type_axis"]
    rows = []
    for index, well_name in enumerate(val_wells):
        well = store.get(well_name); predictions = predict_modes(model, well, args, device, modes)
        mask = well["eval_mask"]
        for mode in modes:
            tvt = well["anchor_s"] + predictions[mode] - well["z"]
            rows.append({"well": well_name, "mode": mode,
                         "rmse": base.rmse(tvt[mask] - well["tvt"][mask])})
        if (index + 1) % 20 == 0:
            print(f"[hiformer-gr-audit] {index + 1}/{len(val_wells)}", flush=True)
    frame = pd.DataFrame(rows); full = frame[frame["mode"].eq("full")].set_index("well").rmse
    summary = frame.groupby("mode").rmse.agg(["mean", "median", "count"]).reset_index()
    summary["degradation_vs_full"] = summary["mode"].map(
        lambda mode: float((frame[frame["mode"].eq(mode)].set_index("well").rmse - full).mean())
    )
    out = Path(cli.out); out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out.with_suffix(".csv"), index=False); out.write_text(summary.to_string(index=False) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
