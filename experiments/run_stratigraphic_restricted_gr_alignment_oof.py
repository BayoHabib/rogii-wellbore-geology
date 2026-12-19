#!/usr/bin/env python3
"""Restricted typewell GR alignment with a bidirectional TVT path decoder.

The admissible typewell memory is selected from the last visible TVT and the
typewell geology intervals.  The network sees only GR-derived channels.  The
decoder is symmetric in TVT: positive and negative local slopes are allowed.
There is no anchor blend and no future TVT input in the prediction.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.contextual_typewell_reader import ContextualReaderConfig, ContextualTypewellReader  # noqa: E402

SURFACES = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    finite = np.isfinite(x)
    if not finite.any():
        return np.zeros_like(x)
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    scale = 1.4826 * mad if mad > 1e-6 else float(np.nanstd(x))
    scale = scale if np.isfinite(scale) and scale > 1e-6 else 1.0
    return np.nan_to_num((x - med) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def fill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    ok = np.isfinite(x)
    if not ok.any():
        return np.zeros_like(x)
    out = x.copy()
    ids = np.arange(len(x))
    out[~ok] = np.interp(ids[~ok], ids[ok], x[ok])
    return out


def moving(x: np.ndarray, width: int) -> np.ndarray:
    width = max(int(width), 1)
    if width % 2 == 0:
        width += 1
    pad = width // 2
    return np.convolve(np.pad(x, (pad, pad), mode="edge"), np.ones(width) / width, mode="valid").astype(np.float32)


def gr_features(gr: np.ndarray, axis: np.ndarray) -> np.ndarray:
    valid = np.isfinite(gr)
    raw = fill(robust_z(gr))
    short, medium, long = moving(raw, 9), moving(raw, 33), moving(raw, 129)
    da = np.gradient(axis.astype(np.float64))
    da[np.abs(da) < 1e-6] = 1.0
    grad = np.clip(np.gradient(raw.astype(np.float64)) / da, -3.0, 3.0).astype(np.float32)
    return np.stack([raw, short, medium, long, raw - short, short - medium, grad, valid.astype(np.float32)]).astype(np.float32)


def typewell_ranges(t: pd.DataFrame) -> np.ndarray:
    g = t["Geology"].fillna("").astype(str).str.strip().to_numpy()
    tvt = t["TVT"].to_numpy(float)
    finite = np.isfinite(tvt)
    out = np.full((7, 2), np.nan, np.float32)
    if not finite.any():
        return out
    tops = [np.min(tvt[finite & (g == name)]) if np.any(finite & (g == name)) else np.nan for name in SURFACES]
    edges = [float(np.min(tvt[finite])), *tops, float(np.max(tvt[finite]))]
    for interval in range(7):
        lo, hi = edges[interval], edges[interval + 1]
        unit = 6 - interval
        if np.isfinite(lo) and np.isfinite(hi) and hi >= lo:
            out[unit] = (lo, hi)
    return out


def anchor_unit(tvt_input: np.ndarray, ranges: np.ndarray) -> int | None:
    known = np.flatnonzero(np.isfinite(tvt_input))
    if not len(known):
        return None
    value = float(tvt_input[known[-1]])
    ok = np.all(np.isfinite(ranges), axis=1) & (value >= ranges[:, 0]) & (value <= ranges[:, 1] + 1e-4)
    ids = np.flatnonzero(ok)
    return int(ids[0]) if len(ids) else None


def range_labels(values: np.ndarray, ranges: np.ndarray) -> np.ndarray:
    labels = np.full(len(values), -100, dtype=np.int64)
    for unit in range(len(ranges)):
        lo, hi = ranges[unit]
        if np.isfinite(lo) and np.isfinite(hi):
            labels[np.isfinite(values) & (values >= lo - 1e-4) & (values <= hi + 1e-4)] = unit
    return labels


def load_well(data_dir: Path, well: str, support_neighbors: int, raw_gr_only: bool = False) -> dict:
    root = data_dir / "train"
    horizontal_path = root / f"{well}__horizontal_well.csv"
    h = pd.read_csv(horizontal_path) if horizontal_path.exists() else None
    typewell_path = root / f"{well}__typewell.csv"
    if h is not None and typewell_path.exists():
        t = pd.read_csv(typewell_path)
        md = h["MD"].to_numpy(np.float32)
        tvt = h["TVT"].to_numpy(np.float32)
        tvt_input = h["TVT_input"].to_numpy(np.float32)
        h_gr = h["GR"].to_numpy(np.float32)
        t_tvt = t["TVT"].to_numpy(np.float32)
        t_gr = t["GR"].to_numpy(np.float32)
        ranges = typewell_ranges(t)
    else:
        # RunPod keeps the compact NPZ plus the stratigraphic label cache but
        # may omit the wide typewell CSVs.
        data_root = data_dir.parents[1]
        npz_path = data_root / "npz" / "rogii" / "train" / f"{well}.npz"
        label_path = data_root / "npz" / "stratigraphic_support_v1" / "train" / f"{well}.npz"
        with np.load(npz_path, allow_pickle=False) as z:
            md = z["h_MD"].astype(np.float32)
            tvt = z["h_TVT"].astype(np.float32)
            tvt_input = z["h_TVT_input"].astype(np.float32)
            h_gr = z["h_GR"].astype(np.float32)
            t_tvt = z["t_TVT"].astype(np.float32)
            t_gr = z["t_GR"].astype(np.float32)
        with np.load(label_path, allow_pickle=False) as z:
            ranges = z["typewell_ranges"].astype(np.float32)
    unit = anchor_unit(tvt_input, ranges)
    t_zone = range_labels(t_tvt, ranges)
    h_zone = range_labels(tvt, ranges)
    keep = np.ones(len(t_tvt), dtype=bool)
    if support_neighbors >= 0 and unit is not None:
        units = np.arange(7)
        selected = np.abs(units - unit) <= int(support_neighbors)
        valid_ranges = ranges[selected] 
        if np.any(np.all(np.isfinite(valid_ranges), axis=1)):
            lo, hi = np.nanmin(valid_ranges[:, 0]), np.nanmax(valid_ranges[:, 1])
            keep = np.isfinite(t_tvt) & (t_tvt >= lo - 1e-4) & (t_tvt <= hi + 1e-4)
    keep &= np.isfinite(t_tvt)
    if keep.sum() < 16:
        keep = np.isfinite(t_tvt)
    eval_mask = np.isfinite(h_gr) & np.isfinite(tvt) & ~np.isfinite(tvt_input)
    train_mask = np.isfinite(h_gr) & np.isfinite(tvt)
    if raw_gr_only:
        h_features = np.stack([robust_z(h_gr), np.isfinite(h_gr).astype(np.float32)]).astype(np.float32)
        t_features = np.stack([robust_z(t_gr[keep]), np.isfinite(t_gr[keep]).astype(np.float32)]).astype(np.float32)
    else:
        h_features = gr_features(h_gr, md)
        t_features = gr_features(t_gr, t_tvt)[:, keep]
    return {
        "well": well,
        "h_x": h_features,
        "t_x": t_features,
        "h_zone": h_zone,
        "t_zone": t_zone[keep],
        "tvt_grid": t_tvt[keep],
        "md": md,
        "true": tvt,
        "train_mask": train_mask,
        "eval_mask": eval_mask,
        "anchor": float(tvt_input[np.flatnonzero(np.isfinite(tvt_input))[-1]]) if np.isfinite(tvt_input).any() else float(tvt[0]),
        "anchor_unit": unit,
    }


def folds(wells: list[str], n: int, fold: int) -> tuple[list[str], list[str]]:
    val = [w for i, w in enumerate(wells) if i % n == fold]
    return [w for w in wells if w not in set(val)], val


def gaussian_target(grid: torch.Tensor, target: torch.Tensor, sigma: float) -> torch.Tensor:
    y = torch.exp(-0.5 * ((grid[None, :, :] - target[:, :, None]) / max(sigma, 1e-4)) ** 2)
    return y / y.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def safe_zone_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = logits.reshape(-1, logits.shape[-1])
    labels = labels.reshape(-1)
    valid = labels.ge(0)
    if not valid.any():
        return logits.sum() * 0.0
    return F.cross_entropy(logits[valid], labels[valid])


def ruler_margin_loss(logits: torch.Tensor, grid: torch.Tensor, target: torch.Tensor, exclusion_ft: float, margin: float) -> torch.Tensor:
    """Force the true graduation to beat non-local competing graduations."""
    if grid.ndim == 2:
        grid = grid[0]
    positive = torch.argmin((grid[None, :] - target[:, :, None]).abs(), dim=-1)
    pos = logits.gather(-1, positive[..., None]).squeeze(-1)
    nonlocal_mask = (grid[None, None, :] - target[:, :, None]).abs() > float(exclusion_ft)
    negative = logits.masked_fill(~nonlocal_mask, -1.0e4).max(dim=-1).values
    return F.relu(float(margin) - pos + negative).mean()


@torch.no_grad()
def symmetric_viterbi(logits: np.ndarray, grid: np.ndarray, md: np.ndarray, start: int, start_value: float, radius: int, transition_weight: float) -> np.ndarray:
    """Decode a path with a symmetric local transition support."""
    n, m = logits.shape
    path = np.full(n, np.nan, np.float32)
    if start >= n - 1:
        path[:] = start_value
        return path
    future = np.arange(start + 1, n)
    dp = np.full(m, -1e30, np.float64)
    first = future[0]
    dm = max(float(md[first] - md[start]), 1e-6)
    delta = grid - float(start_value)
    dp[:] = logits[first] - transition_weight * (delta / dm) ** 2
    back = np.full((len(future), m), -1, np.int32)
    for ti in range(1, len(future)):
        i, prev_i = future[ti], future[ti - 1]
        dm = max(float(md[i] - md[prev_i]), 1e-6)
        new = np.full(m, -1e30, np.float64)
        for j in range(m):
            lo, hi = max(0, j - radius), min(m, j + radius + 1)
            prev = np.arange(lo, hi)
            trans = transition_weight * ((grid[j] - grid[prev]) / dm) ** 2
            k = int(np.argmax(dp[prev] - trans))
            new[j] = float(logits[i, j]) + dp[prev[k]] - float(trans[k])
            back[ti, j] = prev[k]
        dp = new
    j = int(np.argmax(dp))
    for ti in range(len(future) - 1, -1, -1):
        path[future[ti]] = grid[j]
        if ti:
            j = int(back[ti, j])
    path[: start + 1] = start_value
    return path


def metrics(frames: list[pd.DataFrame]) -> tuple[dict, pd.DataFrame]:
    all_df = pd.concat(frames, ignore_index=True)
    per = []
    for well, g in all_df[all_df.eval_mask].groupby("well"):
        y = g.TVT_true.to_numpy(float)
        row = {"well": well, "rmse_raw": float(np.sqrt(np.mean((g.TVT_raw - y) ** 2))), "rmse_viterbi": float(np.sqrt(np.mean((g.TVT_viterbi - y) ** 2))), "rmse_anchor": float(np.sqrt(np.mean((g.TVT_anchor - y) ** 2))), "n": len(g)}
        per.append(row)
    p = pd.DataFrame(per)
    return {"mean_rmse_raw": float(p.rmse_raw.mean()), "mean_rmse_viterbi": float(p.rmse_viterbi.mean()), "mean_rmse_anchor": float(p.rmse_anchor.mean()), "point_rmse_raw": float(np.sqrt(np.mean((all_df.loc[all_df.eval_mask, 'TVT_raw'] - all_df.loc[all_df.eval_mask, 'TVT_true']) ** 2))), "point_rmse_viterbi": float(np.sqrt(np.mean((all_df.loc[all_df.eval_mask, 'TVT_viterbi'] - all_df.loc[all_df.eval_mask, 'TVT_true']) ** 2)))}, p


def make_model(channels: int, args, device: torch.device) -> ContextualTypewellReader:
    cfg = ContextualReaderConfig(h_in=channels, t_in=channels, hidden=args.hidden, n_blocks=args.blocks, dilations=(1, 2, 4, 8), dropout=args.dropout, temperature=args.temperature, transition_mode="mean_gaussian", init_from_anchor=False, anchor_prior_weight=0.0, zone_classes=7 if args.zone_weight > 0 else 0, zone_match_weight=args.zone_weight)
    return ContextualTypewellReader(cfg).to(device)


def decode(model: nn.Module, w: dict, args, device: torch.device) -> pd.DataFrame:
    model.eval()
    n = len(w["md"]); raw = np.full(n, np.nan, np.float32); scores_all = np.full((n, len(w["tvt_grid"])), -1e30, np.float32)
    tx = torch.as_tensor(w["t_x"][None], dtype=torch.float32, device=device)
    grid = torch.as_tensor(w["tvt_grid"][None], dtype=torch.float32, device=device)
    for lo in range(0, n, args.val_chunk):
        hi = min(n, lo + args.val_chunk)
        hx = torch.as_tensor(w["h_x"][None, :, lo:hi], dtype=torch.float32, device=device)
        out = model(hx, tx, sequential=False)
        raw[lo:hi] = out["belief"].mul(grid[:, None, :]).sum(-1)[0].detach().cpu().numpy()
        scores_all[lo:hi] = out["belief_logits"][0].detach().cpu().numpy()
    visible = np.flatnonzero(~w["eval_mask"])
    start = int(visible[-1]) if len(visible) else 0
    vit = symmetric_viterbi(scores_all, w["tvt_grid"], w["md"], start, w["anchor"], args.radius, args.transition_weight)
    anchor = np.full(n, w["anchor"], np.float32)
    return pd.DataFrame({"well": w["well"], "MD": w["md"], "TVT_true": w["true"], "TVT_raw": raw, "TVT_viterbi": vit, "TVT_anchor": anchor, "eval_mask": w["eval_mask"]})


def run(args) -> None:
    seed_all(args.seed + args.fold)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir = Path(args.data_dir)
    csv_wells = sorted(p.name.split("__")[0] for p in (data_dir / "train").glob("*__horizontal_well.csv"))
    if csv_wells:
        wells = csv_wells
    else:
        npz_root = data_dir.parents[1] / "npz" / "rogii" / "train"
        wells = sorted(p.stem for p in npz_root.glob("*.npz"))
    if args.limit_wells: wells = wells[:args.limit_wells]
    train_ids, val_ids = folds(wells, args.n_folds, args.fold)
    train = [load_well(data_dir, w, args.support_neighbors, args.raw_gr_only) for w in train_ids]
    val = [load_well(data_dir, w, args.support_neighbors, args.raw_gr_only) for w in val_ids]
    model = make_model(train[0]["h_x"].shape[0], args, device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    out_dir = Path(args.out_dir) / f"fold{args.fold}"; out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed + args.fold)
    best = math.inf; history = []
    print(f"[restricted-gr] device={device} train={len(train)} val={len(val)} support_neighbors={args.support_neighbors}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train(); losses=[]; t0=time.time()
        for step in range(args.steps_per_epoch):
            w = train[int(rng.integers(len(train)))]; ids = np.flatnonzero(w["train_mask"]); center=int(rng.choice(ids)); lo=max(0, min(center-args.crop_len//2, len(w["md"])-args.crop_len)); hi=min(len(w["md"]), lo+args.crop_len); lo=max(0,hi-args.crop_len)
            hx=torch.as_tensor(w["h_x"][None,:,lo:hi],dtype=torch.float32,device=device); tx=torch.as_tensor(w["t_x"][None],dtype=torch.float32,device=device); grid=torch.as_tensor(w["tvt_grid"][None],dtype=torch.float32,device=device); target=torch.as_tensor(w["true"][None,lo:hi],dtype=torch.float32,device=device)
            out=model(hx,tx,sequential=False); soft=gaussian_target(grid,target,args.sigma_tvt); loss=-(soft*out["belief_logits"].log_softmax(-1)).sum(-1).mean()
            if args.ruler_margin_weight > 0:
                loss = loss + args.ruler_margin_weight * ruler_margin_loss(out["belief_logits"], grid, target, args.ruler_exclusion_ft, args.ruler_margin_logit)
            if args.zone_weight > 0:
                hz=torch.as_tensor(w["h_zone"][lo:hi][None],dtype=torch.long,device=device)
                tz=torch.as_tensor(w["t_zone"][None],dtype=torch.long,device=device)
                loss=loss + args.zone_loss_weight * (safe_zone_ce(out["zone_logits_h"],hz) + safe_zone_ce(out["zone_logits_t"],tz))
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip); opt.step(); losses.append(float(loss.detach().cpu()))
        frames=[decode(model,w,args,device) for w in val]; met, per=metrics(frames); row={"epoch":epoch,"loss":float(np.mean(losses)),**met,"sec":time.time()-t0}; history.append(row); print(f"[restricted-gr] ep={epoch:03d} loss={row['loss']:.4f} raw={row['mean_rmse_raw']:.3f} viterbi={row['mean_rmse_viterbi']:.3f} anchor={row['mean_rmse_anchor']:.3f} sec={row['sec']:.1f}",flush=True)
        if np.isfinite(row["mean_rmse_viterbi"]) and row["mean_rmse_viterbi"] < best:
            best=row["mean_rmse_viterbi"]; torch.save({"model":model.state_dict(),"args":vars(args),"channels":train[0]["h_x"].shape[0]},out_dir/"best.pt"); pd.concat(frames,ignore_index=True).to_csv(out_dir/"oof_predictions.csv",index=False); per.to_csv(out_dir/"per_well_metrics.csv",index=False)
    (out_dir/"metrics.json").write_text(json.dumps(history,indent=2),encoding="utf-8")


def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--data-dir",default="data/raw/rogii-wellbore-geology-prediction"); p.add_argument("--out-dir",default="outputs/stratigraphic_restricted_gr_alignment_oof"); p.add_argument("--fold",type=int,default=0); p.add_argument("--n-folds",type=int,default=5); p.add_argument("--limit-wells",type=int,default=0); p.add_argument("--seed",type=int,default=42); p.add_argument("--device",default=""); p.add_argument("--epochs",type=int,default=20); p.add_argument("--steps-per-epoch",type=int,default=500); p.add_argument("--crop-len",type=int,default=384); p.add_argument("--val-chunk",type=int,default=768); p.add_argument("--hidden",type=int,default=64); p.add_argument("--blocks",type=int,default=4); p.add_argument("--dropout",type=float,default=.05); p.add_argument("--temperature",type=float,default=.07); p.add_argument("--sigma-tvt",dest="sigma_tvt",type=float,default=1.0); p.add_argument("--lr",type=float,default=2e-4); p.add_argument("--weight-decay",type=float,default=1e-4); p.add_argument("--grad-clip",type=float,default=1.0); p.add_argument("--support-neighbors",type=int,default=-1); p.add_argument("--raw-gr-only",action="store_true"); p.add_argument("--zone-weight",type=float,default=0.0); p.add_argument("--zone-loss-weight",type=float,default=0.5); p.add_argument("--ruler-margin-weight",type=float,default=0.0); p.add_argument("--ruler-exclusion-ft",type=float,default=20.0); p.add_argument("--ruler-margin-logit",type=float,default=.5); p.add_argument("--radius",type=int,default=4); p.add_argument("--transition-weight",type=float,default=0.04); p.add_argument("--patience",type=int,default=0); return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
