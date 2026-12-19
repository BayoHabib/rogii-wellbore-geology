#!/usr/bin/env python3
"""Evaluate sequential decoders on anisotropic aligner logits.

The U-Net outputs a row-wise distribution P(TVT | MD).  Argmax decodes every
row independently, which is brittle when several nearby modes have comparable
probability.  This script compares raw point decoders with banded dynamic
programming decoders that use the logits as emissions and a local slope prior
as transition regularization.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from run_anisotropic_unet_alignment import AnisotropicUNetAligner  # noqa: E402
from run_real_anisotropic_unet_training import RealNPZAlignmentDataset, load_index, split_fold  # noqa: E402


def rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    win = max(3, int(win) | 1)
    if len(x) < win:
        return np.full_like(x, np.nanmean(x), dtype=float)
    pad = win // 2
    y = np.pad(x, (pad, pad), mode="edge")
    k = np.ones(win, dtype=float) / float(win)
    return np.convolve(y, k, mode="valid")[: len(x)]


def rmse(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(x * x)))


def mae(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan")
    return float(np.mean(np.abs(x)))


def probs_to_paths(logits: np.ndarray, temperature: float) -> dict[str, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    z = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(z)
    probs /= np.sum(probs, axis=1, keepdims=True)
    sharp_z = logits / float(temperature)
    sharp_z = sharp_z - np.max(sharp_z, axis=1, keepdims=True)
    sharp_probs = np.exp(sharp_z)
    sharp_probs /= np.sum(sharp_probs, axis=1, keepdims=True)
    grid = np.arange(logits.shape[1], dtype=float)
    return {
        "argmax": np.argmax(logits, axis=1).astype(float),
        "expect": (probs * grid[None, :]).sum(axis=1),
        "sharp": (sharp_probs * grid[None, :]).sum(axis=1),
        "probs": probs,
        "sharp_probs": sharp_probs,
    }


def neg_log_probs(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - np.max(z, axis=1, keepdims=True)
    logsum = np.log(np.sum(np.exp(z), axis=1, keepdims=True))
    logp = z - logsum
    return -logp.astype(np.float32)


def entropy_and_margin(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs = np.asarray(probs, dtype=float)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(axis=1) / np.log(probs.shape[1])
    part = np.partition(probs, kth=-2, axis=1)
    top1 = part[:, -1]
    top2 = part[:, -2]
    return entropy.astype(float), (top1 - top2).astype(float)


def make_adaptive_lambda(base_weight: float, probs: np.ndarray, margin_ref: float, entropy_scale: float, margin_scale: float) -> np.ndarray:
    entropy, margin = entropy_and_margin(probs)
    margin_conf = np.clip(margin / max(float(margin_ref), 1e-6), 0.0, 1.0)
    return float(base_weight) * (1.0 + float(entropy_scale) * entropy + float(margin_scale) * (1.0 - margin_conf))


def banded_dp_decode(
    emission: np.ndarray,
    max_step: int,
    lambda_row: np.ndarray | float,
    delta_prior: np.ndarray | float = 0.0,
    power: float = 1.0,
    jump_weight: float = 0.0,
) -> np.ndarray:
    """Banded first-order Viterbi with optional local slope prior.

    The transition penalty is:

        lambda_i * |delta - delta_prior_i|**power + jump_weight * |delta|

    This suppresses independent row-wise mode switching while still allowing
    non-zero and changing slope when the prior suggests it.
    """

    emission = np.asarray(emission, dtype=np.float32)
    h, w = emission.shape
    max_step = int(max(1, max_step))
    deltas = np.arange(-max_step, max_step + 1, dtype=int)
    if np.isscalar(lambda_row):
        lam = np.full(h, float(lambda_row), dtype=np.float32)
    else:
        lam = np.asarray(lambda_row, dtype=np.float32)
    if np.isscalar(delta_prior):
        prior = np.full(h, float(delta_prior), dtype=np.float32)
    else:
        prior = np.asarray(delta_prior, dtype=np.float32)
    dp = emission[0].astype(np.float32).copy()
    back = np.zeros((h, w), dtype=np.int16)
    inf = np.float32(1e20)
    for i in range(1, h):
        best = np.full(w, inf, dtype=np.float32)
        best_delta = np.zeros(w, dtype=np.int16)
        row_lam = float(lam[i])
        row_prior = float(prior[i])
        for d in deltas:
            trans = row_lam * (abs(float(d) - row_prior) ** float(power)) + float(jump_weight) * abs(float(d))
            if d >= 0:
                cand = dp[: w - d] + trans
                target = slice(d, w)
            else:
                cand = dp[-d:] + trans
                target = slice(0, w + d)
            cur = best[target]
            update = cand < cur
            if np.any(update):
                cur[update] = cand[update]
                best[target] = cur
                bd = best_delta[target]
                bd[update] = d
                best_delta[target] = bd
        dp = best + emission[i]
        back[i] = best_delta
    path = np.zeros(h, dtype=np.int64)
    path[-1] = int(np.argmin(dp))
    for i in range(h - 1, 0, -1):
        path[i - 1] = int(np.clip(path[i] - int(back[i, path[i]]), 0, w - 1))
    return path.astype(float)


def idx_to_ft(idx_path: np.ndarray, tvt_grid: np.ndarray) -> np.ndarray:
    return np.interp(np.asarray(idx_path, dtype=float), np.arange(len(tvt_grid), dtype=float), tvt_grid.astype(float))


def evaluate_paths(paths: dict[str, np.ndarray], tvt_grid: np.ndarray, target_ft: np.ndarray, hidden: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for name, idx_path in paths.items():
        pred_ft = idx_to_ft(idx_path, tvt_grid)
        err = pred_ft[hidden] - target_ft[hidden]
        out[f"{name}_rmse_ft"] = rmse(err)
        out[f"{name}_mae_ft"] = mae(err)
        out[f"{name}_p95_ft"] = float(np.nanpercentile(np.abs(err), 95)) if np.isfinite(err).any() else float("nan")
        out[f"{name}_jump_p95_ft"] = float(np.nanpercentile(np.abs(np.diff(pred_ft)), 95)) if len(pred_ft) > 1 else float("nan")
    return out


@torch.no_grad()
def evaluate_dataset(model, loader, device: torch.device, args: argparse.Namespace) -> tuple[pd.DataFrame, list[dict]]:
    model.eval()
    rows: list[dict] = []
    payloads: list[dict] = []
    weights = [float(x) for x in str(args.weights).split(",") if str(x).strip()]
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        logits_t = model(x)
        logits_np = logits_t.detach().cpu().numpy()
        tvt_grid_np = batch["tvt_grid"].numpy()
        target_ft_np = batch["target_tvt_ft"].numpy()
        visible_np = batch["visible_mask"].numpy() > 0.5
        md_np = batch["md"].numpy()
        for b in range(int(x.shape[0])):
            logits = logits_np[b].astype(np.float32)
            tvt_grid = tvt_grid_np[b].astype(float)
            target_ft = target_ft_np[b].astype(float)
            hidden = (~visible_np[b]) & np.isfinite(target_ft)
            if int(hidden.sum()) < 16:
                continue
            raw = probs_to_paths(logits, temperature=float(args.sharp_temperature))
            emission = neg_log_probs(logits, temperature=float(args.emission_temperature))
            sharp_smoothed = rolling_mean(raw["sharp"], int(args.prior_window))
            delta_prior = np.r_[0.0, np.diff(sharp_smoothed)]
            paths: dict[str, np.ndarray] = {
                "argmax": raw["argmax"],
                "expect": raw["expect"],
                "sharp": raw["sharp"],
            }
            probs_for_adapt = raw["probs"]
            for weight in weights:
                tag = str(weight).replace(".", "p")
                paths[f"dp_flat_w{tag}"] = banded_dp_decode(
                    emission,
                    max_step=int(args.max_step),
                    lambda_row=weight,
                    delta_prior=0.0,
                    power=float(args.power),
                    jump_weight=float(args.jump_weight),
                )
                paths[f"dp_slope_w{tag}"] = banded_dp_decode(
                    emission,
                    max_step=int(args.max_step),
                    lambda_row=weight,
                    delta_prior=delta_prior,
                    power=float(args.power),
                    jump_weight=float(args.jump_weight),
                )
                lam = make_adaptive_lambda(
                    weight,
                    probs_for_adapt,
                    margin_ref=float(args.margin_ref),
                    entropy_scale=float(args.entropy_scale),
                    margin_scale=float(args.margin_scale),
                )
                paths[f"dp_adapt_w{tag}"] = banded_dp_decode(
                    emission,
                    max_step=int(args.max_step),
                    lambda_row=lam,
                    delta_prior=delta_prior,
                    power=float(args.power),
                    jump_weight=float(args.jump_weight),
                )
            row = {
                "well_id": str(batch["well_id"][b]),
                "n_hidden": int(hidden.sum()),
                "bin_width_ft": float(np.nanmedian(np.diff(tvt_grid))) if len(tvt_grid) > 1 else float("nan"),
            }
            row.update(evaluate_paths(paths, tvt_grid, target_ft, hidden))
            rows.append(row)
            best_name = min([k[:-8] for k in row if k.endswith("_rmse_ft")], key=lambda name: row[f"{name}_rmse_ft"])
            payloads.append(
                {
                    "well_id": row["well_id"],
                    "md": md_np[b].astype(float),
                    "target_ft": target_ft,
                    "visible": visible_np[b],
                    "paths": {k: idx_to_ft(v, tvt_grid) for k, v in paths.items()},
                    "best_name": best_name,
                    "argmax_rmse": row["argmax_rmse_ft"],
                    "best_rmse": row[f"{best_name}_rmse_ft"],
                }
            )
    return pd.DataFrame(rows), payloads


def summarize(df: pd.DataFrame) -> dict:
    out: dict[str, float | str | int] = {"n_wells": int(len(df))}
    if len(df) == 0:
        return out
    weights = df["n_hidden"].to_numpy(float)
    weights = weights / max(float(weights.sum()), 1.0)
    methods = sorted({c[:-8] for c in df.columns if c.endswith("_rmse_ft")})
    best_method = None
    best_weighted = float("inf")
    for method in methods:
        vals = df[f"{method}_rmse_ft"].to_numpy(float)
        weighted = float(np.nansum(vals * weights))
        out[f"{method}_rmse_ft_weighted"] = weighted
        out[f"{method}_rmse_ft_median"] = float(np.nanmedian(vals))
        out[f"{method}_mae_ft_weighted"] = float(np.nansum(df[f"{method}_mae_ft"].to_numpy(float) * weights))
        if weighted < best_weighted:
            best_weighted = weighted
            best_method = method
    out["best_method_weighted_rmse"] = str(best_method)
    out["best_weighted_rmse_ft"] = float(best_weighted)
    return out


def plot_case(payload: dict, out_path: Path, methods: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(16, 5.5), constrained_layout=True)
    md = payload["md"]
    ax.plot(md, payload["target_ft"], color="black", lw=1.4, label="true")
    for method in methods:
        if method in payload["paths"]:
            lw = 1.1 if method.startswith("dp_") else 0.8
            ax.plot(md, payload["paths"][method], lw=lw, alpha=0.9, label=method)
    ax.scatter(md[payload["visible"]], payload["target_ft"][payload["visible"]], s=5, color="#2563eb", label="visible")
    ax.set_title(
        f"{payload['well_id']} | argmax RMSE={payload['argmax_rmse']:.2f} ft | best={payload['best_name']} {payload['best_rmse']:.2f} ft"
    )
    ax.set_xlabel("MD")
    ax.set_ylabel("TVT ft")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def export_plots(df: pd.DataFrame, payloads: list[dict], out_dir: Path, n_cases: int, summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {p["well_id"]: p for p in payloads}
    best = str(summary.get("best_method_weighted_rmse", "sharp"))
    methods = ["argmax", "sharp", best]
    metric = f"{best}_rmse_ft"
    rank = df.assign(improvement=df["argmax_rmse_ft"] - df[metric]).sort_values("improvement", ascending=False)
    for i, row in enumerate(rank.head(n_cases).itertuples(), start=1):
        payload = by_id.get(row.well_id)
        if payload is None:
            continue
        plot_case(payload, out_dir / f"improve_{i:02d}__{row.well_id}.png", methods=methods)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--n-md", type=int, default=512)
    ap.add_argument("--n-tvt", type=int, default=512)
    ap.add_argument("--tvt-margin", type=float, default=128.0)
    ap.add_argument("--base", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--sharp-temperature", type=float, default=0.5)
    ap.add_argument("--emission-temperature", type=float, default=0.75)
    ap.add_argument("--weights", default="0.02,0.05,0.1,0.2")
    ap.add_argument("--max-step", type=int, default=32)
    ap.add_argument("--prior-window", type=int, default=21)
    ap.add_argument("--power", type=float, default=1.0)
    ap.add_argument("--jump-weight", type=float, default=0.0)
    ap.add_argument("--margin-ref", type=float, default=0.05)
    ap.add_argument("--entropy-scale", type=float, default=1.5)
    ap.add_argument("--margin-scale", type=float, default=1.5)
    ap.add_argument("--plot-cases", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_cfg = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    out_dir = args.out_dir or (args.run_dir / "adaptive_decoder_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)

    paths = load_index(args.npz_root, "train")
    _, val_paths = split_fold(paths, args.fold, args.n_folds)
    if args.max_wells > 0:
        val_paths = val_paths[: args.max_wells]
    ds = RealNPZAlignmentDataset(
        val_paths,
        int(args.n_md),
        int(args.n_tvt),
        float(args.tvt_margin),
        min_visible=64,
        min_eval=64,
        return_meta=True,
    )
    loader = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=(device.type == "cuda"),
        persistent_workers=int(args.num_workers) > 0,
    )
    in_ch = int(ds[0]["x"].shape[0])
    base = int(args.base if args.base is not None else run_cfg["base"])
    model = AnisotropicUNetAligner(in_ch=in_ch, base=base, dropout=0.0).to(device)
    state = torch.load(args.run_dir / "best_model.pt", map_location=device)
    model.load_state_dict(state)

    df, payloads = evaluate_dataset(model, loader, device, args)
    df.to_csv(out_dir / "per_well_decoder_metrics.csv", index=False)
    summary = {
        "run_dir": str(args.run_dir),
        "npz_root": str(args.npz_root),
        "fold": int(args.fold),
        "n_md": int(args.n_md),
        "n_tvt": int(args.n_tvt),
        "max_step": int(args.max_step),
        "prior_window": int(args.prior_window),
        "weights": str(args.weights),
        "sharp_temperature": float(args.sharp_temperature),
        "emission_temperature": float(args.emission_temperature),
        **summarize(df),
    }
    (out_dir / "decoder_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export_plots(df, payloads, out_dir / "figures", int(args.plot_cases), summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
