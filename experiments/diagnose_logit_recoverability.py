#!/usr/bin/env python3
"""Diagnose whether the correct TVT path is recoverable from alignment logits.

Post-hoc decoders can only choose among modes that the model already assigns
probability to.  This script separates decoder failure from representation
failure by measuring the rank and probability mass of the true TVT target in
each row-wise logit distribution.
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


def rmse(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x * x))) if len(x) else float("nan")


def mae(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(np.abs(x))) if len(x) else float("nan")


def idx_to_ft(idx: np.ndarray, tvt_grid: np.ndarray) -> np.ndarray:
    return np.interp(np.asarray(idx, dtype=float), np.arange(len(tvt_grid), dtype=float), tvt_grid.astype(float))


def softmax_np(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z -= np.max(z, axis=1, keepdims=True)
    p = np.exp(z)
    p /= np.sum(p, axis=1, keepdims=True)
    return p


def summarize_errors(pred_ft: np.ndarray, target_ft: np.ndarray, mask: np.ndarray, prefix: str) -> dict[str, float]:
    err = pred_ft[mask] - target_ft[mask]
    return {
        f"{prefix}_rmse_ft": rmse(err),
        f"{prefix}_mae_ft": mae(err),
        f"{prefix}_p95_ft": float(np.nanpercentile(np.abs(err), 95)) if np.isfinite(err).any() else float("nan"),
    }


def compute_case_metrics(
    logits: np.ndarray,
    target_idx: np.ndarray,
    target_ft: np.ndarray,
    tvt_grid: np.ndarray,
    hidden: np.ndarray,
    temperature: float,
    topks: list[int],
    radii_ft: list[float],
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    h, w = logits.shape
    probs = softmax_np(logits, temperature=1.0)
    sharp = softmax_np(logits, temperature=temperature)
    grid_idx = np.arange(w, dtype=float)
    argmax_idx = np.argmax(logits, axis=1).astype(float)
    expect_idx = (probs * grid_idx[None, :]).sum(axis=1)
    sharp_idx = (sharp * grid_idx[None, :]).sum(axis=1)
    argmax_ft = idx_to_ft(argmax_idx, tvt_grid)
    expect_ft = idx_to_ft(expect_idx, tvt_grid)
    sharp_ft = idx_to_ft(sharp_idx, tvt_grid)

    target_idx_safe = np.clip(target_idx.astype(int), 0, w - 1)
    p_true = probs[np.arange(h), target_idx_safe]
    rank_true = 1 + np.sum(probs > p_true[:, None], axis=1)
    top2 = np.partition(probs, -2, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0)), axis=1) / np.log(float(w))

    row = {}
    row.update(summarize_errors(argmax_ft, target_ft, hidden, "argmax"))
    row.update(summarize_errors(expect_ft, target_ft, hidden, "expect"))
    row.update(summarize_errors(sharp_ft, target_ft, hidden, "sharp"))

    hidden_idx = np.flatnonzero(hidden)
    for radius in radii_ft:
        band = np.abs(tvt_grid[None, :] - target_ft[:, None]) <= float(radius)
        mass = np.sum(probs * band, axis=1)
        tag = str(radius).replace(".", "p")
        row[f"mass_{tag}ft_mean"] = float(np.nanmean(mass[hidden])) if len(hidden_idx) else float("nan")
        row[f"mass_{tag}ft_p10"] = float(np.nanpercentile(mass[hidden], 10)) if len(hidden_idx) else float("nan")

    top_order = np.argsort(-probs, axis=1)
    oracle_paths: dict[int, np.ndarray] = {}
    for k in topks:
        kk = min(int(k), w)
        cand = top_order[:, :kk]
        cand_ft = tvt_grid[cand]
        dist = np.abs(cand_ft - target_ft[:, None])
        best_pos = np.argmin(dist, axis=1)
        best_ft = cand_ft[np.arange(h), best_pos]
        oracle_paths[k] = best_ft
        err = best_ft[hidden] - target_ft[hidden]
        row[f"oracle_top{k}_rmse_ft"] = rmse(err)
        row[f"oracle_top{k}_mae_ft"] = mae(err)
        for radius in (5.0, 10.0, 20.0):
            tag = str(radius).replace(".", "p")
            row[f"top{k}_hit_{tag}ft"] = float(np.mean(np.abs(err) <= radius)) if len(err) else float("nan")

    row["true_rank_median"] = float(np.nanmedian(rank_true[hidden])) if len(hidden_idx) else float("nan")
    row["true_rank_p90"] = float(np.nanpercentile(rank_true[hidden], 90)) if len(hidden_idx) else float("nan")
    row["p_true_mean"] = float(np.nanmean(p_true[hidden])) if len(hidden_idx) else float("nan")
    row["entropy_mean"] = float(np.nanmean(entropy[hidden])) if len(hidden_idx) else float("nan")
    row["margin_mean"] = float(np.nanmean(margin[hidden])) if len(hidden_idx) else float("nan")

    payload = {
        "probs": probs,
        "argmax_ft": argmax_ft,
        "expect_ft": expect_ft,
        "sharp_ft": sharp_ft,
        "oracle_top20_ft": oracle_paths.get(20, oracle_paths[max(topks)]),
        "rank_true": rank_true.astype(float),
        "p_true": p_true,
        "entropy": entropy,
        "margin": margin,
    }
    return row, payload


@torch.no_grad()
def evaluate(model, loader, device: torch.device, args: argparse.Namespace) -> tuple[pd.DataFrame, list[dict]]:
    model.eval()
    rows: list[dict] = []
    payloads: list[dict] = []
    topks = [int(x) for x in str(args.topks).split(",") if str(x).strip()]
    radii = [float(x) for x in str(args.radii_ft).split(",") if str(x).strip()]
    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        logits = model(x).detach().cpu().numpy()
        target = batch["target"].numpy()
        loss_mask = batch["loss_mask"].numpy() > 0.5
        visible = batch["visible_mask"].numpy() > 0.5
        tvt_grid = batch["tvt_grid"].numpy()
        target_ft = batch["target_tvt_ft"].numpy()
        md = batch["md"].numpy()
        for b in range(int(x.shape[0])):
            hidden = (~visible[b]) & loss_mask[b] & np.isfinite(target_ft[b])
            if int(hidden.sum()) < int(args.min_hidden):
                continue
            row, payload = compute_case_metrics(
                logits[b],
                target[b],
                target_ft[b].astype(float),
                tvt_grid[b].astype(float),
                hidden,
                float(args.sharp_temperature),
                topks=topks,
                radii_ft=radii,
            )
            row["well_id"] = str(batch["well_id"][b])
            row["n_hidden"] = int(hidden.sum())
            row["bin_width_ft"] = float(np.nanmedian(np.diff(tvt_grid[b]))) if tvt_grid.shape[1] > 1 else float("nan")
            rows.append(row)
            if len(payloads) < max(1, int(args.keep_payloads)):
                payload.update(
                    {
                        "well_id": row["well_id"],
                        "md": md[b].astype(float),
                        "target_ft": target_ft[b].astype(float),
                        "hidden": hidden,
                        "visible": visible[b],
                        "tvt_grid": tvt_grid[b].astype(float),
                        "metrics": row,
                    }
                )
                payloads.append(payload)
    return pd.DataFrame(rows), payloads


def weighted_summary(df: pd.DataFrame) -> dict[str, float | int | str]:
    out: dict[str, float | int | str] = {"n_wells": int(len(df))}
    if len(df) == 0:
        return out
    weights = df["n_hidden"].to_numpy(float)
    weights = weights / max(float(weights.sum()), 1.0)
    for col in df.columns:
        if col in {"well_id", "n_hidden"}:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            vals = df[col].to_numpy(float)
            out[f"{col}_weighted"] = float(np.nansum(vals * weights))
            out[f"{col}_median"] = float(np.nanmedian(vals))
    if "oracle_top20_rmse_ft" in df.columns:
        decoder_gap = df["argmax_rmse_ft"].to_numpy(float) - df["oracle_top20_rmse_ft"].to_numpy(float)
        out["decoder_gap_argmax_minus_oracle20_weighted"] = float(np.nansum(decoder_gap * weights))
        out["representation_failure_rate_oracle20_gt10"] = float(np.nanmean(df["oracle_top20_rmse_ft"].to_numpy(float) > 10.0))
        out["decoder_failure_rate_gap_gt5"] = float(np.nanmean(decoder_gap > 5.0))
    return out


def plot_payload(payload: dict, out_path: Path) -> None:
    md = payload["md"]
    tvt_grid = payload["tvt_grid"]
    probs = payload["probs"]
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), constrained_layout=True, sharex=True)
    ax = axes[0]
    img = np.log10(np.clip(probs.T, 1e-8, 1.0))
    ax.imshow(
        img,
        origin="lower",
        aspect="auto",
        extent=[float(np.nanmin(md)), float(np.nanmax(md)), float(tvt_grid[0]), float(tvt_grid[-1])],
        cmap="magma",
        vmin=-5,
        vmax=-1,
    )
    ax.plot(md, payload["target_ft"], color="white", lw=1.5, label="true")
    ax.plot(md, payload["argmax_ft"], color="#60a5fa", lw=0.8, label="argmax")
    ax.plot(md, payload["sharp_ft"], color="#22c55e", lw=1.0, label="sharp")
    ax.plot(md, payload["oracle_top20_ft"], color="#f59e0b", lw=0.9, label="oracle top20")
    ax.scatter(md[payload["visible"]], payload["target_ft"][payload["visible"]], s=5, color="#93c5fd", label="visible")
    m = payload["metrics"]
    ax.set_title(
        f"{payload['well_id']} | argmax={m['argmax_rmse_ft']:.2f} ft | sharp={m['sharp_rmse_ft']:.2f} ft | oracle20={m.get('oracle_top20_rmse_ft', np.nan):.2f} ft"
    )
    ax.set_ylabel("TVT ft")
    ax.legend(loc="best", fontsize=8)

    ax = axes[1]
    ax.plot(md, payload["rank_true"], color="#7c3aed", lw=0.9, label="true rank")
    ax.set_yscale("log")
    ax.set_ylabel("true TVT rank")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    ax = axes[2]
    ax.plot(md, payload["p_true"], color="#0f766e", lw=0.9, label="P(true)")
    ax.plot(md, payload["entropy"], color="#dc2626", lw=0.9, label="entropy norm")
    ax.plot(md, payload["margin"], color="#2563eb", lw=0.9, label="top1-top2 margin")
    ax.set_xlabel("MD")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def export_plots(df: pd.DataFrame, payloads: list[dict], out_dir: Path, n_cases: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(df) == 0:
        return
    # Reorder saved payloads by most informative decoder gap when available.
    payload_by_id = {p["well_id"]: p for p in payloads}
    rank = df.copy()
    if "oracle_top20_rmse_ft" in rank.columns:
        rank["decoder_gap"] = rank["argmax_rmse_ft"] - rank["oracle_top20_rmse_ft"]
        rank = rank.sort_values(["oracle_top20_rmse_ft", "decoder_gap"], ascending=[False, False])
    for i, row in enumerate(rank.head(n_cases).itertuples(), start=1):
        payload = payload_by_id.get(row.well_id)
        if payload is None:
            continue
        plot_payload(payload, out_dir / f"recoverability_{i:02d}__{row.well_id}.png")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--n-md", type=int, default=512)
    ap.add_argument("--n-tvt", type=int, default=512)
    ap.add_argument("--tvt-margin", type=float, default=128.0)
    ap.add_argument("--base", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sharp-temperature", type=float, default=0.5)
    ap.add_argument("--topks", default="1,3,5,10,20,50")
    ap.add_argument("--radii-ft", default="2,5,10,20")
    ap.add_argument("--min-hidden", type=int, default=32)
    ap.add_argument("--keep-payloads", type=int, default=80)
    ap.add_argument("--plot-cases", type=int, default=20)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)

    paths = load_index(args.npz_root, "train")
    _, val_paths = split_fold(paths, int(args.fold), int(args.n_folds))
    if args.max_wells > 0:
        val_paths = val_paths[: int(args.max_wells)]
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
    model.load_state_dict(torch.load(args.run_dir / "best_model.pt", map_location=device))

    df, payloads = evaluate(model, loader, device, args)
    df.to_csv(args.out_dir / "per_well_recoverability.csv", index=False)
    summary = {
        "run_dir": str(args.run_dir),
        "npz_root": str(args.npz_root),
        "fold": int(args.fold),
        "n_md": int(args.n_md),
        "n_tvt": int(args.n_tvt),
        "max_wells": int(args.max_wells),
        "sharp_temperature": float(args.sharp_temperature),
        **weighted_summary(df),
    }
    (args.out_dir / "recoverability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    export_plots(df, payloads, args.out_dir / "figures", int(args.plot_cases))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
