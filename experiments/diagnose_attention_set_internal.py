#!/usr/bin/env python3
"""Retrain the attention-set model and inspect its internals on selected wells."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from run_tvt_plus_z_attention_set_oof import (
    AttentionSetInterpolator,
    Config,
    SupportSampler,
    assign_folds,
    load_anchor_relative_points,
    rmse,
)


BEST_WELLS = ["a959858c", "f88ddb26", "ff0aea78"]
WORST_WELLS = ["81bf5923", "9c8375f7", "f0188a48"]


def fit_model(cfg: Config) -> tuple[AttentionSetInterpolator, pd.DataFrame, dict[str, Path], torch.device]:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else cfg.device)
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    wells = [p.name.split("__", 1)[0] for p in paths]
    by_well = dict(zip(wells, paths))
    folds = assign_folds(wells, cfg.n_folds, cfg.seed)
    train_paths = [by_well[w] for w in wells if folds[w] != cfg.fold]
    support_df = load_anchor_relative_points(train_paths, cfg, for_support=True)
    sampler = SupportSampler(support_df, cfg)
    model = AttentionSetInterpolator(cfg.hidden, cfg.dropout, cfg.heads, cfg.output_scale).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed + cfg.fold * 997)
    train_q = np.column_stack(
        [support_df["U"], support_df["V"], support_df["R"], support_df["MDrel"], support_df["Zrel"]]
    ).astype(np.float32)
    target_col = "DeltaTVT" if cfg.target == "delta_tvt" else "Arel"
    train_y = support_df[target_col].to_numpy(np.float32)
    train_w = support_df["well"].to_numpy(str)
    losses: list[float] = []
    for step in range(1, cfg.train_steps + 1):
        ids = rng.integers(0, len(support_df), size=cfg.batch_size)
        sup, mask, _ = sampler.query(train_q[ids], train_w[ids])
        q = torch.from_numpy(train_q[ids]).to(device)
        s = torch.from_numpy(sup).to(device)
        m = torch.from_numpy(mask).to(device)
        y = torch.from_numpy(train_y[ids]).to(device)
        opt.zero_grad(set_to_none=True)
        pred = model(q, s, m)
        loss = nn.functional.smooth_l1_loss(pred, y, beta=5.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        if step % 100 == 0:
            print(f"[internal] step={step}/{cfg.train_steps} loss={np.mean(losses[-100:]):.4f}", flush=True)
    model.eval()
    return model, support_df, by_well, device


def internal_forward(
    model: AttentionSetInterpolator,
    query: np.ndarray,
    support: np.ndarray,
    mask: np.ndarray,
    device: torch.device,
) -> dict[str, np.ndarray]:
    q_raw = torch.from_numpy(query).to(device)
    s_raw = torch.from_numpy(support).to(device)
    m = torch.from_numpy(mask).to(device)
    qx = model.expand_query(q_raw)
    sx = model.expand_support(s_raw)
    q = model.query(qx).unsqueeze(1)
    s = model.support(sx)
    key_padding_mask = m <= 0.5
    ctx_raw, weights = model.attn(
        q,
        s,
        s,
        key_padding_mask=key_padding_mask,
        need_weights=True,
        average_attn_weights=False,
    )
    ctx = model.post(ctx_raw.squeeze(1))
    mean_pool = (s * m[..., None]).sum(dim=1) / m.sum(dim=1, keepdim=True).clamp_min(1.0)
    max_pool = s.masked_fill(key_padding_mask[..., None], -1e9).max(dim=1).values
    max_pool = torch.where(torch.isfinite(max_pool), max_pool, torch.zeros_like(max_pool))
    pool = mean_pool + max_pool

    def decode(context: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
        return model.out(torch.cat([qx, context, pooled], dim=-1)).squeeze(-1) * model.output_scale

    full = decode(ctx, pool)
    no_context = decode(torch.zeros_like(ctx), pool)
    no_pool = decode(ctx, torch.zeros_like(pool))
    query_only = decode(torch.zeros_like(ctx), torch.zeros_like(pool))
    w = weights.squeeze(2).clamp_min(1e-12)
    entropy = -(w * w.log()).sum(dim=-1)
    target_support = s_raw[..., 2]
    weighted_target = (w.mean(dim=1) * target_support).sum(dim=-1)
    support_mean = (target_support * m).sum(dim=-1) / m.sum(dim=-1).clamp_min(1.0)
    return {
        "pred": full.cpu().numpy(),
        "pred_no_context": no_context.cpu().numpy(),
        "pred_no_pool": no_pool.cpu().numpy(),
        "pred_query_only": query_only.cpu().numpy(),
        "attention_entropy": entropy.mean(dim=1).cpu().numpy(),
        "attention_max": w.max(dim=-1).values.mean(dim=1).cpu().numpy(),
        "weighted_support_target": weighted_target.cpu().numpy(),
        "support_target_mean": support_mean.cpu().numpy(),
        "context_norm": ctx.norm(dim=-1).cpu().numpy(),
        "pool_norm": pool.norm(dim=-1).cpu().numpy(),
    }


def diagnose_well(
    well: str,
    path: Path,
    model: AttentionSetInterpolator,
    support_df: pd.DataFrame,
    cfg: Config,
    device: torch.device,
    n_draws: int,
    point_stride: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    df = load_anchor_relative_points([path], cfg, for_support=False)
    hidden = df["eval_mask"].to_numpy(bool)
    ids = np.flatnonzero(hidden)[:: max(1, point_stride)]
    q = np.column_stack([df["U"], df["V"], df["R"], df["MDrel"], df["Zrel"]]).astype(np.float32)[ids]
    truth = df["DeltaTVT" if cfg.target == "delta_tvt" else "Arel"].to_numpy(np.float32)[ids]
    rows = []
    with torch.no_grad():
        for draw in range(n_draws):
            draw_cfg = replace(cfg, seed=cfg.seed + 10000 + draw * 101)
            sampler = SupportSampler(support_df, draw_cfg)
            support, mask, span = sampler.query(q, np.full(len(q), well))
            state = internal_forward(model, q, support, mask, device)
            rec = pd.DataFrame({"well": well, "draw": draw, "MD": df["MD"].to_numpy(float)[ids], "truth": truth, "support_span": span})
            for key, value in state.items():
                rec[key] = value
            rows.append(rec)
    points = pd.concat(rows, ignore_index=True)
    ensemble = points.groupby("MD", sort=True).agg(truth=("truth", "first"), pred=("pred", "mean"), pred_std=("pred", "std"))
    active = np.abs(ensemble["truth"].to_numpy()) >= 5.0
    sign_ok = np.sign(ensemble["truth"].to_numpy()[active]) == np.sign(ensemble["pred"].to_numpy()[active])
    summary = {
        "well": well,
        "n_points": int(len(ensemble)),
        "rmse_ensemble": rmse(ensemble["pred"] - ensemble["truth"]),
        "prediction_std_mean": float(ensemble["pred_std"].mean()),
        "sign_accuracy_abs_truth_ge_5": float(sign_ok.mean()) if active.any() else float("nan"),
        "attention_entropy_normalized": float(points["attention_entropy"].mean() / np.log(cfg.k_support)),
        "attention_max_weight": float(points["attention_max"].mean()),
        "effective_attention_supports": float(np.exp(points["attention_entropy"].mean())),
        "context_norm": float(points["context_norm"].mean()),
        "pool_norm": float(points["pool_norm"].mean()),
        "effect_remove_context": float(np.mean(np.abs(points["pred"] - points["pred_no_context"]))),
        "effect_remove_pool": float(np.mean(np.abs(points["pred"] - points["pred_no_pool"]))),
        "effect_remove_both": float(np.mean(np.abs(points["pred"] - points["pred_query_only"]))),
        "weighted_support_target_mean": float(points["weighted_support_target"].mean()),
        "support_target_mean": float(points["support_target_mean"].mean()),
    }
    return points, summary


def plot_diagnostic(points: pd.DataFrame, summary: dict[str, float], out_dir: Path) -> None:
    agg = points.groupby("MD", sort=True).agg(
        truth=("truth", "first"),
        pred=("pred", "mean"),
        pred_std=("pred", "std"),
        no_context=("pred_no_context", "mean"),
        no_pool=("pred_no_pool", "mean"),
        weighted_target=("weighted_support_target", "mean"),
        support_mean=("support_target_mean", "mean"),
        entropy=("attention_entropy", "mean"),
    ).reset_index()
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(agg["MD"], agg["truth"], color="black", label="true delta TVT")
    axes[0].plot(agg["MD"], agg["pred"], color="#1f77b4", label="full model")
    axes[0].fill_between(agg["MD"], agg["pred"] - agg["pred_std"], agg["pred"] + agg["pred_std"], color="#1f77b4", alpha=0.2, label="support draw std")
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"{summary['well']} internal diagnostic, RMSE={summary['rmse_ensemble']:.2f}, sign={summary['sign_accuracy_abs_truth_ge_5']:.2f}")
    axes[1].plot(agg["MD"], agg["pred"], color="#1f77b4", label="full")
    axes[1].plot(agg["MD"], agg["no_context"], color="#ff7f0e", label="attention context removed")
    axes[1].plot(agg["MD"], agg["no_pool"], color="#2ca02c", label="pool removed")
    axes[1].legend(fontsize=8)
    axes[2].plot(agg["MD"], agg["weighted_target"], color="#9467bd", label="attention-weighted support target")
    axes[2].plot(agg["MD"], agg["support_mean"], color="gray", label="unweighted support target")
    ax2 = axes[2].twinx()
    ax2.plot(agg["MD"], agg["entropy"] / np.log(128), color="#d62728", alpha=0.5, label="normalized attention entropy")
    axes[2].set_xlabel("MD")
    axes[2].legend(loc="upper left", fontsize=8)
    ax2.legend(loc="upper right", fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / f"{summary['well']}_internal.png", dpi=170)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default="outputs/tvt_delta_attention_internal_fold0")
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--train-steps", type=int, default=2000)
    p.add_argument("--n-draws", type=int, default=6)
    p.add_argument("--point-stride", type=int, default=2)
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    cfg = Config(
        data_dir=args.data_dir,
        fold=0,
        target="delta_tvt",
        row_stride=16,
        train_max_points=180000,
        k_support=128,
        batch_size=args.batch_size,
        train_steps=args.train_steps,
        lr=2e-4,
        weight_decay=1e-4,
        hidden=192,
        dropout=0.05,
        heads=4,
        output_scale=80.0,
        eval_stride=8,
        max_val_wells=0,
        device=args.device,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    model, support_df, by_well, device = fit_model(cfg)
    torch.save({"config": asdict(cfg), "model_state_dict": model.state_dict()}, out_dir / "model.pt")
    all_points = []
    summaries = []
    for well in BEST_WELLS + WORST_WELLS:
        points, summary = diagnose_well(well, by_well[well], model, support_df, cfg, device, args.n_draws, args.point_stride)
        all_points.append(points)
        summaries.append(summary)
        plot_diagnostic(points, summary, out_dir)
        print(f"[internal] diagnosed {well}: rmse={summary['rmse_ensemble']:.3f}", flush=True)
    pd.concat(all_points, ignore_index=True).to_csv(out_dir / "internal_points.csv", index=False)
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "internal_summary.csv", index=False)
    print(summary_df.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
