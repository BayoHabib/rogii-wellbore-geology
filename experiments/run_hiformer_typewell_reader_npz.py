#!/usr/bin/env python3
"""Train/audit a HiFormer Typewell reader without a similarity-matrix head."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_geological_feature_pyramid_real_npz_audit import (  # noqa: E402
    RealWellStore,
    append_jsonl,
    gather_targets,
    make_sample,
    mean_rows,
    set_seed,
    split_indices,
)
from models.hiformer_typewell_reader import (  # noqa: E402
    HiFormerTypewellReader,
    HiFormerTypewellReaderConfig,
    attention_argmax_index,
    attention_expected_index,
    attention_mass_near,
    bin_argmax_to_index,
    bin_to_index_distribution,
    entropy_from_logits,
    index_to_bin,
)


def linear_sample_axis(axis: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    # axis [B,L], positions [B,P]
    if axis.shape[0] == 1 and positions.shape[0] != 1:
        axis = axis.expand(positions.shape[0], -1)
    elif axis.shape[0] != positions.shape[0]:
        raise ValueError(f"Batch mismatch: axis batch={axis.shape[0]} positions batch={positions.shape[0]}")
    pos = positions.clamp(0, axis.shape[-1] - 1 - 1.0e-4)
    left = pos.floor().long()
    right = (left + 1).clamp_max(axis.shape[-1] - 1)
    alpha = pos - left.to(pos.dtype)
    y0 = axis.gather(1, left)
    y1 = axis.gather(1, right)
    return (1.0 - alpha) * y0 + alpha * y1


def sample_to_inputs(sample: dict[str, torch.Tensor | str]) -> tuple[torch.Tensor, torch.Tensor]:
    h = torch.cat([sample["horizontal_gr"], sample["horizontal_aux"]], dim=1)  # type: ignore[list-item]
    t = torch.cat([sample["typewell_gr"], sample["type_axis"]], dim=1)  # type: ignore[list-item]
    return h, t


def stack_samples(samples: list[dict[str, torch.Tensor | str]]) -> dict[str, torch.Tensor | str]:
    """Stack crops from the same well, preserving a common Typewell length."""
    if not samples:
        raise ValueError("samples must be non-empty")
    keys = [
        "horizontal_gr",
        "horizontal_aux",
        "typewell_gr",
        "type_axis",
        "path_index",
        "geometry_index",
        "h_indices",
        "true_tvt",
        "anchor_tvt",
        "type_tvt",
    ]
    out: dict[str, torch.Tensor | str] = {"well_id": str(samples[0]["well_id"])}
    for key in keys:
        values = [s[key] for s in samples]
        assert all(isinstance(v, torch.Tensor) for v in values)
        out[key] = torch.cat(values, dim=0)  # type: ignore[arg-type]
    return out


def make_same_well_batch(
    store: RealWellStore,
    well_index: int,
    batch_size: int,
    crop_len: int,
    points: int,
    rng: np.random.Generator,
    device: torch.device,
) -> dict[str, torch.Tensor | str]:
    well = store.get(int(well_index))
    samples = [make_sample(well, crop_len, points, rng, device=device) for _ in range(int(batch_size))]
    return stack_samples(samples)


def tensorize_well_for_gpu(well, device: torch.device) -> dict[str, torch.Tensor | str]:
    lt = int(well.t_gr.shape[0])
    h_gr = torch.as_tensor(well.h_gr, dtype=torch.float32, device=device)
    h_aux = torch.as_tensor(well.h_geometry_index, dtype=torch.float32, device=device).clamp(0, max(lt - 1, 1))
    h_aux = (h_aux / max(lt - 1, 1)).clamp(0.0, 1.0)
    eval_idx_np = np.flatnonzero(well.eval_mask)
    if eval_idx_np.size == 0:
        eval_idx_np = np.arange(well.h_gr.shape[0], dtype=np.int64)
    return {
        "well_id": str(well.well_id),
        "horizontal_gr": h_gr,
        "horizontal_aux": h_aux,
        "path_index": torch.as_tensor(well.target_index, dtype=torch.long, device=device),
        "geometry_index": torch.as_tensor(well.h_geometry_index, dtype=torch.float32, device=device),
        "true_tvt": torch.as_tensor(well.h_tvt, dtype=torch.float32, device=device),
        "anchor_tvt": torch.as_tensor(well.h_tvt_input_filled, dtype=torch.float32, device=device),
        "typewell_gr": torch.as_tensor(well.t_gr, dtype=torch.float32, device=device),
        "type_axis": torch.linspace(0.0, 1.0, lt, dtype=torch.float32, device=device),
        "type_tvt": torch.as_tensor(well.t_tvt, dtype=torch.float32, device=device),
        "eval_indices": torch.as_tensor(eval_idx_np, dtype=torch.long, device=device),
    }


def build_gpu_well_cache(
    store: RealWellStore,
    indices: list[int],
    device: torch.device,
) -> dict[int, dict[str, torch.Tensor | str]]:
    return {int(i): tensorize_well_for_gpu(store.get(int(i)), device=device) for i in indices}


def _gather_crops_1d(values: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    return values.gather(0, positions.reshape(-1)).view(positions.shape)


def make_cached_same_well_batch(
    cache: dict[int, dict[str, torch.Tensor | str]],
    well_index: int,
    batch_size: int,
    crop_len: int,
    points: int,
    device: torch.device,
) -> dict[str, torch.Tensor | str]:
    well = cache[int(well_index)]
    h_gr = well["horizontal_gr"]
    assert isinstance(h_gr, torch.Tensor)
    length = int(h_gr.shape[0])
    eval_indices = well["eval_indices"]
    assert isinstance(eval_indices, torch.Tensor)
    centers = eval_indices[torch.randint(0, eval_indices.numel(), (int(batch_size),), device=device)]
    if length <= crop_len:
        starts = torch.zeros_like(centers)
    else:
        starts = (centers - crop_len // 2).clamp(0, length - crop_len)
    offsets = torch.arange(int(crop_len), device=device, dtype=torch.long)
    positions = (starts[:, None] + offsets[None, :]).clamp(0, length - 1)

    if crop_len > 10:
        local_points = torch.linspace(4, crop_len - 5, int(points), device=device).round().long()
    else:
        local_points = torch.linspace(0, crop_len - 1, int(points), device=device).round().long()
    h_indices = local_points[None, :].expand(int(batch_size), -1).contiguous()

    def crop_tensor(name: str, dtype: torch.dtype | None = None) -> torch.Tensor:
        tensor = well[name]
        assert isinstance(tensor, torch.Tensor)
        out = _gather_crops_1d(tensor, positions)
        return out.to(dtype=dtype) if dtype is not None else out

    typewell_gr = well["typewell_gr"]
    type_axis = well["type_axis"]
    type_tvt = well["type_tvt"]
    assert isinstance(typewell_gr, torch.Tensor)
    assert isinstance(type_axis, torch.Tensor)
    assert isinstance(type_tvt, torch.Tensor)
    bsz = int(batch_size)
    return {
        "well_id": str(well["well_id"]),
        "horizontal_gr": crop_tensor("horizontal_gr").unsqueeze(1),
        "horizontal_aux": crop_tensor("horizontal_aux").unsqueeze(1),
        "typewell_gr": typewell_gr[None, None, :],
        "type_axis": type_axis[None, None, :],
        "path_index": crop_tensor("path_index", dtype=torch.long),
        "geometry_index": crop_tensor("geometry_index"),
        "h_indices": h_indices,
        "true_tvt": crop_tensor("true_tvt"),
        "anchor_tvt": crop_tensor("anchor_tvt"),
        "type_tvt": type_tvt[None, :],
    }


def tvt_metrics_from_index(prefix: str, pred_index: torch.Tensor, sample: dict[str, torch.Tensor | str]) -> dict[str, float]:
    _, true_tvt, anchor_tvt = gather_targets(sample)
    type_tvt = sample["type_tvt"]
    assert isinstance(type_tvt, torch.Tensor)
    pred_tvt = linear_sample_axis(type_tvt, pred_index)
    err = pred_tvt - true_tvt
    out = {
        f"{prefix}_rmse": float(torch.sqrt(torch.mean(err.square()))),
        f"{prefix}_mae": float(err.abs().mean()),
        f"{prefix}_median_abs": float(err.abs().median()),
    }
    if prefix == "anchor":
        anchor_err = anchor_tvt - true_tvt
        out = {
            "anchor_rmse": float(torch.sqrt(torch.mean(anchor_err.square()))),
            "anchor_mae": float(anchor_err.abs().mean()),
            "anchor_median_abs": float(anchor_err.abs().median()),
        }
    return out


def index_metrics(prefix: str, pred_index: torch.Tensor, target_index: torch.Tensor) -> dict[str, float]:
    err = (pred_index - target_index.float()).abs()
    return {
        f"{prefix}_mean_abs_bins": float(err.mean()),
        f"{prefix}_median_abs_bins": float(err.median()),
        f"{prefix}_within_5": float((err <= 5).float().mean()),
        f"{prefix}_within_10": float((err <= 10).float().mean()),
        f"{prefix}_within_25": float((err <= 25).float().mean()),
    }


def compute_loss(
    model: HiFormerTypewellReader,
    sample: dict[str, torch.Tensor | str],
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict[str, float]]:
    h, t = sample_to_inputs(sample)
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    target_index, _, _ = gather_targets(sample)
    out = model(h, t, horizontal_indices=h_indices, return_attention=False)
    bin_logits = out["bin_logits"]
    target_bin = index_to_bin(target_index, sample["typewell_gr"].shape[-1], args.n_bins)  # type: ignore[union-attr]
    ce = F.cross_entropy(bin_logits.reshape(-1, bin_logits.shape[-1]), target_bin.reshape(-1))
    prob = F.softmax(bin_logits, dim=-1)
    expected_index = bin_to_index_distribution(prob, sample["typewell_gr"].shape[-1])  # type: ignore[union-attr]
    reg = F.smooth_l1_loss(expected_index, target_index.float())
    ent = entropy_from_logits(bin_logits).mean()
    loss = ce + args.index_weight * reg - args.entropy_weight * ent
    return loss, {
        "loss": float(loss.detach()),
        "ce": float(ce.detach()),
        "index_loss": float(reg.detach()),
        "entropy": float(ent.detach()),
    }


@torch.no_grad()
def evaluate_one(
    model: HiFormerTypewellReader,
    sample: dict[str, torch.Tensor | str],
    args: argparse.Namespace,
) -> dict[str, float]:
    h, t = sample_to_inputs(sample)
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    target_index, _, _ = gather_targets(sample)
    out = model(h, t, horizontal_indices=h_indices, return_attention=True)
    logits = out["bin_logits"]
    prob = F.softmax(logits, dim=-1)
    expected_index = bin_to_index_distribution(prob, sample["typewell_gr"].shape[-1])  # type: ignore[union-attr]
    argmax_index = bin_argmax_to_index(logits, sample["typewell_gr"].shape[-1])  # type: ignore[union-attr]
    att = out["cross_attention"]
    att_expected = attention_expected_index(att)
    att_argmax = attention_argmax_index(att)
    mass10 = attention_mass_near(att, target_index, radius=10)
    mass25 = attention_mass_near(att, target_index, radius=25)

    row: dict[str, float] = {}
    row.update(index_metrics("bin_expected", expected_index, target_index))
    row.update(index_metrics("bin_argmax", argmax_index, target_index))
    row.update(index_metrics("att_expected", att_expected, target_index))
    row.update(index_metrics("att_argmax", att_argmax, target_index))
    row.update(tvt_metrics_from_index("bin_expected", expected_index, sample))
    row.update(tvt_metrics_from_index("bin_argmax", argmax_index, sample))
    row.update(tvt_metrics_from_index("att_expected", att_expected, sample))
    row.update(tvt_metrics_from_index("att_argmax", att_argmax, sample))
    row.update(tvt_metrics_from_index("anchor", expected_index, sample))
    row["att_mass10"] = float(mass10.mean())
    row["att_mass25"] = float(mass25.mean())
    row["bin_entropy"] = float(entropy_from_logits(logits).mean())
    row["confidence_mean"] = float(torch.sigmoid(out["confidence_logits"]).mean())
    return row


@torch.no_grad()
def evaluate(
    model: HiFormerTypewellReader,
    store: RealWellStore,
    val_indices: list[int],
    gpu_cache: dict[int, dict[str, torch.Tensor | str]] | None,
    args: argparse.Namespace,
    device: torch.device,
    step: int,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(args.seed + 1000 + step)
    rows = []
    remaining = int(args.val_samples)
    while remaining > 0:
        bsz = min(int(args.eval_batch_size), remaining)
        well_index = int(rng.choice(val_indices))
        if gpu_cache is not None:
            sample = make_cached_same_well_batch(gpu_cache, well_index, bsz, args.crop_len, args.points, device=device)
        else:
            sample = make_same_well_batch(
                store,
                well_index,
                bsz,
                args.crop_len,
                args.points,
                rng,
                device=device,
            )
        rows.append(evaluate_one(model, sample, args))
        remaining -= bsz
    return mean_rows(rows)


@torch.no_grad()
def write_debug_figure(
    path: Path,
    model: HiFormerTypewellReader,
    sample: dict[str, torch.Tensor | str],
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, t = sample_to_inputs(sample)
    h_indices = sample["h_indices"]
    assert isinstance(h_indices, torch.Tensor)
    target_index, true_tvt, anchor_tvt = gather_targets(sample)
    out = model(h, t, horizontal_indices=h_indices, return_attention=True)
    logits = out["bin_logits"]
    prob = F.softmax(logits, dim=-1)
    bin_expected = bin_to_index_distribution(prob, sample["typewell_gr"].shape[-1])  # type: ignore[union-attr]
    bin_argmax = bin_argmax_to_index(logits, sample["typewell_gr"].shape[-1])  # type: ignore[union-attr]
    att = out["cross_attention"].mean(dim=1)[0]
    att_expected = attention_expected_index(out["cross_attention"])[0]
    type_tvt = sample["type_tvt"]
    assert isinstance(type_tvt, torch.Tensor)

    x = h_indices[0].detach().cpu().numpy()
    true = true_tvt[0].detach().cpu().numpy()
    anchor = anchor_tvt[0].detach().cpu().numpy()
    bin_exp_tvt = linear_sample_axis(type_tvt, bin_expected)[0].detach().cpu().numpy()
    bin_arg_tvt = linear_sample_axis(type_tvt, bin_argmax)[0].detach().cpu().numpy()
    att_exp_tvt = linear_sample_axis(type_tvt, att_expected[None])[0].detach().cpu().numpy()

    fig, axes = plt.subplots(4, 1, figsize=(13, 12), constrained_layout=True)
    axes[0].plot(sample["horizontal_gr"][0, 0].detach().cpu().numpy(), color="black", linewidth=1)
    axes[0].scatter(x, sample["horizontal_gr"][0, 0, h_indices[0]].detach().cpu().numpy(), s=10, color="tab:red")
    axes[0].set_title(f"Horizontal GR crop - well {sample['well_id']}")
    axes[1].plot(x, true, label="true", color="black", linewidth=2)
    axes[1].plot(x, anchor, label="anchor/input filled", color="tab:gray")
    axes[1].plot(x, bin_exp_tvt, label="bin expected", color="tab:blue")
    axes[1].plot(x, bin_arg_tvt, label="bin argmax", color="tab:orange")
    axes[1].plot(x, att_exp_tvt, label="attention expected", color="tab:green")
    axes[1].legend(loc="best")
    axes[1].set_title("Decoded Typewell reading")
    im0 = axes[2].imshow(prob[0].detach().cpu().numpy(), aspect="auto", origin="lower", cmap="viridis")
    axes[2].plot(index_to_bin(target_index, sample["typewell_gr"].shape[-1], args.n_bins)[0].detach().cpu().numpy(), np.arange(target_index.shape[1]), color="cyan")
    axes[2].set_title("Compact coordinate distribution over bins")
    fig.colorbar(im0, ax=axes[2], fraction=0.025)
    im1 = axes[3].imshow(att.detach().cpu().numpy(), aspect="auto", origin="lower", cmap="magma")
    axes[3].plot(target_index[0].detach().cpu().numpy(), np.arange(target_index.shape[1]), color="cyan")
    axes[3].set_title("Cross-attention read weights over Typewell memory")
    fig.colorbar(im1, ax=axes[3], fraction=0.025)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_path = out_dir / "training_progress.jsonl"
    if progress_path.exists() and not args.append:
        progress_path.unlink()

    store = RealWellStore(Path(args.data_root), max_cache=args.cache_wells)
    train_indices, val_indices = split_indices(
        len(store),
        args.val_fraction,
        args.seed,
        args.max_train_wells,
        args.max_val_wells,
    )
    gpu_cache = None
    if args.gpu_data_cache:
        cache_t0 = time.time()
        gpu_cache = build_gpu_well_cache(store, sorted(set(train_indices + val_indices)), device=device)
        print(f"[hiformer_reader] gpu_data_cache wells={len(gpu_cache)} sec={time.time() - cache_t0:.1f}", flush=True)
    cfg = HiFormerTypewellReaderConfig(
        h_in_channels=2,
        t_in_channels=2,
        embed_dim=args.embed_dim,
        out_dim=args.out_dim,
        heads=args.heads,
        dropout=args.dropout,
        attn_dropout=args.attn_dropout,
        drop_path=args.drop_path,
        kv_reduction=args.kv_reduction,
        reader_heads=args.reader_heads,
        reader_layers=args.reader_layers,
        reader_dropout=args.reader_dropout,
        n_bins=args.n_bins,
    )
    model = HiFormerTypewellReader(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and device.type == "cuda")
    (out_dir / "config.json").write_text(
        json.dumps({"args": vars(args), "model": cfg.__dict__, "n_train": len(train_indices), "n_val": len(val_indices)}, indent=2),
        encoding="utf-8",
    )
    rng = np.random.default_rng(args.seed + 17)
    best = math.inf
    best_metrics: dict[str, float] = {}
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_rows = []
        for _ in range(args.accum_samples):
            well_index = int(rng.choice(train_indices))
            if gpu_cache is not None:
                sample = make_cached_same_well_batch(
                    gpu_cache,
                    well_index,
                    args.train_batch_size,
                    args.crop_len,
                    args.points,
                    device=device,
                )
            else:
                sample = make_same_well_batch(
                    store,
                    well_index,
                    args.train_batch_size,
                    args.crop_len,
                    args.points,
                    rng,
                    device=device,
                )
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                loss, row = compute_loss(model, sample, args)
                loss = loss / args.accum_samples
            scaler.scale(loss).backward()
            train_rows.append(row)
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            val = evaluate(model, store, val_indices, gpu_cache, args, device, step)
            train_row = mean_rows(train_rows)
            row = {
                "step": step,
                "elapsed_sec": time.time() - t0,
                **{f"train_{k}": v for k, v in train_row.items()},
                **{f"val_{k}": v for k, v in val.items()},
            }
            append_jsonl(progress_path, row)
            print(
                "[hiformer_reader] "
                f"step={step:04d}/{args.steps} "
                f"loss={train_row.get('loss', float('nan')):.4f} "
                f"anchor={val.get('anchor_rmse', float('nan')):.2f} "
                f"bin_exp={val.get('bin_expected_rmse', float('nan')):.2f} "
                f"bin_arg={val.get('bin_argmax_rmse', float('nan')):.2f} "
                f"att_exp={val.get('att_expected_rmse', float('nan')):.2f} "
                f"att_m10={val.get('att_mass10', float('nan')):.3f} "
                f"ent={val.get('bin_entropy', float('nan')):.2f}",
                flush=True,
            )
            score = val.get("bin_expected_rmse", math.inf)
            if score < best:
                best = score
                best_metrics = dict(val)
                torch.save({"model": model.state_dict(), "config": cfg.__dict__, "step": step, "metrics": val}, out_dir / "best.pt")
        if args.figure_every > 0 and (step == 1 or step % args.figure_every == 0 or step == args.steps):
            fig_rng = np.random.default_rng(args.seed + 2000 + step)
            fig_well = int(fig_rng.choice(val_indices))
            if gpu_cache is not None:
                sample = make_cached_same_well_batch(gpu_cache, fig_well, 1, args.crop_len, args.points, device=device)
            else:
                sample = make_sample(store.get(fig_well), args.crop_len, args.points, fig_rng, device=device)
            write_debug_figure(out_dir / "debug" / f"step_{step:04d}_reader.png", model, sample, args)

    summary = {"best_bin_expected_rmse": best, "best_metrics": best_metrics, "elapsed_sec": time.time() - t0}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/npz/rogii")
    p.add_argument("--out-dir", default="outputs/hiformer_typewell_reader_npz")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=1207)
    p.add_argument("--append", action="store_true")
    p.add_argument("--val-fraction", type=float, default=0.20)
    p.add_argument("--max-train-wells", type=int, default=512)
    p.add_argument("--max-val-wells", type=int, default=128)
    p.add_argument("--cache-wells", type=int, default=256)
    p.add_argument("--gpu-data-cache", action="store_true")
    p.add_argument("--crop-len", type=int, default=512)
    p.add_argument("--points", type=int, default=64)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--accum-samples", type=int, default=2)
    p.add_argument("--train-batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--val-samples", type=int, default=128)
    p.add_argument("--figure-every", type=int, default=250)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--out-dim", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--attn-dropout", type=float, default=0.05)
    p.add_argument("--drop-path", type=float, default=0.0)
    p.add_argument("--kv-reduction", type=int, default=2)
    p.add_argument("--reader-heads", type=int, default=4)
    p.add_argument("--reader-layers", type=int, default=2)
    p.add_argument("--reader-dropout", type=float, default=0.05)
    p.add_argument("--n-bins", type=int, default=256)
    p.add_argument("--index-weight", type=float, default=0.01)
    p.add_argument("--entropy-weight", type=float, default=0.001)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--amp", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
