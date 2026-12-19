#!/usr/bin/env python3
"""Cross-checkpoint audit of HiFormer convolution blocks.

This script does not train or change a model. It answers a narrower question:
what do the convolutional feature extractors actually produce on representative
wells, and are learned filters becoming overly smooth or inactive?

Outputs:
  - checkpoint_inventory.csv: loadability and checkpoint metadata.
  - filter_stats.csv: static Conv1d weight statistics per checkpoint/layer.
  - activation_stats.csv: dynamic activation statistics per checkpoint/well/layer.
  - figures/<checkpoint>/<well>_conv_blocks.png: visual block audit.
  - conv_block_audit_report.md: short index of generated artifacts.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/raw/rogii-wellbore-geology-prediction"
DEFAULT_OUT = ROOT / "outputs/hiformer_conv_block_audit_all"
DEFAULT_WELLS = ["543198e8", "0a57a29c", "f88ddb26", "283269ac"]


def import_train_module(script_path: Path, name: str, prefer_root: Path) -> ModuleType:
    """Import a training module under a unique name.

    Dataclasses in imported files need the module registered in sys.modules
    before execution, otherwise Python 3.12 can fail in annotation handling.
    """
    # The local and runpod-stage variants both import
    # `models.geology_informed_hiformer`, but with different class signatures.
    # Force a fresh import from the intended root for each train module.
    for mod_name in ("models.geology_informed_hiformer", "models"):
        sys.modules.pop(mod_name, None)
    for p in (ROOT / "runpod_stage_hiformer", ROOT / "experiments", ROOT):
        try:
            sys.path.remove(str(p))
        except ValueError:
            pass
    sys.path.insert(0, str(script_path.parent))
    sys.path.insert(0, str(prefer_root))
    spec = importlib.util.spec_from_file_location(name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_modules() -> dict[str, ModuleType]:
    modules = {}
    candidates = {
        "stage": ROOT / "runpod_stage_hiformer/train_hiformer_gr_typewell_oof.py",
        "local": ROOT / "experiments/train_hiformer_gr_typewell_oof.py",
    }
    for key, path in candidates.items():
        if path.exists():
            try:
                prefer_root = ROOT / "runpod_stage_hiformer" if key == "stage" else ROOT
                modules[key] = import_train_module(path, f"_audit_{key}_train", prefer_root)
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] failed to import {key} train module: {exc}")
    return modules


def safe_slug(path: Path) -> str:
    parts = path.parts
    if "outputs" in parts:
        rel = Path(*parts[parts.index("outputs") + 1 :])
    else:
        rel = path.name
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", str(rel).replace("\\", "/").replace("/", "__"))


def torch_to_numpy(x: torch.Tensor) -> np.ndarray:
    return np.asarray(x.detach().cpu().tolist(), dtype=np.float32)


def robust01(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.size == 0 or not np.isfinite(x).any():
        return np.zeros_like(x, dtype=np.float32)
    lo, hi = np.nanpercentile(x, [2, 98])
    span = max(float(hi - lo), 1e-6)
    return np.clip((x - lo) / span, 0.0, 1.0).astype(np.float32)


def roughness(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    if len(x) < 3:
        return float("nan")
    return float(np.nanmean(np.abs(np.diff(x, n=2))))


def corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan")
    aa = a[m] - np.nanmean(a[m])
    bb = b[m] - np.nanmean(b[m])
    den = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    if den < 1e-12:
        return float("nan")
    return float(np.sum(aa * bb) / den)


def args_from_checkpoint(ckpt: dict[str, Any], module: ModuleType) -> SimpleNamespace:
    args = dict(ckpt.get("args", {}))
    parser = getattr(module, "parse_args", None)
    defaults: dict[str, Any] = {}
    if parser is not None:
        old_argv = sys.argv[:]
        try:
            sys.argv = [str(getattr(module, "__file__", "train.py"))]
            defaults.update(vars(parser()))
        except SystemExit:
            pass
        finally:
            sys.argv = old_argv
    manual = {
        "embed_dim": 32,
        "out_dim": 32,
        "align_dim": 32,
        "heads": 4,
        "dropout": 0.05,
        "attn_dropout": 0.05,
        "drop_path": 0.02,
        "kv_reduction": 4,
        "temperature": 0.1,
        "seg_classes": 7,
        "w_seg": 0.0,
        "encoder_mode": "cmt",
        "context_refine": False,
        "context_hidden": 8,
        "context_layers": 3,
        "context_anchor_scale": 80.0,
        "context_max_residual": 2.0,
        "anchor_gate_refine": False,
        "anchor_gate_heads": 4,
        "anchor_gate_layers": 1,
        "anchor_gate_max_weight": 0.75,
        "anchor_gate_init_bias": -3.0,
        "anchor_gate_logit_dampen": 0.0,
        "horizontal_self_refine": False,
        "horizontal_self_heads": 4,
        "horizontal_self_layers": 1,
        "horizontal_self_max_residual": 1.0,
        "horizontal_score_modulate": False,
        "horizontal_score_heads": 4,
        "horizontal_score_layers": 1,
        "horizontal_score_dim": 32,
        "horizontal_score_max_residual": 1.0,
        "gr_causal_score_decode": False,
        "gr_causal_channels": "0,1,2",
        "gr_causal_dim": 48,
        "gr_causal_score_dim": 32,
        "gr_causal_heads": 4,
        "gr_causal_layers": 2,
        "gr_causal_max_residual": 1.0,
        "directional_motif_bias": False,
        "directional_motif_channels": "0,1,2",
        "directional_motif_dim": 48,
        "directional_motif_heads": 4,
        "directional_motif_layers": 1,
        "directional_motif_max_residual": 0.5,
        "directional_motif_init_logit": -3.0,
        "directional_motif_tvt_scale": 12.0,
        "directional_motif_step_scale": 12.0,
        "conditioned_typewell_reader": False,
        "conditioned_reader_dim": 32,
        "conditioned_reader_hidden": 64,
        "conditioned_reader_dropout": 0.05,
        "conditioned_reader_mode": "add",
        "use_tvt_prior_bias": False,
        "tvt_prior_scale": 80.0,
        "tvt_prior_weight": 0.0,
    }
    defaults.update(manual)
    defaults.update(args)
    return SimpleNamespace(**defaults)


def build_model_for_checkpoint(
    ckpt_path: Path,
    modules: dict[str, ModuleType],
    device: torch.device,
) -> tuple[nn.Module, SimpleNamespace, dict[str, Any], str]:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if "model" not in ckpt and "state_dict" in ckpt:
        ckpt["model"] = ckpt["state_dict"]
    if "model" not in ckpt:
        raise KeyError("checkpoint has neither 'model' nor 'state_dict'")
    if "h_channels" not in ckpt or "t_channels" not in ckpt:
        inferred_h, inferred_t = infer_channels_from_state_dict(ckpt["model"])
        ckpt.setdefault("h_channels", inferred_h)
        ckpt.setdefault("t_channels", inferred_t)
    errors = []
    for key in ("stage", "local"):
        module = modules.get(key)
        if module is None:
            continue
        try:
            args = args_from_checkpoint(ckpt, module)
            model = module.make_model(args, int(ckpt["h_channels"]), int(ckpt["t_channels"]), device)
            model.load_state_dict(ckpt["model"], strict=True)
            model.eval()
            return model, args, ckpt, key
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{key}: {type(exc).__name__}: {exc}")
    raise RuntimeError(" | ".join(errors) if errors else "no compatible module")


def infer_channels_from_state_dict(state: dict[str, torch.Tensor]) -> tuple[int, int]:
    h_channels = None
    t_channels = None
    for key, val in state.items():
        if not torch.is_tensor(val) or val.ndim != 3:
            continue
        if key.endswith("horizontal_encoder.stem.conv1.net.0.weight"):
            h_channels = int(val.shape[1])
        if key.endswith("typewell_encoder.stem.conv1.net.0.weight"):
            t_channels = int(val.shape[1])
        if key.endswith("horizontal_encoder.stem.0.weight"):
            h_channels = int(val.shape[1])
        if key.endswith("typewell_encoder.stem.0.weight"):
            t_channels = int(val.shape[1])
    if h_channels is None or t_channels is None:
        raise KeyError("could not infer h_channels/t_channels from Conv1d stem weights")
    return h_channels, t_channels


def find_checkpoints(root: Path, max_checkpoints: int = 0) -> list[Path]:
    paths = sorted(root.rglob("best.pt"))
    hiformer = [p for p in paths if "hiformer" in str(p).lower()]
    if max_checkpoints > 0:
        hiformer = hiformer[:max_checkpoints]
    return hiformer


def load_well(module: ModuleType, well: str, data_dir: Path) -> dict[str, Any]:
    return module.load_well(data_dir, well, "train")


def expected_channels(model: nn.Module, ckpt: dict[str, Any] | None = None) -> tuple[int, int]:
    if ckpt is not None and ckpt.get("h_channels") is not None and ckpt.get("t_channels") is not None:
        return int(ckpt["h_channels"]), int(ckpt["t_channels"])
    h_ch = None
    t_ch = None
    for name, mod in model.named_modules():
        if name == "horizontal_encoder.stem.conv1.net.0" and isinstance(mod, nn.Conv1d):
            h_ch = int(mod.in_channels)
        if name == "typewell_encoder.stem.conv1.net.0" and isinstance(mod, nn.Conv1d):
            t_ch = int(mod.in_channels)
        if h_ch is None and name.startswith("horizontal_encoder.stem") and isinstance(mod, nn.Conv1d):
            h_ch = int(mod.in_channels)
        if t_ch is None and name.startswith("typewell_encoder.stem") and isinstance(mod, nn.Conv1d):
            t_ch = int(mod.in_channels)
    if h_ch is None or t_ch is None:
        raise RuntimeError("cannot infer model input channels")
    return h_ch, t_ch


def pad_inputs(module: ModuleType, w: dict[str, Any], h_channels: int) -> tuple[np.ndarray, np.ndarray, int]:
    hx_raw = np.asarray(w["horizontal_x"], dtype=np.float32)
    if hx_raw.shape[0] < h_channels:
        raise RuntimeError(f"well has {hx_raw.shape[0]} horizontal channels, model expects {h_channels}")
    hx, orig_len = module.pad_sequence_len(hx_raw[:h_channels], min_len=64, multiple=8)
    anchor = w.get("anchor_tvt")
    if anchor is None:
        anchor = np.zeros(len(w["md"]), dtype=np.float32)
    anchor_np, _ = module.pad_sequence_len(np.asarray(anchor, dtype=np.float32)[None], min_len=64, multiple=8)
    return hx, anchor_np, orig_len


def register_conv_and_block_hooks(model: nn.Module) -> tuple[dict[str, torch.Tensor], list[Any]]:
    captures: dict[str, torch.Tensor] = {}
    handles = []
    wanted_exact = {
        "horizontal_encoder.stem",
        "horizontal_encoder.block1",
        "horizontal_encoder.block2",
        "horizontal_encoder.out_proj",
        "typewell_encoder.stem",
        "typewell_encoder.block1",
        "typewell_encoder.block2",
        "typewell_encoder.out_proj",
        "directional_motif_head.stem",
        "directional_motif_head.blocks",
    }
    wanted_suffix = (
        "stem.conv1",
        "stem.conv2",
        "stem.conv3",
        "block1.local_dw",
        "block1.irffn.dw",
        "block2.local_dw",
        "block2.irffn.dw",
    )

    def hook(name: str):
        def _inner(_module, _inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            if torch.is_tensor(output):
                captures[name] = output.detach().cpu()
        return _inner

    for name, module in model.named_modules():
        if name in wanted_exact or name.endswith(wanted_suffix):
            handles.append(module.register_forward_hook(hook(name)))
    return captures, handles


def activation_energy(x: torch.Tensor, target_len: int) -> np.ndarray:
    y = x.float()
    if y.ndim != 3:
        return np.zeros(target_len, dtype=np.float32)
    if y.shape[1] <= y.shape[2]:
        e = y.pow(2).mean(dim=1, keepdim=True)
    else:
        e = y.pow(2).mean(dim=2).unsqueeze(1)
    if e.shape[-1] != target_len:
        e = F.interpolate(e, size=target_len, mode="linear", align_corners=False)
    return robust01(torch_to_numpy(e[0, 0]))


def channel_heatmap(x: torch.Tensor, target_len: int, max_channels: int = 32) -> np.ndarray:
    y = x.float()
    if y.ndim != 3:
        return np.zeros((1, target_len), dtype=np.float32)
    if y.shape[1] <= y.shape[2]:
        z = y[0, :max_channels]
    else:
        z = y[0].transpose(0, 1)[:max_channels]
    if z.shape[-1] != target_len:
        z = F.interpolate(z[None], size=target_len, mode="linear", align_corners=False)[0]
    a = torch_to_numpy(z)
    med = np.nanmedian(a, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(a - med), axis=1, keepdims=True)
    return np.clip((a - med) / np.maximum(1.4826 * mad, 1e-6), -4, 4)


def conv_filter_stats(model: nn.Module, checkpoint_id: str) -> list[dict[str, Any]]:
    rows = []
    for name, module in model.named_modules():
        if not isinstance(module, nn.Conv1d):
            continue
        w = module.weight.detach().float().cpu()
        flat = w.reshape(w.shape[0], -1)
        norms = torch.linalg.vector_norm(flat, dim=1).numpy()
        kernel = w.shape[-1]
        if kernel > 1:
            diff = torch.diff(w, dim=-1)
            diff_norm = torch.linalg.vector_norm(diff.reshape(w.shape[0], -1), dim=1).numpy()
            rough = diff_norm / np.maximum(norms, 1e-12)
            fft = torch.fft.rfft(w, dim=-1).abs()
            if fft.shape[-1] > 1:
                high = fft[..., max(1, fft.shape[-1] // 2) :].mean().item()
                low = fft[..., : max(1, fft.shape[-1] // 2)].mean().item()
                high_low = float(high / max(low, 1e-12))
            else:
                high_low = float("nan")
        else:
            rough = np.full_like(norms, np.nan, dtype=np.float32)
            high_low = float("nan")
        rows.append(
            {
                "checkpoint": checkpoint_id,
                "layer": name,
                "in_channels": int(w.shape[1] * module.groups),
                "out_channels": int(w.shape[0]),
                "groups": int(module.groups),
                "kernel_size": int(kernel),
                "weight_abs_mean": float(w.abs().mean().item()),
                "weight_abs_p95": float(torch.quantile(w.abs(), 0.95).item()),
                "filter_norm_mean": float(np.mean(norms)),
                "filter_norm_p05": float(np.quantile(norms, 0.05)),
                "dead_filter_frac": float(np.mean(norms < 1e-6)),
                "filter_roughness_mean": float(np.nanmean(rough)),
                "fft_high_low_ratio": high_low,
            }
        )
    return rows


@torch.no_grad()
def forward_with_captures(
    model: nn.Module,
    module: ModuleType,
    w: dict[str, Any],
    device: torch.device,
    ckpt: dict[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]:
    h_channels, t_channels = expected_channels(model, ckpt)
    hx_np, anchor_np, orig_len = pad_inputs(module, w, h_channels)
    tx_np = np.asarray(w["typewell_x"], dtype=np.float32)
    if tx_np.shape[0] < t_channels:
        raise RuntimeError(f"well has {tx_np.shape[0]} typewell channels, model expects {t_channels}")
    hx = module.tensor(hx_np[None], device)
    tx = module.tensor(tx_np[:t_channels][None], device)
    tvt_grid = module.tensor(w["tvt_type"][None], device)
    anchor = module.tensor(anchor_np, device)
    captures, handles = register_conv_and_block_hooks(model)
    try:
        try:
            out = model(hx, tx, tvt_grid, anchor_tvt=anchor)
        except TypeError:
            out = model(hx, tx, tvt_grid)
    finally:
        for handle in handles:
            handle.remove()
    return out, captures, orig_len


def slice_model_outputs(out: dict[str, torch.Tensor], orig_len: int) -> dict[str, torch.Tensor]:
    sliced = {}
    for key, val in out.items():
        if torch.is_tensor(val) and val.ndim >= 2 and val.shape[1] >= orig_len:
            sliced[key] = val[:, :orig_len]
        else:
            sliced[key] = val
    return sliced


def activation_stats(
    checkpoint_id: str,
    well: dict[str, Any],
    captures: dict[str, torch.Tensor],
    out: dict[str, torch.Tensor],
) -> list[dict[str, Any]]:
    md_len = len(well["md"])
    tvt_len = len(well["tvt_type"])
    dtvt = np.asarray(well["true_tvt"], dtype=np.float32) - np.asarray(well["anchor_tvt"], dtype=np.float32)
    eval_mask = np.asarray(well["eval_mask"], dtype=bool) & np.isfinite(dtvt)
    rows = []
    merged = dict(captures)
    if "h_feats" in out:
        merged["output.h_feats"] = out["h_feats"].detach().cpu()
    if "t_feats" in out:
        merged["output.t_feats"] = out["t_feats"].detach().cpu()
    if "directional_motif_context" in out:
        merged["output.directional_motif_context"] = out["directional_motif_context"].detach().cpu()
    for name, ten in merged.items():
        is_h = (
            name.startswith("horizontal")
            or name.startswith("directional_motif")
            or name in ("output.h_feats", "output.directional_motif_context")
        )
        is_t = name.startswith("typewell") or name == "output.t_feats"
        if not (is_h or is_t):
            continue
        target_len = md_len if is_h else tvt_len
        e = activation_energy(ten, target_len)
        rows.append(
            {
                "checkpoint": checkpoint_id,
                "well": well["well"],
                "layer": name,
                "axis": "MD" if is_h else "TVT",
                "mean_energy": float(np.nanmean(e)),
                "p95_energy": float(np.nanquantile(e, 0.95)),
                "roughness_energy": roughness(e),
                "argmax_position": int(np.nanargmax(e)) if len(e) else -1,
                "corr_abs_delta_tvt_eval": corr(e[eval_mask], np.abs(dtvt[eval_mask])) if is_h else float("nan"),
                "corr_signed_delta_tvt_eval": corr(e[eval_mask], dtvt[eval_mask]) if is_h else float("nan"),
            }
        )
    for key in ("raw_scores", "scores", "directional_motif_score_residual", "conditioned_reader_scores"):
        if key not in out or not torch.is_tensor(out[key]):
            continue
        mat = torch_to_numpy(out[key][0].float())
        if mat.ndim != 2:
            continue
        pred_idx = np.nanargmax(mat, axis=1)
        pred_tvt = np.asarray(well["tvt_type"], dtype=np.float32)[pred_idx]
        rows.append(
            {
                "checkpoint": checkpoint_id,
                "well": well["well"],
                "layer": f"matrix.{key}",
                "axis": "MDxTVT",
                "mean_energy": float(np.nanmean(mat)),
                "p95_energy": float(np.nanquantile(mat, 0.95)),
                "roughness_energy": roughness(pred_tvt),
                "argmax_position": int(np.nanargmax(np.nanmax(mat, axis=1))) if mat.size else -1,
                "corr_abs_delta_tvt_eval": corr(pred_tvt[eval_mask] - well["anchor_tvt"][eval_mask], np.abs(dtvt[eval_mask])),
                "corr_signed_delta_tvt_eval": corr(pred_tvt[eval_mask] - well["anchor_tvt"][eval_mask], dtvt[eval_mask]),
            }
        )
    return rows


def plot_checkpoint_well(
    checkpoint_id: str,
    well: dict[str, Any],
    out: dict[str, torch.Tensor],
    captures: dict[str, torch.Tensor],
    output_path: Path,
) -> None:
    md = np.asarray(well["md"], dtype=np.float32)
    tvt = np.asarray(well["true_tvt"], dtype=np.float32)
    anchor = np.asarray(well["anchor_tvt"], dtype=np.float32)
    tt = np.asarray(well["tvt_type"], dtype=np.float32)
    eval_mask = np.asarray(well["eval_mask"], dtype=bool) & np.isfinite(tvt)
    gr = np.asarray(well["horizontal_x"][0], dtype=np.float32)

    scores = torch_to_numpy(out["scores"][0].float()) if "scores" in out else np.zeros((len(md), len(tt)), dtype=np.float32)
    prob = torch_to_numpy(out["align_prob"][0].float()) if "align_prob" in out else np.zeros_like(scores)
    pred = torch_to_numpy(out["tvt_hat"][0].float()) if "tvt_hat" in out else np.full(len(md), np.nan, dtype=np.float32)
    arg_tvt = tt[np.nanargmax(prob, axis=1)] if prob.size else np.full(len(md), np.nan, dtype=np.float32)

    h_layers = [
        "horizontal_encoder.stem",
        "horizontal_encoder.block1",
        "horizontal_encoder.block2",
        "horizontal_encoder.out_proj",
        "output.h_feats",
    ]
    t_layers = [
        "typewell_encoder.stem",
        "typewell_encoder.block1",
        "typewell_encoder.block2",
        "typewell_encoder.out_proj",
        "output.t_feats",
    ]
    merged = dict(captures)
    if "h_feats" in out:
        merged["output.h_feats"] = out["h_feats"].detach().cpu()
    if "t_feats" in out:
        merged["output.t_feats"] = out["t_feats"].detach().cpu()
    if "directional_motif_context" in out:
        merged["output.directional_motif_context"] = out["directional_motif_context"].detach().cpu()

    fig, axes = plt.subplots(12, 1, figsize=(18, 36), constrained_layout=True)
    fig.suptitle(f"{checkpoint_id} / {well['well']} convolution-block audit", fontsize=14)

    ax = axes[0]
    ax.plot(md, gr, color="0.2", lw=0.8, label="GR_h robust_z")
    if eval_mask.any():
        sc = ax.scatter(md[eval_mask], gr[eval_mask], c=(tvt - anchor)[eval_mask], cmap="coolwarm", s=7, alpha=0.75)
        fig.colorbar(sc, ax=ax, fraction=0.015, label="TVT_true - anchor")
    ax.set_ylabel("GR_h")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(md, tvt, color="black", lw=1.0, label="TVT true")
    ax.plot(md, anchor, color="#2ca02c", lw=0.9, label="anchor")
    ax.plot(md, pred, color="#1f77b4", lw=0.9, label="expected")
    ax.plot(md, arg_tvt, color="#ff7f0e", lw=0.7, label="argmax")
    ax.fill_between(md, np.nanmin(tt), np.nanmax(tt), where=eval_mask, color="0.9", alpha=0.4)
    ax.set_ylabel("TVT")
    ax.legend(loc="upper right", ncol=4)

    ax = axes[2]
    for name in h_layers:
        if name in merged:
            ax.plot(md, activation_energy(merged[name], len(md)), lw=1.0, label=name.replace("horizontal_encoder.", "h."))
    if "output.directional_motif_context" in merged:
        ax.plot(md, activation_energy(merged["output.directional_motif_context"], len(md)), lw=1.0, label="direction_state")
    ax.set_title("Horizontal feature energy by block")
    ax.set_ylabel("energy [0,1]")
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    ax = axes[3]
    for name in t_layers:
        if name in merged:
            ax.plot(tt, activation_energy(merged[name], len(tt)), lw=1.0, label=name.replace("typewell_encoder.", "t."))
    ax.set_title("Typewell feature energy by block")
    ax.set_ylabel("energy [0,1]")
    ax.legend(loc="upper right", ncol=3, fontsize=8)

    heat_specs = [
        ("horizontal_encoder.stem", len(md), [float(md.min()), float(md.max()), 0, 32], "h.stem channels"),
        ("horizontal_encoder.block1", len(md), [float(md.min()), float(md.max()), 0, 32], "h.block1 channels"),
        ("horizontal_encoder.block2", len(md), [float(md.min()), float(md.max()), 0, 32], "h.block2 channels"),
        ("output.h_feats", len(md), [float(md.min()), float(md.max()), 0, 32], "h.final channels"),
    ]
    for ax, (name, axis_len, extent, title) in zip(axes[4:8], heat_specs):
        if name in merged:
            hm = channel_heatmap(merged[name], axis_len, 32)
            im = ax.imshow(hm, aspect="auto", origin="lower", extent=extent, cmap="coolwarm", vmin=-4, vmax=4)
            fig.colorbar(im, ax=ax, fraction=0.015)
        ax.set_title(title)
        ax.set_ylabel("channel")

    ax = axes[8]
    if "directional_motif_logits" in out:
        logits = torch_to_numpy(out["directional_motif_logits"][0].float())
        prob = np.exp(logits - np.nanmax(logits, axis=1, keepdims=True))
        prob = prob / np.maximum(prob.sum(axis=1, keepdims=True), 1e-12)
        ax.plot(md, prob[:, 0], lw=0.8, label="p_down")
        ax.plot(md, prob[:, 1], lw=0.8, label="p_neutral")
        ax.plot(md, prob[:, 2], lw=0.8, label="p_up")
        ax2 = ax.twinx()
        ax2.plot(md, tvt - anchor, color="black", lw=0.7, alpha=0.5, label="TVT-anchor")
        ax2.set_ylabel("TVT-anchor")
        ax.set_title("Directional motif probabilities")
        ax.legend(loc="upper left", ncol=3)
    else:
        ax.text(0.02, 0.5, "No directional_motif_logits", transform=ax.transAxes)
        ax.set_title("Directional motif probabilities")

    for ax, key, title in [
        (axes[9], "raw_scores", "Raw dot-product logits"),
        (axes[10], "conditioned_reader_scores", "Conditioned typewell reader logits"),
        (axes[11], "scores", "Final logits"),
    ]:
        if key not in out:
            ax.text(0.02, 0.5, f"No {key}", transform=ax.transAxes)
            ax.set_title(title)
            continue
        matrix = torch_to_numpy(out[key][0].float())
        im = ax.imshow(
            matrix.T,
            aspect="auto",
            origin="lower",
            extent=[float(md.min()), float(md.max()), float(tt.min()), float(tt.max())],
            cmap="viridis",
        )
        ax.plot(md, tvt, color="white", lw=1.0, label="true")
        ax.plot(md, anchor, color="#ffcc00", lw=0.8, label="anchor")
        ax.set_title(title)
        ax.set_ylabel("TVT")
        ax.legend(loc="upper right")
        fig.colorbar(im, ax=ax, fraction=0.015)

    # The final matrix is shown above; keep the x-label only on the last axis.
    axes[-1].set_xlabel("MD")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140)
    plt.close(fig)


def inspect_checkpoint(
    ckpt_path: Path,
    modules: dict[str, ModuleType],
    data_dir: Path,
    wells: list[str],
    device: torch.device,
    out_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    checkpoint_id = safe_slug(ckpt_path)
    inventory = {"checkpoint": checkpoint_id, "path": str(ckpt_path), "loaded": False}
    try:
        model, args, ckpt, module_key = build_model_for_checkpoint(ckpt_path, modules, device)
        module = modules[module_key]
        inventory.update(
            {
                "loaded": True,
                "module": module_key,
                "epoch": ckpt.get("epoch", ""),
                "score": ckpt.get("score", ""),
                "h_channels": ckpt.get("h_channels", ""),
                "t_channels": ckpt.get("t_channels", ""),
                "embed_dim": getattr(args, "embed_dim", ""),
                "out_dim": getattr(args, "out_dim", ""),
                "align_dim": getattr(args, "align_dim", ""),
            }
        )
    except Exception as exc:  # noqa: BLE001
        inventory["error"] = f"{type(exc).__name__}: {exc}"
        return inventory, [], []

    fstats = conv_filter_stats(model, checkpoint_id)
    astats: list[dict[str, Any]] = []
    fig_dir = out_dir / "figures" / checkpoint_id
    for well_id in wells:
        try:
            w = load_well(module, well_id, data_dir)
            out, captures, orig_len = forward_with_captures(model, module, w, device, ckpt)
            out = slice_model_outputs(out, orig_len)
            astats.extend(activation_stats(checkpoint_id, w, captures, out))
            plot_checkpoint_well(checkpoint_id, w, out, captures, fig_dir / f"{well_id}_conv_blocks.png")
        except Exception as exc:  # noqa: BLE001
            astats.append(
                {
                    "checkpoint": checkpoint_id,
                    "well": well_id,
                    "layer": "__ERROR__",
                    "axis": "",
                    "mean_energy": float("nan"),
                    "p95_energy": float("nan"),
                    "roughness_energy": float("nan"),
                    "argmax_position": -1,
                    "corr_abs_delta_tvt_eval": float("nan"),
                    "corr_signed_delta_tvt_eval": float("nan"),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return inventory, fstats, astats


def write_report(out_dir: Path, inventory: pd.DataFrame, filter_stats_df: pd.DataFrame, activation_stats_df: pd.DataFrame) -> None:
    lines = [
        "# HiFormer Conv Block Audit",
        "",
        f"- checkpoints inspected: {len(inventory)}",
        f"- checkpoints loaded: {int(inventory.get('loaded', pd.Series(dtype=bool)).fillna(False).sum())}",
        f"- filter-stat rows: {len(filter_stats_df)}",
        f"- activation-stat rows: {len(activation_stats_df)}",
        "",
        "## Files",
        "",
        "- `checkpoint_inventory.csv`",
        "- `filter_stats.csv`",
        "- `activation_stats.csv`",
        "- `figures/<checkpoint>/<well>_conv_blocks.png`",
        "",
        "## Reading Guide",
        "",
        "The key visual failure mode we are looking for is excessive smoothing: feature energy curves that remain flat across rupture zones, and channel heatmaps that lose local GR texture after `block1` or `block2`.",
        "",
    ]
    if len(inventory):
        failed = inventory[~inventory["loaded"].astype(bool)] if "loaded" in inventory else pd.DataFrame()
        if len(failed):
            lines += ["## Unloaded Checkpoints", ""]
            for _, row in failed.head(20).iterrows():
                lines.append(f"- `{row['checkpoint']}`: {row.get('error', '')}")
            lines.append("")
    (out_dir / "conv_block_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--outputs-root", default=str(ROOT / "outputs"))
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p.add_argument("--checkpoint", action="append", default=[])
    p.add_argument("--well", action="append", default=[])
    p.add_argument("--max-checkpoints", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    modules = load_modules()
    if not modules:
        raise RuntimeError("no compatible HiFormer training module found")

    if args.checkpoint:
        checkpoints = [Path(p) for p in args.checkpoint]
    else:
        checkpoints = find_checkpoints(Path(args.outputs_root), args.max_checkpoints)
    wells = args.well or DEFAULT_WELLS

    inventory_rows = []
    filter_rows = []
    activation_rows = []
    print(f"[audit] checkpoints={len(checkpoints)} wells={wells} device={device}")
    for i, ckpt in enumerate(checkpoints, 1):
        print(f"[audit] {i}/{len(checkpoints)} {ckpt}")
        inv, fs, acts = inspect_checkpoint(ckpt, modules, Path(args.data_dir), wells, device, out_dir)
        inventory_rows.append(inv)
        filter_rows.extend(fs)
        activation_rows.extend(acts)

    inventory = pd.DataFrame(inventory_rows)
    filter_stats_df = pd.DataFrame(filter_rows)
    activation_stats_df = pd.DataFrame(activation_rows)
    inventory.to_csv(out_dir / "checkpoint_inventory.csv", index=False)
    filter_stats_df.to_csv(out_dir / "filter_stats.csv", index=False)
    activation_stats_df.to_csv(out_dir / "activation_stats.csv", index=False)
    write_report(out_dir, inventory, filter_stats_df, activation_stats_df)
    print(f"[audit] wrote {out_dir}")


if __name__ == "__main__":
    main()
