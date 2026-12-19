#!/usr/bin/env python3
"""Visualize intermediate U-Net 2D activations on selected wells.

This is an audit tool, not a training script. It answers:
  - What does the model emphasize in the input matrix?
  - Are deep layers following the true TVT path, the anchor, or artifacts?
  - Do easy/medium/hard wells activate different structures?

Outputs one summary PNG per selected well plus a CSV with selected cases.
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
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from unet2d_step2_overfit import UNet, tensor_from_array  # noqa: E402


def rmse(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x * x))) if len(x) else float("nan")


def load_config(run_dir: Path, args) -> dict:
    cfg = {}
    f = run_dir / "config.json"
    if f.exists():
        cfg.update(json.loads(f.read_text(encoding="utf-8")))
    if args.base is not None:
        cfg["base"] = args.base
    if args.depth is not None:
        cfg["depth"] = args.depth
    if args.pad_k is not None:
        cfg["pad_k"] = args.pad_k
    cfg.setdefault("base", 12)
    cfg.setdefault("depth", 3)
    cfg.setdefault("pad_k", 192)
    return cfg


def select_wells(run_dir: Path, args) -> pd.DataFrame:
    if args.wells:
        wells = [w.strip() for w in args.wells.split(",") if w.strip()]
        return pd.DataFrame({"well": wells, "case": ["manual"] * len(wells)})
    m = run_dir / "val_metrics.csv"
    if not m.exists():
        raise FileNotFoundError(f"missing {m}; pass --wells explicitly")
    df = pd.read_csv(m).dropna(subset=["rmse_unet_soft"]).sort_values("rmse_unet_soft").reset_index(drop=True)
    if len(df) == 0:
        raise ValueError("empty val_metrics.csv")
    picks: list[dict] = []
    slots = [
        ("easy", np.linspace(0.05, 0.15, args.per_group)),
        ("mid", np.linspace(0.45, 0.55, args.per_group)),
        ("hard", np.linspace(0.85, 0.95, args.per_group)),
    ]
    used: set[str] = set()
    for name, qs in slots:
        for q in qs:
            idx = int(np.clip(round(q * (len(df) - 1)), 0, len(df) - 1))
            row = df.iloc[idx].to_dict()
            if row["well"] in used:
                continue
            used.add(row["well"])
            row["case"] = name
            picks.append(row)
    return pd.DataFrame(picks)


def load_npz(npz_dir: Path, well: str, pad_k: int) -> dict:
    z = np.load(npz_dir / f"{well}.npz")
    ch = z["channels"].astype(np.float32)
    target = z["target"].astype(np.float32)
    k_valid = ch.shape[2]
    if k_valid < pad_k:
        ch = np.pad(ch, ((0, 0), (0, 0), (0, pad_k - k_valid)))
        target = np.pad(target, ((0, 0), (0, pad_k - k_valid)))
    return {
        "well": well,
        "channels": ch,
        "target": target,
        "K_valid": k_valid,
        "states": z["states"].astype(np.float32),
        "md_eval": z["md_eval"].astype(np.float32),
        "true_tvt": z["true_tvt"].astype(np.float32),
        "dip_tvt": z["dip_tvt"].astype(np.float32) if "dip_tvt" in z.files else None,
        "channel_names": z["channel_names"].astype(str) if "channel_names" in z.files else np.asarray([f"c{i}" for i in range(ch.shape[0])]),
    }


def pad_full_input(ch: np.ndarray, pad_mult: int = 16) -> tuple[np.ndarray, int]:
    n = ch.shape[1]
    padn = (pad_mult - n % pad_mult) % pad_mult
    x = np.pad(ch, ((0, 0), (0, padn), (0, 0))) if padn else ch
    return x.astype(np.float32), padn


def activation_summary(a: torch.Tensor, n: int, k: int) -> np.ndarray:
    """Channel-wise mean absolute activation, upsampled to original grid."""
    x = a.detach().float().abs().mean(dim=1, keepdim=True)
    x = F.interpolate(x, size=(n, k), mode="bilinear", align_corners=False)[0, 0]
    arr = x.cpu().numpy()
    lo, hi = np.nanpercentile(arr, [2, 98])
    if np.isfinite(hi - lo) and hi > lo:
        arr = np.clip((arr - lo) / (hi - lo), 0, 1)
    return arr.astype(np.float32)


def top_channel_maps(a: torch.Tensor, n: int, k: int, top_n: int = 4) -> list[tuple[int, np.ndarray]]:
    x = a.detach().float()[0]
    score = x.flatten(1).std(dim=1)
    ids = torch.argsort(score, descending=True)[:top_n].cpu().numpy().tolist()
    out = []
    for idx in ids:
        m = x[idx:idx + 1][None]
        m = F.interpolate(m, size=(n, k), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        lo, hi = np.nanpercentile(m, [2, 98])
        if np.isfinite(hi - lo) and hi > lo:
            m = np.clip((m - lo) / (hi - lo), 0, 1)
        out.append((int(idx), m.astype(np.float32)))
    return out


def run_one(model: UNet, d: dict, device: torch.device, layer_names: list[str]) -> tuple[np.ndarray, dict[str, torch.Tensor]]:
    acts: dict[str, torch.Tensor] = {}
    hooks = []
    modules = dict(model.named_modules())
    def make_hook(key: str):
        def _hook(_m, _inp, out):
            acts[key] = out.detach().cpu()
            return None
        return _hook
    for name in layer_names:
        if name not in modules:
            continue
        hooks.append(modules[name].register_forward_hook(make_hook(name)))
    x, padn = pad_full_input(d["channels"])
    with torch.no_grad():
        X = tensor_from_array(x[None]).to(device=device, dtype=torch.float32)
        logits = model(X)[0, : d["channels"].shape[1], : d["K_valid"]]
        prob = F.softmax(logits, dim=-1).cpu().numpy()
    for h in hooks:
        h.remove()
    return prob, acts


def plot_well(d: dict, prob: np.ndarray, acts: dict[str, torch.Tensor], out_path: Path, args) -> dict:
    n = len(d["md_eval"])
    k = d["K_valid"]
    states = d["states"][:k]
    md = d["md_eval"]
    true = d["true_tvt"]
    soft = prob @ states
    hard = states[np.argmax(prob, axis=-1)]
    entropy = -np.sum(prob * np.log(prob + 1e-9), axis=1)
    ext = [float(md[0]), float(md[-1]), float(states[0]), float(states[-1])]

    layer_order = [name for name in args.layers.split(",") if name in acts]
    nrows = 4 + len(layer_order)
    fig, axes = plt.subplots(nrows, 1, figsize=(16, 2.7 * nrows), sharex=True, sharey=False)
    if nrows == 1:
        axes = [axes]

    def overlay_path(ax):
        ax.plot(md, true, color="white", lw=1.4, label="true")
        ax.plot(md, soft, color="red", lw=1.0, label="soft")
        ax.plot(md, hard, color="orange", lw=0.7, alpha=0.8, label="hard")
        if d["dip_tvt"] is not None:
            ax.plot(md, d["dip_tvt"], color="cyan", lw=0.8, ls="--", alpha=0.7, label="dip metric")
        ax.set_ylabel("TVT")

    # Inputs
    for ax, ci in zip(axes[:2], [0, 1]):
        img = d["channels"][ci, :n, :k].T
        ax.imshow(img, aspect="auto", origin="lower", extent=ext, cmap="viridis")
        overlay_path(ax)
        cname = str(d["channel_names"][ci]) if ci < len(d["channel_names"]) else f"c{ci}"
        ax.set_title(f"{d['well']} input {ci}: {cname}")

    axes[2].imshow(prob.T, aspect="auto", origin="lower", extent=ext, cmap="magma")
    overlay_path(axes[2])
    axes[2].set_title(f"probability map | soft_rmse={rmse(soft - true):.2f} hard_rmse={rmse(hard - true):.2f}")
    axes[2].legend(loc="upper right", fontsize=8)

    axes[3].plot(md, entropy, color="black", lw=1.0, label="entropy")
    axes[3].plot(md, np.max(prob, axis=1), color="tab:blue", lw=1.0, label="max probability")
    axes[3].set_title("per-MD uncertainty")
    axes[3].legend(loc="upper right", fontsize=8)
    axes[3].set_ylabel("value")

    for ax, name in zip(axes[4:], layer_order):
        amap = activation_summary(acts[name], n, k)
        ax.imshow(amap.T, aspect="auto", origin="lower", extent=ext, cmap="inferno")
        overlay_path(ax)
        ax.set_title(f"activation mean|x|: {name} shape={tuple(acts[name].shape)}")

    axes[-1].set_xlabel("MD")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)

    # Top-channel diagnostic for bottleneck only; keeps output size manageable.
    if args.top_channels > 0 and "mid" in acts:
        fig, axs = plt.subplots(args.top_channels, 1, figsize=(16, 2.4 * args.top_channels), sharex=True, sharey=True)
        if args.top_channels == 1:
            axs = [axs]
        for ax, (idx, img) in zip(axs, top_channel_maps(acts["mid"], n, k, args.top_channels)):
            ax.imshow(img.T, aspect="auto", origin="lower", extent=ext, cmap="viridis")
            overlay_path(ax)
            ax.set_title(f"mid top channel {idx}")
        axs[-1].set_xlabel("MD")
        fig.tight_layout()
        fig.savefig(out_path.with_name(out_path.stem + "_mid_channels.png"), dpi=130)
        plt.close(fig)

    return {
        "well": d["well"],
        "rmse_soft": rmse(soft - true),
        "rmse_hard": rmse(hard - true),
        "mean_entropy": float(np.mean(entropy)),
        "mean_maxprob": float(np.mean(np.max(prob, axis=1))),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-dir", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--checkpoint", default="unet_oof.pt")
    ap.add_argument("--wells", default="")
    ap.add_argument("--per-group", type=int, default=2)
    ap.add_argument("--layers", default="downs.0,downs.1,downs.2,mid,upc.0,upc.1,upc.2")
    ap.add_argument("--top-channels", type=int, default=4)
    ap.add_argument("--base", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--pad-k", type=int, default=None)
    args = ap.parse_args()

    npz_dir = Path(args.npz_dir)
    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(run_dir, args)
    cases = select_wells(run_dir, args)
    cases.to_csv(out_dir / "selected_cases.csv", index=False)

    first = load_npz(npz_dir, str(cases.iloc[0]["well"]), int(cfg["pad_k"]))
    model = UNet(cin=int(first["channels"].shape[0]), base=int(cfg["base"]), depth=int(cfg["depth"]))
    ckpt = run_dir / args.checkpoint
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    rows = []
    for _, row in cases.iterrows():
        well = str(row["well"])
        d = load_npz(npz_dir, well, int(cfg["pad_k"]))
        prob, acts = run_one(model, d, device, [x.strip() for x in args.layers.split(",") if x.strip()])
        out = out_dir / f"{row.get('case', 'case')}_{well}_activations.png"
        rec = plot_well(d, prob, acts, out, args)
        rec["case"] = row.get("case", "")
        rows.append(rec)
        print(f"[viz] {well} -> {out} soft={rec['rmse_soft']:.2f} hard={rec['rmse_hard']:.2f}")
    pd.DataFrame(rows).to_csv(out_dir / "activation_metrics.csv", index=False)
    print(f"[viz] done -> {out_dir}")


if __name__ == "__main__":
    main()
