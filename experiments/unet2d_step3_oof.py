#!/usr/bin/env python3
"""U-Net 2D — Step 3: real OOF (train wells != val wells).

Split by WELL (seed-fixed), train with early stopping on val column-CE,
decode val wells (per-column soft-argmax AND argmax), and compare against
hold / dip / compact PF on the same rows, by distance bin.

Known risk to inspect: OOF probability maps may be multi-modal (aliases);
soft-argmax averages modes.  We therefore also export per-well prob-map
entropy and mode stats to decide whether a continuity decoder is step 4.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch.nn as nn
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from unet2d_step2_overfit import UNet, column_ce, load_wells, tensor_from_array  # noqa: E402

DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]
MD_DISTANCE_CHANNEL = -1
MD_DISTANCE_FALLBACK_CHANNEL = 3  # default for unet2d_step1_build_matrices.
MD_DISTANCE_CHANNEL_NAMES = {
    "md_distance_from_anchor",
    "md_from_anchor",
    "md_distance_from_anchor_norm",
}


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def resolve_md_distance_channel(data: list[dict], requested: int) -> int:
    if requested >= 0:
        return int(requested)
    if data:
        names = [str(x) for x in data[0].get("channel_names", [])]
        for i, name in enumerate(names):
            if name in MD_DISTANCE_CHANNEL_NAMES:
                return i
    return MD_DISTANCE_FALLBACK_CHANNEL


class UNetSeqFusion(nn.Module):
    """U-Net with a BiGRU branch fused just before the logit head.

    The U-Net branch produces a dense [MD, TVT] representation. The sequence
    branch reads horizontal-only channels at each MD row, broadcasts the BiGRU
    embedding over TVT states, concatenates, then scores each cell.
    """

    def __init__(
        self,
        cin: int,
        base: int,
        depth: int,
        seq_channels: list[int],
        seq_hidden: int = 32,
        seq_layers: int = 1,
        seq_dropout: float = 0.0,
    ):
        super().__init__()
        if not seq_channels:
            raise ValueError("seq_channels cannot be empty for UNetSeqFusion")
        self.unet = UNet(cin=cin, base=base, depth=depth)
        self.seq_channels = list(seq_channels)
        self.seq_hidden = int(seq_hidden)
        self.seq_layers = int(seq_layers)
        self.seq = nn.GRU(
            input_size=len(self.seq_channels),
            hidden_size=self.seq_hidden,
            num_layers=self.seq_layers,
            batch_first=True,
            bidirectional=True,
            dropout=float(seq_dropout) if self.seq_layers > 1 else 0.0,
        )
        fusion_in = base + 2 * self.seq_hidden
        self.head = nn.Sequential(
            nn.Conv2d(fusion_in, base, 1, bias=False),
            nn.BatchNorm2d(base),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, 1, 1),
        )

    def forward(self, x):
        feat = self.unet.forward_features(x)  # [B, C, H, K]
        seq_in = x[:, self.seq_channels, :, 0].transpose(1, 2).contiguous()  # [B, H, F]
        seq_out, _ = self.seq(seq_in)
        seq_map = seq_out.transpose(1, 2).unsqueeze(-1).expand(-1, -1, feat.shape[-2], feat.shape[-1])
        fused = torch.cat([feat, seq_map], dim=1)
        return self.head(fused).squeeze(1)


def rmse(e: np.ndarray) -> float:
    e = e[np.isfinite(e)]
    return float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan")


def column_ce_weighted(
    logits: torch.Tensor,
    target: torch.Tensor,
    k_valid: int,
    row_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Cross-entropy per MD column, optionally weighted by MD-row.

    The target is a soft Gaussian column over state. Padding rows have zero
    target mass and are masked out. Row weights are normalized outside this
    function so the loss scale remains comparable across strategies.
    """
    logits = logits[..., :k_valid]
    target = target[..., :k_valid]
    tsum = target.sum(dim=-1, keepdim=True)
    valid = tsum.squeeze(-1) > 1e-4
    t = target / tsum.clamp_min(1e-8)
    ce = -(t * F.log_softmax(logits, dim=-1)).sum(dim=-1)
    if row_weight is None:
        return ce[valid].mean() if valid.any() else ce.mean() * 0.0
    w = row_weight[:, : ce.shape[1]].to(device=ce.device, dtype=ce.dtype)
    valid = valid & torch.isfinite(w) & (w > 0)
    if not valid.any():
        return ce.mean() * 0.0
    return (ce[valid] * w[valid]).sum() / w[valid].sum().clamp_min(1e-8)


def row_weights_from_batch(X: torch.Tensor, args) -> torch.Tensor | None:
    """Build loss weights from distance to anchor, using only input channels.

    Modes:
    - uniform: no reweighting.
    - near_anchor: corrects the observed failure close to the anchor.
    - far_field: emphasizes the interval where the U-Net already starts
      beating the PF baseline.
    - anchor_far: protects the near-anchor region while still rewarding
      far-field improvements.
    """
    if args.loss_mode == "uniform":
        return None
    md_ch = int(args.md_distance_channel)
    if X.shape[1] <= md_ch:
        raise ValueError(f"need channel {md_ch}=md_distance_from_anchor for loss_mode={args.loss_mode}")
    dist_ft = X[:, md_ch, :, 0].float().abs() * args.md_distance_scale
    w = torch.ones_like(dist_ft)
    if args.loss_mode in {"near_anchor", "anchor_far"}:
        near = torch.exp(-0.5 * (dist_ft / max(args.near_ft, 1.0)) ** 2)
        w = w + args.near_weight * near
    if args.loss_mode in {"far_field", "anchor_far"}:
        span = max(args.far_full_ft - args.far_start_ft, 1.0)
        far = ((dist_ft - args.far_start_ft) / span).clamp(0.0, 1.0)
        w = w + args.far_weight * far
    return w / w.mean(dim=1, keepdim=True).clamp_min(1e-6)


def crop_start_from_mode(d: dict, crop: int, rng: np.random.Generator, args) -> int:
    """Pick a crop start. This changes what the model sees, not the objective."""
    N = d["channels"].shape[1]
    if N <= crop:
        return 0
    if args.crop_mode == "uniform":
        return int(rng.integers(N - crop))
    md_ch = int(args.md_distance_channel)
    if d["channels"].shape[0] <= md_ch:
        raise ValueError(f"need channel {md_ch}=md_distance_from_anchor for crop_mode={args.crop_mode}")
    dist = np.asarray(d["channels"][md_ch, :, 0], dtype=np.float32) * float(args.md_distance_scale)
    if args.crop_mode == "near_anchor":
        weights = np.exp(-0.5 * (dist / max(args.near_ft, 1.0)) ** 2)
    elif args.crop_mode == "far_field":
        span = max(args.far_full_ft - args.far_start_ft, 1.0)
        weights = 0.05 + np.clip((dist - args.far_start_ft) / span, 0.0, 1.0)
    elif args.crop_mode == "mixed_anchor_far":
        if float(rng.random()) < args.mixed_near_prob:
            weights = np.exp(-0.5 * (dist / max(args.near_ft, 1.0)) ** 2)
        else:
            span = max(args.far_full_ft - args.far_start_ft, 1.0)
            weights = 0.05 + np.clip((dist - args.far_start_ft) / span, 0.0, 1.0)
    else:
        raise ValueError(f"unknown crop_mode={args.crop_mode}")
    centers = np.arange(N)
    lo = crop // 2
    hi = N - (crop - lo)
    mask = (centers >= lo) & (centers <= hi)
    weights = np.where(mask, weights, 0.0)
    if not np.isfinite(weights).all() or float(weights.sum()) <= 0:
        center = int(rng.integers(lo, hi + 1))
    else:
        weights = weights / weights.sum()
        center = int(rng.choice(centers, p=weights))
    return int(np.clip(center - lo, 0, N - crop))


def sample_batch_strategy(data: list[dict], batch: int, crop: int, rng: np.random.Generator, device, args):
    xs, ys, ss, ts = [], [], [], []
    for _ in range(batch):
        d = data[rng.integers(len(data))]
        N = d["channels"].shape[1]
        if N <= crop:
            x = d["channels"]
            y = d["target"]
            t = d["true_tvt"]
            s = d["state_grid"]
            padn = crop - N
            if padn > 0:
                x = np.pad(x, ((0, 0), (0, padn), (0, 0)))
                y = np.pad(y, ((0, padn), (0, 0)))
                t = np.pad(t, (0, padn), constant_values=np.nan)
                s = np.pad(s, ((0, padn), (0, 0)), mode="edge")
        else:
            if args.crop_mode == "uniform":
                i0 = int(rng.integers(N - crop))
            else:
                i0 = crop_start_from_mode(d, crop, rng, args)
            x = d["channels"][:, i0:i0 + crop, :]
            y = d["target"][i0:i0 + crop, :]
            t = d["true_tvt"][i0:i0 + crop]
            s = d["state_grid"][i0:i0 + crop, :]
        if s.shape[1] < args.pad_k:
            s = np.pad(s, ((0, 0), (0, args.pad_k - s.shape[1])), mode="edge")
        else:
            s = s[:, : args.pad_k]
        xs.append(x)
        ys.append(y)
        ss.append(s)
        ts.append(t)
    X = tensor_from_array(np.stack(xs).astype(np.float32), device=device)
    Y = tensor_from_array(np.stack(ys).astype(np.float32), device=device)
    S = tensor_from_array(np.stack(ss).astype(np.float32), device=device)
    T = tensor_from_array(np.stack(ts).astype(np.float32), device=device)
    X = augment_batch_inputs(X, args)
    return X, Y, S, T


def augment_batch_inputs(X: torch.Tensor, args) -> torch.Tensor:
    """Train-time augmentations that preserve the TVT target.

    These perturb measurement style, not geometry:
    - shared affine jitter on horizontal/typewell GR z channels preserves
      relative GR compatibility while reducing scale overfit.
    - small independent GR noise tests robustness to tool/borehole noise.
    - horizontal GR row dropout simulates missing/noisy horizontal readings
      and updates the observed-mask channel when present.
    """
    h_ch = int(args.aug_hgr_channel)
    t_ch = int(args.aug_tgr_channel)
    m_ch = int(args.aug_mask_channel)
    if max(h_ch, t_ch, m_ch) >= X.shape[1]:
        return X

    if args.aug_gr_affine_scale > 0 or args.aug_gr_affine_shift > 0:
        b = X.shape[0]
        scale = torch.ones((b, 1, 1), device=X.device, dtype=X.dtype)
        shift = torch.zeros((b, 1, 1), device=X.device, dtype=X.dtype)
        if args.aug_gr_affine_scale > 0:
            scale = scale + (2.0 * torch.rand_like(scale) - 1.0) * float(args.aug_gr_affine_scale)
            scale = scale.clamp_min(0.05)
        if args.aug_gr_affine_shift > 0:
            shift = torch.randn_like(shift) * float(args.aug_gr_affine_shift)
        X[:, h_ch] = X[:, h_ch] * scale + shift
        X[:, t_ch] = X[:, t_ch] * scale + shift

    if args.aug_gr_noise_std > 0:
        std = float(args.aug_gr_noise_std)
        X[:, h_ch] = X[:, h_ch] + torch.randn_like(X[:, h_ch]) * std
        X[:, t_ch] = X[:, t_ch] + torch.randn_like(X[:, t_ch]) * std

    if args.aug_hgr_row_drop_prob > 0:
        p = min(max(float(args.aug_hgr_row_drop_prob), 0.0), 1.0)
        row_drop = (torch.rand((X.shape[0], X.shape[2], 1), device=X.device) < p)
        X[:, h_ch] = X[:, h_ch].masked_fill(row_drop, 0.0)
        X[:, m_ch] = X[:, m_ch].masked_fill(row_drop, 0.0)
    return X


def expected_tvt_from_logits(logits: torch.Tensor, states: torch.Tensor, k_valid: int) -> torch.Tensor:
    k = min(logits.shape[-1], states.shape[-1], k_valid)
    prob = F.softmax(logits[..., :k], dim=-1)
    s = states[..., :k].to(device=logits.device, dtype=logits.dtype)
    if s.ndim == 2:
        return (prob * s[:, None, :]).sum(dim=-1)
    return (prob * s[:, : logits.shape[1], :]).sum(dim=-1)


def path_loss_from_logits(logits: torch.Tensor, states: torch.Tensor, true_tvt: torch.Tensor, args) -> torch.Tensor:
    if args.path_loss_weight <= 0:
        return logits.mean() * 0.0
    pred = expected_tvt_from_logits(logits, states, args.pad_k)
    target = true_tvt[:, : pred.shape[1]].to(device=pred.device, dtype=pred.dtype)
    valid = torch.isfinite(target)
    if not valid.any():
        return pred.mean() * 0.0
    if args.path_loss == "huber":
        raw = F.smooth_l1_loss(pred[valid], target[valid], beta=args.path_huber_beta, reduction="mean")
    elif args.path_loss == "l1":
        raw = torch.mean(torch.abs(pred[valid] - target[valid]))
    elif args.path_loss == "l2":
        raw = torch.mean((pred[valid] - target[valid]) ** 2).sqrt()
    else:
        raise ValueError(f"unknown path_loss={args.path_loss}")
    return raw / max(args.path_loss_scale, 1e-6)


def hard_bin_ce_from_logits(logits: torch.Tensor, states: torch.Tensor, true_tvt: torch.Tensor, args) -> torch.Tensor:
    """Cross-entropy to the nearest true TVT bin.

    This is deliberately supervised and sharper than the Gaussian target CE.
    It should reduce broad probability ridges without relying on entropy
    minimization, which can make confidently wrong predictions.
    """
    if args.hard_ce_weight <= 0:
        return logits.mean() * 0.0
    k = min(logits.shape[-1], states.shape[-1], args.pad_k)
    s = states[..., :k].to(device=logits.device, dtype=logits.dtype)
    target = true_tvt[:, : logits.shape[1]].to(device=logits.device, dtype=logits.dtype)
    valid = torch.isfinite(target)
    if not valid.any():
        return logits.mean() * 0.0
    if s.ndim == 2:
        idx = torch.argmin(torch.abs(s[:, None, :] - target[:, :, None]), dim=-1)
    else:
        idx = torch.argmin(torch.abs(s[:, : logits.shape[1], :] - target[:, :, None]), dim=-1)
    ce = F.cross_entropy(
        logits[..., :k].reshape(-1, k),
        idx.reshape(-1),
        reduction="none",
    ).reshape_as(target)
    return ce[valid].mean()


@torch.no_grad()
def infer_prob(model, d, device, pad_mult: int = 16) -> np.ndarray:
    ch = d["channels"]
    N = ch.shape[1]
    padn = (pad_mult - N % pad_mult) % pad_mult
    x = (np.pad(ch, ((0, 0), (0, padn), (0, 0))) if padn else ch).astype(np.float32)
    logits = model(tensor_from_array(x[None], device=device))[0, :N, : d["K_valid"]]
    return np.asarray(F.softmax(logits, dim=-1).detach().cpu().tolist(), dtype=np.float32)


@torch.no_grad()
def val_loss(model, data, device, pad_k: int) -> float:
    tot, n = 0.0, 0
    for d in data:
        ch = d["channels"]
        N = ch.shape[1]
        padn = (16 - N % 16) % 16
        x = (np.pad(ch, ((0, 0), (0, padn), (0, 0))) if padn else ch).astype(np.float32)
        y = (np.pad(d["target"], ((0, padn), (0, 0))) if padn else d["target"]).astype(np.float32)
        logits = model(tensor_from_array(x[None], device=device))
        loss = column_ce(logits, tensor_from_array(y[None], device=device), pad_k)
        tot += float(loss) * N
        n += N
    return tot / max(n, 1)


def compact_pf_for_well(well: str, data_dir: str) -> dict | None:
    """Compact PF baseline on the same eval rows/stride as the step-1 tensors."""
    import os

    from run_anchor_crossing_pin_oracle import compact_pf, smooth5

    hfp = os.path.join(data_dir, f"{well}__horizontal_well.csv")
    tfp = os.path.join(data_dir, f"{well}__typewell.csv")
    if not (os.path.exists(hfp) and os.path.exists(tfp)):
        return None
    h = pd.read_csv(hfp).sort_values("MD").reset_index(drop=True)
    tw = pd.read_csv(tfp).dropna(subset=["TVT", "GR"]).sort_values("TVT")
    md = h["MD"].to_numpy(float)
    Z = h["Z"].to_numpy(float)
    ti = h["TVT_input"].to_numpy(float)
    y = h["TVT"].to_numpy(float)
    vis = np.isfinite(ti)
    ev = (~vis) & np.isfinite(y)
    p = int(np.where(vis)[0][-1])
    eidx = np.where(ev & (np.arange(len(h)) > p))[0][::4]  # step-1 stride
    tt = tw["TVT"].to_numpy(float)
    TG = smooth5(tw["GR"].to_numpy(float))
    gh = smooth5(h["GR"].to_numpy(float))
    Avis = np.column_stack([np.ones(vis.sum()), gh[vis]])
    try:
        b0, b1 = np.linalg.lstsq(Avis, np.interp(ti[vis], tt, TG), rcond=None)[0]
        ghc = b0 + b1 * gh
    except Exception:
        ghc = gh
    sig0 = max(float(np.std(ghc[vis] - np.interp(ti[vis], tt, TG))), 8.0)
    amd = float(md[p])
    tail = vis & (md >= amd - 500.0)
    if tail.sum() < 5:
        tail = vis
    rate_A = float(np.polyfit(md[tail] - amd, (ti + Z)[tail], 1)[0])
    est = compact_pf(md, Z, ti, p, amd, ghc, tt, TG, sig0, rate_A, eidx)
    return {"md": md[eidx], "pf": est[eidx] - Z[eidx]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/unet2d_data120")
    ap.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction/train")
    ap.add_argument("--out-dir", default="outputs/unet2d_step3_oof")
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pad-k", type=int, default=192)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-kind", default="unet", choices=["unet", "hybrid_seq"])
    ap.add_argument("--seq-channels", default="0,2,3,5", help="Input channels read by the BiGRU branch for hybrid_seq.")
    ap.add_argument("--seq-hidden", type=int, default=32)
    ap.add_argument("--seq-layers", type=int, default=1)
    ap.add_argument("--seq-dropout", type=float, default=0.0)
    ap.add_argument("--aug-gr-affine-scale", type=float, default=0.0)
    ap.add_argument("--aug-gr-affine-shift", type=float, default=0.0)
    ap.add_argument("--aug-gr-noise-std", type=float, default=0.0)
    ap.add_argument("--aug-hgr-row-drop-prob", type=float, default=0.0)
    ap.add_argument("--aug-hgr-channel", type=int, default=0)
    ap.add_argument("--aug-tgr-channel", type=int, default=1)
    ap.add_argument("--aug-mask-channel", type=int, default=5)
    ap.add_argument("--split-json", default="", help="Optional split.json from a previous run for controlled comparisons.")
    ap.add_argument("--loss-mode", default="uniform", choices=["uniform", "near_anchor", "far_field", "anchor_far"])
    ap.add_argument("--near-weight", type=float, default=4.0)
    ap.add_argument("--near-ft", type=float, default=400.0)
    ap.add_argument("--far-weight", type=float, default=3.0)
    ap.add_argument("--far-start-ft", type=float, default=1000.0)
    ap.add_argument("--far-full-ft", type=float, default=2500.0)
    ap.add_argument("--crop-mode", default="uniform", choices=["uniform", "near_anchor", "far_field", "mixed_anchor_far"])
    ap.add_argument("--mixed-near-prob", type=float, default=0.35)
    ap.add_argument("--md-distance-channel", type=int, default=MD_DISTANCE_CHANNEL)
    ap.add_argument("--md-distance-scale", type=float, default=5000.0)
    ap.add_argument("--path-loss-weight", type=float, default=0.0)
    ap.add_argument("--path-loss", default="huber", choices=["huber", "l1", "l2"])
    ap.add_argument("--path-huber-beta", type=float, default=5.0)
    ap.add_argument("--path-loss-scale", type=float, default=10.0)
    ap.add_argument("--hard-ce-weight", type=float, default=0.0)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    in_dir = Path(args.in_dir)
    wells = sorted(f.stem for f in in_dir.glob("*.npz"))
    data = load_wells(in_dir, wells, args.pad_k)
    if args.split_json:
        split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
        by_well = {d["well"]: d for d in data}
        train_set = [by_well[w] for w in split["train"] if w in by_well]
        val_set = [by_well[w] for w in split["val"] if w in by_well]
        if not train_set or not val_set:
            raise SystemExit(f"empty train/val after applying split {args.split_json}")
    else:
        idx = rng.permutation(len(data))
        n_val = max(1, int(round(args.val_frac * len(data))))
        val_set = [data[i] for i in idx[:n_val]]
        train_set = [data[i] for i in idx[n_val:]]
    args.md_distance_channel = resolve_md_distance_channel(train_set or data, args.md_distance_channel)
    (out_dir / "split.json").write_text(json.dumps({
        "train": [d["well"] for d in train_set], "val": [d["well"] for d in val_set],
    }, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True), encoding="utf-8")
    print(
        f"[step3] train={len(train_set)} val={len(val_set)} device={device} "
        f"loss_mode={args.loss_mode} crop_mode={args.crop_mode} md_channel={args.md_distance_channel}",
        flush=True,
    )

    cin = int(train_set[0]["channels"].shape[0])
    print(f"[step3] input channels: {cin} {list(train_set[0].get('channel_names', []))}", flush=True)
    if args.model_kind == "hybrid_seq":
        seq_channels = parse_int_list(args.seq_channels)
        bad = [c for c in seq_channels if c < 0 or c >= cin]
        if bad:
            raise ValueError(f"seq_channels out of range for cin={cin}: {bad}")
        print(
            f"[step3] model=hybrid_seq seq_channels={seq_channels} "
            f"seq_hidden={args.seq_hidden} seq_layers={args.seq_layers}",
            flush=True,
        )
        model = UNetSeqFusion(
            cin=cin,
            base=args.base,
            depth=args.depth,
            seq_channels=seq_channels,
            seq_hidden=args.seq_hidden,
            seq_layers=args.seq_layers,
            seq_dropout=args.seq_dropout,
        ).to(device)
    else:
        print("[step3] model=unet", flush=True)
        model = UNet(cin=cin, base=args.base, depth=args.depth).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_vl, best_state, bad = float("inf"), None, 0
    train_log_rows = []
    t0 = time.time()
    for it in range(1, args.iters + 1):
        model.train()
        X, Y, S, T = sample_batch_strategy(train_set, args.batch, args.crop, rng, device, args)
        row_weight = row_weights_from_batch(X, args)
        logits = model(X)
        ce_loss = column_ce_weighted(logits, Y, args.pad_k, row_weight)
        path_loss = path_loss_from_logits(logits, S, T, args)
        hard_ce = hard_bin_ce_from_logits(logits, S, T, args)
        loss = ce_loss + args.path_loss_weight * path_loss + args.hard_ce_weight * hard_ce
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % args.val_every == 0:
            model.eval()
            vl = val_loss(model, val_set, device, args.pad_k)
            flag = ""
            if vl < best_vl - 1e-4:
                best_vl, bad = vl, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                flag = "  *best*"
            else:
                bad += 1
            rec = {
                "it": int(it),
                "train_loss": float(loss.item()),
                "train_ce": float(ce_loss.item()),
                "train_path": float(path_loss.item()),
                "train_hard_ce": float(hard_ce.item()),
                "val_loss": float(vl),
                "best_val_loss": float(best_vl),
                "bad": int(bad),
                "is_best": bool(flag),
                "elapsed_sec": float(time.time() - t0),
                "loss_mode": args.loss_mode,
                "crop_mode": args.crop_mode,
            }
            train_log_rows.append(rec)
            with open(out_dir / "train_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            pd.DataFrame(train_log_rows).to_csv(out_dir / "train_log.csv", index=False)
            print(
                f"[step3] it={it}  train={loss.item():.4f} ce={ce_loss.item():.4f} "
                f"path={path_loss.item():.4f} hard_ce={hard_ce.item():.4f}  "
                f"val={vl:.4f}{flag}  ({time.time()-t0:.0f}s)",
                flush=True,
            )
            if bad >= args.patience:
                print("[step3] early stop")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), out_dir / "unet_oof.pt")

    # --- decode val wells + baselines ---
    model.eval()
    rows, dists, errs = [], [], {n: [] for n in ["unet_soft", "unet_hard", "pf", "hold", "dip"]}
    for d in val_set:
        prob = infer_prob(model, d, device)
        states = d["states"][: d["K_valid"]]
        state_grid = d.get("state_grid")
        if state_grid is not None:
            state_grid = state_grid[: prob.shape[0], : d["K_valid"]]
            soft = np.sum(prob * state_grid, axis=-1)
            hard = state_grid[np.arange(prob.shape[0]), np.argmax(prob, axis=-1)]
        else:
            soft = prob @ states
            hard = states[np.argmax(prob, axis=-1)]
        ent = float(np.mean(-np.sum(prob * np.log(prob + 1e-9), axis=-1)))
        true = d["true_tvt"]
        md_e = d["md_eval"]
        pfres = compact_pf_for_well(d["well"], args.data_dir)
        pf = np.interp(md_e, pfres["md"], pfres["pf"]) if pfres else np.full(len(md_e), np.nan)
        anchor_tvt = float(true[0] - (true[0] - (d["dip_tvt"][0])))  # fallback
        # anchor level: dip at md[0] ~ anchor; use dip_tvt[0] as proxy of anchor start
        hold = np.full(len(md_e), d["dip_tvt"][0])
        dip = d["dip_tvt"]
        amd = md_e[0]
        dist = md_e - amd
        preds = {"unet_soft": soft, "unet_hard": hard, "pf": pf, "hold": hold, "dip": dip}
        row = {"well": d["well"], "prob_entropy": ent}
        for n, pr in preds.items():
            row[f"rmse_{n}"] = rmse(pr - true)
            errs[n].append((pr - true).astype(np.float32))
        rows.append(row)
        dists.append(dist.astype(np.float32))
        np.save(out_dir / f"{d['well']}_prob.npy", prob.astype(np.float16))

    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "val_metrics.csv", index=False)
    dist = np.concatenate(dists)
    errc = {n: np.concatenate(v) for n, v in errs.items()}
    names = list(errc.keys())
    lines = [f"# U-Net 2D step 3 OOF — train={len(train_set)} val={len(val_set)}  best_val_ce={best_vl:.4f}", "",
             "```", f"{'dist(ft)':14}{'n':>9}" + "".join(f"{n:>11}" for n in names)]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if m.sum() == 0:
            continue
        lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>9}" + "".join(f"{rmse(errc[n][m]):>11.2f}" for n in names))
    lines.append(f"{'GLOBAL':14}{len(dist):>9}" + "".join(f"{rmse(errc[n]):>11.2f}" for n in names))
    lines += ["```", "", "per-well median: " + "  ".join(f"{n}={meta[f'rmse_{n}'].median():.2f}" for n in names),
              f"unet_soft<pf: {int((meta['rmse_unet_soft'] < meta['rmse_pf']).sum())}/{len(meta)}",
              f"mean prob-map entropy: {meta['prob_entropy'].mean():.2f} nats (uniform={np.log(181):.2f})"]
    report = "\n".join(lines)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
