#!/usr/bin/env python3
"""Train the anisotropic MD x TVT aligner on real ROGII NPZ wells.

The synthetic prototype validates the architecture.  This runner uses real
horizontal/typewell GR and the train-only TVT target to learn an alignment map:

    P(typewell TVT index | horizontal MD index)

The deployable TVT band is built from visible TVT_input plus a margin, not from
hidden TVT.  Hidden TVT is used only as the training target in the train split.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from run_anisotropic_unet_alignment import (
    AnisotropicUNetAligner,
    append_jsonl,
    batch_to_device,
    export_debug_figures,
    robust_z,
    signal_features,
    train_one_epoch,
    evaluate,
)
from run_synthetic_gr_typewell_denoising_alignment import (
    BSplineCurveAligner,
    ResidualSplineCurveAligner,
    SequentialLogitRefinedAligner,
    SlopeBiGRUCurveAligner,
)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill: float = np.nan) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full(len(x_new), fill, dtype=np.float32)
    order = np.argsort(x[m])
    out = np.interp(x_new, x[m][order], y[m][order], left=np.nan, right=np.nan)
    if np.isfinite(fill):
        out[~np.isfinite(out)] = fill
    return out.astype(np.float32)


def fill_nan_1d(y: np.ndarray) -> np.ndarray:
    x = np.arange(len(y), dtype=float)
    out = finite_interp(x, x, np.asarray(y, dtype=float))
    if not np.isfinite(out).any():
        return np.zeros(len(y), dtype=np.float32)
    first = int(np.flatnonzero(np.isfinite(out))[0])
    last = int(np.flatnonzero(np.isfinite(out))[-1])
    out[:first] = out[first]
    out[last + 1 :] = out[last]
    return out.astype(np.float32)


def build_real_matching_image(
    h_gr: np.ndarray,
    t_gr: np.ndarray,
    target_idx: np.ndarray,
    visible_mask: np.ndarray,
    md_coord: np.ndarray,
    z_coord: np.ndarray,
) -> np.ndarray:
    h_feat = signal_features(h_gr)
    t_feat = signal_features(t_gr)
    h = len(h_gr)
    w = len(t_gr)
    hh = {k: v[:, None] for k, v in h_feat.items()}
    tt = {k: v[None, :] for k, v in t_feat.items()}

    channels: list[np.ndarray] = []
    for k in ["z", "d1", "d2", "low", "high"]:
        diff = hh[k] - tt[k]
        channels.append(np.exp(-0.5 * diff * diff).astype(np.float32))
        channels.append(np.abs(diff).astype(np.float32))
    channels.append((hh["z"] * tt["z"]).astype(np.float32))
    channels.append((hh["d1"] * tt["d1"]).astype(np.float32))

    md_coord = np.asarray(md_coord, dtype=np.float32)[:, None]
    z_coord = np.asarray(z_coord, dtype=np.float32)[:, None]
    tvt_coord = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    channels.append(np.broadcast_to(md_coord, (h, w)).astype(np.float32))
    channels.append(np.broadcast_to(tvt_coord, (h, w)).astype(np.float32))
    channels.append(np.broadcast_to(z_coord, (h, w)).astype(np.float32))

    j = np.arange(w, dtype=np.float32)[None, :]
    anchor = np.exp(-0.5 * ((j - target_idx[:, None]) / 1.5) ** 2).astype(np.float32)
    visible = np.asarray(visible_mask, dtype=np.float32)
    anchor *= visible[:, None]
    channels.append(anchor)
    channels.append(np.broadcast_to(visible[:, None], (h, w)).astype(np.float32))
    return np.stack(channels, axis=0).astype(np.float32)


class RealNPZAlignmentDataset(Dataset):
    def __init__(
        self,
        npz_paths: list[Path],
        n_md: int,
        n_tvt: int,
        tvt_margin: float,
        min_visible: int,
        min_eval: int,
        return_meta: bool = False,
        random_patch: bool = False,
        patches_per_well: int = 1,
        patch_min_rows: int = 768,
        patch_max_rows: int = 4096,
        patch_boundary_prob: float = 0.45,
        patch_hidden_prob: float = 0.35,
        tvt_jitter_ft: float = 0.0,
        tvt_extra_margin_ft: float = 0.0,
        augment_gr: bool = False,
        gr_noise_std: float = 0.03,
        gr_drift_std: float = 0.10,
        gr_gap_prob: float = 0.0,
    ):
        self.npz_paths = [Path(p) for p in npz_paths]
        self.n_md = int(n_md)
        self.n_tvt = int(n_tvt)
        self.tvt_margin = float(tvt_margin)
        self.min_visible = int(min_visible)
        self.min_eval = int(min_eval)
        self.return_meta = bool(return_meta)
        self.random_patch = bool(random_patch)
        self.patches_per_well = max(1, int(patches_per_well))
        self.patch_min_rows = int(patch_min_rows)
        self.patch_max_rows = int(patch_max_rows)
        self.patch_boundary_prob = float(patch_boundary_prob)
        self.patch_hidden_prob = float(patch_hidden_prob)
        self.tvt_jitter_ft = float(tvt_jitter_ft)
        self.tvt_extra_margin_ft = float(tvt_extra_margin_ft)
        self.augment_gr = bool(augment_gr)
        self.gr_noise_std = float(gr_noise_std)
        self.gr_drift_std = float(gr_drift_std)
        self.gr_gap_prob = float(gr_gap_prob)
        self.rows = self._filter_paths()

    def _filter_paths(self) -> list[Path]:
        out: list[Path] = []
        for p in self.npz_paths:
            try:
                with np.load(p, allow_pickle=False) as z:
                    tvt = z["h_TVT"].astype(float)
                    tvt_in = z["h_TVT_input"].astype(float)
                    visible = np.isfinite(tvt_in)
                    eval_mask = (~visible) & np.isfinite(tvt)
                    if int(visible.sum()) >= self.min_visible and int(eval_mask.sum()) >= self.min_eval:
                        out.append(p)
            except Exception:
                continue
        return out

    def __len__(self) -> int:
        return len(self.rows) * (self.patches_per_well if self.random_patch else 1)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        p = self.rows[idx % len(self.rows)]
        with np.load(p, allow_pickle=False) as z:
            h_md = z["h_MD"].astype(float)
            h_z = z["h_Z"].astype(float)
            h_gr = z["h_GR"].astype(float)
            h_tvt = z["h_TVT"].astype(float)
            h_tvt_in = z["h_TVT_input"].astype(float)
            t_tvt = z["t_TVT"].astype(float)
            t_gr = z["t_GR"].astype(float)

        rng = np.random.default_rng() if self.random_patch else None
        row_x = self._sample_row_positions(h_tvt_in, h_tvt, rng)
        src_x = np.arange(len(h_md), dtype=float)
        h_md_s = finite_interp(row_x, src_x, h_md)
        h_z_s = finite_interp(row_x, src_x, h_z)
        h_gr_s = fill_nan_1d(finite_interp(row_x, src_x, h_gr))
        if self.random_patch and self.augment_gr and rng is not None:
            h_gr_s = self._augment_gr(h_gr_s, rng)
        h_gr_s = robust_z(h_gr_s)
        h_tvt_s = finite_interp(row_x, src_x, h_tvt)
        h_tvt_in_s = finite_interp(row_x, src_x, h_tvt_in)

        visible_mask = np.isfinite(h_tvt_in_s).astype(np.float32)
        visible_vals = h_tvt_in_s[np.isfinite(h_tvt_in_s)]
        if len(visible_vals) < 2:
            whole_visible = h_tvt_in[np.isfinite(h_tvt_in)]
            visible_vals = whole_visible if len(whole_visible) >= 2 else h_tvt_s[np.isfinite(h_tvt_s)]
        margin = self.tvt_margin
        jitter = 0.0
        if self.random_patch and rng is not None:
            margin = self.tvt_margin + rng.uniform(0.0, max(0.0, self.tvt_extra_margin_ft))
            jitter = rng.uniform(-self.tvt_jitter_ft, self.tvt_jitter_ft)
        tvt_min = float(np.nanmin(visible_vals) - margin + jitter)
        tvt_max = float(np.nanmax(visible_vals) + margin + jitter)
        if not np.isfinite(tvt_min) or not np.isfinite(tvt_max) or tvt_max <= tvt_min + 1.0:
            tvt_min, tvt_max = float(np.nanmin(t_tvt)), float(np.nanmax(t_tvt))

        tvt_grid = np.linspace(tvt_min, tvt_max, self.n_tvt, dtype=np.float32)
        t_gr_s = robust_z(fill_nan_1d(finite_interp(tvt_grid, t_tvt, t_gr)))
        target_float = (h_tvt_s - tvt_min) / max(tvt_max - tvt_min, 1e-6) * float(self.n_tvt - 1)
        loss_mask = (np.isfinite(target_float) & (target_float >= 0.0) & (target_float <= self.n_tvt - 1)).astype(np.float32)
        target_safe = np.where(np.isfinite(target_float), target_float, 0.0)
        target_idx = np.clip(np.rint(target_safe), 0, self.n_tvt - 1).astype(np.int64)

        md_coord = robust_z(h_md_s)
        z_coord = robust_z(h_z_s)
        image_visible_mask = visible_mask * loss_mask
        x = build_real_matching_image(h_gr_s, t_gr_s, target_idx.astype(np.float32), image_visible_mask, md_coord, z_coord)
        path = target_idx.astype(np.float32)
        out = {
            "x": torch.from_numpy(x),
            "target": torch.from_numpy(target_idx).long(),
            "visible_mask": torch.from_numpy(image_visible_mask.astype(np.float32)),
            "loss_mask": torch.from_numpy(loss_mask.astype(np.float32)),
            "h_gr": torch.from_numpy(h_gr_s.astype(np.float32)),
            "t_gr": torch.from_numpy(t_gr_s.astype(np.float32)),
            "path": torch.from_numpy(path),
        }
        if self.return_meta:
            out.update(
                {
                    "tvt_grid": torch.from_numpy(tvt_grid.astype(np.float32)),
                    "target_tvt_ft": torch.from_numpy(h_tvt_s.astype(np.float32)),
                    "md": torch.from_numpy(h_md_s.astype(np.float32)),
                    "well_id": p.stem,
                }
            )
        return out

    def _sample_row_positions(self, h_tvt_in: np.ndarray, h_tvt: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
        n = len(h_tvt)
        if not self.random_patch or rng is None or n <= self.patch_min_rows:
            return np.linspace(0, n - 1, self.n_md, dtype=np.float32)
        window = int(rng.integers(max(64, self.patch_min_rows), max(self.patch_min_rows + 1, min(n, self.patch_max_rows)) + 1))
        window = min(window, n)
        visible = np.isfinite(h_tvt_in)
        missing = ~visible
        miss_idx = np.flatnonzero(missing)
        eval_start = int(miss_idx[0]) if len(miss_idx) else max(0, n - window)
        u = float(rng.random())
        if u < self.patch_boundary_prob:
            center = eval_start + int(rng.normal(0, 0.25 * window))
            start = center - window // 2
        elif u < self.patch_boundary_prob + self.patch_hidden_prob and eval_start < n - 8:
            lo = min(max(0, eval_start), max(0, n - window))
            hi = max(lo, n - window)
            start = int(rng.integers(lo, hi + 1)) if hi > lo else lo
        else:
            start = int(rng.integers(0, max(1, n - window + 1)))
        start = max(0, min(start, n - window))
        end = start + window - 1
        return np.linspace(start, end, self.n_md, dtype=np.float32)

    def _augment_gr(self, gr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        y = np.asarray(gr, dtype=np.float32).copy()
        if len(y) == 0:
            return y
        y = y * rng.uniform(0.85, 1.15) + rng.uniform(-0.20, 0.20)
        if self.gr_drift_std > 0:
            drift = rng.normal(0, self.gr_drift_std, len(y)).astype(np.float32)
            # Smooth with a large cheap moving average; exact sigma is not important here.
            win = int(rng.integers(31, 121))
            kernel = np.ones(win, dtype=np.float32) / float(win)
            drift = np.convolve(np.pad(drift, (win // 2, win // 2), mode="edge"), kernel, mode="valid")[: len(y)]
            y += drift
        if self.gr_noise_std > 0:
            y += rng.normal(0, self.gr_noise_std, len(y)).astype(np.float32)
        if self.gr_gap_prob > 0 and rng.random() < self.gr_gap_prob:
            for _ in range(int(rng.integers(1, 4))):
                width = int(rng.integers(max(8, len(y) // 80), max(12, len(y) // 20)))
                start = int(rng.integers(0, max(1, len(y) - width)))
                y[start : start + width] = np.nan
            y = fill_nan_1d(y)
        return y.astype(np.float32)


def load_index(npz_root: Path, split: str) -> list[Path]:
    index_path = npz_root / f"{split}_index.json"
    rows = json.loads(index_path.read_text(encoding="utf-8"))
    return [Path(r["path"]) for r in rows if r.get("has_train_target", True)]


def split_fold(paths: list[Path], fold: int, n_folds: int) -> tuple[list[Path], list[Path]]:
    paths = sorted(paths, key=lambda p: p.stem)
    val = [p for i, p in enumerate(paths) if i % n_folds == fold]
    train = [p for i, p in enumerate(paths) if i % n_folds != fold]
    return train, val


def batch_to_device_numeric(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


def instantiate_model(args: argparse.Namespace, in_ch: int, device: torch.device) -> torch.nn.Module:
    if args.model_kind == "seq_logit":
        model = SequentialLogitRefinedAligner(
            in_ch=in_ch,
            n_tvt=args.n_tvt,
            base=args.base,
            dropout=args.dropout,
            hidden=args.refine_hidden,
            layers=args.refine_layers,
            residual_scale=args.refine_residual_scale,
        )
    elif args.model_kind == "slope_bigru":
        model = SlopeBiGRUCurveAligner(
            in_ch=in_ch,
            n_tvt=args.n_tvt,
            base=args.base,
            dropout=args.dropout,
            hidden=args.curve_hidden,
            layers=args.curve_layers,
            max_slope=args.slope_max_bins,
            logit_sigma=args.curve_logit_sigma,
            evidence_weight=args.curve_evidence_weight,
        )
    elif args.model_kind == "spline_head":
        model = BSplineCurveAligner(
            in_ch=in_ch,
            n_md=args.n_md,
            n_tvt=args.n_tvt,
            n_ctrl=args.spline_control_points,
            base=args.base,
            dropout=args.dropout,
            hidden=args.curve_hidden,
            layers=args.curve_layers,
            logit_sigma=args.curve_logit_sigma,
            evidence_weight=args.curve_evidence_weight,
        )
    elif args.model_kind == "spline_residual":
        model = ResidualSplineCurveAligner(
            in_ch=in_ch,
            n_md=args.n_md,
            n_tvt=args.n_tvt,
            n_ctrl=args.spline_control_points,
            base=args.base,
            dropout=args.dropout,
            hidden=args.curve_hidden,
            layers=args.curve_layers,
            logit_sigma=args.curve_logit_sigma,
            evidence_weight=args.curve_evidence_weight,
            residual_max_bins=args.spline_residual_max_bins,
        )
    else:
        model = AnisotropicUNetAligner(in_ch=in_ch, base=args.base, dropout=args.dropout)
    return model.to(device)


@torch.no_grad()
def evaluate_real_ft(model, loader, device, temperature: float = 0.5) -> dict[str, float]:
    model.eval()
    se = {"argmax": 0.0, "expect": 0.0, "sharp": 0.0}
    ae = {"argmax": 0.0, "expect": 0.0, "sharp": 0.0}
    n = 0
    in_band = 0
    total_eval = 0
    for batch in loader:
        batch = batch_to_device_numeric(batch, device)
        logits = model(batch["x"])
        probs = torch.softmax(logits, dim=-1)
        sharp_probs = torch.softmax(logits / max(float(temperature), 1e-3), dim=-1)
        pred_idx = torch.argmax(logits, dim=-1)
        tvt_grid = batch["tvt_grid"].float()
        target_ft = batch["target_tvt_ft"].float()
        visible = batch["visible_mask"].float() > 0.5
        valid = batch.get("loss_mask", torch.isfinite(target_ft).float()).float() > 0.5
        hidden = (~visible) & valid & torch.isfinite(target_ft)
        if int(hidden.sum().detach().cpu()) == 0:
            continue
        idx = pred_idx.clamp(0, tvt_grid.shape[-1] - 1)
        argmax_ft = torch.gather(tvt_grid, 1, idx)
        expect_ft = (probs * tvt_grid[:, None, :]).sum(dim=-1)
        sharp_ft = (sharp_probs * tvt_grid[:, None, :]).sum(dim=-1)
        for name, pred in [("argmax", argmax_ft), ("expect", expect_ft), ("sharp", sharp_ft)]:
            err = pred[hidden] - target_ft[hidden]
            se[name] += float(torch.sum(err * err).detach().cpu())
            ae[name] += float(torch.sum(torch.abs(err)).detach().cpu())
        n += int(hidden.sum().detach().cpu())
        band = (target_ft >= tvt_grid[:, :1]) & (target_ft <= tvt_grid[:, -1:])
        in_band += int((hidden & band).sum().detach().cpu())
        total_eval += int(hidden.sum().detach().cpu())
    out = {
        "eval_rows": int(n),
        "eval_in_band_frac": float(in_band / max(total_eval, 1)),
    }
    for name in ["argmax", "expect", "sharp"]:
        out[f"{name}_rmse_ft_hidden"] = float(np.sqrt(se[name] / max(n, 1)))
        out[f"{name}_mae_ft_hidden"] = float(ae[name] / max(n, 1))
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--n-md", type=int, default=768)
    ap.add_argument("--n-tvt", type=int, default=512)
    ap.add_argument("--tvt-margin", type=float, default=128.0)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument(
        "--model-kind",
        choices=["unet", "seq_logit", "slope_bigru", "spline_head", "spline_residual"],
        default="unet",
    )
    ap.add_argument("--base", type=int, default=18)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--refine-hidden", type=int, default=96)
    ap.add_argument("--refine-layers", type=int, default=1)
    ap.add_argument("--refine-residual-scale", type=float, default=0.5)
    ap.add_argument("--curve-hidden", type=int, default=128)
    ap.add_argument("--curve-layers", type=int, default=2)
    ap.add_argument("--curve-logit-sigma", type=float, default=2.0)
    ap.add_argument("--curve-evidence-weight", type=float, default=0.25)
    ap.add_argument("--slope-max-bins", type=float, default=2.0)
    ap.add_argument("--spline-control-points", type=int, default=32)
    ap.add_argument("--spline-residual-max-bins", type=float, default=6.0)
    ap.add_argument(
        "--score-metric",
        choices=["sharp_rmse_ft_hidden", "expect_rmse_ft_hidden", "argmax_rmse_ft_hidden"],
        default="sharp_rmse_ft_hidden",
    )
    ap.add_argument("--eval-temperature", type=float, default=0.5)
    ap.add_argument("--early-patience", type=int, default=0)
    ap.add_argument("--early-min-epochs", type=int, default=0)
    ap.add_argument("--early-min-delta", type=float, default=1e-4)
    ap.add_argument("--smooth-weight", type=float, default=0.01)
    ap.add_argument("--entropy-weight", type=float, default=0.002)
    ap.add_argument("--visible-loss-weight", type=float, default=0.15)
    ap.add_argument("--hidden-loss-weight", type=float, default=1.0)
    ap.add_argument("--anchor-dropout", type=float, default=0.35)
    ap.add_argument("--path-weight", type=float, default=0.0)
    ap.add_argument("--slope-weight", type=float, default=0.0)
    ap.add_argument("--path-beta", type=float, default=2.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--train-sampling", choices=["full", "patch"], default="full")
    ap.add_argument("--patches-per-well", type=int, default=1)
    ap.add_argument("--patch-min-rows", type=int, default=768)
    ap.add_argument("--patch-max-rows", type=int, default=4096)
    ap.add_argument("--patch-boundary-prob", type=float, default=0.45)
    ap.add_argument("--patch-hidden-prob", type=float, default=0.35)
    ap.add_argument("--tvt-jitter-ft", type=float, default=0.0)
    ap.add_argument("--tvt-extra-margin-ft", type=float, default=0.0)
    ap.add_argument("--augment-gr", action="store_true")
    ap.add_argument("--gr-noise-std", type=float, default=0.03)
    ap.add_argument("--gr-drift-std", type=float, default=0.10)
    ap.add_argument("--gr-gap-prob", type=float, default=0.0)
    ap.add_argument("--activation-every", type=int, default=4)
    ap.add_argument("--debug-cases", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device)
    if args.device == "auto" and not torch.cuda.is_available():
        device = torch.device("cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    paths = load_index(args.npz_root, "train")
    train_paths, val_paths = split_fold(paths, args.fold, args.n_folds)
    if args.max_train > 0:
        train_paths = train_paths[: args.max_train]
    if args.max_val > 0:
        val_paths = val_paths[: args.max_val]

    train_ds = RealNPZAlignmentDataset(
        train_paths,
        args.n_md,
        args.n_tvt,
        args.tvt_margin,
        64,
        64,
        random_patch=args.train_sampling == "patch",
        patches_per_well=args.patches_per_well,
        patch_min_rows=args.patch_min_rows,
        patch_max_rows=args.patch_max_rows,
        patch_boundary_prob=args.patch_boundary_prob,
        patch_hidden_prob=args.patch_hidden_prob,
        tvt_jitter_ft=args.tvt_jitter_ft,
        tvt_extra_margin_ft=args.tvt_extra_margin_ft,
        augment_gr=args.augment_gr,
        gr_noise_std=args.gr_noise_std,
        gr_drift_std=args.gr_drift_std,
        gr_gap_prob=args.gr_gap_prob,
    )
    val_ds = RealNPZAlignmentDataset(val_paths, args.n_md, args.n_tvt, args.tvt_margin, 64, 64)
    val_ft_ds = RealNPZAlignmentDataset(val_paths, args.n_md, args.n_tvt, args.tvt_margin, 64, 64, return_meta=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    val_ft_loader = DataLoader(
        val_ft_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )

    in_ch = int(train_ds[0]["x"].shape[0])
    model = instantiate_model(args, in_ch=in_ch, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    summary = {
        "device": str(device),
        "npz_root": str(args.npz_root),
        "fold": args.fold,
        "n_folds": args.n_folds,
        "train_wells": len(train_ds.rows),
        "val_wells": len(val_ds.rows),
        "train_cases": len(train_ds),
        "val_cases": len(val_ds),
        "n_md": args.n_md,
        "n_tvt": args.n_tvt,
        "tvt_margin": args.tvt_margin,
        "model_kind": args.model_kind,
        "base": args.base,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "refine_hidden": args.refine_hidden,
        "refine_layers": args.refine_layers,
        "refine_residual_scale": args.refine_residual_scale,
        "curve_hidden": args.curve_hidden,
        "curve_layers": args.curve_layers,
        "curve_logit_sigma": args.curve_logit_sigma,
        "curve_evidence_weight": args.curve_evidence_weight,
        "slope_max_bins": args.slope_max_bins,
        "spline_control_points": args.spline_control_points,
        "spline_residual_max_bins": args.spline_residual_max_bins,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "smooth_weight": args.smooth_weight,
        "entropy_weight": args.entropy_weight,
        "visible_loss_weight": args.visible_loss_weight,
        "hidden_loss_weight": args.hidden_loss_weight,
        "anchor_dropout": args.anchor_dropout,
        "path_weight": args.path_weight,
        "slope_weight": args.slope_weight,
        "path_beta": args.path_beta,
        "grad_clip": args.grad_clip,
        "train_sampling": args.train_sampling,
        "patches_per_well": args.patches_per_well,
        "patch_min_rows": args.patch_min_rows,
        "patch_max_rows": args.patch_max_rows,
        "patch_boundary_prob": args.patch_boundary_prob,
        "patch_hidden_prob": args.patch_hidden_prob,
        "tvt_jitter_ft": args.tvt_jitter_ft,
        "tvt_extra_margin_ft": args.tvt_extra_margin_ft,
        "augment_gr": args.augment_gr,
        "gr_noise_std": args.gr_noise_std,
        "gr_drift_std": args.gr_drift_std,
        "gr_gap_prob": args.gr_gap_prob,
        "score_metric": args.score_metric,
        "eval_temperature": args.eval_temperature,
        "early_patience": args.early_patience,
        "early_min_epochs": args.early_min_epochs,
        "early_min_delta": args.early_min_delta,
        "activation_every": args.activation_every,
        "parameters": int(sum(p.numel() for p in model.parameters())),
    }
    (args.out_dir / "config.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    progress_path = args.out_dir / "training_progress.jsonl"
    if progress_path.exists():
        progress_path.unlink()

    best = float("inf")
    best_state = None
    bad_epochs = 0
    stopped_epoch = 0
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_stats = train_one_epoch(
            model,
            train_loader,
            opt,
            device,
            smooth_weight=args.smooth_weight,
            entropy_weight=args.entropy_weight,
            visible_weight=args.visible_loss_weight,
            hidden_weight=args.hidden_loss_weight,
            anchor_dropout=args.anchor_dropout,
            path_weight=args.path_weight,
            slope_weight=args.slope_weight,
            path_beta=args.path_beta,
            grad_clip=args.grad_clip,
            return_stats=True,
        )
        metrics = evaluate(model, val_loader, device)
        ft_metrics = evaluate_real_ft(model, val_ft_loader, device, temperature=args.eval_temperature)
        metrics.update(ft_metrics)
        if args.score_metric not in metrics:
            raise KeyError(f"score metric {args.score_metric!r} not found")
        score = float(metrics[args.score_metric])
        improved = score < best - float(args.early_min_delta)
        if improved:
            best = score
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(best_state, args.out_dir / "best_model.pt")
            bad_epochs = 0
        else:
            bad_epochs += 1
        rec = {
            "epoch": epoch,
            **train_stats,
            **metrics,
            "score": score,
            "score_metric": args.score_metric,
            "best_score": best,
            "bad_epochs": int(bad_epochs),
            "improved": bool(improved),
            "sec": time.perf_counter() - t0,
        }
        append_jsonl(progress_path, rec)
        print(json.dumps(rec), flush=True)
        if args.activation_every > 0 and (epoch == 1 or improved or epoch % args.activation_every == 0):
            export_debug_figures(
                model,
                val_ds,
                args.out_dir / "debug_activations" / f"epoch_{epoch:03d}",
                device,
                n_cases=args.debug_cases,
            )
        if args.early_patience > 0 and epoch >= args.early_min_epochs and bad_epochs >= args.early_patience:
            stopped_epoch = epoch
            print(
                f"[real-align] early stop epoch={epoch} best={best:.5f} "
                f"bad_epochs={bad_epochs}/{args.early_patience}",
                flush=True,
            )
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    final_metrics = evaluate(model, val_loader, device)
    final_metrics.update(evaluate_real_ft(model, val_ft_loader, device, temperature=args.eval_temperature))
    final = {
        **summary,
        **{f"final_{k}": v for k, v in final_metrics.items()},
        "best_score": best,
        "stopped_epoch": int(stopped_epoch),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    export_debug_figures(model, val_ds, args.out_dir / "debug_activations" / "best", device, n_cases=args.debug_cases)
    print(json.dumps(final, indent=2), flush=True)


if __name__ == "__main__":
    main()
