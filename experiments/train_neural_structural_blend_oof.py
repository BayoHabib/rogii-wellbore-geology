#!/usr/bin/env python3
"""Neural structural drift gate for hidden TVT prediction.

This experiment tests a narrower hypothesis than the previous matchers:

    S(MD) = TVT(MD) + Z(MD)

is the structural coordinate to learn.  The network does not directly invent a
full trajectory.  It learns a gate between two interpretable experts:

    hold_tvt = last visible TVT_input
    dip_tvt  = extrapolated A=TVT+Z tail rate, converted back to TVT

The prediction is:

    gate = sigmoid(MLP(features))
    TVT_hat = hold_tvt + gate * (dip_tvt - hold_tvt)
    S_hat = TVT_hat + Z

The point of the script is diagnostic: if the gate can be learned out-of-fold,
the missing representation is a structural regime/gating problem; if it cannot,
the available structural features are still insufficient.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from run_structural_kriging_oof import DATA_DEFAULT, anchored_tail_dip_rate, finite_tail_indices, rmse


FORMATION_COLS = ("ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA")


def torch_array(a: np.ndarray, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Create a tensor from numpy with a slow fallback for broken local builds."""
    arr = np.asarray(a)
    try:
        return torch.from_numpy(arr).to(dtype=dtype)
    except RuntimeError:
        return torch.tensor(arr.tolist(), dtype=dtype)


def tensor_numpy(t: torch.Tensor) -> np.ndarray:
    try:
        return t.detach().cpu().numpy()
    except RuntimeError:
        return np.asarray(t.detach().cpu().tolist())


@dataclass
class NeuralBlendConfig:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/neural_structural_blend_oof"
    n_folds: int = 5
    folds: str = "all"
    stride: int = 4
    max_wells: int = 0
    max_visible: int = 256
    tail_ft: float = 800.0
    fixed_blend_ft: float = 1200.0
    fixed_blend_power: float = 1.0
    epochs: int = 80
    batch_size: int = 8192
    hidden: int = 128
    depth: int = 3
    dropout: float = 0.05
    lr: float = 1e-3
    weight_decay: float = 1e-4
    tvt_scale: float = 100.0
    gate_aux_weight: float = 0.20
    entropy_weight: float = 0.0
    dist_weight_power: float = 0.25
    clip_grad: float = 5.0
    seed: int = 13
    plot_examples: int = 12
    device: str = "auto"


def parse_folds(text: str, n_folds: int) -> list[int]:
    if str(text).strip().lower() == "all":
        return list(range(n_folds))
    return [int(x) for x in str(text).split(",") if x.strip()]


def load_well_ids(data_dir: Path, max_wells: int, seed: int) -> list[str]:
    ids = sorted(p.name.replace("__horizontal_well.csv", "") for p in data_dir.glob("*__horizontal_well.csv"))
    if max_wells and len(ids) > max_wells:
        rng = random.Random(seed)
        rng.shuffle(ids)
        ids = sorted(ids[:max_wells])
    return ids


def smooth_derivative(y: np.ndarray, x: np.ndarray, window: int = 9) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    dy = np.gradient(y)
    dx = np.maximum(np.abs(np.gradient(x)), 1e-6)
    out = dy / dx
    if len(out) >= window:
        kernel = np.ones(window, dtype=float) / float(window)
        out = np.convolve(out, kernel, mode="same")
    return out


def assign_well_regime(tvt_true: np.ndarray, hold: np.ndarray) -> str:
    err = np.asarray(tvt_true, dtype=float) - np.asarray(hold, dtype=float)
    if len(err) < 8:
        return "short"
    abs_rmse = rmse(err)
    if abs_rmse <= 12.0:
        return "anchor_safe"
    centered = err - np.nanmedian(err)
    sign_changes = int(np.sum(np.diff(np.signbit(centered[np.isfinite(centered)])) != 0))
    amp = float(np.nanpercentile(err, 95) - np.nanpercentile(err, 5))
    if sign_changes >= 3 and amp >= 35.0:
        return "strong_oscillation"
    end = float(np.nanmedian(err[-max(5, len(err) // 5) :]))
    start = float(np.nanmedian(err[: max(5, len(err) // 5)]))
    if end - start >= 20.0:
        return "drift_up"
    if end - start <= -20.0:
        return "drift_down"
    return "mixed"


def formation_features(h: pd.DataFrame, eval_idx: np.ndarray, z: np.ndarray, anchor_idx: int) -> list[np.ndarray]:
    feats: list[np.ndarray] = []
    for col in FORMATION_COLS:
        if col not in h.columns:
            continue
        vals = h[col].to_numpy(float)
        rel_to_z = (vals[eval_idx] - z[eval_idx]) / 1000.0
        rel_to_anchor = (vals[eval_idx] - vals[anchor_idx]) / 1000.0
        feats.extend([rel_to_z, rel_to_anchor])
    return feats


def build_case(path: Path, cfg: NeuralBlendConfig) -> dict | None:
    h = pd.read_csv(path).sort_values("MD").reset_index(drop=True)
    required = {"MD", "X", "Y", "Z", "TVT", "TVT_input"}
    if not required.issubset(h.columns):
        return None
    md = h["MD"].to_numpy(float)
    x = h["X"].to_numpy(float)
    y = h["Y"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    visible = np.isfinite(tvt_input)
    eval_mask = (~visible) & np.isfinite(tvt)
    if visible.sum() < 20 or eval_mask.sum() < 50:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    eval_idx = np.flatnonzero(eval_mask & (np.arange(len(md)) > anchor_idx))[:: max(1, int(cfg.stride))]
    if len(eval_idx) < 20:
        return None
    obs_idx = finite_tail_indices(md, visible, anchor_idx, cfg.tail_ft, cfg.max_visible)
    if len(obs_idx) < 8:
        return None

    well = path.name.replace("__horizontal_well.csv", "")
    anchor_md = float(md[anchor_idx])
    anchor_x = float(x[anchor_idx])
    anchor_y = float(y[anchor_idx])
    anchor_z = float(z[anchor_idx])
    anchor_tvt = float(tvt_input[anchor_idx])
    anchor_a = anchor_tvt + anchor_z
    dt = md[eval_idx] - anchor_md

    rate_a = anchored_tail_dip_rate(md, z, tvt_input, obs_idx, anchor_md)
    rate_tvt = float(np.polyfit(md[obs_idx] - anchor_md, tvt_input[obs_idx], 1)[0]) if len(obs_idx) >= 2 else 0.0
    hold = np.full(len(eval_idx), anchor_tvt, dtype=float)
    dip = anchor_a + rate_a * dt - z[eval_idx]
    fixed_gate = np.exp(-np.power(np.maximum(dt, 0.0) / max(float(cfg.fixed_blend_ft), 1e-6), cfg.fixed_blend_power))
    fixed_blend = hold + fixed_gate * (dip - hold)

    denom = dip - hold
    gate_oracle = np.zeros_like(denom, dtype=float)
    valid_denom = np.abs(denom) > 1e-3
    gate_oracle[valid_denom] = (tvt[eval_idx][valid_denom] - hold[valid_denom]) / denom[valid_denom]
    gate_oracle = np.clip(gate_oracle, 0.0, 1.0)

    dz_dmd = smooth_derivative(z, md)
    d2z = smooth_derivative(dz_dmd, md)
    dx = x[eval_idx] - anchor_x
    dy = y[eval_idx] - anchor_y
    lateral = np.sqrt(dx * dx + dy * dy)
    obs_tvt = tvt_input[obs_idx]
    obs_a = obs_tvt + z[obs_idx]
    obs_rate_resid = obs_a - (anchor_a + rate_a * (md[obs_idx] - anchor_md))
    tail_resid_std = float(np.nanstd(obs_rate_resid)) if len(obs_rate_resid) else 0.0
    tail_tvt_span = float(np.nanpercentile(obs_tvt, 95) - np.nanpercentile(obs_tvt, 5))

    feats = [
        dt / 1000.0,
        np.log1p(np.maximum(dt, 0.0)) / 8.0,
        (z[eval_idx] - anchor_z) / 1000.0,
        lateral / 3000.0,
        dz_dmd[eval_idx],
        d2z[eval_idx] * 100.0,
        np.full(len(eval_idx), rate_a * 1000.0),
        np.full(len(eval_idx), rate_tvt * 1000.0),
        np.full(len(eval_idx), tail_resid_std / 50.0),
        np.full(len(eval_idx), tail_tvt_span / 100.0),
        (dip - hold) / 100.0,
        np.abs(dip - hold) / 100.0,
        fixed_gate,
        np.full(len(eval_idx), anchor_tvt / 10000.0),
        np.full(len(eval_idx), anchor_z / 10000.0),
    ]
    feats.extend(formation_features(h, eval_idx, z, anchor_idx))
    feat = np.column_stack(feats).astype(np.float32)
    finite = np.all(np.isfinite(feat), axis=1) & np.isfinite(tvt[eval_idx]) & np.isfinite(hold) & np.isfinite(dip)
    if finite.sum() < 20:
        return None
    eval_idx = eval_idx[finite]
    feat = feat[finite]
    hold = hold[finite]
    dip = dip[finite]
    fixed_blend = fixed_blend[finite]
    fixed_gate = fixed_gate[finite]
    gate_oracle = gate_oracle[finite]
    dt = dt[finite]

    true = tvt[eval_idx]
    true_s = true + z[eval_idx]
    hold_s = hold + z[eval_idx]
    dip_s = dip + z[eval_idx]
    fixed_s = fixed_blend + z[eval_idx]
    regime = assign_well_regime(true, hold)
    return {
        "well": well,
        "regime": regime,
        "feature": feat.astype(np.float32),
        "true": true.astype(np.float32),
        "true_s": true_s.astype(np.float32),
        "hold": hold.astype(np.float32),
        "hold_s": hold_s.astype(np.float32),
        "dip": dip.astype(np.float32),
        "dip_s": dip_s.astype(np.float32),
        "fixed": fixed_blend.astype(np.float32),
        "fixed_s": fixed_s.astype(np.float32),
        "fixed_gate": fixed_gate.astype(np.float32),
        "gate_oracle": gate_oracle.astype(np.float32),
        "md": md[eval_idx].astype(np.float32),
        "z": z[eval_idx].astype(np.float32),
        "dist": dt.astype(np.float32),
    }


class GateMLP(nn.Module):
    def __init__(self, n_features: int, hidden: int, depth: int, dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        d = n_features
        for _ in range(max(1, int(depth))):
            layers += [nn.Linear(d, hidden), nn.SiLU(), nn.LayerNorm(hidden), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def stack_cases(cases: list[dict], idxs: list[int]) -> dict[str, np.ndarray]:
    keys = ["feature", "true", "hold", "dip", "fixed", "gate_oracle", "dist"]
    return {k: np.concatenate([cases[i][k] for i in idxs], axis=0) for k in keys}


def standardize(train_x: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.nanmean(train_x, axis=0)
    sd = np.nanstd(train_x, axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return ((x - mu) / sd).astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def make_loader(data: dict[str, np.ndarray], x_norm: np.ndarray, cfg: NeuralBlendConfig, train: bool) -> DataLoader:
    y = data["true"].astype(np.float32)
    hold = data["hold"].astype(np.float32)
    dip = data["dip"].astype(np.float32)
    fixed = data["fixed"].astype(np.float32)
    gate = data["gate_oracle"].astype(np.float32)
    dist = np.maximum(data["dist"].astype(np.float32), 0.0)
    weight = np.power(1.0 + dist / 1000.0, float(cfg.dist_weight_power)).astype(np.float32)
    tensors = [
        torch_array(x_norm.astype(np.float32)),
        torch_array(y),
        torch_array(hold),
        torch_array(dip),
        torch_array(fixed),
        torch_array(gate),
        torch_array(weight),
    ]
    return DataLoader(
        TensorDataset(*tensors),
        batch_size=int(cfg.batch_size),
        shuffle=train,
        drop_last=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def train_fold(cases: list[dict], fold: int, cfg: NeuralBlendConfig, device: torch.device, out_dir: Path) -> dict:
    train_idx = [i for i in range(len(cases)) if i % cfg.n_folds != fold]
    val_idx = [i for i in range(len(cases)) if i % cfg.n_folds == fold]
    train = stack_cases(cases, train_idx)
    val = stack_cases(cases, val_idx)
    train_x, mu, sd = standardize(train["feature"], train["feature"])
    val_x = ((val["feature"] - mu) / sd).astype(np.float32)
    train_loader = make_loader(train, train_x, cfg, train=True)
    val_loader = make_loader(val, val_x, cfg, train=False)
    model = GateMLP(train_x.shape[1], cfg.hidden, cfg.depth, cfg.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
    best = {"epoch": -1, "val_rmse": float("inf"), "state": None}
    hist: list[dict[str, float]] = []

    for ep in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        n_seen = 0
        for xb, yb, hb, db, fb, gb, wb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            hb = hb.to(device)
            db = db.to(device)
            gb = gb.to(device)
            wb = wb.to(device)
            logit = model(xb)
            gate = torch.sigmoid(logit)
            pred = hb + gate * (db - hb)
            err = F.smooth_l1_loss(pred / cfg.tvt_scale, yb / cfg.tvt_scale, reduction="none")
            gate_loss = F.binary_cross_entropy_with_logits(logit, gb, reduction="none")
            entropy = -(gate * torch.log(gate.clamp_min(1e-6)) + (1.0 - gate) * torch.log((1.0 - gate).clamp_min(1e-6)))
            loss = (wb * (err + cfg.gate_aux_weight * gate_loss - cfg.entropy_weight * entropy)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.clip_grad > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_grad)
            opt.step()
            total += float(loss.detach().cpu()) * len(yb)
            n_seen += len(yb)
        sched.step()
        metrics = evaluate_model(model, val_loader, cfg, device)
        metrics["epoch"] = ep
        metrics["train_loss"] = total / max(n_seen, 1)
        hist.append(metrics)
        if metrics["rmse_neural"] < best["val_rmse"]:
            best = {
                "epoch": ep,
                "val_rmse": metrics["rmse_neural"],
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            }
        if ep == 1 or ep % 10 == 0 or ep == cfg.epochs:
            print(
                f"[neural_blend] fold={fold} ep={ep:03d} "
                f"loss={metrics['train_loss']:.4f} val={metrics['rmse_neural']:.2f} "
                f"hold={metrics['rmse_hold']:.2f} fixed={metrics['rmse_fixed']:.2f} gate={metrics['gate_mean']:.3f}",
                flush=True,
            )

    model.load_state_dict(best["state"])
    pred = predict_arrays(model, val_loader, device)
    fold_dir = out_dir / f"fold{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hist).to_csv(fold_dir / "history.csv", index=False)
    torch.save({"state_dict": best["state"], "mu": mu, "sd": sd, "cfg": asdict(cfg)}, fold_dir / "best_model.pt")
    return {
        "fold": fold,
        "best_epoch": int(best["epoch"]),
        "best_val_rmse": float(best["val_rmse"]),
        "val_indices": val_idx,
        "pred": pred,
    }


@torch.no_grad()
def predict_arrays(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    outs: dict[str, list[np.ndarray]] = {k: [] for k in ["pred", "gate", "true", "hold", "dip", "fixed", "gate_oracle", "dist"]}
    for xb, yb, hb, db, fb, gb, wb in loader:
        xb = xb.to(device)
        hb_d = hb.to(device)
        db_d = db.to(device)
        gate = torch.sigmoid(model(xb))
        pred = hb_d + gate * (db_d - hb_d)
        outs["pred"].append(tensor_numpy(pred))
        outs["gate"].append(tensor_numpy(gate))
        outs["true"].append(tensor_numpy(yb))
        outs["hold"].append(tensor_numpy(hb))
        outs["dip"].append(tensor_numpy(db))
        outs["fixed"].append(tensor_numpy(fb))
        outs["gate_oracle"].append(tensor_numpy(gb))
        outs["dist"].append(tensor_numpy(wb))
    return {k: np.concatenate(v, axis=0) if v else np.array([], dtype=np.float32) for k, v in outs.items()}


@torch.no_grad()
def evaluate_model(model: nn.Module, loader: DataLoader, cfg: NeuralBlendConfig, device: torch.device) -> dict[str, float]:
    model.eval()
    pred, gate, true, hold, dip, fixed, oracle = [], [], [], [], [], [], []
    for xb, yb, hb, db, fb, gb, wb in loader:
        xb = xb.to(device)
        hb_d = hb.to(device)
        db_d = db.to(device)
        g = torch.sigmoid(model(xb))
        p = hb_d + g * (db_d - hb_d)
        pred.append(tensor_numpy(p))
        gate.append(tensor_numpy(g))
        true.append(tensor_numpy(yb))
        hold.append(tensor_numpy(hb))
        dip.append(tensor_numpy(db))
        fixed.append(tensor_numpy(fb))
        oracle.append(tensor_numpy(gb))
    pred_a = np.concatenate(pred)
    gate_a = np.concatenate(gate)
    true_a = np.concatenate(true)
    hold_a = np.concatenate(hold)
    dip_a = np.concatenate(dip)
    fixed_a = np.concatenate(fixed)
    oracle_a = np.concatenate(oracle)
    return {
        "rmse_neural": rmse(pred_a - true_a),
        "rmse_hold": rmse(hold_a - true_a),
        "rmse_dip": rmse(dip_a - true_a),
        "rmse_fixed": rmse(fixed_a - true_a),
        "gate_mean": float(np.mean(gate_a)),
        "gate_oracle_rmse": rmse(gate_a - oracle_a),
    }


def predict_case(model: nn.Module, case: dict, mu: np.ndarray, sd: np.ndarray, device: torch.device) -> np.ndarray:
    x = ((case["feature"] - mu) / sd).astype(np.float32)
    with torch.no_grad():
        g = tensor_numpy(torch.sigmoid(model(torch_array(x).to(device))))
    return case["hold"] + g * (case["dip"] - case["hold"])


def summarize_predictions(cases: list[dict], fold_results: list[dict], cfg: NeuralBlendConfig, out_dir: Path) -> None:
    rows = []
    all_errs = {k: [] for k in ["hold", "dip", "fixed", "neural"]}
    all_dist = []
    for fr in fold_results:
        fold_dir = out_dir / f"fold{fr['fold']}"
        ckpt = torch.load(fold_dir / "best_model.pt", map_location="cpu", weights_only=False)
        device = torch.device("cpu")
        model = GateMLP(len(ckpt["mu"]), cfg.hidden, cfg.depth, cfg.dropout)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        for i in fr["val_indices"]:
            c = cases[i]
            pred = predict_case(model, c, ckpt["mu"], ckpt["sd"], device)
            errs = {
                "hold": c["hold"] - c["true"],
                "dip": c["dip"] - c["true"],
                "fixed": c["fixed"] - c["true"],
                "neural": pred - c["true"],
            }
            for k, e in errs.items():
                all_errs[k].append(e)
            all_dist.append(c["dist"])
            row = {
                "well": c["well"],
                "fold": fr["fold"],
                "regime": c["regime"],
                "n_eval": len(c["true"]),
                "rmse_hold": rmse(errs["hold"]),
                "rmse_dip": rmse(errs["dip"]),
                "rmse_fixed": rmse(errs["fixed"]),
                "rmse_neural": rmse(errs["neural"]),
                "gate_oracle_mean": float(np.mean(c["gate_oracle"])),
            }
            rows.append(row)
    meta = pd.DataFrame(rows)
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    dist = np.concatenate(all_dist) if all_dist else np.array([])
    flat = {k: np.concatenate(v) if v else np.array([]) for k, v in all_errs.items()}
    names = ["hold", "dip", "fixed", "neural"]
    lines = [f"# Neural Structural Blend OOF - {len(cases)} wells", "", "## Distance bins", "", "```"]
    lines.append(f"{'dist(ft)':14}{'n':>9}" + "".join(f"{n:>10}" for n in names))
    for lo, hi in [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]:
        m = (dist >= lo) & (dist < hi)
        if int(m.sum()) == 0:
            continue
        lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>9}" + "".join(f"{rmse(flat[n][m]):>10.2f}" for n in names))
    if len(dist):
        lines.append(f"{'GLOBAL':14}{len(dist):>9}" + "".join(f"{rmse(flat[n]):>10.2f}" for n in names))
    lines += ["```", ""]
    if not meta.empty:
        lines += [
            "## Per-well",
            "",
            "median: " + "  ".join(f"{n}={meta[f'rmse_{n}'].median():.2f}" for n in names),
            "mean: " + "  ".join(f"{n}={meta[f'rmse_{n}'].mean():.2f}" for n in names),
            f"neural<hold: {int((meta['rmse_neural'] < meta['rmse_hold']).sum())}/{len(meta)}",
            f"neural<fixed: {int((meta['rmse_neural'] < meta['rmse_fixed']).sum())}/{len(meta)}",
            "",
            "## Regimes",
            "",
            meta.groupby("regime")[[f"rmse_{n}" for n in names]].agg(["count", "mean", "median"]).round(3).to_string(),
        ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({**asdict(cfg), "n_wells": len(cases), "global_rmse": {n: rmse(flat[n]) for n in names}}, indent=2),
        encoding="utf-8",
    )
    plot_examples(cases, fold_results, cfg, out_dir)


def plot_examples(cases: list[dict], fold_results: list[dict], cfg: NeuralBlendConfig, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    ckpts = {}
    for fr in fold_results:
        ckpt = torch.load(out_dir / f"fold{fr['fold']}" / "best_model.pt", map_location="cpu", weights_only=False)
        model = GateMLP(len(ckpt["mu"]), cfg.hidden, cfg.depth, cfg.dropout)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        ckpts[fr["fold"]] = (model, ckpt["mu"], ckpt["sd"])
    fold_for_case = {}
    for fr in fold_results:
        for i in fr["val_indices"]:
            fold_for_case[i] = fr["fold"]
    available = sorted(fold_for_case)
    ranked = sorted(available, key=lambda i: rmse(cases[i]["fixed"] - cases[i]["true"]) - rmse(cases[i]["hold"] - cases[i]["true"]))
    picks = ranked[: cfg.plot_examples // 2] + ranked[-cfg.plot_examples // 2 :]
    for i in picks:
        c = cases[i]
        fold = fold_for_case[i]
        model, mu, sd = ckpts[fold]
        pred = predict_case(model, c, mu, sd, torch.device("cpu"))
        x = c["md"]
        fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
        axes[0].plot(x, c["true"], color="black", lw=1.5, label="true TVT")
        axes[0].plot(x, c["hold"], color="#4c78a8", lw=1.0, label="hold")
        axes[0].plot(x, c["dip"], color="#f58518", lw=1.0, label="dip")
        axes[0].plot(x, c["fixed"], color="#54a24b", lw=1.0, label="fixed blend")
        axes[0].plot(x, pred, color="#b279a2", lw=1.2, label="neural")
        axes[0].set_ylabel("TVT")
        axes[0].legend(ncol=5, fontsize=8)
        axes[0].set_title(
            f"{c['well']} | {c['regime']} | hold={rmse(c['hold']-c['true']):.2f} "
            f"fixed={rmse(c['fixed']-c['true']):.2f} neural={rmse(pred-c['true']):.2f}"
        )
        axes[1].plot(x, c["gate_oracle"], color="black", lw=1.0, label="oracle gate")
        x_norm = ((c["feature"] - mu) / sd).astype(np.float32)
        with torch.no_grad():
            gate = tensor_numpy(torch.sigmoid(model(torch_array(x_norm))))
        axes[1].plot(x, gate, color="#b279a2", lw=1.2, label="neural gate")
        axes[1].plot(x, c["fixed_gate"], color="#54a24b", lw=1.0, label="fixed gate")
        axes[1].set_ylabel("gate")
        axes[1].set_xlabel("MD")
        axes[1].legend(ncol=3, fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{c['regime']}_{c['well']}.png", dpi=160)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    for field, val in asdict(NeuralBlendConfig()).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(val, bool):
            ap.add_argument(arg, action="store_true")
        else:
            ap.add_argument(arg, type=type(val), default=val)
    args = ap.parse_args()
    cfg = NeuralBlendConfig(**vars(args))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    wells = load_well_ids(Path(cfg.data_dir), cfg.max_wells, cfg.seed)
    cases = []
    for well in wells:
        c = build_case(Path(cfg.data_dir) / f"{well}__horizontal_well.csv", cfg)
        if c is not None:
            cases.append(c)
    if len(cases) < cfg.n_folds:
        raise RuntimeError(f"not enough usable wells: {len(cases)}")
    print(f"[neural_blend] cases={len(cases)} device={device} features={cases[0]['feature'].shape[1]}", flush=True)
    folds = parse_folds(cfg.folds, cfg.n_folds)
    fold_results = []
    for fold in folds:
        fold_results.append(train_fold(cases, fold, cfg, device, out_dir))
    summarize_predictions(cases, fold_results, cfg, out_dir)
    print(f"[neural_blend] wrote {out_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
