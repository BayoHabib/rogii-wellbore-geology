#!/usr/bin/env python3
"""Evaluate a synthetic GR/typewell curve model on real train wells.

The synthetic models are trained to recover a TVT-bin trajectory from an
MD-by-TVT matching image.  This diagnostic keeps the deployable setup: the image
uses horizontal GR, typewell GR, and visible TVT_input anchors only.  Real train
TVT is used only for scoring the hidden/eval interval.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from run_anisotropic_unet_alignment import AnisotropicUNetAligner, robust_z, signal_features  # noqa: E402
from run_synthetic_gr_typewell_denoising_alignment import (  # noqa: E402
    BSplineCurveAligner,
    ResidualSplineCurveAligner,
    SequentialLogitRefinedAligner,
    SlopeBiGRUCurveAligner,
)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray, fill_edges: bool = True) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full(len(x_new), np.nan, dtype=np.float32)
    order = np.argsort(x[m])
    out = np.interp(x_new, x[m][order], y[m][order], left=np.nan, right=np.nan)
    if fill_edges and np.isfinite(out).any():
        good = np.flatnonzero(np.isfinite(out))
        out[: good[0]] = out[good[0]]
        out[good[-1] + 1 :] = out[good[-1]]
    return out.astype(np.float32)


def fill_nan_1d(y: np.ndarray) -> np.ndarray:
    x = np.arange(len(y), dtype=float)
    out = finite_interp(x, x, y, fill_edges=True)
    if not np.isfinite(out).any():
        return np.zeros(len(y), dtype=np.float32)
    return out.astype(np.float32)


def rmse(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(pred) & np.isfinite(true)
    if int(mask.sum()) == 0:
        return float("nan")
    err = pred[mask] - true[mask]
    return float(np.sqrt(np.mean(err * err)))


def mae(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=float)
    true = np.asarray(true, dtype=float)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(pred) & np.isfinite(true)
    if int(mask.sum()) == 0:
        return float("nan")
    return float(np.mean(np.abs(pred[mask] - true[mask])))


def build_matching_image(
    h_gr: np.ndarray,
    t_gr: np.ndarray,
    visible_idx: np.ndarray,
    visible_mask: np.ndarray,
) -> np.ndarray:
    """Build the same 16-channel synthetic-model image for real wells."""

    h_feat = signal_features(h_gr)
    t_feat = signal_features(t_gr)
    h = len(h_gr)
    w = len(t_gr)
    hh = {k: v[:, None] for k, v in h_feat.items()}
    tt = {k: v[None, :] for k, v in t_feat.items()}
    channels: list[np.ndarray] = []
    for key in ["z", "d1", "d2", "low", "high"]:
        diff = hh[key] - tt[key]
        channels.append(np.exp(-0.5 * diff * diff).astype(np.float32))
        channels.append(np.abs(diff).astype(np.float32))
    channels.append((hh["z"] * tt["z"]).astype(np.float32))
    channels.append((hh["d1"] * tt["d1"]).astype(np.float32))
    md_coord = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    tvt_coord = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    channels.append(np.broadcast_to(md_coord, (h, w)).astype(np.float32))
    channels.append(np.broadcast_to(tvt_coord, (h, w)).astype(np.float32))
    j = np.arange(w, dtype=np.float32)[None, :]
    anchor = np.exp(-0.5 * ((j - visible_idx[:, None]) / 1.5) ** 2).astype(np.float32)
    visible = np.asarray(visible_mask, dtype=np.float32)
    anchor *= visible[:, None]
    channels.append(anchor)
    channels.append(np.broadcast_to(visible[:, None], (h, w)).astype(np.float32))
    return np.stack(channels, axis=0).astype(np.float32)


def instantiate_model(cfg: dict, in_ch: int, device: torch.device) -> torch.nn.Module:
    kind = str(cfg.get("model_kind", "unet"))
    n_md = int(cfg.get("n_md", 128))
    n_tvt = int(cfg.get("n_tvt", 128))
    base = int(cfg.get("base", 16))
    dropout = float(cfg.get("dropout", 0.0))
    if kind == "seq_logit":
        model = SequentialLogitRefinedAligner(
            in_ch=in_ch,
            n_tvt=n_tvt,
            base=base,
            dropout=dropout,
            hidden=int(cfg.get("refine_hidden", 96)),
            layers=int(cfg.get("refine_layers", 1)),
            residual_scale=float(cfg.get("refine_residual_scale", 0.5)),
        )
    elif kind == "slope_bigru":
        model = SlopeBiGRUCurveAligner(
            in_ch=in_ch,
            n_tvt=n_tvt,
            base=base,
            dropout=dropout,
            hidden=int(cfg.get("curve_hidden", 128)),
            layers=int(cfg.get("curve_layers", 2)),
            max_slope=float(cfg.get("slope_max_bins", 2.0)),
            logit_sigma=float(cfg.get("curve_logit_sigma", 2.0)),
            evidence_weight=float(cfg.get("curve_evidence_weight", 0.25)),
        )
    elif kind == "spline_head":
        model = BSplineCurveAligner(
            in_ch=in_ch,
            n_md=n_md,
            n_tvt=n_tvt,
            n_ctrl=int(cfg.get("spline_control_points", 32)),
            base=base,
            dropout=dropout,
            hidden=int(cfg.get("curve_hidden", 128)),
            layers=int(cfg.get("curve_layers", 2)),
            logit_sigma=float(cfg.get("curve_logit_sigma", 2.0)),
            evidence_weight=float(cfg.get("curve_evidence_weight", 0.25)),
        )
    elif kind == "spline_residual":
        model = ResidualSplineCurveAligner(
            in_ch=in_ch,
            n_md=n_md,
            n_tvt=n_tvt,
            n_ctrl=int(cfg.get("spline_control_points", 32)),
            base=base,
            dropout=dropout,
            hidden=int(cfg.get("curve_hidden", 128)),
            layers=int(cfg.get("curve_layers", 2)),
            logit_sigma=float(cfg.get("curve_logit_sigma", 2.0)),
            evidence_weight=float(cfg.get("curve_evidence_weight", 0.25)),
            residual_max_bins=float(cfg.get("spline_residual_max_bins", 6.0)),
        )
    else:
        model = AnisotropicUNetAligner(in_ch=in_ch, base=base, dropout=dropout)
    return model.to(device)


def load_index(npz_root: Path, split: str) -> list[dict]:
    return json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))


def decode_logits(logits: torch.Tensor, tvt_grid: np.ndarray, temperature: float) -> dict[str, np.ndarray]:
    logits = logits.detach()
    probs = torch.softmax(logits, dim=-1)
    sharp = torch.softmax(logits / max(float(temperature), 1e-3), dim=-1)
    grid_idx = torch.arange(logits.shape[-1], device=logits.device, dtype=torch.float32)
    grid_ft = torch.as_tensor(tvt_grid, device=logits.device, dtype=torch.float32)
    return {
        "argmax": tvt_grid[torch.argmax(logits, dim=-1).detach().cpu().numpy()],
        "expect": (probs * grid_ft[None, :]).sum(dim=-1).detach().cpu().numpy(),
        "sharp": (sharp * grid_ft[None, :]).sum(dim=-1).detach().cpu().numpy(),
        "expect_idx": (probs * grid_idx[None, :]).sum(dim=-1).detach().cpu().numpy(),
    }


@torch.no_grad()
def predict_one(
    model: torch.nn.Module,
    row: dict,
    n_md: int,
    n_tvt: int,
    margin: float,
    device: torch.device,
    temperature: float,
) -> dict | None:
    with np.load(row["path"], allow_pickle=False) as z:
        h_gr = z["h_GR"].astype(float)
        h_tvt = z["h_TVT"].astype(float)
        h_tvt_in = z["h_TVT_input"].astype(float)
        t_tvt = z["t_TVT"].astype(float)
        t_gr = z["t_GR"].astype(float)
        eval_mask_full = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else (~np.isfinite(h_tvt_in))

    src = np.arange(len(h_gr), dtype=float)
    sample = np.linspace(0, len(h_gr) - 1, n_md, dtype=np.float32)
    h_gr_s = robust_z(fill_nan_1d(finite_interp(sample, src, h_gr)))
    h_tvt_s = finite_interp(sample, src, h_tvt)
    h_tvt_in_s = finite_interp(sample, src, h_tvt_in)

    visible_vals = h_tvt_in[np.isfinite(h_tvt_in)]
    if len(visible_vals) < 2:
        return None
    tvt_min = float(np.nanmin(visible_vals) - margin)
    tvt_max = float(np.nanmax(visible_vals) + margin)
    if not np.isfinite(tvt_min) or not np.isfinite(tvt_max) or tvt_max <= tvt_min + 1.0:
        return None
    tvt_grid = np.linspace(tvt_min, tvt_max, n_tvt, dtype=np.float32)
    t_gr_s = robust_z(fill_nan_1d(finite_interp(tvt_grid, t_tvt, t_gr)))

    visible_idx = (h_tvt_in_s - tvt_min) / max(tvt_max - tvt_min, 1e-6) * float(n_tvt - 1)
    visible_mask = np.isfinite(h_tvt_in_s) & (visible_idx >= 0.0) & (visible_idx <= n_tvt - 1)
    visible_idx = np.clip(np.where(np.isfinite(visible_idx), visible_idx, 0.0), 0, n_tvt - 1).astype(np.float32)
    image = build_matching_image(h_gr_s, t_gr_s, visible_idx, visible_mask.astype(np.float32))

    x = torch.from_numpy(image[None]).to(device)
    try:
        logits, acts = model(x, return_activations=True)
    except TypeError:
        logits = model(x)
        acts = {}
    decoded = decode_logits(logits[0], tvt_grid, temperature)
    if "curve_path" in acts:
        curve_idx = acts["curve_path"][0].detach().float().cpu().numpy()
        decoded["curve"] = tvt_min + curve_idx / max(n_tvt - 1, 1) * (tvt_max - tvt_min)
    else:
        decoded["curve"] = decoded["sharp"]

    full_pred = {}
    for key, pred_s in decoded.items():
        if key.endswith("_idx"):
            continue
        full_pred[key] = finite_interp(src, sample, pred_s, fill_edges=True)

    visible_rows = np.flatnonzero(np.isfinite(h_tvt_in))
    hold = np.full(len(h_tvt), float(h_tvt_in[visible_rows[-1]]), dtype=np.float32)
    interp_hold = finite_interp(src, visible_rows.astype(float), h_tvt_in[visible_rows], fill_edges=True)
    if len(visible_rows) >= 2:
        coef = np.polyfit(visible_rows.astype(float), h_tvt_in[visible_rows].astype(float), 1)
        linear = (coef[0] * src + coef[1]).astype(np.float32)
    else:
        linear = hold.copy()

    eval_mask = eval_mask_full & np.isfinite(h_tvt)
    in_band = (h_tvt >= tvt_min) & (h_tvt <= tvt_max) & np.isfinite(h_tvt)
    rec = {
        "well_id": str(row.get("well_id", Path(row["path"]).stem)),
        "margin_ft": float(margin),
        "n_rows": int(len(h_tvt)),
        "n_eval": int(eval_mask.sum()),
        "eval_in_band_frac": float((eval_mask & in_band).sum() / max(int(eval_mask.sum()), 1)),
        "tvt_min": tvt_min,
        "tvt_max": tvt_max,
        "bin_width_ft": float((tvt_max - tvt_min) / max(n_tvt - 1, 1)),
        "hold_last_rmse_ft": rmse(hold, h_tvt, eval_mask),
        "interp_hold_rmse_ft": rmse(interp_hold, h_tvt, eval_mask),
        "linear_visible_rmse_ft": rmse(linear, h_tvt, eval_mask),
    }
    for key, pred in full_pred.items():
        rec[f"{key}_rmse_ft"] = rmse(pred, h_tvt, eval_mask)
        rec[f"{key}_mae_ft"] = mae(pred, h_tvt, eval_mask)
        rec[f"{key}_inband_rmse_ft"] = rmse(pred, h_tvt, eval_mask & in_band)
    rec["_plot"] = {
        "src": src,
        "sample": sample,
        "h_tvt": h_tvt,
        "h_tvt_in": h_tvt_in,
        "h_gr": h_gr,
        "pred": full_pred,
        "eval_mask": eval_mask,
    }
    return rec


def plot_case(rec: dict, out_path: Path) -> None:
    p = rec["_plot"]
    src = p["src"]
    fig, axes = plt.subplots(2, 1, figsize=(15, 7), constrained_layout=True)
    axes[0].plot(src, p["h_gr"], color="0.35", lw=0.7)
    axes[0].set_title(f"{rec['well_id']} horizontal GR")
    axes[0].set_xlabel("row")
    axes[0].set_ylabel("GR")
    axes[0].grid(alpha=0.2)

    axes[1].plot(src, p["h_tvt"], color="black", lw=1.2, label="true TVT")
    vis = np.isfinite(p["h_tvt_in"])
    axes[1].scatter(src[vis], p["h_tvt_in"][vis], s=4, color="#2563eb", label="visible TVT_input")
    for key, color in [("curve", "#dc2626"), ("sharp", "#16a34a"), ("expect", "#f59e0b")]:
        if key in p["pred"]:
            axes[1].plot(src, p["pred"][key], color=color, lw=0.9, label=f"{key} pred")
    axes[1].set_title(
        f"hidden RMSE curve={rec.get('curve_rmse_ft', math.nan):.1f} ft | "
        f"sharp={rec.get('sharp_rmse_ft', math.nan):.1f} ft | "
        f"linear={rec.get('linear_visible_rmse_ft', math.nan):.1f} ft"
    )
    axes[1].set_xlabel("row")
    axes[1].set_ylabel("TVT ft")
    axes[1].grid(alpha=0.2)
    axes[1].legend(loc="best", fontsize=8)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_csv(path: Path, records: list[dict]) -> None:
    if not records:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({k for rec in records for k in rec.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def summarize(records: list[dict]) -> dict:
    out: dict[str, float | int] = {"n_wells": int(len(records))}
    if not records:
        return out
    weights = np.array([float(rec.get("n_eval", 0.0)) for rec in records], dtype=float)
    weights = weights / max(float(np.nansum(weights)), 1.0)
    cols = sorted({k for rec in records for k in rec.keys()})
    for col in cols:
        if not col.endswith("_rmse_ft") and col not in {"eval_in_band_frac", "bin_width_ft"}:
            continue
        vals = np.array([float(rec.get(col, np.nan)) for rec in records], dtype=float)
        out[f"{col}_mean"] = float(np.nanmean(vals))
        out[f"{col}_median"] = float(np.nanmedian(vals))
        out[f"{col}_weighted"] = float(np.nansum(vals * weights))
        out[f"{col}_p90"] = float(np.nanpercentile(vals, 90))
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--split", default="train")
    ap.add_argument("--margins", default="128,256,512")
    ap.add_argument("--max-wells", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--plots-per-margin", type=int, default=9)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((args.run_dir / "config.json").read_text(encoding="utf-8"))
    n_md = int(cfg["n_md"])
    n_tvt = int(cfg["n_tvt"])
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu")
    if args.device != "auto":
        device = torch.device(args.device)
    rows = load_index(args.npz_root, args.split)
    if args.max_wells > 0:
        rows = rows[: args.max_wells]

    model = instantiate_model(cfg, in_ch=16, device=device)
    ckpt = args.checkpoint if args.checkpoint is not None else args.run_dir / "best_model.pt"
    state = torch.load(ckpt, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()

    all_summaries = {}
    for margin in [float(x) for x in args.margins.split(",") if x.strip()]:
        records = []
        plots = []
        for row in rows:
            rec = predict_one(model, row, n_md, n_tvt, margin, device, float(args.temperature))
            if rec is None or rec["n_eval"] <= 0:
                continue
            plot_payload = rec.pop("_plot")
            records.append(rec)
            plots.append((rec, plot_payload))
        margin_dir = args.out_dir / f"margin_{int(margin)}"
        margin_dir.mkdir(parents=True, exist_ok=True)
        write_csv(margin_dir / "per_well_metrics.csv", records)
        summary = summarize(records)
        summary.update({"run_dir": str(args.run_dir), "checkpoint": str(ckpt), "margin_ft": margin})
        (margin_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        all_summaries[str(int(margin))] = summary

        if records and args.plots_per_margin > 0:
            sort_key = "curve_rmse_ft" if "curve_rmse_ft" in records[0] else "sharp_rmse_ft"
            records_sorted = sorted(records, key=lambda r: float(r.get(sort_key, float("inf"))))
            selected_ids = []
            n_pick = max(1, args.plots_per_margin // 3)
            selected_ids.extend([r["well_id"] for r in records_sorted[:n_pick]])
            mid = max(0, len(records_sorted) // 2 - n_pick // 2)
            selected_ids.extend([r["well_id"] for r in records_sorted[mid : mid + n_pick]])
            selected_ids.extend([r["well_id"] for r in records_sorted[-n_pick:]])
            plot_map = {r["well_id"]: p for r, p in plots}
            rec_map = {r["well_id"]: r for r, _ in plots}
            for well_id in dict.fromkeys(selected_ids):
                rec = dict(rec_map[well_id])
                rec["_plot"] = plot_map[well_id]
                plot_case(rec, margin_dir / f"{well_id}.png")
        print(json.dumps({"margin": margin, **summary}, ensure_ascii=False), flush=True)

    (args.out_dir / "summary_all_margins.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
