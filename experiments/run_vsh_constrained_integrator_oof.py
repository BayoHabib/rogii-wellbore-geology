"""OOF constrained Vsh transition integrator.

This experiment implements the directional law:

    TVT_{k+1} = TVT_k * (1 + rate_step_k)
    rate_step_k = sign(Vsh_k - Vsh_{k+1}) * magnitude_per_ft(...) * dMD_k

The model is constrained: it only learns a non-negative magnitude.  It cannot
flip the physical sign implied by a shale-content decrease/increase.

The script also computes a sign-constrained oracle:

    oracle_magnitude_per_ft = max(0, sign * true_rate_per_ft)

This is the upper bound of the current formulation.  If that oracle does not
beat the anchor, the problem is the formulation/event extraction rather than
the neural network.

This is intentionally small and auditable.  The default mode runs on a few
diagnostic wells.  Use --wells all for a full grouped OOF run.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from analyze_vsh_dense_relative_rate import dense_turning_points, smooth_by_md
from analyze_vsh_relative_anchor import CFG as VshCFG
from analyze_vsh_relative_anchor import analyze_well, choose_auto_wells


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_metrics: str = "outputs/horizontal_gr_signal_audit/per_well_grh_metrics.csv"
    out_dir: str = "outputs/vsh_constrained_integrator_oof"
    wells: str = "auto"
    n_folds: int = 2
    seed: int = 42
    local_half_width_md: float = 25.0
    anchor_ref_trailing_width_md: float = 50.0
    typewell_ref_half_width_tvt: float = 80.0
    smooth_half_width_md: float = 3.0
    min_event_separation_md: float = 1.0
    hidden: int = 64
    epochs: int = 120
    batch_size: int = 2048
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_rate_per_ft: float = 2e-5
    huber_delta: float = 1.0
    loss_scale_per_ft: float = 1e6
    loss_scale_step: float = 1e4
    init_rate_quantile: float = 0.50
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


FEATURES = [
    "abs_dVsh",
    "signed_dVsh",
    "prev_Vsh",
    "Vsh",
    "drop_indicator",
    "dMD_100",
    "prev_dVsh_ref",
    "dVsh_ref",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(a[m] - b[m]))))


class MagnitudeNet(nn.Module):
    def __init__(self, n_features: int, hidden: int, max_rate_per_ft: float):
        super().__init__()
        self.max_rate_per_ft = float(max_rate_per_ft)
        self.net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -8.0)

    def magnitude_per_ft(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x).squeeze(-1)
        return self.max_rate_per_ft * torch.sigmoid(raw)

    def forward(self, x: torch.Tensor, sign: torch.Tensor, dmd: torch.Tensor) -> torch.Tensor:
        magnitude_per_ft = self.magnitude_per_ft(x)
        return sign * magnitude_per_ft * torch.clamp(dmd, min=0.0)


def choose_wells(cfg: CFG) -> list[str]:
    if str(cfg.wells).lower() == "auto":
        return choose_auto_wells(
            VshCFG(
                data_dir=cfg.data_dir,
                audit_metrics=cfg.audit_metrics,
                out_dir=cfg.out_dir,
                wells="auto",
                local_half_width_md=cfg.local_half_width_md,
                anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
                typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
            )
        )
    if str(cfg.wells).lower() == "all":
        data_dir = Path(cfg.data_dir)
        return sorted(p.name.split("__")[0] for p in data_dir.glob("*__horizontal_well.csv"))
    return [w.strip() for w in str(cfg.wells).split(",") if w.strip()]


def build_events_from_points(points: pd.DataFrame, summary: dict[str, Any], cfg: CFG) -> pd.DataFrame:
    eval_points = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    if eval_points.empty:
        return pd.DataFrame()
    anchor_row = pd.DataFrame(
        [
            {
                "well": summary["well"],
                "row": int(summary["anchor_idx"]),
                "MD": float(summary["anchor_md"]),
                "TVT": float(summary["anchor_tvt"]),
                "delta_tvt_anchor": 0.0,
                "Vsh_p50": float(summary["anchor_ref_vsh_p50"]),
                "dVsh_p50_ref": 0.0,
            }
        ]
    )
    seq = pd.concat(
        [
            anchor_row,
            eval_points[
                [
                    "well",
                    "row",
                    "MD",
                    "TVT",
                    "delta_tvt_anchor",
                    "Vsh_p50",
                    "dVsh_p50_ref",
                ]
            ],
        ],
        ignore_index=True,
    )
    seq = seq.sort_values("MD").drop_duplicates("MD", keep="last").reset_index(drop=True)
    md = seq["MD"].to_numpy(float)
    vsh = seq["Vsh_p50"].to_numpy(float)
    vsh_smooth = smooth_by_md(md, vsh, float(cfg.smooth_half_width_md))
    seq["Vsh"] = vsh_smooth
    seq["dVsh_ref"] = vsh_smooth - float(summary["anchor_ref_vsh_p50"])
    turning = dense_turning_points(md, vsh_smooth, float(cfg.min_event_separation_md))
    rows = []
    for event_id, (seq_idx, typ) in enumerate(turning):
        row = seq.iloc[int(seq_idx)]
        rows.append(
            {
                "well": summary["well"],
                "event_id": event_id,
                "event_type": typ,
                "seq_idx": int(seq_idx),
                "row": int(row["row"]),
                "MD": float(row["MD"]),
                "TVT": float(row["TVT"]),
                "delta_tvt_anchor": float(row["delta_tvt_anchor"]),
                "Vsh": float(row["Vsh"]),
                "dVsh_ref": float(row["dVsh_ref"]),
                "anchor_tvt": float(summary["anchor_tvt"]),
                "anchor_md": float(summary["anchor_md"]),
            }
        )
    return pd.DataFrame(rows)


def build_transitions(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if len(events) < 2:
        return pd.DataFrame()
    for i in range(1, len(events)):
        prev = events.iloc[i - 1]
        cur = events.iloc[i]
        dmd = float(cur["MD"] - prev["MD"])
        if not np.isfinite(dmd) or dmd <= 0:
            continue
        prev_v = float(prev["Vsh"])
        cur_v = float(cur["Vsh"])
        signed_dv = prev_v - cur_v
        sign = float(np.sign(signed_dv))
        if abs(signed_dv) < 1e-9:
            sign = 0.0
        prev_tvt = float(prev["TVT"])
        cur_tvt = float(cur["TVT"])
        true_rate = (cur_tvt - prev_tvt) / max(abs(prev_tvt), 1e-6)
        rows.append(
            {
                "well": str(cur["well"]),
                "transition_id": i - 1,
                "prev_event_id": int(prev["event_id"]),
                "event_id": int(cur["event_id"]),
                "prev_MD": float(prev["MD"]),
                "MD": float(cur["MD"]),
                "dMD": dmd,
                "prev_TVT": prev_tvt,
                "TVT": cur_tvt,
                "true_rate": true_rate,
                "true_rate_per10k": 10000.0 * true_rate,
                "prev_Vsh": prev_v,
                "Vsh": cur_v,
                "signed_dVsh": signed_dv,
                "abs_dVsh": abs(signed_dv),
                "sign": sign,
                "drop_indicator": 1.0 if signed_dv > 0 else 0.0,
                "prev_dVsh_ref": float(prev["dVsh_ref"]),
                "dVsh_ref": float(cur["dVsh_ref"]),
                "dMD_100": dmd / 100.0,
                "sign_match": bool(np.sign(true_rate) == sign) if sign != 0 and abs(true_rate) > 1e-12 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_all_sequences(wells: list[str], cfg: CFG) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    vsh_cfg = VshCFG(
        data_dir=cfg.data_dir,
        audit_metrics=cfg.audit_metrics,
        out_dir=cfg.out_dir,
        wells=",".join(wells),
        local_half_width_md=cfg.local_half_width_md,
        anchor_ref_trailing_width_md=cfg.anchor_ref_trailing_width_md,
        typewell_ref_half_width_tvt=cfg.typewell_ref_half_width_tvt,
        plot_known=False,
    )
    points_by_well: dict[str, pd.DataFrame] = {}
    events_by_well: dict[str, pd.DataFrame] = {}
    all_events = []
    all_transitions = []
    for well in wells:
        try:
            points, summary = analyze_well(well, vsh_cfg)
            events = build_events_from_points(points, summary, cfg)
            transitions = build_transitions(events)
        except Exception as exc:
            print(f"[warn] skip {well}: {exc}")
            continue
        if len(events) < 2 or transitions.empty:
            continue
        points_by_well[well] = points
        events_by_well[well] = events
        all_events.append(events)
        all_transitions.append(transitions)
    return (
        points_by_well,
        events_by_well,
        pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame(),
        pd.concat(all_transitions, ignore_index=True) if all_transitions else pd.DataFrame(),
    )


def assign_folds(wells: list[str], n_folds: int, seed: int) -> dict[str, int]:
    rng = random.Random(seed)
    shuffled = list(sorted(wells))
    rng.shuffle(shuffled)
    return {well: i % int(n_folds) for i, well in enumerate(shuffled)}


def prepare_xy(
    df: pd.DataFrame, mean: np.ndarray | None = None, std: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = df[FEATURES].to_numpy(np.float32)
    sign = df["sign"].to_numpy(np.float32)
    dmd = df["dMD"].to_numpy(np.float32)
    y = df["true_rate"].to_numpy(np.float32)
    true_rate_per_ft = y / np.maximum(dmd, 1e-6)
    target_magnitude_per_ft = np.maximum(0.0, sign * true_rate_per_ft).astype(np.float32)
    weights = df["dMD"].to_numpy(np.float32)
    finite_weights = np.isfinite(weights) & (weights > 0)
    scale_w = float(np.nanmean(weights[finite_weights])) if int(finite_weights.sum()) else 1.0
    if not np.isfinite(scale_w) or scale_w <= 0:
        scale_w = 1.0
    weights = np.clip(weights / scale_w, 0.1, 10.0).astype(np.float32)
    if mean is None:
        mean = np.nanmean(x, axis=0)
    if std is None:
        std = np.nanstd(x, axis=0)
    std = np.where((~np.isfinite(std)) | (std < 1e-6), 1.0, std)
    mean = np.where(~np.isfinite(mean), 0.0, mean)
    x = (x - mean) / std
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    dmd = np.nan_to_num(dmd, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    target_magnitude_per_ft = np.nan_to_num(
        target_magnitude_per_ft, nan=0.0, posinf=0.0, neginf=0.0
    ).astype(np.float32)
    return (
        x,
        sign.astype(np.float32),
        dmd,
        y.astype(np.float32),
        target_magnitude_per_ft,
        weights,
        mean.astype(np.float32),
        std.astype(np.float32),
    )


def initialize_output_bias(model: MagnitudeNet, train_df: pd.DataFrame, cfg: CFG) -> float:
    """Initialize the final bias from the train-set compatible per-foot rate.

    This keeps the initialization physically small but not frozen near zero. The
    last layer weights stay at zero, so the first prediction is a constant
    magnitude learned from the training fold only.
    """
    sign = train_df["sign"].to_numpy(float)
    dmd = np.maximum(train_df["dMD"].to_numpy(float), 1e-6)
    true_rate = train_df["true_rate"].to_numpy(float)
    compatible = np.maximum(0.0, sign * (true_rate / dmd))
    compatible = compatible[np.isfinite(compatible) & (compatible > 0)]
    if compatible.size == 0:
        target = float(cfg.max_rate_per_ft) * 1e-3
    else:
        target = float(np.quantile(compatible, float(cfg.init_rate_quantile)))
    target = float(np.clip(target, float(cfg.max_rate_per_ft) * 1e-6, float(cfg.max_rate_per_ft) * 0.95))
    frac = target / float(cfg.max_rate_per_ft)
    bias = math.log(frac / max(1.0 - frac, 1e-12))
    with torch.no_grad():
        model.net[-1].bias.fill_(float(bias))
    return target


def train_model(train_df: pd.DataFrame, val_df: pd.DataFrame, cfg: CFG) -> tuple[MagnitudeNet, np.ndarray, np.ndarray, dict[str, float]]:
    x_train, s_train, dmd_train, y_train, mag_train, w_train, mean, std = prepare_xy(train_df)
    x_val, s_val, dmd_val, y_val, mag_val, w_val, _, _ = prepare_xy(val_df, mean, std)
    device = torch.device(cfg.device)
    model = MagnitudeNet(len(FEATURES), int(cfg.hidden), float(cfg.max_rate_per_ft)).to(device)
    init_mag_per_ft = initialize_output_bias(model, train_df, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))
    loss_fn = nn.HuberLoss(delta=float(cfg.huber_delta), reduction="none")
    scale_per_ft = float(cfg.loss_scale_per_ft)
    scale_step = float(cfg.loss_scale_step)
    ds = TensorDataset(
        torch.tensor(x_train.tolist(), dtype=torch.float32),
        torch.tensor(s_train.tolist(), dtype=torch.float32),
        torch.tensor(dmd_train.tolist(), dtype=torch.float32),
        torch.tensor(y_train.tolist(), dtype=torch.float32),
        torch.tensor(mag_train.tolist(), dtype=torch.float32),
        torch.tensor(w_train.tolist(), dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=int(cfg.batch_size), shuffle=True, drop_last=False)
    best_state = None
    best_val = float("inf")
    history: dict[str, float] = {}
    xv = torch.tensor(x_val.tolist(), dtype=torch.float32).to(device)
    sv = torch.tensor(s_val.tolist(), dtype=torch.float32).to(device)
    dmdv = torch.tensor(dmd_val.tolist(), dtype=torch.float32).to(device)
    yv = torch.tensor(y_val.tolist(), dtype=torch.float32).to(device)
    magv = torch.tensor(mag_val.tolist(), dtype=torch.float32).to(device)
    wv = torch.tensor(w_val.tolist(), dtype=torch.float32).to(device)
    for epoch in range(1, int(cfg.epochs) + 1):
        model.train()
        losses = []
        for xb, sb, dmb, yb, mb, wb in loader:
            xb = xb.to(device)
            sb = sb.to(device)
            dmb = dmb.to(device)
            yb = yb.to(device)
            mb = mb.to(device)
            wb = wb.to(device)
            pred_mag = model.magnitude_per_ft(xb)
            pred_rate = sb * pred_mag * torch.clamp(dmb, min=0.0)
            mag_loss = loss_fn(pred_mag * scale_per_ft, mb * scale_per_ft)
            rate_loss = loss_fn(pred_rate * scale_step, yb * scale_step)
            loss = ((mag_loss + 0.25 * rate_loss) * wb).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            val_mag = model.magnitude_per_ft(xv)
            val_pred = sv * val_mag * torch.clamp(dmdv, min=0.0)
            val_loss = float(
                (
                    (
                        loss_fn(val_mag * scale_per_ft, magv * scale_per_ft)
                        + 0.25 * loss_fn(val_pred * scale_step, yv * scale_step)
                    )
                    * wv
                )
                .mean()
                .detach()
                .cpu()
            )
            val_rmse_rate = float(torch.sqrt(torch.mean(torch.square(val_pred - yv))).detach().cpu())
            val_rmse_mag_per_ft = float(torch.sqrt(torch.mean(torch.square(val_mag - magv))).detach().cpu())
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 25 == 0 or epoch == int(cfg.epochs):
            print(
                f"[train] ep={epoch:03d} train_loss={np.mean(losses):.8f} "
                f"val_loss={val_loss:.8f} val_rate_rmse={val_rmse_rate:.8f} "
                f"val_mag_rmse_ft={val_rmse_mag_per_ft:.8f}"
            )
        history = {
            "init_mag_per_ft": float(init_mag_per_ft),
            "best_val_loss": best_val,
            "last_train_loss": float(np.mean(losses)),
            "last_val_loss": val_loss,
            "last_val_rate_rmse": val_rmse_rate,
            "last_val_mag_rmse_per_ft": val_rmse_mag_per_ft,
        }
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, mean, std, history


def predict_rates(model: MagnitudeNet, df: pd.DataFrame, mean: np.ndarray, std: np.ndarray, cfg: CFG) -> np.ndarray:
    x, sign, dmd, _, _, _, _, _ = prepare_xy(df, mean, std)
    device = torch.device(cfg.device)
    model.eval()
    preds = []
    with torch.no_grad():
        for start in range(0, len(x), 65536):
            xb = torch.tensor(x[start : start + 65536].tolist(), dtype=torch.float32).to(device)
            sb = torch.tensor(sign[start : start + 65536].tolist(), dtype=torch.float32).to(device)
            dmb = torch.tensor(dmd[start : start + 65536].tolist(), dtype=torch.float32).to(device)
            preds.extend(model(xb, sb, dmb).detach().cpu().tolist())
    return np.asarray(preds, dtype=float) if preds else np.array([], dtype=float)


def constrained_oracle_rates(transitions: pd.DataFrame) -> np.ndarray:
    sign = transitions["sign"].to_numpy(float)
    dmd = np.maximum(transitions["dMD"].to_numpy(float), 1e-6)
    true_rate_per_ft = transitions["true_rate"].to_numpy(float) / dmd
    magnitude_per_ft = np.maximum(0.0, sign * true_rate_per_ft)
    return sign * magnitude_per_ft * dmd


def sign_diagnostics(transitions: pd.DataFrame, prefix: str = "") -> dict[str, float]:
    if transitions.empty:
        return {}
    sign = transitions["sign"].to_numpy(float)
    true_rate = transitions["true_rate"].to_numpy(float)
    usable = np.isfinite(sign) & np.isfinite(true_rate) & (sign != 0.0) & (np.abs(true_rate) > 1e-12)
    true_sign = np.sign(true_rate[usable])
    pred_sign = sign[usable]
    compatible = pred_sign * true_sign > 0
    dmd = transitions["dMD"].to_numpy(float)
    abs_true_rate_per_ft = np.abs(true_rate) / np.maximum(dmd, 1e-6)
    out = {
        f"{prefix}n_transitions": float(len(transitions)),
        f"{prefix}sign_usable_frac": float(usable.mean()) if len(usable) else float("nan"),
        f"{prefix}sign_match_frac": float(compatible.mean()) if compatible.size else float("nan"),
        f"{prefix}sign_conflict_frac": float((~compatible).mean()) if compatible.size else float("nan"),
        f"{prefix}sign_zero_frac": float((sign == 0.0).mean()) if len(sign) else float("nan"),
        f"{prefix}dmd_mean": float(np.nanmean(dmd)),
        f"{prefix}dmd_p50": float(np.nanpercentile(dmd, 50)),
        f"{prefix}dmd_p90": float(np.nanpercentile(dmd, 90)),
        f"{prefix}abs_true_rate_per_ft_p50": float(np.nanpercentile(abs_true_rate_per_ft, 50)),
        f"{prefix}abs_true_rate_per_ft_p90": float(np.nanpercentile(abs_true_rate_per_ft, 90)),
    }
    return out


def reconstruct_event_tvt(
    events: pd.DataFrame,
    transitions: pd.DataFrame,
    pred_rates: np.ndarray,
    pred_col: str = "TVT_pred_event",
) -> pd.DataFrame:
    events = events.copy().reset_index(drop=True)
    pred = np.full(len(events), np.nan, dtype=float)
    true = events["TVT"].to_numpy(float)
    pred[0] = true[0]
    rate_by_next_event = {int(row.event_id): float(pred_rates[i]) for i, row in transitions.reset_index(drop=True).iterrows() if i < len(pred_rates)}
    for i in range(1, len(events)):
        event_id = int(events.loc[i, "event_id"])
        rate = rate_by_next_event.get(event_id, 0.0)
        pred[i] = pred[i - 1] * (1.0 + rate)
    events[pred_col] = pred
    events["TVT_anchor"] = true[0]
    return events


def interpolate_to_eval(points: pd.DataFrame, pred_events: pd.DataFrame) -> pd.DataFrame:
    eval_points = points.loc[points["eval_mask"] & np.isfinite(points["TVT"])].copy()
    if eval_points.empty:
        return pd.DataFrame()
    md_event = pred_events["MD"].to_numpy(float)
    pred_event = pred_events["TVT_pred_event"].to_numpy(float)
    oracle_event = pred_events["TVT_oracle_event"].to_numpy(float) if "TVT_oracle_event" in pred_events.columns else None
    true_event = pred_events["TVT"].to_numpy(float)
    anchor = float(true_event[0])
    md_eval = eval_points["MD"].to_numpy(float)
    eval_points["TVT_pred"] = np.interp(md_eval, md_event, pred_event, left=pred_event[0], right=pred_event[-1])
    if oracle_event is not None:
        eval_points["TVT_oracle"] = np.interp(md_eval, md_event, oracle_event, left=oracle_event[0], right=oracle_event[-1])
    else:
        eval_points["TVT_oracle"] = np.nan
    eval_points["TVT_anchor"] = anchor
    return eval_points[
        [
            "well",
            "row",
            "MD",
            "TVT",
            "TVT_anchor",
            "TVT_pred",
            "TVT_oracle",
            "Vsh_p50",
            "dVsh_p50_ref",
        ]
    ].copy()


def evaluate_fold(
    fold: int,
    train_wells: list[str],
    val_wells: list[str],
    transitions: pd.DataFrame,
    events_by_well: dict[str, pd.DataFrame],
    points_by_well: dict[str, pd.DataFrame],
    cfg: CFG,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    train_df = transitions.loc[transitions["well"].isin(train_wells)].copy()
    val_df = transitions.loc[transitions["well"].isin(val_wells)].copy()
    model, mean, std, history = train_model(train_df, val_df, cfg)
    pred_rates = predict_rates(model, val_df, mean, std, cfg)
    val_df = val_df.copy()
    val_df["pred_rate"] = pred_rates
    val_df["oracle_rate"] = constrained_oracle_rates(val_df)
    val_df["fold"] = fold

    oof_rows = []
    event_rows = []
    for well in val_wells:
        ev = events_by_well[well]
        tr = val_df.loc[val_df["well"].eq(well)].copy().reset_index(drop=True)
        pred_events = reconstruct_event_tvt(ev, tr, tr["pred_rate"].to_numpy(float))
        oracle_events = reconstruct_event_tvt(ev, tr, tr["oracle_rate"].to_numpy(float), pred_col="TVT_oracle_event")
        pred_events["TVT_oracle_event"] = oracle_events["TVT_oracle_event"].to_numpy(float)
        pred_events["fold"] = fold
        event_rows.append(pred_events)
        oof_rows.append(interpolate_to_eval(points_by_well[well], pred_events).assign(fold=fold))
    oof = pd.concat(oof_rows, ignore_index=True) if oof_rows else pd.DataFrame()
    event_oof = pd.concat(event_rows, ignore_index=True) if event_rows else pd.DataFrame()
    metrics = {
        "fold": float(fold),
        "n_train_transitions": float(len(train_df)),
        "n_val_transitions": float(len(val_df)),
        "rate_rmse": rmse(val_df["pred_rate"].to_numpy(float), val_df["true_rate"].to_numpy(float)),
        "oracle_rate_rmse": rmse(val_df["oracle_rate"].to_numpy(float), val_df["true_rate"].to_numpy(float)),
        "rate_sign_accuracy_available": float(val_df["sign_match"].dropna().mean()) if val_df["sign_match"].notna().any() else float("nan"),
        **sign_diagnostics(train_df, prefix="train_"),
        **sign_diagnostics(val_df, prefix="val_"),
        **history,
    }
    if not oof.empty:
        metrics["line_rmse_model"] = rmse(oof["TVT_pred"], oof["TVT"])
        metrics["line_rmse_oracle"] = rmse(oof["TVT_oracle"], oof["TVT"])
        metrics["line_rmse_anchor"] = rmse(oof["TVT_anchor"], oof["TVT"])
        metrics["line_gain_ft"] = metrics["line_rmse_anchor"] - metrics["line_rmse_model"]
        metrics["line_oracle_gain_ft"] = metrics["line_rmse_anchor"] - metrics["line_rmse_oracle"]
    if not event_oof.empty:
        metrics["event_rmse_model"] = rmse(event_oof["TVT_pred_event"], event_oof["TVT"])
        metrics["event_rmse_oracle"] = rmse(event_oof["TVT_oracle_event"], event_oof["TVT"])
        metrics["event_rmse_anchor"] = rmse(event_oof["TVT_anchor"], event_oof["TVT"])
    return oof, event_oof, metrics


def plot_oof_wells(oof: pd.DataFrame, out_dir: Path, top_k: int = 6) -> list[Path]:
    paths = []
    if oof.empty:
        return paths
    rows = []
    for well, g in oof.groupby("well"):
        rows.append(
            {
                "well": well,
                "rmse_model": rmse(g["TVT_pred"], g["TVT"]),
                "rmse_oracle": rmse(g["TVT_oracle"], g["TVT"]) if "TVT_oracle" in g.columns else float("nan"),
                "rmse_anchor": rmse(g["TVT_anchor"], g["TVT"]),
            }
        )
    per = pd.DataFrame(rows)
    per["abs_anchor"] = per["rmse_anchor"].abs()
    selected = pd.concat(
        [
            per.sort_values("rmse_anchor").head(max(1, top_k // 3)),
            per.sort_values("rmse_anchor", ascending=False).head(max(1, top_k // 3)),
            per.sort_values("rmse_model", ascending=False).head(max(1, top_k // 3)),
        ]
    )["well"].drop_duplicates().head(top_k)
    for well in selected:
        g = oof.loc[oof["well"].eq(well)].sort_values("MD")
        fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
        axes[0].plot(g["MD"], g["TVT"], color="black", lw=1.1, label="true")
        axes[0].plot(g["MD"], g["TVT_anchor"], color="tab:green", lw=1.0, label="anchor")
        if "TVT_oracle" in g.columns:
            axes[0].plot(g["MD"], g["TVT_oracle"], color="tab:blue", lw=1.0, label="sign oracle")
        axes[0].plot(g["MD"], g["TVT_pred"], color="tab:red", lw=1.0, label="constrained integrator")
        axes[0].set_ylabel("TVT")
        axes[0].set_title(
            f"{well}: model RMSE={rmse(g['TVT_pred'], g['TVT']):.2f} | "
            f"anchor RMSE={rmse(g['TVT_anchor'], g['TVT']):.2f} | "
            f"oracle RMSE={rmse(g['TVT_oracle'], g['TVT']):.2f}"
        )
        axes[0].legend(loc="best")
        axes[0].grid(alpha=0.18)
        axes[1].plot(g["MD"], g["TVT"] - g["TVT_anchor"], color="black", lw=1.0, label="true-anchor")
        axes[1].plot(g["MD"], g["TVT_pred"] - g["TVT_anchor"], color="tab:red", lw=1.0, label="pred-anchor")
        if "TVT_oracle" in g.columns:
            axes[1].plot(g["MD"], g["TVT_oracle"] - g["TVT_anchor"], color="tab:blue", lw=1.0, label="oracle-anchor")
        axes[1].axhline(0, color="0.25", lw=0.8)
        axes[1].set_ylabel("delta")
        axes[1].legend(loc="best")
        axes[1].grid(alpha=0.18)
        axes[2].plot(g["MD"], g["Vsh_p50"], color="0.35", lw=0.75, label="Vsh p50")
        axes[2].plot(g["MD"], 0.5 + g["dVsh_p50_ref"], color="tab:green", lw=0.75, label="0.5+dVsh ref")
        axes[2].set_ylabel("Vsh")
        axes[2].set_xlabel("MD")
        axes[2].legend(loc="best")
        axes[2].grid(alpha=0.18)
        fig.tight_layout()
        path = out_dir / f"{well}_oof_constrained_integrator.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-metrics", default=CFG.audit_metrics)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--n-folds", type=int, default=CFG.n_folds)
    parser.add_argument("--epochs", type=int, default=CFG.epochs)
    parser.add_argument("--hidden", type=int, default=CFG.hidden)
    parser.add_argument("--batch-size", type=int, default=CFG.batch_size)
    parser.add_argument("--lr", type=float, default=CFG.lr)
    parser.add_argument("--max-rate-per-ft", type=float, default=CFG.max_rate_per_ft)
    parser.add_argument("--max-rate", type=float, default=None, help="Backward-compatible alias for --max-rate-per-ft.")
    parser.add_argument("--huber-delta", type=float, default=CFG.huber_delta)
    parser.add_argument("--loss-scale-per-ft", type=float, default=CFG.loss_scale_per_ft)
    parser.add_argument("--loss-scale-step", type=float, default=CFG.loss_scale_step)
    parser.add_argument("--init-rate-quantile", type=float, default=CFG.init_rate_quantile)
    parser.add_argument("--smooth-half-width-md", type=float, default=CFG.smooth_half_width_md)
    parser.add_argument("--min-event-separation-md", type=float, default=CFG.min_event_separation_md)
    parser.add_argument("--device", default=CFG.device)
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        audit_metrics=args.audit_metrics,
        out_dir=args.out_dir,
        wells=args.wells,
        n_folds=args.n_folds,
        epochs=args.epochs,
        hidden=args.hidden,
        batch_size=args.batch_size,
        lr=args.lr,
        max_rate_per_ft=args.max_rate if args.max_rate is not None else args.max_rate_per_ft,
        huber_delta=args.huber_delta,
        loss_scale_per_ft=args.loss_scale_per_ft,
        loss_scale_step=args.loss_scale_step,
        init_rate_quantile=args.init_rate_quantile,
        smooth_half_width_md=args.smooth_half_width_md,
        min_event_separation_md=args.min_event_separation_md,
        device=args.device,
    )
    set_seed(int(cfg.seed))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wells = choose_wells(cfg)
    (out_dir / "config.json").write_text(json.dumps({**asdict(cfg), "resolved_wells": wells}, indent=2), encoding="utf-8")
    print(f"[vsh-integrator] wells={len(wells)} folds={cfg.n_folds} device={cfg.device}")
    points_by_well, events_by_well, events, transitions = build_all_sequences(wells, cfg)
    if transitions.empty:
        raise RuntimeError("No transitions built")
    events.to_csv(out_dir / "events.csv", index=False)
    transitions.to_csv(out_dir / "transitions.csv", index=False)
    wells = sorted(transitions["well"].unique().tolist())
    n_folds = min(int(cfg.n_folds), max(1, len(wells)))
    fold_map = assign_folds(wells, n_folds, int(cfg.seed))
    all_oof = []
    all_event_oof = []
    fold_metrics = []
    for fold in range(n_folds):
        val_wells = [w for w in wells if fold_map[w] == fold]
        train_wells = [w for w in wells if fold_map[w] != fold]
        if not train_wells or not val_wells:
            continue
        print(f"[vsh-integrator] fold={fold} train_wells={len(train_wells)} val_wells={len(val_wells)}")
        oof, event_oof, metrics = evaluate_fold(
            fold,
            train_wells,
            val_wells,
            transitions,
            events_by_well,
            points_by_well,
            cfg,
        )
        all_oof.append(oof)
        all_event_oof.append(event_oof)
        fold_metrics.append(metrics)
        print("[vsh-integrator] fold metrics")
        print(pd.Series(metrics).to_string())
    oof = pd.concat(all_oof, ignore_index=True) if all_oof else pd.DataFrame()
    event_oof = pd.concat(all_event_oof, ignore_index=True) if all_event_oof else pd.DataFrame()
    metrics_df = pd.DataFrame(fold_metrics)
    oof.to_csv(out_dir / "oof_predictions.csv", index=False)
    event_oof.to_csv(out_dir / "event_oof_predictions.csv", index=False)
    metrics_df.to_csv(out_dir / "fold_metrics.csv", index=False)
    per_rows = []
    for well, g in oof.groupby("well"):
        per_rows.append(
            {
                "well": well,
                "n": len(g),
                "rmse_model": rmse(g["TVT_pred"], g["TVT"]),
                "rmse_oracle": rmse(g["TVT_oracle"], g["TVT"]),
                "rmse_anchor": rmse(g["TVT_anchor"], g["TVT"]),
                "gain_ft": rmse(g["TVT_anchor"], g["TVT"]) - rmse(g["TVT_pred"], g["TVT"]),
                "oracle_gain_ft": rmse(g["TVT_anchor"], g["TVT"]) - rmse(g["TVT_oracle"], g["TVT"]),
            }
        )
    per = pd.DataFrame(per_rows).sort_values("gain_ft", ascending=False) if per_rows else pd.DataFrame()
    per.to_csv(out_dir / "per_well_metrics.csv", index=False)
    summary = {
        "line_rmse_model": rmse(oof["TVT_pred"], oof["TVT"]) if not oof.empty else float("nan"),
        "line_rmse_oracle": rmse(oof["TVT_oracle"], oof["TVT"]) if not oof.empty else float("nan"),
        "line_rmse_anchor": rmse(oof["TVT_anchor"], oof["TVT"]) if not oof.empty else float("nan"),
        "event_rmse_model": rmse(event_oof["TVT_pred_event"], event_oof["TVT"]) if not event_oof.empty else float("nan"),
        "event_rmse_oracle": rmse(event_oof["TVT_oracle_event"], event_oof["TVT"]) if not event_oof.empty else float("nan"),
        "event_rmse_anchor": rmse(event_oof["TVT_anchor"], event_oof["TVT"]) if not event_oof.empty else float("nan"),
        "mean_well_rmse_model": float(per["rmse_model"].mean()) if not per.empty else float("nan"),
        "mean_well_rmse_oracle": float(per["rmse_oracle"].mean()) if not per.empty else float("nan"),
        "mean_well_rmse_anchor": float(per["rmse_anchor"].mean()) if not per.empty else float("nan"),
        "frac_wells_better": float((per["gain_ft"] > 0).mean()) if not per.empty else float("nan"),
        "frac_wells_oracle_better": float((per["oracle_gain_ft"] > 0).mean()) if not per.empty else float("nan"),
        "n_wells": int(len(per)),
        "n_transitions": int(len(transitions)),
    }
    summary.update(sign_diagnostics(transitions, prefix="all_"))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fig_paths = plot_oof_wells(oof, out_dir, top_k=6)
    report = [
        "# Vsh Constrained Integrator OOF",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Fold Metrics",
        "",
        "```csv",
        metrics_df.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report += [f"- `{p.as_posix()}`" for p in fig_paths]
    (out_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("[vsh-integrator] summary")
    print(pd.Series(summary).to_string())
    print(f"[vsh-integrator] wrote {out_dir}")


if __name__ == "__main__":
    main()
