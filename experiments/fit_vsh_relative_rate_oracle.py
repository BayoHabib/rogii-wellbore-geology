"""Fit an oracle relative-rate model on dense Vsh transitions.

This is a formulation test, not a deployable model.  For each well, it reads
dense turning-point transitions and fits:

    r_k = (TVT_k - TVT_{k-1}) / TVT_{k-1}
    r_k ~= f(Vsh_{k-1}, Vsh_k)

Then it reconstructs:

    TVT_hat_k = TVT_hat_{k-1} * (1 + f(Vsh_{k-1}, Vsh_k))

If this reconstructs well in-sample, the multiplicative transition formulation
is worth turning into an OOF sequential model.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class CFG:
    dense_dir: str = "outputs/vsh_dense_relative_rate"
    out_dir: str = "outputs/vsh_relative_rate_oracle"
    ridge_alpha: float = 1e-6


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) == 0:
        return float("nan")
    return float(np.sqrt(np.mean(np.square(a[m] - b[m]))))


def feature_matrix(transitions: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    minus_dv = transitions["minus_dVsh"].to_numpy(float)
    drop = transitions["shale_drop_frac"].to_numpy(float)
    logr = transitions["log_prev_over_cur"].to_numpy(float)
    prev = transitions["prev_Vsh"].to_numpy(float)
    cur = transitions["Vsh"].to_numpy(float)
    feats = {
        "minus_dVsh": minus_dv,
        "shale_drop_frac": drop,
        "log_prev_over_cur": logr,
        "minus_dVsh_x_prevVsh": minus_dv * prev,
        "minus_dVsh_x_curVsh": minus_dv * cur,
        "minus_dVsh_x_abs": minus_dv * np.abs(minus_dv),
        "drop_x_abs": drop * np.abs(drop),
        "logr_x_abs": logr * np.abs(logr),
    }
    names = list(feats)
    x = np.column_stack([feats[n] for n in names]).astype(float)
    return x, names


def fit_zero_intercept_ridge(x: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(y) & np.all(np.isfinite(x), axis=1)
    x_m = x[m]
    y_m = y[m]
    scale = np.nanstd(x_m, axis=0)
    scale[~np.isfinite(scale) | (scale < 1e-12)] = 1.0
    xs = x_m / scale
    eye = np.eye(xs.shape[1])
    coef_scaled = np.linalg.solve(xs.T @ xs + float(alpha) * eye, xs.T @ y_m)
    coef = coef_scaled / scale
    pred = np.full(len(y), np.nan, dtype=float)
    pred[m] = x_m @ coef
    return coef, pred, scale


def fit_one_feature_zero_intercept(x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    denom = float(np.sum(x[m] * x[m]))
    beta = float(np.sum(x[m] * y[m]) / denom) if denom > 1e-18 else 0.0
    pred = beta * x
    return beta, pred


def reconstruct(events: pd.DataFrame, pred_rates: np.ndarray) -> np.ndarray:
    true = events["TVT"].to_numpy(float)
    pred = np.full(len(events), np.nan, dtype=float)
    if len(events) == 0:
        return pred
    pred[0] = true[0]
    for i in range(len(pred_rates)):
        if i + 1 >= len(pred):
            break
        rate = float(pred_rates[i]) if np.isfinite(pred_rates[i]) else 0.0
        pred[i + 1] = pred[i] * (1.0 + rate)
    return pred


def plot_well(
    well: str,
    events: pd.DataFrame,
    transitions: pd.DataFrame,
    pred_drop: np.ndarray,
    pred_ridge: np.ndarray,
    pred_true_rate: np.ndarray,
    out_dir: Path,
) -> Path:
    md = events["MD"].to_numpy(float)
    true = events["TVT"].to_numpy(float)
    anchor = np.full_like(true, true[0])
    fig, axes = plt.subplots(4, 1, figsize=(15, 11), sharex=True)

    ax = axes[0]
    ax.plot(md, true, color="black", lw=1.2, marker="o", ms=2.5, label="TVT true at events")
    ax.plot(md, anchor, color="tab:green", lw=1.0, label="anchor")
    ax.plot(md, pred_drop, color="tab:orange", lw=1.0, marker=".", label="recon beta*shale_drop")
    ax.plot(md, pred_ridge, color="tab:red", lw=1.0, marker=".", label="recon ridge f(Vprev,Vcur)")
    ax.set_ylabel("TVT")
    ax.set_title(f"{well}: oracle multiplicative relative-rate reconstruction")
    ax.legend(loc="best", ncol=4, fontsize=8)
    ax.grid(alpha=0.18)

    ax = axes[1]
    ax.plot(md, true - true[0], color="black", lw=1.2, label="TVT-anchor")
    ax.plot(md, pred_drop - true[0], color="tab:orange", lw=1.0, label="drop model")
    ax.plot(md, pred_ridge - true[0], color="tab:red", lw=1.0, label="ridge model")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_ylabel("TVT-anchor")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[2]
    ax.plot(md, events["Vsh"], color="black", lw=1.0, marker="o", ms=2.5, label="event Vsh")
    peaks = events.loc[events["event_type"].eq("peak")]
    troughs = events.loc[events["event_type"].eq("trough")]
    ax.scatter(peaks["MD"], peaks["Vsh"], color="tab:red", s=22, label="peak", zorder=3)
    ax.scatter(troughs["MD"], troughs["Vsh"], color="tab:blue", s=22, label="trough", zorder=3)
    ax.set_ylabel("Vsh")
    ax.legend(loc="best")
    ax.grid(alpha=0.18)

    ax = axes[3]
    mid = 0.5 * (transitions["prev_MD"].to_numpy(float) + transitions["MD"].to_numpy(float))
    ax.plot(mid, 10000.0 * transitions["relative_rate"], color="black", lw=1.0, marker="o", ms=2.2, label="true rate *10000")
    ax.plot(mid, 10000.0 * pred_true_rate, color="tab:red", lw=0.9, label="ridge predicted rate *10000")
    ax.plot(mid, 100.0 * transitions["shale_drop_frac"], color="tab:orange", lw=0.9, alpha=0.8, label="shale drop %")
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_ylabel("transition rate")
    ax.set_xlabel("MD")
    ax.legend(loc="best", ncol=3, fontsize=8)
    ax.grid(alpha=0.18)

    fig.tight_layout()
    out = out_dir / f"{well}_oracle_relative_rate_reconstruction.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def analyze_well(events_path: Path, trans_path: Path, cfg: CFG, out_dir: Path) -> tuple[dict[str, Any], Path | None]:
    well = events_path.name.replace("_dense_events.csv", "")
    events = pd.read_csv(events_path)
    transitions = pd.read_csv(trans_path)
    if len(events) < 3 or len(transitions) < 2:
        return {"well": well, "status": "too_few_events"}, None
    y = transitions["relative_rate"].to_numpy(float)
    beta, pred_rate_drop = fit_one_feature_zero_intercept(transitions["shale_drop_frac"].to_numpy(float), y)
    x, names = feature_matrix(transitions)
    coef, pred_rate_ridge, _ = fit_zero_intercept_ridge(x, y, float(cfg.ridge_alpha))
    pred_drop = reconstruct(events, pred_rate_drop)
    pred_ridge = reconstruct(events, pred_rate_ridge)
    true_rate_recon = reconstruct(events, y)
    true = events["TVT"].to_numpy(float)
    anchor = np.full_like(true, true[0])
    fig = plot_well(well, events, transitions, pred_drop, pred_ridge, pred_rate_ridge, out_dir)
    row: dict[str, Any] = {
        "well": well,
        "status": "ok",
        "n_events": int(len(events)),
        "n_transitions": int(len(transitions)),
        "anchor_event_rmse": rmse(anchor, true),
        "drop_model_event_rmse": rmse(pred_drop, true),
        "ridge_model_event_rmse": rmse(pred_ridge, true),
        "true_rate_recon_rmse": rmse(true_rate_recon, true),
        "drop_beta": beta,
        "corr_drop_rate": float(np.corrcoef(transitions["shale_drop_frac"], y)[0, 1]),
        "corr_ridge_rate": float(np.corrcoef(pred_rate_ridge[np.isfinite(pred_rate_ridge)], y[np.isfinite(pred_rate_ridge)])[0, 1]),
    }
    for name, value in zip(names, coef):
        row[f"coef_{name}"] = float(value)
    return row, fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense-dir", default=CFG.dense_dir)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--ridge-alpha", type=float, default=CFG.ridge_alpha)
    args = parser.parse_args()
    cfg = CFG(dense_dir=args.dense_dir, out_dir=args.out_dir, ridge_alpha=args.ridge_alpha)
    dense_dir = Path(cfg.dense_dir)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    rows = []
    figs = []
    for events_path in sorted(dense_dir.glob("*_dense_events.csv")):
        if events_path.name.startswith("all_"):
            continue
        well = events_path.name.replace("_dense_events.csv", "")
        trans_path = dense_dir / f"{well}_dense_relative_rate_transitions.csv"
        if not trans_path.exists():
            continue
        row, fig = analyze_well(events_path, trans_path, cfg, out_dir)
        rows.append(row)
        if fig is not None:
            figs.append(fig)
        print(f"[rate-oracle] {well}")
        print(pd.Series(row).to_string())
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "relative_rate_oracle_summary.csv", index=False)
    report = [
        "# Vsh Relative Rate Oracle",
        "",
        "```csv",
        summary.to_csv(index=False),
        "```",
        "",
        "## Figures",
    ]
    report += [f"- `{p.as_posix()}`" for p in figs]
    (out_dir / "relative_rate_oracle_report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"[rate-oracle] wrote {out_dir}")


if __name__ == "__main__":
    main()
