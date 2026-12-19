#!/usr/bin/env python3
"""Calibrate conservative shrinkage of structural kriging predictions.

The current best TVT+Z structural kriging run shows that the deterministic drift
is slightly better than adding the kriged residual.  This script evaluates
post-hoc shrinkage around H0:

    pred_alpha = H0 + alpha * (candidate - H0)

for candidate in {drift, krig}.  It is an audit/calibration tool to understand
whether the structural correction is too strong or too weak globally and by
regime.
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_structural_kriging_oof import KrigingConfig, predict_well

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"


@dataclass
class Config:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/structural_kriging_shrinkage_calibration"
    kriging_config: str = "outputs/structural_kriging_blend_tail_clip003_full/config.json"
    jobs: int = 24
    stride: int = 4
    max_wells: int = 0
    alphas: str = "0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2"
    plot_examples: int = 16
    seed: int = 0


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if int(m.sum()) else float("nan")


def classify_regime(true_tvt: np.ndarray, anchor_tvt: float) -> str:
    delta = np.asarray(true_tvt, dtype=float) - float(anchor_tvt)
    delta = delta[np.isfinite(delta)]
    if len(delta) == 0:
        return "unknown"
    abs_p95 = float(np.percentile(np.abs(delta), 95))
    d_range = float(np.max(delta) - np.min(delta))
    grad = np.diff(delta)
    grad = grad[np.abs(grad) > 0.25]
    turns = int(np.sum(np.sign(grad[1:]) != np.sign(grad[:-1]))) if len(grad) > 1 else 0
    slope = float(delta[-1] - delta[0])
    if abs_p95 <= 8.0:
        return "anchor_safe"
    if turns >= 3 and d_range >= 18.0:
        return "oscillating"
    if slope >= 12.0:
        return "drift_up"
    if slope <= -12.0:
        return "drift_down"
    return "dynamic_mixed"


def parse_alphas(text: str) -> np.ndarray:
    vals = [float(x.strip()) for x in str(text).split(",") if x.strip()]
    return np.asarray(vals, dtype=float)


def load_kriging_cfg(path: str, outer: Config) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = set(KrigingConfig.__dataclass_fields__.keys())
    raw = {k: v for k, v in raw.items() if k in allowed}
    raw["data_dir"] = outer.data_dir
    raw["stride"] = outer.stride
    return asdict(KrigingConfig(**raw))


def process_well(well: str, cfg_dict: dict, krig_cfg: dict) -> tuple[str, dict | None, str | None]:
    cfg = Config(**cfg_dict)
    try:
        r = predict_well(well, krig_cfg)
        true = np.asarray(r["_true"], dtype=float)
        hold = np.asarray(r["_hold"], dtype=float)
        drift = np.asarray(r["_drift"], dtype=float)
        krig = np.asarray(r["_krig"], dtype=float)
        out = {
            "well": well,
            "regime": classify_regime(true, float(r["anchor_tvt"])),
            "n_eval": int(len(true)),
            "anchor_tvt": float(r["anchor_tvt"]),
            "rmse_hold": rmse(hold, true),
            "rmse_drift": rmse(drift, true),
            "rmse_krig": rmse(krig, true),
            "_md": np.asarray(r["_md"], dtype=np.float32),
            "_true": true.astype(np.float32),
            "_hold": hold.astype(np.float32),
            "_drift": drift.astype(np.float32),
            "_krig": krig.astype(np.float32),
        }
        for alpha in parse_alphas(cfg.alphas):
            for name, base in [("drift", drift), ("krig", krig)]:
                pred = hold + float(alpha) * (base - hold)
                key = f"{name}_a{alpha:g}".replace(".", "p")
                out[f"rmse_{key}"] = rmse(pred, true)
                out[f"_pred_{key}"] = pred.astype(np.float32)
        return well, out, None
    except Exception:
        return well, None, traceback.format_exc()


def write_report(results: list[dict], errors: dict[str, str], cfg: Config, out_dir: Path) -> pd.DataFrame:
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "shrinkage_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    rmse_cols = [c for c in meta.columns if c.startswith("rmse_")]
    summary_rows = []
    for col in rmse_cols:
        summary_rows.append(
            {
                "model": col.removeprefix("rmse_"),
                "median": float(meta[col].median()),
                "mean": float(meta[col].mean()),
                "p90": float(meta[col].quantile(0.90)),
                "p95": float(meta[col].quantile(0.95)),
                "wins_vs_hold": int((meta[col] < meta["rmse_hold"]).sum()),
                "wins_vs_krig": int((meta[col] < meta["rmse_krig"]).sum()),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(["median", "mean"])
    summary.to_csv(out_dir / "model_summary.csv", index=False)
    lines = [f"# Structural Kriging Shrinkage Calibration - {len(results)} wells", ""]
    lines.append(summary.head(20).round(3).to_string(index=False))
    lines.append("")
    best = str(summary.iloc[0]["model"]) if not summary.empty else ""
    if best:
        lines.append(f"Best by median: `{best}`")
        cols = ["rmse_hold", "rmse_drift", "rmse_krig", f"rmse_{best}"]
        cols = [c for c in cols if c in meta.columns]
        lines.append("")
        lines.append("## Best by regime")
        lines.append(meta.groupby("regime")[cols].agg(["count", "median", "mean"]).round(3).to_string())
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    config_summary = {**asdict(cfg), "n_wells": int(len(results)), "n_errors": int(len(errors)), "best_model": best}
    if not summary.empty:
        config_summary["best_median"] = float(summary.iloc[0]["median"])
        config_summary["best_mean"] = float(summary.iloc[0]["mean"])
    (out_dir / "summary.json").write_text(json.dumps(config_summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return summary


def plot_results(results: list[dict], summary: pd.DataFrame, cfg: Config, out_dir: Path) -> None:
    if not results or summary.empty:
        return
    fig_dir = out_dir / "examples"
    fig_dir.mkdir(parents=True, exist_ok=True)
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    top = summary.head(12)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(top["model"], top["median"], marker="o", label="median")
    ax.plot(top["model"], top["mean"], marker="o", label="mean")
    ax.set_ylabel("per-well RMSE")
    ax.set_title("Top shrinkage variants")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "top_shrinkage_variants.png", dpi=150)
    plt.close(fig)

    best = str(summary.iloc[0]["model"])
    rng = np.random.default_rng(cfg.seed)
    improves = sorted(results, key=lambda r: r["rmse_krig"] - r.get(f"rmse_{best}", r["rmse_krig"]), reverse=True)
    picks = improves[: max(4, cfg.plot_examples // 2)]
    remaining = [r for r in results if r not in picks]
    if remaining and len(picks) < cfg.plot_examples:
        picks += list(rng.choice(remaining, size=min(len(remaining), cfg.plot_examples - len(picks)), replace=False))
    seen: set[str] = set()
    for r in picks[: cfg.plot_examples]:
        if r["well"] in seen:
            continue
        seen.add(r["well"])
        fig, ax = plt.subplots(figsize=(13, 4.8))
        ax.plot(r["_md"], r["_true"], color="black", lw=1.3, label="true")
        ax.plot(r["_md"], r["_hold"], color="0.55", lw=0.9, label="H0")
        ax.plot(r["_md"], r["_drift"], color="tab:orange", lw=1.0, label="drift")
        ax.plot(r["_md"], r["_krig"], color="tab:red", lw=1.0, label="krig")
        pred_key = f"_pred_{best}"
        if pred_key in r:
            ax.plot(r["_md"], r[pred_key], color="tab:green", lw=1.1, label=best)
        ax.set_title(
            f"{r['well']} {r['regime']} | H0={r['rmse_hold']:.2f} krig={r['rmse_krig']:.2f} {best}={r.get(f'rmse_{best}', np.nan):.2f}"
        )
        ax.set_xlabel("MD")
        ax.set_ylabel("TVT")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{r['well']}_{r['regime']}_{best}.png", dpi=150)
        plt.close(fig)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    krig_cfg = load_kriging_cfg(cfg.kriging_config, cfg)
    wells = sorted(os.path.basename(f).split("__")[0] for f in os.listdir(cfg.data_dir) if f.endswith("__horizontal_well.csv"))
    if cfg.max_wells > 0:
        wells = wells[: cfg.max_wells]
    results: list[dict] = []
    errors: dict[str, str] = {}
    cfg_dict = asdict(cfg)
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_well, w, cfg_dict, krig_cfg): w for w in wells}
        for i, fut in enumerate(as_completed(futs), 1):
            w, r, err = fut.result()
            if err:
                errors[w] = err
            elif r is not None:
                results.append(r)
            if i % 100 == 0:
                print(f"[shrink-krig] {i}/{len(wells)} done results={len(results)} errors={len(errors)}", flush=True)
    summary = write_report(results, errors, cfg, out_dir)
    plot_results(results, summary, cfg, out_dir)
    print(f"[shrink-krig] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--kriging-config", default=Config.kriging_config)
    p.add_argument("--jobs", type=int, default=Config.jobs)
    p.add_argument("--stride", type=int, default=Config.stride)
    p.add_argument("--max-wells", type=int, default=Config.max_wells)
    p.add_argument("--alphas", default=Config.alphas)
    p.add_argument("--plot-examples", type=int, default=Config.plot_examples)
    p.add_argument("--seed", type=int, default=Config.seed)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
