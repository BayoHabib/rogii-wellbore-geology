#!/usr/bin/env python3
"""Run the TVT hypothesis bundle on real NPZ wells in parallel.

The original `tvt_hypothesis_lab` was built on synthetic cases.  This script is
the real-data adapter:

- build HorizontalWell / TypeWell objects from `data/npz/rogii/train/*.npz`;
- keep `TVT_true` only for evaluation;
- expose only `TVT_input` prefix to the models;
- optionally downsample MD and Typewell axes so the Viterbi hypotheses are
  tractable on real wells;
- parallelize by well.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tvt_hypothesis_lab"))

from tvt_lab import (  # noqa: E402
    HorizontalWell,
    ModelInputs,
    Prediction,
    TypeWell,
    evaluate_prediction,
    make_model_inputs,
    predict_anchor_constant,
    predict_anchor_trend,
    predict_geometry_affine,
    predict_viterbi_first_order,
    predict_viterbi_second_order,
)


@dataclass
class Config:
    data_dir: str = "data/npz/rogii/train"
    out_dir: str = "outputs/tvt_hypothesis_bundle_real"
    jobs: int = 8
    max_wells: int = 0
    md_stride: int = 4
    typewell_step_ft: float = 2.0
    models: str = "H0,H1,H2,H3,H3w,H4,H5,H6"
    window: int = 15
    max_step: int = 3
    plot_examples: int = 16
    seed: int = 0


def finite_fill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(x)
    if ok.all():
        return x
    if ok.sum() == 0:
        return np.zeros_like(x, dtype=float)
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])


def resample_typewell(tvt: np.ndarray, gr: np.ndarray, step_ft: float) -> tuple[np.ndarray, np.ndarray]:
    tvt = np.asarray(tvt, dtype=float)
    gr = finite_fill(np.asarray(gr, dtype=float))
    ok = np.isfinite(tvt) & np.isfinite(gr)
    tvt = tvt[ok]
    gr = gr[ok]
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    keep = np.r_[True, np.diff(tvt) > 1e-6]
    tvt = tvt[keep]
    gr = gr[keep]
    if step_ft and step_ft > 0:
        grid = np.arange(tvt[0], tvt[-1] + 0.5 * step_ft, float(step_ft))
        gr = np.interp(grid, tvt, gr)
        tvt = grid
    return tvt.astype(float), gr.astype(float)


def decimated_indices(n: int, anchor_idx: int, stride: int) -> np.ndarray:
    stride = max(1, int(stride))
    idx = np.arange(0, n, stride, dtype=int)
    idx = np.unique(np.r_[idx, anchor_idx, n - 1])
    idx.sort()
    return idx


def load_case(path: Path, cfg: Config) -> tuple[HorizontalWell, TypeWell]:
    with np.load(path) as zf:
        well_id = str(zf["well_id"]) if "well_id" in zf.files else path.stem
        md_all = np.asarray(zf["h_MD"], dtype=float)
        tvt_input_all = np.asarray(zf["h_TVT_input"], dtype=float)
        visible_all = np.asarray(zf["h_visible_mask"], dtype=bool) & np.isfinite(tvt_input_all)
        if visible_all.sum() < 20:
            raise ValueError("not enough visible TVT_input samples")
        anchor_idx = int(np.flatnonzero(visible_all)[-1])
        idx = decimated_indices(len(md_all), anchor_idx, cfg.md_stride)

        md = md_all[idx]
        x = np.asarray(zf["h_X"], dtype=float)[idx]
        y = np.asarray(zf["h_Y"], dtype=float)[idx]
        z = np.asarray(zf["h_Z"], dtype=float)[idx]
        gr = finite_fill(np.asarray(zf["h_GR"], dtype=float))[idx]
        tvt_true = np.asarray(zf["h_TVT"], dtype=float)[idx]
        tvt_input = np.asarray(zf["h_TVT_input"], dtype=float)[idx]
        observed = np.asarray(zf["h_visible_mask"], dtype=bool)[idx] & np.isfinite(tvt_input)

        # Enforce the bundle invariant: TVT_input is a finite prefix, then NaN.
        obs_idx = np.flatnonzero(observed)
        if len(obs_idx) == 0:
            raise ValueError("empty observed prefix after decimation")
        last_obs = int(obs_idx[-1])
        observed = np.arange(len(idx)) <= last_obs
        tvt_input = tvt_input.copy()
        tvt_input[~observed] = np.nan
        if np.any(~np.isfinite(tvt_true)):
            raise ValueError("TVT_true contains non-finite values")

        tw_tvt, tw_gr = resample_typewell(zf["t_TVT"], zf["t_GR"], cfg.typewell_step_ft)
        well = HorizontalWell(md, x, y, z, gr, tvt_true, tvt_input, observed, name=well_id)
        typewell = TypeWell(tw_tvt, tw_gr, name=f"{well_id}_typewell")
        return well, typewell


def model_registry(cfg: Config) -> dict[str, Callable[[ModelInputs], Prediction]]:
    return {
        "H0": predict_anchor_constant,
        "H1": predict_anchor_trend,
        "H2": predict_geometry_affine,
        "H3": lambda inp: predict_viterbi_first_order(inp, windowed=False, max_step=cfg.max_step),
        "H3w": lambda inp: predict_viterbi_first_order(inp, windowed=True, window=cfg.window, max_step=cfg.max_step),
        "H4": lambda inp: predict_viterbi_second_order(inp, window=cfg.window, regular_max_step=cfg.max_step),
        "H5": lambda inp: predict_viterbi_second_order(
            inp, window=cfg.window, regular_max_step=cfg.max_step, allow_sparse_jumps=True
        ),
        "H6": lambda inp: predict_viterbi_second_order(
            inp,
            window=cfg.window,
            regular_max_step=cfg.max_step,
            allow_sparse_jumps=True,
            adapted_typewell=True,
            use_geometry_prior=True,
            use_transition_cues=True,
        ),
    }


def gr_read_metrics(inputs: ModelInputs, pred: Prediction, truth_mask: np.ndarray) -> dict[str, float]:
    tvt = np.asarray(pred.tvt, dtype=float)
    tw = inputs.typewell
    gr_pred = np.interp(tvt, tw.tvt, tw.gr, left=np.nan, right=np.nan)
    h = np.asarray(inputs.gr, dtype=float)
    ok = np.asarray(truth_mask, dtype=bool) & np.isfinite(gr_pred) & np.isfinite(h)
    if ok.sum() < 8:
        return {"gr_z_rmse": float("nan"), "gr_corr": float("nan")}
    hz = robust_z(h[ok])
    pz = robust_z(gr_pred[ok])
    den = float(np.sqrt(np.sum((hz - hz.mean()) ** 2) * np.sum((pz - pz.mean()) ** 2)))
    corr = float(np.sum((hz - hz.mean()) * (pz - pz.mean())) / den) if den > 1e-12 else float("nan")
    return {"gr_z_rmse": float(np.sqrt(np.mean((hz - pz) ** 2))), "gr_corr": corr}


def robust_z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    med = float(np.nanmedian(x))
    mad = float(np.nanmedian(np.abs(x - med)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.nanstd(x))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return (x - med) / scale


def process_file(path: str, cfg_dict: dict) -> tuple[str, list[dict], dict[str, np.ndarray] | None, str | None]:
    cfg = Config(**cfg_dict)
    well_name = Path(path).stem
    try:
        well, typewell = load_case(Path(path), cfg)
        inputs = make_model_inputs(well, typewell)
        hidden = ~well.observed_mask
        registry = model_registry(cfg)
        selected = [m.strip() for m in cfg.models.split(",") if m.strip()]
        rows = []
        preds_for_plot: dict[str, np.ndarray] = {}
        for key in selected:
            if key not in registry:
                raise ValueError(f"unknown model {key!r}")
            pred = registry[key](inputs)
            metrics = evaluate_prediction(well, pred)
            metrics.update(gr_read_metrics(inputs, pred, hidden))
            metrics["model_key"] = key
            metrics["well"] = well.name
            metrics["n_samples"] = int(len(well.md))
            metrics["n_typewell"] = int(len(typewell.tvt))
            metrics["anchor_md"] = float(well.md[well.anchor_index])
            rows.append(metrics)
            preds_for_plot[key] = np.asarray(pred.tvt, dtype=np.float32)
        plot_case = {
            "well": well.name,
            "md": well.md.astype(np.float32),
            "true": well.tvt_true.astype(np.float32),
            "input": well.tvt_input.astype(np.float32),
            "observed": well.observed_mask,
            "gr": well.gr.astype(np.float32),
            "preds": preds_for_plot,
        }
        return well.name, rows, plot_case, None
    except Exception:
        return well_name, [], None, traceback.format_exc()


def summarize(rows: pd.DataFrame, out_dir: Path, cfg: Config, errors: dict[str, str]) -> None:
    rows.to_csv(out_dir / "real_hypothesis_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    lines = [f"# TVT Hypothesis Bundle On Real Wells - {rows['well'].nunique() if not rows.empty else 0} wells", ""]
    if not rows.empty:
        summary = (
            rows.groupby(["model_key", "model"])
            .agg(
                n=("well", "count"),
                median_rmse=("rmse_future", "median"),
                mean_rmse=("rmse_future", "mean"),
                worst_rmse=("rmse_future", "max"),
                median_endpoint=("endpoint_error", "median"),
                median_velocity_rmse=("velocity_rmse", "median"),
                mean_sign_accuracy=("velocity_sign_accuracy", "mean"),
                median_anchor_discontinuity=("anchor_discontinuity", "median"),
                median_gr_corr=("gr_corr", "median"),
                median_gr_z_rmse=("gr_z_rmse", "median"),
            )
            .reset_index()
            .sort_values(["median_rmse", "worst_rmse"])
        )
        summary.to_csv(out_dir / "model_summary.csv", index=False)
        lines += [
            "```",
            f"{'key':6}{'model':32}{'med_rmse':>10}{'mean':>10}{'worst':>10}{'sign':>9}{'grcorr':>9}",
        ]
        for _, r in summary.iterrows():
            lines.append(
                f"{r['model_key']:6}{str(r['model'])[:31]:32}"
                f"{r['median_rmse']:>10.2f}{r['mean_rmse']:>10.2f}{r['worst_rmse']:>10.2f}"
                f"{r['mean_sign_accuracy']:>9.3f}{r['median_gr_corr']:>9.3f}"
            )
        lines += ["```", ""]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def plot_case(case: dict, out_path: Path, models: list[str]) -> None:
    md = case["md"]
    obs = case["observed"]
    fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True, constrained_layout=True)
    axes[0].plot(md, case["true"], color="black", lw=1.4, label="TVT true")
    axes[0].plot(md[obs], case["input"][obs], color="tab:green", lw=1.0, label="TVT input")
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(models))))
    for c, key in zip(colors, models):
        if key in case["preds"]:
            axes[0].plot(md, case["preds"][key], color=c, lw=0.9, label=key)
    axes[0].set_ylabel("TVT")
    axes[0].legend(loc="best", fontsize=8, ncol=2)
    axes[1].plot(md, case["gr"], color="0.25", lw=0.7, label="GR")
    axes[1].fill_between(md, np.nanmin(case["gr"]), np.nanmax(case["gr"]), where=obs, color="tab:green", alpha=0.08)
    axes[1].set_ylabel("GR")
    axes[1].set_xlabel("MD")
    axes[1].legend(loc="best", fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(str(case["well"]))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = sorted(str(p) for p in Path(cfg.data_dir).glob("*.npz"))
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]
    cfg_dict = asdict(cfg)
    all_rows: list[dict] = []
    cases: list[dict] = []
    errors: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_file, p, cfg_dict): p for p in paths}
        for i, fut in enumerate(as_completed(futs), 1):
            well, rows, case, err = fut.result()
            if err:
                errors[well] = err
            else:
                all_rows.extend(rows)
                if case is not None:
                    cases.append(case)
            if i % 50 == 0:
                print(f"[hyp-real] {i}/{len(paths)} done rows={len(all_rows)} errors={len(errors)}", flush=True)
    df = pd.DataFrame(all_rows)
    summarize(df, out_dir, cfg, errors)
    if cfg.plot_examples > 0 and cases:
        plot_dir = out_dir / "examples"
        plot_dir.mkdir(parents=True, exist_ok=True)
        selected = [m.strip() for m in cfg.models.split(",") if m.strip()]
        # Plot cases with large spread between models plus a few deterministic early cases.
        metric = df.pivot_table(index="well", columns="model_key", values="rmse_future", aggfunc="first") if not df.empty else pd.DataFrame()
        spread = metric.max(axis=1) - metric.min(axis=1) if not metric.empty else pd.Series(dtype=float)
        order = list(spread.sort_values(ascending=False).index[: cfg.plot_examples])
        case_map = {c["well"]: c for c in cases}
        for well in order:
            if well in case_map:
                plot_case(case_map[well], plot_dir / f"{well}_hypothesis_bundle_real.png", selected)
    print(f"[hyp-real] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    for k, v in asdict(Config()).items():
        arg = "--" + k.replace("_", "-")
        if isinstance(v, int):
            p.add_argument(arg, type=int, default=v)
        elif isinstance(v, float):
            p.add_argument(arg, type=float, default=v)
        else:
            p.add_argument(arg, default=v)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
