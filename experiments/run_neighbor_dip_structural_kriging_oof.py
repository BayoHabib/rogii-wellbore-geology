#!/usr/bin/env python3
"""OOF structural kriging using true dip/structural trend from neighboring wells.

For a target well, the hidden suffix is never used.  The regional drift is built
from other wells only:

    A = TVT + Z
    delta_A_neighbor(t) = A_neighbor(MD_anchor + t) - A_neighbor(anchor)

Neighbor delta_A curves are averaged by spatial proximity and used as the target
drift.  The target visible prefix can then krige residuals around this drift.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_anchor_residual_kriging_oof import classify_regime, finite_tail_indices, rmse
from run_structural_kriging_oof import KrigingConfig, krige_residual, scaled_coords

DATA_DEFAULT = "data/raw/rogii-wellbore-geology-prediction/train"
DIST_EDGES = [(0, 50), (50, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 1e9)]
_CASES: list[dict[str, Any]] = []
_CFG: "NeighborDipConfig | None" = None


@dataclass
class NeighborDipConfig:
    data_dir: str = DATA_DEFAULT
    out_dir: str = "outputs/neighbor_dip_structural_kriging_oof"
    jobs: int = 24
    stride: int = 4
    max_wells: int = 0
    max_visible: int = 256
    tail_ft: float = 800.0
    k_neighbors: int = 32
    range_xy: float = 6000.0
    range_z: float = 500.0
    range_tvt: float = 250.0
    weight_power: float = 2.0
    rate_clip: float = 0.0
    delta_clip: float = 120.0
    blend_ft: float = 1200.0
    blend_power: float = 1.0
    coord_mode: str = "mdz"
    kriging_mode: str = "simple"
    kernel: str = "exp"
    range_md: float = 800.0
    range_krig_z: float = 120.0
    nugget: float = 1.0
    residual_scale_floor: float = 1.0
    residual_gain: float = 1.0
    plot_examples: int = 16
    seed: int = 0


def load_case(path: Path) -> dict[str, Any] | None:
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
    if visible.sum() < 20:
        return None
    anchor_idx = int(np.flatnonzero(visible)[-1])
    if ((~visible) & (np.arange(len(md)) > anchor_idx) & np.isfinite(tvt)).sum() < 50:
        return None
    a_true = tvt + z
    anchor_a_true = float(a_true[anchor_idx])
    rel_md = md - float(md[anchor_idx])
    delta_a = a_true - anchor_a_true
    return {
        "well": path.name.split("__")[0],
        "md": md.astype(np.float32),
        "x": x.astype(np.float32),
        "y": y.astype(np.float32),
        "z": z.astype(np.float32),
        "tvt": tvt.astype(np.float32),
        "tvt_input": tvt_input.astype(np.float32),
        "visible": visible,
        "anchor_idx": anchor_idx,
        "anchor_md": float(md[anchor_idx]),
        "anchor_x": float(x[anchor_idx]),
        "anchor_y": float(y[anchor_idx]),
        "anchor_z": float(z[anchor_idx]),
        "anchor_tvt": float(tvt_input[anchor_idx]),
        "anchor_a": float(tvt_input[anchor_idx] + z[anchor_idx]),
        "rel_md": rel_md.astype(np.float32),
        "delta_a": delta_a.astype(np.float32),
    }


def load_cases(data_dir: Path, max_wells: int) -> list[dict[str, Any]]:
    files = sorted(data_dir.glob("*__horizontal_well.csv"))
    if int(max_wells) > 0:
        files = files[: int(max_wells)]
    cases = []
    for p in files:
        c = load_case(p)
        if c is not None:
            cases.append(c)
    return cases


def init_worker(cases: list[dict[str, Any]], cfg_dict: dict[str, Any]) -> None:
    global _CASES, _CFG
    _CASES = cases
    _CFG = NeighborDipConfig(**cfg_dict)


def interp_delta(case: dict[str, Any], rel_md_query: np.ndarray, delta_clip: float) -> np.ndarray:
    rel = np.asarray(case["rel_md"], dtype=float)
    delta = np.asarray(case["delta_a"], dtype=float)
    order = np.argsort(rel)
    rel = rel[order]
    delta = delta[order]
    keep = np.r_[True, np.diff(rel) > 1e-9]
    out = np.interp(rel_md_query, rel[keep], delta[keep], left=delta[keep][0], right=delta[keep][-1])
    if delta_clip and delta_clip > 0:
        out = np.clip(out, -float(delta_clip), float(delta_clip))
    return out.astype(float)


def neighbor_weights(target: dict[str, Any], cases: list[dict[str, Any]], cfg: NeighborDipConfig) -> list[tuple[dict[str, Any], float, float]]:
    rows = []
    for c in cases:
        if c["well"] == target["well"]:
            continue
        dxy = np.hypot(float(c["anchor_x"]) - float(target["anchor_x"]), float(c["anchor_y"]) - float(target["anchor_y"])) / max(float(cfg.range_xy), 1e-6)
        dz = (float(c["anchor_z"]) - float(target["anchor_z"])) / max(float(cfg.range_z), 1e-6)
        dtvt = (float(c["anchor_tvt"]) - float(target["anchor_tvt"])) / max(float(cfg.range_tvt), 1e-6)
        d = float(np.sqrt(dxy * dxy + dz * dz + dtvt * dtvt))
        rows.append((c, d))
    rows.sort(key=lambda x: x[1])
    rows = rows[: max(1, int(cfg.k_neighbors))]
    w = np.array([np.exp(-np.power(r[1], max(float(cfg.weight_power), 1e-6))) for r in rows], dtype=float)
    if not np.isfinite(w).any() or float(w.sum()) <= 1e-12:
        w = np.ones(len(rows), dtype=float)
    w = w / float(w.sum())
    return [(rows[i][0], rows[i][1], float(w[i])) for i in range(len(rows))]


def neighbor_delta_curve(target: dict[str, Any], rel_md_query: np.ndarray, cases: list[dict[str, Any]], cfg: NeighborDipConfig) -> tuple[np.ndarray, float]:
    neigh = neighbor_weights(target, cases, cfg)
    vals = np.zeros(len(rel_md_query), dtype=float)
    mean_dist = 0.0
    for c, d, w in neigh:
        vals += w * interp_delta(c, rel_md_query, cfg.delta_clip)
        mean_dist += w * d
    if cfg.rate_clip and cfg.rate_clip > 0 and len(rel_md_query) > 2:
        # Enforce a maximum integrated apparent structural rate while preserving
        # the neighbor curve shape as much as possible.
        order = np.argsort(rel_md_query)
        t = np.asarray(rel_md_query, dtype=float)[order]
        y = vals[order]
        rate = np.gradient(y, t)
        rate = np.clip(rate, -float(cfg.rate_clip), float(cfg.rate_clip))
        y2 = np.zeros_like(y)
        for i in range(1, len(y)):
            y2[i] = y2[i - 1] + 0.5 * (rate[i] + rate[i - 1]) * (t[i] - t[i - 1])
        y2 += float(np.interp(0.0, t, y, left=y[0], right=y[-1]))
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        vals = y2[inv]
    return vals, float(mean_dist)


def target_tail_dip(target: dict[str, Any], obs_idx: np.ndarray, eval_idx: np.ndarray) -> np.ndarray:
    md = np.asarray(target["md"], dtype=float)
    z = np.asarray(target["z"], dtype=float)
    tvt_input = np.asarray(target["tvt_input"], dtype=float)
    anchor_md = float(target["anchor_md"])
    anchor_a = float(target["anchor_a"])
    a_obs = tvt_input[obs_idx] + z[obs_idx]
    if len(obs_idx) >= 2:
        rate = float(np.polyfit(md[obs_idx] - anchor_md, a_obs, 1)[0])
    else:
        rate = 0.0
    return (anchor_a + rate * (md[eval_idx] - anchor_md) - z[eval_idx]).astype(float)


def predict_one(index: int) -> tuple[str, dict[str, Any] | None, str | None]:
    cfg = _CFG
    assert cfg is not None
    cases = _CASES
    target = cases[index]
    try:
        md = np.asarray(target["md"], dtype=float)
        x = np.asarray(target["x"], dtype=float)
        y = np.asarray(target["y"], dtype=float)
        z = np.asarray(target["z"], dtype=float)
        tvt = np.asarray(target["tvt"], dtype=float)
        tvt_input = np.asarray(target["tvt_input"], dtype=float)
        visible = np.asarray(target["visible"], dtype=bool)
        anchor_idx = int(target["anchor_idx"])
        eval_mask = (~visible) & np.isfinite(tvt) & (np.arange(len(md)) > anchor_idx)
        eval_idx = np.flatnonzero(eval_mask)[:: max(1, int(cfg.stride))]
        if len(eval_idx) < 20:
            return target["well"], None, "not enough eval"
        obs_idx = finite_tail_indices(md, visible, anchor_idx, cfg.tail_ft, cfg.max_visible)
        if len(obs_idx) < 8:
            return target["well"], None, "not enough obs"

        rel_eval = md[eval_idx] - float(target["anchor_md"])
        rel_obs = md[obs_idx] - float(target["anchor_md"])
        delta_eval, mean_neighbor_dist = neighbor_delta_curve(target, rel_eval, cases, cfg)
        delta_obs, _ = neighbor_delta_curve(target, rel_obs, cases, cfg)
        raw_neighbor_a_eval = float(target["anchor_a"]) + delta_eval
        raw_neighbor_a_obs = float(target["anchor_a"]) + delta_obs
        hold_a_eval = float(target["anchor_tvt"]) + z[eval_idx]
        hold_a_obs = float(target["anchor_tvt"]) + z[obs_idx]
        w_eval = np.exp(
            -np.power(
                np.maximum(rel_eval, 0.0) / max(float(cfg.blend_ft), 1e-6),
                max(float(cfg.blend_power), 1e-6),
            )
        )
        w_obs = np.exp(
            -np.power(
                np.maximum(rel_obs, 0.0) / max(float(cfg.blend_ft), 1e-6),
                max(float(cfg.blend_power), 1e-6),
            )
        )
        drift_a_eval = hold_a_eval + w_eval * (raw_neighbor_a_eval - hold_a_eval)
        drift_a_obs = hold_a_obs + w_obs * (raw_neighbor_a_obs - hold_a_obs)
        a_obs = tvt_input[obs_idx] + z[obs_idx]
        resid_obs = a_obs - drift_a_obs

        kcfg = KrigingConfig(
            coord_mode=cfg.coord_mode,
            kriging_mode=cfg.kriging_mode,
            kernel=cfg.kernel,
            range_md=cfg.range_md,
            range_z=cfg.range_krig_z,
            range_xy=cfg.range_xy,
            nugget=cfg.nugget,
            residual_scale_floor=cfg.residual_scale_floor,
            residual_gain=cfg.residual_gain,
        )
        obs_coord = scaled_coords(cfg.coord_mode, md[obs_idx], x[obs_idx], y[obs_idx], z[obs_idx], float(target["anchor_md"]), float(target["anchor_x"]), float(target["anchor_y"]), float(target["anchor_z"]), kcfg)
        eval_coord = scaled_coords(cfg.coord_mode, md[eval_idx], x[eval_idx], y[eval_idx], z[eval_idx], float(target["anchor_md"]), float(target["anchor_x"]), float(target["anchor_y"]), float(target["anchor_z"]), kcfg)
        krig_resid, krig_var = krige_residual(obs_coord, eval_coord, resid_obs, kcfg)
        krig_resid = np.asarray(krig_resid, dtype=float) * float(cfg.residual_gain)

        hold = np.full(len(eval_idx), float(target["anchor_tvt"]), dtype=float)
        tail = target_tail_dip(target, obs_idx, eval_idx)
        neighbor_raw = raw_neighbor_a_eval - z[eval_idx]
        neighbor = drift_a_eval - z[eval_idx]
        neighbor_krig = drift_a_eval + krig_resid - z[eval_idx]

        err_hold = hold - tvt[eval_idx]
        err_tail = tail - tvt[eval_idx]
        err_neighbor_raw = neighbor_raw - tvt[eval_idx]
        err_neighbor = neighbor - tvt[eval_idx]
        err_neighbor_krig = neighbor_krig - tvt[eval_idx]
        dist = rel_eval
        true_delta = tvt[eval_idx] - float(target["anchor_tvt"])
        out = {
            "well": target["well"],
            "regime": classify_regime(tvt[eval_idx], float(target["anchor_tvt"])),
            "n_eval": int(len(eval_idx)),
            "n_obs": int(len(obs_idx)),
            "anchor_md": float(target["anchor_md"]),
            "anchor_tvt": float(target["anchor_tvt"]),
            "mean_neighbor_dist": mean_neighbor_dist,
            "rmse_hold": rmse(err_hold),
            "rmse_tail_dip": rmse(err_tail),
            "rmse_neighbor_raw": rmse(err_neighbor_raw),
            "rmse_neighbor_dip": rmse(err_neighbor),
            "rmse_neighbor_dip_krig": rmse(err_neighbor_krig),
            "mean_krig_sigma": float(np.nanmean(np.sqrt(krig_var))) if np.any(np.isfinite(krig_var)) else float("nan"),
            "delta_abs_p95": float(np.nanpercentile(np.abs(true_delta), 95)),
            "delta_range": float(np.nanmax(true_delta) - np.nanmin(true_delta)),
            "_md": md[eval_idx].astype(np.float32),
            "_true": tvt[eval_idx].astype(np.float32),
            "_hold": hold.astype(np.float32),
            "_tail_dip": tail.astype(np.float32),
            "_neighbor_raw": neighbor_raw.astype(np.float32),
            "_neighbor_dip": neighbor.astype(np.float32),
            "_neighbor_dip_krig": neighbor_krig.astype(np.float32),
            "_dist": dist.astype(np.float32),
            "_err_hold": err_hold.astype(np.float32),
            "_err_tail_dip": err_tail.astype(np.float32),
            "_err_neighbor_raw": err_neighbor_raw.astype(np.float32),
            "_err_neighbor_dip": err_neighbor.astype(np.float32),
            "_err_neighbor_dip_krig": err_neighbor_krig.astype(np.float32),
        }
        return target["well"], out, None
    except Exception:
        return target["well"], None, traceback.format_exc()


def write_report(results: list[dict[str, Any]], errors: dict[str, str], cfg: NeighborDipConfig, out_dir: Path) -> None:
    names = ["hold", "tail_dip", "neighbor_raw", "neighbor_dip", "neighbor_dip_krig"]
    meta = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in results])
    meta.to_csv(out_dir / "well_metrics.csv", index=False)
    if errors:
        (out_dir / "errors.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    dist = np.concatenate([r["_dist"] for r in results]) if results else np.array([])
    errs = {n: np.concatenate([r[f"_err_{n}"] for r in results]) if results else np.array([]) for n in names}
    lines = [
        f"# Neighbor True-Dip Structural Kriging OOF - {len(results)} wells",
        "",
        "Regional drift uses `A=TVT+Z` delta curves from neighboring wells only.",
        "",
        "```",
        f"{'dist(ft)':14}{'n':>9}" + "".join(f"{n:>20}" for n in names),
    ]
    for lo, hi in DIST_EDGES:
        m = (dist >= lo) & (dist < hi)
        if int(m.sum()) == 0:
            continue
        lines.append(f"{f'{lo}-{hi:.0f}':14}{int(m.sum()):>9}" + "".join(f"{rmse(errs[n][m]):>20.2f}" for n in names))
    if len(dist):
        lines.append(f"{'GLOBAL':14}{len(dist):>9}" + "".join(f"{rmse(errs[n]):>20.2f}" for n in names))
    lines += ["```", ""]
    if not meta.empty:
        lines.append("per-well median: " + "  ".join(f"{n}={meta[f'rmse_{n}'].median():.2f}" for n in names))
        lines.append("per-well mean: " + "  ".join(f"{n}={meta[f'rmse_{n}'].mean():.2f}" for n in names))
        lines.append(f"neighbor_dip_krig<hold: {int((meta['rmse_neighbor_dip_krig'] < meta['rmse_hold']).sum())}/{len(meta)}")
        lines.append(f"neighbor_dip<hold: {int((meta['rmse_neighbor_dip'] < meta['rmse_hold']).sum())}/{len(meta)}")
        lines.append("")
        lines.append("## Regimes")
        for regime, g in meta.groupby("regime"):
            lines.append(
                f"- {regime}: n={len(g)} "
                + " ".join(f"{n}={g[f'rmse_{n}'].median():.2f}" for n in names)
                + f" win={int((g['rmse_neighbor_dip_krig'] < g['rmse_hold']).sum())}/{len(g)}"
            )
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {**asdict(cfg), "n_wells": int(len(results)), "n_errors": int(len(errors))}
    if not meta.empty:
        for n in names:
            summary[f"median_rmse_{n}"] = float(meta[f"rmse_{n}"].median())
            summary[f"mean_rmse_{n}"] = float(meta[f"rmse_{n}"].mean())
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


def plot_examples(results: list[dict[str, Any]], out_dir: Path, n: int, seed: int) -> None:
    if n <= 0 or not results:
        return
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(parents=True, exist_ok=True)
    picks: list[dict[str, Any]] = []
    for regime in ["anchor_safe", "dynamic_mixed", "drift_up", "drift_down", "oscillating"]:
        sub = [r for r in results if r["regime"] == regime]
        if not sub:
            continue
        sub = sorted(sub, key=lambda r: r["rmse_hold"] - r["rmse_neighbor_dip_krig"], reverse=True)
        picks.extend(sub[: max(1, n // 5)])
        picks.extend(sub[-1:])
    seen = set()
    for r in picks[:n]:
        if r["well"] in seen:
            continue
        seen.add(r["well"])
        fig, ax = plt.subplots(figsize=(13, 4.8))
        ax.plot(r["_md"], r["_true"], color="black", lw=1.35, label="true TVT")
        ax.plot(r["_md"], r["_hold"], color="0.5", lw=0.9, label="hold")
        ax.plot(r["_md"], r["_tail_dip"], color="tab:blue", lw=1.0, label="target prefix dip")
        ax.plot(r["_md"], r["_neighbor_dip"], color="tab:orange", lw=1.0, label="neighbor true dip")
        ax.plot(r["_md"], r["_neighbor_dip_krig"], color="tab:red", lw=1.15, label="neighbor dip + krig")
        ax.set_title(
            f"{r['well']} | {r['regime']} | hold={r['rmse_hold']:.2f} "
            f"neighbor+krig={r['rmse_neighbor_dip_krig']:.2f}"
        )
        ax.set_xlabel("MD")
        ax.set_ylabel("TVT")
        ax.grid(alpha=0.25)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(plot_dir / f"{r['well']}_{r['regime']}_neighbor_dip_kriging.png", dpi=150)
        plt.close(fig)


def run(cfg: NeighborDipConfig) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    cases = load_cases(Path(cfg.data_dir), cfg.max_wells)
    results: list[dict[str, Any]] = []
    errors: dict[str, str] = {}
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs)), initializer=init_worker, initargs=(cases, asdict(cfg))) as ex:
        futs = {ex.submit(predict_one, i): cases[i]["well"] for i in range(len(cases))}
        for i, fut in enumerate(as_completed(futs), 1):
            well, r, err = fut.result()
            if err:
                errors[well] = err
            elif r is not None:
                results.append(r)
            if i % 100 == 0:
                print(f"[neighbor-dip] {i}/{len(cases)} done results={len(results)} errors={len(errors)}", flush=True)
    write_report(results, errors, cfg, out_dir)
    plot_examples(results, out_dir, cfg.plot_examples, cfg.seed)
    print(f"[neighbor-dip] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=NeighborDipConfig.data_dir)
    p.add_argument("--out-dir", default=NeighborDipConfig.out_dir)
    p.add_argument("--jobs", type=int, default=NeighborDipConfig.jobs)
    p.add_argument("--stride", type=int, default=NeighborDipConfig.stride)
    p.add_argument("--max-wells", type=int, default=NeighborDipConfig.max_wells)
    p.add_argument("--max-visible", type=int, default=NeighborDipConfig.max_visible)
    p.add_argument("--tail-ft", type=float, default=NeighborDipConfig.tail_ft)
    p.add_argument("--k-neighbors", type=int, default=NeighborDipConfig.k_neighbors)
    p.add_argument("--range-xy", type=float, default=NeighborDipConfig.range_xy)
    p.add_argument("--range-z", type=float, default=NeighborDipConfig.range_z)
    p.add_argument("--range-tvt", type=float, default=NeighborDipConfig.range_tvt)
    p.add_argument("--weight-power", type=float, default=NeighborDipConfig.weight_power)
    p.add_argument("--rate-clip", type=float, default=NeighborDipConfig.rate_clip)
    p.add_argument("--delta-clip", type=float, default=NeighborDipConfig.delta_clip)
    p.add_argument("--blend-ft", type=float, default=NeighborDipConfig.blend_ft)
    p.add_argument("--blend-power", type=float, default=NeighborDipConfig.blend_power)
    p.add_argument("--coord-mode", choices=["md", "mdz", "xyz", "mdxyz"], default=NeighborDipConfig.coord_mode)
    p.add_argument("--kriging-mode", choices=["simple", "ordinary", "universal"], default=NeighborDipConfig.kriging_mode)
    p.add_argument("--kernel", choices=["exp", "matern32", "matern52"], default=NeighborDipConfig.kernel)
    p.add_argument("--range-md", type=float, default=NeighborDipConfig.range_md)
    p.add_argument("--range-krig-z", type=float, default=NeighborDipConfig.range_krig_z)
    p.add_argument("--nugget", type=float, default=NeighborDipConfig.nugget)
    p.add_argument("--residual-scale-floor", type=float, default=NeighborDipConfig.residual_scale_floor)
    p.add_argument("--residual-gain", type=float, default=NeighborDipConfig.residual_gain)
    p.add_argument("--plot-examples", type=int, default=NeighborDipConfig.plot_examples)
    p.add_argument("--seed", type=int, default=NeighborDipConfig.seed)
    args = p.parse_args()
    run(NeighborDipConfig(**vars(args)))


if __name__ == "__main__":
    main()
