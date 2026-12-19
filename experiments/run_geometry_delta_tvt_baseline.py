#!/usr/bin/env python3
"""OOF baseline: predict local dTVT/dMD from horizontal trajectory geometry.

The model is intentionally simple and interpretable:

    delta_TVT_i = f(delta_X_i, delta_Y_i, delta_Z_i, position_i)
    TVT_i       = TVT_anchor + cumulative_sum(delta_TVT)

It evaluates whether the geometric constraint alone can reconstruct the hidden
TVT curve from the last visible TVT_input anchor.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class Well:
    well_id: str
    path: Path
    md: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    tvt: np.ndarray
    tvt_input: np.ndarray
    eval_mask: np.ndarray


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    paths: list[Path] = []
    for row in rows:
        p = Path(row["path"])
        paths.append(p if p.is_absolute() or p.exists() else npz_root / p)
    return paths


def load_well(path: Path) -> Well:
    with np.load(path, allow_pickle=False) as z:
        md = z["h_MD"].astype(float)
        order = np.argsort(md)
        well_id = str(z["well_id"].item() if z["well_id"].shape == () else path.stem)
        return Well(
            well_id=well_id,
            path=path,
            md=md[order],
            x=z["h_X"].astype(float)[order],
            y=z["h_Y"].astype(float)[order],
            z=z["h_Z"].astype(float)[order],
            tvt=z["h_TVT"].astype(float)[order],
            tvt_input=z["h_TVT_input"].astype(float)[order],
            eval_mask=z["h_eval_mask"].astype(bool)[order],
        )


def step_features(
    w: Well,
    feature_set: str,
    train_scope: str = "all",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    md = w.md
    dmd = np.diff(md)
    dx = np.diff(w.x) / dmd
    dy = np.diff(w.y) / dmd
    dz = np.diff(w.z) / dmd
    dtvt = np.diff(w.tvt) / dmd
    x_mid = 0.5 * (w.x[:-1] + w.x[1:])
    y_mid = 0.5 * (w.y[:-1] + w.y[1:])
    z_mid = 0.5 * (w.z[:-1] + w.z[1:])
    speed_xy = np.sqrt(dx * dx + dy * dy)
    speed_xyz = np.sqrt(dx * dx + dy * dy + dz * dz)
    sin_incl = dz / np.maximum(speed_xyz, 1e-9)
    cos_incl = speed_xy / np.maximum(speed_xyz, 1e-9)

    if feature_set == "affine":
        xfeat = np.column_stack([dx, dy, dz])
    elif feature_set == "geom":
        xfeat = np.column_stack(
            [
                dx,
                dy,
                dz,
                np.abs(dz),
                dz * dz,
                speed_xy,
                sin_incl,
                cos_incl,
                x_mid,
                y_mid,
                z_mid,
                dx * dz,
                dy * dz,
            ]
        )
    else:
        raise ValueError(f"unknown feature_set={feature_set!r}")

    valid = (
        np.isfinite(dmd)
        & (dmd > 0)
        & np.isfinite(dtvt)
        & np.all(np.isfinite(xfeat), axis=1)
    )
    if train_scope == "eval":
        valid &= w.eval_mask[1:]
    elif train_scope == "all":
        pass
    else:
        raise ValueError(f"unknown train_scope={train_scope!r}")
    return xfeat, dtvt, valid


def fold_ids(n: int, n_folds: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    order = np.arange(n)
    rng.shuffle(order)
    folds = np.empty(n, dtype=int)
    folds[order] = np.arange(n) % n_folds
    return folds


def feature_stats(
    wells: list[Well],
    feature_set: str,
    train_scope: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    n = 0
    s = None
    ss = None
    y_values = []
    for w in wells:
        x, y, valid = step_features(w, feature_set, train_scope)
        x = x[valid]
        y = y[valid]
        if len(y) == 0:
            continue
        if s is None:
            s = np.zeros(x.shape[1], dtype=np.float64)
            ss = np.zeros(x.shape[1], dtype=np.float64)
        n += len(y)
        s += x.sum(axis=0)
        ss += (x * x).sum(axis=0)
        y_values.append(y.astype(np.float32))
    if n == 0 or s is None or ss is None:
        raise RuntimeError("no valid training segments")
    mean = s / n
    var = np.maximum(ss / n - mean * mean, 1e-12)
    std = np.sqrt(var)
    target = np.concatenate(y_values)
    target_stats = {
        "target_p005": float(np.percentile(target, 0.5)),
        "target_p995": float(np.percentile(target, 99.5)),
        "target_mean": float(np.mean(target)),
        "target_std": float(np.std(target)),
    }
    return mean, std, target_stats


def fit_ridge(
    wells: list[Well],
    feature_set: str,
    train_scope: str,
    mean: np.ndarray,
    std: np.ndarray,
    alpha: float,
) -> np.ndarray:
    n_features = len(mean)
    xtx = np.zeros((n_features + 1, n_features + 1), dtype=np.float64)
    xty = np.zeros(n_features + 1, dtype=np.float64)
    for w in wells:
        x, y, valid = step_features(w, feature_set, train_scope)
        x = x[valid]
        y = y[valid]
        if len(y) == 0:
            continue
        xs = (x - mean) / std
        xb = np.column_stack([np.ones(len(xs), dtype=np.float64), xs])
        xtx += xb.T @ xb
        xty += xb.T @ y
    reg = np.eye(n_features + 1, dtype=np.float64) * alpha
    reg[0, 0] = 0.0
    return np.linalg.solve(xtx + reg, xty)


def predict_delta(w: Well, feature_set: str, mean: np.ndarray, std: np.ndarray, coef: np.ndarray) -> np.ndarray:
    x, _, valid = step_features(w, feature_set)
    pred = np.full(len(w.md) - 1, np.nan, dtype=np.float64)
    xs = (x[valid] - mean) / std
    pred[valid] = coef[0] + xs @ coef[1:]
    return pred


def integrate_from_anchor(w: Well, delta: np.ndarray, clip: tuple[float, float] | None = None) -> np.ndarray:
    finite_anchor = np.flatnonzero(np.isfinite(w.tvt_input) & np.isfinite(w.tvt))
    pred = np.full(len(w.md), np.nan, dtype=np.float64)
    if len(finite_anchor) == 0:
        return pred
    anchor = int(finite_anchor[np.argmax(w.md[finite_anchor])])
    pred[anchor] = float(w.tvt_input[anchor])
    d = delta.copy()
    if clip is not None:
        d = np.clip(d, clip[0], clip[1])
    for i in range(anchor, len(w.md) - 1):
        if not np.isfinite(pred[i]):
            break
        step = d[i]
        if not np.isfinite(step):
            step = 0.0
        pred[i + 1] = pred[i] + step * (w.md[i + 1] - w.md[i])
    return pred


def baseline_constant_anchor(w: Well) -> np.ndarray:
    finite_anchor = np.flatnonzero(np.isfinite(w.tvt_input) & np.isfinite(w.tvt))
    pred = np.full(len(w.md), np.nan, dtype=np.float64)
    if len(finite_anchor) == 0:
        return pred
    anchor = int(finite_anchor[np.argmax(w.md[finite_anchor])])
    pred[anchor:] = float(w.tvt_input[anchor])
    return pred


def baseline_minus_dz(w: Well) -> np.ndarray:
    delta = -np.diff(w.z) / np.diff(w.md)
    return integrate_from_anchor(w, delta)


def baseline_last_visible_slope(w: Well, tail: int) -> np.ndarray:
    finite_anchor = np.flatnonzero(np.isfinite(w.tvt_input) & np.isfinite(w.tvt))
    pred = np.full(len(w.md), np.nan, dtype=np.float64)
    if len(finite_anchor) < 2:
        return pred
    anchor = int(finite_anchor[np.argmax(w.md[finite_anchor])])
    visible = finite_anchor[finite_anchor <= anchor]
    visible = visible[-min(tail, len(visible)) :]
    if len(visible) < 2:
        slope = 0.0
    else:
        dmd = np.diff(w.md[visible])
        dtvt = np.diff(w.tvt_input[visible])
        ok = np.isfinite(dmd) & (dmd > 0) & np.isfinite(dtvt)
        slope = float(np.nanmedian(dtvt[ok] / dmd[ok])) if np.any(ok) else 0.0
    pred[anchor] = float(w.tvt_input[anchor])
    for i in range(anchor, len(w.md) - 1):
        pred[i + 1] = pred[i] + slope * (w.md[i + 1] - w.md[i])
    return pred


def rmse(pred: np.ndarray, y: np.ndarray, mask: np.ndarray) -> float:
    ok = mask & np.isfinite(pred) & np.isfinite(y)
    if not np.any(ok):
        return float("nan")
    return float(np.sqrt(np.mean((pred[ok] - y[ok]) ** 2)))


def evaluate_well(w: Well, preds: dict[str, np.ndarray]) -> dict[str, float | str | int]:
    row: dict[str, float | str | int] = {
        "well_id": w.well_id,
        "n": int(len(w.md)),
        "n_eval": int(np.sum(w.eval_mask)),
    }
    for name, pred in preds.items():
        row[f"{name}_rmse"] = rmse(pred, w.tvt, w.eval_mask)
    return row


def plot_examples(wells: list[Well], rows: pd.DataFrame, pred_by_well: dict[str, dict[str, np.ndarray]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows.empty:
        return
    chosen_ids = []
    for q in [0.15, 0.5, 0.85]:
        target = rows["ridge_rmse"].quantile(q)
        idx = (rows["ridge_rmse"] - target).abs().idxmin()
        chosen_ids.append(str(rows.loc[idx, "well_id"]))
    by_id = {w.well_id: w for w in wells}
    fig, axes = plt.subplots(len(chosen_ids), 1, figsize=(12, 3.6 * len(chosen_ids)), sharex=False)
    if len(chosen_ids) == 1:
        axes = [axes]
    for ax, well_id in zip(axes, chosen_ids):
        w = by_id[well_id]
        ax.plot(w.md, w.tvt, color="black", lw=1.2, label="true TVT")
        visible = np.isfinite(w.tvt_input)
        ax.scatter(w.md[visible], w.tvt_input[visible], s=4, color="#2ca25f", label="TVT_input")
        for name, pred in pred_by_well[well_id].items():
            if name in {"anchor", "last_slope"}:
                continue
            ax.plot(w.md, pred, lw=1.0, label=name)
        ax.axvline(w.md[np.flatnonzero(visible)[-1]], color="gray", ls="--", lw=1)
        rm = rows[rows["well_id"] == well_id].iloc[0]["ridge_rmse"]
        ax.set_title(f"{well_id} | hidden RMSE ridge={rm:.2f} ft")
        ax.set_ylabel("TVT")
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=8)
    axes[-1].set_xlabel("MD")
    fig.tight_layout()
    fig.savefig(out_dir / "geometry_delta_tvt_examples.png", dpi=160)
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    npz_root = Path(args.npz_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(npz_root, "train")
    if args.max_wells:
        paths = paths[: args.max_wells]
    wells = [load_well(p) for p in paths]
    folds = fold_ids(len(wells), args.n_folds, args.seed)

    all_rows = []
    pred_by_well: dict[str, dict[str, np.ndarray]] = {}
    for fold in range(args.n_folds):
        train_wells = [w for i, w in enumerate(wells) if folds[i] != fold]
        val_wells = [w for i, w in enumerate(wells) if folds[i] == fold]
        mean, std, target_stats = feature_stats(train_wells, args.feature_set, args.train_scope)
        coef = fit_ridge(train_wells, args.feature_set, args.train_scope, mean, std, args.ridge_alpha)
        clip = (target_stats["target_p005"], target_stats["target_p995"]) if args.clip_delta else None
        print(
            f"[geometry-dtvt] fold={fold} train={len(train_wells)} val={len(val_wells)} "
            f"target_mean={target_stats['target_mean']:.4f} clip={clip}"
        )
        for w in val_wells:
            ridge_delta = predict_delta(w, args.feature_set, mean, std, coef)
            preds = {
                "anchor": baseline_constant_anchor(w),
                "minus_dz": baseline_minus_dz(w),
                "last_slope": baseline_last_visible_slope(w, args.visible_slope_tail),
                "ridge": integrate_from_anchor(w, ridge_delta, clip),
            }
            pred_by_well[w.well_id] = preds
            row = evaluate_well(w, preds)
            row["fold"] = fold
            all_rows.append(row)

    rows = pd.DataFrame(all_rows)
    rows.to_csv(out_dir / "geometry_delta_tvt_oof_by_well.csv", index=False)
    metric_cols = [c for c in rows.columns if c.endswith("_rmse")]
    summary = {
        "n_wells": int(len(rows)),
        "n_folds": args.n_folds,
        "feature_set": args.feature_set,
        "train_scope": args.train_scope,
        "ridge_alpha": args.ridge_alpha,
        "clip_delta": bool(args.clip_delta),
        "visible_slope_tail": int(args.visible_slope_tail),
    }
    for col in metric_cols:
        valid = rows[np.isfinite(rows[col])]
        summary[f"{col}_mean_by_well"] = float(valid[col].mean())
        summary[f"{col}_median_by_well"] = float(valid[col].median())
        summary[f"{col}_weighted"] = float(np.average(valid[col], weights=valid["n_eval"]))
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.Series(summary).to_csv(out_dir / "summary.csv")
    plot_examples(wells, rows, pred_by_well, out_dir)
    print(pd.Series(summary).to_string())
    print(f"wrote {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz-root", default="data/npz/rogii")
    ap.add_argument("--out-dir", default="outputs/geometry_delta_tvt_baseline")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--feature-set", choices=["affine", "geom"], default="geom")
    ap.add_argument("--train-scope", choices=["all", "eval"], default="eval")
    ap.add_argument("--ridge-alpha", type=float, default=10.0)
    ap.add_argument("--clip-delta", action="store_true")
    ap.add_argument("--visible-slope-tail", type=int, default=128)
    ap.add_argument("--max-wells", type=int, default=None)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
