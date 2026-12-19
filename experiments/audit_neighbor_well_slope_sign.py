#!/usr/bin/env python3
"""Audit whether neighboring wells' dTVT/dMD signs predict the target well sign.

For each target well, the target's own TVT is excluded.  Query rows from the
hidden interval are predicted from a KD-tree of sampled points from all other
wells, using either inverse-distance weighted slope or majority sign vote.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


@dataclass
class Config:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/neighbor_well_slope_sign_audit_codex"
    train_stride: int = 16
    query_stride: int = 8
    slope_eps: float = 0.002
    ks: str = "1,3,8,16,32,64,128"
    xy_scale_ft: float = 1.0
    max_distance_ft: float = 0.0
    smooth_window: int = 1


def sign3(x: np.ndarray, eps: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(x > eps, 1, np.where(x < -eps, -1, 0)).astype(np.int8)


def gradient_by_md(y: np.ndarray, md: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    md = np.asarray(md, dtype=float)
    ok = np.isfinite(y) & np.isfinite(md)
    if ok.sum() < 3:
        return np.full_like(y, np.nan, dtype=float)
    idx = np.flatnonzero(ok)
    keep = np.r_[True, np.diff(md[idx]) > 1e-9]
    idx = idx[keep]
    if len(idx) < 3:
        return np.full_like(y, np.nan, dtype=float)
    filled = np.interp(np.arange(len(y)), idx, y[idx])
    d = np.gradient(filled, md)
    return np.where(np.isfinite(d), d, np.nan)


def smooth_series(y: np.ndarray, window: int) -> np.ndarray:
    window = int(window)
    if window <= 1:
        return np.asarray(y, dtype=float)
    if window % 2 == 0:
        window += 1
    s = pd.Series(np.asarray(y, dtype=float))
    return s.rolling(window=window, center=True, min_periods=max(3, window // 4)).median().interpolate(limit_direction="both").to_numpy(float)


def binary_metrics(pred: np.ndarray, true: np.ndarray) -> dict[str, float | int]:
    ok = np.isfinite(pred) & np.isfinite(true) & (true != 0) & (pred != 0)
    if ok.sum() == 0:
        return {
            "n": 0,
            "acc": float("nan"),
            "balanced_acc": float("nan"),
            "pos_acc": float("nan"),
            "neg_acc": float("nan"),
            "coverage": 0.0,
        }
    p = pred[ok]
    t = true[ok]
    pos = t > 0
    neg = t < 0
    pos_acc = float(np.mean(p[pos] == t[pos])) if pos.any() else float("nan")
    neg_acc = float(np.mean(p[neg] == t[neg])) if neg.any() else float("nan")
    vals = [v for v in [pos_acc, neg_acc] if np.isfinite(v)]
    return {
        "n": int(ok.sum()),
        "acc": float(np.mean(p == t)),
        "balanced_acc": float(np.mean(vals)) if vals else float("nan"),
        "pos_acc": pos_acc,
        "neg_acc": neg_acc,
        "coverage": float(ok.sum() / max(1, len(true))),
    }


def parse_ks(text: str) -> list[int]:
    return sorted({int(x) for x in str(text).split(",") if str(x).strip()})


def load_wells(cfg: Config) -> tuple[list[dict], pd.DataFrame]:
    wells: list[dict] = []
    train_rows: list[pd.DataFrame] = []
    paths = sorted(Path(cfg.data_dir).glob("*__horizontal_well.csv"))
    for i, path in enumerate(paths, 1):
        try:
            h = pd.read_csv(path, usecols=lambda c: c in {"MD", "X", "Y", "TVT", "TVT_input"}).sort_values("MD").reset_index(drop=True)
        except Exception:
            continue
        if not {"MD", "X", "Y", "TVT", "TVT_input"}.issubset(h.columns):
            continue
        well = path.name.split("__", 1)[0]
        md = h["MD"].to_numpy(float)
        tvt = smooth_series(h["TVT"].to_numpy(float), cfg.smooth_window)
        slope = gradient_by_md(tvt, md)
        visible = np.isfinite(h["TVT_input"].to_numpy(float))
        eval_mask = (~visible) & np.isfinite(tvt) & np.isfinite(slope)
        eval_idx = np.flatnonzero(eval_mask)[:: max(1, int(cfg.query_stride))]
        wells.append({"well": well, "data": h, "slope": slope, "eval_idx": eval_idx})

        idx = np.arange(len(h))[:: max(1, int(cfg.train_stride))]
        tr = h.iloc[idx][["X", "Y"]].copy()
        tr["well"] = well
        tr["slope"] = slope[idx]
        tr = tr[np.isfinite(tr["X"]) & np.isfinite(tr["Y"]) & np.isfinite(tr["slope"])]
        train_rows.append(tr)
        if i % 200 == 0:
            print(f"[neighbor-sign] loaded {i}/{len(paths)} wells train_rows={sum(len(r) for r in train_rows)}", flush=True)
    if not train_rows:
        raise RuntimeError("no usable training points found")
    train = pd.concat(train_rows, ignore_index=True)
    return wells, train


def vote_sign(neighbor_signs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    pos = np.sum(weights * (neighbor_signs > 0), axis=1)
    neg = np.sum(weights * (neighbor_signs < 0), axis=1)
    return np.where(pos > neg, 1, np.where(neg > pos, -1, 0)).astype(np.int8)


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    ks = parse_ks(cfg.ks)
    max_k = max(ks)
    wells, train = load_wells(cfg)
    train_xy = train[["X", "Y"]].to_numpy(float) / float(cfg.xy_scale_ft)
    tree = cKDTree(train_xy)
    train_slope = train["slope"].to_numpy(float)
    train_sign = sign3(train_slope, cfg.slope_eps)
    train_well = train["well"].to_numpy(str)

    pred: dict[str, list[np.ndarray]] = {}
    true_all: list[np.ndarray] = []
    well_rows: list[dict] = []
    for k in ks:
        pred[f"weighted_slope_k{k}"] = []
        pred[f"weighted_sign_vote_k{k}"] = []
        pred[f"nearest_sign_k{k}"] = []

    for n, rec in enumerate(wells, 1):
        h = rec["data"]
        eval_idx = rec["eval_idx"]
        if len(eval_idx) < 8:
            continue
        qxy = h.iloc[eval_idx][["X", "Y"]].to_numpy(float) / float(cfg.xy_scale_ft)
        true = sign3(rec["slope"][eval_idx], cfg.slope_eps)
        okq = np.isfinite(qxy).all(axis=1) & (true != 0)
        qxy = qxy[okq]
        true = true[okq]
        if len(true) < 8:
            continue
        k_query = min(max_k + 256, len(train))
        dist, idx = tree.query(qxy, k=k_query, workers=-1)
        if dist.ndim == 1:
            dist = dist[:, None]
            idx = idx[:, None]
        not_self = train_well[idx] != rec["well"]
        if cfg.max_distance_ft > 0:
            not_self &= dist * float(cfg.xy_scale_ft) <= float(cfg.max_distance_ft)
        rec_row: dict[str, float | int | str] = {"well": rec["well"], "n_query": int(len(true))}
        true_all.append(true)
        for k in ks:
            out_slope = np.zeros(len(true), dtype=float)
            out_vote = np.zeros(len(true), dtype=np.int8)
            out_nearest = np.zeros(len(true), dtype=np.int8)
            enough = np.zeros(len(true), dtype=bool)
            for i in range(len(true)):
                valid = np.flatnonzero(not_self[i])
                if len(valid) < k:
                    continue
                take = valid[:k]
                d = dist[i, take] * float(cfg.xy_scale_ft)
                w = 1.0 / np.maximum(d, 1.0)
                w = w / np.sum(w)
                slopes = train_slope[idx[i, take]]
                signs = train_sign[idx[i, take]]
                out_slope[i] = np.sum(w * slopes)
                out_vote[i] = vote_sign(signs[None, :], w[None, :])[0]
                out_nearest[i] = signs[0]
                enough[i] = True
            pred[f"weighted_slope_k{k}"].append(np.where(enough, sign3(out_slope, cfg.slope_eps), 0))
            pred[f"weighted_sign_vote_k{k}"].append(np.where(enough, out_vote, 0))
            pred[f"nearest_sign_k{k}"].append(np.where(enough, out_nearest, 0))
            for name in [f"weighted_slope_k{k}", f"weighted_sign_vote_k{k}", f"nearest_sign_k{k}"]:
                m = binary_metrics(pred[name][-1], true)
                rec_row[f"acc_{name}"] = m["acc"]
                rec_row[f"bal_{name}"] = m["balanced_acc"]
        well_rows.append(rec_row)
        if n % 100 == 0:
            print(f"[neighbor-sign] evaluated {n}/{len(wells)} wells", flush=True)

    true_cat = np.concatenate(true_all) if true_all else np.array([], dtype=np.int8)
    rows = []
    for name, chunks in pred.items():
        p = np.concatenate(chunks) if chunks else np.array([], dtype=np.int8)
        m = binary_metrics(p, true_cat)
        rows.append(
            {
                "model": name,
                **m,
                "pred_pos_frac": float(np.mean(p == 1)) if len(p) else float("nan"),
                "pred_neg_frac": float(np.mean(p == -1)) if len(p) else float("nan"),
                "pred_flat_frac": float(np.mean(p == 0)) if len(p) else float("nan"),
                "true_pos_frac": float(np.mean(true_cat == 1)) if len(true_cat) else float("nan"),
                "true_neg_frac": float(np.mean(true_cat == -1)) if len(true_cat) else float("nan"),
            }
        )
    summary = pd.DataFrame(rows).sort_values(["balanced_acc", "acc"], ascending=False)
    summary.to_csv(out_dir / "neighbor_slope_sign_summary.csv", index=False)
    pd.DataFrame(well_rows).to_csv(out_dir / "neighbor_slope_sign_by_well.csv", index=False)
    lines = [
        f"# Neighbor-well dTVT/dMD sign audit - {len(well_rows)} wells",
        "",
        f"train_stride={cfg.train_stride}, query_stride={cfg.query_stride}, slope_eps={cfg.slope_eps}",
        f"smooth_window={cfg.smooth_window}",
        "",
        summary.round(4).to_string(index=False),
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"[neighbor-sign] wrote {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--train-stride", type=int, default=Config.train_stride)
    p.add_argument("--query-stride", type=int, default=Config.query_stride)
    p.add_argument("--slope-eps", type=float, default=Config.slope_eps)
    p.add_argument("--ks", default=Config.ks)
    p.add_argument("--xy-scale-ft", type=float, default=Config.xy_scale_ft)
    p.add_argument("--max-distance-ft", type=float, default=Config.max_distance_ft)
    p.add_argument("--smooth-window", type=int, default=Config.smooth_window)
    run(Config(**vars(p.parse_args())))


if __name__ == "__main__":
    main()
