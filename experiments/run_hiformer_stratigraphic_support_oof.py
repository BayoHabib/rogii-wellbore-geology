#!/usr/bin/env python3
"""OOF article-style stratigraphic support prediction from horizontal GR.

Surfaces and true TVT are targets/diagnostics only. Model inputs are derived
entirely from horizontal GR and are available at inference.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.stratigraphic_support_hiformer import (  # noqa: E402
    StratigraphicSupportConfig,
    StratigraphicSupportHiFormer,
)


SURFACES = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]


def robust_z(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values)
    median = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - median)))
    scale = 1.4826 * mad
    if not np.isfinite(scale) or scale < 1e-6:
        scale = float(np.nanstd(values))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return np.nan_to_num((values - median) / scale, nan=0.0).astype(np.float32)


def fill_finite(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values)
    if finite.sum() == 1:
        return np.full_like(values, values[finite][0])
    out = values.copy()
    ids = np.arange(len(values))
    out[~finite] = np.interp(ids[~finite], ids[finite], values[finite])
    return out


def moving_average(values: np.ndarray, width: int) -> np.ndarray:
    width = max(int(width), 1)
    if width == 1:
        return values.astype(np.float32, copy=True)
    if width % 2 == 0:
        width += 1
    pad = width // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.full(width, 1.0 / width, dtype=np.float32)
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def gr_features(gr: np.ndarray, md: np.ndarray) -> np.ndarray:
    valid = np.isfinite(gr)
    raw = robust_z(gr)
    filled = fill_finite(raw)
    short = moving_average(filled, 9)
    medium = moving_average(filled, 33)
    long = moving_average(filled, 129)
    dmd = np.gradient(md.astype(np.float64))
    dmd[np.abs(dmd) < 1e-6] = 1.0
    gradient = np.gradient(filled.astype(np.float64)) / dmd
    gradient = np.clip(gradient, -3.0, 3.0).astype(np.float32)
    return np.stack([
        filled,
        short,
        medium,
        long,
        filled - short,
        short - medium,
        gradient,
        valid.astype(np.float32),
    ]).astype(np.float32)


def stratigraphic_targets(frame: pd.DataFrame, boundary_radius_ft: float) -> tuple[np.ndarray, np.ndarray]:
    z = frame["Z"].to_numpy(np.float64)
    surfaces = frame[SURFACES].to_numpy(np.float64)
    valid = np.isfinite(z) & np.all(np.isfinite(surfaces), axis=1)
    units = np.full(len(frame), -100, dtype=np.int64)
    units[valid] = (z[valid, None] > surfaces[valid]).sum(axis=1).astype(np.int64)

    boundaries = np.full(len(frame), -100, dtype=np.int64)
    boundaries[valid] = 0
    md = frame["MD"].to_numpy(np.float64)
    best_distance = np.full(len(frame), np.inf, dtype=np.float64)
    for surface_id in range(len(SURFACES)):
        signed = z - surfaces[:, surface_id]
        pair_valid = valid[1:] & valid[:-1]
        crossing = np.flatnonzero(
            pair_valid & ((signed[1:] == 0) | (signed[:-1] == 0) | (np.signbit(signed[1:]) != np.signbit(signed[:-1])))
        ) + 1
        for index in crossing:
            center = index if abs(signed[index]) <= abs(signed[index - 1]) else index - 1
            local = valid & (np.abs(md - md[center]) <= boundary_radius_ft)
            distance = np.abs(md - md[center])
            take = local & (distance < best_distance)
            boundaries[take] = surface_id + 1
            best_distance[take] = distance[take]
    return units, boundaries


def typewell_unit_ranges(frame: pd.DataFrame) -> np.ndarray:
    ranges = np.full((7, 2), np.nan, dtype=np.float32)
    if "Geology" not in frame or "TVT" not in frame:
        return ranges
    geology = frame["Geology"].fillna("").astype(str).str.strip().to_numpy()
    tvt = frame["TVT"].to_numpy(np.float64)
    finite = np.isfinite(tvt)
    if not finite.any():
        return ranges
    tops: list[float] = []
    for name in SURFACES:
        values = tvt[finite & (geology == name)]
        tops.append(float(np.min(values)) if len(values) else float("nan"))
    lower = float(np.min(tvt[finite]))
    upper = float(np.max(tvt[finite]))
    edges = [lower, *tops, upper]
    # Above ANCC is class 6; below BUDA is class 0.
    for interval in range(7):
        lo, hi = edges[interval], edges[interval + 1]
        unit = 6 - interval
        if np.isfinite(lo) and np.isfinite(hi) and hi >= lo:
            ranges[unit] = (lo, hi)
    return ranges


def known_anchor_unit(tvt_input: np.ndarray, ranges: np.ndarray) -> int | None:
    known = np.flatnonzero(np.isfinite(tvt_input))
    if not len(known):
        return None
    value = float(tvt_input[known[-1]])
    candidates = np.flatnonzero(
        np.all(np.isfinite(ranges), axis=1)
        & (value >= ranges[:, 0])
        & (value <= ranges[:, 1] + 1e-4)
    )
    return int(candidates[0]) if len(candidates) else None


class Store:
    def __init__(self, data_dir: Path, boundary_radius_ft: float,
                 npz_dir: Path | None = None, label_cache_dir: Path | None = None) -> None:
        self.root = data_dir / "train"
        self.boundary_radius_ft = float(boundary_radius_ft)
        self.npz_root = npz_dir / "train" if npz_dir else None
        self.label_root = label_cache_dir / "train" if label_cache_dir else None
        self.cache: dict[str, dict] = {}

    def get(self, well: str) -> dict:
        if well in self.cache:
            return self.cache[well]
        npz_path = self.npz_root / f"{well}.npz" if self.npz_root else None
        label_path = self.label_root / f"{well}.npz" if self.label_root else None
        if npz_path is not None and label_path is not None and npz_path.exists() and label_path.exists():
            with np.load(npz_path, allow_pickle=False) as data:
                md = data["h_MD"].astype(np.float32)
                gr = data["h_GR"].astype(np.float32)
                tvt = data["h_TVT"].astype(np.float32)
                tvt_input = data["h_TVT_input"].astype(np.float32)
            with np.load(label_path, allow_pickle=False) as labels:
                units = labels["units"].astype(np.int64)
                boundaries = labels["boundaries"].astype(np.int64)
                ranges = labels["typewell_ranges"].astype(np.float32)
            if not (len(md) == len(units) == len(boundaries)):
                raise ValueError(f"{well}: NPZ and stratigraphic-label lengths differ")
        else:
            horizontal = pd.read_csv(self.root / f"{well}__horizontal_well.csv")
            typewell = pd.read_csv(self.root / f"{well}__typewell.csv")
            md = horizontal["MD"].to_numpy(np.float32)
            gr = horizontal["GR"].to_numpy(np.float32)
            tvt = horizontal["TVT"].to_numpy(np.float32)
            tvt_input = horizontal["TVT_input"].to_numpy(np.float32)
            units, boundaries = stratigraphic_targets(horizontal, self.boundary_radius_ft)
            ranges = typewell_unit_ranges(typewell)
        valid = np.isfinite(gr) & (units >= 0)
        eval_mask = valid & ~np.isfinite(tvt_input)
        item = {
            "well": well,
            "features": gr_features(gr, md),
            "md": md,
            "tvt": tvt,
            "units": units,
            "boundaries": boundaries,
            "valid": valid,
            "eval_mask": eval_mask,
            "typewell_ranges": ranges,
            "anchor_unit": known_anchor_unit(tvt_input, ranges),
        }
        item["unit_indices"] = [np.flatnonzero(valid & (units == c)) for c in range(7)]
        item["boundary_indices"] = [np.flatnonzero(valid & (boundaries == c)) for c in range(1, 7)]
        self.cache[well] = item
        return item


def load_folds(path: Path, wells: list[str]) -> dict[str, int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {well: int(raw[well]) for well in wells if well in raw}


class BalancedCropSampler:
    def __init__(self, wells: list[str], store: Store, crop_len: int, seed: int) -> None:
        self.store = store
        self.crop_len = int(crop_len)
        self.rng = np.random.default_rng(seed)
        self.items = {well: store.get(well) for well in wells}
        self.by_unit = {
            c: [well for well, item in self.items.items() if len(item["unit_indices"][c])]
            for c in range(7)
        }
        self.by_boundary = {
            c: [well for well, item in self.items.items() if len(item["boundary_indices"][c - 1])]
            for c in range(1, 7)
        }
        self.units = [c for c, candidates in self.by_unit.items() if candidates]
        self.boundaries = [c for c, candidates in self.by_boundary.items() if candidates]
        self.wells = [well for well, item in self.items.items() if np.any(item["valid"])]
        if not self.wells:
            raise ValueError("No training well contains a valid GR/stratigraphic target")

    def _select_center(self) -> tuple[dict, int]:
        draw = float(self.rng.random())
        if draw < 0.55 and self.boundaries:
            boundary = int(self.rng.choice(self.boundaries))
            well = str(self.rng.choice(self.by_boundary[boundary]))
            item = self.items[well]
            center = int(self.rng.choice(item["boundary_indices"][boundary - 1]))
            return item, center
        if draw < 0.85 and self.units:
            unit = int(self.rng.choice(self.units))
            well = str(self.rng.choice(self.by_unit[unit]))
            item = self.items[well]
            center = int(self.rng.choice(item["unit_indices"][unit]))
            return item, center
        well = str(self.rng.choice(self.wells))
        item = self.items[well]
        center = int(self.rng.choice(np.flatnonzero(item["valid"])))
        return item, center

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        features, units, boundaries = [], [], []
        for _ in range(batch_size):
            item, center = self._select_center()
            jitter = int(self.rng.integers(-self.crop_len // 5, self.crop_len // 5 + 1))
            lo = int(np.clip(center - self.crop_len // 2 + jitter, 0, max(len(item["md"]) - self.crop_len, 0)))
            hi = min(lo + self.crop_len, len(item["md"]))
            n = hi - lo
            x = np.zeros((item["features"].shape[0], self.crop_len), np.float32)
            y = np.full(self.crop_len, -100, np.int64)
            b = np.full(self.crop_len, -100, np.int64)
            x[:, :n] = item["features"][:, lo:hi]
            y[:n] = item["units"][lo:hi]
            b[:n] = item["boundaries"][lo:hi]
            invalid = ~item["valid"][lo:hi]
            y[:n][invalid] = -100
            b[:n][invalid] = -100
            features.append(x); units.append(y); boundaries.append(b)
        return np.stack(features), np.stack(units), np.stack(boundaries)


def label_weights(wells: list[str], store: Store, key: str, classes: int, cap: float) -> np.ndarray:
    counts = np.zeros(classes, np.float64)
    for well in wells:
        values = store.get(well)[key]
        valid = values >= 0
        counts += np.bincount(values[valid], minlength=classes)
    positive = counts[counts > 0]
    reference = float(positive.max()) if len(positive) else 1.0
    weights = np.zeros(classes, np.float64)
    weights[counts > 0] = np.sqrt(reference / counts[counts > 0])
    weights = np.clip(weights, 0.0, cap)
    weights[counts > 0] /= weights[counts > 0].mean()
    return weights.astype(np.float32)


@torch.inference_mode()
def predict_well(model: nn.Module, item: dict, device: torch.device,
                 chunk_len: int, context: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(item["md"])
    unit_prob = np.zeros((n, 7), np.float32)
    boundary_prob = np.zeros((n, 7), np.float32)
    core = max(chunk_len - 2 * context, 64)
    for core_lo in range(0, n, core):
        core_hi = min(core_lo + core, n)
        lo = max(0, core_lo - context)
        hi = min(n, core_hi + context)
        x = torch.from_numpy(item["features"][None, :, lo:hi]).to(device)
        original = x.shape[-1]
        padded = max(32, int(math.ceil(original / 8) * 8))
        if padded != original:
            x = F.pad(x, (0, padded - original))
        output = model(x)
        up = output["unit_logits"][:, :original].softmax(-1)[0].cpu().numpy()
        bp = output["boundary_logits"][:, :original].softmax(-1)[0].cpu().numpy()
        take_lo = core_lo - lo
        take_hi = take_lo + core_hi - core_lo
        unit_prob[core_lo:core_hi] = up[take_lo:take_hi]
        boundary_prob[core_lo:core_hi] = bp[take_lo:take_hi]
    return unit_prob, boundary_prob


def confusion(true: np.ndarray, pred: np.ndarray, classes: int) -> np.ndarray:
    valid = (true >= 0) & (true < classes) & (pred >= 0) & (pred < classes)
    return np.bincount(classes * true[valid] + pred[valid], minlength=classes * classes).reshape(classes, classes)


def confusion_metrics(matrix: np.ndarray) -> dict[str, float]:
    total = matrix.sum()
    true_support = matrix.sum(1)
    pred_support = matrix.sum(0)
    present = true_support > 0
    recall = np.divide(np.diag(matrix), true_support, out=np.zeros(len(matrix), dtype=float), where=present)
    precision = np.divide(np.diag(matrix), pred_support, out=np.zeros(len(matrix), dtype=float), where=pred_support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(len(matrix), dtype=float), where=(precision + recall) > 0)
    return {
        "accuracy": float(np.trace(matrix) / total) if total else float("nan"),
        "balanced_accuracy": float(np.mean(recall[present])) if present.any() else float("nan"),
        "macro_f1": float(np.mean(f1[present])) if present.any() else float("nan"),
    }


def event_centers(labels: np.ndarray, class_id: int) -> np.ndarray:
    ids = np.flatnonzero(labels == class_id)
    if not len(ids):
        return np.empty(0, np.int64)
    cuts = np.flatnonzero(np.diff(ids) > 1) + 1
    return np.asarray([int(group[len(group) // 2]) for group in np.split(ids, cuts)], dtype=np.int64)


def match_events(true_ids: np.ndarray, pred_ids: np.ndarray, md: np.ndarray,
                 tolerance_ft: float) -> tuple[int, int, int]:
    pairs: list[tuple[float, int, int]] = []
    for i, true_id in enumerate(true_ids):
        for j, pred_id in enumerate(pred_ids):
            distance = abs(float(md[true_id] - md[pred_id]))
            if distance <= tolerance_ft:
                pairs.append((distance, i, j))
    used_true: set[int] = set(); used_pred: set[int] = set()
    for _, i, j in sorted(pairs):
        if i not in used_true and j not in used_pred:
            used_true.add(i); used_pred.add(j)
    return len(used_true), len(true_ids) - len(used_true), len(pred_ids) - len(used_pred)


def support_interval_stats(item: dict, unit_pred: np.ndarray, mask: np.ndarray,
                           margin_ft: float) -> dict[str, float]:
    ranges = item["typewell_ranges"]
    true_tvt = item["tvt"]
    true_units = item["units"]
    rows = np.flatnonzero(mask)
    predicted_hit, oracle_hit, widths, misses = [], [], [], []
    for index in rows:
        pred = int(unit_pred[index]); true = int(true_units[index])
        pred_range = ranges[pred]
        true_range = ranges[true]
        if np.all(np.isfinite(pred_range)) and np.isfinite(true_tvt[index]):
            lo, hi = float(pred_range[0]), float(pred_range[1])
            predicted_hit.append(lo - margin_ft <= true_tvt[index] <= hi + margin_ft)
            widths.append(hi - lo)
            misses.append(max(lo - true_tvt[index], true_tvt[index] - hi, 0.0))
        if np.all(np.isfinite(true_range)) and np.isfinite(true_tvt[index]):
            oracle_hit.append(true_range[0] - margin_ft <= true_tvt[index] <= true_range[1] + margin_ft)
    return {
        "support_coverage": float(np.mean(predicted_hit)) if predicted_hit else float("nan"),
        "oracle_support_coverage": float(np.mean(oracle_hit)) if oracle_hit else float("nan"),
        "support_width_median": float(np.median(widths)) if widths else float("nan"),
        "support_miss_median": float(np.median(misses)) if misses else float("nan"),
    }


def evaluate(model: nn.Module, wells: list[str], store: Store, device: torch.device,
             args: argparse.Namespace, save_predictions: bool = False) -> tuple[dict, pd.DataFrame, np.ndarray]:
    aggregate = np.zeros((7, 7), np.int64)
    anchor_aggregate = np.zeros((7, 7), np.int64)
    rows = []
    anchor_change_wells = 0
    anchor_points = 0
    anchor_changed_points = 0
    event_totals = {25.0: [0, 0, 0], 50.0: [0, 0, 0]}
    output_dir = Path(args.out_dir) / f"fold{args.fold}" / "predictions"
    if save_predictions:
        output_dir.mkdir(parents=True, exist_ok=True)
    for number, well in enumerate(wells, 1):
        item = store.get(well)
        unit_prob, boundary_prob = predict_well(model, item, device, args.val_chunk_len, args.val_context)
        unit_pred = unit_prob.argmax(1).astype(np.int64)
        boundary_pred = boundary_prob.argmax(1).astype(np.int64)
        mask = item["eval_mask"]
        matrix = confusion(item["units"][mask], unit_pred[mask], 7)
        aggregate += matrix
        metrics = confusion_metrics(matrix)
        metrics["well"] = well
        metrics["n_eval"] = int(mask.sum())
        metrics["ordinal_mae"] = float(np.mean(np.abs(unit_pred[mask] - item["units"][mask]))) if mask.any() else float("nan")
        metrics.update(support_interval_stats(item, unit_pred, mask, args.support_margin_ft))
        if item["anchor_unit"] is not None:
            anchor_pred = np.full(int(mask.sum()), item["anchor_unit"], dtype=np.int64)
            anchor_matrix = confusion(item["units"][mask], anchor_pred, 7)
            anchor_aggregate += anchor_matrix
            anchor_metrics = confusion_metrics(anchor_matrix)
            metrics["anchor_unit_accuracy"] = anchor_metrics["accuracy"]
            changed = int(np.sum(item["units"][mask] != item["anchor_unit"]))
            anchor_points += int(mask.sum())
            anchor_changed_points += changed
            anchor_change_wells += int(changed > 0)
        else:
            metrics["anchor_unit_accuracy"] = float("nan")
        for tolerance in event_totals:
            counts = [0, 0, 0]
            for boundary_id in range(1, 7):
                true_labels = np.where(mask, item["boundaries"], 0)
                pred_labels = np.where(mask, boundary_pred, 0)
                matched = match_events(
                    event_centers(true_labels, boundary_id),
                    event_centers(pred_labels, boundary_id),
                    item["md"],
                    tolerance,
                )
                counts = [a + b for a, b in zip(counts, matched)]
                event_totals[tolerance] = [a + b for a, b in zip(event_totals[tolerance], matched)]
            tp, fn, fp = counts
            metrics[f"boundary_f1_{int(tolerance)}ft"] = 2 * tp / max(2 * tp + fp + fn, 1)
        rows.append(metrics)
        if save_predictions:
            np.savez_compressed(
                output_dir / f"{well}.npz",
                md=item["md"], tvt=item["tvt"], eval_mask=mask,
                unit_true=item["units"], unit_pred=unit_pred, unit_prob=unit_prob,
                boundary_true=item["boundaries"], boundary_pred=boundary_pred,
                boundary_prob=boundary_prob,
            )
        if number % 25 == 0:
            print(f"[strat-support] evaluated {number}/{len(wells)}", flush=True)
    summary = confusion_metrics(aggregate)
    anchor_summary = confusion_metrics(anchor_aggregate)
    valid_all = []
    for row in rows:
        valid_all.append(row)
    frame = pd.DataFrame(valid_all)
    summary.update({
        "mean_well_macro_f1": float(frame.macro_f1.mean()),
        "mean_well_balanced_accuracy": float(frame.balanced_accuracy.mean()),
        "mean_well_ordinal_mae": float(frame.ordinal_mae.mean()),
        "mean_support_coverage": float(frame.support_coverage.mean()),
        "mean_oracle_support_coverage": float(frame.oracle_support_coverage.mean()),
        "median_support_width": float(frame.support_width_median.median()),
        "anchor_unit_accuracy": anchor_summary["accuracy"],
        "anchor_unit_balanced_accuracy": anchor_summary["balanced_accuracy"],
        "anchor_unit_macro_f1": anchor_summary["macro_f1"],
        "anchor_unit_change_wells": int(anchor_change_wells),
        "anchor_unit_mappable_wells": int(frame.anchor_unit_accuracy.notna().sum()),
        "anchor_unit_changed_point_fraction": float(anchor_changed_points / max(anchor_points, 1)),
    })
    for tolerance, (tp, fn, fp) in event_totals.items():
        summary[f"boundary_f1_{int(tolerance)}ft"] = 2 * tp / max(2 * tp + fp + fn, 1)
        summary[f"boundary_recall_{int(tolerance)}ft"] = tp / max(tp + fn, 1)
        summary[f"boundary_precision_{int(tolerance)}ft"] = tp / max(tp + fp, 1)
    return summary, frame, aggregate


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def markdown_report(summary: dict, matrix: np.ndarray, train_counts: np.ndarray, fold: int) -> str:
    majority = int(np.argmax(train_counts))
    majority_matrix = np.zeros_like(matrix)
    majority_matrix[:, majority] = matrix.sum(axis=1)
    majority_metrics = confusion_metrics(majority_matrix)
    lines = [
        f"# HiFormer stratigraphic support OOF - fold {fold}",
        "",
        "## Inputs and supervision",
        "",
        "- inference inputs: horizontal GR-derived channels only",
        "- training-only targets: six named surfaces and true TVT diagnostics",
        "- outputs: seven ordered units and six named boundaries",
        "- no TVT input, anchor blend, surface input, X/Y/Z input, or typewell input",
        "",
        "## OOF metrics",
        "",
        f"- point accuracy: {summary['accuracy']:.4f}",
        f"- point balanced accuracy: {summary['balanced_accuracy']:.4f}",
        f"- point macro F1: {summary['macro_f1']:.4f}",
        f"- mean per-well macro F1: {summary['mean_well_macro_f1']:.4f}",
        f"- mean ordinal class error: {summary['mean_well_ordinal_mae']:.4f}",
        f"- boundary F1 at 25 ft: {summary['boundary_f1_25ft']:.4f}",
        f"- boundary F1 at 50 ft: {summary['boundary_f1_50ft']:.4f}",
        f"- predicted-class typewell support coverage: {summary['mean_support_coverage']:.4f}",
        f"- true-class oracle support coverage: {summary['mean_oracle_support_coverage']:.4f}",
        f"- median candidate support width: {summary['median_support_width']:.2f} ft",
        f"- training majority unit: {majority}",
        f"- majority point accuracy: {majority_metrics['accuracy']:.4f}",
        f"- majority point macro F1: {majority_metrics['macro_f1']:.4f}",
        f"- known-anchor-unit accuracy: {summary['anchor_unit_accuracy']:.4f}",
        f"- known-anchor-unit macro F1: {summary['anchor_unit_macro_f1']:.4f}",
        f"- wells changing unit after anchor: {summary['anchor_unit_change_wells']}/{summary['anchor_unit_mappable_wells']}",
        "",
        "## Confusion matrix",
        "",
        "Rows are true units and columns are predicted units.",
        "",
        "```text",
        np.array2string(matrix),
        "```",
    ]
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> None:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir = Path(args.data_dir)
    npz_dir = Path(args.npz_dir) if args.npz_dir else None
    label_cache_dir = Path(args.label_cache_dir) if args.label_cache_dir else None
    if npz_dir is not None and (npz_dir / "train").exists():
        wells = sorted(p.stem for p in (npz_dir / "train").glob("*.npz"))
    else:
        wells = sorted(p.name.split("__")[0] for p in (data_dir / "train").glob("*__horizontal_well.csv"))
    folds = load_folds(Path(args.fold_map), wells)
    train_wells = [well for well in wells if folds.get(well) != args.fold]
    val_wells = [well for well in wells if folds.get(well) == args.fold]
    if args.limit_train:
        train_wells = train_wells[:args.limit_train]
    if args.limit_val:
        val_wells = val_wells[:args.limit_val]
    out_dir = Path(args.out_dir) / f"fold{args.fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[strat-support] device={device} train={len(train_wells)} val={len(val_wells)}", flush=True)

    store = Store(data_dir, args.boundary_radius_ft, npz_dir, label_cache_dir)
    sampler = BalancedCropSampler(train_wells, store, args.crop_len, args.seed)
    unit_weights = label_weights(train_wells, store, "units", 7, args.max_class_weight)
    boundary_weights = label_weights(train_wells, store, "boundaries", 7, args.max_boundary_weight)
    train_counts = np.zeros(7, np.int64)
    for well in train_wells:
        values = store.get(well)["units"]
        train_counts += np.bincount(values[values >= 0], minlength=7)
    print(f"[strat-support] unit_counts={train_counts.tolist()} unit_weights={unit_weights.tolist()}", flush=True)
    print(f"[strat-support] boundary_weights={boundary_weights.tolist()}", flush=True)

    cfg = StratigraphicSupportConfig(
        in_channels=8, embed_dim=args.embed_dim, out_dim=args.out_dim,
        num_heads=args.heads, mlp_expansion=args.mlp_expansion,
        dropout=args.dropout, attn_dropout=args.attn_dropout,
        drop_path=args.drop_path, kv_reduction=args.kv_reduction,
    )
    model = StratigraphicSupportHiFormer(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    unit_weight_t = torch.from_numpy(unit_weights).to(device)
    boundary_weight_t = torch.from_numpy(boundary_weights).to(device)
    if args.epoch_val_wells and args.epoch_val_wells < len(val_wells):
        subset_ids = np.unique(np.rint(np.linspace(0, len(val_wells) - 1, args.epoch_val_wells)).astype(int))
        validation_subset = [val_wells[index] for index in subset_ids]
    else:
        validation_subset = val_wells
    best = -math.inf; bad = 0
    log_path = out_dir / "history.jsonl"
    if log_path.exists():
        log_path.unlink()

    for epoch in range(1, args.epochs + 1):
        model.train(); start = time.time(); meters = []
        for step in range(1, args.steps_per_epoch + 1):
            x_np, unit_np, boundary_np = sampler.sample(args.batch_size)
            x = torch.from_numpy(x_np).to(device)
            unit = torch.from_numpy(unit_np).to(device)
            boundary = torch.from_numpy(boundary_np).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == "cuda"):
                output = model(x)
                unit_loss = F.cross_entropy(
                    output["unit_logits"].reshape(-1, 7), unit.reshape(-1),
                    weight=unit_weight_t, ignore_index=-100,
                )
                boundary_loss = F.cross_entropy(
                    output["boundary_logits"].reshape(-1, 7), boundary.reshape(-1),
                    weight=boundary_weight_t, ignore_index=-100,
                )
                loss = args.lambda_unit * unit_loss + args.lambda_boundary * boundary_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer); scaler.update()
            meters.append((float(loss.detach()), float(unit_loss.detach()), float(boundary_loss.detach())))
            if args.log_every and step % args.log_every == 0:
                mean = np.mean(meters, axis=0)
                print(f"[strat-support] epoch={epoch} step={step}/{args.steps_per_epoch} loss={mean[0]:.4f} unit={mean[1]:.4f} boundary={mean[2]:.4f}", flush=True)
        scheduler.step()
        metrics, _, _ = evaluate(model, validation_subset, store, device, args)
        score = metrics[args.select_metric]
        row = {"epoch": epoch, "seconds": time.time() - start, "lr": optimizer.param_groups[0]["lr"],
               "train_loss": float(np.mean(meters, axis=0)[0]), **metrics}
        append_jsonl(log_path, row)
        print(f"[strat-support] val epoch={epoch} macro_f1={metrics['macro_f1']:.4f} balanced={metrics['balanced_accuracy']:.4f} boundary50={metrics['boundary_f1_50ft']:.4f} support={metrics['mean_support_coverage']:.4f} best={best:.4f}", flush=True)
        if score > best:
            best = score; bad = 0
            torch.save({"model_state_dict": model.state_dict(), "model_config": asdict(cfg), "args": vars(args), "epoch": epoch, "score": score}, out_dir / "best.pt")
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                print(f"[strat-support] early_stop epoch={epoch} best={best:.4f}", flush=True)
                break

    checkpoint = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    summary, per_well, matrix = evaluate(model, val_wells, store, device, args, save_predictions=True)
    summary.update({"fold": args.fold, "best_epoch": int(checkpoint["epoch"]), "best_subset_score": float(checkpoint["score"]),
                    "train_wells": len(train_wells), "validation_wells": len(val_wells)})
    per_well.to_csv(out_dir / "per_well_metrics.csv", index=False)
    np.savetxt(out_dir / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report = markdown_report(summary, matrix, train_counts, args.fold)
    (out_dir / "report.md").write_text(report, encoding="utf-8")
    (out_dir / "config.json").write_text(json.dumps({"model": asdict(cfg), **vars(args)}, indent=2), encoding="utf-8")
    print(report, flush=True)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data/raw/rogii-wellbore-geology-prediction")
    p.add_argument("--npz-dir", default="data/npz/rogii")
    p.add_argument("--label-cache-dir", default="data/npz/stratigraphic_support_v1")
    p.add_argument("--fold-map", default="outputs/hiformer_grouped_folds_v11.json")
    p.add_argument("--out-dir", default="outputs/hiformer_stratigraphic_support_oof_v1")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="")
    p.add_argument("--limit-train", type=int, default=0)
    p.add_argument("--limit-val", type=int, default=0)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--steps-per-epoch", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--crop-len", type=int, default=1024)
    p.add_argument("--val-chunk-len", type=int, default=4096)
    p.add_argument("--val-context", type=int, default=512)
    p.add_argument("--epoch-val-wells", type=int, default=40)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--out-dim", type=int, default=64)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--mlp-expansion", type=int, default=4)
    p.add_argument("--kv-reduction", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.08)
    p.add_argument("--attn-dropout", type=float, default=0.05)
    p.add_argument("--drop-path", type=float, default=0.05)
    p.add_argument("--lambda-unit", type=float, default=0.8)
    p.add_argument("--lambda-boundary", type=float, default=0.2)
    p.add_argument("--boundary-radius-ft", type=float, default=3.0)
    p.add_argument("--max-class-weight", type=float, default=30.0)
    p.add_argument("--max-boundary-weight", type=float, default=40.0)
    p.add_argument("--support-margin-ft", type=float, default=10.0)
    p.add_argument("--select-metric", default="macro_f1")
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--amp", action="store_true")
    return p


if __name__ == "__main__":
    run(parser().parse_args())
