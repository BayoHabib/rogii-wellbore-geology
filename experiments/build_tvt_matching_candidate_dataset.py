#!/usr/bin/env python3
"""Build a candidate-based TVT/Typewell matching dataset.

The goal is to stop training the matcher as a free MD -> TVT regression and
instead expose the ambiguities directly:

  query GR_h window around an MD sample
  candidate GR_type windows around several TVT candidates
  labels that identify the true match, near negatives, hard GR negatives,
  far negatives, and the anchor candidate.

This dataset is meant for a later contrastive/ranking matcher. TVT_true is used
only to construct supervised candidate labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_raw_gr_correspondence_matrix import finite_interp, robust_z  # noqa: E402


TYPE_POSITIVE = 0
TYPE_NEAR_NEG = 1
TYPE_HARD_GR_NEG = 2
TYPE_FAR_NEG = 3
TYPE_ANCHOR = 4
TYPE_ANCHOR_NEAR = 5


@dataclass
class Config:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/tvt_matching_candidate_dataset"
    jobs: int = 8
    max_wells: int = 0
    max_queries_per_well: int = 128
    query_stride: int = 16
    window_md_ft: float = 180.0
    window_tvt_ft: float = 80.0
    patch_points: int = 65
    typewell_step_ft: float = 2.0
    positive_sigma_ft: float = 2.0
    fine_true_offsets_ft: str = "2,4,6,8,12"
    anchor_near_offsets_ft: str = "2,4,6,8,12"
    near_min_ft: float = 8.0
    near_max_ft: float = 40.0
    hard_min_ft: float = 60.0
    far_min_ft: float = 180.0
    n_near: int = 2
    n_hard: int = 4
    n_far: int = 2
    include_anchor: bool = True
    shard_rows: int = 20000
    plot_examples: int = 12
    seed: int = 42


def finite_fill(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    ok = np.isfinite(x)
    if ok.all():
        return x.astype(np.float32)
    if ok.sum() == 0:
        return np.zeros_like(x, dtype=np.float32)
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok]).astype(np.float32)


def safe_gradient(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    y = finite_fill(y)
    x = finite_fill(x)
    if len(y) < 3:
        return np.zeros(len(y), dtype=np.float32)
    return np.gradient(y, x).astype(np.float32)


def sample_windows(axis: np.ndarray, signal: np.ndarray, centers: np.ndarray, half_width: float, patch_points: int) -> np.ndarray:
    rel = np.linspace(-float(half_width), float(half_width), int(patch_points), dtype=np.float32)
    out = np.empty((len(centers), int(patch_points)), dtype=np.float32)
    for i, c in enumerate(np.asarray(centers, dtype=float)):
        out[i] = finite_interp(c + rel, axis, signal).astype(np.float32)
    return out


def patch_descriptor(patches: np.ndarray) -> np.ndarray:
    x = np.asarray(patches, dtype=np.float32)
    med = np.nanmedian(x, axis=1, keepdims=True)
    mad = np.nanmedian(np.abs(x - med), axis=1, keepdims=True)
    scale = 1.4826 * mad
    std = np.nanstd(x, axis=1, keepdims=True)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, std)
    scale = np.where(np.isfinite(scale) & (scale > 1e-6), scale, 1.0)
    z = np.nan_to_num((x - med) / scale, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    dz = np.gradient(z, axis=1).astype(np.float32)
    desc = np.concatenate([z, 0.35 * dz], axis=1)
    desc = desc - desc.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    return (desc / np.maximum(norm, 1e-6)).astype(np.float32)


def finite_unique_typewell(tvt: np.ndarray, gr: np.ndarray, step_ft: float) -> tuple[np.ndarray, np.ndarray]:
    tvt = np.asarray(tvt, dtype=float)
    gr = finite_fill(np.asarray(gr, dtype=np.float32)).astype(float)
    ok = np.isfinite(tvt) & np.isfinite(gr)
    tvt = tvt[ok]
    gr = gr[ok]
    if len(tvt) < 3:
        raise ValueError("not enough typewell samples")
    order = np.argsort(tvt)
    tvt = tvt[order]
    gr = gr[order]
    keep = np.r_[True, np.diff(tvt) > 1e-9]
    tvt = tvt[keep]
    gr = gr[keep]
    if float(step_ft) > 0:
        grid = np.arange(float(tvt[0]), float(tvt[-1]) + 0.5 * float(step_ft), float(step_ft), dtype=np.float32)
        gr = np.interp(grid, tvt, gr).astype(np.float32)
        tvt = grid.astype(np.float32)
    return tvt.astype(np.float32), gr.astype(np.float32)


def choose_query_indices(md: np.ndarray, eval_mask: np.ndarray, max_queries: int, stride: int, seed: int) -> np.ndarray:
    idx = np.flatnonzero(eval_mask & np.isfinite(md))
    if len(idx) == 0:
        return idx
    idx = idx[:: max(1, int(stride))]
    if len(idx) > int(max_queries):
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(idx, size=int(max_queries), replace=False))
    return idx.astype(np.int64)


def anchor_tvt_value(tvt_input: np.ndarray) -> tuple[float, int]:
    vis = np.flatnonzero(np.isfinite(tvt_input))
    if len(vis) == 0:
        return float("nan"), 0
    idx = int(vis[-1])
    return float(tvt_input[idx]), idx


def trajectory_at_indices(zf: Any, idx: np.ndarray, anchor_idx: int) -> np.ndarray:
    md = np.asarray(zf["h_MD"], dtype=np.float32)
    x = np.asarray(zf["h_X"], dtype=np.float32)
    y = np.asarray(zf["h_Y"], dtype=np.float32)
    z = np.asarray(zf["h_Z"], dtype=np.float32)
    dx = x - float(x[anchor_idx])
    dy = y - float(y[anchor_idx])
    dz = z - float(z[anchor_idx])
    dmd = md - float(md[anchor_idx])
    dx_dmd = safe_gradient(x, md)
    dy_dmd = safe_gradient(y, md)
    dz_dmd = safe_gradient(z, md)
    xy_speed = np.sqrt(dx_dmd**2 + dy_dmd**2).astype(np.float32)
    speed_3d = np.sqrt(dx_dmd**2 + dy_dmd**2 + dz_dmd**2).astype(np.float32)
    inc_proxy = (np.abs(dz_dmd) / np.maximum(speed_3d, 1e-6)).astype(np.float32)
    azimuth = np.unwrap(np.arctan2(dy_dmd, dx_dmd)).astype(np.float32)
    dogleg = np.abs(safe_gradient(azimuth, md)).astype(np.float32)
    feats = np.column_stack([dmd, dx, dy, dz, np.sqrt(dx**2 + dy**2), dx_dmd, dy_dmd, dz_dmd, xy_speed, inc_proxy, dogleg])
    # Per-well robust normalization keeps magnitudes comparable without leaking target.
    out = []
    for c in range(feats.shape[1]):
        out.append(robust_z(feats[:, c])[idx])
    return np.column_stack(out).astype(np.float32)


def nearest_indices(grid: np.ndarray, values: np.ndarray) -> np.ndarray:
    j = np.searchsorted(grid, values)
    j = np.clip(j, 0, len(grid) - 1)
    left = np.clip(j - 1, 0, len(grid) - 1)
    use_left = np.abs(grid[left] - values) < np.abs(grid[j] - values)
    j = j.copy()
    j[use_left] = left[use_left]
    return j.astype(np.int64)


def parse_offsets(text: str) -> list[float]:
    vals = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        val = abs(float(part))
        if val > 0:
            vals.append(val)
    return vals


def append_offset_candidates(
    cand: list[int],
    types: list[int],
    grid: np.ndarray,
    center_tvt: float,
    offsets: list[float],
    type_id: int,
) -> None:
    if not np.isfinite(center_tvt):
        return
    vals = []
    for off in offsets:
        vals.extend([float(center_tvt) - off, float(center_tvt) + off])
    if not vals:
        return
    idx = nearest_indices(grid, np.asarray(vals, dtype=np.float32))
    cand.extend(int(x) for x in idx)
    types.extend([type_id] * len(idx))


def candidate_type_priority(type_id: int) -> int:
    priority = {
        TYPE_POSITIVE: 0,
        TYPE_ANCHOR: 1,
        TYPE_ANCHOR_NEAR: 2,
        TYPE_NEAR_NEG: 3,
        TYPE_HARD_GR_NEG: 4,
        TYPE_FAR_NEG: 5,
    }
    return priority.get(int(type_id), 99)


def sample_candidate_indices(
    tvt_grid: np.ndarray,
    sim_row: np.ndarray,
    true_tvt: float,
    anchor_tvt: float,
    cfg: Config,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    grid = np.asarray(tvt_grid, dtype=np.float32)
    dist = np.abs(grid - float(true_tvt))
    cand: list[int] = []
    types: list[int] = []

    pos = int(nearest_indices(grid, np.asarray([true_tvt], dtype=np.float32))[0])
    cand.append(pos)
    types.append(TYPE_POSITIVE)

    append_offset_candidates(cand, types, grid, float(true_tvt), parse_offsets(cfg.fine_true_offsets_ft), TYPE_NEAR_NEG)

    near_pool = np.flatnonzero((dist >= float(cfg.near_min_ft)) & (dist <= float(cfg.near_max_ft)))
    if len(near_pool):
        take = rng.choice(near_pool, size=min(int(cfg.n_near), len(near_pool)), replace=False)
        cand.extend(int(x) for x in take)
        types.extend([TYPE_NEAR_NEG] * len(take))

    hard_pool = np.flatnonzero(dist >= float(cfg.hard_min_ft))
    if len(hard_pool):
        order = hard_pool[np.argsort(sim_row[hard_pool])[::-1]]
        take = order[: int(cfg.n_hard)]
        cand.extend(int(x) for x in take)
        types.extend([TYPE_HARD_GR_NEG] * len(take))

    far_pool = np.flatnonzero(dist >= float(cfg.far_min_ft))
    if len(far_pool):
        take = rng.choice(far_pool, size=min(int(cfg.n_far), len(far_pool)), replace=False)
        cand.extend(int(x) for x in take)
        types.extend([TYPE_FAR_NEG] * len(take))

    if cfg.include_anchor and np.isfinite(anchor_tvt):
        anc = int(nearest_indices(grid, np.asarray([anchor_tvt], dtype=np.float32))[0])
        cand.append(anc)
        types.append(TYPE_ANCHOR)
        append_offset_candidates(
            cand,
            types,
            grid,
            float(anchor_tvt),
            parse_offsets(cfg.anchor_near_offsets_ft),
            TYPE_ANCHOR_NEAR,
        )

    # Ensure fixed K by filling with next-best hard negatives or positive repeats.
    target_k = (
        1
        + 2 * len(parse_offsets(cfg.fine_true_offsets_ft))
        + int(cfg.n_near)
        + int(cfg.n_hard)
        + int(cfg.n_far)
        + (1 if cfg.include_anchor else 0)
        + (2 * len(parse_offsets(cfg.anchor_near_offsets_ft)) if cfg.include_anchor else 0)
    )
    used = set()
    uniq_cand: list[int] = []
    uniq_types: list[int] = []
    for c, t in zip(cand, types):
        key = int(c)
        if key in used:
            pos_existing = uniq_cand.index(key)
            if candidate_type_priority(t) < candidate_type_priority(uniq_types[pos_existing]):
                uniq_types[pos_existing] = int(t)
            continue
        used.add(key)
        uniq_cand.append(key)
        uniq_types.append(t)
    if len(uniq_cand) < target_k:
        fill_pool = np.argsort(sim_row)[::-1]
        for c in fill_pool:
            if int(c) in used:
                continue
            used.add(int(c))
            uniq_cand.append(int(c))
            uniq_types.append(TYPE_HARD_GR_NEG if dist[int(c)] >= cfg.hard_min_ft else TYPE_NEAR_NEG)
            if len(uniq_cand) >= target_k:
                break
    while len(uniq_cand) < target_k:
        uniq_cand.append(pos)
        uniq_types.append(TYPE_POSITIVE)
    return np.asarray(uniq_cand[:target_k], dtype=np.int64), np.asarray(uniq_types[:target_k], dtype=np.int64)


def process_well(path_str: str, cfg_dict: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, Any], str | None]:
    cfg = Config(**cfg_dict)
    path = Path(path_str)
    try:
        with np.load(path, allow_pickle=False) as zf:
            well = str(zf["well_id"].item()) if "well_id" in zf.files else path.stem
            md = np.asarray(zf["h_MD"], dtype=np.float32)
            gr_h = finite_fill(np.asarray(zf["h_GR"], dtype=np.float32))
            tvt_true = np.asarray(zf["h_TVT"], dtype=np.float32)
            tvt_input = np.asarray(zf["h_TVT_input"], dtype=np.float32)
            eval_mask = np.asarray(zf["h_eval_mask"], dtype=bool) if "h_eval_mask" in zf.files else ~np.isfinite(tvt_input)
            anchor_tvt, anchor_idx = anchor_tvt_value(tvt_input)
            tvt_grid, gr_t = finite_unique_typewell(zf["t_TVT"], zf["t_GR"], cfg.typewell_step_ft)

            stable_hash = int(hashlib.sha1(well.encode("utf-8")).hexdigest()[:8], 16)
            seed = (stable_hash + int(cfg.seed)) % (2**32)
            q_idx = choose_query_indices(md, eval_mask & np.isfinite(tvt_true) & np.isfinite(gr_h), cfg.max_queries_per_well, cfg.query_stride, seed)
            if len(q_idx) == 0:
                raise ValueError("no query indices")

            q_centers_md = md[q_idx]
            q_patches = sample_windows(md, robust_z(gr_h), q_centers_md, cfg.window_md_ft / 2.0, cfg.patch_points)
            t_patches = sample_windows(tvt_grid, robust_z(gr_t), tvt_grid, cfg.window_tvt_ft / 2.0, cfg.patch_points)
            q_desc = patch_descriptor(q_patches)
            t_desc = patch_descriptor(t_patches)
            sim = (q_desc @ t_desc.T).astype(np.float32)

            rng = np.random.default_rng(seed)
            k_total = (
                1
                + 2 * len(parse_offsets(cfg.fine_true_offsets_ft))
                + cfg.n_near
                + cfg.n_hard
                + cfg.n_far
                + (1 if cfg.include_anchor else 0)
                + (2 * len(parse_offsets(cfg.anchor_near_offsets_ft)) if cfg.include_anchor else 0)
            )
            candidate_idx = np.empty((len(q_idx), k_total), dtype=np.int64)
            candidate_type = np.empty((len(q_idx), k_total), dtype=np.int64)
            for r, i in enumerate(q_idx):
                ci, ct = sample_candidate_indices(tvt_grid, sim[r], float(tvt_true[i]), anchor_tvt, cfg, rng)
                candidate_idx[r] = ci
                candidate_type[r] = ct

            cand_tvt = tvt_grid[candidate_idx]
            cand_gr = t_patches[candidate_idx]
            true = tvt_true[q_idx]
            labels = np.exp(-0.5 * ((cand_tvt - true[:, None]) / max(float(cfg.positive_sigma_ft), 1e-6)) ** 2).astype(np.float32)
            raw_sim = np.take_along_axis(sim, candidate_idx, axis=1).astype(np.float32)
            pos_idx = nearest_indices(tvt_grid, true)
            pos_sim = sim[np.arange(len(q_idx)), pos_idx]
            hard_mask = (candidate_type == TYPE_HARD_GR_NEG)
            hard_beats_pos = ((raw_sim > pos_sim[:, None]) & hard_mask).sum(axis=1).astype(np.float32)
            pos_rank = (1 + np.sum(sim > pos_sim[:, None], axis=1)).astype(np.float32)

            data = {
                "query_gr": q_patches.astype(np.float32),
                "candidate_gr": cand_gr.astype(np.float32),
                "trajectory": trajectory_at_indices(zf, q_idx, anchor_idx),
                "candidate_tvt": cand_tvt.astype(np.float32),
                "true_tvt": true.astype(np.float32),
                "anchor_tvt": np.full(len(q_idx), anchor_tvt, dtype=np.float32),
                "md": md[q_idx].astype(np.float32),
                "labels": labels,
                "candidate_type": candidate_type.astype(np.int16),
                "raw_gr_similarity": raw_sim.astype(np.float32),
                "well_id": np.asarray([well] * len(q_idx)),
            }
            summary = {
                "well": well,
                "n_queries": int(len(q_idx)),
                "raw_pos_rank_median": float(np.nanmedian(pos_rank)),
                "raw_pos_rank_p90": float(np.nanpercentile(pos_rank, 90)),
                "hard_beats_pos_mean": float(np.nanmean(hard_beats_pos)),
                "hard_beats_pos_frac": float(np.mean(hard_beats_pos > 0)),
                "anchor_tvt": anchor_tvt,
            }
            return data, summary, None
    except Exception:
        return {}, {"well": path.stem, "error": traceback.format_exc()}, traceback.format_exc()


def concat_rows(chunks: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = chunks[0].keys()
    return {k: np.concatenate([c[k] for c in chunks], axis=0) for k in keys}


def write_shards(chunks: list[dict[str, np.ndarray]], out_dir: Path, shard_rows: int) -> list[Path]:
    all_data = concat_rows(chunks)
    n = len(all_data["true_tvt"])
    paths = []
    for s, start in enumerate(range(0, n, int(shard_rows))):
        end = min(n, start + int(shard_rows))
        shard = {k: v[start:end] for k, v in all_data.items()}
        p = out_dir / f"matching_candidates_shard{s:03d}.npz"
        np.savez_compressed(p, **shard)
        paths.append(p)
    return paths


def plot_examples(chunks: list[dict[str, np.ndarray]], out_dir: Path, count: int) -> list[Path]:
    if not chunks or count <= 0:
        return []
    data = concat_rows(chunks)
    n = len(data["true_tvt"])
    rng = np.random.default_rng(123)
    idx = rng.choice(np.arange(n), size=min(count, n), replace=False)
    paths = []
    plot_dir = out_dir / "examples"
    plot_dir.mkdir(parents=True, exist_ok=True)
    type_names = {
        TYPE_POSITIVE: "positive",
        TYPE_NEAR_NEG: "near",
        TYPE_HARD_GR_NEG: "hard",
        TYPE_FAR_NEG: "far",
        TYPE_ANCHOR: "anchor",
        TYPE_ANCHOR_NEAR: "anchor_near",
    }
    for nfig, i in enumerate(idx):
        q = data["query_gr"][i]
        cands = data["candidate_gr"][i]
        tvts = data["candidate_tvt"][i]
        labels = data["labels"][i]
        ctypes = data["candidate_type"][i]
        sims = data["raw_gr_similarity"][i]
        fig, axes = plt.subplots(cands.shape[0] + 1, 1, figsize=(11, 1.6 * (cands.shape[0] + 1)), sharex=True)
        axes[0].plot(q, color="black", lw=1.0)
        axes[0].set_title(
            f"{data['well_id'][i]} MD={data['md'][i]:.1f} true={data['true_tvt'][i]:.1f} anchor={data['anchor_tvt'][i]:.1f}"
        )
        axes[0].set_ylabel("query")
        for k, ax in enumerate(axes[1:]):
            ax.plot(cands[k], color="tab:blue", lw=1.0)
            ax.set_ylabel(type_names.get(int(ctypes[k]), str(int(ctypes[k]))))
            ax.set_title(f"TVT={tvts[k]:.1f} label={labels[k]:.3f} raw_sim={sims[k]:.3f}", fontsize=9)
        axes[-1].set_xlabel("patch sample")
        fig.tight_layout()
        p = plot_dir / f"candidate_set_{nfig:02d}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    return paths


def run(cfg: Config) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    paths = sorted((Path(cfg.npz_root) / cfg.split).glob("*.npz"))
    if cfg.max_wells > 0:
        paths = paths[: cfg.max_wells]
    if not paths:
        raise FileNotFoundError(f"No NPZ files found under {Path(cfg.npz_root) / cfg.split}")

    chunks: list[dict[str, np.ndarray]] = []
    summaries: list[dict[str, Any]] = []
    errors: list[str] = []
    with ProcessPoolExecutor(max_workers=max(1, int(cfg.jobs))) as ex:
        futs = {ex.submit(process_well, str(p), asdict(cfg)): p for p in paths}
        for n, fut in enumerate(as_completed(futs), start=1):
            data, summary, err = fut.result()
            summaries.append(summary)
            if data:
                chunks.append(data)
            if err is not None:
                errors.append(err)
            if n == 1 or n % 25 == 0 or n == len(paths):
                rows = sum(len(c["true_tvt"]) for c in chunks)
                print(f"[match-dataset] {n}/{len(paths)} wells rows={rows} errors={len(errors)}", flush=True)

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out_dir / "per_well_dataset_summary.csv", index=False)
    shard_paths = write_shards(chunks, out_dir, cfg.shard_rows) if chunks else []
    figures = plot_examples(chunks, out_dir, cfg.plot_examples)
    total_rows = int(sum(len(c["true_tvt"]) for c in chunks))
    meta = {
        "config": asdict(cfg),
        "n_wells": int(len(paths)),
        "n_good_wells": int(len(chunks)),
        "n_errors": int(len(errors)),
        "n_rows": total_rows,
        "candidate_types": {
            "positive": TYPE_POSITIVE,
            "near_negative": TYPE_NEAR_NEG,
            "hard_gr_negative": TYPE_HARD_GR_NEG,
            "far_negative": TYPE_FAR_NEG,
            "anchor": TYPE_ANCHOR,
            "anchor_near": TYPE_ANCHOR_NEAR,
        },
        "shards": [p.name for p in shard_paths],
        "figures": [p.as_posix() for p in figures],
    }
    (out_dir / "dataset_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    lines = [
        "# TVT Matching Candidate Dataset",
        "",
        f"- rows: {total_rows}",
        f"- shards: {len(shard_paths)}",
        f"- good wells: {len(chunks)} / {len(paths)}",
        "",
        "## Raw GR Ambiguity",
        "",
    ]
    if not summary_df.empty and "raw_pos_rank_median" in summary_df:
        cols = ["raw_pos_rank_median", "raw_pos_rank_p90", "hard_beats_pos_mean", "hard_beats_pos_frac"]
        lines.append(summary_df[cols].describe(percentiles=[0.1, 0.5, 0.9]).to_csv())
    lines.extend(["", "## Figures", ""])
    for p in figures:
        lines.append(f"- `{p.as_posix()}`")
    if errors:
        lines.extend(["", "## Errors", ""])
        lines.extend(errors[:10])
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:20]), flush=True)
    print(f"[match-dataset] wrote {out_dir}", flush=True)


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    defaults = Config()
    for field, value in asdict(defaults).items():
        arg = "--" + field.replace("_", "-")
        if isinstance(value, bool):
            ap.add_argument(arg, action="store_true" if not value else "store_false", default=value)
        else:
            ap.add_argument(arg, type=type(value), default=value)
    return ap


def main() -> None:
    args = build_argparser().parse_args()
    run(Config(**vars(args)))


if __name__ == "__main__":
    main()
