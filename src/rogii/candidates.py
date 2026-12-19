"""Candidate generation for explicit stratigraphic alignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .alignment import add_anchor_prior, pointwise_argmax, viterbi_decode
from .anchors import build_all_anchors
from .gr_scoring import compute_gr_score_matrix


@dataclass(frozen=True)
class AlignmentConfig:
    """Configuration for one GR/typewell alignment candidate."""

    name: str
    radius: int
    sigma_geo: float
    max_step: float
    transition_penalty: float
    gr_weight: float
    anchor_name: str = "anchor_const"
    decoder: str = "viterbi"


def default_alignment_configs() -> list[AlignmentConfig]:
    """Small, safe candidate set based on Phase 5 diagnostics."""

    configs = []
    for radius in (25, 50, 100):
        for sigma in (5.0, 10.0):
            for gr_weight in (0.1, 0.25, 0.5):
                configs.append(
                    AlignmentConfig(
                        name=f"viterbi_r{radius}_s{int(sigma)}_gw{str(gr_weight).replace('.', 'p')}",
                        radius=radius,
                        sigma_geo=sigma,
                        max_step=0.5,
                        transition_penalty=0.05,
                        gr_weight=gr_weight,
                    )
                )
    configs.append(
        AlignmentConfig(
            name="gr_pointwise_r50_s5_gw0p1",
            radius=50,
            sigma_geo=5.0,
            max_step=0.5,
            transition_penalty=0.05,
            gr_weight=0.1,
            decoder="pointwise",
        )
    )
    return configs


def generate_alignment_candidates(
    horizontal: pd.DataFrame,
    typewell: pd.DataFrame,
    known_mask: np.ndarray,
    eval_mask: np.ndarray,
    configs: list[AlignmentConfig],
    target_len: int = 101,
    include_surface_anchors: bool = False,
) -> pd.DataFrame:
    """Generate candidate TVT trajectories for one well/cut in long format."""

    eval_idx = np.flatnonzero(eval_mask)
    if len(eval_idx) == 0:
        return pd.DataFrame()

    anchors = build_all_anchors(horizontal, known_mask)
    if not include_surface_anchors:
        anchors = {k: v for k, v in anchors.items() if not k.startswith("anchor_surface_")}

    rows = []
    md_eval = horizontal.loc[eval_idx, "MD"].to_numpy(float) if "MD" in horizontal.columns else eval_idx.astype(float)
    true_eval = horizontal.loc[eval_idx, "TVT"].to_numpy(float) if "TVT" in horizontal.columns else np.full(len(eval_idx), np.nan)
    row_index = horizontal.loc[eval_idx, "row_index"].to_numpy(int) if "row_index" in horizontal.columns else eval_idx

    for name, pred_all in anchors.items():
        pred = pred_all[eval_idx]
        rows.append(
            pd.DataFrame(
                {
                    "row_index": row_index,
                    "MD": md_eval,
                    "TVT_true": true_eval,
                    "candidate": name,
                    "TVT_pred": pred,
                    "source": "anchor",
                    "radius": np.nan,
                    "sigma_geo": np.nan,
                    "max_step": np.nan,
                    "transition_penalty": np.nan,
                    "gr_weight": np.nan,
                    "anchor_name": name,
                }
            )
        )

    if not configs:
        return pd.concat(rows, ignore_index=True)

    h_gr = horizontal.loc[eval_idx, "GR"].to_numpy(float)
    t_gr = typewell["GR"].to_numpy(float)
    tvt_grid = typewell["TVT"].to_numpy(float)
    score_cache: dict[int, np.ndarray] = {}

    for cfg in configs:
        if cfg.anchor_name not in anchors:
            continue
        if cfg.radius not in score_cache:
            score_cache[cfg.radius] = compute_gr_score_matrix(
                h_gr,
                t_gr,
                radius_h=cfg.radius,
                radius_t=cfg.radius,
                target_len=target_len,
            )
        gr_score = score_cache[cfg.radius]
        anchor_eval = anchors[cfg.anchor_name][eval_idx]
        total = add_anchor_prior(
            gr_score,
            tvt_grid=tvt_grid,
            anchor=anchor_eval,
            sigma_geo=cfg.sigma_geo,
            gr_weight=cfg.gr_weight,
        )
        if cfg.decoder == "pointwise":
            pred = pointwise_argmax(total, tvt_grid)
        elif cfg.decoder == "viterbi":
            pred = viterbi_decode(
                total,
                tvt_grid=tvt_grid,
                max_step=cfg.max_step,
                transition_penalty=cfg.transition_penalty,
            )
        else:
            raise ValueError(f"unknown decoder: {cfg.decoder}")

        rows.append(
            pd.DataFrame(
                {
                    "row_index": row_index,
                    "MD": md_eval,
                    "TVT_true": true_eval,
                    "candidate": cfg.name,
                    "TVT_pred": pred,
                    "source": cfg.decoder,
                    "radius": cfg.radius,
                    "sigma_geo": cfg.sigma_geo,
                    "max_step": cfg.max_step,
                    "transition_penalty": cfg.transition_penalty,
                    "gr_weight": cfg.gr_weight,
                    "anchor_name": cfg.anchor_name,
                }
            )
        )

    return pd.concat(rows, ignore_index=True)

