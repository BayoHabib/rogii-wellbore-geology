"""Semi-Markov TVT completion search with dynamic GR history."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from models.gr_typewell_particle_filter import resolve_pf_device
from models.segment_typewell_particle_filter import (
    _as_float_tensor,
    interpolate_typewell_path,
    sample_typewell_supported,
)


@dataclass(frozen=True)
class TVTCompletionPFConfig:
    beam_width: int = 32
    tvt_step_ft: float = 1.0
    completion_lengths_md_ft: tuple[float, ...] = (
        16.0, 24.0, 32.0, 48.0, 64.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0
    )
    # Free-amplitude generation. Baseline proposes only +/-tvt_step_ft per
    # completion, so a real move of -6 ft has to be chained from six unit steps,
    # each individually ambiguous. When set, each completion instead proposes
    # this grid of signed TVT displacement magnitudes (both signs), letting the
    # projection<->GR_h match select the amplitude directly. Empty = baseline.
    completion_amplitudes_ft: tuple[float, ...] = ()
    completion_shapes: tuple[str, ...] = ("linear", "smoothstep")
    history_horizon_md_ft: float = 512.0
    completion_mass: float = 0.30
    visible_decay_power: float = 1.0
    completion_score_weight: float = 0.50
    history_score_weight: float = 0.50
    maximum_completion_steps: int = 256
    minimum_completion_points: int = 3
    diagnostic_candidates: int = 32
    pruning_strategy: str = "diverse"
    diversity_weight: float = 0.35
    mode_score_tolerance: float = 2.0
    include_anchor_candidate: bool = True
    # Stability fallback: when the projected Typewell is near-flat (a stable / low
    # dTVT hypothesis such as the anchor), NCC is undefined and collapses to ~0,
    # so any oscillating alias with a spurious NCC wins. The blend below replaces
    # that degenerate regime with a flat-agreement term scored against the
    # Typewell GR amplitude. Weight 0 keeps the baseline bit-exact.
    stability_prior_weight: float = 0.0
    stability_contrast_frac: float = 0.25
    # Perturbation tolerance: GR_h and the Typewell differ in resolution and
    # appearance, so a wrong warp can win NCC by imitating the fine GR wiggles.
    # Low-pass both the observed GR and the projected Typewell to a common MD
    # band before scoring, so only regime-scale structure drives selection and
    # small GR perturbations are accepted rather than chased. 0 keeps baseline.
    # This is the MAX band; when gr_adaptive_tolerance is on it is scaled down
    # per window by the local GR regime signal.
    gr_smoothing_md_ft: float = 0.0
    # Regime-adaptive tolerance. A flat global band helps stable sections but
    # destroys drifts (coarse structure biases toward staying put). The local
    # observed-GR amplitude relative to the Typewell separates regimes (moving
    # sections have larger GR amplitude, AUC~0.84 on 773 wells), so tolerance is
    # keyed to it: full band where GR is low-amplitude perturbation (stable),
    # none where GR is high-amplitude structure (drift). Inference-safe (GR-only).
    gr_adaptive_tolerance: bool = False
    gr_regime_ratio_lo: float = 0.15
    gr_regime_ratio_hi: float = 0.40
    # Support-aware Typewell projection. Point interpolation aliases when the
    # path sweeps a wide TVT interval per MD step; averaging the Typewell over
    # the swept interval (half-width = 0.5*|dTVT| + aperture) anti-aliases and
    # matches GR_h resolution. False keeps point interpolation (baseline).
    typewell_support_aware: bool = False
    typewell_aperture_ft: float = 0.0


@dataclass
class TVTCompletionPFResult:
    tvt_estimate: Tensor
    completion_start_index: Tensor
    completion_end_index: Tensor
    completion_direction: Tensor
    completion_history_ncc: Tensor
    completion_local_ncc: Tensor
    completion_score: Tensor
    candidate_tvt: Tensor
    candidate_score: Tensor
    candidate_history_ncc: Tensor
    candidate_local_ncc: Tensor
    retained_mode_count: Tensor
    evaluated_candidates: int
    device: str


def _row_weighted_stats(x: Tensor, y: Tensor, weight: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Weighted NCC plus the weighted standard deviations of both signals.

    Returns ``(ncc, x_std, y_std)`` where ``x`` is the observed GR and ``y`` the
    projected Typewell. The standard deviations expose the degeneracy the NCC
    hides: a near-zero ``y_std`` means the hypothesis predicts an essentially
    flat GR, so the correlation carries no information.
    """
    total = weight.sum(dim=-1).clamp_min(1.0e-6)
    x_mean = (weight * x).sum(dim=-1) / total
    y_mean = (weight * y).sum(dim=-1) / total
    x0 = x - x_mean[:, None]
    y0 = y - y_mean[:, None]
    x_ss = (weight * x0.square()).sum(dim=-1)
    y_ss = (weight * y0.square()).sum(dim=-1)
    numerator = (weight * x0 * y0).sum(dim=-1)
    denominator = torch.sqrt((x_ss * y_ss).clamp_min(1.0e-8))
    ncc = (numerator / denominator).clamp(-1.0, 1.0)
    x_std = (x_ss / total).clamp_min(0.0).sqrt()
    y_std = (y_ss / total).clamp_min(0.0).sqrt()
    return ncc, x_std, y_std


def _row_weighted_ncc(x: Tensor, y: Tensor, weight: Tensor) -> Tensor:
    return _row_weighted_stats(x, y, weight)[0]


def _stability_adjusted_score(
    ncc: Tensor,
    observed_std: Tensor,
    projected_std: Tensor,
    typewell_std: Tensor,
    cfg: TVTCompletionPFConfig,
) -> Tensor:
    """Blend the raw NCC with a flat-agreement term for near-flat projections.

    ``info`` is the informativeness of the projected Typewell: ~1 when it carries
    real GR contrast (score stays the raw NCC), ~0 when it is near-flat. In the
    flat regime the score falls back to ``flat_agreement``, the product of two
    factors that both have to hold for a stable hypothesis to win:

    - ``observed_flatness``: the observed GR is itself low-contrast relative to
      the Typewell amplitude, so there is genuinely no GR structure to explain;
    - ``parsimony``: the hypothesis moves as little TVT as possible. Without this
      term the anchor and a hypothesis that drifts a foot both look "flat" and a
      diversity tie-break drifts away from the stable truth.

    The correction acts solely on low-info rows and is scaled by
    ``stability_prior_weight`` (0 -> exact NCC). On drifting wells the projection
    is informative (``info`` high) and the observed GR is contrasted
    (``observed_flatness`` low), so the flat prior stays inactive by two
    independent guards.
    """
    if float(cfg.stability_prior_weight) <= 0.0:
        return ncc
    scale = typewell_std.clamp_min(1.0e-6)
    contrast = (float(cfg.stability_contrast_frac) * scale).clamp_min(1.0e-6)
    info = projected_std / (projected_std + contrast)
    observed_flatness = 1.0 - (observed_std / scale).clamp(0.0, 1.0)
    parsimony = 1.0 - (projected_std / contrast).clamp(0.0, 1.0)
    flat_agreement = observed_flatness * parsimony
    blended = info * ncc + (1.0 - info) * flat_agreement
    return ncc + float(cfg.stability_prior_weight) * (blended - ncc)


def _boxcar_masked(x: Tensor, valid: Tensor, half: int) -> Tensor:
    """Masked box-car low-pass over a [-half, +half] point window.

    Averages only the finite (valid) samples inside each window, so gaps do not
    bleed zeros into the smoothed signal. ``half<=0`` returns ``x`` unchanged.
    """
    if half <= 0:
        return x
    w = valid.to(x.dtype)
    xw = torch.where(valid, x, torch.zeros_like(x)) * w
    zero = x.new_zeros(1)
    cum_x = torch.cat([zero, torch.cumsum(xw, dim=0)])
    cum_w = torch.cat([zero, torch.cumsum(w, dim=0)])
    n = x.shape[0]
    idx = torch.arange(n, device=x.device)
    lo = (idx - half).clamp_min(0)
    hi = (idx + half + 1).clamp_max(n)
    num = cum_x[hi] - cum_x[lo]
    den = (cum_w[hi] - cum_w[lo]).clamp_min(1.0e-6)
    smoothed = num / den
    return torch.where(valid, smoothed, x)


def _boxcar_masked_batch(x: Tensor, valid: Tensor, half: Tensor) -> Tensor:
    """Batched masked box-car with a per-row [-half, +half] window.

    ``x``/``valid`` are ``[B, L]``; ``half`` is ``[B]`` (>=0). Rows with half=0
    are returned unchanged for their valid points.
    """
    b, length = x.shape
    w = valid.to(x.dtype)
    xw = torch.where(valid, x, torch.zeros_like(x)) * w
    zero = x.new_zeros(b, 1)
    cum_x = torch.cat([zero, torch.cumsum(xw, dim=1)], dim=1)
    cum_w = torch.cat([zero, torch.cumsum(w, dim=1)], dim=1)
    ar = torch.arange(length, device=x.device)[None, :].expand(b, length)
    lo = (ar - half[:, None]).clamp_min(0)
    hi = (ar + half[:, None] + 1).clamp_max(length)
    num = torch.gather(cum_x, 1, hi) - torch.gather(cum_x, 1, lo)
    den = (torch.gather(cum_w, 1, hi) - torch.gather(cum_w, 1, lo)).clamp_min(1.0e-6)
    return torch.where(valid, num / den, x)


def _completion_phase(length: int, shape: str, device: torch.device) -> Tensor:
    phase = torch.linspace(0.0, 1.0, length + 1, device=device)[1:]
    if shape == "linear":
        return phase
    if shape == "smoothstep":
        return phase.square() * (3.0 - 2.0 * phase)
    raise ValueError(f"unknown completion shape: {shape}")


def _rank_quality(scores: Tensor) -> Tensor:
    """Map scores to [0, 1] using ranks so diversity has a stable scale."""
    if scores.numel() <= 1:
        return torch.ones_like(scores)
    order = torch.argsort(scores, descending=False)
    ranks = torch.empty_like(scores)
    ranks[order] = torch.linspace(0.0, 1.0, scores.numel(), device=scores.device)
    return ranks


def _mmr_select(
    scores: Tensor,
    descriptors: Tensor,
    pool: Tensor,
    count: int,
    diversity_weight: float,
    initial: list[int] | None = None,
) -> list[int]:
    selected = list(initial or [])
    available = [int(index) for index in pool.tolist() if int(index) not in selected]
    quality = _rank_quality(scores)
    while available and len(selected) < count:
        if not selected:
            chosen = max(available, key=lambda index: float(scores[index]))
        else:
            candidates = torch.tensor(available, device=scores.device, dtype=torch.long)
            retained = torch.tensor(selected, device=scores.device, dtype=torch.long)
            distance = torch.cdist(descriptors[candidates], descriptors[retained]).amin(dim=1)
            distance = distance / (1.0 + distance)
            utility = quality[candidates] + float(diversity_weight) * distance
            chosen = available[int(torch.argmax(utility))]
        selected.append(chosen)
        available.remove(chosen)
    return selected


def _select_diverse_candidates(
    scores: Tensor,
    descriptors: Tensor,
    mode_id: Tensor,
    keep: int,
    cfg: TVTCompletionPFConfig,
) -> tuple[Tensor, int]:
    all_index = torch.arange(scores.numel(), device=scores.device)
    eligible = scores >= torch.max(scores) - float(cfg.mode_score_tolerance)
    representatives: list[int] = []
    for mode in torch.unique(mode_id[eligible], dim=0):
        members = torch.nonzero(eligible & torch.all(mode_id == mode, dim=1), as_tuple=False).flatten()
        representatives.append(int(members[torch.argmax(scores[members])]))
    representative_pool = torch.tensor(representatives, device=scores.device, dtype=torch.long)
    if representative_pool.numel() > keep:
        selected = _mmr_select(
            scores, descriptors, representative_pool, keep, cfg.diversity_weight
        )
    else:
        seed = sorted(representatives, key=lambda index: float(scores[index]), reverse=True)
        selected = _mmr_select(
            scores, descriptors, all_index, keep, cfg.diversity_weight, initial=seed
        )
    selected_tensor = torch.tensor(selected, device=scores.device, dtype=torch.long)
    selected_tensor = selected_tensor[torch.argsort(scores[selected_tensor], descending=True)]
    return selected_tensor, len(representatives)


def _active_descriptors(
    md: Tensor,
    paths: Tensor,
    starts: Tensor,
    ends: Tensor,
    directions: Tensor,
    anchor_index: int,
    cfg: TVTCompletionPFConfig,
) -> tuple[Tensor, Tensor]:
    row = torch.arange(paths.shape[0], device=paths.device)
    net_offset = (paths[row, ends] - paths[:, anchor_index]) / float(cfg.tvt_step_ft)
    duration = (md[ends] - md[starts]).clamp_min(1.0)
    duration_scale = torch.log2(duration / 64.0).clamp(-4.0, 4.0)
    progress = (md[ends] - md[anchor_index]) / float(cfg.history_horizon_md_ft)
    descriptors = torch.stack(
        [0.5 * net_offset, 0.5 * directions, 0.25 * duration_scale, 0.1 * progress], dim=1
    )
    mode_id = torch.stack(
        [torch.round(net_offset).to(torch.long), directions.to(torch.long)], dim=1
    )
    return descriptors, mode_id


def _completed_descriptors(paths: Tensor, anchor_index: int, cfg: TVTCompletionPFConfig) -> Tensor:
    indices = torch.linspace(anchor_index, paths.shape[1] - 1, 16, device=paths.device).round().long()
    sampled = paths[:, indices]
    return (sampled - sampled[:, :1]) / float(cfg.tvt_step_ft)


def _score_candidates(
    md: Tensor,
    horizontal_gr: Tensor,
    paths: Tensor,
    completion_start: Tensor,
    completion_end: Tensor,
    anchor_index: int,
    typewell_tvt: Tensor,
    typewell_gr: Tensor,
    cfg: TVTCompletionPFConfig,
    regime_unstable: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    device = paths.device
    count = paths.shape[0]
    n = md.shape[0]
    finite_typewell = typewell_gr[torch.isfinite(typewell_gr)]
    typewell_std = (
        finite_typewell.std(unbiased=False)
        if finite_typewell.numel() > 1
        else torch.ones((), device=device)
    ).clamp_min(1.0e-6)

    starts = completion_start.to(torch.long)
    ends = completion_end.to(torch.long)
    window_start = torch.searchsorted(
        md, md[ends] - float(cfg.history_horizon_md_ft), right=False
    ).to(torch.long)
    win_len = (ends - window_start + 1).clamp_min(1)
    length = int(win_len.max().item())
    ar = torch.arange(length, device=device)
    idx = window_start[:, None] + ar[None, :]          # [count, L]
    within = idx <= ends[:, None]
    idx_c = idx.clamp(0, n - 1)

    path_tvt = torch.gather(paths, 1, idx_c)  # [count, L]
    if cfg.typewell_support_aware:
        central = torch.zeros_like(path_tvt)
        if length >= 3:
            central[:, 1:-1] = 0.5 * (path_tvt[:, 2:] - path_tvt[:, :-2])
        central[:, 0] = path_tvt[:, min(1, length - 1)] - path_tvt[:, 0]
        central[:, -1] = path_tvt[:, -1] - path_tvt[:, max(0, length - 2)]
        half_width = 0.5 * central.abs() + 0.5 * float(cfg.typewell_aperture_ft)
        projected, proj_valid = sample_typewell_supported(
            path_tvt.reshape(-1), half_width.reshape(-1), typewell_tvt, typewell_gr
        )
    else:
        projected, proj_valid = interpolate_typewell_path(
            path_tvt.reshape(-1), typewell_tvt, typewell_gr
        )
    projected = projected.reshape(count, length)
    proj_valid = proj_valid.reshape(count, length)
    observed = horizontal_gr[idx_c]
    valid = within & proj_valid & torch.isfinite(observed) & torch.isfinite(projected)
    # sanitise invalid positions so weight*value never hits 0*NaN downstream
    observed = torch.where(valid, observed, torch.zeros_like(observed))
    projected = torch.where(valid, projected, torch.zeros_like(projected))

    visible_region = (idx <= anchor_index) & within
    accepted_region = (idx > anchor_index) & (idx <= starts[:, None]) & within
    completion_region = (idx > starts[:, None]) & within

    if float(cfg.gr_smoothing_md_ft) > 0.0 and length >= 2:
        step_md = ((md[ends] - md[window_start]) / (win_len - 1).clamp_min(1)).clamp_min(1.0e-6)
        scale_ft = torch.full((count,), float(cfg.gr_smoothing_md_ft), device=device)
        comp_valid = completion_region & valid
        if regime_unstable is not None:
            # Regime-driven tolerance: full smoothing where the GR is a quiet
            # (stable) regime, none where it is active (P(unstable)~1).
            denom = completion_region.sum(1).clamp_min(1)
            p_unstable = (regime_unstable[idx_c] * completion_region).sum(1) / denom
            weight = (1.0 - p_unstable).clamp(0.0, 1.0)
            weight = torch.where(completion_region.sum(1) >= 1, weight, torch.ones_like(weight))
        elif cfg.gr_adaptive_tolerance:
            cw = comp_valid.to(observed.dtype)
            cc = cw.sum(1).clamp_min(1.0)
            mean = (cw * observed).sum(1) / cc
            var = (cw * (observed - mean[:, None]).square()).sum(1) / cc
            ratio = var.clamp_min(0.0).sqrt() / typewell_std
            lo = float(cfg.gr_regime_ratio_lo)
            hi = float(cfg.gr_regime_ratio_hi)
            weight = ((hi - ratio) / max(hi - lo, 1.0e-6)).clamp(0.0, 1.0)
            weight = torch.where(comp_valid.sum(1) >= 3, weight, torch.ones_like(weight))
        else:
            weight = torch.ones((count,), device=device)
        half = torch.round(scale_ft * weight / (2.0 * step_md)).to(torch.long).clamp_min(0)
        if int(half.max().item()) >= 1:
            observed = _boxcar_masked_batch(observed, valid, half)
            projected = _boxcar_masked_batch(projected, valid, half)

    distance = (md[ends] - md[anchor_index]).clamp_min(0.0)
    q = (1.0 - distance / max(float(cfg.history_horizon_md_ft), 1.0e-6)).clamp_min(0.0)
    q = q.pow(float(cfg.visible_decay_power))
    cm = float(cfg.completion_mass)
    masses = torch.stack(
        [(1.0 - cm) * q, (1.0 - cm) * (1.0 - q), torch.full_like(q, cm)], dim=1
    )
    regions = torch.stack(
        [valid & visible_region, valid & accepted_region, valid & completion_region], dim=1
    )  # [count, 3, L]
    region_count = regions.sum(2)
    masses = masses * (region_count > 0).to(masses.dtype)
    masses = masses / masses.sum(1, keepdim=True).clamp_min(1.0e-6)
    point_weight = (
        regions.to(masses.dtype) * (masses / region_count.clamp_min(1)).unsqueeze(-1)
    ).sum(1)

    min_pts = int(cfg.minimum_completion_points)
    neg = torch.full((count,), -1.0, device=device)

    ncc, obs_std, proj_std = _row_weighted_stats(observed, projected, point_weight)
    history_scores = torch.where(
        valid.sum(1) >= min_pts,
        _stability_adjusted_score(ncc, obs_std, proj_std, typewell_std, cfg),
        neg,
    )
    local_valid = valid & completion_region
    ncc, obs_std, proj_std = _row_weighted_stats(observed, projected, local_valid.to(observed.dtype))
    local_scores = torch.where(
        local_valid.sum(1) >= min_pts,
        _stability_adjusted_score(ncc, obs_std, proj_std, typewell_std, cfg),
        neg,
    )
    # Keep the objective on the physical NCC scale. A sibling-wise robust
    # standardisation makes scores from completions ending at different MDs
    # incomparable and can select an inferior completed path.
    combined = (
        float(cfg.completion_score_weight) * local_scores
        + float(cfg.history_score_weight) * history_scores
    )
    return combined, history_scores, local_scores


@torch.no_grad()
def run_tvt_completion_particle_filter(
    md: Tensor | object,
    horizontal_gr: Tensor | object,
    typewell_tvt: Tensor | object,
    typewell_gr: Tensor | object,
    visible_tvt: Tensor | object,
    visible_mask: Tensor | object,
    *,
    cfg: TVTCompletionPFConfig | None = None,
    regime_unstable: Tensor | object | None = None,
    device: str | torch.device = "auto",
) -> TVTCompletionPFResult:
    cfg = cfg or TVTCompletionPFConfig()
    if cfg.beam_width < 1:
        raise ValueError("beam_width must be positive")
    if cfg.tvt_step_ft <= 0.0:
        raise ValueError("tvt_step_ft must be positive")
    if not cfg.completion_lengths_md_ft or any(length <= 0.0 for length in cfg.completion_lengths_md_ft):
        raise ValueError("completion lengths must be positive")
    if any(magnitude <= 0.0 for magnitude in cfg.completion_amplitudes_ft):
        raise ValueError("completion amplitudes must be positive magnitudes")
    if not 0.0 < cfg.completion_mass <= 1.0:
        raise ValueError("completion_mass must lie in (0, 1]")
    score_weight_sum = float(cfg.completion_score_weight) + float(cfg.history_score_weight)
    if score_weight_sum <= 0.0:
        raise ValueError("at least one score weight must be positive")
    if cfg.pruning_strategy not in {"topk", "diverse"}:
        raise ValueError("pruning_strategy must be 'topk' or 'diverse'")
    if cfg.diversity_weight < 0.0:
        raise ValueError("diversity_weight must be non-negative")
    if not 0.0 <= cfg.stability_prior_weight <= 1.0:
        raise ValueError("stability_prior_weight must lie in [0, 1]")
    if cfg.stability_contrast_frac < 0.0:
        raise ValueError("stability_contrast_frac must be non-negative")
    if cfg.gr_smoothing_md_ft < 0.0:
        raise ValueError("gr_smoothing_md_ft must be non-negative")
    if cfg.gr_adaptive_tolerance and cfg.gr_regime_ratio_hi <= cfg.gr_regime_ratio_lo:
        raise ValueError("gr_regime_ratio_hi must exceed gr_regime_ratio_lo")
    dev = resolve_pf_device(device)
    md_t = _as_float_tensor(md, dev)
    gr_t = _as_float_tensor(horizontal_gr, dev)
    tw_tvt = _as_float_tensor(typewell_tvt, dev)
    tw_gr = _as_float_tensor(typewell_gr, dev)
    visible = _as_float_tensor(visible_tvt, dev)
    mask = torch.as_tensor(visible_mask, device=dev, dtype=torch.bool)
    n = md_t.numel()
    if any(value.ndim != 1 or value.numel() != n for value in (gr_t, visible, mask)):
        raise ValueError("MD, GR, visible TVT and mask must share shape [N]")
    if not torch.all(md_t[1:] > md_t[:-1]):
        raise ValueError("MD must be strictly increasing")
    regime_t = None
    if regime_unstable is not None:
        regime_t = _as_float_tensor(regime_unstable, dev).clamp(0.0, 1.0)
        if regime_t.ndim != 1 or regime_t.numel() != n:
            raise ValueError("regime_unstable must share shape [N] with MD")
    visible_index = torch.nonzero(mask & torch.isfinite(visible), as_tuple=False).flatten()
    if visible_index.numel() < 3:
        raise ValueError("at least three visible TVT points are required")
    anchor_index = int(visible_index[-1].item())
    anchor_tvt = visible[anchor_index]
    base_path = torch.full((n,), torch.nan, device=dev)
    base_path[mask] = visible[mask]
    paths = base_path[None, :]
    endpoints = torch.tensor([anchor_index], device=dev, dtype=torch.long)
    objectives = torch.zeros(1, device=dev)
    traces: list[list[tuple[int, int, int, float, float, float]]] = [[]]
    completed: list[tuple[float, Tensor, list[tuple[int, int, int, float, float, float]]]] = []
    retained_mode_counts: list[int] = []
    evaluated = 0

    if cfg.completion_amplitudes_ft:
        amplitude_list = tuple(
            sign * float(magnitude)
            for magnitude in cfg.completion_amplitudes_ft
            for sign in (-1.0, 1.0)
        )
    else:
        amplitude_list = (-float(cfg.tvt_step_ft), float(cfg.tvt_step_ft))

    if cfg.include_anchor_candidate:
        anchor_path = base_path.clone()
        anchor_path[anchor_index + 1 :] = anchor_tvt
        anchor_score, anchor_history, anchor_local = _score_candidates(
            md_t,
            gr_t,
            anchor_path[None, :],
            torch.tensor([anchor_index], device=dev),
            torch.tensor([n - 1], device=dev),
            anchor_index,
            tw_tvt,
            tw_gr,
            cfg,
            regime_t,
        )
        anchor_trace = [(
            anchor_index,
            n - 1,
            0,
            float(anchor_history[0]),
            float(anchor_local[0]),
            float(anchor_score[0]),
        )]
        completed.append((float(anchor_score[0]), anchor_path, anchor_trace))

    for _ in range(int(cfg.maximum_completion_steps)):
        candidate_paths, starts, ends, directions, candidate_traces = [], [], [], [], []
        for parent in range(paths.shape[0]):
            start = int(endpoints[parent].item())
            if start >= n - 1:
                completed.append((float(objectives[parent]), paths[parent].clone(), traces[parent]))
                continue
            endpoint_candidates: list[int] = []
            for length_ft in cfg.completion_lengths_md_ft:
                end = int(torch.searchsorted(md_t, md_t[start] + float(length_ft), right=True).item()) - 1
                end = max(start + 1, min(end, n - 1))
                endpoint_candidates.append(end)
            if float(md_t[-1] - md_t[start]) <= max(cfg.completion_lengths_md_ft):
                endpoint_candidates.append(n - 1)
            for end in sorted(set(endpoint_candidates)):
                point_count = end - start
                for amplitude in amplitude_list:
                    for shape in cfg.completion_shapes:
                        child = paths[parent].clone()
                        phase = _completion_phase(point_count, shape, dev)
                        child[start + 1 : end + 1] = child[start] + float(amplitude) * phase
                        candidate_paths.append(child)
                        starts.append(start)
                        ends.append(end)
                        directions.append(1 if amplitude >= 0.0 else -1)
                        candidate_traces.append((parent, shape))
        if not candidate_paths:
            break
        candidates = torch.stack(candidate_paths)
        start_t = torch.tensor(starts, device=dev, dtype=torch.long)
        end_t = torch.tensor(ends, device=dev, dtype=torch.long)
        direction_t = torch.tensor(directions, device=dev, dtype=torch.float32)
        scores, history_ncc, local_ncc = _score_candidates(
            md_t, gr_t, candidates, start_t, end_t, anchor_index, tw_tvt, tw_gr, cfg, regime_t
        )
        parent_t = torch.tensor(
            [parent for parent, _shape in candidate_traces], device=dev, dtype=torch.long
        )
        previous_span = (md_t[start_t] - md_t[anchor_index]).clamp_min(0.0)
        completion_span = (md_t[end_t] - md_t[start_t]).clamp_min(1.0e-6)
        cumulative_scores = (
            objectives[parent_t] * previous_span + scores * completion_span
        ) / (previous_span + completion_span).clamp_min(1.0e-6)
        evaluated += candidates.shape[0]
        keep = min(int(cfg.beam_width), candidates.shape[0])
        if cfg.pruning_strategy == "diverse":
            descriptors, mode_id = _active_descriptors(
                md_t, candidates, start_t, end_t, direction_t, anchor_index, cfg
            )
            selected, mode_count = _select_diverse_candidates(
                cumulative_scores, descriptors, mode_id, keep, cfg
            )
        else:
            _, selected = torch.topk(cumulative_scores, keep, largest=True, sorted=True)
            _, mode_id = _active_descriptors(
                md_t, candidates, start_t, end_t, direction_t, anchor_index, cfg
            )
            mode_count = int(torch.unique(mode_id[selected], dim=0).shape[0])
        retained_mode_counts.append(mode_count)
        new_traces = []
        for index in selected.tolist():
            parent, _shape = candidate_traces[index]
            record = (
                starts[index], ends[index], directions[index],
                float(history_ncc[index]), float(local_ncc[index]), float(scores[index]),
            )
            new_traces.append(traces[parent] + [record])
        paths = candidates[selected]
        endpoints = end_t[selected]
        objectives = cumulative_scores[selected]
        traces = new_traces
        for row in range(paths.shape[0]):
            if int(endpoints[row]) == n - 1:
                completed.append((float(objectives[row]), paths[row].clone(), traces[row]))
        active = endpoints < n - 1
        if not bool(active.any()):
            break
        paths = paths[active]
        endpoints = endpoints[active]
        objectives = objectives[active]
        traces = [trace for trace, keep_row in zip(traces, active.tolist()) if keep_row]

    if completed:
        completed.sort(key=lambda item: item[0], reverse=True)
        _, best_path, best_trace = completed[0]
    elif paths.shape[0] > 0:
        best = int(torch.argmax(objectives))
        best_path, best_trace = paths[best], traces[best]
        endpoint = int(endpoints[best])
        best_path[endpoint + 1 :] = best_path[endpoint]
    else:
        best_path, best_trace = base_path, []
        best_path[anchor_index + 1 :] = anchor_tvt
    best_path[mask] = visible[mask]
    diagnostic_count = min(len(completed), max(0, int(cfg.diagnostic_candidates)))
    if cfg.pruning_strategy == "diverse" and diagnostic_count:
        completed_paths = torch.stack([item[1] for item in completed])
        completed_scores = torch.tensor([item[0] for item in completed], device=dev)
        descriptors = _completed_descriptors(completed_paths, anchor_index, cfg)
        pool = torch.arange(len(completed), device=dev)
        protected = [
            index
            for index, item in enumerate(completed)
            if item[2] and item[2][0][2] == 0
        ][:1]
        diagnostic_index = _mmr_select(
            completed_scores,
            descriptors,
            pool,
            diagnostic_count,
            cfg.diversity_weight,
            initial=protected,
        )
        diagnostic_index.sort(key=lambda index: completed[index][0], reverse=True)
        diagnostic = [completed[index] for index in diagnostic_index]
    else:
        diagnostic = completed[:diagnostic_count]
    if diagnostic:
        candidate_tvt = torch.stack([item[1] for item in diagnostic]).detach().cpu()
        candidate_score = torch.tensor([item[0] for item in diagnostic])
        candidate_history_ncc = torch.tensor(
            [item[2][-1][3] if item[2] else float("nan") for item in diagnostic]
        )
        candidate_local_ncc = torch.tensor(
            [item[2][-1][4] if item[2] else float("nan") for item in diagnostic]
        )
    else:
        candidate_tvt = best_path.detach().cpu()[None, :]
        candidate_score = torch.tensor([float("nan")])
        candidate_history_ncc = torch.tensor([float("nan")])
        candidate_local_ncc = torch.tensor([float("nan")])
    return TVTCompletionPFResult(
        tvt_estimate=best_path.detach().cpu(),
        completion_start_index=torch.tensor([record[0] for record in best_trace]),
        completion_end_index=torch.tensor([record[1] for record in best_trace]),
        completion_direction=torch.tensor([record[2] for record in best_trace], dtype=torch.int8),
        completion_history_ncc=torch.tensor([record[3] for record in best_trace]),
        completion_local_ncc=torch.tensor([record[4] for record in best_trace]),
        completion_score=torch.tensor([record[5] for record in best_trace]),
        candidate_tvt=candidate_tvt,
        candidate_score=candidate_score,
        candidate_history_ncc=candidate_history_ncc,
        candidate_local_ncc=candidate_local_ncc,
        retained_mode_count=torch.tensor(retained_mode_counts, dtype=torch.long),
        evaluated_candidates=evaluated,
        device=str(dev),
    )


__all__ = ["TVTCompletionPFConfig", "TVTCompletionPFResult", "run_tvt_completion_particle_filter"]
