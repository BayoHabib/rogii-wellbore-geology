"""Audit a proposed geological DTW inversion.

The pasted proposal compares `tvt_tw[j]` directly to `z_hor[i]` inside the
DTW corridor.  In the ROGII files, `Z` is a negative elevation/depth coordinate
while `TVT` is a positive stratigraphic coordinate around 10k-13k ft.  This
script quantifies that mismatch and tests a corrected corridor centered on a
TVT prior:

    TVT_prior = ANCC + C_well - Z

where `C_well` is estimated from visible `TVT_input + Z - ANCC`.

The goal is not to declare this DTW model final.  It is a scientific audit of
whether the proposed constraints have the right units and whether a corrected
version is worth pursuing.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from numba import njit
except Exception:  # pragma: no cover - numba is optional.
    njit = None


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    out_dir: str = "outputs/audit_dtw_geosteering_proposal"
    wells: str = "543198e8,015fe0d2,0a57a29c"
    max_dist_ft: float = 75.0
    anchor_tolerance_ft: float = 2.0
    max_rows: int = 0
    make_figures: bool = True


def _dtw_constrained_python(
    gr_h: np.ndarray,
    gr_t: np.ndarray,
    allowed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n, m = allowed.shape
    inf = np.float32(1e30)
    dp = np.full((n, m), inf, dtype=np.float32)
    prev = np.full((n, m), -1, dtype=np.int8)
    for j in range(m):
        if allowed[0, j]:
            dp[0, j] = abs(gr_h[0] - gr_t[j])
            prev[0, j] = 3
    for i in range(1, n):
        for j in range(m):
            if not allowed[i, j]:
                continue
            best = dp[i - 1, j]
            code = 0
            if j > 0 and dp[i - 1, j - 1] < best:
                best = dp[i - 1, j - 1]
                code = 1
            if j > 0 and dp[i, j - 1] < best:
                best = dp[i, j - 1]
                code = 2
            if best < inf * 0.5:
                dp[i, j] = np.float32(abs(gr_h[i] - gr_t[j]) + best)
                prev[i, j] = code
    return dp, prev


if njit is not None:

    @njit(cache=True)
    def _dtw_constrained_numba(gr_h: np.ndarray, gr_t: np.ndarray, allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, m = allowed.shape
        inf = np.float32(1e30)
        dp = np.empty((n, m), dtype=np.float32)
        prev = np.empty((n, m), dtype=np.int8)
        for i in range(n):
            for j in range(m):
                dp[i, j] = inf
                prev[i, j] = -1
        for j in range(m):
            if allowed[0, j]:
                dp[0, j] = abs(gr_h[0] - gr_t[j])
                prev[0, j] = 3
        for i in range(1, n):
            for j in range(m):
                if not allowed[i, j]:
                    continue
                best = dp[i - 1, j]
                code = 0
                if j > 0 and dp[i - 1, j - 1] < best:
                    best = dp[i - 1, j - 1]
                    code = 1
                if j > 0 and dp[i, j - 1] < best:
                    best = dp[i, j - 1]
                    code = 2
                if best < inf * np.float32(0.5):
                    dp[i, j] = np.float32(abs(gr_h[i] - gr_t[j]) + best)
                    prev[i, j] = code
        return dp, prev

else:
    _dtw_constrained_numba = None


def fill_nan(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = pd.Series(values).interpolate(limit_direction="both").to_numpy(float)
    if not np.isfinite(out).any():
        return np.zeros(len(values), dtype=np.float32)
    med = float(np.nanmedian(out))
    out = np.nan_to_num(out, nan=med, posinf=med, neginf=med)
    return out.astype(np.float32)


def robust_clip_gr(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    lo, hi = np.nanpercentile(values[np.isfinite(values)], [0.5, 99.5])
    return np.clip(values, lo, hi).astype(np.float32)


def estimate_surface_prior(df: pd.DataFrame) -> np.ndarray:
    if "ANCC" not in df.columns:
        tvt_input = df["TVT_input"].to_numpy(float)
        finite = np.isfinite(tvt_input)
        fallback = float(tvt_input[finite][-1]) if finite.any() else np.nan
        return np.full(len(df), fallback, dtype=np.float32)
    tvt_input = df["TVT_input"].to_numpy(float)
    z = df["Z"].to_numpy(float)
    ancc = df["ANCC"].to_numpy(float)
    known = np.isfinite(tvt_input) & np.isfinite(z) & np.isfinite(ancc)
    if int(known.sum()) < 5:
        fallback = float(tvt_input[np.isfinite(tvt_input)][-1]) if np.isfinite(tvt_input).any() else np.nan
        return np.full(len(df), fallback, dtype=np.float32)
    cwell = float(np.nanmedian(tvt_input[known] + z[known] - ancc[known]))
    return (ancc + cwell - z).astype(np.float32)


def build_allowed(
    tvt_tw: np.ndarray,
    center: np.ndarray,
    max_dist_ft: float,
    tvt_input: np.ndarray | None = None,
    anchor_tolerance_ft: float = 2.0,
) -> np.ndarray:
    allowed = np.abs(center[:, None] - tvt_tw[None, :]) <= float(max_dist_ft)
    if tvt_input is not None:
        known = np.isfinite(tvt_input)
        if known.any():
            allowed[known] = np.abs(tvt_input[known, None] - tvt_tw[None, :]) <= float(anchor_tolerance_ft)
    return allowed


def backtrack_path(dp: np.ndarray, prev: np.ndarray, tvt_tw: np.ndarray) -> tuple[np.ndarray, float]:
    n, m = dp.shape
    j = int(np.argmin(dp[n - 1]))
    best = float(dp[n - 1, j])
    if not np.isfinite(best) or best > 1e29:
        return np.full(n, np.nan, dtype=np.float32), np.inf
    pairs: list[tuple[int, int]] = []
    i = n - 1
    while True:
        pairs.append((i, j))
        code = int(prev[i, j])
        if i == 0 and (code == 3 or j == 0):
            break
        if code == 0:
            i -= 1
        elif code == 1:
            i -= 1
            j -= 1
        elif code == 2:
            j -= 1
        elif i > 0:
            i -= 1
        elif j > 0:
            j -= 1
        else:
            break
        if i < 0 or j < 0:
            break
    pred = np.full(n, np.nan, dtype=np.float32)
    buckets: list[list[float]] = [[] for _ in range(n)]
    for ii, jj in pairs:
        if 0 <= ii < n and 0 <= jj < len(tvt_tw):
            buckets[ii].append(float(tvt_tw[jj]))
    for ii, vals in enumerate(buckets):
        if vals:
            pred[ii] = float(np.median(vals))
    # Fill rows that only appeared through horizontal path gaps.
    if np.isfinite(pred).any():
        idx = np.arange(n)
        msk = np.isfinite(pred)
        pred = np.interp(idx, idx[msk], pred[msk], left=pred[msk][0], right=pred[msk][-1]).astype(np.float32)
    return pred, best


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    err = np.asarray(y, dtype=float) - np.asarray(p, dtype=float)
    m = np.isfinite(err)
    if int(m.sum()) == 0:
        return np.nan
    return float(np.sqrt(np.mean(err[m] ** 2)))


def run_dtw(gr_h: np.ndarray, gr_tw: np.ndarray, allowed: np.ndarray, tvt_tw: np.ndarray) -> tuple[np.ndarray, float]:
    if _dtw_constrained_numba is not None:
        dp, prev = _dtw_constrained_numba(gr_h.astype(np.float32), gr_tw.astype(np.float32), allowed)
    else:
        dp, prev = _dtw_constrained_python(gr_h.astype(np.float32), gr_tw.astype(np.float32), allowed)
    return backtrack_path(dp, prev, tvt_tw)


def analyze_well(well: str, cfg: CFG, out_dir: Path) -> dict[str, float | str]:
    data_dir = Path(cfg.data_dir)
    h_path = data_dir / f"{well}__horizontal_well.csv"
    t_path = data_dir / f"{well}__typewell.csv"
    h = pd.read_csv(h_path)
    t = pd.read_csv(t_path)
    if int(cfg.max_rows) > 0 and len(h) > int(cfg.max_rows):
        h = h.iloc[: int(cfg.max_rows)].copy()

    md = h["MD"].to_numpy(float)
    z = h["Z"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float) if "TVT" in h.columns else np.full(len(h), np.nan)
    tvt_input = h["TVT_input"].to_numpy(float)
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(tvt)
    gr_h = robust_clip_gr(fill_nan(h["GR"].to_numpy(float)))
    tvt_tw = t["TVT"].to_numpy(float)
    gr_tw = robust_clip_gr(fill_nan(t["GR"].to_numpy(float)))
    order = np.argsort(tvt_tw)
    tvt_tw = tvt_tw[order].astype(np.float32)
    gr_tw = gr_tw[order].astype(np.float32)

    z_allowed = build_allowed(tvt_tw, z.astype(np.float32), cfg.max_dist_ft, tvt_input=None)
    surface_prior = estimate_surface_prior(h)
    surface_allowed = build_allowed(tvt_tw, surface_prior, cfg.max_dist_ft, tvt_input=tvt_input, anchor_tolerance_ft=cfg.anchor_tolerance_ft)
    anchor_idx = int(np.flatnonzero(np.isfinite(tvt_input))[-1]) if np.isfinite(tvt_input).any() else 0
    anchor_pred = np.full(len(h), float(tvt_input[anchor_idx]) if np.isfinite(tvt_input[anchor_idx]) else np.nan, dtype=np.float32)

    rec: dict[str, float | str] = {
        "well": well,
        "n_rows": int(len(h)),
        "n_eval": int(eval_mask.sum()),
        "z_min": float(np.nanmin(z)),
        "z_max": float(np.nanmax(z)),
        "tvt_tw_min": float(np.nanmin(tvt_tw)),
        "tvt_tw_max": float(np.nanmax(tvt_tw)),
        "z_corridor_frac_rows_with_candidate": float((z_allowed.sum(axis=1) > 0).mean()),
        "z_corridor_min_candidates": int(z_allowed.sum(axis=1).min()),
        "z_corridor_median_candidates": float(np.median(z_allowed.sum(axis=1))),
        "surface_corridor_frac_rows_with_candidate": float((surface_allowed.sum(axis=1) > 0).mean()),
        "surface_corridor_min_candidates": int(surface_allowed.sum(axis=1).min()),
        "surface_corridor_median_candidates": float(np.median(surface_allowed.sum(axis=1))),
        "anchor_rmse_eval": rmse(tvt[eval_mask], anchor_pred[eval_mask]),
        "surface_prior_rmse_eval": rmse(tvt[eval_mask], surface_prior[eval_mask]),
    }

    # The original Z corridor should fail.  We do not run its DTW when no row has candidates.
    if rec["surface_corridor_frac_rows_with_candidate"] > 0.999:
        pred, best = run_dtw(gr_h, gr_tw, surface_allowed, tvt_tw)
        rec["dtw_surface_best_cost"] = float(best)
        rec["dtw_surface_rmse_eval"] = rmse(tvt[eval_mask], pred[eval_mask])
    else:
        pred = np.full(len(h), np.nan, dtype=np.float32)
        rec["dtw_surface_best_cost"] = np.inf
        rec["dtw_surface_rmse_eval"] = np.nan

    if cfg.make_figures and int(eval_mask.sum()) > 0:
        fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        axes[0].plot(md, tvt, color="black", lw=1.2, label="TVT true")
        axes[0].plot(md, anchor_pred, color="0.55", lw=1.0, label="anchor constant")
        axes[0].plot(md, surface_prior, color="tab:green", lw=1.0, label="surface prior")
        if np.isfinite(pred).any():
            axes[0].plot(md, pred, color="tab:red", lw=1.0, label="DTW surface corridor")
        axes[0].scatter(md[np.isfinite(tvt_input)], tvt_input[np.isfinite(tvt_input)], s=4, color="tab:blue", label="TVT_input")
        axes[0].set_ylabel("TVT")
        axes[0].set_title(
            f"{well}: anchor={rec['anchor_rmse_eval']:.2f}, surface={rec['surface_prior_rmse_eval']:.2f}, "
            f"dtw={rec['dtw_surface_rmse_eval']:.2f}"
        )
        axes[0].legend(loc="best")
        axes[0].grid(alpha=0.2)
        axes[1].plot(md, h["GR"].to_numpy(float), color="0.75", lw=0.8, label="GR_h")
        axes[1].plot(md, gr_h, color="black", lw=1.0, label="GR_h filled/clipped")
        axes[1].set_ylabel("GR")
        axes[1].set_xlabel("MD")
        axes[1].legend(loc="best")
        axes[1].grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(out_dir / f"{well}_dtw_audit.png", dpi=160)
        plt.close(fig)
    return rec


def write_report(cfg: CFG, summary: pd.DataFrame, out_dir: Path) -> None:
    lines = [
        "# DTW Geosteering Proposal Audit",
        "",
        "## Main Finding",
        "",
        "The pasted DTW proposal uses `abs(tvt_tw[j] - z_hor[i]) <= max_dist_ft`. In these files, `Z` is negative while `TVT` is positive, so the corridor is empty. The original formula cannot produce a valid path without changing units/coordinates.",
        "",
        "A corrected corridor centered on `TVT_prior = ANCC + C_well - Z` is at least dimensionally valid. The DTW result below is only a raw audit, not a final model.",
        "",
        "## Configuration",
    ]
    for k, v in asdict(cfg).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend(["", "## Summary", "", "```csv", summary.to_csv(index=False), "```", ""])
    lines.append("## Code Issues In The Pasted Proposal")
    lines.append("")
    lines.append("- `TVT_typewell` is compared to `Z_hor`; this is not the same coordinate system.")
    lines.append("- The `j=0` case uses `j-1`, which wraps to the last column in Python/Numba and creates invalid transitions.")
    lines.append("- The fallback `TVT_input.interpolate()` is weak for a tail-only prediction zone; constant anchor or surface prior is safer.")
    lines.append("- Raw pointwise `abs(GR_h - GR_t)` ignores local motif/envelope and is very ambiguous.")
    lines.append("- Respecting visible anchors is correct, but future/hidden `TVT` must never enter as input.")
    lines.extend(["", "## Figures"])
    for p in sorted(out_dir.glob("*_dtw_audit.png")):
        lines.append(f"- `{p.as_posix()}`")
    (out_dir / "dtw_geosteering_proposal_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--wells", default=CFG.wells)
    parser.add_argument("--max-dist-ft", type=float, default=CFG.max_dist_ft)
    parser.add_argument("--anchor-tolerance-ft", type=float, default=CFG.anchor_tolerance_ft)
    parser.add_argument("--max-rows", type=int, default=CFG.max_rows)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    cfg = CFG(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        wells=args.wells,
        max_dist_ft=args.max_dist_ft,
        anchor_tolerance_ft=args.anchor_tolerance_ft,
        max_rows=args.max_rows,
        make_figures=not bool(args.no_figures),
    )
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    rows = []
    for well in [w.strip() for w in str(cfg.wells).split(",") if w.strip()]:
        rows.append(analyze_well(well, cfg, out_dir))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "dtw_geosteering_proposal_audit_summary.csv", index=False)
    write_report(cfg, summary, out_dir)
    print(f"[dtw-audit] wrote {out_dir}")
    print(summary.to_string(index=False))
    print(f"[dtw-audit] report {out_dir / 'dtw_geosteering_proposal_audit_report.md'}")


if __name__ == "__main__":
    main()
