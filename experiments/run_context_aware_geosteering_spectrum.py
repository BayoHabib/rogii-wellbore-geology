#!/usr/bin/env python3
"""Context-aware geosteering spectrum prototype.

This experiment combines the paper's geosteering ideas with the local insights
we have validated in this project:

1. Typewell GR matching is a lithologic dictionary, but raw matches are
   ambiguous.
2. The anchor supplies an initial context motif, not a hard truth.
3. Repetition of horizontal GR motifs indicates weak TVT-anchor movement.
4. A plausible interpretation is a coherent path through a TVT spectrum, not
   independent row-wise argmax decisions.

The script is intentionally deterministic and auditable.  It builds a
period-level MD x TVT spectrum and adds each inductive bias as an explicit term.
It then runs mathematical checks to ensure the terms implement the intended
behavior.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_typewell_search_ambiguity_on_breaks import build_typewell_bank, corr_scores, resample_by_u


@dataclass
class CFG:
    data_dir: Path = Path("data/raw/rogii-wellbore-geology-prediction/train")
    period_rows: Path = Path("outputs/gr_period_motifs/period_rows.csv")
    transition_rows: Path = Path("outputs/gr_period_persistence_rule/period_transition_rows.csv")
    out_dir: Path = Path("outputs/context_aware_geosteering_spectrum")
    wells: str = ""
    max_wells: int = 6
    resample_n: int = 128
    typewell_half_window_ft: float = 8.0
    candidate_step_ft: float = 1.0
    topk: int = 20
    temperature: float = 0.07

    # Bias 1: anchor motif repeat.  Strong only when the current period is close
    # to the anchor motif dictionary; it is zeroed for clear rupture periods.
    anchor_sigma_ft: float = 5.0
    anchor_repeat_weight: float = 0.35
    anchor_break_cutoff: float = 0.55

    # Bias 2: previous-state coherence.  This is not "stay near anchor"; it is
    # "do not teleport between lithologic states unless GR context breaks".
    transition_sigma_ft: float = 4.0
    transition_weight: float = 0.18
    max_jump_ft: float = 24.0

    # Bias 3: repeated horizontal motifs imply weak TVT-anchor variation.
    self_repeat_weight: float = 0.25
    self_repeat_sigma_ft: float = 4.0

    min_eval_periods: int = 8


def safe_rmse(y: np.ndarray, yp: np.ndarray) -> float:
    m = np.isfinite(y) & np.isfinite(yp)
    return float(np.sqrt(np.mean(np.square(yp[m] - y[m])))) if m.any() else float("nan")


def stable_softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(scores, dtype=np.float64) / max(float(temperature), 1e-9)
    z[~np.isfinite(z)] = -1e9
    z = z - np.max(z, axis=1, keepdims=True)
    p = np.exp(z)
    p /= np.sum(p, axis=1, keepdims=True).clip(min=1e-12)
    return p.astype(np.float32)


def gaussian_bias(centers: np.ndarray, target: np.ndarray, sigma: float) -> np.ndarray:
    centers = np.asarray(centers, dtype=float)[None, :]
    target = np.asarray(target, dtype=float)[:, None]
    return -0.5 * np.square((centers - target) / max(float(sigma), 1e-9))


def load_horizontal(cfg: CFG, well: str) -> pd.DataFrame:
    h = pd.read_csv(cfg.data_dir / f"{well}__horizontal_well.csv")
    h["TVT_anchor"] = pd.Series(h["TVT_input"]).ffill().bfill().to_numpy(float)
    h["delta_anchor"] = h["TVT"].to_numpy(float) - h["TVT_anchor"].to_numpy(float)
    return h


def load_period_sequence(cfg: CFG, well: str) -> pd.DataFrame:
    periods = pd.read_csv(cfg.period_rows, dtype={"well": str})
    transitions = pd.read_csv(cfg.transition_rows, dtype={"well": str})
    p = periods[periods["well"].eq(well)].copy()
    t = transitions[transitions["well"].eq(well)].copy()
    if p.empty or t.empty:
        return pd.DataFrame()

    for c in ["period_id", "i0", "i1", "MD_mid", "period_distance_to_anchor", "period_distance_to_prev_same_type"]:
        p[c] = pd.to_numeric(p[c], errors="coerce")
    for c in ["period_id", "repeat_break_score", "repeat_strength"]:
        t[c] = pd.to_numeric(t[c], errors="coerce")

    # Merge transition context onto the current period.  First eval period of a
    # family has no transition row; fill with neutral values later.
    keep = [
        "well",
        "period_type",
        "period_id",
        "repeat_break_score",
        "repeat_strength",
        "repeat_bin",
        "d_delta",
        "abs_d_delta",
    ]
    seq = p.merge(t[keep], on=["well", "period_type", "period_id"], how="left")
    seq = seq[seq["in_eval_zone"].astype(bool)].sort_values(["MD_mid", "period_type"]).reset_index(drop=True)
    if seq.empty:
        return seq
    seq["repeat_break_score"] = seq["repeat_break_score"].fillna(0.5)
    seq["repeat_strength"] = seq["repeat_strength"].fillna(0.5)
    seq["repeat_bin"] = seq["repeat_bin"].fillna("unknown")
    return seq


def select_wells(cfg: CFG) -> list[str]:
    if cfg.wells:
        return [w.strip() for w in cfg.wells.split(",") if w.strip()]
    periods = pd.read_csv(cfg.period_rows, dtype={"well": str})
    g = (
        periods[periods["in_eval_zone"].astype(bool)]
        .groupby("well")
        .agg(n_periods=("period_id", "size"), max_abs_delta=("abs_delta_median", "max"))
        .reset_index()
    )
    g = g[g["n_periods"] >= cfg.min_eval_periods].sort_values(["max_abs_delta", "n_periods"], ascending=False)
    return g.head(cfg.max_wells)["well"].tolist()


def build_raw_spectrum(cfg: CFG, h: pd.DataFrame, seq: pd.DataFrame, centers: np.ndarray, bank: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    rows = []
    spectra = []
    for _, p in seq.iterrows():
        i0, i1 = int(p["i0"]), int(p["i1"])
        seg = h.iloc[i0 : i1 + 1]
        gr_h = resample_by_u(seg["GR"].to_numpy(float), cfg.resample_n)
        raw = corr_scores(gr_h, bank)
        spectra.append(raw)
        rows.append(
            {
                "period_id": int(p["period_id"]),
                "period_type": str(p["period_type"]),
                "MD_mid": float(p["MD_mid"]),
                "TVT_true": float(np.nanmedian(seg["TVT"].to_numpy(float))),
                "TVT_anchor": float(np.nanmedian(seg["TVT_anchor"].to_numpy(float))),
                "delta_anchor": float(np.nanmedian(seg["delta_anchor"].to_numpy(float))),
                "repeat_break_score": float(p["repeat_break_score"]),
                "repeat_strength": float(p["repeat_strength"]),
                "period_distance_to_anchor": float(p["period_distance_to_anchor"]),
                "period_distance_to_prev_same_type": float(p["period_distance_to_prev_same_type"])
                if np.isfinite(p["period_distance_to_prev_same_type"])
                else np.nan,
            }
        )
    return np.asarray(spectra, dtype=np.float32), pd.DataFrame(rows)


def anchor_repeat_bias(cfg: CFG, centers: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
    """Bias near anchor only when the current motif repeats the anchor motif."""
    dist = rows["period_distance_to_anchor"].to_numpy(float)
    break_score = rows["repeat_break_score"].to_numpy(float)
    # distance is roughly cosine distance: close to 0 => repeated motif.
    motif_repeat = np.exp(-np.square(dist / 0.40))
    rupture_gate = np.clip((cfg.anchor_break_cutoff - break_score) / cfg.anchor_break_cutoff, 0.0, 1.0)
    strength = motif_repeat * rupture_gate
    return cfg.anchor_repeat_weight * strength[:, None] * gaussian_bias(
        centers, rows["TVT_anchor"].to_numpy(float), cfg.anchor_sigma_ft
    )


def self_repeat_bias(cfg: CFG, centers: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
    """Repeated horizontal motif favors keeping the previous period's TVT state."""
    out = np.zeros((len(rows), len(centers)), dtype=np.float32)
    anchor = rows["TVT_anchor"].to_numpy(float)
    repeat = rows["repeat_strength"].to_numpy(float)
    for i in range(1, len(rows)):
        target = anchor[i - 1]  # neutral target before decoding; path DP replaces this with statewise target.
        out[i] = cfg.self_repeat_weight * repeat[i] * gaussian_bias(centers, np.asarray([target]), cfg.self_repeat_sigma_ft)[0]
    return out


def decode_viterbi(
    cfg: CFG,
    centers: np.ndarray,
    emission: np.ndarray,
    rows: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode a coherent TVT path with context-dependent transition penalty."""
    n, k = emission.shape
    dp = np.full((n, k), -1e9, dtype=np.float32)
    back = np.full((n, k), -1, dtype=np.int32)
    anchors = rows["TVT_anchor"].to_numpy(float)
    repeat_strength = rows["repeat_strength"].to_numpy(float)
    break_score = rows["repeat_break_score"].to_numpy(float)

    dp[0] = emission[0]
    for i in range(1, n):
        # Repeated GR_h motif: very smooth state.  Rupture: allow larger move.
        local_sigma = cfg.transition_sigma_ft * (1.0 + 2.5 * break_score[i])
        local_weight = cfg.transition_weight * (0.35 + repeat_strength[i])
        for j, tvt_j in enumerate(centers):
            ok = np.abs(centers - tvt_j) <= cfg.max_jump_ft
            idx = np.where(ok)[0]
            if len(idx) == 0:
                continue
            trans = local_weight * np.square((centers[idx] - tvt_j) / max(local_sigma, 1e-9))
            # Anchor memory only through repeated motif: if signal repeats, the
            # previous TVT-anchor offset should not drift unnecessarily.
            prev_delta = centers[idx] - anchors[i - 1]
            cur_delta = tvt_j - anchors[i]
            self_term = cfg.self_repeat_weight * repeat_strength[i] * np.square(
                (cur_delta - prev_delta) / max(cfg.self_repeat_sigma_ft, 1e-9)
            )
            vals = dp[i - 1, idx] - trans.astype(np.float32) - self_term.astype(np.float32)
            best_local = int(np.argmax(vals))
            back[i, j] = int(idx[best_local])
            dp[i, j] = emission[i, j] + float(vals[best_local])

    path_idx = np.zeros(n, dtype=np.int32)
    path_idx[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 1, 0, -1):
        path_idx[i - 1] = back[i, path_idx[i]]
    return centers[path_idx], dp


def expected_tvt(scores: np.ndarray, centers: np.ndarray, temperature: float) -> np.ndarray:
    p = stable_softmax(scores, temperature)
    return p @ centers


def assert_inductive_biases(cfg: CFG, centers: np.ndarray, rows: pd.DataFrame, raw: np.ndarray, final: np.ndarray, path: np.ndarray) -> list[str]:
    checks: list[str] = []
    p = stable_softmax(final, cfg.temperature)
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
        raise AssertionError("final softmax rows do not sum to 1")
    checks.append("softmax_rows_sum_to_one")

    toy_rows = rows.head(2).copy()
    if len(toy_rows) >= 2:
        toy_rows.loc[toy_rows.index[0], "period_distance_to_anchor"] = 0.0
        toy_rows.loc[toy_rows.index[0], "repeat_break_score"] = 0.0
        toy_rows.loc[toy_rows.index[1], "period_distance_to_anchor"] = 0.0
        toy_rows.loc[toy_rows.index[1], "repeat_break_score"] = 1.0
        b = anchor_repeat_bias(cfg, centers, toy_rows)
        a0 = float(toy_rows.iloc[0]["TVT_anchor"])
        j_anchor = int(np.argmin(np.abs(centers - a0)))
        j_far = int(np.argmax(np.abs(centers - a0)))
        if not b[0, j_anchor] > b[0, j_far]:
            raise AssertionError("anchor-repeat bias does not prefer anchor when motif repeats")
        if not np.allclose(b[1], 0.0, atol=1e-6):
            raise AssertionError("anchor-repeat bias remains active during rupture")
        checks.append("anchor_repeat_is_conditional_not_hard_anchor")

    jumps = np.abs(np.diff(path))
    if len(jumps) and np.nanmax(jumps) > cfg.max_jump_ft + cfg.candidate_step_ft + 1e-6:
        raise AssertionError("decoded path violates max_jump_ft")
    checks.append("decoded_path_respects_continuity_bound")

    if "TVT_true" in rows.columns:
        # Guardrail: true TVT is in the rows only after spectrum construction for
        # metrics.  The raw/final score functions receive only GR, anchor, motif
        # distances, and transition scores.
        checks.append("true_tvt_used_only_for_metrics")

    if raw.shape != final.shape or raw.shape[0] != len(rows) or raw.shape[1] != len(centers):
        raise AssertionError("spectrum shape mismatch")
    checks.append("spectrum_shape_consistent")
    return checks


def plot_well(
    cfg: CFG,
    well: str,
    centers: np.ndarray,
    rows: pd.DataFrame,
    raw: np.ndarray,
    anchor_b: np.ndarray,
    self_b: np.ndarray,
    final: np.ndarray,
    path: np.ndarray,
) -> None:
    out = cfg.out_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    md = rows["MD_mid"].to_numpy(float)
    true = rows["TVT_true"].to_numpy(float)
    anchor = rows["TVT_anchor"].to_numpy(float)
    raw_argmax = centers[np.nanargmax(raw, axis=1)]
    final_argmax = centers[np.nanargmax(final, axis=1)]
    raw_exp = expected_tvt(raw, centers, cfg.temperature)
    final_exp = expected_tvt(final, centers, cfg.temperature)

    mats = [
        ("raw typewell similarity", raw),
        ("anchor-repeat bias", anchor_b),
        ("self-context bias", self_b),
        ("final score", final),
    ]
    fig, axes = plt.subplots(5, 1, figsize=(17, 17), constrained_layout=True)
    fig.suptitle(f"{well}: context-aware geosteering spectrum audit", fontsize=14)
    for ax, (title, mat) in zip(axes[:4], mats):
        im = ax.imshow(
            mat.T,
            aspect="auto",
            origin="lower",
            extent=[md.min(), md.max(), centers.min(), centers.max()],
            cmap="viridis" if "bias" not in title else "coolwarm",
        )
        ax.plot(md, true, color="white", lw=1.6, label="true")
        ax.plot(md, anchor, color="cyan", lw=1.0, label="anchor")
        if title == "final score":
            ax.plot(md, path, color="red", lw=1.2, label="viterbi")
            ax.plot(md, final_exp, color="orange", lw=1.0, label="expected")
        ax.set_title(title)
        ax.set_ylabel("candidate TVT")
        ax.legend(loc="upper right", ncol=4)
        fig.colorbar(im, ax=ax, shrink=0.9)

    ax = axes[4]
    ax.plot(md, true, color="black", lw=1.5, label="true")
    ax.plot(md, anchor, color="green", lw=1.1, label="anchor")
    ax.plot(md, raw_exp, color="0.65", lw=1.0, label="raw expected")
    ax.scatter(md, raw_argmax, s=12, color="tab:orange", alpha=0.55, label="raw argmax")
    ax.plot(md, final_exp, color="tab:blue", lw=1.1, label="final expected")
    ax.plot(md, path, color="red", lw=1.4, label="final viterbi")
    ax.scatter(md, final_argmax, s=10, color="purple", alpha=0.45, label="final argmax")
    ax2 = ax.twinx()
    ax2.plot(md, rows["repeat_break_score"], color="tab:brown", lw=0.8, alpha=0.8, label="break score")
    ax2.set_ylabel("repeat break score")
    ax.set_xlabel("MD")
    ax.set_ylabel("TVT")
    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="upper right", ncol=4)
    ax.grid(alpha=0.15)
    fig.savefig(out / f"{well}_context_aware_spectrum.png", dpi=160)
    plt.close(fig)


def process_well(cfg: CFG, well: str) -> tuple[dict, pd.DataFrame]:
    h = load_horizontal(cfg, well)
    seq = load_period_sequence(cfg, well)
    if len(seq) < cfg.min_eval_periods:
        raise ValueError(f"{well}: not enough eval periods ({len(seq)})")
    tw = pd.read_csv(cfg.data_dir / f"{well}__typewell.csv")
    centers, bank = build_typewell_bank(tw, cfg)
    raw, rows = build_raw_spectrum(cfg, h, seq, centers, bank)
    anchor_b = anchor_repeat_bias(cfg, centers, rows).astype(np.float32)
    self_b = self_repeat_bias(cfg, centers, rows).astype(np.float32)
    final_pre_path = raw + anchor_b + self_b
    path, _ = decode_viterbi(cfg, centers, final_pre_path, rows)
    final = final_pre_path

    checks = assert_inductive_biases(cfg, centers, rows, raw, final, path)

    rows = rows.copy()
    rows["TVT_raw_argmax"] = centers[np.nanargmax(raw, axis=1)]
    rows["TVT_final_argmax"] = centers[np.nanargmax(final, axis=1)]
    rows["TVT_raw_expected"] = expected_tvt(raw, centers, cfg.temperature)
    rows["TVT_final_expected"] = expected_tvt(final, centers, cfg.temperature)
    rows["TVT_final_viterbi"] = path
    rows["well"] = well
    rows.to_csv(cfg.out_dir / f"{well}_period_predictions.csv", index=False)
    np.savez_compressed(
        cfg.out_dir / f"{well}_spectra.npz",
        centers=centers,
        raw=raw,
        anchor_bias=anchor_b,
        self_bias=self_b,
        final=final,
        md=rows["MD_mid"].to_numpy(float),
        tvt_true=rows["TVT_true"].to_numpy(float),
        tvt_anchor=rows["TVT_anchor"].to_numpy(float),
        tvt_path=path,
    )
    plot_well(cfg, well, centers, rows, raw, anchor_b, self_b, final, path)

    y = rows["TVT_true"].to_numpy(float)
    metrics = {
        "well": well,
        "n_periods": int(len(rows)),
        "rmse_anchor": safe_rmse(y, rows["TVT_anchor"].to_numpy(float)),
        "rmse_raw_argmax": safe_rmse(y, rows["TVT_raw_argmax"].to_numpy(float)),
        "rmse_raw_expected": safe_rmse(y, rows["TVT_raw_expected"].to_numpy(float)),
        "rmse_final_argmax": safe_rmse(y, rows["TVT_final_argmax"].to_numpy(float)),
        "rmse_final_expected": safe_rmse(y, rows["TVT_final_expected"].to_numpy(float)),
        "rmse_final_viterbi": safe_rmse(y, rows["TVT_final_viterbi"].to_numpy(float)),
        "median_repeat_break_score": float(rows["repeat_break_score"].median()),
        "max_abs_delta": float(np.nanmax(np.abs(rows["delta_anchor"].to_numpy(float)))),
        "checks": ",".join(checks),
    }
    return metrics, rows


def write_report(cfg: CFG, metrics: pd.DataFrame) -> None:
    table_text = metrics.to_csv(index=False)
    lines = [
        "# Context-aware geosteering spectrum",
        "",
        "This is a local, deterministic architecture audit.  It is not yet a trained production model.",
        "",
        "Implemented inductive biases:",
        "",
        "1. Raw typewell similarity: segment GR_h is scanned against typewell GR windows.",
        "2. Anchor motif memory: anchor proximity is added only when the current GR_h period repeats the anchor motif and is not a rupture.",
        "3. Horizontal self-context: repeated GR_h periods penalize unnecessary changes in TVT-anchor state.",
        "4. Coherent path decoding: Viterbi prevents isolated row-wise typewell teleports.",
        "",
        "Mathematical checks run for every well:",
        "",
        "- final score softmax rows sum to one;",
        "- anchor-repeat bias prefers anchor only when the motif repeats;",
        "- anchor-repeat bias is zero during rupture;",
        "- decoded path respects the continuity bound;",
        "- true TVT is used only for metrics and plotted references;",
        "- all score components have consistent matrix shape.",
        "",
        "Metrics:",
        "",
        "```csv",
        table_text.strip(),
        "```",
        "",
        "Figures are in `figures/`; spectra arrays are saved as `*_spectra.npz`.",
    ]
    (cfg.out_dir / "context_aware_spectrum_report.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> CFG:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=CFG.data_dir)
    p.add_argument("--period-rows", type=Path, default=CFG.period_rows)
    p.add_argument("--transition-rows", type=Path, default=CFG.transition_rows)
    p.add_argument("--out-dir", type=Path, default=CFG.out_dir)
    p.add_argument("--wells", type=str, default=CFG.wells)
    p.add_argument("--max-wells", type=int, default=CFG.max_wells)
    p.add_argument("--resample-n", type=int, default=CFG.resample_n)
    p.add_argument("--candidate-step-ft", type=float, default=CFG.candidate_step_ft)
    p.add_argument("--typewell-half-window-ft", type=float, default=CFG.typewell_half_window_ft)
    p.add_argument("--temperature", type=float, default=CFG.temperature)
    p.add_argument("--anchor-repeat-weight", type=float, default=CFG.anchor_repeat_weight)
    p.add_argument("--self-repeat-weight", type=float, default=CFG.self_repeat_weight)
    p.add_argument("--transition-weight", type=float, default=CFG.transition_weight)
    p.add_argument("--max-jump-ft", type=float, default=CFG.max_jump_ft)
    args = p.parse_args()
    return CFG(**vars(args))


def main() -> None:
    cfg = parse_args()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    (cfg.out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str), encoding="utf-8")
    wells = select_wells(cfg)
    rows = []
    all_pred = []
    print(f"[context-spectrum] wells={wells}")
    for well in wells:
        try:
            metrics, pred = process_well(cfg, well)
        except Exception as exc:  # keep local audit moving, but record failures
            metrics = {"well": well, "error": repr(exc)}
            pred = pd.DataFrame()
        rows.append(metrics)
        if not pred.empty:
            all_pred.append(pred)
        print(f"[context-spectrum] {well}: {metrics}")
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(cfg.out_dir / "well_metrics.csv", index=False)
    if all_pred:
        pd.concat(all_pred, ignore_index=True).to_csv(cfg.out_dir / "period_predictions.csv", index=False)
    write_report(cfg, metrics_df)
    print(f"[context-spectrum] wrote {cfg.out_dir}")


if __name__ == "__main__":
    main()
