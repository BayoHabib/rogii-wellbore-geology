"""Analyze GR patterns when true TVT stays close to the last known anchor.

This diagnostic focuses on the regime where the anchor is already a good TVT
prediction:

    abs(TVT_true - TVT_anchor) <= CLOSE_FT

The goal is descriptive, not predictive. It compares GR statistics and local GR
texture across anchor-distance regimes and plots representative wells.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/gr_near_anchor_patterns"
    close_ft: float = 0.5
    mid_ft: float = 2.0
    far_ft: float = 8.0
    local_half_width_md: float = 25.0
    top_wells: int = 12
    max_scatter_points: int = 200_000
    export_points_sample: int = 300_000
    seed: int = 42


def load_index(npz_root: Path, split: str) -> list[Path]:
    rows = json.loads((npz_root / f"{split}_index.json").read_text(encoding="utf-8"))
    paths: list[Path] = []
    for row in rows:
        if split == "train" and not row.get("has_train_target", True):
            continue
        raw = Path(str(row["path"]).replace("\\", "/"))
        for p in (raw, npz_root / raw, npz_root / split / raw.name):
            if p.exists():
                paths.append(p)
                break
    return sorted(paths, key=lambda p: p.stem)


def finite_interp(x_new: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_new = np.asarray(x_new, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 2:
        return np.full_like(x_new, np.nan, dtype=np.float32)
    order = np.argsort(x[m])
    xp = x[m][order]
    fp = y[m][order]
    keep = np.concatenate([[True], np.diff(xp) > 1e-9])
    xp = xp[keep]
    fp = fp[keep]
    if len(xp) < 2:
        return np.full_like(x_new, np.nan, dtype=np.float32)
    return np.interp(x_new, xp, fp, left=np.nan, right=np.nan).astype(np.float32)


def fill_nan_by_axis(axis: np.ndarray, y: np.ndarray) -> np.ndarray:
    out = finite_interp(axis, axis, y)
    finite = np.flatnonzero(np.isfinite(out))
    if len(finite) == 0:
        return np.zeros(len(axis), dtype=np.float32)
    out[: finite[0]] = out[finite[0]]
    out[finite[-1] + 1 :] = out[finite[-1]]
    return out.astype(np.float32)


def derivative_by_md(md: np.ndarray, values: np.ndarray) -> np.ndarray:
    md = np.asarray(md, dtype=float)
    values = np.asarray(values, dtype=float)
    out = np.full(len(md), np.nan, dtype=np.float32)
    m = np.isfinite(md) & np.isfinite(values)
    if int(m.sum()) < 3:
        return out
    idx = np.flatnonzero(m)
    order = np.argsort(md[idx])
    idx_sorted = idx[order]
    md_sorted = md[idx_sorted]
    values_sorted = values[idx_sorted]
    keep = np.concatenate([[True], np.diff(md_sorted) > 1e-9])
    idx_sorted = idx_sorted[keep]
    md_sorted = md_sorted[keep]
    values_sorted = values_sorted[keep]
    if len(md_sorted) < 3:
        return out
    out[idx_sorted] = np.gradient(values_sorted, md_sorted).astype(np.float32)
    return out


def rolling_local_stats(md: np.ndarray, values: np.ndarray, half_width_md: float) -> tuple[np.ndarray, np.ndarray]:
    md = np.asarray(md, dtype=float)
    values = np.asarray(values, dtype=float)
    step = float(np.nanmedian(np.diff(md[np.isfinite(md)]))) if len(md) > 2 else 1.0
    if not np.isfinite(step) or step <= 0:
        step = 1.0
    window = max(3, int(round((2.0 * half_width_md) / step)) + 1)
    if window % 2 == 0:
        window += 1
    s = pd.Series(values)
    local_std = s.rolling(window, center=True, min_periods=max(3, window // 10)).std().to_numpy(dtype=float)
    local_max = s.rolling(window, center=True, min_periods=max(3, window // 10)).max().to_numpy(dtype=float)
    local_min = s.rolling(window, center=True, min_periods=max(3, window // 10)).min().to_numpy(dtype=float)
    return local_std.astype(np.float32), (local_max - local_min).astype(np.float32)


def find_anchor(tvt_input: np.ndarray, eval_mask: np.ndarray) -> dict[str, Any]:
    eval_pos = np.flatnonzero(eval_mask.astype(bool))
    if len(eval_pos) == 0:
        known = np.flatnonzero(np.isfinite(tvt_input))
        if len(known) == 0:
            return {"ok": False, "reason": "no_eval_and_no_tvt_input"}
        anchor_pos = int(known[-1])
        return {
            "ok": True,
            "first_eval_pos": min(anchor_pos + 1, len(tvt_input) - 1),
            "anchor_pos": anchor_pos,
            "anchor_tvt": float(tvt_input[anchor_pos]),
        }
    first_eval = int(eval_pos[0])
    known_before = np.flatnonzero((np.arange(len(tvt_input)) < first_eval) & np.isfinite(tvt_input))
    if len(known_before) == 0:
        return {"ok": False, "reason": "no_known_before_eval", "first_eval_pos": first_eval}
    anchor_pos = int(known_before[-1])
    return {
        "ok": True,
        "first_eval_pos": first_eval,
        "anchor_pos": anchor_pos,
        "anchor_tvt": float(tvt_input[anchor_pos]),
    }


def regime_from_abs_delta(abs_delta: np.ndarray, cfg: CFG) -> np.ndarray:
    regime = np.full(len(abs_delta), "bad", dtype=object)
    regime[abs_delta <= cfg.close_ft] = f"close_le_{cfg.close_ft:g}ft"
    regime[(abs_delta > cfg.close_ft) & (abs_delta <= cfg.mid_ft)] = f"near_{cfg.close_ft:g}_{cfg.mid_ft:g}ft"
    regime[(abs_delta > cfg.mid_ft) & (abs_delta <= cfg.far_ft)] = f"mid_{cfg.mid_ft:g}_{cfg.far_ft:g}ft"
    regime[abs_delta > cfg.far_ft] = f"far_gt_{cfg.far_ft:g}ft"
    return regime


def connected_components(mask: np.ndarray) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def load_case(path: Path, cfg: CFG) -> tuple[dict[str, Any] | None, pd.DataFrame, pd.DataFrame]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(float)
        gr = z["h_GR"].astype(float)
        tvt = z["h_TVT"].astype(float)
        tvt_input = z["h_TVT_input"].astype(float)
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(tvt_input)
    anchor = find_anchor(tvt_input, eval_mask)
    if not anchor["ok"]:
        return None, pd.DataFrame(), pd.DataFrame()
    anchor_tvt = float(anchor["anchor_tvt"])
    delta = tvt - anchor_tvt
    abs_delta = np.abs(delta)
    gr_filled = fill_nan_by_axis(md, gr)
    dgr_dmd = derivative_by_md(md, gr_filled)
    dtvt_dmd = derivative_by_md(md, fill_nan_by_axis(md, tvt))
    local_gr_std, local_gr_range = rolling_local_stats(md, gr_filled, cfg.local_half_width_md)
    finite = np.isfinite(gr_filled) & np.isfinite(delta) & eval_mask
    regime = regime_from_abs_delta(abs_delta, cfg)
    points = pd.DataFrame(
        {
            "well": well,
            "row": np.arange(len(md), dtype=int),
            "MD": md,
            "GR": gr_filled,
            "TVT": tvt,
            "anchor_tvt": anchor_tvt,
            "delta_tvt_anchor": delta,
            "abs_delta_tvt_anchor": abs_delta,
            "dGR_dMD": dgr_dmd,
            "abs_dGR_dMD": np.abs(dgr_dmd),
            "dTVT_dMD": dtvt_dmd,
            "local_GR_std": local_gr_std,
            "local_GR_range": local_gr_range,
            "regime": regime,
            "eval": eval_mask,
        }
    )
    points = points.loc[finite].copy()

    close_mask = eval_mask & np.isfinite(delta) & np.isfinite(gr_filled) & (abs_delta <= cfg.close_ft)
    components = []
    for s, e in connected_components(close_mask):
        sl = slice(s, e + 1)
        component_gr = gr_filled[sl]
        component_md = md[sl]
        if len(component_md) < 2:
            length_md = 0.0
        else:
            length_md = float(component_md[-1] - component_md[0])
        components.append(
            {
                "well": well,
                "start_row": s,
                "end_row": e,
                "start_MD": float(md[s]),
                "end_MD": float(md[e]),
                "length_MD": length_md,
                "n_points": int(e - s + 1),
                "GR_mean": float(np.nanmean(component_gr)),
                "GR_std": float(np.nanstd(component_gr)),
                "GR_min": float(np.nanmin(component_gr)),
                "GR_max": float(np.nanmax(component_gr)),
                "GR_range": float(np.nanmax(component_gr) - np.nanmin(component_gr)),
                "delta_mean": float(np.nanmean(delta[sl])),
                "delta_min": float(np.nanmin(delta[sl])),
                "delta_max": float(np.nanmax(delta[sl])),
            }
        )
    comp_df = pd.DataFrame(components)
    case = {
        "well": well,
        "md": md,
        "gr": gr,
        "gr_filled": gr_filled,
        "tvt": tvt,
        "tvt_input": tvt_input,
        "eval_mask": eval_mask,
        "anchor": anchor,
        "delta": delta,
        "abs_delta": abs_delta,
        "regime": regime,
        "local_gr_std": local_gr_std,
        "local_gr_range": local_gr_range,
    }
    return case, points, comp_df


def summarize_points(points: pd.DataFrame) -> pd.DataFrame:
    cols = ["GR", "abs_dGR_dMD", "local_GR_std", "local_GR_range", "dTVT_dMD", "abs_delta_tvt_anchor"]
    rows = []
    for regime, g in points.groupby("regime", sort=False):
        row = {"regime": regime, "n_points": len(g), "n_wells": g["well"].nunique()}
        for col in cols:
            v = g[col].replace([np.inf, -np.inf], np.nan).dropna()
            if len(v) == 0:
                continue
            row.update(
                {
                    f"{col}_mean": float(v.mean()),
                    f"{col}_std": float(v.std(ddof=0)),
                    f"{col}_p05": float(v.quantile(0.05)),
                    f"{col}_p25": float(v.quantile(0.25)),
                    f"{col}_p50": float(v.quantile(0.50)),
                    f"{col}_p75": float(v.quantile(0.75)),
                    f"{col}_p95": float(v.quantile(0.95)),
                    f"{col}_max": float(v.max()),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def plot_gr_hist(points: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(12, 6))
    regimes = [r for r in points["regime"].dropna().unique()]
    colors = ["tab:green", "tab:blue", "tab:orange", "tab:red"]
    bins = np.linspace(float(points["GR"].quantile(0.005)), float(points["GR"].quantile(0.995)), 120)
    for regime, color in zip(regimes, colors):
        v = points.loc[points["regime"].eq(regime), "GR"].dropna()
        if len(v) == 0:
            continue
        ax.hist(v, bins=bins, density=True, histtype="step", lw=1.8, color=color, label=f"{regime} n={len(v):,}")
    ax.set_title("GR distribution by |TVT_true - TVT_anchor| regime")
    ax.set_xlabel("GR")
    ax.set_ylabel("density")
    ax.grid(alpha=0.25)
    ax.legend()
    out = out_dir / "gr_distribution_by_anchor_distance.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_texture_box(points: pd.DataFrame, out_dir: Path) -> Path:
    metrics = ["abs_dGR_dMD", "local_GR_std", "local_GR_range"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 5), sharex=False)
    regimes = list(points["regime"].dropna().unique())
    for ax, metric in zip(axes, metrics):
        data = [
            points.loc[points["regime"].eq(regime), metric].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
            for regime in regimes
        ]
        ax.boxplot(data, tick_labels=regimes, showfliers=False)
        ax.set_title(metric)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Local GR texture by anchor-distance regime")
    out = out_dir / "gr_texture_by_anchor_distance.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_scatter(points: pd.DataFrame, cfg: CFG, out_dir: Path) -> Path:
    rng = np.random.default_rng(int(cfg.seed))
    data = points.replace([np.inf, -np.inf], np.nan).dropna(subset=["GR", "delta_tvt_anchor", "local_GR_range"])
    if len(data) > int(cfg.max_scatter_points):
        data = data.iloc[rng.choice(len(data), size=int(cfg.max_scatter_points), replace=False)].copy()
    fig, ax = plt.subplots(figsize=(12, 6))
    sc = ax.scatter(
        data["delta_tvt_anchor"],
        data["GR"],
        c=data["local_GR_range"],
        cmap="viridis",
        s=4,
        alpha=0.25,
        linewidth=0,
    )
    ax.axvline(-cfg.close_ft, color="tab:green", ls="--", lw=1)
    ax.axvline(cfg.close_ft, color="tab:green", ls="--", lw=1)
    ax.set_title("GR vs signed TVT-anchor deviation, colored by local GR range")
    ax.set_xlabel("TVT_true - TVT_anchor ft")
    ax.set_ylabel("GR")
    ax.grid(alpha=0.25)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label(f"local GR range over +/-{cfg.local_half_width_md:g} MD-ft")
    out = out_dir / "gr_vs_signed_anchor_delta.png"
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_well_case(case: dict[str, Any], cfg: CFG, out_dir: Path) -> Path:
    well = str(case["well"])
    md = np.asarray(case["md"], dtype=float)
    gr = np.asarray(case["gr_filled"], dtype=float)
    tvt = np.asarray(case["tvt"], dtype=float)
    tvt_input = np.asarray(case["tvt_input"], dtype=float)
    eval_mask = np.asarray(case["eval_mask"], dtype=bool)
    delta = np.asarray(case["delta"], dtype=float)
    anchor = case["anchor"]
    anchor_tvt = float(anchor["anchor_tvt"])
    anchor_pos = int(anchor["anchor_pos"])
    first_eval_pos = int(anchor["first_eval_pos"])
    close = eval_mask & np.isfinite(delta) & (np.abs(delta) <= cfg.close_ft)
    lower_gr, upper_gr = rolling_local_stats(md, gr, cfg.local_half_width_md)
    # Use quantile-like envelope for the plot, not min/max local range.
    q_low, q_high = pd.Series(gr).rolling(
        max(3, int(round(2 * cfg.local_half_width_md / max(np.nanmedian(np.diff(md)), 1e-6))) + 1),
        center=True,
        min_periods=3,
    ).quantile(0.05), pd.Series(gr).rolling(
        max(3, int(round(2 * cfg.local_half_width_md / max(np.nanmedian(np.diff(md)), 1e-6))) + 1),
        center=True,
        min_periods=3,
    ).quantile(0.95)

    fig, ax_gr = plt.subplots(figsize=(16, 7))
    ax_tvt = ax_gr.twinx()
    ax_gr.plot(md, gr, color="0.68", lw=0.8, label="GR_h")
    ax_gr.plot(md, q_high, color="tab:red", ls="--", lw=1.0, label="GR p95 local envelope")
    ax_gr.plot(md, q_low, color="tab:blue", ls="--", lw=1.0, label="GR p05 local envelope")
    ax_gr.fill_between(md, q_low.to_numpy(dtype=float), q_high.to_numpy(dtype=float), color="0.8", alpha=0.15)
    ax_gr.scatter(md[close], gr[close], s=15, color="tab:green", edgecolor="black", linewidth=0.25, label=f"|TVT-anchor| <= {cfg.close_ft:g}ft")
    ax_gr.axvspan(md[first_eval_pos], md[-1], color="0.90", alpha=0.28, label="eval zone")
    ax_gr.axvline(md[anchor_pos], color="tab:green", lw=1.0, alpha=0.7)
    ax_tvt.plot(md, tvt, color="black", lw=1.1, label="TVT true")
    ax_tvt.axhline(anchor_tvt, color="tab:green", lw=1.0, label="TVT anchor")
    finite_input = np.isfinite(tvt_input)
    ax_tvt.scatter(md[finite_input], tvt_input[finite_input], s=5, color="tab:green", alpha=0.35, label="TVT_input")
    ax_gr.set_title(f"{well}: GR pattern when TVT is close to anchor")
    ax_gr.set_xlabel("MD")
    ax_gr.set_ylabel("GR")
    ax_tvt.set_ylabel("TVT")
    ax_gr.grid(alpha=0.22)
    h1, l1 = ax_gr.get_legend_handles_labels()
    h2, l2 = ax_tvt.get_legend_handles_labels()
    ax_gr.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, ncol=3)
    fig.tight_layout()
    well_dir = out_dir / "well_examples" / well
    well_dir.mkdir(parents=True, exist_ok=True)
    out = well_dir / f"{well}_gr_near_anchor_patterns.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def write_report(out_dir: Path, cfg: CFG, summary: pd.DataFrame, components: pd.DataFrame, figures: list[Path]) -> Path:
    close_regime = f"close_le_{cfg.close_ft:g}ft"
    close = summary.loc[summary["regime"].eq(close_regime)]
    lines = [
        "# GR near-anchor pattern analysis",
        "",
        f"Definition: `abs(TVT_true - TVT_anchor) <= {cfg.close_ft:g} ft` in eval rows.",
        f"Local GR texture window: +/- `{cfg.local_half_width_md:g}` MD-ft.",
        "",
        "## Regime summary",
        "",
        "Full CSV: `gr_near_anchor_regime_summary.csv`.",
        "",
        "```text",
        summary[
            [
                "regime",
                "n_points",
                "n_wells",
                "GR_p50",
                "GR_p95",
                "GR_max",
                "local_GR_range_p50",
                "local_GR_range_p95",
            ]
        ].to_string(index=False, float_format=lambda x: f"{x:.3f}")
        if not summary.empty
        else "No summary rows.",
        "```",
        "",
        "## Close-component summary",
        "",
    ]
    if not components.empty:
        comp_desc = components[["length_MD", "n_points", "GR_mean", "GR_std", "GR_range"]].describe(
            percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]
        )
        lines.extend(["```text", comp_desc.to_string(float_format=lambda x: f"{x:.3f}"), "```"])
    else:
        lines.append("No close components.")
    lines.extend(["", "## Figures", ""])
    for fig in figures:
        lines.append(f"- [{fig.name}]({fig.as_posix()})")
    if not close.empty:
        row = close.iloc[0]
        lines.extend(
            [
                "",
                "## Short reading",
                "",
                f"- Close-anchor GR median: `{row.get('GR_p50', np.nan):.2f}`.",
                f"- Close-anchor GR p95: `{row.get('GR_p95', np.nan):.2f}`.",
                f"- Close-anchor local GR range median: `{row.get('local_GR_range_p50', np.nan):.2f}`.",
                f"- Close-anchor local GR range p95: `{row.get('local_GR_range_p95', np.nan):.2f}`.",
            ]
        )
    report = out_dir / "gr_near_anchor_pattern_report.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    return report


def run(cfg: CFG) -> None:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = load_index(Path(cfg.npz_root), cfg.split)
    all_points = []
    all_components = []
    cases = []
    for path in paths:
        case, points, components = load_case(path, cfg)
        if case is None or points.empty:
            continue
        cases.append(case)
        all_points.append(points)
        if not components.empty:
            all_components.append(components)
    points_df = pd.concat(all_points, ignore_index=True) if all_points else pd.DataFrame()
    components_df = pd.concat(all_components, ignore_index=True) if all_components else pd.DataFrame()
    rng = np.random.default_rng(int(cfg.seed))
    if len(points_df) > int(cfg.export_points_sample):
        export_idx = rng.choice(len(points_df), size=int(cfg.export_points_sample), replace=False)
        points_df.iloc[np.sort(export_idx)].to_csv(out_dir / "near_anchor_points_sample.csv.gz", index=False, compression="gzip")
    else:
        points_df.to_csv(out_dir / "near_anchor_points_sample.csv.gz", index=False, compression="gzip")
    components_df.to_csv(out_dir / "near_anchor_components.csv", index=False)
    summary = summarize_points(points_df)
    summary.to_csv(out_dir / "gr_near_anchor_regime_summary.csv", index=False)
    figures = [
        plot_gr_hist(points_df, out_dir),
        plot_texture_box(points_df, out_dir),
        plot_scatter(points_df, cfg, out_dir),
    ]
    if not components_df.empty:
        top_wells = (
            components_df.groupby("well")["n_points"].sum().sort_values(ascending=False).head(int(cfg.top_wells)).index.tolist()
        )
    else:
        top_wells = []
    for case in cases:
        if str(case["well"]) in top_wells:
            figures.append(plot_well_case(case, cfg, out_dir))
    report = write_report(out_dir, cfg, summary, components_df, figures)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    (out_dir / "figures.txt").write_text("\n".join(str(p) for p in figures) + "\n", encoding="utf-8")
    print(f"[near-anchor] wrote {out_dir}")
    print(report)
    print(summary[["regime", "n_points", "n_wells", "GR_p50", "GR_p95", "GR_max", "local_GR_range_p50", "local_GR_range_p95"]].to_string(index=False))
    for fig in figures[:8]:
        print(fig)


def build_argparser() -> argparse.ArgumentParser:
    defaults = CFG()
    ap = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(defaults).items():
        ap.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    return ap


def main() -> None:
    run(CFG(**vars(build_argparser().parse_args())))


if __name__ == "__main__":
    main()
