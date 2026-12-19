"""Test whether eval TVT-anchor behaves like a normal distribution.

This is a diagnostic script.  The rows in a well are sequential and strongly
autocorrelated, so classical normality p-values are not the main criterion.
Instead we measure:

- centering around zero anchor;
- symmetry;
- tail consistency with a Gaussian;
- Q-Q error against a fitted Gaussian;
- rough modality.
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


@dataclass
class CFG:
    npz_root: str = "data/npz/rogii"
    split: str = "train"
    out_dir: str = "outputs/tvt_anchor_distribution_normality"
    min_eval_rows: int = 500
    qq_points: int = 99
    top_wells: int = 12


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


def find_anchor(tvt_input: np.ndarray, eval_mask: np.ndarray) -> tuple[int | None, float | None]:
    eval_pos = np.flatnonzero(eval_mask.astype(bool))
    if len(eval_pos) == 0:
        known = np.flatnonzero(np.isfinite(tvt_input))
        if len(known) == 0:
            return None, None
        idx = int(known[-1])
        return idx, float(tvt_input[idx])
    first_eval = int(eval_pos[0])
    known_before = np.flatnonzero((np.arange(len(tvt_input)) < first_eval) & np.isfinite(tvt_input))
    if len(known_before) == 0:
        return None, None
    idx = int(known_before[-1])
    return idx, float(tvt_input[idx])


def normal_ppf_acklam(p: np.ndarray) -> np.ndarray:
    """Fast inverse standard-normal CDF approximation.

    Peter J. Acklam's rational approximation.  Accuracy is more than enough for
    diagnostic Q-Q distances.
    """

    p = np.asarray(p, dtype=float)
    a = np.array(
        [
            -3.969683028665376e01,
            2.209460984245205e02,
            -2.759285104469687e02,
            1.383577518672690e02,
            -3.066479806614716e01,
            2.506628277459239e00,
        ]
    )
    b = np.array(
        [
            -5.447609879822406e01,
            1.615858368580409e02,
            -1.556989798598866e02,
            6.680131188771972e01,
            -1.328068155288572e01,
        ]
    )
    c = np.array(
        [
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e00,
            -2.549732539343734e00,
            4.374664141464968e00,
            2.938163982698783e00,
        ]
    )
    d = np.array(
        [
            7.784695709041462e-03,
            3.224671290700398e-01,
            2.445134137142996e00,
            3.754408661907416e00,
        ]
    )
    plow = 0.02425
    phigh = 1 - plow
    out = np.empty_like(p)

    m = p < plow
    q = np.sqrt(-2 * np.log(p[m]))
    out[m] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    )

    m = (p >= plow) & (p <= phigh)
    q = p[m] - 0.5
    r = q * q
    out[m] = (
        (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)

    m = p > phigh
    q = np.sqrt(-2 * np.log(1 - p[m]))
    out[m] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    )
    return out


def count_modes_hist(x: np.ndarray) -> int:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 50:
        return 0
    hist, _ = np.histogram(x, bins="fd")
    if len(hist) < 5:
        return 1
    s = pd.Series(hist.astype(float)).rolling(5, center=True, min_periods=1).mean().to_numpy()
    peaks = np.flatnonzero((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:])) + 1
    prominent = [i for i in peaks if s[i] >= 0.15 * np.nanmax(s)]
    return int(len(prominent))


def summarize_delta(delta: np.ndarray, qq_points: int) -> dict[str, float]:
    x = np.asarray(delta, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = float(np.mean(x))
    median = float(np.median(x))
    std = float(np.std(x, ddof=0))
    mad = float(np.median(np.abs(x - median)))
    if std <= 1e-9:
        skew = np.nan
        kurt = np.nan
    else:
        z = (x - mean) / std
        skew = float(np.mean(z**3))
        kurt = float(np.mean(z**4) - 3.0)
    q05, q25, q75, q95 = [float(np.quantile(x, q)) for q in [0.05, 0.25, 0.75, 0.95]]
    iqr = q75 - q25
    robust_sigma = iqr / 1.3489795 if iqr > 1e-9 else np.nan
    normal_iqr_ratio = float(iqr / (1.3489795 * std)) if std > 1e-9 else np.nan
    normal_tail_ratio = float((q95 - q05) / (3.2897073 * std)) if std > 1e-9 else np.nan

    probs = np.linspace(0.01, 0.99, int(qq_points))
    emp = np.quantile(x, probs)
    theo = mean + std * normal_ppf_acklam(probs)
    qq_rmse = float(np.sqrt(np.mean((emp - theo) ** 2)))
    qq_rmse_std = float(qq_rmse / std) if std > 1e-9 else np.nan

    return {
        "n_eval": int(n),
        "mean": mean,
        "median": median,
        "std": std,
        "mad": mad,
        "p05": q05,
        "p25": q25,
        "p75": q75,
        "p95": q95,
        "abs_p95": float(np.quantile(np.abs(x), 0.95)),
        "frac_pos": float(np.mean(x > 0)),
        "frac_neg": float(np.mean(x < 0)),
        "skew": skew,
        "excess_kurtosis": kurt,
        "normal_iqr_ratio": normal_iqr_ratio,
        "normal_tail_ratio": normal_tail_ratio,
        "qq_rmse": qq_rmse,
        "qq_rmse_std": qq_rmse_std,
        "modes_hist": count_modes_hist(x),
        "center_error_over_std": float(abs(mean) / std) if std > 1e-9 else np.nan,
        "median_error_over_std": float(abs(median) / std) if std > 1e-9 else np.nan,
    }


def summarize_well(path: Path, cfg: CFG) -> tuple[dict[str, float | str] | None, np.ndarray | None, np.ndarray | None]:
    with np.load(path, allow_pickle=False) as z:
        well = str(z["well_id"].item()) if "well_id" in z.files else path.stem
        md = z["h_MD"].astype(float)
        tvt = z["h_TVT"].astype(float)
        tvt_input = z["h_TVT_input"].astype(float)
        eval_mask = z["h_eval_mask"].astype(bool) if "h_eval_mask" in z.files else ~np.isfinite(tvt_input)

    anchor_idx, anchor_tvt = find_anchor(tvt_input, eval_mask)
    if anchor_idx is None or anchor_tvt is None:
        return None, None, None
    mask = eval_mask & np.isfinite(tvt)
    if int(mask.sum()) < cfg.min_eval_rows:
        return None, None, None
    delta = tvt[mask] - float(anchor_tvt)
    rec = summarize_delta(delta, cfg.qq_points)
    rec.update(
        {
            "well": well,
            "anchor_idx": int(anchor_idx),
            "anchor_md": float(md[anchor_idx]),
            "anchor_tvt": float(anchor_tvt),
            "eval_md_start": float(np.nanmin(md[mask])),
            "eval_md_end": float(np.nanmax(md[mask])),
        }
    )
    return rec, md[mask], delta


def normalish_score(row: pd.Series) -> float:
    terms = [
        float(row["qq_rmse_std"]),
        abs(float(row["skew"])),
        0.5 * abs(float(row["excess_kurtosis"])),
        float(row["center_error_over_std"]),
        float(row["median_error_over_std"]),
        abs(float(row["normal_iqr_ratio"]) - 1.0),
        abs(float(row["normal_tail_ratio"]) - 1.0),
    ]
    return float(np.nansum(terms))


def plot_well(well: str, md: np.ndarray, delta: np.ndarray, rec: pd.Series, out_dir: Path, suffix: str) -> Path:
    x = delta[np.isfinite(delta)]
    mean = float(rec["mean"])
    std = float(rec["std"])
    probs = np.linspace(0.01, 0.99, 99)
    emp = np.quantile(x, probs)
    theo = mean + std * normal_ppf_acklam(probs)
    xs = np.linspace(float(np.min(x)), float(np.max(x)), 400)
    normal_pdf = (1.0 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xs - mean) / std) ** 2) if std > 1e-9 else np.zeros_like(xs)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot(md, delta, color="black", lw=1.0)
    axes[0].axhline(0, color="0.25", lw=0.8)
    axes[0].axhline(mean, color="tab:red", lw=1.0, label="mean")
    axes[0].set_title(f"{well}: TVT-anchor over MD")
    axes[0].set_xlabel("MD")
    axes[0].set_ylabel("TVT-anchor")
    axes[0].legend()

    axes[1].hist(x, bins=60, density=True, alpha=0.6, color="tab:blue", label="empirical")
    if std > 1e-9:
        axes[1].plot(xs, normal_pdf, color="tab:red", lw=1.4, label="fitted normal")
    axes[1].axvline(0, color="0.25", lw=0.8)
    axes[1].set_title(f"hist | qq_std={rec['qq_rmse_std']:.2f}, skew={rec['skew']:.2f}")
    axes[1].set_xlabel("TVT-anchor")
    axes[1].legend()

    axes[2].scatter(theo, emp, s=12, alpha=0.75)
    lo = min(float(np.min(theo)), float(np.min(emp)))
    hi = max(float(np.max(theo)), float(np.max(emp)))
    axes[2].plot([lo, hi], [lo, hi], color="tab:red", lw=1.0)
    axes[2].set_title("Q-Q fitted normal")
    axes[2].set_xlabel("normal quantile")
    axes[2].set_ylabel("empirical quantile")
    axes[2].grid(True, alpha=0.25)

    p = out_dir / f"{suffix}_{well}.png"
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    return p


def write_report(cfg: CFG, summary: pd.DataFrame, fig_paths: list[Path], out_dir: Path) -> None:
    rows = []
    rows.append("# TVT-Anchor Distribution Normality")
    rows.append("")
    rows.append("## Reading Rule")
    rows.append("")
    rows.append("Rows are sequential, so p-values would overstate rejection. The useful diagnostics are `qq_rmse_std`, `skew`, `excess_kurtosis`, centering around zero, and modality.")
    rows.append("")
    rows.append("## Global Counts")
    rows.append("")
    for expr, label in [
        ("qq_rmse_std <= 0.20 and abs(skew) <= 0.5 and abs(excess_kurtosis) <= 1.0", "normal-ish fitted shape"),
        ("abs(mean) <= 2 and abs(median) <= 2", "centered within 2 ft"),
        ("abs(p05) >= 10 and p95 >= 10", "two-sided at least +/-10 ft"),
        ("modes_hist >= 2", "multi-modal histogram"),
    ]:
        n = int(summary.query(expr).shape[0])
        rows.append(f"- `{label}`: {n} / {len(summary)} wells")
    rows.append("")
    rows.append("## Most Normal-Ish")
    cols = ["well", "n_eval", "mean", "median", "std", "p05", "p95", "skew", "excess_kurtosis", "qq_rmse_std", "modes_hist", "normalish_score"]
    rows.append("```csv")
    rows.append(summary.sort_values("normalish_score")[cols].head(20).to_csv(index=False))
    rows.append("```")
    rows.append("")
    rows.append("## Most Non-Normal")
    rows.append("```csv")
    rows.append(summary.sort_values("normalish_score", ascending=False)[cols].head(20).to_csv(index=False))
    rows.append("```")
    rows.append("")
    rows.append("## Figures")
    for p in fig_paths:
        rows.append(f"- `{p.as_posix()}`")
    (out_dir / "tvt_anchor_distribution_normality_report.md").write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz-root", default=CFG.npz_root)
    parser.add_argument("--split", default=CFG.split)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--min-eval-rows", type=int, default=CFG.min_eval_rows)
    parser.add_argument("--top-wells", type=int, default=CFG.top_wells)
    args = parser.parse_args()
    cfg = CFG(npz_root=args.npz_root, split=args.split, out_dir=args.out_dir, min_eval_rows=args.min_eval_rows, top_wells=args.top_wells)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    records = []
    series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for path in load_index(Path(cfg.npz_root), cfg.split):
        rec, md, delta = summarize_well(path, cfg)
        if rec is None or md is None or delta is None:
            continue
        records.append(rec)
        series[str(rec["well"])] = (md, delta)

    summary = pd.DataFrame(records)
    summary["normalish_score"] = summary.apply(normalish_score, axis=1)
    summary = summary.sort_values("well").reset_index(drop=True)
    summary.to_csv(out_dir / "per_well_tvt_anchor_normality.csv", index=False)

    # Explicit subsets: the user-selected oscillatory well, most normal-ish, and most non-normal.
    fig_paths: list[Path] = []
    selected = []
    if "543198e8" in series:
        selected.append(("selected", "543198e8"))
    for well in summary.sort_values("normalish_score")["well"].head(cfg.top_wells // 2).tolist():
        selected.append(("normalish", str(well)))
    for well in summary.sort_values("normalish_score", ascending=False)["well"].head(cfg.top_wells // 2).tolist():
        selected.append(("nonnormal", str(well)))
    seen = set()
    for suffix, well in selected:
        if well in seen or well not in series:
            continue
        seen.add(well)
        row = summary[summary["well"] == well].iloc[0]
        md, delta = series[well]
        fig_paths.append(plot_well(well, md, delta, row, out_dir, suffix))

    write_report(cfg, summary, fig_paths, out_dir)
    print(f"[tvt-anchor-normality] wrote {out_dir}")
    print("[tvt-anchor-normality] global:")
    print(f"wells={len(summary)}")
    print(f"normalish_shape={(summary.query('qq_rmse_std <= 0.20 and abs(skew) <= 0.5 and abs(excess_kurtosis) <= 1.0').shape[0])}")
    print(f"centered_2ft={(summary.query('abs(mean) <= 2 and abs(median) <= 2').shape[0])}")
    print(f"two_sided_10ft={(summary.query('abs(p05) >= 10 and p95 >= 10').shape[0])}")
    cols = ["well", "mean", "median", "std", "p05", "p95", "skew", "excess_kurtosis", "qq_rmse_std", "modes_hist", "normalish_score"]
    print("\\n543198e8:")
    print(summary[summary["well"] == "543198e8"][cols].to_string(index=False))
    print("\\nMost normal-ish:")
    print(summary.sort_values("normalish_score")[cols].head(10).to_string(index=False))
    print("\\nMost non-normal:")
    print(summary.sort_values("normalish_score", ascending=False)[cols].head(10).to_string(index=False))
    print(f"[tvt-anchor-normality] report {out_dir / 'tvt_anchor_distribution_normality_report.md'}")


if __name__ == "__main__":
    main()
