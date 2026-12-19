"""OOF audit for GR_h regime routing.

The goal is not to solve TVT directly.  It tests a simpler question:

Can descriptors of horizontal GR identify which TVT-anchor regime a well is in?

Regime labels are derived from train-only target TVT for audit:

* stable      : TVT stays close to the anchor;
* drift_pos   : TVT moves mostly above the anchor;
* drift_neg   : TVT moves mostly below the anchor;
* oscillating : TVT visits both sides of the anchor;
* complex     : remaining mixed cases.

The router uses only GR_h/sampling descriptors available in test.  A lightweight
prototype decoder then measures whether regime information alone has value:

* anchor baseline               : constant last known TVT_input;
* oracle-regime prototype        : median train delta(TVT-anchor) curve by true regime;
* predicted-regime prototype     : same prototype, but using the OOF predicted regime.

This is a formulation test, not a final model.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


@dataclass
class CFG:
    data_dir: str = "data/raw/rogii-wellbore-geology-prediction/train"
    audit_dir: str = "outputs/horizontal_gr_signal_audit"
    out_dir: str = "outputs/grh_regime_router_oof"
    n_folds: int = 5
    seed: int = 42
    stable_abs_p95_ft: float = 8.0
    drift_abs_ft: float = 12.0
    neutral_ft: float = 2.0
    oscillation_side_ft: float = 8.0
    prototype_grid_size: int = 256
    n_estimators: int = 500
    max_depth: int = 7
    min_samples_leaf: int = 5
    plot_wells: str = "543198e8,e03b45fd,3932faa6,1b1eba53,511e1db0"
    plot_top: int = 10


FEATURE_COLS = [
    "n_eval",
    "gr_missing_frac_eval",
    "md_step_median",
    "md_step_p90",
    "gr_eval_p05",
    "gr_eval_p50",
    "gr_eval_p95",
    "gr_eval_iqr",
    "gr_state_abs_p95",
    "gr_center_state_abs_p95",
    "gr_width_state_abs_p95",
    "gr_slope_abs_p95",
]


def label_regime(row: pd.Series, cfg: CFG) -> str:
    p05 = float(row["delta_p05"])
    p95 = float(row["delta_p95"])
    abs_p95 = float(row["abs_delta_p95"])
    if abs_p95 <= float(cfg.stable_abs_p95_ft):
        return "stable"
    if p05 <= -float(cfg.oscillation_side_ft) and p95 >= float(cfg.oscillation_side_ft):
        return "oscillating"
    if p05 >= -float(cfg.neutral_ft) and p95 >= float(cfg.drift_abs_ft):
        return "drift_pos"
    if p95 <= float(cfg.neutral_ft) and p05 <= -float(cfg.drift_abs_ft):
        return "drift_neg"
    return "complex"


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


def load_curve(well: str, data_dir: Path) -> dict[str, np.ndarray | float | str] | None:
    h_path = data_dir / f"{well}__horizontal_well.csv"
    if not h_path.exists():
        return None
    h = pd.read_csv(h_path)
    if not {"MD", "TVT", "TVT_input"}.issubset(h.columns):
        return None
    md = h["MD"].to_numpy(float)
    tvt = h["TVT"].to_numpy(float)
    tvt_input = h["TVT_input"].to_numpy(float)
    eval_mask = ~np.isfinite(tvt_input) & np.isfinite(tvt)
    anchor_pos, anchor_tvt = find_anchor(tvt_input, eval_mask)
    if anchor_pos is None or anchor_tvt is None:
        return None
    idx = np.flatnonzero(eval_mask & (np.arange(len(h)) > anchor_pos) & np.isfinite(tvt))
    if len(idx) < 5:
        return None
    md_eval = md[idx]
    span = float(md_eval[-1] - md_eval[0])
    if not np.isfinite(span) or span <= 0:
        s = np.linspace(0.0, 1.0, len(idx), dtype=np.float32)
    else:
        s = ((md_eval - md_eval[0]) / span).astype(np.float32)
    delta = (tvt[idx] - float(anchor_tvt)).astype(np.float32)
    return {
        "well": well,
        "row": idx.astype(np.int32),
        "MD": md_eval.astype(np.float32),
        "s": s,
        "delta": delta,
        "TVT_true": tvt[idx].astype(np.float32),
        "anchor_tvt": float(anchor_tvt),
    }


def interp_curve(curve: dict[str, Any], grid: np.ndarray) -> np.ndarray:
    s = np.asarray(curve["s"], dtype=float)
    delta = np.asarray(curve["delta"], dtype=float)
    order = np.argsort(s)
    s = s[order]
    delta = delta[order]
    keep = np.concatenate([[True], np.diff(s) > 1e-9])
    s = s[keep]
    delta = delta[keep]
    if len(s) < 2:
        return np.full(len(grid), np.nan, dtype=np.float32)
    return np.interp(grid, s, delta, left=delta[0], right=delta[-1]).astype(np.float32)


def build_prototypes(train_wells: list[str], regimes: dict[str, str], curves: dict[str, dict[str, Any]], grid: np.ndarray) -> dict[str, np.ndarray]:
    by_regime: dict[str, list[np.ndarray]] = {}
    all_curves: list[np.ndarray] = []
    for well in train_wells:
        curve = curves.get(well)
        if curve is None:
            continue
        y = interp_curve(curve, grid)
        if not np.isfinite(y).any():
            continue
        by_regime.setdefault(regimes[well], []).append(y)
        all_curves.append(y)
    fallback = np.nanmedian(np.vstack(all_curves), axis=0).astype(np.float32) if all_curves else np.zeros(len(grid), dtype=np.float32)
    out: dict[str, np.ndarray] = {"__fallback__": fallback}
    for regime, arrs in by_regime.items():
        out[regime] = np.nanmedian(np.vstack(arrs), axis=0).astype(np.float32)
    return out


def predict_curve(curve: dict[str, Any], proto: np.ndarray, grid: np.ndarray) -> np.ndarray:
    s = np.asarray(curve["s"], dtype=float)
    delta_pred = np.interp(s, grid, proto, left=float(proto[0]), right=float(proto[-1]))
    return np.float32(curve["anchor_tvt"]) + delta_pred.astype(np.float32)


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    err = np.asarray(y, dtype=float) - np.asarray(p, dtype=float)
    m = np.isfinite(err)
    if int(m.sum()) == 0:
        return np.nan
    return float(np.sqrt(np.mean(err[m] ** 2)))


def prepare_table(cfg: CFG) -> pd.DataFrame:
    path = Path(cfg.audit_dir) / "per_well_grh_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run experiments/analyze_horizontal_gr_signal.py first.")
    per = pd.read_csv(path)
    per["regime"] = per.apply(lambda r: label_regime(r, cfg), axis=1)
    needed = ["well", "regime", "anchor_rmse_eval", "abs_delta_p95", "delta_p05", "delta_p95"] + FEATURE_COLS
    per = per[needed].replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURE_COLS + ["regime"])
    return per.reset_index(drop=True)


def run_oof(cfg: CFG) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], np.ndarray, list[str], dict[str, np.ndarray]]:
    per = prepare_table(cfg)
    data_dir = Path(cfg.data_dir)
    curves = {well: load_curve(str(well), data_dir) for well in per["well"]}
    curves = {k: v for k, v in curves.items() if v is not None}
    per = per.loc[per["well"].isin(curves)].reset_index(drop=True)

    X = per[FEATURE_COLS].to_numpy(float)
    med = np.nanmedian(X, axis=0)
    inds = np.where(~np.isfinite(X))
    X[inds] = np.take(med, inds[1])
    labels = per["regime"].to_numpy(str)
    le = LabelEncoder()
    y = le.fit_transform(labels)
    counts = pd.Series(labels).value_counts()
    min_class = int(counts.min())
    n_splits = min(int(cfg.n_folds), min_class)
    if n_splits < 2:
        raise RuntimeError(f"Not enough class support for OOF: {counts.to_dict()}")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(cfg.seed))
    grid = np.linspace(0.0, 1.0, int(cfg.prototype_grid_size), dtype=np.float32)

    pred_label = np.empty(len(per), dtype=object)
    proba = np.full((len(per), len(le.classes_)), np.nan, dtype=np.float32)
    row_records: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    regimes = dict(zip(per["well"].astype(str), per["regime"].astype(str)))
    final_prototypes: dict[str, np.ndarray] = {}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        clf = RandomForestClassifier(
            n_estimators=int(cfg.n_estimators),
            max_depth=int(cfg.max_depth),
            min_samples_leaf=int(cfg.min_samples_leaf),
            class_weight="balanced",
            random_state=int(cfg.seed) + fold,
            n_jobs=-1,
        )
        clf.fit(X[tr_idx], y[tr_idx])
        pred_y = clf.predict(X[va_idx])
        pred_label[va_idx] = le.inverse_transform(pred_y)
        if hasattr(clf, "predict_proba"):
            proba[va_idx] = clf.predict_proba(X[va_idx]).astype(np.float32)

        train_wells = per.iloc[tr_idx]["well"].astype(str).tolist()
        prototypes = build_prototypes(train_wells, regimes, curves, grid)
        final_prototypes = prototypes
        fold_rows = []
        for pos in va_idx:
            well = str(per.iloc[pos]["well"])
            curve = curves[well]
            true = np.asarray(curve["TVT_true"], dtype=float)
            anchor_pred = np.full(len(true), float(curve["anchor_tvt"]), dtype=float)
            true_regime = str(per.iloc[pos]["regime"])
            predicted_regime = str(pred_label[pos])
            oracle_proto = prototypes.get(true_regime, prototypes["__fallback__"])
            pred_proto = prototypes.get(predicted_regime, prototypes["__fallback__"])
            oracle_pred = predict_curve(curve, oracle_proto, grid)
            routed_pred = predict_curve(curve, pred_proto, grid)
            rec = {
                "fold": int(fold),
                "well": well,
                "true_regime": true_regime,
                "pred_regime": predicted_regime,
                "label_ok": bool(true_regime == predicted_regime),
                "n_eval": int(len(true)),
                "anchor_rmse": rmse(true, anchor_pred),
                "oracle_proto_rmse": rmse(true, oracle_pred),
                "pred_proto_rmse": rmse(true, routed_pred),
            }
            fold_rows.append(rec)
            row_records.append(rec)
        fold_df = pd.DataFrame(fold_rows)
        fold_records.append(
            {
                "fold": int(fold),
                "n_wells": int(len(fold_df)),
                "label_accuracy": float(np.mean(fold_df["label_ok"])),
                "anchor_rmse_mean": float(fold_df["anchor_rmse"].mean()),
                "oracle_proto_rmse_mean": float(fold_df["oracle_proto_rmse"].mean()),
                "pred_proto_rmse_mean": float(fold_df["pred_proto_rmse"].mean()),
            }
        )

    oof = pd.DataFrame(row_records).sort_values("well").reset_index(drop=True)
    oof["anchor_gain_oracle_proto"] = oof["anchor_rmse"] - oof["oracle_proto_rmse"]
    oof["anchor_gain_pred_proto"] = oof["anchor_rmse"] - oof["pred_proto_rmse"]
    per["pred_regime"] = pred_label
    per["pred_regime_ok"] = per["regime"].eq(per["pred_regime"])
    for i, cls in enumerate(le.classes_):
        per[f"proba_{cls}"] = proba[:, i]
    summary = {
        "n_wells": int(len(per)),
        "n_folds": int(n_splits),
        "class_counts": counts.to_dict(),
        "label_accuracy": float(per["pred_regime_ok"].mean()),
        "label_balanced_accuracy": float(balanced_accuracy_score(le.transform(per["regime"]), le.transform(per["pred_regime"]))),
        "mean_anchor_rmse": float(oof["anchor_rmse"].mean()),
        "mean_oracle_proto_rmse": float(oof["oracle_proto_rmse"].mean()),
        "mean_pred_proto_rmse": float(oof["pred_proto_rmse"].mean()),
        "median_anchor_rmse": float(oof["anchor_rmse"].median()),
        "median_oracle_proto_rmse": float(oof["oracle_proto_rmse"].median()),
        "median_pred_proto_rmse": float(oof["pred_proto_rmse"].median()),
        "frac_oracle_proto_beats_anchor": float((oof["oracle_proto_rmse"] < oof["anchor_rmse"]).mean()),
        "frac_pred_proto_beats_anchor": float((oof["pred_proto_rmse"] < oof["anchor_rmse"]).mean()),
    }
    return per, oof, summary, grid, list(le.classes_), final_prototypes


def plot_outputs(per: pd.DataFrame, oof: pd.DataFrame, grid: np.ndarray, classes: list[str], prototypes: dict[str, np.ndarray], cfg: CFG, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    cm = confusion_matrix(per["regime"], per["pred_regime"], labels=classes)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(np.arange(len(classes)), labels=classes, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(classes)), labels=classes)
    ax.set_xlabel("predicted regime")
    ax.set_ylabel("true regime")
    ax.set_title("OOF GR_h regime router confusion matrix")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    path = out_dir / "confusion_matrix.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(10, 6))
    for cls in classes:
        if cls in prototypes:
            ax.plot(grid, prototypes[cls], lw=1.5, label=cls)
    ax.axhline(0, color="0.25", lw=0.8)
    ax.set_xlabel("normalized eval progress")
    ax.set_ylabel("prototype delta(TVT-anchor)")
    ax.set_title("Median train delta curves by regime")
    ax.legend(loc="best")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path = out_dir / "regime_delta_prototypes.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(oof["anchor_rmse"], oof["pred_proto_rmse"], s=15, alpha=0.4)
    lim = float(np.nanpercentile(np.r_[oof["anchor_rmse"], oof["pred_proto_rmse"]], 98))
    ax.plot([0, lim], [0, lim], color="0.25", lw=0.9)
    ax.set_xlabel("anchor RMSE")
    ax.set_ylabel("predicted-regime prototype RMSE")
    ax.set_title("Does regime routing beat anchor?")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path = out_dir / "anchor_vs_routed_proto_rmse.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths.append(path)
    return paths


def write_report(per: pd.DataFrame, oof: pd.DataFrame, summary: dict[str, Any], fig_paths: list[Path], cfg: CFG, out_dir: Path) -> None:
    bad = oof.sort_values("pred_proto_rmse", ascending=False).head(12)
    gains = oof.sort_values("anchor_gain_pred_proto", ascending=False).head(12)
    losses = oof.sort_values("anchor_gain_pred_proto").head(12)
    lines = [
        "# GR_h Regime Router OOF",
        "",
        "This tests whether well-level GR_h descriptors can route wells into TVT-anchor regimes.",
        "",
        "## Summary",
        "",
        "```json",
        json.dumps(summary, indent=2),
        "```",
        "",
        "## Regime Counts",
        "",
        "```csv",
        per["regime"].value_counts().rename_axis("regime").reset_index(name="count").to_csv(index=False),
        "```",
        "",
        "## Best Routed Gains",
        "",
        "```csv",
        gains.to_csv(index=False),
        "```",
        "",
        "## Worst Routed Losses",
        "",
        "```csv",
        losses.to_csv(index=False),
        "```",
        "",
        "## Worst Predicted Prototype RMSE",
        "",
        "```csv",
        bad.to_csv(index=False),
        "```",
        "",
        "## Figures",
        "",
    ]
    for p in fig_paths:
        lines.append(f"- `{p.as_posix()}`")
    (out_dir / "grh_regime_router_oof_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=CFG.data_dir)
    parser.add_argument("--audit-dir", default=CFG.audit_dir)
    parser.add_argument("--out-dir", default=CFG.out_dir)
    parser.add_argument("--n-folds", type=int, default=CFG.n_folds)
    parser.add_argument("--seed", type=int, default=CFG.seed)
    parser.add_argument("--stable-abs-p95-ft", type=float, default=CFG.stable_abs_p95_ft)
    parser.add_argument("--drift-abs-ft", type=float, default=CFG.drift_abs_ft)
    parser.add_argument("--neutral-ft", type=float, default=CFG.neutral_ft)
    parser.add_argument("--oscillation-side-ft", type=float, default=CFG.oscillation_side_ft)
    parser.add_argument("--prototype-grid-size", type=int, default=CFG.prototype_grid_size)
    parser.add_argument("--n-estimators", type=int, default=CFG.n_estimators)
    parser.add_argument("--max-depth", type=int, default=CFG.max_depth)
    parser.add_argument("--min-samples-leaf", type=int, default=CFG.min_samples_leaf)
    parser.add_argument("--plot-wells", default=CFG.plot_wells)
    parser.add_argument("--plot-top", type=int, default=CFG.plot_top)
    args = parser.parse_args()
    cfg = CFG(**vars(args))
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    per, oof, summary, grid, classes, prototypes = run_oof(cfg)
    per.to_csv(out_dir / "well_regime_oof_predictions.csv", index=False)
    oof.to_csv(out_dir / "oof_regime_prototype_metrics.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    proto_df = pd.DataFrame({"progress": grid})
    for cls, values in prototypes.items():
        proto_df[cls] = values
    proto_df.to_csv(out_dir / "regime_delta_prototypes.csv", index=False)
    fig_paths = plot_outputs(per, oof, grid, classes, prototypes, cfg, out_dir)
    write_report(per, oof, summary, fig_paths, cfg, out_dir)
    print("[grh-router] summary")
    print(pd.Series(summary).to_string())
    print(f"[grh-router] wrote {out_dir}")


if __name__ == "__main__":
    main()
