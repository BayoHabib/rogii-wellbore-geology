#!/usr/bin/env python3
"""Plot TVT trajectories for anchor-residual kriging variants by regime."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_anchor_residual_kriging_oof import AnchorResidualKrigingConfig, predict_well


REGIMES = ["anchor_safe", "dynamic_mixed", "drift_up", "drift_down", "oscillating"]


def choose_wells(df: pd.DataFrame, per_regime: int) -> list[str]:
    picks: list[str] = []
    for regime in REGIMES:
        g = df[df["regime"].eq(regime)].copy()
        if g.empty:
            continue
        g["gain_selector"] = g["rmse_hold"] - g["selected_rmse"]
        parts = [
            g.sort_values("gain_selector", ascending=False).head(max(1, per_regime // 2)),
            g.sort_values("gain_selector", ascending=True).head(1),
            g.sort_values("rmse_hold", ascending=False).head(1),
        ]
        sub = pd.concat(parts).drop_duplicates("well").head(per_regime)
        picks.extend(sub["well"].astype(str).tolist())
    return list(dict.fromkeys(picks))


def pred_from_col(r: dict, col: str) -> np.ndarray:
    if col == "rmse_hold":
        return r["_hold"]
    if col == "rmse_krig":
        return r["_krig"]
    if col == "rmse_krig_shrunk":
        return r["_krig_shrunk"]
    if col.startswith("rmse_shrink_s"):
        suffix = col.replace("rmse_", "")
        err_key = f"_err_{suffix}"
        if err_key not in r:
            raise KeyError(err_key)
        return r["_true"] + r[err_key]
    raise KeyError(col)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metrics", default="outputs/anchor_residual_kriging_gr_selector_knn61/gr_selector_metrics.csv")
    p.add_argument("--out-dir", default="outputs/anchor_residual_kriging_tvt_case_visuals")
    p.add_argument("--data-dir", default=AnchorResidualKrigingConfig.data_dir)
    p.add_argument("--per-regime", type=int, default=4)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--sweep-shrink-sigmas", default="1,2,4,8,12,16")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.metrics)
    wells = choose_wells(df, args.per_regime)
    cfg = AnchorResidualKrigingConfig(
        data_dir=args.data_dir,
        out_dir=str(out),
        stride=args.stride,
        sweep_shrink_sigmas=args.sweep_shrink_sigmas,
        plot_examples=0,
    )
    rows = []
    for well in wells:
        meta = df[df["well"].astype(str).eq(str(well))].iloc[0]
        r = predict_well(str(well), cfg.__dict__)
        if r is None:
            continue
        selected_col = str(meta["selected_col"])
        oracle_col = str(meta["oracle_col"])
        selected = pred_from_col(r, selected_col)
        oracle = pred_from_col(r, oracle_col)
        sigma2 = pred_from_col(r, "rmse_shrink_s2")
        sigma1 = pred_from_col(r, "rmse_shrink_s1")
        md = r["_md"]

        fig, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
        ax[0].plot(md, r["_true"], color="black", lw=1.5, label="TVT vrai")
        ax[0].plot(md, r["_hold"], color="0.45", lw=1.1, ls="--", label=f"H0 anchor ({meta['rmse_hold']:.2f})")
        ax[0].plot(md, sigma1, color="#4c78a8", lw=1.0, label=f"sigma=1 ({meta['rmse_shrink_s1']:.2f})")
        ax[0].plot(md, sigma2, color="#59a14f", lw=1.2, label=f"sigma=2 ({meta['rmse_shrink_s2']:.2f})")
        ax[0].plot(md, selected, color="#f28e2b", lw=1.3, label=f"selecteur GR ({meta['selected_rmse']:.2f}, {selected_col.replace('rmse_', '')})")
        ax[0].plot(md, oracle, color="#e15759", lw=1.0, ls=":", label=f"oracle ({meta['oracle_rmse']:.2f}, {oracle_col.replace('rmse_', '')})")
        ax[0].set_ylabel("TVT")
        ax[0].grid(alpha=0.25)
        ax[0].legend(loc="best", fontsize=8)
        ax[0].set_title(
            f"{well} | {meta['regime']} | H0={meta['rmse_hold']:.2f} "
            f"selector={meta['selected_rmse']:.2f} oracle={meta['oracle_rmse']:.2f}"
        )

        anchor = float(meta["anchor_tvt"])
        ax[1].plot(md, r["_true"] - anchor, color="black", lw=1.4, label="vrai - anchor")
        ax[1].plot(md, sigma2 - anchor, color="#59a14f", lw=1.1, label="sigma=2 - anchor")
        ax[1].plot(md, selected - anchor, color="#f28e2b", lw=1.2, label="selecteur - anchor")
        ax[1].plot(md, oracle - anchor, color="#e15759", lw=1.0, ls=":", label="oracle - anchor")
        ax[1].axhline(0.0, color="0.45", lw=0.8)
        ax[1].set_xlabel("MD")
        ax[1].set_ylabel("TVT - anchor")
        ax[1].grid(alpha=0.25)
        ax[1].legend(loc="best", fontsize=8)
        fig.tight_layout()
        path = out / f"{well}_{meta['regime']}_tvt_models.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        rows.append({"well": well, "regime": meta["regime"], "figure": str(path), "selected_col": selected_col, "oracle_col": oracle_col})

    pd.DataFrame(rows).to_csv(out / "case_figures.csv", index=False)
    lines = ["# TVT case visuals", "", f"Generated {len(rows)} figures.", ""]
    for row in rows:
        lines.append(f"- `{Path(row['figure']).name}` | {row['regime']} | selector={row['selected_col']} | oracle={row['oracle_col']}")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[tvt-cases] wrote {out} ({len(rows)} figures)")


if __name__ == "__main__":
    main()
