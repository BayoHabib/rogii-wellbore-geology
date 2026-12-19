# -*- coding: ascii -*-
"""Visual appreciation of what the current model does and where it fails.

4 panels:
  A. easy well  : truth vs kriged projection (ANCC_krige - Z + C_anchor) tracks.
  B. wrong-basin: projection offset by ~Delta (the +-k*Delta failure).
  C. error decomposition: kriging -> selected -> oracle (pooled RMSE).
  D. per-well anchor level error distribution with the +-Delta/2 tail.
"""

from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from invertible_projection.fixed_shape import AnccSurfacePool  # noqa: E402

DATA = os.path.join("data", "raw", "rogii-wellbore-geology-prediction", "train")
INK = "#14181f"; MUTED = "#8a94a6"; GRID = "#e6e9ef"
TRUTH = "#14181f"; PROJ = "#e8833a"; ORACLE = "#3aa76d"; TAIL = "#d1495b"
BLUE = "#3b6ea5"; VIS = "#eef1f7"


def well_curves(pool, wid, stride=12):
    hw = pd.read_csv(os.path.join(DATA, wid + "__horizontal_well.csv"))
    hw = hw.sort_values("MD").reset_index(drop=True)
    md = hw.MD.values.astype(float); x = hw.X.values.astype(float)
    y = hw.Y.values.astype(float); z = hw.Z.values.astype(float)
    ti = hw.TVT_input.values.astype(float); yt = hw.TVT.values.astype(float)
    vis = np.isfinite(ti); ev = (~vis) & np.isfinite(yt)
    cx, cy = float(np.median(x[vis])), float(np.median(y[vis]))
    bad = pool.bad_wells_for(wid, cx, cy)
    visi = np.where(vis)[0]
    tail = visi[visi >= np.quantile(visi, 0.75)][::stride]
    s_tail = pool.predict(np.c_[x[tail], y[tail]], bad)
    c_anchor = float(np.median(ti[tail] + z[tail] - s_tail))
    e = np.where(ev)[0][::stride]
    s_e = pool.predict(np.c_[x[e], y[e]], bad)
    proj = s_e - z[e] + c_anchor
    return {"md": md, "vis": vis, "e": e, "md_e": md[e],
            "truth": yt[e], "proj": proj, "boundary": md[visi[-1]],
            "md_vis": md[visi], "tvt_vis": ti[visi]}


def plot_well(ax, c, title, note):
    ax.axvspan(c["md_vis"][0], c["boundary"], color=VIS, zorder=0)
    ax.plot(c["md_vis"], c["tvt_vis"], color=BLUE, lw=2.0, label="ancre (visible)")
    ax.plot(c["md_e"], c["truth"], color=TRUTH, lw=2.2, label="TVT vrai")
    ax.plot(c["md_e"], c["proj"], color=PROJ, lw=2.0, ls="--",
            label="projection krigee")
    ax.invert_yaxis()
    ax.set_title(title, fontsize=12, color=INK, loc="left", pad=8, weight="bold")
    ax.set_xlabel("MD (ft)", fontsize=9, color=MUTED)
    ax.set_ylabel("TVT (ft)", fontsize=9, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.text(0.02, 0.04, note, transform=ax.transAxes, fontsize=9.5,
            color=INK, va="bottom",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=GRID))
    ax.legend(fontsize=8, loc="upper right", framealpha=0.9, edgecolor=GRID)


def main() -> int:
    pool = AnccSurfacePool(DATA)
    df = pd.read_csv("basin_field_diagnostic.csv")
    easy = well_curves(pool, "4c3df468")
    wrong = well_curves(pool, "00bbac68")

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Ce que fait le modele : projection krigee + niveau d'ancre, "
                 "raffinee par appariement GR",
                 fontsize=14, weight="bold", color=INK, x=0.02, ha="left")

    plot_well(ax[0, 0], easy, "A. Puits facile - la projection suit la verite",
              "erreur de niveau ~0 ft\nzone bleutee = ancre connue")
    plot_well(ax[0, 1], wrong,
              "B. Puits mauvais-bassin - decalage d'un repeat",
              "l'ancre a pris le mauvais repeat\nprojection ~19 ft (=1 Delta) trop haut")

    # C. error decomposition
    axc = ax[1, 0]
    labels = ["kriging\nseul", "selection\n(deploye)", "oracle\n(plafond)"]
    vals = [15.4, 10.9, 5.5]
    cols = [MUTED, PROJ, ORACLE]
    bars = axc.bar(labels, vals, color=cols, width=0.6, zorder=3)
    for b, v in zip(bars, vals):
        axc.text(b.get_x() + b.get_width() / 2, v + 0.3, "%.1f" % v,
                 ha="center", fontsize=11, color=INK, weight="bold")
    axc.annotate("", xy=(1, 10.9), xytext=(0, 15.4),
                 arrowprops=dict(arrowstyle="->", color=INK, lw=1.3))
    axc.text(0.5, 13.8, "-4.5 ft\n(le neural)", fontsize=8.5, color=INK,
             ha="center")
    axc.annotate("", xy=(2, 5.5), xytext=(1, 10.9),
                 arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.3, ls=":"))
    axc.text(1.5, 8.8, "-5.4 ft\n(generation,\nnon atteint)", fontsize=8.5,
             color=MUTED, ha="center")
    axc.set_ylabel("RMSE poole (ft)", fontsize=9, color=MUTED)
    axc.set_title("C. Decomposition de l'erreur (la regle du 2x)",
                  fontsize=12, color=INK, loc="left", pad=8, weight="bold")
    axc.tick_params(colors=MUTED, labelsize=9)
    axc.set_ylim(0, 17)
    for s in axc.spines.values():
        s.set_color(GRID)
    axc.grid(True, axis="y", color=GRID, lw=0.6); axc.set_axisbelow(True)

    # D. anchor level error distribution + tail
    axd = ax[1, 1]
    err = (df.c_anchor - df.c_true).values
    err = err[np.isfinite(err)]
    dmed = float(np.nanmedian(df.delta))
    thr = dmed / 2
    core = err[np.abs(err) <= thr]; tail = err[np.abs(err) > thr]
    bins = np.linspace(-70, 70, 57)
    axd.hist(core, bins=bins, color=BLUE, alpha=0.85, label="bon bassin (84%)")
    axd.hist(tail, bins=bins, color=TAIL, alpha=0.85,
             label="queue +-kDelta (16%)")
    for s in (-1, 1):
        axd.axvline(s * dmed, color=MUTED, ls=":", lw=1.2)
    axd.axvline(thr, color=MUTED, ls="--", lw=0.9)
    axd.axvline(-thr, color=MUTED, ls="--", lw=0.9)
    axd.text(dmed, axd.get_ylim()[1] * 0.9, "+1 Delta", fontsize=8,
             color=MUTED, ha="center")
    axd.set_xlabel("erreur de niveau de l'ancre (ft)", fontsize=9, color=MUTED)
    axd.set_ylabel("nombre de puits", fontsize=9, color=MUTED)
    axd.set_title("D. La queue +-kDelta domine le RMSE poole",
                  fontsize=12, color=INK, loc="left", pad=8, weight="bold")
    axd.tick_params(colors=MUTED, labelsize=8)
    for s in axd.spines.values():
        s.set_color(GRID)
    axd.legend(fontsize=8.5, edgecolor=GRID)
    axd.grid(True, axis="y", color=GRID, lw=0.6); axd.set_axisbelow(True)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = "model_appreciation.png"
    fig.savefig(out, dpi=130, facecolor="white")
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
