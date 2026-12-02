"""Two evaluation graphics for the SMOLDER paper, from the output of
smolder/evaluation/pr_reliability.py (stored scores of 2019 and 2020, nothing recomputed here):

  fig_pr_curves          precision-recall curves of SMOLDER and persistence, 2019 (validation) and
                         2020 (test), both axes logarithmic, base rate dotted, the best-F2 operating
                         point chosen on 2019 marked on each curve (17.7 cm wide)
  fig_score_reliability  observed fraction of pixels that burned in the next 3 days against the SMOLDER
                         score, in bins by rank from the top (top 0.01 % to the lowest 90 %), log axes,
                         2019 and 2020; the diagonal is what a probability would give (8.5 cm wide)

Writes supplement/<name>.png (300 dpi), .pdf and .csv (the plotted values).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from style_smolder import ACCENT, ACCENT2, INK, MUTED, new_figure, style_axes

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "experiments")
OUT = os.environ.get("FIG_OUT", os.path.join(HERE, "supplement"))
FILES = {2019: os.path.join(RES, "final", "causal_b_50ep_seed123", "pr_reliability_2019.json"),
         2020: os.path.join(RES, "smolder", "causal_b_50ep_seed123", "test_2020", "pr_reliability_2020.json")}
GREY = "#5F5F64"
FS, FS_LAB, FS_TITLE = 7, 7.5, 8
CM = 1 / 2.54
J = {y: json.load(open(p)) for y, p in FILES.items()}
Z = {y: np.load(os.path.join(HERE, "data", f"pr_curves_{y}.npz")) for y in FILES}


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


def pr_figure():
    fig = new_figure((17.7 * CM, 3.1))
    axes = [fig.add_axes([0.085, 0.28, 0.40, 0.62]), fig.add_axes([0.585, 0.28, 0.40, 0.62])]
    rows = []
    for ax, y, title in zip(axes, (2019, 2020), ("(a) 2019, validation", "(b) 2020, test")):
        for name, col, ls in (("persistence", GREY, (0, (5, 3))), ("SMOLDER", ACCENT, "-")):
            r, p = Z[y][f"{name}_recall"], Z[y][f"{name}_precision"]
            ax.plot(r, p, color=col, ls=ls, lw=1.4, zorder=4)
            rows += [dict(year=y, ranking=name, recall=a, precision=b) for a, b in zip(r, p)]
            op = J[y]["rankings"][name]["operating_sample"]
            ax.plot(op["recall"], op["precision"], "o", ms=4.5, mfc="white", mec=col, mew=1.2, zorder=6)
        base = J[y]["rankings"]["SMOLDER"]["base_rate"]
        ax.axhline(base, color=INK, ls=":", lw=1.0, zorder=3)
        ax.text(1.2e-3, base * 1.12, "base rate", ha="left", va="bottom", fontsize=FS, color=INK)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(1e-3, 1.0); ax.set_ylim(1e-4, 1.0)
        ax.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax.set_xticklabels(["0.001", "0.01", "0.1", "1"])
        ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.1", "1"])
        ax.set_xlabel("Recall (share of the fire caught)", fontsize=FS_LAB, color=INK)
        ax.set_ylabel("Precision", fontsize=FS_LAB, color=INK)
        ax.set_title(title, fontsize=FS_TITLE, fontweight="bold", color=INK, loc="left", pad=4)
        style_axes(ax); ax.tick_params(labelsize=FS, length=3); ax.minorticks_off()
        a_s, a_p = (J[y]["rankings"][n]["auc_pr"] for n in ("SMOLDER", "persistence"))
        ax.text(0.03, 0.32, f"AUC-PR  SMOLDER {a_s:.3f}\n               persistence {a_p:.3f}", transform=ax.transAxes,
                fontsize=FS, color=INK, ha="left", va="bottom", linespacing=1.25,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    fig.legend(handles=[Line2D([], [], color=ACCENT, lw=1.4, label="SMOLDER"),
                        Line2D([], [], color=GREY, lw=1.4, ls=(0, (5, 3)), label="persistence"),
                        Line2D([], [], color=INK, lw=1.0, ls=":", label="base rate of fire"),
                        Line2D([], [], color=INK, marker="o", ls="", ms=4.5, mfc="white", mew=1.2,
                               label="threshold chosen on 2019 (best F2)")],
               loc="lower center", ncol=4, frameon=False, fontsize=FS, columnspacing=1.8, handlelength=1.8,
               bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_pr_curves")
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fig_pr_curves.csv"), index=False, float_format="%.8g")


def reliability_figure():
    """Observed fraction of pixels that burned against the mean SMOLDER score of each bin of ranks
    (bins from the highest score: top 0.01 %, 0.01 to 0.03 %, ... , 3 to 10 %, the lowest 90 %).
    No error bars: the binomial interval of the pixel counts (columns ci95_* in the csv) is far narrower
    than the real uncertainty, because fire pixels cluster in space and time."""
    fig = new_figure((8.5 * CM, 3.1))
    ax = fig.add_axes([0.175, 0.205, 0.795, 0.715])
    rows = []
    lo, hi = 0.2, 1.18
    ax.plot([lo, 1.0], [lo, 1.0], color=INK, ls=":", lw=1.0, zorder=3)
    for y, col, mk in ((2019, ACCENT, "o"), (2020, ACCENT2, "s")):
        R = pd.DataFrame(J[y]["reliability_SMOLDER"])
        ax.plot(R.mean_score, R.observed_fraction, color=col, marker=mk, ms=3.8, lw=1.2, mfc=col, mec="white", mew=0.5,
                zorder=5, label=f"{y}" + (" (validation)" if y == 2019 else " (test)"))
        R.insert(0, "year", y)
        rows.append(R)
    R19 = pd.DataFrame(J[2019]["reliability_SMOLDER"])
    for _, r in R19.iterrows():                                  # upper edge of each bin, % of all pixel-days from the top
        t = r.top_to * 100
        top = t <= 0.011                                           # the highest bin: label right of the point
        ax.annotate("rest" if t >= 100 else f"{t:g}", (r.mean_score, r.observed_fraction), textcoords="offset points",
                    xytext=(5, 0) if top else (-4, 3), fontsize=FS, color=ACCENT, ha="left" if top else "right",
                    va="center" if top else "bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(2e-5, 1.0)
    ax.set_xticks([0.2, 0.3, 0.5, 0.7, 1.0]); ax.set_xticklabels(["0.2", "0.3", "0.5", "0.7", "1"])
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.set_xlabel("SMOLDER score (mean of the bin)", fontsize=FS_LAB, color=INK)
    ax.set_ylabel("Fraction of pixels that burned", fontsize=FS_LAB, color=INK)
    style_axes(ax); ax.tick_params(labelsize=FS, length=3); ax.minorticks_off()
    ax.text(0.03, 0.985, "dotted: score = probability", transform=ax.transAxes, fontsize=FS, color=INK, ha="left",
            va="top")
    ax.legend(loc="lower right", fontsize=FS, frameon=True, facecolor="white", edgecolor=MUTED, framealpha=0.95,
              borderpad=0.4, handlelength=1.6, labelspacing=0.3)
    save(fig, "fig_score_reliability")
    pd.concat(rows).to_csv(os.path.join(OUT, "fig_score_reliability.csv"), index=False, float_format="%.8g")


if __name__ == "__main__":
    pr_figure()
    reliability_figure()
    for y in J:
        for n, r in J[y]["rankings"].items():
            print(y, n, f"AUC-PR {r['auc_pr']:.4f} (national json {r['check']['auc_pr_in_national_json']:.4f}, "
                        f"difference {r['check']['difference']:+.4f})", "operating", {k: round(v, 4) for k, v in r["operating_sample"].items()})
    print("wrote fig_pr_curves and fig_score_reliability")
