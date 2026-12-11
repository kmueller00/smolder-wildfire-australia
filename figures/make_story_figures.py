"""Three simple figures for the argument of the paper, drawn from files in results/ only:

  fig_input_timescales        ROC-AUC of single inputs against the lag (2015 to 2019), with the
                              windows of the slow and the fast branch shaded (17.7 cm wide)
  fig_persistence_rule        what the persistence baseline does, on a small pixel grid (8.5 cm)
  fig_added_over_persistence  all fire of 2020 and the part each ranking catches, split by the
                              distance to recent fire (17.7 cm)

Writes supplement/<name>.png (300 dpi) and .pdf, and supplement/story_figures_numbers.json.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle
from scipy.ndimage import distance_transform_edt

from style_smolder import ACCENT, ACCENT2, INK, MUTED, new_figure, style_axes

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.environ.get("FIG_OUT", os.path.join(HERE, "supplement"))
FS, FS_LAB, FS_TITLE = 7, 7.5, 8
CM = 1 / 2.54
NUMBERS = {}


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)


def timescales():
    d = json.load(open(os.path.join(RES, "lag_analysis_causal.json")))
    lags = d["lags"]
    panels = [
        ("(a) Inputs of the slow branch (144 days)", 143, ACCENT,
         [("LAI", "leaf area\nindex", "#2E7D4F", "-"), ("SM", "soil\nmoisture", ACCENT, "-"),
          ("PPT", "precipitation", "#7A5BA6", "-")]),
        ("(b) Inputs of the fast branch (14 days)", 13, ACCENT2,
         [("NDVI", "NDVI", "#2E7D4F", (0, (4, 2))), ("TMAX", "max. air\ntemperature", "#A60E00", "-"),
          ("VPD", "vapour pres-\nsure deficit", ACCENT2, "-"), ("WIND", "wind\nspeed", "#505055", "-")]),
    ]
    fig = new_figure((17.7 * CM, 7.6 * CM))
    axes = [fig.add_axes([0.065, 0.14, 0.41, 0.76]), fig.add_axes([0.555, 0.14, 0.41, 0.76])]
    spread = []
    for ax, (title, window, tint, series) in zip(axes, panels):
        ax.axvspan(0, window, color=tint, alpha=0.13, lw=0, zorder=1)
        ax.axhline(0.5, color=INK, ls=":", lw=1.0, zorder=3)
        for key, label, col, ls in series:
            by = d["summary"][key]["roc_auc_by_lag"]
            y = [by[str(l)] for l in lags]
            ax.plot(lags, y, color=col, ls=ls, lw=1.4, zorder=4)
            ax.text(184, y[-1], label, color=col, fontsize=FS, va="center", ha="left", linespacing=1.0)
            NUMBERS.setdefault("lag_roc_auc", {})[key] = {str(l): by[str(l)] for l in lags}
            spread += [np.std([v["roc_auc"] for v in d["per_year"][key][str(l)].values()]) for l in lags]
        ax.set_xlim(0, 232); ax.set_ylim(0.25, 0.85)
        ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
        ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        ax.set_xlabel("Lag (days before the issue day)", fontsize=FS_LAB, color=INK)
        ax.set_title(title, fontsize=FS_TITLE, fontweight="bold", color=INK, loc="left", pad=4)
        style_axes(ax); ax.tick_params(labelsize=FS, length=3)
    axes[0].set_ylabel("ROC-AUC of the input alone", fontsize=FS_LAB, color=INK)
    axes[0].text(8, 0.835, "shaded: window of the branch", fontsize=FS, color=INK, va="top")
    axes[0].text(8, 0.27, "dotted: no separation (0.5)", fontsize=FS, color=INK, va="bottom")
    NUMBERS["lag_year_to_year_sd"] = {"min": float(min(spread)), "median": float(np.median(spread)),
                                      "max": float(max(spread))}
    save(fig, "fig_input_timescales")


def persistence_rule():
    nx, ny = 9, 7
    fire = np.zeros((ny, nx), bool)
    for r, c in ((3, 2), (3, 3), (2, 3)):
        fire[r, c] = True
    dist = distance_transform_edt(~fire)
    burned, flagged = "#505055", "#6FA8D6"
    fig = new_figure((8.5 * CM, 8.0 * CM))
    ax = fig.add_axes([0.02, 0.2, 0.96, 0.79])
    for r in range(ny):
        for c in range(nx):
            d = dist[r, c]
            if d == 0:
                col, txt = burned, "white"
            elif d <= 1.9993:                      # best-F2 threshold of 2019: d = 1 and 1.41 px
                col, txt = flagged, INK
            else:
                grey = int(round(np.interp(d, [2, 6.5], [212, 244])))
                col, txt = "#%02x%02x%02x" % (grey, grey, min(grey + 3, 255)), INK
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=col, edgecolor="white", lw=1.2))
            label = f"{d:.0f}" if abs(d - round(d)) < 1e-9 else f"{d:.1f}"
            ax.text(c + 0.5, r + 0.5, label, ha="center", va="center", fontsize=FS, color=txt)
    ax.set_xlim(0, nx); ax.set_ylim(ny, 0); ax.set_aspect("equal"); ax.axis("off")
    fig.legend(handles=[Patch(color=burned, label="fire on days D-2 to D (flagged)"),
                        Patch(color=flagged, label="their 8 neighbours (flagged)"),
                        Patch(color="#dedee1", label="not flagged, ranked by distance")],
               loc="lower center", ncol=1, frameon=False, fontsize=FS, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.4, labelspacing=0.35)
    save(fig, "fig_persistence_rule")


def added_over_persistence():
    d = json.load(open(os.path.join(RES, "experiments", "smolder", "causal_b_50ep_seed123", "test_2020",
                                    "fine_bands_area_2020.json")))
    fb = d["fine_bands"]
    share = np.array(fb["fire_share"], float)
    assert len(share) == 8, "expected the eight distance bands"
    groups = (slice(0, 3), slice(3, 5), slice(5, 8))      # up to 2 km, 2 to 5 km, more than 5 km
    rows = {"all fire": [float(share[g].sum()) for g in groups]}
    for name in ("persistence", "SMOLDER"):
        got = share * np.array(fb[name]["recall"], float)
        rows[name] = [float(got[g].sum()) for g in groups]
    area = {n: 100 * fb[n]["mean_share_flagged"] for n in ("persistence", "SMOLDER")}
    NUMBERS["bands"] = d["bands"]
    NUMBERS["catch_by_distance_2020_percent_of_all_fire"] = {
        n: {"up_to_2km": 100 * v[0], "2_to_5km": 100 * v[1], "more_than_5km": 100 * v[2], "total": 100 * sum(v)}
        for n, v in rows.items()}
    NUMBERS["mean_percent_of_land_flagged_2020"] = area

    cols = (ACCENT, ACCENT2, "#8C8C90")
    names = ("within 2 km of recent fire", "2 to 5 km", "more than 5 km")
    fig = new_figure((17.7 * CM, 5.4 * CM))
    ax = fig.add_axes([0.215, 0.33, 0.765, 0.65])
    labels = [("All fire of 2020", "all fire"),
              (f"Persistence catches\n(flags {area['persistence']:.3f} % of land a day)", "persistence"),
              (f"SMOLDER catches\n(flags {area['SMOLDER']:.3f} % of land a day)", "SMOLDER")]
    for y, (_, key) in enumerate(labels):
        left = 0.0
        for value, col in zip(rows[key], cols):
            v = 100 * value
            ax.barh(y, v, left=left, height=0.62, color=col, zorder=3)
            if v >= 4.5:
                ax.text(left + v / 2, y, f"{v:.1f}", ha="center", va="center", fontsize=FS, color="white",
                        zorder=4)
            left += v
        if key != "all fire":
            ax.barh(y, 100 - left, left=left, height=0.62, facecolor="none", edgecolor=MUTED, lw=0.8,
                    ls=(0, (3, 2)), zorder=3)
            ax.text(left + 1.2, y, f"{left:.1f} % caught", ha="left", va="center", fontsize=FS, color=INK,
                    fontweight="bold", zorder=4)
            ax.text(99, y, f"{100 - left:.1f} % missed", ha="right", va="center", fontsize=FS, color=INK, zorder=4)
    ax.set_yticks(range(3)); ax.set_yticklabels([t for t, _ in labels])
    ax.set_ylim(2.5, -0.5); ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of all fire of 2020 (%)", fontsize=FS_LAB, color=INK)
    style_axes(ax, grid_y=False); ax.tick_params(labelsize=FS, length=3)
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(cols, names)], loc="lower center", ncol=3,
               frameon=False, fontsize=FS, bbox_to_anchor=(0.6, 0.0), title="Distance of the fire from fire of days D-2 to D",
               title_fontsize=FS, columnspacing=1.8)
    save(fig, "fig_added_over_persistence")


if __name__ == "__main__":
    timescales()
    persistence_rule()
    added_over_persistence()
    json.dump(NUMBERS, open(os.path.join(OUT, "story_figures_numbers.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in NUMBERS.items() if k != "lag_roc_auc"}, indent=1))
