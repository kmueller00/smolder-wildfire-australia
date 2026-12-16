"""Figures of paper draft v28: one message per figure, drawn from stored result files only.

Based on make_v26_figures.py and make_story_figures.py (repository figures/ folder) and
style_smolder (Aptos, colours). No model is run and no value is estimated.

  fig_area_flagged            Fig. 5, 8.3 cm       fig_S_area_full        supplement, 14.2 cm
  fig_events                  Fig. 7, 14.2 cm
  fig_importance              Fig. 8, 8.3 cm       fig_S_importance_full  supplement, 14.2 cm
  fig_persistence_rule        Fig. 4, 6.0 cm
  fig_added_over_persistence  Fig. 6, 17.7 cm
  fig_input_timescales        Fig. 3, 17.7 cm
  fig_model_overview          Fig. 2, 17.7 cm
  fig_study_area              Fig. 1, 17.7 cm (only the example boxes changed, to match Fig. 7)

  FIG_OUT=figures/v28 python figures/make_v28_figures.py [names]       (run from the repository root)
  SMOLDER_FONT_DIR=<folder with Aptos*.ttf> draws with Aptos (not distributed, see style_smolder.py).
  All figures read only files of this repository (results/, figures/data/), except fig_study_area,
  which also needs PYTHONPATH=<repository>, SMOLDER_DATA=<archives> and FIRE_DAYS=<fire_days_2015_2020.npy>.
"""
import datetime
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Patch, Rectangle
from scipy.ndimage import distance_transform_edt

REPO = os.environ.get("SMOLDER_REPO", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "figures"))
import style_smolder  # noqa: E402,F401  (registers Aptos)
from style_smolder import ACCENT, ACCENT2, INK  # noqa: E402
from wind_overlay import draw_wind_quiver, load_wind_cache, wind_legend_handle  # noqa: E402

RES = os.path.join(REPO, "results")
RUN = os.path.join(RES, "experiments", "smolder", "causal_b_50ep_seed123", "test_2020")
UNET_RUN = os.path.join(RES, "experiments", "unet", "unet_inputs_paperloss_seed123", "test_2020")   # the U-Net: national analyses made with the same scripts
DATA = os.path.join(REPO, "figures", "data")
OUT = os.environ["FIG_OUT"]
CM = 1 / 2.54
WEB = os.environ.get("FIG_WEB") == "1"             # README variant: larger text, PNG only, map style of the web figures
DARK = WEB and os.environ.get("FIG_DARK") == "1"   # README variant for dark pages (files get the suffix _dark)
MODEL = "ConvLSTM" if WEB else "SMOLDER"           # the README calls the network by its architecture
SC = 1.25 if WEB else 1.0
FS, FS_T = 7 * SC, 8 * SC
GREY = "#5F5F64"                                   # persistence
BLUE_LIGHT, GRID, TRACK = "#9CC3E0", "#DDDDE0", "#E8E8EB"
BG, FG = "white", "black"                          # page background and the colour of lines drawn black on white
if DARK:                                           # colours of the GitHub dark theme, same meaning as the light ones
    BG, FG, INK = "#0D1117", "#E6EDF3", "#E6EDF3"
    ACCENT, ACCENT2, GREY = "#4C9BE0", "#F08A24", "#A3A9B1"
    GRID, TRACK = "#2B323B", "#1C2128"
    plt.rcParams.update({"xtick.color": INK, "ytick.color": INK, "axes.edgecolor": FG, "axes.facecolor": BG,
                         "figure.facecolor": BG, "savefig.facecolor": BG})
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "legend.fontsize": FS, "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "legend.fancybox": False, "text.color": INK, "axes.labelcolor": INK})
ACCENT3 = "#4CAF7A" if DARK else "#2E7D4F"                    # the U-Net (a third colour next to the ConvLSTM blue and the XGBoost orange)
OCEAN, LAND = "#FFFFFF", "#ECECEE"
RECENT, HIT, MISS, FALSE = "#505055", "#33BD80", "#A60E00", "#E8710A"
if DARK:
    LAND, RECENT = "#2E343C", "#6E7681"


def style(ax, grid=True):
    """White panel, horizontal light grey grid only, black left and bottom axis."""
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(FG)
        ax.spines[side].set_linewidth(0.6)
    ax.minorticks_off()
    ax.tick_params(colors=INK, labelsize=FS, length=2.5, width=0.6, pad=2)
    ax.grid(False)
    if grid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in (("png",) if WEB else ("pdf", "png")):
        fig.savefig(os.path.join(OUT, f"{name}{'_dark' if DARK else ''}.{ext}"), dpi=300 if WEB else 600, facecolor=BG)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"wrote {name} ({w / CM:.1f} x {h / CM:.1f} cm)", flush=True)


def load(*path):
    return json.load(open(os.path.join(*path)))


# ---------------------------------------------------------------- Fig. 5
def area_flagged():
    fb = load(RUN, "fine_bands_area_2020.json")
    fig = plt.figure(figsize=(8.3 * CM, 6.4 * CM), facecolor=BG)
    ax = fig.add_axes([0.135 if WEB else 0.115, 0.145, 0.835 if WEB else 0.855, 0.825])
    point = {}
    for name, col in (("persistence", GREY), ("SMOLDER", ACCENT)):
        c = fb["curves"][name]["one threshold"]
        ax.plot(100 * np.array(c["mean_share"]), 100 * np.array(c["recall"]), color=col, lw=1.4, zorder=3)
        m = fb["fine_bands"][name]
        point[name] = (100 * m["mean_share_flagged"], 100 * m["recall_all"])
        ax.plot(*point[name], "o", ms=4.5, mfc=col, mec=BG, mew=0.7, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 30)
    ax.set_ylim(0, 100)
    ax.set_xticks([0.01, 0.1, 1, 10, 30])
    ax.set_xticklabels(["0.01", "0.1", "1", "10", "30"])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Mean daily share of land flagged (%)", labelpad=1.5)
    ax.set_ylabel("Fire caught (%)", labelpad=1.5)
    style(ax)
    for name, col, xy, label in (("SMOLDER", ACCENT, (0.0125, 55), "SMOLDER"),
                                 ("persistence", INK, (0.33, 12), "persistence")):
        area, caught = point[name]
        ax.annotate(f"{label}: {caught:.1f} %\non {area:.3f} %", xy=(area, caught), xytext=xy, fontsize=FS, color=col,
                    ha="left", va="center", linespacing=1.15, zorder=6,
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.6, shrinkA=1.5, shrinkB=3))
    save(fig, "fig_area_flagged")


LS = {"persistence": "-", "ConvLSTM": "-", "XGBoost": (0, (4, 1.6)), "U-Net": (0, (1, 1.2))}     # dash pattern of each ranking, so that all can be told apart
MK = {"ConvLSTM": "^", "XGBoost": "v", "U-Net": "<"}                                         # line markers where dashes carry another meaning


def _zoom_insets(ax, curves, series):
    """The curves coincide below 1 % of the land flagged, so two zooms: (left) the curves between 1 and 10 % of the land
    flagged, (right) the dots of the thresholds chosen on 2019. Each ranking keeps its own dash pattern."""
    ins = ax.inset_axes([0.075, 0.545, 0.43, 0.41])
    for col, lw, x, y, ls in curves:
        ins.plot(x, y, color=col, lw=min(lw, 1.5) + (0.3 if ls != "-" else 0.0), ls=ls)
    ins.set_xscale("log")
    ins.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ins.set_xlim(1, 10)
    ins.set_ylim(58, 93)
    ins.set_xticks([1, 3, 10])
    ins.set_xticklabels(["1", "3", "10"])
    ins.set_yticks([60, 75, 90])
    ins2 = ax.inset_axes([0.60, 0.075, 0.36, 0.36])
    for name, col, area, caught in series:
        if name == "persistence":
            continue
        mk = {"U-Net": "D", "XGBoost": "o"}.get(name, "o")
        ins2.plot(area, caught, linestyle="none", marker=mk, ms=6.2 if name != MODEL else 4.6, mfc=col if name == MODEL else "none",
                  mec=col, mew=1.3)
    ins2.set_xlim(0.0655, 0.0725)
    ins2.set_ylim(29.5, 30.9)
    ins2.set_xticks([0.067, 0.070])
    ins2.set_xticklabels(["0.067", "0.070"])
    ins2.set_yticks([30, 30.5])
    for a in (ins, ins2):
        a.tick_params(labelsize=FS * 0.78, length=2, pad=1.5)
        for sp in a.spines.values():
            sp.set_linewidth(0.6)
        a.set_facecolor(BG)
        a.grid(True, color=GRID, linewidth=0.4)
    ax.add_patch(Rectangle((1, 58), 9, 35, fill=False, ec=GREY, lw=0.5, ls=(0, (2, 2)), zorder=2))
    ins.set_title("zoom: 1 to 10 %", fontsize=FS * 0.8, pad=1.5, loc="left")
    ins2.set_title("zoom: the dots", fontsize=FS * 0.8, pad=1.5, loc="left")


def area_flagged_web():
    """README variant of Fig. 5 with the four rankings. ConvLSTM, U-Net and persistence are the stored national values;
    XGBoost comes from the weighted evaluation sample (results/v28/make_model_curves.py, which checks the method against
    the stored values)."""
    fb = load(RUN, "fine_bands_area_2020.json")
    mc = load(RISK, "model_curves_2020.json")
    fu = load(UNET_RUN, "fine_bands_area_2020.json")
    fig = plt.figure(figsize=(8.3 * CM, 9.7 * CM), facecolor=BG)
    ax = fig.add_axes([0.135, 0.385, 0.835, 0.595])
    series, curves = [], []
    for key, name, col, lw in (("persistence", "persistence", GREY, 1.4), (None, MODEL, ACCENT, 2.6)):
        if key is None:
            c = fb["curves"]["SMOLDER"]["one threshold"]
            m = fb["fine_bands"]["SMOLDER"]
        else:
            c = fb["curves"][key]["one threshold"]
            m = fb["fine_bands"][key]
        ax.plot(100 * np.array(c["mean_share"]), 100 * np.array(c["recall"]), color=col, lw=lw, zorder=3)
        curves.append((col, lw, 100 * np.array(c["mean_share"]), 100 * np.array(c["recall"]), "-"))
        series.append((name, col, 100 * m["mean_share_flagged"], 100 * m["recall_all"]))
    xm = mc["models"]["XGBoost"]
    ax.plot(100 * np.array(xm["curve_2020"]["share"]), 100 * np.array(xm["curve_2020"]["recall"]), color=ACCENT2,
            lw=1.1, ls=LS["XGBoost"], zorder=4)
    curves.append((ACCENT2, 1.1, 100 * np.array(xm["curve_2020"]["share"]), 100 * np.array(xm["curve_2020"]["recall"]), LS["XGBoost"]))
    series.append(("XGBoost", ACCENT2, 100 * xm["operating_2020"]["share_flagged"], 100 * xm["operating_2020"]["recall_all"]))
    cu = fu["curves"]["SMOLDER"]["one threshold"]                       # the U-Net: stored national scores, same analysis script
    ax.plot(100 * np.array(cu["mean_share"]), 100 * np.array(cu["recall"]), color=ACCENT3, lw=1.1, ls=LS["U-Net"], zorder=4)
    curves.append((ACCENT3, 1.1, 100 * np.array(cu["mean_share"]), 100 * np.array(cu["recall"]), LS["U-Net"]))
    series.append(("U-Net", ACCENT3, 100 * fu["fine_bands"]["SMOLDER"]["mean_share_flagged"], 100 * fu["fine_bands"]["SMOLDER"]["recall_all"]))
    handles = []
    for name, col, area, caught in series:
        ring = name == "XGBoost"                                       # rings and diamonds around the ConvLSTM dot, the three coincide
        dia = name == "U-Net"
        kw = dict(marker="D" if dia else "o", ms=6.0 if dia else (7.5 if ring else 4.5), mfc="none" if (ring or dia) else col,
                  mec=col if (ring or dia) else BG, mew=1.3 if (ring or dia) else 0.7)
        ax.plot(area, caught, linestyle="none", zorder=6, **kw)
        handles.append(Line2D([], [], color=col, lw=1.4, ls=LS.get(name if name != MODEL else "ConvLSTM", "-"),
                              label=f"{name}: {caught:.1f} % caught on {area:.3f} % of land", **kw))
    _zoom_insets(ax, curves, series)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 30)
    ax.set_ylim(0, 100)
    ax.set_xticks([0.01, 0.1, 1, 10, 30])
    ax.set_xticklabels(["0.01", "0.1", "1", "10", "30"])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Mean daily share of land flagged (%)", labelpad=1.5)
    ax.set_ylabel("Fire caught (%)", labelpad=1.5)
    style(ax)
    fig.legend(handles=handles[::-1], loc="lower left", bbox_to_anchor=(0.03, 0.0), frameon=False, fontsize=FS,
               handlelength=1.8, labelspacing=0.45, borderaxespad=0.1, title="Dots: thresholds chosen on 2019",
               title_fontsize=FS, alignment="left")
    save(fig, "fig_area_flagged")


def area_full():
    OP = load(RUN, "operating_point_2020.json")
    AB = load(RUN, "adaptive_budget_2020.json")
    AR = load(RUN, "fine_bands_area_2020.json")["area_for_recall"]
    series = [("SMOLDER, same area every day", ACCENT, "-", ("fixed", "causal_B")),
              ("Persistence, same area every day", GREY, "-", ("fixed", "persistence")),
              ("SMOLDER, one threshold for all days", ACCENT, (0, (5, 3)), ("adaptive", "SMOLDER")),
              ("Persistence, one threshold for all days", GREY, (0, (5, 3)), ("adaptive", "persistence"))]
    fig = plt.figure(figsize=(14.2 * CM, 7.8 * CM), facecolor=BG)
    axes = [fig.add_axes([0.085, 0.335, 0.385, 0.60]), fig.add_axes([0.595, 0.335, 0.385, 0.60])]
    for lab, col, ls, (rule, name) in series:
        if rule == "fixed":
            r = OP["rankings"][name]
            k, rec, fpt = np.array(r["k"]), np.array(r["recall"]), np.array(r["fp_per_tp"])
        else:
            c = AB["adaptive_curve"][name]
            k, rec, fpt = np.array(c["mean_share"]), np.array(c["recall"]), np.array(c["fp_per_tp"])
        axes[0].plot(100 * k, 100 * rec, color=col, ls=ls, lw=1.2, label=lab)
        axes[1].plot(100 * k, fpt, color=col, ls=ls, lw=1.2)
    for name, col in (("SMOLDER", ACCENT), ("persistence", GREY)):
        for tgt in ("50 %", "75 %"):
            axes[0].plot(100 * AR[name]["one threshold"][tgt], float(tgt[:2]), "D", ms=3.2, color=col, zorder=6)
        b = AB["adaptive_best"][name]["f2"]
        axes[0].plot(100 * b["mean_share"], 100 * b["recall"], "o", ms=3.6, mfc=BG, mec=col, mew=1.0, zorder=5)
        axes[1].plot(100 * b["mean_share"], b["fp_per_tp"], "o", ms=3.6, mfc=BG, mec=col, mew=1.0, zorder=5)
    for tgt in (50, 75):
        axes[0].axhline(tgt, color=GREY, lw=0.5, ls=":", zorder=1)
    handles = axes[0].get_legend_handles_labels()[0]
    handles += [Line2D([], [], marker="o", ms=3.6, mfc=BG, mec=INK, mew=1.0, ls="none",
                       label="threshold chosen on 2019 (best F2)"),
                Line2D([], [], marker="D", ms=3.2, color=INK, ls="none",
                       label="area that catches 50 % and 75 % (one threshold)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.4, handlelength=1.8, labelspacing=0.3)
    for ax, ylab, t in zip(axes, ("Fire caught (%)", "False alarms per fire pixel caught"), "ab"):
        ax.set_xscale("log")
        ax.set_xlim(0.02, 20)
        ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10])
        ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "3", "10"])
        ax.set_xlabel("Mean daily area flagged (% of land)")
        ax.set_ylabel(ylab, labelpad=2)
        if t == "a":
            ax.set_ylim(0, 100)
        else:
            ax.set_yscale("log")
            ax.set_ylim(1, 300)
            ax.set_yticks([1, 3, 10, 30, 100, 300])
            ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
        style(ax)
        ax.text(-0.17, 1.03, f"({t})", transform=ax.transAxes, fontsize=FS_T, fontweight="bold", va="bottom")
    save(fig, "fig_S_area_full")


# ---------------------------------------------------------------- Fig. 7
EVENTS = [("well0", "northern Queensland"), ("poorly2", "south-western Western Australia")]


RISK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "v28")
RAMP = ["#FDE9A9", "#FDBE4B", "#F57B27", "#C9201F", "#5C0A2E"]          # classes 1 (lowest) to 5 (highest)
WORDS = ["highest: top 0.05 % of land", "very high: 0.05 to 0.1 %", "high: 0.1 to 0.3 %", "raised: 0.3 to 1 %",
         "slightly raised: 1 to 3 %", "low: the other 97 %"]


def events():
    """Risk classes of the three rankings on two events (data: gains/maps_2019/make_risk_data_2020.py)."""
    z = np.load(os.path.join(RISK, "event_risk_2020.npz"))
    w = load_wind_cache()
    W, gap = 17.7, 0.16                                                  # cm
    pw = (W - 0.2 - 3 * gap) / 4
    top, head, foot, leg = 0.44, 0.44, 0.74, 1.24
    H = top + 2 * (head + pw + foot) + leg
    fig = plt.figure(figsize=(W * CM, H * CM), facecolor=BG)
    left = lambda j: 0.1 + j * (pw + gap)
    for j, title in enumerate(("What happened", "Persistence", MODEL, "XGBoost")):
        fig.text((left(j) + pw / 2) / W, 1 - 0.05 / H, title, fontsize=FS_T, fontweight="bold", ha="center", va="top")
    for i, (key, region) in enumerate(EVENTS):
        land, recent, y = z[key + "_land"], z[key + "_recent"], z[key + "_y"]
        y0 = top + i * (head + pw + foot)
        d = datetime.date.fromisoformat(str(z[key + "_date"]))
        fig.text(0.1 / W, 1 - (y0 + 0.07) / H, f"({i + 1}) {d.day} {d.strftime('%b')} {d.year}, {region}", fontsize=FS,
                 fontweight="bold", ha="left", va="top")
        for j, name in enumerate((None, "persistence", "SMOLDER", "XGBoost")):
            ax = fig.add_axes([left(j) / W, 1 - (y0 + head + pw) / H, pw / W, pw / H])
            if name is None:
                img = np.where(land, 1, 0)
                img = np.where(recent, 2, img)
                img = np.where(y, 3, img)
                ax.imshow(img, cmap=ListedColormap([OCEAN, LAND, "#8C8C90", "#101014"]), vmin=-0.5, vmax=3.5,
                          interpolation="none")
                note = f"{int(y.sum()):,}".replace(",", " ") + " fire pixels\nin the next 3 days"
                ax.plot([10, 60], [180, 180], color=INK, lw=1.2, solid_capstyle="butt", zorder=9)
                ax.text(35, 176, "50 km", ha="center", va="bottom", fontsize=FS, zorder=9,
                        bbox=dict(facecolor=BG, edgecolor="none", alpha=0.88, pad=0.6))
            else:
                k = z[f"{key}_{name}"]
                ax.imshow(np.where(land, k + 1, 0), cmap=ListedColormap([OCEAN, LAND] + RAMP), vmin=-0.5, vmax=6.5,
                          interpolation="none")
                ax.contour(y.astype(float), levels=[0.5], colors="#101014", linewidths=0.3)
                red, any_ = (100 * float((k[y] >= c).mean()) for c in (4, 1))
                note = "".join(("%.1f" if v < 10 else "%.0f") % v + tail
                               for v, tail in ((red, " % of the fire in red\n"), (any_, " % in any colour")))
            if w is not None and f"ev_{key}_u" in w:
                draw_wind_quiver(ax, land, w[f"ev_{key}_u"], w[f"ev_{key}_v"], w["ev_coords"],
                                 scale=48.0, width=0.0046, zorder=6)
            ax.text(0.5, -0.025, note, transform=ax.transAxes, fontsize=FS, ha="center", va="top", linespacing=1.15)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#9A9AA0")
                sp.set_linewidth(0.5)
    handles = [Patch(facecolor=c, label=l) for c, l in zip(RAMP[::-1] + [LAND], WORDS)]
    handles += [Patch(facecolor="#101014", label="fire of the next 3 days"),
                Patch(facecolor="#8C8C90", label="fire of the 3 days before"),
                wind_legend_handle("10 m wind")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=FS, handlelength=1.2,
               handletextpad=0.5, columnspacing=1.4, labelspacing=0.35, borderaxespad=0.1, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_events")


# ---------------------------------------------------------------- event figure, README variant
OCEAN_BLUE, PAST_FIRE, STRIPE = "#CFE0EC", "#4D4D52", "#74747A"
RAMP_WEB = ["#FFEC8A", "#FFC21F", "#FF7F00", "#EE1B2C", "#A3004F"]        # classes 1 (lowest) to 5 (highest)
if DARK:                                                                 # brighter with every class on a dark page
    OCEAN_BLUE, PAST_FIRE, STRIPE = "#1B2F45", "#D2D7DE", "#A5ADB8"
    RAMP_WEB = ["#8A7A2B", "#C79A1F", "#F08A24", "#FF4B3E", "#FF2D95"]


def _stripes(shape, mask):
    """Diagonal stripes (2 of 5 pixels) inside a mask: fire of the next three days, the class colour stays visible."""
    ii, jj = np.indices(shape)
    return mask & (((ii + jj) % 5) < 2)


def _degree_ticks(ax, lon_l, lat_t, lat_labels):
    """Ticks in degrees for a 192 px window of 0.01 degree pixels; pixel i has its centre at i."""
    def pick(a, b):
        lo, hi = min(a, b), max(a, b)
        for step in (1.0, 0.5, 0.25):
            v = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
            if len(v) >= 2:
                return v
        return v
    vx = pick(lon_l, lon_l + 192 * PXLON)
    vy = pick(lat_t, lat_t - 192 * PXLAT)
    ax.set_xticks((vx - lon_l) / PXLON - 0.5)
    ax.set_xticklabels([f"{v:g}\u00b0 E" for v in vx])
    ax.set_yticks((lat_t - vy) / PXLAT - 0.5)
    ax.set_yticklabels([f"{abs(v):g}\u00b0 S" for v in vy] if lat_labels else [])
    ax.tick_params(length=2.2, width=0.5, labelsize=FS, pad=1.5, colors=INK)


def events_web():
    """Event figure for the README: ocean blue, black coastline, degree ticks, past fire dark grey, fire of the
    next three days as a grey shading on top of the risk classes, and 10 m wind arrows overlaid."""
    z = np.load(os.path.join(RISK, "event_risk_2020.npz"))
    meta = np.load(os.path.join(DATA, "event_maps_2020_final.npz"))
    w = load_wind_cache()
    W, gap, lm = 17.7, 0.2, 1.25                                         # cm, gap between panels, left margin
    pw = (W - lm - 0.1 - 4 * gap) / 5
    top, heads, tick, foot, leg = 0.2, (1.1, 0.6), 0.5, 1.05, 1.90
    H = top + sum(heads) + 2 * (pw + tick + foot) + leg
    fig = plt.figure(figsize=(W * CM, H * CM), facecolor=BG)
    left = lambda j: lm + j * (pw + gap)
    w_col = "#E6EDF3" if DARK else "#151922"
    w_cas = "#0D1117" if DARK else "white"
    w_alp = 0.72 if DARK else 0.68
    for i, (key, region) in enumerate(EVENTS):
        land, recent, y = z[key + "_land"], z[key + "_recent"], z[key + "_y"]
        _, wy0, wx0, _ = meta[key + "_meta"]
        lon_l, lat_t = LON0 + wx0 * PXLON, LAT0 - wy0 * PXLAT
        head = heads[i]
        y0 = top + (heads[0] + pw + tick + foot if i else 0)
        d = datetime.date.fromisoformat(str(z[key + "_date"]))
        fig.text(0.05 / W, 1 - (y0 + 0.02) / H, f"{d.day} {d.strftime('%B')} {d.year}, {region}", fontsize=FS_T,
                 fontweight="bold", ha="left", va="top")
        if i == 0:
            for j, title in enumerate(("What happened", "Persistence", MODEL, "XGBoost", "U-Net")):
                fig.text((left(j) + pw / 2) / W, 1 - (y0 + 0.62) / H, title, fontsize=FS_T, ha="center", va="top",
                         fontweight="bold", color=INK)
        for j, name in enumerate((None, "persistence", "SMOLDER", "XGBoost", "U-Net")):
            ax = fig.add_axes([left(j) / W, 1 - (y0 + head + pw) / H, pw / W, pw / H])
            if name is None:
                img = np.where(land, 1, 0)
                img = np.where(_stripes(land.shape, y & land), 2, img)
                img = np.where(recent, 3, img)
                ax.imshow(img, cmap=ListedColormap([OCEAN_BLUE, LAND, STRIPE, PAST_FIRE]), vmin=-0.5, vmax=3.5,
                          interpolation="none")
                note = f"{int(y.sum()):,} fire pixels\nin the next 3 days"
                ax.plot([10, 60], [182, 182], color=FG, lw=1.4, solid_capstyle="butt", zorder=9)
                ax.text(35, 178, "50 km", ha="center", va="bottom", fontsize=FS, color=INK, zorder=9,
                        bbox=dict(facecolor=LAND, edgecolor="none", alpha=0.92, pad=0.6))
            else:
                k = z[f"{key}_{name}"]
                ax.imshow(np.where(land, k + 1, 0), cmap=ListedColormap([OCEAN_BLUE, LAND] + RAMP_WEB), vmin=-0.5,
                          vmax=6.5, interpolation="none")
                over = np.zeros(land.shape + (4,))
                over[_stripes(land.shape, y & land)] = (*matplotlib.colors.to_rgb(STRIPE), 1.0)
                over[recent & land] = (*matplotlib.colors.to_rgb(PAST_FIRE), 1.0)
                ax.imshow(over, interpolation="none")
                red, any_ = (100 * float((k[y] >= c).mean()) for c in (4, 1))
                note = "".join(("%.1f" if v < 10 else "%.0f") % v + tail
                               for v, tail in ((red, " % of the fire in red\n"), (any_, " % in any colour")))
            if w is not None and f"ev_{key}_u" in w:
                draw_wind_quiver(ax, land, w[f"ev_{key}_u"], w[f"ev_{key}_v"], w["ev_coords"],
                                 scale=48.0, width=0.0048, alpha=w_alp, zorder=6, color=w_col, casing=w_cas)
            if (~land).any():
                ax.contour(land.astype(float), levels=[0.5], colors=FG, linewidths=0.7)
            _degree_ticks(ax, lon_l, lat_t, j == 0)
            ax.text(0.5, -(tick + 0.1) / pw, note, transform=ax.transAxes, fontsize=FS, ha="center", va="top",
                    linespacing=1.15)
            for sp in ax.spines.values():
                sp.set_color("#9A9AA0")
                sp.set_linewidth(0.5)
    plt.rcParams["hatch.linewidth"] = 1.1
    handles = [Patch(facecolor=c, label=l) for c, l in zip(RAMP_WEB[::-1] + [LAND], WORDS)]
    handles += [Patch(facecolor=PAST_FIRE, label="fire of the 3 days before"),
                Patch(facecolor=LAND, edgecolor=STRIPE, hatch="////", linewidth=0, label="fire of the next 3 days"),
                Patch(facecolor=OCEAN_BLUE, label="ocean"),
                wind_legend_handle("10 m wind", color=w_col)]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=FS, handlelength=1.2,
               handletextpad=0.5, columnspacing=1.4, labelspacing=0.35, borderaxespad=0.1, bbox_to_anchor=(0.5, 0.005))
    save(fig, "fig_events")


# ---------------------------------------------------------------- Fig. 8
SHORT = {"NDVI (fast branch)": "NDVI", "leaf area index (500 m)": "leaf area index"}
FIRE_BARS = ("fire history", "fire radiative power")


def pct(v):
    """Change of AUC-PR as printed at the end of a bar; v is the relative fall."""
    sign = "−" if v > 0 else "+"
    a = abs(100 * v)
    return f"{sign}{a:.1f} %" if a < 1 else f"{sign}{a:.0f} %"


def importance():
    E = load(RUN, "explain_2020_adaptive_f2.json")
    S = load(RUN, "slow_joint", "explain_2020_slowjoint.json")
    assert E["base_auc_pr"] == S["base_auc_pr"] and E["selection"] == S["selection"]
    G = E["groups"]
    names = sorted(G, key=lambda n: G[n]["retention"])[:8]

    def sd(src, n):
        return max(np.std([1 - v for v in src["folds"][f]["groups"][n]["retention"]]) for f in ("time", "space"))

    rows = [(SHORT.get(n, n), 1 - G[n]["retention"], sd(E, n), G[n]["ap_drop"],
             ACCENT2 if n in FIRE_BARS else ACCENT) for n in names]
    n = "slow inputs together"
    rows.append(("three slow inputs\ntogether" if WEB else "three slow inputs together", 1 - S["groups"][n]["retention"], sd(S, n), S["groups"][n]["ap_drop"],
                 BLUE_LIGHT))
    y = np.r_[np.arange(len(names))[::-1] + 1.6, 0.0]                  # gap before the joint bar
    fig = plt.figure(figsize=(8.3 * CM, (7.2 if WEB else 6.6) * CM), facecolor=BG)
    ax = fig.add_axes([0.40, 0.17, 0.47, 0.735] if WEB else [0.40, 0.185, 0.47, 0.80])
    if WEB:
        fig.text(0.012, 0.985, f"{MODEL}, test year 2020", fontsize=FS_T, fontweight="bold", ha="left", va="top")
    for yy, (_, disp, err, drop, col) in zip(y, rows):
        ax.barh(yy, 100 * disp, height=0.68, color=col, zorder=3)
        ax.errorbar(100 * disp, yy, xerr=100 * err, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6,
                    capthick=0.6, zorder=4)
        ax.text(100 * (disp + err) + 1.8, yy, pct(drop), fontsize=FS, ha="left", va="center", clip_on=False)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(-0.55, y[0] + 0.55)
    ax.set_xlabel("Flagged pixels no longer flagged (%)\nNumber at the bar: change in AUC-PR", labelpad=1.5,
                  linespacing=1.3)
    style(ax, grid=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_importance")


def importance_web():
    """README variant of Fig. 8: permutation importance of the ConvLSTM (stored), of XGBoost
    (results/v28/make_xgboost_importance.py, same measures on the weighted 2020 sample) and of the U-Net (the script of the
    ConvLSTM, with groups for the additional inputs of the U-Net)."""
    E = load(RUN, "explain_2020_adaptive_f2.json")
    S = load(RUN, "slow_joint", "explain_2020_slowjoint.json")
    X = load(RISK, "xgboost_importance_2020.json")
    EU = load(UNET_RUN, "explain_2020_adaptive_f2.json")
    SU = load(UNET_RUN, "slow_joint", "explain_2020_slowjoint.json")
    G, GX, GU = E["groups"], X["groups"], EU["groups"]

    def sd(src, n):
        return max(np.std([1 - v for v in src["folds"][f]["groups"][n]["retention"]]) for f in ("time", "space"))

    def table(E_, S_, G_):
        t = {n: (1 - G_[n]["retention"], sd(E_, n), G_[n]["ap_drop"]) for n in G_}
        t["slow inputs together"] = (1 - S_["groups"]["slow inputs together"]["retention"], sd(S_, "slow inputs together"),
                                     S_["groups"]["slow inputs together"]["ap_drop"])
        return t

    conv, unet = table(E, S, G), table(EU, SU, GU)
    tree = {n: (1 - GX[n]["retention"], sd(X, n), GX[n]["ap_drop"]) for n in GX}
    skip = ("slow inputs together", "day of year")
    top = sorted(G, key=lambda n: G[n]["retention"])[:8]
    for grp in (GX, GU):
        top += [n for n in sorted(grp, key=lambda n: grp[n]["retention"])[:8] if n not in top and n not in skip]
    names = top + ["day of year", "slow inputs together"]
    label = {"slow inputs together": "three slow inputs\ntogether"}
    extra = ("lightning", "population", "road distance", "fire danger index", "live fuel moisture")   # inputs of the U-Net only
    n = len(names)
    y = np.r_[np.arange(n - 2)[::-1] + 3.2, 1.6, 0.0]                  # a gap before the two special rows
    fig = plt.figure(figsize=(17.7 * CM, (3.2 + 0.62 * n) * CM), facecolor=BG)
    axes = [fig.add_axes([0.205 + 0.28 * k, 0.115, 0.205, 0.815]) for k in range(3)]
    for ax, data, col, title in ((axes[0], conv, ACCENT, MODEL), (axes[1], tree, ACCENT2, "XGBoost"), (axes[2], unet, ACCENT3, "U-Net")):
        for yy, nm in zip(y, names):
            if nm not in data:
                ax.text(1.5, yy, "not an input" if nm in extra else "not tested", fontsize=FS * 0.9, color=GREY, va="center", ha="left")
                continue
            disp, err, drop = data[nm]
            kw = dict(color=col, alpha=0.55) if nm == "slow inputs together" else dict(color=col)
            if nm == "day of year":
                kw = dict(facecolor="none", edgecolor=col, hatch="////", linewidth=0.8)
            ax.barh(yy, 100 * disp, height=0.68, zorder=3, **kw)
            ax.errorbar(100 * disp, yy, xerr=100 * err, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=4)
            ax.text(100 * (disp + err) + 1.8, yy, pct(drop), fontsize=FS, ha="left", va="center", clip_on=False)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 50, 100])
        ax.set_ylim(-0.55, y[0] + 0.55)
        ax.set_yticks(y)
        ax.set_yticklabels([label.get(nm, SHORT.get(nm, nm)) for nm in names] if ax is axes[0] else [])
        ax.set_title(title, fontsize=FS_T, fontweight="bold", color=INK, loc="left", pad=4)
        style(ax, grid=False)
        ax.tick_params(axis="y", length=0)
    fig.text(0.585, 0.008, "Flagged pixels no longer flagged (%), number at the bar: change in AUC-PR", fontsize=FS, ha="center", va="bottom")
    save(fig, "fig_importance")


def importance_full():
    E = load(RUN, "explain_2020_adaptive_f2.json")
    G = E["groups"]
    names = sorted(G, key=lambda n: G[n]["retention"])
    disp = np.array([1 - G[n]["retention"] for n in names])
    drop = np.array([G[n]["ap_drop"] for n in names])
    err = np.array([max(np.std([1 - v for v in E["folds"][f]["groups"][n]["retention"]]) for f in ("time", "space"))
                    for n in names])
    fig = plt.figure(figsize=(14.2 * CM, 9.2 * CM), facecolor=BG)
    y = np.arange(len(names))[::-1]
    bottom, height = 0.175, 0.775
    a1 = fig.add_axes([0.235, bottom, 0.14, height])
    a2 = fig.add_axes([0.40, bottom, 0.105, height], sharey=a1)
    cols = [ACCENT2 if n in FIRE_BARS else ACCENT for n in names]
    a1.barh(y, disp, height=0.62, color=cols, zorder=3)
    a1.errorbar(disp, y, xerr=err, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
    a1.set_xscale("log")
    a1.set_xlim(0.008, 1.3)
    a1.set_xticks([0.01, 0.1, 1])
    a1.set_xticklabels(["1", "10", "100"])
    a1.set_yticks(y)
    a1.set_yticklabels([SHORT.get(n, n) for n in names])
    a1.set_xlabel("Flagged pixels\nno longer\nflagged (%)")
    a2.barh(y, 100 * drop, height=0.62, color=[ACCENT2 if n in FIRE_BARS else BLUE_LIGHT for n in names], zorder=3)
    a2.set_xlim(-2, 100 * drop.max() * 1.15)
    a2.set_xticks([0, 50])
    a2.set_xlabel("Relative\nfall of\nAUC-PR (%)")
    a2.axvline(0, color=INK, lw=0.5)
    for ax in (a1, a2):
        style(ax, grid=False)
    a2.tick_params(labelleft=False, left=False)
    a2.spines["left"].set_visible(False)
    a1.set_ylim(-0.5, len(names) - 0.5)
    cmap = LinearSegmentedColormap.from_list("imp", ["#F0F0F2", "#FFE9A8", "#FFAB3D", "#E8452C", "#8B0000"])
    cats = {"by_landcover": ["grassland", "shrubland", "open forest", "closed forest", "cropland"],
            "by_climate": ["tropical", "arid", "temperate"]}
    for key, x0, wd, tag in (("by_landcover", 0.525, 0.285, "b"), ("by_climate", 0.825, 0.17, "c")):
        ax = fig.add_axes([x0, bottom, wd, height], sharey=a1)
        M = np.array([[1 - G[n][key].get(c, np.nan) for c in cats[key]] for n in names])
        ax.imshow(np.log10(np.clip(M, 0.005, 1)), cmap=cmap, vmin=np.log10(0.005), vmax=0, aspect="auto",
                  extent=(-0.5, M.shape[1] - 0.5, -0.5, M.shape[0] - 0.5), interpolation="none")
        for i, yy in enumerate(y):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    ax.text(j, yy, f"{100 * M[i, j]:.0f}" if M[i, j] >= 0.1 else f"{100 * M[i, j]:.1f}",
                            ha="center", va="center", fontsize=FS, color="white" if M[i, j] > 0.3 else INK)
        ax.set_xticks(range(M.shape[1]))
        ax.set_xticklabels(cats[key], rotation=45, ha="right", rotation_mode="anchor")
        ax.tick_params(length=0, labelleft=False, pad=1)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(0.0, 1.012, f"({tag})", transform=ax.transAxes, fontsize=FS_T, fontweight="bold")
    fig.text(0.012, 0.962, "(a)", fontsize=FS_T, fontweight="bold")
    save(fig, "fig_S_importance_full")


# ---------------------------------------------------------------- Fig. 4
def persistence_rule():
    n = 7
    fire = np.zeros((n, n), bool)
    for r, c in ((3, 2), (3, 3), (2, 2)):
        fire[r, c] = True
    dist = distance_transform_edt(~fire)
    W, side = 6.0, 5.6                                                  # cm
    leg, over = (1.05 if WEB else 0.55), 0.75
    H = leg + side + over
    fig = plt.figure(figsize=(W * CM, H * CM), facecolor=BG)
    ax = fig.add_axes([(W - side) / 2 / W, leg / H, side / W, side / H])
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.axis("off")
    for r in range(n):
        for c in range(n):
            d = dist[r, c]
            col = RECENT if d == 0 else (BLUE_LIGHT if d < 1.5 else BG)       # 8 neighbours: d = 1, 1.41
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=col, edgecolor=FG, lw=0.6, clip_on=False))
    for c, d in ((3, 0), (4, 1), (5, 2), (6, 3)):                       # middle row only
        assert abs(dist[3, c] - d) < 1e-9
        ax.text(c + 0.5, 3.5, f"{d} km", ha="center", va="center", fontsize=FS,
                color="white" if d == 0 else ("#1A202C" if DARK and d < 1.5 else INK))
    ax.add_patch(FancyArrowPatch((3.6, -0.28), (7.0, -0.28), arrowstyle="-|>", mutation_scale=7, color=INK, lw=0.8,
                                 shrinkA=0, shrinkB=0, clip_on=False))
    ax.text(5.3, -0.45, "ranked by distance", ha="center", va="bottom", fontsize=FS, clip_on=False)
    fig.legend(handles=[Patch(facecolor=RECENT, edgecolor=FG, lw=0.5, label="fire on days D−2 to D"),
                        Patch(facecolor=BLUE_LIGHT, edgecolor=FG, lw=0.5, label="flagged neighbours")],
               loc="lower center", ncol=1 if WEB else 2, frameon=False, fontsize=FS, bbox_to_anchor=(0.5, 0.0), handlelength=1.0,
               handletextpad=0.4, columnspacing=1.0, borderaxespad=0.1)
    save(fig, "fig_persistence_rule")


# ---------------------------------------------------------------- Fig. 6
def added_over_persistence():
    d = load(RUN, "fine_bands_area_2020.json")
    fb = d["fine_bands"]
    share = np.array(fb["fire_share"], float)
    assert len(share) == 8, "expected the eight distance bands"
    groups = (slice(0, 3), slice(3, 5), slice(5, 8))                    # up to 2 km, 2 to 5 km, more than 5 km
    rows = {"all fire": [float(share[g].sum()) for g in groups]}
    for name in ("persistence", "SMOLDER"):
        got = share * np.array(fb[name]["recall"], float)
        rows[name] = [float(got[g].sum()) for g in groups]
        assert abs(sum(rows[name]) - fb[name]["recall_all"]) < 1e-9
    area = {n: 100 * fb[n]["mean_share_flagged"] for n in ("persistence", "SMOLDER")}
    cols = (ACCENT, ACCENT2, "#8C8C90")
    fig = plt.figure(figsize=(17.7 * CM, 4.6 * CM), facecolor=BG)
    ax = fig.add_axes([0.215, 0.175, 0.765, 0.815])
    labels = ["All fire of 2020", f"Persistence catches\n(flags {area['persistence']:.3f} % of land a day)",
              f"SMOLDER catches\n(flags {area['SMOLDER']:.3f} % of land a day)"]
    for yy, key in enumerate(("all fire", "persistence", "SMOLDER")):
        if key != "all fire":
            ax.barh(yy, 100, height=0.62, color=TRACK, zorder=2)
        left = 0.0
        for k, (value, col) in enumerate(zip(rows[key], cols)):
            v = 100 * value
            ax.barh(yy, v, left=left, height=0.62, color=col, zorder=3)
            if v >= 4.5:
                ax.text(left + v / 2, yy, f"{v:.1f}", ha="center", va="center", fontsize=FS, color="white",
                        zorder=4)
            elif v > 0:                                                 # too thin for a number inside
                ax.plot([left + v / 2] * 2, [yy + 0.31, yy + 0.42], color=INK, lw=0.6, zorder=4)
                ax.text(left + v / 2, yy + 0.44, f"{v:.1f}", ha="center", va="top", fontsize=FS, zorder=4)
            left += v
        if key != "all fire":
            ax.text(left + 1.2, yy, f"{left:.1f} % caught", ha="left", va="center", fontsize=FS, fontweight="bold",
                    zorder=4)
    start = 0.0
    for value, name in zip(rows["all fire"], ("within 2 km of recent fire", "2 to 5 km", "more than 5 km")):
        ax.text(start + 50 * value, -0.40, name, ha="center", va="bottom", fontsize=FS, zorder=4)
        start += 100 * value
    ax.set_yticks(range(3))
    ax.set_yticklabels(labels)
    ax.set_ylim(2.75, -0.72)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of all fire of 2020 (%)", labelpad=1.5)
    style(ax, grid=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_added_over_persistence")


def added_over_persistence_web():
    """README variant of Fig. 6 with the four rankings (XGBoost from make_model_curves.py, the U-Net from its national analysis)."""
    d = load(RUN, "fine_bands_area_2020.json")
    mc = load(RISK, "model_curves_2020.json")
    fb = d["fine_bands"]
    share = np.array(fb["fire_share"], float)
    assert len(share) == 8, "expected the eight distance bands"
    xo = mc["models"]["XGBoost"]["operating_2020"]
    assert np.allclose(xo["fire_share_by_band"], share, atol=5e-4), "sample and national distance bands disagree"
    groups = (slice(0, 3), slice(3, 5), slice(5, 8))                    # up to 2 km, 2 to 5 km, more than 5 km
    fu = load(UNET_RUN, "fine_bands_area_2020.json")["fine_bands"]["SMOLDER"]
    recall = {"persistence": fb["persistence"]["recall"], MODEL: fb["SMOLDER"]["recall"], "XGBoost": xo["recall_by_band"],
              "U-Net": fu["recall"]}
    area = {"persistence": 100 * fb["persistence"]["mean_share_flagged"], MODEL: 100 * fb["SMOLDER"]["mean_share_flagged"],
            "XGBoost": 100 * xo["share_flagged"], "U-Net": 100 * fu["mean_share_flagged"]}
    rows = {"all fire": [float(share[g].sum()) for g in groups]}
    for name in ("persistence", MODEL, "XGBoost", "U-Net"):
        got = share * np.array(recall[name], float)
        rows[name] = [float(got[g].sum()) for g in groups]
    cols = (ACCENT, ACCENT2, "#8C8C90")
    order = ("all fire", "persistence", MODEL, "XGBoost", "U-Net")
    pos = dict(zip(order, (0.0, 1.3, 2.45, 3.6, 4.75)))
    fig = plt.figure(figsize=(17.7 * CM, 7.3 * CM), facecolor=BG)
    ax = fig.add_axes([0.228, 0.115, 0.752, 0.875])
    labels = ["All fire of 2020"] + [f"{n} catches\n(flags {area[n]:.3f} % of land a day)" for n in order[1:]]
    for key in order:
        yy = pos[key]
        if key != "all fire":
            ax.barh(yy, 100, height=0.62, color=TRACK, zorder=2)
        left = 0.0
        for k, (value, col) in enumerate(zip(rows[key], cols)):
            v = 100 * value
            ax.barh(yy, v, left=left, height=0.62, color=col, zorder=3)
            if v >= 3.6:
                ax.text(left + v / 2, yy, f"{v:.1f}", ha="center", va="center", fontsize=FS, color="white", zorder=4)
            elif v > 0:                                                 # too thin for a number inside
                ax.plot([left + v / 2] * 2, [yy + 0.31, yy + 0.42], color=INK, lw=0.6, zorder=4)
                ax.text(left + v / 2, yy + 0.44, f"{v:.1f}", ha="center", va="top", fontsize=FS, zorder=4)
            left += v
        if key != "all fire":
            ax.text(left + 1.2, yy, f"{left:.1f} % caught", ha="left", va="center", fontsize=FS, fontweight="bold",
                    zorder=4)
    start = 0.0
    for value, name in zip(rows["all fire"], ("within 2 km of recent fire", "2 to 5 km", "more than 5 km")):
        ax.text(start + 50 * value, -0.40, name, ha="center", va="bottom", fontsize=FS, zorder=4)
        start += 100 * value
    ax.set_yticks([pos[k] for k in order])
    ax.set_yticklabels(labels)
    ax.set_ylim(pos["U-Net"] + 0.75, -0.72)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of all fire of 2020 (%)", labelpad=1.5)
    style(ax, grid=False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig_added_over_persistence")


# ---------------------------------------------------------------- Fig. 3
def input_timescales():
    d = load(RES, "lag_analysis_causal.json")
    lags = d["lags"]
    panels = [
        ("(a) Inputs of the slow branch (144 days)", 143, ACCENT,
         [("LAI", "leaf area\nindex", ACCENT, "-"), ("SM", "soil\nmoisture", GREY, "-"),
          ("PPT", "precipitation", ACCENT2, "-")]),
        ("(b) Inputs of the fast branch (14 days)", 13, ACCENT2,
         [("NDVI", "NDVI", ACCENT, (0, (4, 2))), ("TMAX", "max. air\ntemperature", ACCENT2, "-"),
          ("VPD", "vapour pressure\ndeficit", ACCENT, "-"), ("WIND", "wind\nspeed", GREY, "-")]),
    ]
    fig = plt.figure(figsize=(17.7 * CM, 7.2 * CM), facecolor=BG)
    axes = [fig.add_axes([0.062, 0.135, 0.41, 0.78]), fig.add_axes([0.552, 0.135, 0.41, 0.78])]
    for k, (ax, (title, window, tint, series)) in enumerate(zip(axes, panels)):
        ax.axvspan(0, window, color=tint, alpha=0.11, lw=0, zorder=0.5)
        ax.axhline(0.5, color=INK, ls=":", lw=0.9, zorder=3)
        for key, label, col, ls in series:
            by = d["summary"][key]["roc_auc_by_lag"]
            v = [by[str(l)] for l in lags]
            ax.plot(lags, v, color=col, ls=ls, lw=1.4, zorder=4)
            ax.text(184, v[-1], label, color=col, fontsize=FS, va="center", ha="left", linespacing=1.0)
        ax.set_xlim(0, 232)
        ax.set_ylim(0.25, 0.85)
        ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
        ax.set_yticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        ax.set_xlabel("Lag (days before the issue day)")
        ax.set_title(title, fontsize=FS_T, fontweight="bold", color=INK, loc="left", pad=4)
        style(ax)
    axes[0].set_ylabel("ROC-AUC of the input alone")
    axes[0].text(71, 0.835, "window of the slow branch", fontsize=FS, ha="center", va="top")
    axes[1].text(17, 0.835, "window of the fast branch", fontsize=FS, ha="left", va="top")
    axes[0].text(105, 0.49, "no separation (0.5)", fontsize=FS, ha="center", va="top")
    save(fig, "fig_input_timescales")


# ---------------------------------------------------------------- Fig. 2
def model_overview():
    BLUE, BLUE_F = "#3B6A9C", "#E1EAF4"
    ORANGE, ORANGE_F = "#A8662A", "#F7E8D8"
    RED, RED_F = "#9C2F33", "#F5E1E2"
    W, H = 17.7, 7.5                                                    # cm
    fig = plt.figure(figsize=(W * CM, H * CM), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, ls="-", lw=0.9):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, ls=ls))

    def text(x, y, s, size=FS, color=INK, ha="center", va="center", **kw):
        ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, linespacing=1.15, **kw)

    def arrow(x0, y0, x1, y1, color=INK):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=color, lw=0.9,
                                     shrinkA=0, shrinkB=0))

    text(0.15, 7.25, "(a) What the model reads, and what it forecasts", FS_T, ha="left", fontweight="bold")
    x144, x14, xD, xD3 = 1.05, 9.2, 13.15, 16.35
    box(x144, 6.15, xD - x144, 0.85, BLUE_F, BLUE)
    text((x144 + xD) / 2, 6.66, "Slow branch: 18 steps of 8 days  →  fuel amount and dryness", color=BLUE)
    text((x144 + xD) / 2, 6.37, "leaf area index and soil moisture (means), rain (sums)", color=BLUE)
    for i in range(1, 18):
        x = x144 + i * (xD - x144) / 18
        ax.plot([x, x], [6.15, 6.25], color=BLUE, lw=0.6)
    box(x14, 5.30, xD - x14, 0.68, ORANGE_F, ORANGE)
    text((x14 + xD) / 2, 5.70, "Fast branch: 14 daily maps", color=ORANGE)
    for i in range(1, 14):
        x = x14 + i * (xD - x14) / 14
        ax.plot([x, x], [5.30, 5.40], color=ORANGE, lw=0.6)
    text(x14 - 0.2, 5.64, "weather, greenness, recent fire  →  current conditions", color=ORANGE, ha="right")
    box(xD + 0.1, 5.30, xD3 - xD - 0.1, 1.70, RED_F, RED)
    text((xD + xD3) / 2 + 0.05, 6.62, "Target", FS_T, RED, fontweight="bold")
    text((xD + xD3) / 2 + 0.05, 5.95, "fire detected on\nday D+1, D+2 or D+3?", color=RED)
    arrow(0.2, 5.0, 17.5, 5.0)
    for x, s in ((x144, "D − 144 days"), (x14, "D − 14 days"), (xD, "issue day D"), (xD3, "D + 3")):
        ax.plot([x, x], [4.91, 5.09], color=INK, lw=0.8)
        text(x, 4.70, s)
    text(17.35, 4.70, "time")

    text(0.15, 4.28, "(b) How the information is processed", FS_T, ha="left", fontweight="bold")
    for x0, x1, num, title in ((0.15, 4.35, "1", "Inputs"), (4.75, 10.1, "2", "Encoders (ConvLSTM)"),
                               (10.5, 17.55, "3", "Fusion and output")):
        box(x0, 0.1, x1 - x0, 3.9, "none", "#8A8A90", ls=(0, (3, 2)), lw=0.7)
        text(x0 + 0.18, 3.72, num, FS_T, ha="left", fontweight="bold")
        text(x0 + 0.5, 3.72, title, ha="left")
    box(0.35, 2.05, 3.8, 1.35, BLUE_F, BLUE)
    text(2.25, 3.07, "Fuel and moisture", color=BLUE, fontweight="bold")
    text(2.25, 2.55, "leaf area index,\nsoil moisture, rain")
    box(0.35, 0.3, 3.8, 1.55, ORANGE_F, ORANGE)
    text(2.25, 1.55, "Weather and fire", color=ORANGE, fontweight="bold")
    text(2.25, 0.86, "heat, dry air (VPD), wind,\nNDVI, recent fire, fire\nintensity, fuel age")
    for y, col, fc, name, steps in ((2.55, BLUE, BLUE_F, "Slow memory", "18 steps"),
                                    (0.95, ORANGE, ORANGE_F, "Fast memory", "14 steps")):
        text(5.05, y + 0.66, name, color=col, ha="left", fontweight="bold")
        text(9.85, y + 0.66, steps, ha="right")
        arrow(4.15, y, 5.05, y, col)
        for k, x in enumerate((5.05, 6.05, 7.05, 9.05)):
            box(x, y - 0.3, 0.62, 0.6, fc, col)
            if k < 2:
                arrow(x + 0.62, y, x + 1.0, y, col)
        arrow(7.67, y, 8.05, y, col)
        for dx in (-0.17, 0.0, 0.17):                                   # ellipsis as three dots
            ax.add_patch(Circle((8.36 + dx, y), 0.035, color=col, lw=0))
        arrow(8.65, y, 9.05, y, col)
        arrow(9.67, y, 10.75, y, col)
    box(10.75, 0.55, 1.75, 2.75, "#EEEEEE", "#55555A")
    text(11.62, 2.35, "Combine", FS_T, fontweight="bold")
    text(11.62, 1.5, "slow summary\nadded to each\nfast step")
    z = np.load(os.path.join(DATA, "architecture_patch_final.npz"), allow_pickle=True)
    pred = np.asarray(z["pred"], float)[0]
    land = np.isfinite(pred)
    ranks = np.full(pred.shape, np.nan)
    ranks[land] = np.argsort(np.argsort(pred[land])) / max(land.sum() - 1, 1)
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#CFE0EC")
    x0m, y0m, side = 12.95, 0.55, 2.35
    ax.imshow(np.ma.masked_invalid(ranks), cmap=cmap, vmin=0, vmax=1, extent=(x0m, x0m + side, y0m, y0m + side),
              interpolation="none", aspect="auto", zorder=2)
    box(x0m, y0m, side, side, "none", INK, lw=0.6)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    arrow(12.5, 1.72, x0m, 1.72)
    text(x0m + side / 2, 3.17, "Risk score per 1 km pixel", fontweight="bold")
    text(x0m + side / 2, 0.32, "darker = higher risk")
    arrow(x0m + side, 1.72, 15.75, 1.72)
    box(15.75, 0.75, 1.65, 2.1, RED_F, RED)
    text(16.57, 2.45, "Flag", FS_T, RED, fontweight="bold")
    text(16.57, 1.55, "pixels above\none fixed\nthreshold\n(from 2019)")
    save(fig, "fig_model_overview")


def model_overview_web():
    """Model overview for the README: (a) what the ConvLSTM reads and forecasts, (b) how it processes it, (c) the
    gradient-boosted trees that read the same inputs. Layout of model_overview() with room for the larger text."""
    if DARK:
        BLUE, BLUE_F = "#79B0E8", "#14263B"
        ORANGE, ORANGE_F = "#E3A164", "#3A2815"
        RED, RED_F = "#EE8A8E", "#3B1C1F"
        NEUTRAL_F, NEUTRAL_E, DASH, TILE_BAD = "#1C2128", "#8B949E", "#8B949E", "#1B2F45"
    else:
        BLUE, BLUE_F = "#3B6A9C", "#E1EAF4"
        ORANGE, ORANGE_F = "#A8662A", "#F7E8D8"
        RED, RED_F = "#9C2F33", "#F5E1E2"
        NEUTRAL_F, NEUTRAL_E, DASH, TILE_BAD = "#EEEEEE", "#55555A", "#8A8A90", "#CFE0EC"
    W, H, C = 17.7, 8.95, 5.95                                          # cm: width, height of (a) and (b), room below for (c) and (d)
    fig = plt.figure(figsize=(W * CM, (H + C) * CM), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(-C, H)
    ax.axis("off")

    def box(x, y, w, h, fc, ec, ls="-", lw=0.9):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, ls=ls))

    def text(x, y, s, size=FS, color=INK, ha="center", va="center", **kw):
        ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, linespacing=1.15, **kw)

    def arrow(x0, y0, x1, y1, color=INK):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=color, lw=0.9,
                                     shrinkA=0, shrinkB=0))

    text(0.15, 8.66, "(a) What the model reads, and what it forecasts", FS_T, ha="left", fontweight="bold")
    box(0.15, 5.15, 17.4, 3.05, "none", DASH, ls=(0, (3, 2)), lw=0.7)
    x144, x14, xD, xD3 = 1.05, 8.7, 13.0, 16.55
    box(x144, 6.85, xD - x144, 1.05, BLUE_F, BLUE)
    text((x144 + xD) / 2, 7.56, "Slow branch: 18 steps of 8 days  \u2192  fuel amount and dryness", color=BLUE)
    text((x144 + xD) / 2, 7.2, "leaf area index and soil moisture (means), rain (sums)", color=BLUE)
    for i in range(1, 18):
        x = x144 + i * (xD - x144) / 18
        ax.plot([x, x], [6.85, 6.95], color=BLUE, lw=0.6)
    box(x14, 6.0, xD - x14, 0.7, ORANGE_F, ORANGE)
    text((x14 + xD) / 2, 6.38, "Fast branch: 14 daily maps", color=ORANGE)
    for i in range(1, 14):
        x = x14 + i * (xD - x14) / 14
        ax.plot([x, x], [6.0, 6.1], color=ORANGE, lw=0.6)
    text(x14 - 0.2, 6.32, "weather, greenness, recent fire  \u2192  current conditions", color=ORANGE, ha="right")
    box(xD + 0.1, 6.0, xD3 - xD - 0.1, 1.9, RED_F, RED)
    text((xD + xD3) / 2 + 0.05, 7.52, "Target", FS_T, RED, fontweight="bold")
    text((xD + xD3) / 2 + 0.05, 6.72, "fire detected on\nday D+1, D+2 or D+3?", color=RED)
    arrow(0.45, 5.75, 17.3, 5.75)
    for x, s in ((x144, "D \u2212 144 days"), (x14, "D \u2212 14 days"), (xD, "issue day D"), (xD3, "D + 3")):
        ax.plot([x, x], [5.66, 5.84], color=INK, lw=0.8)
        text(x, 5.42, s)
    text(17.3, 6.0, "time", ha="right")

    text(0.15, 4.4, "(b) How the ConvLSTM processes the information", FS_T, ha="left", fontweight="bold")
    for x0, x1, num, title in ((0.15, 4.15, "1", "Inputs"), (4.4, 9.45, "2", "Encoders (ConvLSTM)"),
                               (9.7, 17.55, "3", "Fusion and output")):
        box(x0, 0.1, x1 - x0, 3.9, "none", DASH, ls=(0, (3, 2)), lw=0.7)
        text(x0 + 0.18, 3.7, num, FS_T, ha="left", fontweight="bold")
        text(x0 + 0.55, 3.7, title, ha="left")
    box(0.3, 2.05, 3.7, 1.35, BLUE_F, BLUE)
    text(2.15, 3.05, "Fuel and moisture", color=BLUE, fontweight="bold")
    text(2.15, 2.5, "leaf area index,\nsoil moisture, rain")
    box(0.3, 0.3, 3.7, 1.55, ORANGE_F, ORANGE)
    text(2.15, 1.55, "Weather and fire", color=ORANGE, fontweight="bold")
    text(2.15, 0.84, "heat, dry air (VPD), wind,\nNDVI, recent fire, fire\nintensity, fuel age")
    xs = (4.7, 5.6, 6.5, 8.3)
    for y, col, fc, name, steps in ((2.55, BLUE, BLUE_F, "Slow memory", "18 steps"),
                                    (0.95, ORANGE, ORANGE_F, "Fast memory", "14 steps")):
        text(4.65, y + 0.68, name, color=col, ha="left", fontweight="bold")
        text(9.25, y + 0.68, steps, ha="right")
        arrow(4.0, y, 4.7, y, col)
        for k, x in enumerate(xs):
            box(x, y - 0.3, 0.6, 0.6, fc, col)
            if k < 3:
                arrow(x + 0.6, y, xs[k + 1] if k < 2 else 7.5, y, col)
        for dx in (-0.15, 0.0, 0.15):                                   # ellipsis as three dots
            ax.add_patch(Circle((7.8 + dx, y), 0.035, color=col, lw=0))
        arrow(8.0, y, 8.3, y, col)
        arrow(8.9, y, 10.0, y, col)
    box(10.0, 0.55, 2.45, 2.75, NEUTRAL_F, NEUTRAL_E)
    text(11.22, 2.5, "Combine", FS_T, fontweight="bold")
    text(11.22, 1.45, "slow summary\nadded to each\nfast step")
    z = np.load(os.path.join(DATA, "architecture_patch_final.npz"), allow_pickle=True)
    pred = np.asarray(z["pred"], float)[0]
    land = np.isfinite(pred)
    ranks = np.full(pred.shape, np.nan)
    ranks[land] = np.argsort(np.argsort(pred[land])) / max(land.sum() - 1, 1)
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad(TILE_BAD)
    x0m, y0m, side = 12.95, 0.85, 2.1
    ax.imshow(np.ma.masked_invalid(ranks), cmap=cmap, vmin=0, vmax=1, extent=(x0m, x0m + side, y0m, y0m + side),
              interpolation="none", aspect="auto", zorder=2)
    box(x0m, y0m, side, side, "none", INK, lw=0.6)
    ax.set_xlim(0, W)
    ax.set_ylim(-C, H)
    arrow(12.45, 1.9, x0m, 1.9)
    text(x0m + side / 2, 3.4, "Risk score\nper 1 km pixel", fontweight="bold")
    text(x0m + side / 2, 0.45, "darker = higher risk")
    arrow(x0m + side, 1.9, 15.4, 1.9)
    box(15.4, 0.85, 2.05, 2.1, RED_F, RED)
    text(16.42, 2.55, "Flag", FS_T, RED, fontweight="bold")
    text(16.42, 1.55, "pixels above\none fixed\nthreshold\n(from 2019)")

    text(0.15, -0.42, "(c) A comparison model: gradient-boosted trees (XGBoost) on the same inputs", FS_T, ha="left",
         fontweight="bold")
    box(0.15, -2.85, 17.4, 2.05, "none", DASH, ls=(0, (3, 2)), lw=0.7)
    cy0, ch = -2.6, 1.55
    cyc = cy0 + ch / 2
    box(0.3, cy0, 3.2, ch, NEUTRAL_F, NEUTRAL_E)
    text(1.9, cyc + 0.2, "Same inputs", fontweight="bold")
    text(1.9, cyc - 0.2, "as in (b)")
    arrow(3.5, cyc, 4.1, cyc)
    box(4.1, cy0, 6.0, ch, NEUTRAL_F, NEUTRAL_E)
    text(7.1, cyc + 0.42, "562 features per pixel", fontweight="bold")
    text(7.1, cyc - 0.24, "values of every input, window means\n(30 and 38 px) and distance to fire")
    arrow(10.1, cyc, 10.7, cyc)
    box(10.7, cy0, 2.9, ch, NEUTRAL_F, NEUTRAL_E)
    text(12.15, cyc + 0.2, "664 trees", fontweight="bold")
    text(12.15, cyc - 0.2, "tuned on 2019")
    arrow(13.6, cyc, 14.2, cyc)
    box(14.2, cy0, 3.2, ch, RED_F, RED)
    text(15.8, cyc + 0.3, "Flag", FS_T, RED, fontweight="bold")
    text(15.8, cyc - 0.28, "score above one\nfixed threshold")

    text(0.15, -3.3, "(d) A comparison model: a U-Net on the same inputs and some more", FS_T, ha="left", fontweight="bold")
    box(0.15, -5.85, 17.4, 2.05, "none", DASH, ls=(0, (3, 2)), lw=0.7)
    cy0, ch = -5.6, 1.55
    cyc = cy0 + ch / 2
    box(0.3, cy0, 4.6, ch, NEUTRAL_F, NEUTRAL_E)
    text(2.6, cyc + 0.45, "Inputs of (b) and more", fontweight="bold")
    text(2.6, cyc - 0.2, "lightning, population, roads,\nfuel moisture, fire danger")
    arrow(4.9, cyc, 5.5, cyc)
    box(5.5, cy0, 4.9, ch, NEUTRAL_F, NEUTRAL_E)
    text(7.95, cyc + 0.42, "All days as channels", fontweight="bold")
    text(7.95, cyc - 0.24, "one 1 by 1 convolution per step,\nthen all steps stacked")
    arrow(10.4, cyc, 11.0, cyc)
    box(11.0, cy0, 3.1, ch, NEUTRAL_F, NEUTRAL_E)
    text(12.55, cyc + 0.2, "U-Net", fontweight="bold")
    text(12.55, cyc - 0.2, "4 levels, skip links")
    arrow(14.1, cyc, 14.5, cyc)
    box(14.5, cy0, 2.9, ch, RED_F, RED)
    text(15.95, cyc + 0.3, "Flag", FS_T, RED, fontweight="bold")
    text(15.95, cyc - 0.28, "score above one\nfixed threshold")
    save(fig, "fig_model_overview")


# ---------------------------------------------------------------- Fig. 1
# approximate state borders (longitude, latitude), for orientation only
BORDERS = [[(129.0, -14.9), (129.0, -31.7)], [(129.0, -26.0), (141.0, -26.0)], [(138.0, -16.6), (138.0, -26.0)],
           [(141.0, -26.0), (141.0, -38.0)],
           [(141.0, -29.0), (148.9, -29.0), (150.4, -28.6), (151.9, -28.9), (152.4, -28.3), (153.5, -28.2)],
           [(141.0, -34.1), (142.5, -34.7), (144.0, -35.9), (145.5, -35.9), (146.9, -36.1), (148.1, -36.8), (150.0, -37.5)]]
STATE_LABELS = {"WA": (121.5, -26.3), "NT": (133.5, -19.8), "SA": (135.0, -29.8), "QLD": (144.0, -22.3),
                "NSW": (146.0, -32.0), "VIC": (144.0, -37.1)}
FIRE_CMAP = plt.get_cmap("inferno_r")
if DARK:                                                               # low = dim, high = bright on a dark page
    FIRE_CMAP = LinearSegmentedColormap.from_list("inferno_dark", plt.get_cmap("inferno")(np.linspace(0.3, 1.0, 256)))
LON0, LAT0, PXLON, PXLAT = 112.904998779, -9.005000113999998, 0.009997566018978103, 0.009997121616580312


def study_area():
    from smolder.data.io import open_zarr_root
    cube = open_zarr_root("cube_daily_smgrid_2020.zarr")
    kg = np.asarray(cube["koppen_geiger"][...])
    land = np.asarray(cube["landmask"][...]) > 0
    days = np.load(os.environ["FIRE_DAYS"])
    H, W = land.shape
    extent = (LON0, LON0 + W * PXLON, LAT0 - H * PXLAT, LAT0)
    group = np.zeros((H, W), np.uint8)                                  # 0 sea
    group[land] = 4                                                     # temperate, with the few cold pixels
    group[land & (kg >= 1) & (kg <= 3)] = 1
    group[land & ((kg == 6) | (kg == 7))] = 2
    group[land & ((kg == 4) | (kg == 5))] = 3
    cols = [BG, "#4A8FCB", "#EDCB87", "#DA875C", "#6BAF69"]
    H2, W2 = H // 2 * 2, W // 2 * 2
    d2 = days[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2).max(axis=(1, 3)).astype(float)
    l2 = land[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2).any(axis=(1, 3))
    fig = plt.figure(figsize=(17.7 * CM, 9.8 * CM), facecolor=BG)
    axes = [fig.add_axes([0.052, 0.215, 0.455, 0.715]), fig.add_axes([0.537, 0.215, 0.455, 0.715])]
    xlim, ylim = (112.2, 154.2), (-40.2, -9.0)
    for k, (ax, title) in enumerate(zip(axes, ("(a) Climate groups (K\u00f6ppen-Geiger, 1991 to 2020)",
                                               "(b) Days with VIIRS fire detections, 2015 to 2020"))):
        if k == 0:
            ax.imshow(group, cmap=ListedColormap(cols), vmin=-0.5, vmax=4.5, extent=extent, interpolation="none")
        else:
            rgba = np.zeros(d2.shape + (4,))
            rgba[l2] = matplotlib.colors.to_rgba("#3A4048" if DARK else "#D9D9DD")
            cmap = FIRE_CMAP
            fire = l2 & (d2 > 0)
            rgba[fire] = cmap(Normalize(1, 9)(np.minimum(d2[fire], 9)))
            ax.imshow(rgba, extent=(LON0, LON0 + W2 * PXLON, LAT0 - H2 * PXLAT, LAT0), interpolation="none")
        for line in BORDERS:
            xs, ys = zip(*line)
            ax.plot(xs, ys, color="#9AA3AD" if DARK else "#3A3A3E", lw=0.6, ls=(0, (3, 2)))
        for name, (x, y) in STATE_LABELS.items():
            ax.text(x, y, name, fontsize=FS, fontweight="bold", ha="center", va="center",
                    color="#1A202C" if DARK and k == 0 else INK)          # dark text on the coloured land of (a)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect(1 / np.cos(np.radians(25)), adjustable="datalim")
        ax.set_xticks([115, 125, 135, 145])
        ax.set_xticklabels([f"{v}\u00b0 E" for v in (115, 125, 135, 145)])
        ax.set_yticks([-40, -30, -20, -10])
        ax.set_yticklabels([f"{-v}\u00b0 S" for v in (-40, -30, -20, -10)] if k == 0 else [])
        ax.tick_params(labelsize=FS, length=2.5, width=0.6, pad=1.5)
        ax.set_title(title, fontsize=FS_T, color=INK, loc="left", pad=3)
    z = np.load(os.path.join(DATA, "event_maps_2020_final.npz"))
    a = axes[0]
    for i, (key, _) in enumerate(EVENTS, 1):
        _, y0, x0, _ = z[key + "_meta"]
        x, y = LON0 + x0 * PXLON, LAT0 - (y0 + 192) * PXLAT
        a.add_patch(Rectangle((x, y), 192 * PXLON, 192 * PXLAT, fill=False, ec=FG, lw=1.0, zorder=5))
        right = i != 1
        a.text(x + 192 * PXLON + 0.35 if right else x - 0.35, y + 96 * PXLAT, str(i), fontsize=FS,
               fontweight="bold", ha="left" if right else "right", va="center", zorder=6,
               bbox=dict(facecolor=BG, edgecolor="none", alpha=0.75, pad=0.6))
    a.annotate("", xy=(115.2, -11.4), xytext=(115.2, -15.0), arrowprops=dict(arrowstyle="-|>", color=FG, lw=1.4))
    a.text(115.2, -11.0, "N", fontsize=FS_T, fontweight="bold", ha="center", va="bottom")
    km500 = 500 / (111.32 * np.cos(np.radians(37.5)))
    a.plot([115.0, 115.0 + km500], [-37.8, -37.8], color=FG, lw=1.4)
    for x in (115.0, 115.0 + km500):
        a.plot([x, x], [-37.4, -38.2], color=FG, lw=1.0)
    a.text(115.0 + km500 / 2, -37.2, "500 km", fontsize=FS, ha="center", va="bottom")
    handles = [Patch(color=cols[1], label="tropical (A)"), Patch(color=cols[2], label="arid, steppe (BS)"),
               Patch(color=cols[3], label="arid, desert (BW)"), Patch(color=cols[4], label="temperate (C)"),
               Patch(facecolor=BG, edgecolor=FG, lw=1.0, label="example events" if WEB else "example events (Fig. 7)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=2, frameon=False, fontsize=FS,
               handlelength=1.4, columnspacing=1.6, labelspacing=0.35)
    cax = fig.add_axes([0.60, 0.095, 0.34, 0.028])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(1, 9), cmap=FIRE_CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([1, 3, 5, 7, 9])
    cb.set_ticklabels(["1", "3", "5", "7", "\u2265 9"])
    cb.ax.tick_params(labelsize=FS, length=2)
    cb.set_label("days with fire (largest value in 2 \u00d7 2 km), grey: none", fontsize=FS)
    save(fig, "fig_study_area")


# ---------------------------------------------------------------- figures of the documentation pages (README variant only)
def _models():
    """(key in model_curves_2020.json, label, colour, line width) of the four rankings."""
    return (("persistence", "persistence", GREY, 1.3), ("ConvLSTM", MODEL, ACCENT, 1.9), ("XGBoost", "XGBoost", ACCENT2, 1.0),
            ("U-Net", "U-Net", ACCENT3, 1.0))


def _stored_points(AB, mc):
    """Threshold of 2019 applied to 2020: share of land flagged, fire caught and false alarms per fire pixel caught.
    ConvLSTM and persistence from the stored national run, XGBoost from the sample (make_model_curves.py)."""
    pts = {}
    for key, sname in (("persistence", "persistence"), ("ConvLSTM", "SMOLDER")):
        b = AB["adaptive_best"][sname]["f2"]
        pts[key] = (100 * b["mean_share"], 100 * b["recall"], b["fp_per_tp"])
    o = mc["models"]["XGBoost"]["operating_2020"]
    pts["XGBoost"] = (100 * o["share_flagged"], 100 * o["recall_all"], (1 - o["precision"]) / o["precision"])
    b = load(UNET_RUN, "adaptive_budget_2020.json")["adaptive_best"]["SMOLDER"]["f2"]      # the U-Net, stored national run
    pts["U-Net"] = (100 * b["mean_share"], 100 * b["recall"], b["fp_per_tp"])
    return pts


def docs_budget():
    mc = load(RISK, "model_curves_2020.json")
    dd = mc["docs"]
    AB = load(RUN, "adaptive_budget_2020.json")
    pts = _stored_points(AB, mc)
    grid = 100 * np.array(dd["grid_share"])
    fig = plt.figure(figsize=(14.2 * CM, 9.0 * CM), facecolor=BG)
    axes = [fig.add_axes([0.085, 0.335, 0.385, 0.60]), fig.add_axes([0.595, 0.335, 0.385, 0.60])]
    for i_m, (key, name, col, lw) in enumerate(_models()):
        fx, ot = dd["fixed_daily"][key], dd["one_threshold"][key]
        mk = dict(marker=MK[key], ms=3.0, markevery=(2 * i_m, 10), mfc=col, mec=col) if key in MK else {}
        axes[0].plot(grid, 100 * np.array(fx["recall"]), color=col, lw=lw, zorder=3, **mk)
        axes[0].plot(grid, 100 * np.array(ot["recall"]), color=col, lw=lw, ls=(0, (5, 3)), zorder=3)
        axes[1].plot(grid, fx["fp_per_tp"], color=col, lw=lw, zorder=3, **mk)
        axes[1].plot(grid, ot["fp_per_tp"], color=col, lw=lw, ls=(0, (5, 3)), zorder=3)
        area, caught, fp = pts[key]
        axes[0].plot(area, caught, "o", ms=3.8, mfc=BG, mec=col, mew=1.1, zorder=6)
        axes[1].plot(area, fp, "o", ms=3.8, mfc=BG, mec=col, mew=1.1, zorder=6)
        for tgt, k in ((50, "area_for_50_percent"), (75, "area_for_75_percent")):
            axes[0].plot(100 * ot[k], tgt, "D", ms=3.2, color=col, zorder=6)
    for tgt in (50, 75):
        axes[0].axhline(tgt, color=GREY, lw=0.5, ls=":", zorder=1)
    for ax, ylab, tag in zip(axes, ("Fire caught (%)", "False alarms per fire pixel caught"), "ab"):
        ax.set_xscale("log")
        ax.set_xlim(0.02, 30)
        ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10])
        ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "3", "10"])
        ax.set_xlabel("Mean daily area flagged (% of land)")
        ax.set_ylabel(ylab, labelpad=2)
        if tag == "a":
            ax.set_ylim(0, 100)
        else:
            ax.set_yscale("log")
            ax.set_ylim(1, 300)
            ax.set_yticks([1, 3, 10, 30, 100, 300])
            ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
        style(ax)
        ax.text(-0.17, 1.03, f"({tag})", transform=ax.transAxes, fontsize=FS_T, fontweight="bold", va="bottom")
    handles = [Line2D([], [], color=c, lw=1.6, label=n, **(dict(marker=MK[k], ms=3.0, mfc=c, mec=c) if k in MK else {})) for k, n, c, _ in _models()]
    handles += [Line2D([], [], color=INK, lw=1.2, label="same area every day"),
                Line2D([], [], color=INK, lw=1.2, ls=(0, (5, 3)), label="one threshold for all days"),
                Line2D([], [], marker="o", ms=3.8, mfc=BG, mec=INK, mew=1.1, ls="none", label="threshold chosen on 2019 (best F2)"),
                Line2D([], [], marker="D", ms=3.2, color=INK, ls="none", label="area that catches 50 % and 75 %")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=1.4,
               handlelength=1.8, labelspacing=0.3)
    save(fig, "fig_budget_curves")


def docs_national():
    mc = load(RISK, "model_curves_2020.json")
    dd = mc["docs"]
    grid = 100 * np.array(dd["grid_share"])
    fig = plt.figure(figsize=(17.7 * CM, 7.8 * CM), facecolor=BG)
    a = fig.add_axes([0.075, 0.275, 0.36, 0.64])
    b = fig.add_axes([0.565, 0.275, 0.41, 0.64])
    for key, name, col, lw in _models():
        a.plot(grid, dd["fixed_daily"][key]["lift"], color=col, lw=lw, ls=LS[key], zorder=4)
        ap = np.array([np.nan if v is None else v for v in dd["daily_ap"][key]], float)
        run = np.array([np.nanmean(ap[max(0, i - 3):i + 4]) for i in range(len(ap))])         # centred 7 day mean
        dates = [datetime.date.fromisoformat(d) for d in dd["dates"]]
        b.plot(dates, run, color=col, lw=lw, ls=LS[key], zorder=4)
    a.axhline(1, color=GREY, lw=0.8, ls=":", zorder=2)
    a.text(0.03, 1.15, "random flagging", fontsize=FS, color=GREY, va="bottom", transform=a.get_yaxis_transform())
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(0.02, 30)
    a.set_xticks([0.03, 0.1, 0.3, 1, 3, 10])
    a.set_xticklabels(["0.03", "0.1", "0.3", "1", "3", "10"])
    a.set_yticks([1, 3, 10, 30, 100, 300, 1000])
    a.set_yticklabels(["1", "3", "10", "30", "100", "300", "1000"])
    a.set_xlabel("Share of Australia's land flagged (%)")
    a.set_ylabel("Lift over random (mean over days)", labelpad=2)
    b.set_ylabel("Daily AUC-PR, 7 day running mean", labelpad=2)
    b.set_ylim(0, None)
    import matplotlib.dates as mdates
    b.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 3, 5, 7, 9, 11)))
    b.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    for ax, tag in ((a, "a"), (b, "b")):
        style(ax)
        ax.text(-0.17 if tag == "a" else -0.14, 1.03, f"({tag})", transform=ax.transAxes, fontsize=FS_T, fontweight="bold", va="bottom")
    fig.legend(handles=[Line2D([], [], color=c, lw=1.6, ls=LS[k], label=n) for k, n, c, _ in _models()], loc="lower center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, 0.0), columnspacing=2.0, handlelength=2.6)
    save(fig, "fig_national_skill")


def docs_distance():
    d = load(RUN, "fine_bands_area_2020.json")
    fb, mc = d["fine_bands"], load(RISK, "model_curves_2020.json")
    xo = mc["models"]["XGBoost"]["operating_2020"]
    fu = load(UNET_RUN, "fine_bands_area_2020.json")["fine_bands"]["SMOLDER"]
    recall = {"persistence": fb["persistence"]["recall"], "ConvLSTM": fb["SMOLDER"]["recall"], "XGBoost": xo["recall_by_band"],
              "U-Net": fu["recall"]}
    area = {"persistence": 100 * fb["persistence"]["mean_share_flagged"], "ConvLSTM": 100 * fb["SMOLDER"]["mean_share_flagged"],
            "XGBoost": 100 * xo["share_flagged"], "U-Net": 100 * fu["mean_share_flagged"]}
    share = fb["fire_share"]
    bands = ["0 km (burned itself)", "up to 1 km", "1 to 2 km", "2 to 3 km", "3 to 5 km", "5 to 10 km", "10 to 25 km", "more than 25 km"]
    fig = plt.figure(figsize=(14.2 * CM, 12.6 * CM), facecolor=BG)
    ax = fig.add_axes([0.285, 0.08, 0.68, 0.715])
    h = 0.19
    for k in range(8):
        for j, (key, name, col, _) in enumerate(_models()):
            v = 100 * recall[key][k]
            y = k + (j - 1.5) * (h + 0.02)
            ax.barh(y, v, height=h, color=col, zorder=3)
            ax.text(v + 1.2, y, f"{v:.0f}" if v >= 10 else (f"{v:.1f}" if v > 0 else ""), ha="left", va="center", fontsize=FS, zorder=4)
    ax.set_yticks(range(8))
    ax.set_yticklabels([f"{b} ({100 * s:.1f} %)" for b, s in zip(bands, share)])
    ax.set_ylim(7.6, -0.6)
    ax.set_xlim(0, 112)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Fire caught (%)", labelpad=1.5)
    style(ax, grid=False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.tick_params(axis="y", length=0)
    fig.legend(handles=[Patch(color=c, label=f"{n} ({area[k]:.3f} % of land per day)") for k, n, c, _ in _models()],
               loc="upper left", ncol=1, frameon=False, bbox_to_anchor=(0.02, 1.0), handlelength=1.2, labelspacing=0.3)
    save(fig, "fig_distance_bands")


def docs_pr():
    mc = load(RISK, "model_curves_2020.json")
    dd = mc["docs"]
    fig = plt.figure(figsize=(8.3 * CM, 7.2 * CM), facecolor=BG)
    ax = fig.add_axes([0.16, 0.2, 0.80, 0.77])
    for key, name, col, lw in _models():
        ax.plot(dd["pr"][key]["recall"], dd["pr"][key]["precision"], color=col, lw=max(lw, 1.3), ls=LS[key], label=name, zorder=3)
    ax.axhline(dd["base_rate_2020"], color=GREY, lw=0.8, ls=":", zorder=2)
    ax.text(0.98, dd["base_rate_2020"] * 1.15, "random ranking", fontsize=FS, color=GREY, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_ylim(1e-4, 1)
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.set_xlabel("Recall (share of fire caught)", labelpad=1.5)
    ax.set_ylabel("Precision", labelpad=1.5)
    style(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=FS, handlelength=2.6)
    save(fig, "fig_pr_curves")


def docs_reliability():
    mc = load(RISK, "model_curves_2020.json")
    rel = mc["docs"]["reliability"]
    fig = plt.figure(figsize=(8.3 * CM, 7.8 * CM), facecolor=BG)
    ax = fig.add_axes([0.17, 0.30, 0.79, 0.67])
    ax.plot([1e-4, 1], [1e-4, 1], color=INK, lw=0.9, ls=":", zorder=2)
    labels = ["0.01", "0.03", "0.1", "0.3", "1", "3", "10", "rest"]
    for key, name, col, _ in _models()[1:]:
        for yr, mk in (("2019", "o"), ("2020", "s")):
            r = rel[yr][key]
            ax.plot(r["mean_score"], r["fraction_burned"], color=col, lw=1.1, marker=mk, ms=3.4, mfc=col if yr == "2019" else BG,
                    mec=col, mew=0.9, zorder=4)
    r = rel["2019"]["ConvLSTM"]
    for x, yv, lab in zip(r["mean_score"], r["fraction_burned"], labels):
        ax.text(x * 0.93, yv * 1.18, lab, fontsize=FS * 0.85, color=ACCENT, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-4, 1.3)
    ax.set_ylim(5e-5, 1.2)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.set_xticklabels(["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.set_yticklabels(["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.set_xlabel("Score (mean of the bin)", labelpad=1.5)
    ax.set_ylabel("Fraction of pixels that burned", labelpad=1.5)
    style(ax)
    handles = [Line2D([], [], color=c, lw=1.1, label=n) for _, n, c, _ in _models()[1:]]
    handles += [Line2D([], [], color=INK, lw=0, marker="o", ms=3.4, label="2019 (validation)"),
                Line2D([], [], color=INK, lw=0, marker="s", ms=3.4, mfc=BG, label="2020 (test)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=1.6,
               columnspacing=1.4, labelspacing=0.3)
    ax.text(0.02, 0.97, "dotted: score = probability\nbins: share of land by rank (%)\nXGBoost: probability from its margin", transform=ax.transAxes,
            fontsize=FS * 0.85, va="top", color=INK, linespacing=1.2)
    save(fig, "fig_score_reliability")


ALL = {"fig_study_area": study_area, "fig_area_flagged": area_flagged_web if WEB else area_flagged,
       "fig_S_area_full": area_full,
       "fig_events": events_web if WEB else events,
       "fig_importance": importance_web if WEB else importance, "fig_S_importance_full": importance_full,
       "fig_persistence_rule": persistence_rule,
       "fig_added_over_persistence": added_over_persistence_web if WEB else added_over_persistence,
       "fig_input_timescales": input_timescales,
       "fig_model_overview": model_overview_web if WEB else model_overview}

if WEB:                                                                 # figures of the documentation pages
    ALL.update({"fig_budget_curves": docs_budget, "fig_national_skill": docs_national, "fig_distance_bands": docs_distance,
                "fig_pr_curves": docs_pr, "fig_score_reliability": docs_reliability})

if __name__ == "__main__":
    # without names: every figure that the files of the repository can draw (the study area map also needs FIRE_DAYS)
    DOCS_NAMES = ("fig_budget_curves", "fig_national_skill", "fig_distance_bands", "fig_pr_curves", "fig_score_reliability")
    for name in (sys.argv[1:] or [n for n in ALL if n not in DOCS_NAMES and (n != "fig_study_area" or os.environ.get("FIRE_DAYS"))]):
        ALL[name]()
