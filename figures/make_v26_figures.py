"""The main-text figures of the paper (draft v26) at print size, as vector PDF and 600 dpi PNG,
Aptos, every text 7 pt or larger. Drawn from result files and cached inputs only.

  fig_study_area      (Fig. 1, 17.7 cm) climate groups with the example events; days with fire
  fig_model_overview  (Fig. 2, 17.7 cm) what the model reads and how it is processed
  fig_area_flagged    (Fig. 6, 14.2 cm) fire caught and false alarms against the area flagged
  fig_events          (Fig. 7, 14.2 cm) four example events
  fig_importance      (Fig. 8, 14.2 cm) permutation importance of the inputs
  fig_distance_bands  (Fig. B1, 8.5 cm) fire caught by distance to recent fire

  SMOLDER_DATA=... SMOLDER_FONT_DIR=... FIRE_DAYS=<fire_days_2015_2020.npy> FIG_OUT=<dir> \\
    python make_v26_figures.py [names]
"""
import datetime
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style_smolder  # noqa: E402,F401  (registers Aptos)
from style_smolder import ACCENT, ACCENT2, INK, MUTED, PANEL_BG, style_axes  # noqa: E402
from wind_overlay import draw_wind_quiver, load_wind_cache, wind_legend_handle  # noqa: E402

RES = os.path.join(HERE, "..", "results", "experiments")
RUN = os.path.join(RES, "smolder", "causal_b_50ep_seed123", "test_2020")
OUT = os.environ["FIG_OUT"]
CM = 1 / 2.54
FS, FS_T = 7, 8
GREY, LIGHT_BLUE = "#5F5F64", "#8DB6D9"
plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "legend.fontsize": FS, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.rm": "Aptos", "mathtext.it": "Aptos:italic", "mathtext.cal": "Aptos", "mathtext.bf": "Aptos:bold", "mathtext.sf": "Aptos"})
# approximate state borders (longitude, latitude), for orientation only
BORDERS = [[(129.0, -14.9), (129.0, -31.7)], [(129.0, -26.0), (141.0, -26.0)], [(138.0, -16.6), (138.0, -26.0)],
           [(141.0, -26.0), (141.0, -38.0)],
           [(141.0, -29.0), (148.9, -29.0), (150.4, -28.6), (151.9, -28.9), (152.4, -28.3), (153.5, -28.2)],
           [(141.0, -34.1), (142.5, -34.7), (144.0, -35.9), (145.5, -35.9), (146.9, -36.1), (148.1, -36.8), (150.0, -37.5)]]
STATE_LABELS = {"WA": (121.5, -26.3), "NT": (133.5, -19.8), "SA": (135.0, -29.8), "QLD": (144.0, -22.3),
                "NSW": (146.0, -32.0), "VIC": (144.0, -37.1)}
LON0, LAT0, PXLON, PXLAT = 112.904998779, -9.005000113999998, 0.009997566018978103, 0.009997121616580312
# the four events of Fig. 7: (cache key, region as in the text)
EVENTS = [("well0", "northern Queensland"), ("well2", "northern Northern Territory"),
          ("poorly1", "northern Northern Territory"), ("poorly2", "south-western Western Australia")]
OCEAN, LAND = "#FFFFFF", "#ECECEE"
RECENT, HIT, MISS, FALSE = "#505055", "#33BD80", "#A60E00", "#E8710A"


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"), dpi=600, facecolor="white")
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=600, facecolor="white")
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"wrote {name} ({w / CM:.1f} x {h / CM:.1f} cm)", flush=True)


def zarr_array(store, key):
    from smolder.data.io import open_zarr_root
    return np.asarray(open_zarr_root(store)[key][...])


# ---------------------------------------------------------------- Fig. 1
def study_area():
    kg = zarr_array("cube_daily_smgrid_2020.zarr", "koppen_geiger")
    land = zarr_array("cube_daily_smgrid_2020.zarr", "landmask") > 0
    days = np.load(os.environ["FIRE_DAYS"])
    H, W = land.shape
    extent = (LON0, LON0 + W * PXLON, LAT0 - H * PXLAT, LAT0)
    group = np.zeros((H, W), np.uint8)                       # 0 sea
    group[land] = 4                                          # temperate, with the few cold pixels
    group[land & (kg >= 1) & (kg <= 3)] = 1
    group[land & ((kg == 6) | (kg == 7))] = 2
    group[land & ((kg == 4) | (kg == 5))] = 3
    cols = ["#FFFFFF", "#4A8FCB", "#EDCB87", "#DA875C", "#6BAF69"]
    H2, W2 = H // 2 * 2, W // 2 * 2
    d2 = days[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2).max(axis=(1, 3)).astype(float)
    l2 = land[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2).any(axis=(1, 3))

    fig = plt.figure(figsize=(17.7 * CM, 9.8 * CM), facecolor="white")
    axes = [fig.add_axes([0.052, 0.215, 0.455, 0.715]), fig.add_axes([0.537, 0.215, 0.455, 0.715])]
    xlim, ylim = (112.2, 154.2), (-40.2, -9.0)
    for k, (ax, title) in enumerate(zip(axes, ("(a) Climate groups (Köppen-Geiger, 1991 to 2020)",
                                               "(b) Days with VIIRS fire detections, 2015 to 2020"))):
        if k == 0:
            ax.imshow(group, cmap=ListedColormap(cols), vmin=-0.5, vmax=4.5, extent=extent, interpolation="none")
        else:
            rgba = np.zeros(d2.shape + (4,))
            rgba[l2] = matplotlib.colors.to_rgba("#D9D9DD")
            cmap = plt.get_cmap("inferno_r")
            fire = l2 & (d2 > 0)
            rgba[fire] = cmap(Normalize(1, 9)(np.minimum(d2[fire], 9)))
            ax.imshow(rgba, extent=(LON0, LON0 + W2 * PXLON, LAT0 - H2 * PXLAT, LAT0), interpolation="none")
        for line in BORDERS:
            xs, ys = zip(*line)
            ax.plot(xs, ys, color="#3A3A3E", lw=0.6, ls=(0, (3, 2)))
        for name, (x, y) in STATE_LABELS.items():
            ax.text(x, y, name, fontsize=FS, fontweight="bold", color="#3A3A3E", ha="center", va="center")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_aspect(1 / np.cos(np.radians(25)), adjustable="datalim")
        ax.set_xticks([115, 125, 135, 145]); ax.set_xticklabels([f"{v}° E" for v in (115, 125, 135, 145)])
        ax.set_yticks([-40, -30, -20, -10])
        ax.set_yticklabels([f"{-v}° S" for v in (-40, -30, -20, -10)] if k == 0 else [])
        ax.tick_params(labelsize=FS, length=2.5, width=0.6, pad=1.5)
        ax.grid(color="#C9C9CE", lw=0.4, ls=":")
        ax.set_title(title, fontsize=FS_T, color=INK, loc="left", pad=3)
    a = axes[0]
    z = np.load(os.path.join(HERE, "data", "event_maps_2020_final.npz"))
    for i, (key, _) in enumerate(EVENTS, 1):
        _, y0, x0, _ = z[key + "_meta"]
        x, y = LON0 + x0 * PXLON, LAT0 - (y0 + 192) * PXLAT
        a.add_patch(Rectangle((x, y), 192 * PXLON, 192 * PXLAT, fill=False, ec="black", lw=1.0, zorder=5))
        right = i != 1
        a.text(x + 192 * PXLON + 0.35 if right else x - 0.35, y + 96 * PXLAT, str(i), fontsize=FS,
               fontweight="bold", ha="left" if right else "right", va="center", zorder=6,
               bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=0.6))
    a.annotate("", xy=(115.2, -11.4), xytext=(115.2, -15.0), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4))
    a.text(115.2, -11.0, "N", fontsize=FS_T, fontweight="bold", ha="center", va="bottom")
    km500 = 500 / (111.32 * np.cos(np.radians(37.5)))
    a.plot([115.0, 115.0 + km500], [-37.8, -37.8], color="black", lw=1.4)
    for x in (115.0, 115.0 + km500):
        a.plot([x, x], [-37.4, -38.2], color="black", lw=1.0)
    a.text(115.0 + km500 / 2, -37.2, "500 km", fontsize=FS, ha="center", va="bottom")
    handles = [Patch(color=cols[1], label="tropical (A)"), Patch(color=cols[2], label="arid, steppe (BS)"),
               Patch(color=cols[3], label="arid, desert (BW)"), Patch(color=cols[4], label="temperate (C)"),
               Patch(facecolor="white", edgecolor="black", lw=1.0, label="example events (Fig. 7)")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=2, frameon=False, fontsize=FS,
               handlelength=1.4, columnspacing=1.6, labelspacing=0.35)
    cax = fig.add_axes([0.60, 0.095, 0.34, 0.028])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(1, 9), cmap="inferno_r"), cax=cax, orientation="horizontal")
    cb.set_ticks([1, 3, 5, 7, 9]); cb.set_ticklabels(["1", "3", "5", "7", "≥ 9"])
    cb.ax.tick_params(labelsize=FS, length=2)
    cb.set_label("days with fire (largest value in 2 × 2 km), grey: none", fontsize=FS)
    save(fig, "fig_study_area")


# ---------------------------------------------------------------- Fig. 2
def model_overview():
    BLUE, BLUE_F = "#3B6A9C", "#E1EAF4"
    ORANGE, ORANGE_F = "#A8662A", "#F7E8D8"
    RED, RED_F = "#9C2F33", "#F5E1E2"
    W, H = 17.7, 7.5                                         # cm
    fig = plt.figure(figsize=(W * CM, H * CM), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    def box(x, y, w, h, fc, ec, ls="-", lw=0.9):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, lw=lw, ls=ls))

    def text(x, y, s, size=FS, color=INK, ha="center", va="center", **kw):
        ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, linespacing=1.15, **kw)

    def arrow(x0, y0, x1, y1, color=INK):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, color=color, lw=0.9,
                                     shrinkA=0, shrinkB=0))

    # (a) what is read and what is forecast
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
    text((xD + xD3) / 2 + 0.05, 5.95, "fire detected on\nday $D$+1, $D$+2 or $D$+3?", color=RED)
    arrow(0.2, 5.0, 17.5, 5.0)
    for x, s in ((x144, "$D$ − 144 days"), (x14, "$D$ − 14 days"), (xD, "issue day $D$"), (xD3, "$D$ + 3")):
        ax.plot([x, x], [4.91, 5.09], color=INK, lw=0.8)
        text(x, 4.70, s)
    text(17.35, 4.70, "time", color=GREY)

    # (b) how it is processed
    text(0.15, 4.28, "(b) How the information is processed", FS_T, ha="left", fontweight="bold")
    for x0, x1, num, title in ((0.15, 4.35, "1", "Inputs"), (4.75, 10.1, "2", "Encoders (ConvLSTM)"),
                               (10.5, 17.55, "3", "Fusion and output")):
        box(x0, 0.1, x1 - x0, 3.9, "none", "#8A8A90", ls=(0, (3, 2)), lw=0.7)
        text(x0 + 0.18, 3.72, num, FS_T, ha="left", fontweight="bold")
        text(x0 + 0.5, 3.72, title, color=GREY, ha="left")
    box(0.35, 2.05, 3.8, 1.35, BLUE_F, BLUE)
    text(2.25, 3.07, "Fuel and moisture", color=BLUE, fontweight="bold")
    text(2.25, 2.55, "leaf area index,\nsoil moisture, rain")
    box(0.35, 0.3, 3.8, 1.55, ORANGE_F, ORANGE)
    text(2.25, 1.55, "Weather and fire", color=ORANGE, fontweight="bold")
    text(2.25, 0.86, "heat, dry air (VPD), wind,\nNDVI, recent fire, fire\nintensity, fuel age")
    for y, col, fc, name, steps in ((2.55, BLUE, BLUE_F, "Slow memory", "18 steps"),
                                    (0.95, ORANGE, ORANGE_F, "Fast memory", "14 steps")):
        text(5.05, y + 0.66, name, color=col, ha="left", fontweight="bold")
        text(9.85, y + 0.66, steps, color=GREY, ha="right")
        arrow(4.15, y, 5.05, y, col)
        for k, x in enumerate((5.05, 6.05, 7.05, 9.05)):
            box(x, y - 0.3, 0.62, 0.6, fc, col)
            if k < 2:
                arrow(x + 0.62, y, x + 1.0, y, col)
        arrow(7.67, y, 8.05, y, col)
        ax.plot([8.21, 8.36, 8.51], [y, y, y], "o", color=col, ms=1.8, mew=0)
        arrow(8.65, y, 9.05, y, col)
        arrow(9.67, y, 10.75, y, col)
    box(10.75, 0.55, 1.75, 2.75, "#EEEEEE", "#55555A")
    text(11.62, 2.35, "Combine", FS_T, fontweight="bold")
    text(11.62, 1.5, "slow summary\nadded to each\nfast step")
    z = np.load(os.path.join(HERE, "data", "architecture_patch_final.npz"), allow_pickle=True)
    pred = np.asarray(z["pred"], float)[0]
    land = np.isfinite(pred)
    pct = np.full(pred.shape, np.nan)
    pct[land] = np.argsort(np.argsort(pred[land])) / max(land.sum() - 1, 1)
    cmap = plt.get_cmap("YlOrRd").copy(); cmap.set_bad("#CFE0EC")
    x0m, y0m, side = 12.95, 0.55, 2.35
    ax.imshow(np.ma.masked_invalid(pct), cmap=cmap, vmin=0, vmax=1, extent=(x0m, x0m + side, y0m, y0m + side),
              interpolation="none", aspect="auto", zorder=2)
    box(x0m, y0m, side, side, "none", INK, lw=0.6)
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    arrow(12.5, 1.72, x0m, 1.72)
    text(x0m + side / 2, 3.17, "Risk score per 1 km pixel", fontweight="bold")
    text(x0m + side / 2, 0.32, "darker = higher risk", color=GREY)
    arrow(x0m + side, 1.72, 15.75, 1.72)
    box(15.75, 0.75, 1.65, 2.1, RED_F, RED)
    text(16.57, 2.45, "Flag", FS_T, RED, fontweight="bold")
    text(16.57, 1.55, "pixels above\none fixed\nthreshold\n(from 2019)")
    save(fig, "fig_model_overview")


# ---------------------------------------------------------------- Fig. 6
def area_flagged():
    OP = json.load(open(os.path.join(RUN, "operating_point_2020.json")))
    AB = json.load(open(os.path.join(RUN, "adaptive_budget_2020.json")))
    AR = json.load(open(os.path.join(RUN, "fine_bands_area_2020.json")))["area_for_recall"]
    series = [("SMOLDER, same area every day", ACCENT, "-", ("fixed", "causal_B")),
              ("Persistence, same area every day", GREY, "-", ("fixed", "persistence")),
              ("SMOLDER, one threshold for all days", ACCENT, (0, (5, 3)), ("adaptive", "SMOLDER")),
              ("Persistence, one threshold for all days", GREY, (0, (5, 3)), ("adaptive", "persistence"))]
    fig = plt.figure(figsize=(14.2 * CM, 7.8 * CM))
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
        axes[0].plot(100 * b["mean_share"], 100 * b["recall"], "o", ms=3.6, mfc="white", mec=col, mew=1.0, zorder=5)
        axes[1].plot(100 * b["mean_share"], b["fp_per_tp"], "o", ms=3.6, mfc="white", mec=col, mew=1.0, zorder=5)
    for tgt in (50, 75):
        axes[0].axhline(tgt, color=MUTED, lw=0.6, ls=":", zorder=1)
    handles = axes[0].get_legend_handles_labels()[0]
    handles += [Line2D([], [], marker="o", ms=3.6, mfc="white", mec=INK, mew=1.0, ls="none",
                       label="threshold chosen on 2019 (best F2)"),
                Line2D([], [], marker="D", ms=3.2, color=INK, ls="none",
                       label="area that catches 50 % and 75 % (one threshold)")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.4, handlelength=1.8, labelspacing=0.3)
    for ax, ylab, t in zip(axes, ("Fire caught (%)", "False alarms per fire pixel caught"), "ab"):
        ax.set_xscale("log"); ax.set_xlim(0.02, 20)
        ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10]); ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "3", "10"])
        ax.set_xlabel("Mean daily area flagged (% of land)"); ax.set_ylabel(ylab, labelpad=2)
        if t == "a":
            ax.set_ylim(0, 100)
        else:
            ax.set_yscale("log"); ax.set_ylim(1, 300)
            ax.set_yticks([1, 3, 10, 30, 100, 300]); ax.set_yticklabels(["1", "3", "10", "30", "100", "300"])
        style_axes(ax); ax.tick_params(labelsize=FS, length=2.5, width=0.6, pad=2); ax.minorticks_off()
        ax.text(-0.17, 1.03, f"({t})", transform=ax.transAxes, fontsize=FS_T, fontweight="bold", color=INK, va="bottom")
    save(fig, "fig_area_flagged")


# ---------------------------------------------------------------- Fig. 7
def events(chosen=None, name="fig_events", W=14.2, numbered=True):
    """Fig. 7 (default) and, with `chosen`, the supplement figures of four events."""
    chosen = chosen or EVENTS
    z = np.load(os.path.join(HERE, "data", "event_maps_2020_final.npz"))
    w = load_wind_cache()
    cmap = ListedColormap([OCEAN, LAND, RECENT, HIT, MISS, FALSE])
    gap, mid = 0.08, 0.30                                   # cm
    pw = 3.40 * W / 14.2
    mx = (W - 4 * pw - 2 * gap - mid) / 2
    head, foot, leg = 0.78, 0.46, 0.85
    H = 2 * (head + pw + foot) + leg
    fig = plt.figure(figsize=(W * CM, H * CM), facecolor="white")
    for i, (key, region) in enumerate(chosen):
        land, recent, y = z[key + "_land"], z[key + "_recent"], z[key + "_y"]
        r, c = divmod(i, 2)
        left = mx + c * (2 * pw + gap + mid)
        top = r * (head + pw + foot)
        d = datetime.date.fromisoformat(str(z[key + "_date"]))
        fig.text(left / W, 1 - (top + 0.04) / H, (f"({i + 1}) " if numbered else "") + f"{d.day} {d.strftime('%b')} {d.year}, {region}",
                 fontsize=FS, fontweight="bold", color=INK, ha="left", va="top")
        n_fire = int(y.sum())
        fig.text(left / W, 1 - (top + 0.38) / H, f"{n_fire:,} fire pixels in the next 3 days".replace(",", " "),
                 fontsize=FS, color=INK, ha="left", va="top")
        for j, (col, label) in enumerate((("persistence", "persistence"), ("full", "SMOLDER"))):
            ax = fig.add_axes([(left + j * (pw + gap)) / W, 1 - (top + head + pw) / H, pw / W, pw / H])
            flag = z[key + "_" + col]
            img = np.where(land, 1, 0)
            img = np.where(flag & ~y, 5, img)
            img = np.where(flag & y, 3, img)
            img = np.where(~flag & y, 4, img)
            img = np.where(recent & ~y, 2, img)
            ax.imshow(img, cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="none")
            ax.contour(land.astype(float), levels=[0.5], colors="#9A9AA0", linewidths=0.35)
            if w is not None and f"ev_{key}_u" in w:
                draw_wind_quiver(ax, land, w[f"ev_{key}_u"], w[f"ev_{key}_v"], w["ev_coords"],
                                 scale=48.0, width=0.0052, zorder=6)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#9A9AA0"); s.set_linewidth(0.5)
            share = 100 * (flag & y).sum() / max(n_fire, 1)
            txt = f"{share:.1f}" if share < 10 else f"{share:.0f}"
            ax.text(0.5, -0.04, f"{label}: {txt} % caught", transform=ax.transAxes, fontsize=FS, color=INK,
                    ha="center", va="top")
            if i == 0 and j == 0:
                ax.plot([8, 58], [180, 180], color=INK, lw=1.1, solid_capstyle="butt", zorder=9)
                ax.text(33, 175, "50 km", ha="center", va="bottom", fontsize=FS, color=INK, zorder=9,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.6))
    handles = [Patch(color=HIT, label="fire caught (flagged)"), Patch(color=MISS, label="fire missed (not flagged)"),
               Patch(color=FALSE, label="flagged, no fire"), Patch(color=RECENT, label="fire of the 3 days before"),
               wind_legend_handle("10 m wind")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=FS, handlelength=1.0,
               handletextpad=0.4, columnspacing=1.2, labelspacing=0.28, borderaxespad=0.1, bbox_to_anchor=(0.5, 0.005))
    save(fig, name)


def supplement_events():
    best = [("well0", "northern Queensland"), ("well1", "northern Queensland"),
            ("well2", "northern Northern Territory"), ("well3", "north-eastern Western Australia")]
    worst = [("poorly0", "northern Northern Territory"), ("poorly1", "northern Northern Territory"),
             ("poorly2", "south-western Western Australia"), ("poorly3", "north-eastern Western Australia")]
    events(best, "fig_S5_events_best", W=15.8, numbered=False)
    events(worst, "fig_S6_events_worst", W=15.8, numbered=False)


# ---------------------------------------------------------------- Fig. 8
def importance():
    E = json.load(open(os.path.join(RUN, "explain_2020_adaptive_f2.json")))
    G = E["groups"]
    names = sorted(G, key=lambda n: G[n]["retention"])
    labels = {"NDVI (fast branch)": "NDVI", "leaf area index (500 m)": "leaf area index"}
    disp = np.array([1 - G[n]["retention"] for n in names])
    drop = np.array([G[n]["ap_drop"] for n in names])
    err = np.array([max(np.std([1 - v for v in E["folds"][f]["groups"][n]["retention"]]) for f in ("time", "space"))
                    for n in names])
    fig = plt.figure(figsize=(14.2 * CM, 9.2 * CM))
    y = np.arange(len(names))[::-1]
    bottom, height = 0.175, 0.775
    a1 = fig.add_axes([0.235, bottom, 0.14, height]); a2 = fig.add_axes([0.40, bottom, 0.105, height], sharey=a1)
    a1.barh(y, disp, height=0.62, color=[ACCENT2 if n == "fire history" else ACCENT for n in names], zorder=3)
    a1.errorbar(disp, y, xerr=err, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5, zorder=4)
    a1.set_xscale("log"); a1.set_xlim(0.008, 1.3)
    a1.set_xticks([0.01, 0.1, 1]); a1.set_xticklabels(["1", "10", "100"]); a1.minorticks_off()
    a1.set_yticks(y); a1.set_yticklabels([labels.get(n, n) for n in names])
    a1.set_xlabel("Flagged pixels\nno longer\nflagged (%)")
    a2.barh(y, 100 * drop, height=0.62, color=[ACCENT2 if n == "fire history" else LIGHT_BLUE for n in names], zorder=3)
    a2.set_xlim(-2, 100 * drop.max() * 1.15); a2.set_xticks([0, 50])
    a2.set_xlabel("Relative\nfall of\nAUC-PR (%)")
    a2.axvline(0, color=INK, lw=0.5)
    for ax in (a1, a2):
        style_axes(ax, grid_y=False)
        ax.tick_params(labelsize=FS, length=2.5, width=0.6, pad=2)
    a2.tick_params(labelleft=False)
    a1.set_ylim(-0.5, len(names) - 0.5)
    cmap = LinearSegmentedColormap.from_list("imp", [PANEL_BG, "#FFE9A8", "#FFAB3D", "#E8452C", "#8B0000"])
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
        ax.text(0.0, 1.012, f"({tag})", transform=ax.transAxes, fontsize=FS_T, fontweight="bold", color=INK)
    fig.text(0.012, 0.962, "(a)", fontsize=FS_T, fontweight="bold", color=INK)
    save(fig, "fig_importance")


# ---------------------------------------------------------------- Fig. B1
def distance_bands():
    fb = json.load(open(os.path.join(RUN, "fine_bands_area_2020.json")))["fine_bands"]
    share = fb["fire_share"]
    labels = ["0 km (burned itself)", "up to 1 km", "1 to 2 km", "2 to 3 km", "3 to 5 km", "5 to 10 km",
              "10 to 25 km", "more than 25 km"]
    fig = plt.figure(figsize=(8.5 * CM, 7.4 * CM))
    ax = fig.add_axes([0.385, 0.115, 0.595, 0.745])
    y = np.arange(len(labels))[::-1]
    h = 0.4
    for j, (lab, col, key) in enumerate((("Persistence", GREY, "persistence"), ("SMOLDER", ACCENT, "SMOLDER"))):
        src = fb[key]
        v = np.array([100 * r for r in src["recall"]])
        yy = y + (0.5 - j) * h
        ax.barh(yy, v, h * 0.92, color=col, zorder=3,
                label=f"{lab} ({100 * src['mean_share_flagged']:.3f} % of land per day)")
        for yi, vi in zip(yy, v):
            if vi > 0:
                ax.text(vi + 1.5, yi, f"{vi:.1f}" if vi < 10 else f"{vi:.0f}", ha="left", va="center",
                        fontsize=FS, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{lab} ({100 * s:.1f} %)" for lab, s in zip(labels, share)])
    ax.set_xlim(0, 116); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Fire caught (%)", labelpad=1)
    style_axes(ax, grid_y=False)
    ax.tick_params(labelsize=FS, length=2.5, width=0.6, pad=2)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.62, 1.01), ncol=1, frameon=False, handlelength=1.0, borderaxespad=0)
    save(fig, "fig_distance_bands")


ALL = {"supplement_events": supplement_events, "fig_study_area": study_area, "fig_model_overview": model_overview, "fig_area_flagged": area_flagged,
       "fig_events": events, "fig_importance": importance, "fig_distance_bands": distance_bands}

if __name__ == "__main__":
    for name in (sys.argv[1:] or ALL):
        ALL[name]()
