"""Zoomed-in 2019 fire events: where SMOLDER works exceptionally well, and
where it does not -- SMOLDER and the persistence baseline side by side at the
same national alert budget.

Flagging: with THRESHOLDS_FROM=<adaptive_budget_2019.json> every ranking flags
the pixels above its own best-F2 score threshold of 2019 (THRESHOLD_CRIT, default
f2), the same threshold on every day, so the flagged area follows the day's
fire situation (the rule of smolder.evaluation.adaptive_budget). Without it,
every ranking flags its national top BUDGET (default 0.13 %) of land per day.
For each 192 x 192 km window and day the hits, false alarms and misses of
every ranking are counted; events are then chosen from fire-active windows
(>= MIN_FIRE target fire pixels):
  well     highest F2 of SMOLDER above persistence, SMOLDER F2 >= 0.5
  poorly   lowest SMOLDER F2 (<= 0.25), most target fire first
with at most one event per 30 days and 300 km, so each row is a different fire.

Two steps:
  python make_event_maps.py --compute   needs data + score files (SMOLDER_DATA);
                                        writes data/event_maps_2019.npz
  python make_event_maps.py             plots from that cached file only
  python make_event_maps.py --table     per-event numbers, fixed and adaptive area
                                        (results/experiments/smolder/event_maps_2019.json)
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from style_smolder import INK
from wind_overlay import draw_wind_quiver, load_wind_cache, wind_legend_handle

HERE = os.path.dirname(os.path.abspath(__file__))
YEAR = int(os.environ.get("YEAR", 2019))
CACHE = os.environ.get("EVENT_CACHE", os.path.join(HERE, "data", f"event_maps_{YEAR}.npz"))
FIG_OUT = os.environ.get("FIG_OUT", HERE)
OUTS = {"well": os.path.join(FIG_OUT, f"fig_events_well_{YEAR}_v2.png"),
        "poorly": os.path.join(FIG_OUT, f"fig_events_poorly_{YEAR}_v2.png")}
LON0, LAT0, PX = 112.904998779, -9.005000113999998, 0.01
BUDGET = float(os.environ.get("BUDGET", 0.0013))
THRESHOLDS_FROM = os.environ.get("THRESHOLDS_FROM")
THRESHOLD_CRIT = os.environ.get("THRESHOLD_CRIT", "f2")
NAME_IN_AB = {"persistence": "persistence", "full": "SMOLDER"}     # names in adaptive_budget json
BLOCK, WIN = 64, 3                        # windows of 3 x 3 blocks = 192 px, stride 64 px
MIN_FIRE = 400
N_EV = int(os.environ.get("N_EV", 4))          # events per kind (the first 4 do not change with more)
SEP_DAYS, SEP_PX = 30, 300
RANKINGS = ["persistence", "full"]
TITLES = {"persistence": "Persistence", "full": "SMOLDER"}
SCORE_DIR = "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/experiments_scores"
SCORES = {"full": os.environ.get("EVENT_SCORES", f"{SCORE_DIR}/full_model_seed123_{YEAR}.npy")}

OCEAN = "#FFFFFF"
LAND = "#ECECEE"
RECENT = "#505055"          # fire on days D-2..D (what persistence knows)
HIT = "#33BD80"             # fire in the next 3 days inside the flagged area (caught)
MISS = "#A60E00"            # fire in the next 3 days, not flagged (missed)
FALSE = "#E8710A"           # flagged, no fire followed (false alarm)
# Shades chosen for deuteranopia and protanopia: CIEDE2000 between green and red is 29
# (deuteranopia) and 45 (protanopia simulation, Machado et al. 2009, severity 1), and every
# pair of the map colours is >= 17.7 in both views (figures/cvd_palette_check.py writes
# results/experiments/smolder/causal_b_50ep_seed123/test_2020/event_map_colours_cvd.json).
# `python make_event_maps.py --cvd` writes the simulated views next to the figures.
G = {}


# ------------------------------------------------------------------ compute
def _init():
    from smolder.data.io import daily_cube, open_zarr_root
    g = open_zarr_root(daily_cube(YEAR))
    G["y"] = g["y_fire_3d"]
    G["land"] = np.asarray(g["landmask"][...]) > 0
    G["scores"] = {n: np.load(p, mmap_mode="r") for n, p in SCORES.items()}
    if THRESHOLDS_FROM:
        import json
        ab = json.load(open(THRESHOLDS_FROM))["adaptive_best"]
        G["thr"] = {n: ab[NAME_IN_AB[n]][THRESHOLD_CRIT]["threshold"] for n in RANKINGS}


def _transform(n, s):
    """Score scale of adaptive_budget.py: logit for SMOLDER, -log(1 + distance)
    for persistence (whose score is -(distance + jitter))."""
    s = s.astype(np.float64)
    if n == "persistence":
        return -np.log1p(-s)
    s = np.clip(s, 1e-7, 1 - 1e-7)
    return np.log(s / (1 - s))


def _maps(D, row):
    """Target, recent fire, distance to it, and each ranking's flagged map for day D."""
    from scipy import ndimage
    from smolder.evaluation.evaluate_persistence import persistence_score
    land = G["land"]
    y = (np.asarray(G["y"][D]) > 0) & land
    recent = (np.asarray(G["y"][D - 3]) > 0) & land
    sb, d = persistence_score(recent, np.random.default_rng([0, D]))
    flags = {}
    for n in RANKINGS:
        s = sb[land] if n == "persistence" else np.asarray(G["scores"][n][row], np.float32)
        f = np.zeros(land.shape, bool)
        if THRESHOLDS_FROM:
            f[land] = _transform(n, s) >= G["thr"][n]
        else:
            k = max(1, int(round(BUDGET * s.size)))
            f[land] = s >= np.partition(s, s.size - k)[s.size - k]
        flags[n] = f
    prob = np.full(land.shape, np.nan, np.float32)
    prob[land] = np.asarray(G["scores"]["full"][row], np.float32)
    return y, recent, d, flags, prob


def _blocks(a):
    H, W = (a.shape[0] // BLOCK) * BLOCK, (a.shape[1] // BLOCK) * BLOCK
    return a[:H, :W].reshape(H // BLOCK, BLOCK, W // BLOCK, BLOCK).sum(axis=(1, 3))


def _day(args):
    D, row = args
    y, recent, d, flags, _ = _maps(D, row)
    out = {"fire": _blocks(y), "far": _blocks(y & (d > 10))}
    for n, f in flags.items():
        out[f"hit_{n}"] = _blocks(f & y)
        out[f"fa_{n}"] = _blocks(f & ~y)
    return D, row, out


def _win(b):
    """Sum over WIN x WIN blocks for every window position."""
    from numpy.lib.stride_tricks import sliding_window_view
    return sliding_window_view(b, (WIN, WIN)).sum(axis=(-1, -2))


def _f2(h, fa, fire):
    rec = h / np.maximum(fire, 1)
    prec = h / np.maximum(h + fa, 1)
    return np.where(h > 0, 5 * prec * rec / np.maximum(4 * prec + rec, 1e-9), 0.0)


def compute():
    from multiprocessing import Pool
    sys.path.insert(0, os.path.dirname(HERE))
    from smolder.data.io import daily_cube, open_zarr_root
    days = np.load(SCORES["full"] + ".days.npy")
    times = list(open_zarr_root(daily_cube(YEAR)).attrs["time"])
    with Pool(int(os.environ.get("WORKERS", 24)), initializer=_init) as pool:
        res = list(pool.imap(_day, [(int(D), i) for i, D in enumerate(days)], chunksize=2))
    cand = []                                  # (kind, sort key, D, row, wy, wx, stats)
    allw = []                                  # every fire-active window: F2 of SMOLDER and persistence, fire
    for D, row, b in res:
        w = {k: _win(v) for k, v in b.items()}
        fire = w["fire"]
        f2 = {n: _f2(w[f"hit_{n}"], w[f"fa_{n}"], fire) for n in RANKINGS}
        ok = fire >= MIN_FIRE
        for wy, wx in zip(*np.nonzero(ok)):
            st = dict(fire=int(fire[wy, wx]), far=int(w["far"][wy, wx]),
                      **{f"f2_{n}": float(f2[n][wy, wx]) for n in RANKINGS},
                      **{f"hit_{n}": int(w[f"hit_{n}"][wy, wx]) for n in RANKINGS},
                      **{f"fa_{n}": int(w[f"fa_{n}"][wy, wx]) for n in RANKINGS})
            allw.append((st["f2_full"], st["f2_persistence"], st["fire"]))
            if st["f2_full"] >= 0.5:
                cand.append(("well", st["f2_full"] - st["f2_persistence"], D, row, wy, wx, st))
            if st["f2_full"] <= 0.25:
                cand.append(("poorly", st["fire"], D, row, wy, wx, st))
    # how the chosen events sit among all fire-active windows (overlapping 192 px windows, stride 64 px)
    a = np.array(allw)
    summary = dict(year=YEAR, min_fire=MIN_FIRE, window_px=WIN * BLOCK, stride_px=BLOCK, n_windows=int(len(a)),
                   share_smolder_f2_higher=float((a[:, 0] > a[:, 1]).mean()),
                   share_equal=float((a[:, 0] == a[:, 1]).mean()),
                   f2_median_smolder=float(np.median(a[:, 0])), f2_median_persistence=float(np.median(a[:, 1])),
                   f2_quartiles_smolder=np.percentile(a[:, 0], [25, 75]).tolist(),
                   f2_quartiles_persistence=np.percentile(a[:, 1], [25, 75]).tolist(),
                   share_smolder_f2_ge_0_5=float((a[:, 0] >= 0.5).mean()),
                   share_smolder_f2_le_0_25=float((a[:, 0] <= 0.25).mean()))
    import json
    res_dir = os.environ.get("EVENT_RES", os.path.join(HERE, "..", "results", "experiments", "smolder"))
    json.dump(summary, open(os.path.join(res_dir, f"event_windows_summary_{YEAR}.json"), "w"), indent=1)
    print("windows:", summary, flush=True)
    chosen = {"well": [], "poorly": []}
    for kind in chosen:
        for c in sorted([c for c in cand if c[0] == kind], key=lambda c: -c[1]):
            y0, x0 = c[4] * BLOCK, c[5] * BLOCK
            if all(abs(c[2] - o[2]) >= SEP_DAYS or max(abs(y0 - o[4] * BLOCK), abs(x0 - o[5] * BLOCK)) >= SEP_PX
                   for o in chosen[kind]):
                chosen[kind].append(c)
            if len(chosen[kind]) == N_EV:
                break
    _init()
    out = {}
    S = WIN * BLOCK
    for kind, evs in chosen.items():
        for i, (_, key, D, row, wy, wx, st) in enumerate(evs):
            y, recent, d, flags, prob = _maps(D, row)
            y0, x0 = wy * BLOCK, wx * BLOCK
            sl = (slice(y0, y0 + S), slice(x0, x0 + S))
            p = f"{kind}{i}_"
            out[p + "y"], out[p + "recent"], out[p + "land"] = y[sl], recent[sl], G["land"][sl]
            out[p + "prob"] = prob[sl]
            for n in RANKINGS:
                out[p + n] = flags[n][sl]
            out[p + "meta"] = np.array([D, y0, x0, key])
            out[p + "date"] = np.array(str(times[D])[:10])
            out[p + "stats"] = np.array(str(st))
            print(kind, i, str(times[D])[:10], y0, x0, st, flush=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez_compressed(CACHE, **out)
    print("wrote", CACHE)


# --------------------------------------------------------------------- plot
def _rgb(land, recent, y, flag):
    """Category map: 0 ocean, 1 land, 2 recent fire, 3 caught, 4 missed, 5 false alarm.
    Draw order: false alarms, then caught and missed target fire, then the fire of
    the 3 days before on top, except where fire also burns in the target window
    (a pixel that burned before and after is grey only if it did not burn in the
    target window)."""
    c = np.where(land, 1, 0)
    c = np.where(flag & ~y, 5, c)
    c = np.where(flag & y, 3, c)
    c = np.where(~flag & y, 4, c)
    c = np.where(recent & ~y, 2, c)
    return c


# region lookup from the window centre, no internet: states and territories by
# longitude / latitude boxes (the VIC / NSW border follows the Murray, roughly)
_STATES = {  # name: (lat_min, lat_max, lon_min, lon_max) for the N/S/E/W qualifier
    "Western Australia": (-35.1, -13.7, 112.9, 129.0), "Northern Territory": (-26.0, -10.9, 129.0, 138.0),
    "South Australia": (-38.1, -26.0, 129.0, 141.0), "Queensland": (-29.2, -10.7, 138.0, 153.6),
    "New South Wales": (-37.5, -28.2, 141.0, 153.6), "Victoria": (-39.2, -34.0, 141.0, 150.0),
    "Tasmania": (-43.7, -39.5, 144.6, 148.4)}
_MURRAY = ([141.0, 143.5, 145.0, 147.0, 148.0, 149.0, 150.0], [-34.0, -35.1, -35.9, -36.0, -36.5, -37.0, -37.5])


def region_name(lat, lon):
    if lat < -39.5 and lon > 143.5:
        st = "Tasmania"
    elif lon < 129:
        st = "Western Australia"
    elif lon < 138:
        st = "Northern Territory" if lat > -26 else "South Australia"
    elif lon < 141:
        st = "Queensland" if lat > -26 else "South Australia"
    elif lat > -29:
        st = "Queensland"
    else:
        st = "Victoria" if lat < np.interp(lon, *_MURRAY) else "New South Wales"
    la0, la1, lo0, lo1 = _STATES[st]
    fy, fx = (lat - la0) / (la1 - la0), (lon - lo0) / (lo1 - lo0)
    v = "N" if fy >= 0.6 else "S" if fy <= 0.4 else ""
    h = "E" if fx >= 0.75 else "W" if fx <= 0.25 else ""
    return f"{v}{h} {st}" if v or h else f"Central {st}"


def plot():
    import datetime
    from matplotlib.patches import Patch
    z = np.load(CACHE)
    w = load_wind_cache() if YEAR == 2020 else None
    cmap = ListedColormap([OCEAN, LAND, RECENT, HIT, MISS, FALSE])
    S = WIN * BLOCK
    CM = 1 / 2.54
    W = 13.0 * CM                                   # final width 13 cm (370 pt)
    mx, gap_in, gap_pair = 0.05, 0.035, 0.13        # margins and gaps in inches
    pw = (W - 2 * mx - 2 * gap_in - gap_pair) / 4   # panel width = height
    lab_h, num_h, top_h, leg_h = 0.27, 0.19, 0.33, 0.42
    # EVENT_OFFSET=4 EVENT_KINDS=well plots the events ranked 5 to 8 (cache with 8 events per kind)
    off = int(os.environ.get("EVENT_OFFSET", 0))
    kinds = os.environ.get("EVENT_KINDS", "well,poorly").split(",")
    for kind, out in OUTS.items():
        if kind not in kinds:
            continue
        if off:
            out = out.replace(f"_{kind}_", f"_{kind}_more_")
        n = min(int(os.environ.get("N_PLOT", 4)),
                sum(1 for k in z.files if k.startswith(kind) and k.endswith("_meta")) - off)
        rows = (n + 1) // 2
        H = top_h + rows * (lab_h + pw + num_h) + leg_h
        fig = plt.figure(figsize=(W, H), facecolor="white")
        for i in range(n):
            p = f"{kind}{i + off}_"
            D, y0, x0, _ = z[p + "meta"]
            land, recent, y = z[p + "land"], z[p + "recent"], z[p + "y"]
            lat = LAT0 - (y0 + S / 2) * PX
            lon = LON0 + (x0 + S / 2) * PX
            n_fire = int(y.sum())
            r, c = divmod(i, 2)
            left = mx + c * (2 * pw + gap_in + gap_pair)
            ytop = top_h + r * (lab_h + pw + num_h)
            d = datetime.date.fromisoformat(str(z[p + "date"]))
            fig.text(left / W, 1 - (ytop + 0.02) / H,
                     f"{d.day} {d.strftime('%b')} {d.year}, {region_name(lat, lon)}",
                     fontsize=7.5, fontweight="bold", color=INK, ha="left", va="top")
            fig.text(left / W, 1 - (ytop + 0.135) / H, f"{n_fire:,} fire pixels in the next 3 days",
                     fontsize=7, color=INK, ha="left", va="top")
            for j, col in enumerate(RANKINGS):
                lx = left + j * (pw + gap_in)
                ax = fig.add_axes([lx / W, 1 - (ytop + lab_h + pw) / H, pw / W, pw / H])
                flag = z[p + col]
                ax.imshow(_rgb(land, recent, y, flag), cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest")
                ax.contour(land.astype(float), levels=[0.5], colors="#9A9AA0", linewidths=0.35)
                ev_k = f"ev_{kind}{i + off}"
                if w is not None and f"{ev_k}_u" in w:
                    draw_wind_quiver(ax, land, w[f"{ev_k}_u"], w[f"{ev_k}_v"], w["ev_coords"],
                                     scale=48.0, width=0.0052, zorder=6)
                ax.set_xticks([]); ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_color("#9A9AA0"); s.set_linewidth(0.4)
                if i < 2:                                 # column titles once, at the very top
                    fig.text((lx + pw / 2) / W, 1 - (top_h - 0.02) / H,
                             "Persistence\n(rule of thumb)" if col == "persistence" else "SMOLDER",
                             fontsize=7.5, fontweight="bold", color=INK, ha="center", va="bottom",
                             linespacing=1.1)
                hit = int((flag & y).sum())
                ax.text(0.5, -0.035, f"{100 * hit / max(n_fire, 1):.0f} % caught", transform=ax.transAxes,
                        fontsize=10, fontweight="bold", color=INK, ha="center", va="top")
                if i == 0 and j == 0:                     # one scale bar, first panel only
                    ax.plot([8, 8 + 50], [S - 12, S - 12], color=INK, lw=1.1, solid_capstyle="butt", zorder=9)
                    ax.text(8 + 25, S - 16, "50 km", ha="center", va="bottom", fontsize=7, color=INK, zorder=9,
                            bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.8))
        handles = [Patch(color=HIT, label="fire caught (flagged)"), Patch(color=MISS, label="fire missed (not flagged)"),
                   Patch(color=FALSE, label="flagged, no fire"), Patch(color=RECENT, label="fire in the 3 days before"),
                   wind_legend_handle("10 m wind")]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=7, handlelength=0.9,
                   handleheight=0.9, handletextpad=0.4, columnspacing=1.2, labelspacing=0.28, borderaxespad=0.1,
                   bbox_to_anchor=(0.5, 0.005))
        for ext in ("png", "pdf"):
            fig.savefig(out.replace(".png", f".{ext}"), dpi=300, facecolor="white")
        plt.close(fig)
        print("wrote", out, f"({W / CM:.1f} x {H / CM:.1f} cm)")


def cvd_check():
    """Deuteranopia / protanopia views of each figure (Machado et al. 2009, severity 1)
    and the CIEDE2000 distances between the category colours."""
    from PIL import Image
    M = {"deuteranopia": np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
         "protanopia": np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]])}
    for kind, out in OUTS.items():
        im = np.asarray(Image.open(out).convert("RGB")) / 255.0
        lin = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
        for name, m in M.items():
            s = np.clip(lin @ m.T, 0, 1)
            s = np.where(s <= 0.0031308, s * 12.92, 1.055 * s ** (1 / 2.4) - 0.055)
            Image.fromarray((s * 255 + 0.5).astype(np.uint8)).save(out.replace(".png", f"_{name}.png"))
            print("wrote", out.replace(".png", f"_{name}.png"))


def event_table():
    """Per event: fire caught and false alarms of each ranking at the fixed
    0.13 % and of SMOLDER with the adaptive threshold of the same mean area
    (results/experiments/smolder/adaptive_budget_2019.json); written next to
    that file as event_maps_2019.json."""
    import json
    res = os.environ.get("EVENT_RES", os.path.join(HERE, "..", "results", "experiments", "smolder"))
    z = np.load(CACHE)
    if THRESHOLDS_FROM:                       # the cached flags already use the 2019 thresholds
        ab = json.load(open(THRESHOLDS_FROM))["adaptive_best"]
        thr = None
        out = dict(flagging=f"best-{THRESHOLD_CRIT} thresholds of {THRESHOLDS_FROM}",
                   thresholds={n_: ab[NAME_IN_AB[n_]][THRESHOLD_CRIT]["threshold"] for n_ in RANKINGS}, events={})
    else:
        thr = json.load(open(os.path.join(res, f"adaptive_budget_{YEAR}.json")))["adaptive"]["SMOLDER"][str(BUDGET)]["threshold"]
        out = dict(budget=BUDGET, adaptive_logit_threshold=thr, events={})
    for kind in OUTS:
        n = sum(1 for k in z.files if k.startswith(kind) and k.endswith("_meta"))
        for i in range(n):
            p = f"{kind}{i}_"
            y, land = z[p + "y"], z[p + "land"]
            pr = np.clip(z[p + "prob"].astype(np.float64), 1e-7, 1 - 1e-7)
            flags = {n_: z[p + n_] for n_ in RANKINGS}
            if thr is not None:
                flags["full_adaptive"] = (np.log(pr / (1 - pr)) >= thr) & land
            out["events"][f"{kind} {i + 1}"] = dict(date=str(z[p + "date"]), fire_px=int(y.sum()), **{
                n_: dict(caught=float((f & y).sum() / max(y.sum(), 1)), false_alarms=int((f & ~y).sum()))
                for n_, f in flags.items()})
    path = os.path.join(res, f"event_maps_{YEAR}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    if "--compute" in sys.argv:
        compute()
    elif "--table" in sys.argv:
        event_table()
    elif "--cvd" in sys.argv:
        cvd_check()
    else:
        plot()
