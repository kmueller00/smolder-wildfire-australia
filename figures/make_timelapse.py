"""Multi-day wildfire risk evolution timelapse from stored 2020 predictions.

Shows how SMOLDER's next-3-day wildfire risk develops across 20 consecutive issue
days (2020-11-12 to 2020-12-01) over a 224 x 224 km window in northern
Queensland (centered on Fig. 7 event well 1, 2020-11-21), clustering around
active detections and flagging spreading fronts ahead of persistence.

Strictly read-only on already-stored 2020 scores; no model is run or re-scored.

Usage:
  # Step 1 (once, requires cube and score arrays via $SMOLDER_DATA):
  SMOLDER_DATA=/path/to/firecastnet python figures/make_timelapse.py --cache

  # Step 2 (renders from cached figures/data/timelapse_2020.npz only):
  python figures/make_timelapse.py
"""
import argparse
import io
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

from style_smolder import ACCENT, ACCENT2, INK, MUTED, PANEL_BG, style_axes  # noqa: E402

CACHE = os.environ.get("TIMELAPSE_CACHE", os.path.join(HERE, "data", "timelapse_2020.npz"))
DEFAULT_SCORES = os.path.join(
    os.environ.get("SMOLDER_DATA", os.path.join(REPO, "..", "firecastnet")),
    "experiments_scores",
    "causal_b_50ep_seed123_2020.npy",
)
AB_2019 = os.path.join(
    REPO, "results", "experiments", "final", "causal_b_50ep_seed123", "adaptive_budget_2019.json"
)

# 224 x 224 px window centered on well 1 (y0=768, x0=3072, size=192 -> center 864, 3168)
WY0, WX0, SIZE = 752, 3056, 224
D_START, D_END = 316, 335  # 20 consecutive issue days: 2020-11-12 .. 2020-12-01

# Paper CVD-safe outcome palette (cvd_palette_check.py)
OCEAN = "#FFFFFF"
LAND = "#ECECEE"
RECENT = "#505055"
HIT = "#33BD80"
MISS = "#A60E00"
FALSE = "#E8710A"

# Sequential fire-risk colormap anchored near the 0.29 loss floor up to 0.95
RISK_CMAP = LinearSegmentedColormap.from_list(
    "smolder_risk",
    [
        (0.00, "#F4F2EC"),  # background floor (~0.29)
        (0.22, "#F9DF9B"),  # ~0.43 warm elevation
        (0.44, "#F28E2B"),  # ~0.58 near 2019 best-F2 alert threshold
        (0.72, "#D63A17"),  # ~0.77 high risk
        (1.00, "#700002"),  # ~0.95 extreme core
    ],
)
RISK_MIN, RISK_MAX = 0.29, 0.95
OUTCOME_CMAP = ListedColormap([OCEAN, LAND, RECENT, HIT, MISS, FALSE])
LON0, LAT0, PXLON, PXLAT = 112.904998779, -9.005000113999998, 0.009997566018978103, 0.009997121616580312


def build_cache(scores_path=DEFAULT_SCORES, cache_path=CACHE):
    """Extract read-only 20-day slice of stored 2020 predictions and VIIRS fire."""
    from scipy.ndimage import distance_transform_edt
    from smolder.data.io import daily_cube, open_zarr_root

    g = open_zarr_root(daily_cube(2020))
    land = np.asarray(g["landmask"][...]) > 0
    y_arr = g["y_fire_3d"]
    times = [str(t)[:10] for t in g.attrs["time"]]

    scores = np.load(scores_path, mmap_mode="r")
    days_all = np.load(scores_path + ".days.npy")
    day_to_row = {int(d): i for i, d in enumerate(days_all)}

    ab = json.load(open(AB_2019))["adaptive_best"]
    thr_logit = float(ab["SMOLDER"]["f2"]["threshold"])
    thr_prob = float(1.0 / (1.0 + np.exp(-thr_logit)))

    sl = (slice(WY0, WY0 + SIZE), slice(WX0, WX0 + SIZE))
    wland = land[sl]
    land_idx = np.full(land.shape, -1, dtype=np.int64)
    land_idx[land] = np.arange(int(land.sum()))
    flat_idx = land_idx[sl][wland]

    issue_days = np.arange(D_START, D_END + 1, dtype=np.int32)
    n_days = len(issue_days)
    prob = np.full((n_days, SIZE, SIZE), np.nan, dtype=np.float32)
    recent = np.zeros((n_days, SIZE, SIZE), dtype=bool)
    target = np.zeros((n_days, SIZE, SIZE), dtype=bool)
    pflag = np.zeros((n_days, SIZE, SIZE), dtype=bool)
    dates = []

    for k, D in enumerate(issue_days):
        row = day_to_row[int(D)]
        frame = np.full((SIZE, SIZE), np.nan, dtype=np.float32)
        frame[wland] = scores[row, flat_idx]
        prob[k] = frame
        rec = (np.asarray(y_arr[int(D) - 3][sl]) > 0) & wland
        yt = (np.asarray(y_arr[int(D)][sl]) > 0) & wland
        dist = distance_transform_edt(~rec) if rec.any() else np.full((SIZE, SIZE), 9999.0)
        recent[k] = rec
        target[k] = yt
        pflag[k] = (dist <= 1.9993) & wland
        dates.append(times[int(D)])

    # Save downsampled continent mask for the locator inset
    land_overview = land[::16, ::16]
    H_full, W_full = land.shape
    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    np.savez_compressed(
        cache_path,
        prob=prob.astype(np.float16),
        recent=recent,
        y=target,
        pflag=pflag,
        land=wland,
        land_overview=land_overview,
        win_box=np.array([WY0, WY0 + SIZE, WX0, WX0 + SIZE, H_full, W_full], dtype=np.int32),
        dates=np.array(dates),
        days=issue_days,
        thr_prob=np.float32(thr_prob),
        thr_logit=np.float32(thr_logit),
        p_floor=np.float32(0.29),
    )
    print(f"wrote cache {cache_path} ({os.path.getsize(cache_path) / 1024:.1f} KB)", flush=True)


def _outcome_grid(land, recent, y, sflag):
    c = np.where(land, 1, 0)
    c = np.where(sflag & ~y, 5, c)
    c = np.where(sflag & y, 3, c)
    c = np.where(~sflag & y, 4, c)
    c = np.where(recent & ~y, 2, c)
    return c


def _draw_scale_bar(ax, px_len=50, label="50 km"):
    x0, y0 = 14, SIZE - 14
    ax.plot([x0, x0 + px_len], [y0, y0], color="#1A202C", lw=2.4, solid_capstyle="butt", zorder=8)
    ax.text(
        x0 + px_len / 2, y0 - 6, label, color="#1A202C", fontsize=8.5,
        fontweight="bold", ha="center", va="bottom", zorder=8,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.78),
    )


def _render_frame(data, idx, series_stats):
    """Render one 1280 x 720 RGB uint8 frame for day index idx."""
    dates = [str(d) for d in data["dates"]]
    date_str = dates[idx]
    prob = data["prob"][idx].astype(np.float32)
    recent = data["recent"][idx]
    y = data["y"][idx]
    pflag = data["pflag"][idx]
    land = data["land"]
    thr_prob = float(data["thr_prob"])
    sflag = (prob >= thr_prob) & land

    n_rec = int(recent.sum())
    n_fire = int(y.sum())
    n_sflag = int(sflag.sum())
    n_hits = int((sflag & y).sum())
    s_catch = 100.0 * n_hits / n_fire if n_fire else 0.0
    p_catch = 100.0 * int((pflag & y).sum()) / n_fire if n_fire else 0.0
    flag_pct = 100.0 * n_sflag / float(land.sum())

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="#FFFFFF")

    # ---- Header bar
    fig.text(
        0.045, 0.946, "SMOLDER 2020 Multi-Day Wildfire Risk Evolution",
        fontsize=14.5, fontweight="bold", color=INK, va="center",
    )
    lat_c = LAT0 - (WY0 + SIZE / 2) * PXLAT
    lon_c = LON0 + (WX0 + SIZE / 2) * PXLON
    fig.text(
        0.045, 0.908,
        f"Northern Queensland ({abs(lat_c):.1f} S, {lon_c:.1f} E; 224 x 224 px, 1 km grid)  |  "
        f"Alert threshold: 2019 best-F2 (p >= {thr_prob:.2f})",
        fontsize=9.5, color="#4A5568", va="center",
    )
    day_col = "#A60E00" if n_fire >= 200 else ACCENT
    fig.text(
        0.968, 0.930, f"Issue Day: {date_str}   (Day {idx + 1} / {len(dates)})",
        fontsize=12.5, fontweight="bold", color="white", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.38", facecolor=day_col, edgecolor="none"),
    )

    # ---- Left panel (a): continuous predicted risk + alert contour + burning fire
    ax_a = fig.add_axes([0.042, 0.255, 0.325, 0.578])
    risk_masked = np.ma.masked_where(~land, prob)
    cmap_a = RISK_CMAP.copy()
    cmap_a.set_bad(OCEAN)
    im_a = ax_a.imshow(risk_masked, cmap=cmap_a, vmin=RISK_MIN, vmax=RISK_MAX, interpolation="nearest")
    if sflag.any():
        ax_a.contour(sflag.astype(float), levels=[0.5], colors=["#0D6E6E"], linewidths=[1.15], zorder=5)
    # Overlay burning pixels (D-2..D) cleanly in dark charcoal
    rr, rc = np.nonzero(recent)
    if rr.size:
        overlay = np.zeros((SIZE, SIZE, 4), dtype=np.float32)
        overlay[rr, rc] = [0.11, 0.12, 0.15, 0.92]
        ax_a.imshow(overlay, interpolation="nearest", zorder=6)
    ax_a.set_title("(a) Predicted fire risk score & active fire (D-2..D)", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=6)
    ax_a.set_xticks([]); ax_a.set_yticks([])
    for sp in ax_a.spines.values():
        sp.set_color("#8C8C90"); sp.set_linewidth(0.8)
    _draw_scale_bar(ax_a)

    # Colorbar for panel (a)
    cax = fig.add_axes([0.378, 0.285, 0.012, 0.52])
    cb = fig.colorbar(im_a, cax=cax)
    cb.set_ticks([0.29, 0.45, thr_prob, 0.75, 0.95])
    cb.set_ticklabels(["0.29\n(floor)", "0.45", f"{thr_prob:.2f}\n(alert)", "0.75", "0.95"])
    cb.ax.tick_params(labelsize=8.2, color=INK, pad=3)
    cb.set_label("Next-3-day fire risk score (p)", fontsize=9.0, color=INK, labelpad=6)

    # ---- Right panel (b): D+1..D+3 forecast outcome map (CVD-safe)
    ax_b = fig.add_axes([0.468, 0.255, 0.325, 0.578])
    cat = _outcome_grid(land, recent, y, sflag)
    ax_b.imshow(cat, cmap=OUTCOME_CMAP, vmin=-0.5, vmax=5.5, interpolation="nearest")
    ax_b.set_title("(b) Next-3-day outcome (days D+1..D+3)", fontsize=10.5, fontweight="bold", color=INK, loc="left", pad=6)
    ax_b.set_xticks([]); ax_b.set_yticks([])
    for sp in ax_b.spines.values():
        sp.set_color("#8C8C90"); sp.set_linewidth(0.8)
    _draw_scale_bar(ax_b)

    # ---- Right sidebar: legend + daily scorecard + Australia inset
    handles = [
        Line2D([0], [0], color="#0D6E6E", lw=1.6, label="SMOLDER alert border"),
        Patch(facecolor="#1C1E26", label="Burning now (D-2..D)"),
        Patch(facecolor=HIT, label="Fire caught (D+1..D+3)"),
        Patch(facecolor=MISS, label="Fire missed (D+1..D+3)"),
        Patch(facecolor=FALSE, label="Flagged, no fire"),
        Patch(facecolor=RECENT, label="Burned prior only"),
        Patch(facecolor=LAND, edgecolor="#C5C7CC", lw=0.6, label="Unflagged land"),
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.806, 0.842),
        frameon=False, fontsize=8.3, handlelength=1.25, labelspacing=0.45,
    )

    # Scorecard box
    score_lines = (
        f"Prior fire (D-2..D): {n_rec:4d} px\n"
        f"Next-3d fire:        {n_fire:4d} px\n"
        f"Area flagged:        {flag_pct:4.2f} %\n"
        f"SMOLDER caught:      {s_catch:4.1f} %\n"
        f"Persistence caught:  {p_catch:4.1f} %"
    )
    fig.text(
        0.810, 0.562, score_lines, fontsize=8.2, family="monospace", color=INK, va="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F4F5F7", edgecolor="#CBD5E0", lw=0.8),
    )

    # Australia locator inset
    ax_map = fig.add_axes([0.822, 0.255, 0.135, 0.168])
    ov = data["land_overview"]
    ov_rgb = np.where(ov[:, :, None], np.array([[[0.85, 0.86, 0.88]]]), np.array([[[1.0, 1.0, 1.0]]]))
    ax_map.imshow(ov_rgb, interpolation="nearest")
    y0f, y1f, x0f, x1f, _, _ = data["win_box"]
    ax_map.add_patch(
        Rectangle(
            (x0f / 16.0, y0f / 16.0), (x1f - x0f) / 16.0, (y1f - y0f) / 16.0,
            edgecolor="#A60E00", facecolor="#A60E00", alpha=0.35, lw=1.4,
        )
    )
    ax_map.add_patch(
        Rectangle(
            (x0f / 16.0, y0f / 16.0), (x1f - x0f) / 16.0, (y1f - y0f) / 16.0,
            edgecolor="#A60E00", facecolor="none", lw=1.4,
        )
    )
    ax_map.set_title("Study window", fontsize=8.2, color="#4A5568", pad=2)
    ax_map.set_xticks([]); ax_map.set_yticks([])
    for sp in ax_map.spines.values():
        sp.set_visible(False)

    # ---- Bottom timeline strip: daily fire count & caught %
    ax_tl = fig.add_axes([0.042, 0.068, 0.880, 0.135])
    xs = np.arange(len(dates))
    fires = series_stats["n_fire"]
    s_cat = series_stats["s_catch"]
    p_cat = series_stats["p_catch"]

    ax_tl_f = ax_tl.twinx()
    bar_cols = ["#CBD5E0" if k != idx else "#F6AD55" for k in xs]
    ax_tl_f.bar(xs, fires, width=0.58, color=bar_cols, alpha=0.85, zorder=1)
    ax_tl_f.set_ylim(0, max(fires) * 1.28)
    ax_tl_f.set_ylabel("Next-3d fire (px)", fontsize=8.2, color="#718096", labelpad=5)
    ax_tl_f.tick_params(axis="y", labelsize=7.8, colors="#718096", length=2.5)
    for sp in ("top", "left"):
        ax_tl_f.spines[sp].set_visible(False)
    ax_tl_f.spines["right"].set_color("#A0AEC0")

    ax_tl.set_zorder(ax_tl_f.get_zorder() + 1)
    ax_tl.patch.set_visible(False)
    ax_tl.axvspan(idx - 0.42, idx + 0.42, color="#1A6FAA", alpha=0.12, zorder=0)
    ax_tl.plot(xs, s_cat, color=HIT, lw=2.0, marker="o", ms=4.2, label="SMOLDER caught (%)", zorder=4)
    ax_tl.plot(xs, p_cat, color=RECENT, lw=1.4, ls="--", marker="s", ms=3.2, label="Persistence caught (%)", zorder=3)
    ax_tl.plot(xs[idx], s_cat[idx], marker="o", ms=7.2, color="#0B6E4F", zorder=5)
    ax_tl.set_ylim(-4, 124)
    ax_tl.set_xlim(-0.6, len(dates) - 0.4)
    ax_tl.set_yticks([0, 50, 100])
    ax_tl.set_ylabel("Fire caught (%)", fontsize=8.5, color=INK)
    ax_tl.set_xticks(xs)
    ax_tl.set_xticklabels([d[5:] for d in dates], fontsize=8.0)
    style_axes(ax_tl, grid_x=False, grid_y=True)
    ax_tl.patch.set_alpha(0.0)
    ax_tl.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.2, handlelength=1.8)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor="#FFFFFF")
    plt.close(fig)
    buf.seek(0)
    from PIL import Image
    return np.asarray(Image.open(buf).convert("RGB"))


def _render_strip(data, series_stats, out_path):
    """Static 5-day snapshot strip (days 2020-11-13, 15, 17, 19, 21) for docs/PDF."""
    dates = [str(d) for d in data["dates"]]
    picks = [1, 3, 5, 7, 9]  # Nov 13, 15, 17, 19, 21
    land = data["land"]
    thr_prob = float(data["thr_prob"])
    fig, axes = plt.subplots(2, len(picks), figsize=(14.5, 6.2), facecolor="#FFFFFF")
    plt.subplots_adjust(left=0.025, right=0.915, top=0.87, bottom=0.11, wspace=0.06, hspace=0.10)

    cmap_a = RISK_CMAP.copy()
    cmap_a.set_bad(OCEAN)

    im_ref = None
    for col_i, k in enumerate(picks):
        prob = data["prob"][k].astype(np.float32)
        recent = data["recent"][k]
        y = data["y"][k]
        sflag = (prob >= thr_prob) & land
        n_fire = int(y.sum())
        sc = 100.0 * int((sflag & y).sum()) / n_fire if n_fire else 0.0
        pc = series_stats["p_catch"][k]

        ax_top, ax_bot = axes[0, col_i], axes[1, col_i]
        im_ref = ax_top.imshow(
            np.ma.masked_where(~land, prob), cmap=cmap_a, vmin=RISK_MIN, vmax=RISK_MAX, interpolation="nearest"
        )
        if sflag.any():
            ax_top.contour(sflag.astype(float), levels=[0.5], colors=["#0D6E6E"], linewidths=[0.9], zorder=5)
        rr, rc = np.nonzero(recent)
        if rr.size:
            ov = np.zeros((SIZE, SIZE, 4), dtype=np.float32)
            ov[rr, rc] = [0.11, 0.12, 0.15, 0.92]
            ax_top.imshow(ov, interpolation="nearest", zorder=6)
        ax_top.set_title(f"{dates[k]}\n(fire: {n_fire} px)", fontsize=9.5, fontweight="bold", color=INK, pad=4)

        ax_bot.imshow(_outcome_grid(land, recent, y, sflag), cmap=OUTCOME_CMAP, vmin=-0.5, vmax=5.5, interpolation="nearest")
        ax_bot.set_xlabel(f"SMOLDER {sc:.0f}% vs Pers. {pc:.0f}%", fontsize=8.8, color=INK, labelpad=4)

        for ax in (ax_top, ax_bot):
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#8C8C90"); sp.set_linewidth(0.7)

    axes[0, 0].set_ylabel("Predicted risk", fontsize=9.5, fontweight="bold", color=INK, labelpad=6)
    axes[1, 0].set_ylabel("D+1..D+3 outcome", fontsize=9.5, fontweight="bold", color=INK, labelpad=6)

    cax = fig.add_axes([0.928, 0.51, 0.012, 0.35])
    cb = fig.colorbar(im_ref, cax=cax)
    cb.set_ticks([0.29, thr_prob, 0.95])
    cb.set_ticklabels(["0.29", f"{thr_prob:.2f}", "0.95"])
    cb.ax.tick_params(labelsize=8.0)
    cb.set_label("Risk (p)", fontsize=8.5, color=INK)

    handles = [
        Line2D([0], [0], color="#0D6E6E", lw=1.4, label="Alert border"),
        Patch(facecolor="#1C1E26", label="Burning D-2..D"),
        Patch(facecolor=HIT, label="Caught"),
        Patch(facecolor=MISS, label="Missed"),
        Patch(facecolor=FALSE, label="Flagged, no fire"),
        Patch(facecolor=RECENT, label="Prior only"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8.8, bbox_to_anchor=(0.47, 0.01))
    fig.suptitle(
        "SMOLDER 2020 Fire Risk Evolution: Northern Queensland Outbreak (1 km Grid, 224 x 224 px)",
        fontsize=12.5, fontweight="bold", color=INK, y=0.96,
    )
    fig.savefig(out_path, dpi=220, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"wrote strip {out_path}", flush=True)


def render(cache_path=CACHE, out_dir=HERE):
    import imageio.v2 as imageio
    from PIL import Image

    data = np.load(cache_path)
    dates = [str(d) for d in data["dates"]]
    land = data["land"]
    thr_prob = float(data["thr_prob"])

    n_days = len(dates)
    n_fire = np.array([int(data["y"][i].sum()) for i in range(n_days)])
    s_catch = np.zeros(n_days)
    p_catch = np.zeros(n_days)
    for i in range(n_days):
        y = data["y"][i]
        sf = (data["prob"][i].astype(np.float32) >= thr_prob) & land
        pf = data["pflag"][i]
        s_catch[i] = 100.0 * (sf & y).sum() / max(int(y.sum()), 1)
        p_catch[i] = 100.0 * (pf & y).sum() / max(int(y.sum()), 1)
    series_stats = dict(n_fire=n_fire, s_catch=s_catch, p_catch=p_catch)

    frames = [_render_frame(data, i, series_stats) for i in range(n_days)]
    # Add short hold on last frame before looping cleanly
    frames_video = frames + [frames[-1], frames[-1]]

    mp4_path = os.path.join(out_dir, "fig_risk_timelapse_2020.mp4")
    with imageio.get_writer(
        mp4_path, fps=2, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=16
    ) as writer:
        for fr in frames_video:
            writer.append_data(fr)
    print(f"wrote video {mp4_path} ({os.path.getsize(mp4_path) / 1024:.1f} KB)", flush=True)

    gif_path = os.path.join(out_dir, "fig_risk_timelapse_2020.gif")
    rgb_small = [
        Image.fromarray(fr).resize((960, 540), Image.Resampling.LANCZOS)
        for fr in frames
    ]
    # Build one shared 256-color palette from high-activity frames so every hue
    # (cream, amber, orange, crimson, emerald, red) is preserved faithfully.
    mosaic = Image.new("RGB", (960, 540 * 4))
    mosaic.paste(rgb_small[0], (0, 0))
    mosaic.paste(rgb_small[min(4, len(rgb_small) - 1)], (0, 540))
    mosaic.paste(rgb_small[min(7, len(rgb_small) - 1)], (0, 1080))
    mosaic.paste(rgb_small[min(9, len(rgb_small) - 1)], (0, 1620))
    master_pal = mosaic.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    pil_frames = [
        im.quantize(palette=master_pal, dither=Image.Dither.NONE)
        for im in rgb_small
    ]
    durations = [500] * (len(pil_frames) - 1) + [1600]
    pil_frames[0].save(
        gif_path, save_all=True, append_images=pil_frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    print(f"wrote gif {gif_path} ({os.path.getsize(gif_path) / 1024:.1f} KB)", flush=True)

    strip_path = os.path.join(out_dir, "fig_risk_timelapse_strip.png")
    _render_strip(data, series_stats, strip_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true", help="Build figures/data/timelapse_2020.npz from stored 2020 files")
    args = parser.parse_args()
    if args.cache:
        build_cache()
    else:
        render()


if __name__ == "__main__":
    main()
