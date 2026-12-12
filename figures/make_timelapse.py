"""Multi-scenario 2020 wildfire risk & full-input timelapse (SMOLDER vs XGBoost vs Persistence).

Visualizes SMOLDER against Optuna-tuned XGBoost (Trial 18) and distance-based
persistence over four contrasting 2020 Australian wildfire regimes in README style
(figures/make_v28_figures.py events_web() and figures/readme/fig_events.png):
  1. SE Australia Temperate Forest (NSW/VIC Black Summer, 2020-01-19..02-05)
  2. Northern Queensland Savanna Spread (Event well 1, 2020-11-13..11-30)
  3. Northern Territory Top End Savanna (Event well 3, 2020-08-23..09-09)
  4. South-Western WA Sudden Ignition (Event poorly 3, 2020-01-31..02-13)

Outputs (no model retraining or re-tuning):
  --model compare  (default; writes comparison suite at standard README paths):
    figures/fig_risk_timelapse_2020.mp4           (1440x810: static-input intro slides + 3-map daily dashboard)
    figures/fig_risk_timelapse_2020.gif           (1320x675: 3-map live animation + scorecard)
    figures/fig_risk_timelapse_strip.png          (17.7 cm: 4-scenario overview strip, date ticks on every row)
    figures/fig_risk_timelapse_inputs_context.png (17.7 cm: 4-scenario static/slow inputs & 144-day lead-up)
  --model xgboost  (standalone XGBoost spotlight counterpart):
    figures/fig_risk_timelapse_xgboost_2020.mp4 / .gif / _strip.png
"""
import argparse
import datetime
import io
import json
import os
import sys
from multiprocessing import get_context

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgb
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import style_smolder  # noqa: E402,F401 (registers Aptos when SMOLDER_FONT_DIR is set)
from style_smolder import ACCENT, INK  # noqa: E402
from wind_overlay import draw_wind_quiver, wind_legend_handle, wind_to_compass  # noqa: E402

CACHE = os.environ.get("TIMELAPSE_CACHE", os.path.join(HERE, "data", "timelapse_2020.npz"))
DEFAULT_SCORES = os.path.join(
    os.environ.get("SMOLDER_DATA", os.path.join(REPO, "..", "firecastnet")),
    "experiments_scores",
    "causal_b_50ep_seed123_2020.npy",
)
AB_2019 = os.path.join(
    REPO, "results", "experiments", "final", "causal_b_50ep_seed123", "adaptive_budget_2019.json"
)
XGB_2019 = os.path.join(REPO, "results", "v26", "sources", "xgboost_tuned_2019.json")
XGB_UBJ = os.path.join(REPO, "checkpoints", "xgboost_tuned_all.ubj")
XGB_META = os.path.join(REPO, "checkpoints", "xgboost_tuned_all.json")

SIZE = 224
ZOOM_SIZE = 25
PRE_DAYS = 8
PAD_DIST = 15
LON0, LAT0, PXLON, PXLAT = 112.904998779, -9.005000113999998, 0.009997566018978103, 0.009997121616580312
CM = 1.0 / 2.54
ZOOM_COL = "#D62828"

# Fixed 2019 rank-class score limits (weighted land-days of 2019)
SMOLDER_LIMITS = np.array([1.0052104, 0.3994284, -0.3149801, -0.6547145, -0.7932806], dtype=np.float64)
XGBOOST_LIMITS = np.array([-0.5548497, -1.3201272, -2.6217065, -3.7565813, -4.8706803], dtype=np.float64)
PERSIST_DIST_LIMITS = np.array([0.0, 1.0, np.sqrt(5.0), np.sqrt(32.0), np.sqrt(136.0)], dtype=np.float64)

SCENARIOS = [
    dict(
        key="black_summer",
        title="Temperate Forest Outbreak (NSW/VIC)",
        subtitle="NSW South Coast / Snowy Border",
        wy0=2671,
        wx0=3515,
        d_start=18,
        d_end=35,
        badge_col="#8B1E3F",
    ),
    dict(
        key="queensland_savanna",
        title="Northern Savanna Spread (Event well 1)",
        subtitle="Northern Queensland",
        wy0=752,
        wx0=3056,
        d_start=317,
        d_end=334,
        badge_col="#1A6FAA",
    ),
    dict(
        key="top_end_nt",
        title="Top End Dry-Season Spread (Event well 3)",
        subtitle="Northern Northern Territory",
        wy0=432,
        wx0=1776,
        d_start=235,
        d_end=252,
        badge_col="#2E7D4F",
    ),
    dict(
        key="wa_ignition",
        title="Sudden Ignition Contrast (Event poorly 3)",
        subtitle="South-Western Western Australia",
        wy0=2288,
        wx0=560,
        d_start=30,
        d_end=43,
        badge_col="#B75B00",
    ),
]

# Exact README fig_events.png / events_web() palette and class wording
OCEAN_BLUE = "#CFE0EC"
LAND = "#ECECEE"
RAMP_WEB = ["#FFEC8A", "#FFC21F", "#FF7F00", "#EE1B2C", "#A3004F"]  # classes 1 .. 5
PAST_FIRE = "#4D4D52"
STRIPE = "#74747A"
RISK_WORDS = [
    "highest: top 0.05 % of land",
    "very high: 0.05 to 0.1 %",
    "high: 0.1 to 0.3 %",
    "raised: 0.3 to 1 %",
    "slightly raised: 1 to 3 %",
    "low: the other 97 %",
]
PERSIST_COL = "#5F5F64"
TREE_COL = "#2E7D4F"
GRID_COL = "#DDDDE0"

RISK_CMAP = ListedColormap([OCEAN_BLUE, LAND] + RAMP_WEB)

# Land cover and Koppen-Geiger mappings consistent with figures/make_input_maps.py
LC_GROUPS = [
    ("closed forest", (111, 112, 113, 114, 115, 116), "#1B5E20"),
    ("open forest", (121, 122, 123, 124, 125, 126), "#66A84F"),
    ("shrubland", (20,), "#C8B560"),
    ("herbaceous veg.", (30,), "#F2E3A0"),
    ("cropland", (40,), "#E58A3C"),
    ("wetland", (90,), "#5FB3B3"),
    ("urban", (50,), "#C0392B"),
    ("bare / sparse", (60,), "#D9D2C5"),
    ("water", (80,), "#3A7CC2"),
]
LC_CMAP = ListedColormap([OCEAN_BLUE] + [c for _, _, c in LC_GROUPS])
KG_CODES = {
    1: "Af", 2: "Am", 3: "Aw", 4: "BWh", 5: "BWk", 6: "BSh", 7: "BSk",
    8: "Csa", 9: "Csb", 11: "Cwa", 12: "Cwb", 14: "Cfa", 15: "Cfb", 16: "Cfc",
    26: "Dfb", 27: "Dfc",
}

_CACHE_CTX = {}
_RENDER_DATA = None


def _apply_readme_rc():
    plt.rcParams.update({
        "axes.linewidth": 0.65,
        "axes.edgecolor": "black",
        "legend.fancybox": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "hatch.linewidth": 1.1,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _style_white(ax, grid=True, fs=7.2, show_bottom=True, show_left=True):
    """Apply clean README chart style: white panel, horizontal light grey grid only, no top/right spines."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(show_left)
    ax.spines["bottom"].set_visible(show_bottom)
    for side in ("left", "bottom"):
        if ax.spines[side].get_visible():
            ax.spines[side].set_color("black")
            ax.spines[side].set_linewidth(0.65)
    ax.minorticks_off()
    ax.tick_params(colors=INK, labelsize=fs, length=2.4, width=0.60, pad=2)
    ax.grid(False)
    if grid:
        ax.yaxis.grid(True, color=GRID_COL, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    return np.log(p / (1.0 - p))


def _rank_classes_from_score(score, limits, land_vec):
    cls = np.sum([score >= lim for lim in limits], axis=0).astype(np.int8)
    return cls * land_vec


def _persistence_rank_classes(dist_map, has_fire, land):
    """Map distance in pixels from D-2..D fire to classes 0..5."""
    if not has_fire:
        return np.zeros(land.shape, dtype=np.int8)
    cls = np.sum([dist_map <= lim + 1e-4 for lim in PERSIST_DIST_LIMITS], axis=0).astype(np.int8)
    return np.where(land, cls, 0).astype(np.int8)


def _downsample_block(arr, land, factor=2):
    """Mean over factor x factor blocks masking ocean."""
    H, W = arr.shape
    hb, wb = H // factor, W // factor
    a = np.where(land, arr, np.nan)[: hb * factor, : wb * factor].reshape(hb, factor, wb, factor)
    cnt = np.isfinite(a).sum(axis=(1, 3))
    s = np.nansum(a, axis=(1, 3))
    out = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    return out.astype(np.float16)


def _finite_bounds(arr, land2, lo_pct=2, hi_pct=98, min_span=1.0, floor_zero=False):
    """Compute robust finite display range over land pixels."""
    vals = arr[land2 & np.isfinite(arr)]
    if vals.size == 0:
        return 0.0, min_span
    vlo = 0.0 if floor_zero else float(np.percentile(vals, lo_pct))
    vhi = float(np.percentile(vals, hi_pct))
    if vhi < vlo + min_span:
        vhi = vlo + min_span
    return vlo, vhi


def _encode_lc_groups(lc_raw, land):
    """Map Copernicus LC100 raw codes to 1..9 (0 = ocean/other) on downsampled 2x2 mode grid."""
    codes = np.zeros(lc_raw.shape, dtype=np.uint8)
    for gi, (_, raw_codes, _) in enumerate(LC_GROUPS, 1):
        codes[np.isin(lc_raw, raw_codes)] = gi
    sub = codes[::2, ::2]
    l2 = land[::2, ::2]
    return np.where(l2, sub, 0).astype(np.uint8)


def _format_kg_summary(kg_raw, land):
    vals = kg_raw[land]
    if vals.size == 0:
        return "Australia"
    u, cnt = np.unique(vals, return_counts=True)
    pairs = sorted(zip(cnt, u), reverse=True)
    top_cnt, top_c = pairs[0]
    pct = 100.0 * top_cnt / vals.size
    code = KG_CODES.get(int(top_c), f"KG{int(top_c)}")
    if pct >= 85.0 or len(pairs) == 1:
        return f"Climate {code} ({pct:.0f}%)"
    sec_cnt, sec_c = pairs[1]
    code2 = KG_CODES.get(int(sec_c), f"KG{int(sec_c)}")
    return f"Climate {code} ({pct:.0f}%) / {code2} ({100.0 * sec_cnt / vals.size:.0f}%)"


def _configure_causal_env():
    """Set causal input configuration matching SMOLDER and the frozen XGBoost features."""
    for key, val in (
        ("CAUSAL_INPUTS", "1"),
        ("COMPACT_STATICS", "0"),
        ("FAST_STORES", "1"),
        ("FIRE_HISTORY", "1"),
        ("FIRE_HISTORY_LAGS", "3:4:5"),
        ("FIRE_HISTORY_DISTANCE", "1"),
        ("USE_LIGHTNING", "0"),
        ("USE_ELEVATION", "1"),
        ("USE_SLOPE_ASPECT", "1"),
        ("USE_FUEL_AGE", "1"),
        ("FUEL_AGE_LOOKBACK", "1095"),
        ("USE_WIND_DIR", "0"),
        ("USE_FFDI", "0"),
        ("USE_FMC", "0"),
        ("VPD_SOURCE", "barra"),
        ("USE_FRP", "1"),
        ("USE_BARRA_UV", "1"),
        ("SLOW_VEG", "lai500"),
        ("USE_FAST_NDVI", "1"),
        ("USE_WIND_ALIGN", "1"),
        ("USE_VPD_ANOMALY", "0"),
    ):
        os.environ[key] = val


def _cache_worker_init():
    import torch
    torch.set_num_threads(1)


def _cache_one_day(job):
    """Extract one (scenario, day) bundle across SMOLDER, persistence, XGBoost, and all model inputs."""
    from scipy.ndimage import distance_transform_edt
    from smolder.trees.features import tile_features, tile_tasks

    sc, ti, D, date_str, wland, wr, wc, rel_sl, global_idx, sm_vec, rec_pad, rec, yt, save_anim, is_start, is_end, qy, qx = job
    ctx = _CACHE_CTX
    H, W = ctx["H"], ctx["W"]
    wy0, wx0 = sc["wy0"], sc["wx0"]

    b = ctx["ds_sc"].sample_at(D + 1, wy0, wx0)
    xf = b["x_fast"].numpy()[-1]
    xs_all = b["x_slow"].numpy()
    xs = xs_all[-1]

    vpd_m, vpd_s = ctx["vpd_stats"]
    tm_m, tm_s = ctx["tm_stats"]
    u_m, u_s = ctx["u_stats"]
    v_m, v_s = ctx["v_stats"]
    w_m, w_s = ctx["w_stats"]
    nd_m, nd_s = ctx["nd_stats"]
    sm_m, sm_s = ctx["sm_stats"]
    ppt_m, ppt_s = ctx["ppt_stats"]
    lai_m, lai_s = ctx["lai_stats"]

    vpd = xf[..., ctx["iv"]] * vpd_s + vpd_m
    tmax = xf[..., ctx["it"]] * tm_s + tm_m
    wind = xf[..., ctx["iw"]] * w_s + w_m
    u = xf[..., ctx["iu"]] * u_s + u_m
    v = xf[..., ctx["iv_v"]] * v_s + v_m
    ndvi_raw = xf[..., ctx["indvi"]] * nd_s + nd_m
    ndvi = np.where(np.abs(ndvi_raw) < 1e-6, np.nan, ndvi_raw)
    ndvi_input = np.nan_to_num(ctx["ds_sc"]._ndvi_causal(D + 1, wy0, wx0)[-1], nan=0.0).astype(np.float32)
    frp_mw = np.maximum(np.expm1(xf[..., ctx["ifrp"]] * 5.0), 0.0)
    fuel_yr = np.clip((xf[..., ctx["ifa"]] * (1095.0 / 2.0) + (1095.0 / 2.0)) / 365.25, 0.0, 3.0)
    sm = xs[..., ctx["ism"]] * sm_s + sm_m
    ppt = xs[..., ctx["ippt"]] * ppt_s + ppt_m
    lai = xs[..., ctx["ilai"]] * lai_s + lai_m

    has_rec = bool(rec_pad.any())
    dist = distance_transform_edt(~rec_pad)[rel_sl] if has_rec else np.full((SIZE, SIZE), 9999.0)
    pf = (dist <= 1.9993) & wland

    # SMOLDER stored scores -> rank class (2019 limits) + F2 caught share
    sm_c_vec = _rank_classes_from_score(_logit(sm_vec), SMOLDER_LIMITS, np.ones(sm_vec.shape, np.int8))
    sm_c_map = np.zeros((SIZE, SIZE), dtype=np.int8)
    sm_c_map[wr, wc] = sm_c_vec
    sf = np.zeros((SIZE, SIZE), dtype=bool)
    sf[wr, wc] = sm_vec >= ctx["sm_thr_prob"]
    pc_map = _persistence_rank_classes(dist, has_rec, wland)

    # Stored tuned XGBoost applied to the scenario window (lazy child import avoids fork OMP issues)
    if "booster" not in ctx:
        import xgboost as xgb
        b_xgb = xgb.Booster()
        b_xgb.load_model(XGB_UBJ)
        b_xgb.set_param({"nthread": int(os.environ.get("WORKER_XGB_THREADS", 2))})
        ctx["booster"] = b_xgb
        ctx["xgb_mod"] = xgb

    xgb = ctx["xgb_mod"]
    booster = ctx["booster"]
    xgb_cols = ctx["xgb_cols"]
    tasks, n_px = tile_tasks([(2020, D, global_idx)], H, W)
    if "fnames" not in ctx:
        _, _, y0_0, x0_0, r0_0, c0_0, _ = tasks[0]
        _, fnames = tile_features(ctx["ds_tree"], D, y0_0, x0_0, r0_0, c0_0)
        assert len(fnames) == ctx["n_features"], len(fnames)
        ctx["fnames"] = fnames
        ctx["ftypes"] = ["c" if fnames[i].endswith("|class") else "q" for i in xgb_cols]
        ctx["fids"] = [f"f{i}" for i in xgb_cols]

    X_day = np.empty((n_px, len(ctx["fnames"])), np.float32)
    for _, day_i, ty0, tx0, rows_i, cols_i, out_rows in tasks:
        feats, got = tile_features(ctx["ds_tree"], day_i, ty0, tx0, rows_i, cols_i)
        assert got == ctx["fnames"]
        X_day[out_rows] = feats.astype(np.float16).astype(np.float32)
    dm_xgb = xgb.DMatrix(
        X_day[:, xgb_cols],
        feature_names=ctx["fids"],
        feature_types=ctx["ftypes"],
        enable_categorical=True,
    )
    xgb_marg = booster.predict(dm_xgb, iteration_range=(0, ctx["xgb_best_it"] + 1), output_margin=True).astype(np.float64)
    xgb_c_vec = _rank_classes_from_score(xgb_marg, XGBOOST_LIMITS, np.ones(xgb_marg.shape, np.int8))
    xgb_c_map = np.zeros((SIZE, SIZE), dtype=np.int8)
    xgb_c_map[wr, wc] = xgb_c_vec
    xf_map = np.zeros((SIZE, SIZE), dtype=bool)
    xf_map[wr, wc] = xgb_marg >= ctx["xgb_thr_margin"]

    max_dx = 0.0
    if ctx["m20_day"] is not None:
        at = np.flatnonzero(ctx["m20_day"] == D)
        at = at[np.isin(ctx["m20_pix"][at], global_idx)]
        if at.size:
            pos = np.searchsorted(global_idx, ctx["m20_pix"][at])
            max_dx = float(np.max(np.abs(xgb_marg[pos] - ctx["st20"][at])))

    nf = int(yt.sum())
    nd_vals = ndvi[wland]
    scalars = dict(
        n_rec=int(rec.sum()),
        n_fire=nf,
        s_flag=int(sf.sum()),
        s_catch=100.0 * int((sf & yt).sum()) / nf if nf else 0.0,
        s_red_pct=100.0 * int((sm_c_map[yt] >= 4).sum()) / nf if nf else 0.0,
        s_any_pct=100.0 * int((sm_c_map[yt] >= 1).sum()) / nf if nf else 0.0,
        xgb_flag_n=int(xf_map.sum()),
        xgb_catch=100.0 * int((xf_map & yt).sum()) / nf if nf else 0.0,
        xgb_red_pct=100.0 * int((xgb_c_map[yt] >= 4).sum()) / nf if nf else 0.0,
        xgb_any_pct=100.0 * int((xgb_c_map[yt] >= 1).sum()) / nf if nf else 0.0,
        p_catch=100.0 * int((pf & yt).sum()) / nf if nf else 0.0,
        p_red_pct=100.0 * int((pc_map[yt] >= 4).sum()) / nf if nf else 0.0,
        p_any_pct=100.0 * int((pc_map[yt] >= 1).sum()) / nf if nf else 0.0,
        vpd_mean=float(np.nanmean(vpd[wland])),
        vpd_p90=float(np.nanpercentile(vpd[wland], 90)),
        tmax_mean=float(np.nanmean(tmax[wland])),
        tmax_p90=float(np.nanpercentile(tmax[wland], 90)),
        wind_mean=float(np.nanmean(wind[wland])),
        wind_p90=float(np.nanpercentile(wind[wland], 90)),
        wind_u=float(np.nanmean(u[wland])),
        wind_v=float(np.nanmean(v[wland])),
        frp_gw=float(np.nansum(frp_mw[wland]) / 1000.0),
        fuel_age_med=float(np.nanmedian(fuel_yr[wland])),
        ndvi_mean=float(np.nanmean(nd_vals)) if np.isfinite(nd_vals).any() else np.nan,
        sm_mean=float(np.nanmean(sm[wland])),
        ppt_mean=float(np.nanmean(ppt[wland])),
        lai_mean=float(np.nanmean(lai[wland])),
    )

    anim_bundle = None
    if save_anim:
        f2 = np.where(wland, frp_mw, 0.0).reshape(SIZE // 2, 2, SIZE // 2, 2).max(axis=(1, 3))
        anim_bundle = dict(
            sm_cls=sm_c_map,
            xgb_cls=xgb_c_map,
            p_cls=pc_map,
            recent=rec,
            y=yt,
            frp_map=f2.astype(np.float16),
            vpd_map=_downsample_block(vpd, wland, 2),
            tmax_map=_downsample_block(tmax, wland, 2),
            ppt_map=_downsample_block(ppt, wland, 2),
            ndvi_map=_downsample_block(ndvi, wland, 2),
            ndvi_full=ndvi_input.astype(np.float16),
            sm_map=_downsample_block(sm, wland, 2),
            wind_quiver_u=u[qy, qx].astype(np.float16),
            wind_quiver_v=v[qy, qx].astype(np.float16),
        )

    static_bundle = None
    if is_start:
        xc = b["x_cat"].numpy()
        agb_m, agb_s = ctx["agb_stats"]
        el_m, el_s = ctx["elev_stats"]
        sl_m, sl_s = ctx["slope_stats"]
        agb = np.maximum(xf[..., ctx["iagb"]] * agb_s + agb_m, 0.0)
        elev = xf[..., ctx["ielev"]] * el_s + el_m
        slope = np.maximum(xf[..., ctx["islope"]] * sl_s + sl_m, 0.0)
        lc_g = _encode_lc_groups(xc[..., 0], wland)
        kg_label = _format_kg_summary(xc[..., 1], wland)
        lc_vals = lc_g[wland[::2, ::2]]
        lu, lcnt = np.unique(lc_vals[lc_vals > 0], return_counts=True)
        lc_top = ", ".join(
            f"{LC_GROUPS[int(c) - 1][0]} {100.0 * n / lc_vals.size:.0f}%"
            for n, c in sorted(zip(lcnt, lu), reverse=True)[:2]
        )
        static_bundle = dict(
            fuel_age_map=_downsample_block(fuel_yr, wland, 2),
            agb_map=_downsample_block(agb, wland, 2),
            lai_map=_downsample_block(lai, wland, 2),
            elev_map=_downsample_block(elev, wland, 2),
            slope_map=_downsample_block(slope, wland, 2),
            lc_map=lc_g,
            kg_label=kg_label,
            lc_top=lc_top,
        )

    slow144_bundle = None
    if is_end:
        b_end = ctx["ds_sc"]._slow_bin_end(D + 1)
        b_lo = b_end - xs_all.shape[0]
        starts = ctx["ds_sc"].slow_bin_start[b_lo:b_end]
        # Each pre-binned 8-day step covers [start, start + 7]; express end day relative to 2020-01-01 (1826)
        end_days_2020 = (starts + 7 - 1826).astype(np.int32)
        base2015 = datetime.date(2015, 1, 1)
        end_dates = np.array([(base2015 + datetime.timedelta(days=int(st) + 7)).isoformat() for st in starts])
        sm144 = xs_all[..., ctx["ism"]] * sm_s + sm_m
        lai144 = xs_all[..., ctx["ilai"]] * lai_s + lai_m
        ppt144 = xs_all[..., ctx["ippt"]] * ppt_s + ppt_m
        slow144_bundle = dict(
            slow144_days=end_days_2020,
            slow144_dates=end_dates,
            slow144_sm=np.array([float(np.nanmean(sm144[j, wland])) for j in range(xs_all.shape[0])], dtype=np.float32),
            slow144_lai=np.array([float(np.nanmean(lai144[j, wland])) for j in range(xs_all.shape[0])], dtype=np.float32),
            slow144_ppt=np.array([float(np.nanmean(ppt144[j, wland])) for j in range(xs_all.shape[0])], dtype=np.float32),
        )

    return sc["key"], ti, date_str, scalars, anim_bundle, static_bundle, slow144_bundle, max_dx


def _open_causal_dataset():
    """Open the causal 2020 DualWindowDataset matching the paper inference configuration."""
    from smolder.data.zarr_dual_datamodule import DualPatchConfig, DualWindowDataset

    return DualWindowDataset(DualPatchConfig(
        zarr_paths=("cube_daily_smgrid_2020.zarr",),
        stats_path="channel_stats_2015_2018.json",
        slow_cube_path="cube_slow_8day.zarr",
        day_offset=1826,
        patch_size=SIZE,
        samples_per_epoch=1,
        seed=0,
        deterministic=True,
        fast_stores=True,
        causal_inputs=True,
        fire_history=True,
        fire_history_lags=(3, 4, 5),
        fire_history_distance=True,
        use_elevation=True,
        use_slope_aspect=True,
        use_fuel_age=True,
        fuel_age_lookback=1095,
        vpd_source="barra",
        use_frp=True,
        use_barra_uv=True,
        slow_veg="lai500",
        use_fast_ndvi=True,
        use_wind_align=True,
    ))


def build_cache(scores_path=DEFAULT_SCORES, cache_path=CACHE):
    """Build multi-scenario 2020 cache for SMOLDER, persistence, frozen XGBoost, and all 18 input groups."""
    import numcodecs.blosc
    import torch

    _configure_causal_env()
    numcodecs.blosc.use_threads = False
    torch.set_num_threads(1)

    from smolder.data.io import CHANNEL_STATS, daily_cube, open_zarr_root
    from smolder.data.zarr_dual_datamodule import CH, DualPatchConfig, DualWindowDataset
    from smolder.trees.features import make_dataset as make_tree_dataset

    data_dir = os.environ.get("SMOLDER_DATA", os.path.join(REPO, "..", "firecastnet"))
    g = open_zarr_root(daily_cube(2020))
    land = np.asarray(g["landmask"][...]) > 0
    H, W = land.shape
    y_arr = g["y_fire_3d"]
    times = [str(t)[:10] for t in g.attrs["time"]]

    scores = np.load(scores_path, mmap_mode="r")
    days_all = np.load(scores_path + ".days.npy")
    day_to_row = {int(d): i for i, d in enumerate(days_all)}
    min_valid_day = int(days_all[0])

    ab = json.load(open(AB_2019))["adaptive_best"]
    thr_logit = float(ab["SMOLDER"]["f2"]["threshold"])
    thr_prob = float(1.0 / (1.0 + np.exp(-thr_logit)))

    xgb_2019 = json.load(open(XGB_2019))
    xgb_thr_margin = float(xgb_2019["rankings"]["trees all inputs tuned"]["best_f2"]["threshold"])
    xgb_thr_prob = float(1.0 / (1.0 + np.exp(-xgb_thr_margin)))
    xgb_info = json.load(open(XGB_META))

    xgb_meta20_path = os.path.join(data_dir, "xgb_optuna", "year2020", "eval_meta.npz")
    xgb_sc20_path = os.path.join(data_dir, "xgb_optuna", "year2020", "eval_scores.npz")
    m20_day = m20_pix = st20 = None
    if os.path.exists(xgb_meta20_path) and os.path.exists(xgb_sc20_path):
        meta20 = np.load(xgb_meta20_path)
        m20_day = np.asarray(meta20["day"], dtype=np.int32)
        m20_pix = np.asarray(meta20["pixel"], dtype=np.int64)
        st20 = np.asarray(np.load(xgb_sc20_path)["XGBoost_all_inputs"], dtype=np.float64)

    ds_sc = _open_causal_dataset()
    ds_tree = make_tree_dataset(2020)
    lay = ds_sc.channel_layout()
    fl, sl_lay = lay["fast"], lay["slow"]
    stats = json.loads(CHANNEL_STATS.read_text())

    ism, ippt, ilai = sl_lay["SM"][0], sl_lay["PPT"][0], sl_lay["LAI"][0]
    _CACHE_CTX.clear()
    _CACHE_CTX.update(dict(
        H=H, W=W, ds_sc=ds_sc, ds_tree=ds_tree,
        iv=fl["VPD"][0], it=fl["TMAX"][0], iw=fl["WIND"][0],
        iu=fl["wind u/v"][0], iv_v=fl["wind u/v"][1],
        indvi=fl["NDVI (fast)"][0], ifrp=fl["fire radiative power"][0], ifa=fl["fuel age"][0],
        iagb=fl["biomass"][0], ielev=fl["elevation"][0], islope=fl["slope"][0],
        ism=ism, ippt=ippt, ilai=ilai,
        vpd_stats=ds_sc.barra_stats["vpd"],
        tm_stats=ds_sc.barra_stats["tasmax"],
        u_stats=ds_sc.barra_stats["uas"],
        v_stats=ds_sc.barra_stats["vas"],
        w_stats=(float(stats["x_mean"][CH["WIND"]]), float(stats["x_std"][CH["WIND"]])),
        nd_stats=(float(stats["x_mean"][CH["NDVI"]]), float(stats["x_std"][CH["NDVI"]])),
        agb_stats=(float(ds_sc.agb_mean), float(ds_sc.agb_std)),
        elev_stats=(float(ds_sc.elevation_mean), float(ds_sc.elevation_std)),
        slope_stats=(float(ds_sc.slope_mean), float(ds_sc.slope_std)),
        sm_stats=(float(ds_sc.slow_mean[ism]), float(ds_sc.slow_std[ism])),
        ppt_stats=(float(ds_sc.slow_mean[ippt]), float(ds_sc.slow_std[ippt])),
        lai_stats=(float(ds_sc.slow_mean[ilai]), float(ds_sc.slow_std[ilai])),
        sm_thr_prob=thr_prob,
        xgb_thr_margin=xgb_thr_margin,
        xgb_cols=xgb_info["columns"],
        xgb_best_it=int(xgb_info["best_iteration"]),
        n_features=int(xgb_info["n_features"]),
        m20_day=m20_day, m20_pix=m20_pix, st20=st20,
    ))

    land_idx = np.full(land.shape, -1, dtype=np.int64)
    land_idx[land] = np.arange(int(land.sum()))
    qs = np.linspace(14, SIZE - 15, 8, dtype=int)
    qy, qx = np.meshgrid(qs, qs, indexing="ij")

    jobs = []
    sc_info = {}
    for sc in SCENARIOS:
        key = sc["key"]
        wy0, wx0 = sc["wy0"], sc["wx0"]
        d_start, d_end = sc["d_start"], sc["d_end"]
        d_trend0 = max(min_valid_day, d_start - PRE_DAYS)
        trend_days = np.arange(d_trend0, d_end + 1, dtype=np.int32)
        anim_offset = int(d_start - d_trend0)
        n_a = int(d_end - d_start + 1)

        sl = (slice(wy0, wy0 + SIZE), slice(wx0, wx0 + SIZE))
        py0, px0 = max(0, wy0 - PAD_DIST), max(0, wx0 - PAD_DIST)
        py1, px1 = min(H, wy0 + SIZE + PAD_DIST), min(W, wx0 + SIZE + PAD_DIST)
        sl_pad = (slice(py0, py1), slice(px0, px1))
        rel_sl = (slice(wy0 - py0, wy0 - py0 + SIZE), slice(wx0 - px0, wx0 - px0 + SIZE))

        wland = land[sl]
        pland = land[sl_pad]
        wr, wc = np.nonzero(wland)
        global_idx = ((wy0 + wr) * W + (wx0 + wc)).astype(np.int64)
        flat_idx = land_idx[sl][wland]
        sc_info[key] = (wland, trend_days, anim_offset, n_a)
        for ti, D_val in enumerate(trend_days):
            D = int(D_val)
            sm_vec = np.asarray(scores[day_to_row[D], flat_idx], dtype=np.float32)
            rec_pad = (np.asarray(y_arr[D - 3][sl_pad]) > 0) & pland
            rec = rec_pad[rel_sl] & wland
            yt = (np.asarray(y_arr[D][sl]) > 0) & wland
            jobs.append((
                sc, ti, D, times[D], wland, wr, wc, rel_sl, global_idx,
                sm_vec, rec_pad, rec, yt, D >= d_start, D == d_start, D == d_end, qy, qx,
            ))

    workers = min(int(os.environ.get("CACHE_WORKERS", 16)), len(jobs))
    print(f"Dispatching {len(jobs)} scenario-days across {workers} fork workers...", flush=True)
    results = {sc["key"]: {} for sc in SCENARIOS}
    static_by_sc = {}
    slow144_by_sc = {}
    with get_context("fork").Pool(workers, initializer=_cache_worker_init) as pool:
        for i, res in enumerate(pool.imap_unordered(_cache_one_day, jobs, chunksize=1), 1):
            k_res, ti_res, date_str, scalars, anim_b, static_b, slow144_b, max_dx = res
            results[k_res][ti_res] = (date_str, scalars, anim_b, max_dx)
            if static_b is not None:
                static_by_sc[k_res] = static_b
            if slow144_b is not None:
                slow144_by_sc[k_res] = slow144_b
            if i % 20 == 0 or i == len(jobs):
                print(f"  progress: {i}/{len(jobs)} scenario-days cached", flush=True)

    out = dict(
        land_overview=land[::16, ::16],
        hw_full=np.array(land.shape, dtype=np.int32),
        thr_prob=np.float32(thr_prob),
        thr_logit=np.float32(thr_logit),
        xgb_thr_margin=np.float32(xgb_thr_margin),
        xgb_thr_prob=np.float32(xgb_thr_prob),
        smolder_limits=SMOLDER_LIMITS,
        xgboost_limits=XGBOOST_LIMITS,
        persist_dist_limits=PERSIST_DIST_LIMITS,
        scenarios_meta=json.dumps(SCENARIOS),
    )

    for sc in SCENARIOS:
        key = sc["key"]
        wland, trend_days, anim_offset, n_a = sc_info[key]
        n_t = len(trend_days)
        p = f"{key}_"

        sm_cls = np.zeros((n_a, SIZE, SIZE), dtype=np.int8)
        xgb_cls = np.zeros((n_a, SIZE, SIZE), dtype=np.int8)
        p_cls = np.zeros((n_a, SIZE, SIZE), dtype=np.int8)
        recent = np.zeros((n_a, SIZE, SIZE), dtype=bool)
        target = np.zeros((n_a, SIZE, SIZE), dtype=bool)
        frp_map = np.zeros((n_a, SIZE // 2, SIZE // 2), dtype=np.float16)
        vpd_map = np.full((n_a, SIZE // 2, SIZE // 2), np.nan, dtype=np.float16)
        tmax_map = np.full((n_a, SIZE // 2, SIZE // 2), np.nan, dtype=np.float16)
        ppt_map = np.full((n_a, SIZE // 2, SIZE // 2), np.nan, dtype=np.float16)
        ndvi_map = np.full((n_a, SIZE // 2, SIZE // 2), np.nan, dtype=np.float16)
        ndvi_full = np.zeros((n_a, SIZE, SIZE), dtype=np.float16)
        sm_map = np.full((n_a, SIZE // 2, SIZE // 2), np.nan, dtype=np.float16)
        wind_quiver_u = np.zeros((n_a, 8, 8), dtype=np.float16)
        wind_quiver_v = np.zeros((n_a, 8, 8), dtype=np.float16)

        ser_keys = list(results[key][0][1].keys())
        ser = {sk: np.zeros(n_t, dtype=np.float32) for sk in ser_keys}
        dates_t = []
        max_dx = 0.0

        for ti in range(n_t):
            date_str, scalars, anim_b, dx = results[key][ti]
            dates_t.append(date_str)
            max_dx = max(max_dx, dx)
            for sk in ser_keys:
                ser[sk][ti] = scalars[sk]
            if anim_b is not None:
                ai = ti - anim_offset
                sm_cls[ai] = anim_b["sm_cls"]
                xgb_cls[ai] = anim_b["xgb_cls"]
                p_cls[ai] = anim_b["p_cls"]
                recent[ai] = anim_b["recent"]
                target[ai] = anim_b["y"]
                frp_map[ai] = anim_b["frp_map"]
                vpd_map[ai] = anim_b["vpd_map"]
                tmax_map[ai] = anim_b["tmax_map"]
                ppt_map[ai] = anim_b["ppt_map"]
                ndvi_map[ai] = anim_b["ndvi_map"]
                ndvi_full[ai] = anim_b["ndvi_full"]
                sm_map[ai] = anim_b["sm_map"]
                wind_quiver_u[ai] = anim_b["wind_quiver_u"]
                wind_quiver_v[ai] = anim_b["wind_quiver_v"]

        if m20_day is not None:
            assert max_dx < 1e-2, f"XGBoost score mismatch {max_dx} on {key}"

        out[p + "land"] = wland
        out[p + "sm_cls"] = sm_cls
        out[p + "xgb_cls"] = xgb_cls
        out[p + "p_cls"] = p_cls
        out[p + "recent"] = recent
        out[p + "y"] = target
        out[p + "frp_map"] = frp_map
        out[p + "vpd_map"] = vpd_map
        out[p + "tmax_map"] = tmax_map
        out[p + "ppt_map"] = ppt_map
        out[p + "ndvi_map"] = ndvi_map
        zoom_yx = _pick_zoom_25km(wland, target, recent, ndvi_map)
        zr0, zc0 = int(zoom_yx[0]), int(zoom_yx[1])
        ndvi_zoom = ndvi_full[:, zr0:zr0 + ZOOM_SIZE, zc0:zc0 + ZOOM_SIZE].astype(np.float16)
        out[p + "zoom_yx"] = zoom_yx
        out[p + "ndvi_zoom"] = ndvi_zoom
        out[p + "ndvi_zoom_bounds"] = _compute_ndvi_zoom_bounds(ndvi_zoom, wland[zr0:zr0 + ZOOM_SIZE, zc0:zc0 + ZOOM_SIZE])
        out[p + "sm_map"] = sm_map
        out[p + "wind_quiver_u"] = wind_quiver_u
        out[p + "wind_quiver_v"] = wind_quiver_v
        out[p + "quiver_coords"] = qs
        out[p + "trend_dates"] = np.array(dates_t)
        out[p + "trend_days"] = trend_days
        out[p + "anim_offset"] = np.int32(anim_offset)
        out[p + "n_anim"] = np.int32(n_a)
        for sk, arr in ser.items():
            out[p + sk] = arr
        for sk, arr in static_by_sc[key].items():
            out[p + sk] = arr if not isinstance(arr, str) else np.array(arr)
        for sk, arr in slow144_by_sc[key].items():
            out[p + sk] = arr

        print(
            f"cached {key}: {n_a} anim ({dates_t[anim_offset]}..{dates_t[-1]}), peak {int(ser['n_fire'].max())} px, "
            f"SM max {ser['s_catch'].max():.1f}% (red {ser['s_red_pct'].max():.1f}%), "
            f"XGB max {ser['xgb_catch'].max():.1f}% (red {ser['xgb_red_pct'].max():.1f}%), "
            f"slow144 {slow144_by_sc[key]['slow144_dates'][0]}..{slow144_by_sc[key]['slow144_dates'][-1]}, max|d_xgb|={max_dx:.5f}",
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"wrote cache {cache_path} ({os.path.getsize(cache_path) / (1024 * 1024):.2f} MB)", flush=True)


def _pick_zoom_25km(land, y_all, rec_all, ndvi_2x):
    """Select an active interior 25 x 25 km sub-window with strong fire spread and NDVI structure."""
    fire_sum = y_all.sum(axis=0).astype(np.float32) + 0.5 * rec_all.sum(axis=0).astype(np.float32)
    best_score, best_yx = -1.0, (96, 96)
    for r0 in range(30, SIZE - ZOOM_SIZE - 30, 2):
        for c0 in range(30, SIZE - ZOOM_SIZE - 30, 2):
            if land[r0:r0 + ZOOM_SIZE, c0:c0 + ZOOM_SIZE].mean() < 0.90:
                continue
            fs = float(fire_sum[r0:r0 + ZOOM_SIZE, c0:c0 + ZOOM_SIZE].sum())
            nd_p = ndvi_2x[:, r0 // 2:(r0 + ZOOM_SIZE) // 2, c0 // 2:(c0 + ZOOM_SIZE) // 2]
            fin = np.isfinite(nd_p)
            nd_std = float(np.nanstd(nd_p)) if fin.any() else 0.0
            score = fs * (1.0 + nd_std)
            if score > best_score:
                best_score = score
                best_yx = (r0, c0)
    return np.array(best_yx, dtype=np.int32)


def _compute_ndvi_zoom_bounds(ndvi_zoom, zoom_land, min_span=0.20):
    """Fixed per-scenario NDVI color limits so day-to-day vegetation changes stay comparable."""
    vals = ndvi_zoom[:, zoom_land].astype(np.float32)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.array([0.1, 0.85], dtype=np.float32)
    lo = float(np.percentile(vals, 2))
    hi = float(np.percentile(vals, 98))
    if hi - lo < min_span:
        mid = 0.5 * (lo + hi)
        lo = max(0.0, mid - 0.5 * min_span)
        hi = min(0.92, lo + min_span)
    lo = max(0.0, round(lo - 0.02, 2))
    hi = min(0.95, round(hi + 0.02, 2))
    if hi - lo < min_span:
        hi = min(0.95, lo + min_span)
    return np.array([lo, hi], dtype=np.float32)


def add_ndvi_zoom_to_cache(cache_path=CACHE):
    """Add native 1 km (25 x 25 px) causal NDVI model-input cubes and zoom boxes into existing cache."""
    _configure_causal_env()

    data = dict(np.load(cache_path, allow_pickle=False))
    sc_list = json.loads(str(data["scenarios_meta"]))
    ds_sc = _open_causal_dataset()
    for sc in sc_list:
        key = sc["key"]
        p = f"{key}_"
        land = data[p + "land"]
        y_all = data[p + "y"]
        rec_all = data[p + "recent"]
        ndvi_2x = data[p + "ndvi_map"]
        zoom_yx = _pick_zoom_25km(land, y_all, rec_all, ndvi_2x)
        zr0, zc0 = int(zoom_yx[0]), int(zoom_yx[1])
        offset = int(data[p + "anim_offset"])
        n_a = int(data[p + "n_anim"])
        t_days = data[p + "trend_days"]
        ndvi_zoom = np.zeros((n_a, ZOOM_SIZE, ZOOM_SIZE), dtype=np.float16)
        for ai in range(n_a):
            D = int(t_days[offset + ai])
            nd_raw = np.nan_to_num(ds_sc._ndvi_causal(D + 1, sc["wy0"], sc["wx0"])[-1], nan=0.0).astype(np.float32)
            ndvi_zoom[ai] = nd_raw[zr0:zr0 + ZOOM_SIZE, zc0:zc0 + ZOOM_SIZE].astype(np.float16)
        bounds = _compute_ndvi_zoom_bounds(ndvi_zoom, land[zr0:zr0 + ZOOM_SIZE, zc0:zc0 + ZOOM_SIZE])
        data[p + "zoom_yx"] = zoom_yx
        data[p + "ndvi_zoom"] = ndvi_zoom
        data[p + "ndvi_zoom_bounds"] = bounds
        print(f"added 1 km NDVI zoom for {key}: yx=({zr0}, {zc0}), bounds={bounds.tolist()}", flush=True)
    np.savez_compressed(cache_path, **data)
    print(f"updated {cache_path} ({os.path.getsize(cache_path) / (1024 * 1024):.2f} MB)", flush=True)


def _stripes(shape, mask):
    """Diagonal stripes in #74747A: ((row + col) % 5) < 2 on fire of next 3 days."""
    ii, jj = np.indices(shape)
    return mask & (((ii + jj) % 5) < 2)


def _degree_ticks(ax, wy0, wx0, lat_labels=True, fs=7.0):
    """Ticks in degrees matching grid: pixel i has its centre at i."""
    lon_l = LON0 + wx0 * PXLON
    lat_t = LAT0 - wy0 * PXLAT

    def pick(a, b):
        lo, hi = min(a, b), max(a, b)
        for step in (1.0, 0.5, 0.25):
            v = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
            if len(v) >= 2:
                return v
        return v

    vx = pick(lon_l, lon_l + (SIZE - 1) * PXLON)
    vy = pick(lat_t, lat_t - (SIZE - 1) * PXLAT)
    ax.set_xticks((vx - lon_l) / PXLON)
    ax.set_xticklabels([f"{v:g}\u00b0 E" for v in vx], fontsize=fs)
    ax.set_yticks((lat_t - vy) / PXLAT)
    ax.set_yticklabels([f"{abs(v):g}\u00b0 S" for v in vy] if lat_labels else [], fontsize=fs)
    ax.tick_params(length=2.2, width=0.55, labelsize=fs, pad=1.5, colors=INK)


def _draw_scale_bar(ax, px_len=50, label="50 km", fs=7.0):
    x0, y0 = 14, SIZE - 14
    ax.plot([x0, x0 + px_len], [y0, y0], color="black", lw=1.6, solid_capstyle="butt", zorder=8)
    ax.text(
        x0 + px_len / 2, y0 - 5, label, color=INK, fontsize=fs, fontweight="bold",
        ha="center", va="bottom", zorder=8,
        bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
    )


def _finish_geo_map(ax, land, recent, y, wy0, wx0, title, lat_labels=True, fs=7.0,
                    show_scale=True, wind=None, wind_scale=42.0, wind_width=0.0048):
    """Overlay future striped fire, past dark-grey fire, coastline, wind arrows, degree ticks & scale bar."""
    over = np.zeros(land.shape + (4,), dtype=np.float32)
    over[_stripes(land.shape, y & land)] = (*to_rgb(STRIPE), 1.0)
    over[recent & land] = (*to_rgb(PAST_FIRE), 1.0)
    ax.imshow(over, interpolation="none", zorder=5)
    if (~land).any():
        ax.contour(land.astype(float), levels=[0.5], colors="black", linewidths=0.7, zorder=6)
    if wind is not None:
        qu, qv, qs = wind
        draw_wind_quiver(ax, land, qu, qv, qs, scale=wind_scale, width=wind_width, zorder=7)
    ax.set_xlim(-0.5, SIZE - 0.5)
    ax.set_ylim(SIZE - 0.5, -0.5)
    _degree_ticks(ax, wy0, wx0, lat_labels=lat_labels, fs=fs)
    if title:
        ax.set_title(title, fontsize=fs + 0.4, fontweight="bold", color=INK, loc="left", pad=3.5)
    for sp in ax.spines.values():
        sp.set_color("#9A9AA0")
        sp.set_linewidth(0.6)
    if show_scale:
        _draw_scale_bar(ax, fs=fs)


def _draw_truth_map(ax, land, recent, y, wy0, wx0, title, lat_labels=True, fs=7.0,
                    show_scale=True, wind=None, wind_scale=42.0, wind_width=0.0048):
    """Draw observed fire map (D-2..D dark grey, D+1..D+3 striped) and wind arrows with no model classes."""
    ax.imshow(np.where(land, 1, 0), cmap=ListedColormap([OCEAN_BLUE, LAND]), vmin=-0.5, vmax=1.5, interpolation="none")
    _finish_geo_map(ax, land, recent, y, wy0, wx0, title, lat_labels, fs, show_scale, wind, wind_scale, wind_width)


def _draw_class_map(ax, land, cls_grid, recent, y, wy0, wx0, title, lat_labels=True, fs=7.0,
                    show_scale=False, wind=None, wind_scale=42.0, wind_width=0.0048):
    """Draw README-style rank-class map with striped future fire, filled past fire, coastline & wind arrows."""
    ax.imshow(np.where(land, cls_grid + 1, 0), cmap=RISK_CMAP, vmin=-0.5, vmax=6.5, interpolation="none")
    _finish_geo_map(ax, land, recent, y, wy0, wx0, title, lat_labels, fs, show_scale, wind, wind_scale, wind_width)


def _draw_zoom_box(ax, r0, c0, box_sz=ZOOM_SIZE, factor=1.0, lw=1.5):
    """Draw a red square outlining the 25 x 25 km NDVI zoom sub-window."""
    ax.add_patch(
        Rectangle(
            (c0 / factor - 0.5, r0 / factor - 0.5),
            box_sz / factor,
            box_sz / factor,
            edgecolor=ZOOM_COL,
            facecolor="none",
            lw=lw,
            zorder=10,
        )
    )


def _draw_locator_inset(ax, land_overview, sc, zoom_yx=None):
    """Draw Australia locator map with 224 x 224 km scenario window and red 25 x 25 km outline."""
    ov_rgb = np.where(land_overview[:, :, None], np.array([[[0.92, 0.92, 0.93]]]), np.array([[[0.81, 0.88, 0.93]]]))
    ax.imshow(ov_rgb, interpolation="nearest")
    ax.contour(land_overview.astype(float), levels=[0.5], colors="#40454E", linewidths=0.55)
    win_x, win_y, win_s = sc["wx0"] / 16.0, sc["wy0"] / 16.0, SIZE / 16.0
    if zoom_yx is None:
        ax.add_patch(Rectangle((win_x, win_y), win_s, win_s, edgecolor=ZOOM_COL, facecolor=ZOOM_COL, alpha=0.25, lw=1.4))
        ax.add_patch(Rectangle((win_x, win_y), win_s, win_s, edgecolor=ZOOM_COL, facecolor="none", lw=1.4))
    else:
        ax.add_patch(Rectangle((win_x, win_y), win_s, win_s, edgecolor="#4A5568", facecolor="#4A5568", alpha=0.16, lw=0.9))
        ax.add_patch(Rectangle((win_x, win_y), win_s, win_s, edgecolor="#4A5568", facecolor="none", lw=0.9))
        zr0, zc0 = int(zoom_yx[0]), int(zoom_yx[1])
        zx_c = (sc["wx0"] + zc0 + ZOOM_SIZE * 0.5) / 16.0
        zy_c = (sc["wy0"] + zr0 + ZOOM_SIZE * 0.5) / 16.0
        box_ov = max(ZOOM_SIZE / 16.0, 7.5)
        ax.add_patch(
            Rectangle(
                (zx_c - box_ov * 0.5, zy_c - box_ov * 0.5),
                box_ov,
                box_ov,
                edgecolor=ZOOM_COL,
                facecolor="none",
                lw=1.8,
                zorder=8,
            )
        )
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#8D939E"); sp.set_linewidth(0.65)


def _draw_scorecard(fig, bbox, n_fire, col_specs, row_specs, weather_str, fs=6.7):
    """Draw a clean, aligned comparison scorecard for daily fire capture and weather."""
    ax = fig.add_axes(bbox, facecolor="white")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#9A9AA0"); sp.set_linewidth(0.75)

    # Shaded top header band
    ax.add_patch(Rectangle((0.0, 0.80), 1.0, 0.20, facecolor="#F3F5F8", edgecolor="none", zorder=1))
    ax.plot([0.0, 1.0], [0.80, 0.80], color="#CFD5DE", lw=0.7, zorder=2)
    ax.text(0.035, 0.90, f"Next 3 days: {n_fire:,} fire px".replace(",", " "), fontsize=fs + 0.15, fontweight="bold",
            color=INK, ha="left", va="center", zorder=3)

    # Column header band with model colors matching maps & line plots
    col_xs = [0.515, 0.705, 0.895]
    ax.text(0.035, 0.695, "Fire caught (%)", fontsize=fs - 0.3, fontweight="bold", color="#4A5568", ha="left", va="center", zorder=3)
    for cx, (cname, ccol) in zip(col_xs, col_specs):
        ax.text(cx, 0.705, cname, fontsize=fs - 0.2, fontweight="bold", color=ccol, ha="center", va="center", zorder=3)
        ax.plot([cx - 0.072, cx + 0.072], [0.625, 0.625], color=ccol, lw=1.7, solid_capstyle="butt", zorder=3)

    # 3 aligned metric rows with soft highlight on best model score when n_fire > 0
    row_ys = [0.515, 0.380, 0.245]
    tints = {"#5F5F64": "#EFEFF2", "#1A6FAA": "#E8F3FB", "#2E7D4F": "#E8F5ED"}
    for ry, (rlabel, rvals, is_pct_small) in zip(row_ys, row_specs):
        ax.text(0.035, ry, rlabel, fontsize=fs - 0.2, color=INK, ha="left", va="center", zorder=3)
        vmax = max(rvals) if n_fire > 0 else -1.0
        for cx, val, (_, ccol) in zip(col_xs, rvals, col_specs):
            is_best = (n_fire > 0) and (vmax > 0.0) and (abs(val - vmax) < 1e-6)
            if is_best:
                ax.add_patch(Rectangle((cx - 0.082, ry - 0.056), 0.164, 0.112,
                                       facecolor=tints.get(ccol, "#F1F3F6"), edgecolor="none", zorder=1))
            vtxt = f"{_fmt_pct(val)}%" if is_pct_small else f"{val:.0f}%"
            ax.text(cx, ry, vtxt, fontsize=fs - 0.1, fontweight="bold" if is_best else "normal",
                    color=INK, ha="center", va="center", zorder=3)

    # Clean bottom weather & fuel strip
    ax.add_patch(Rectangle((0.0, 0.0), 1.0, 0.165, facecolor="#FAFBFD", edgecolor="none", zorder=1))
    ax.plot([0.0, 1.0], [0.165, 0.165], color="#CFD5DE", lw=0.65, zorder=2)
    ax.text(0.035, 0.082, weather_str, fontsize=fs - 0.35, color="#2D3748", ha="left", va="center", zorder=3)


def _draw_ndvi_australia_inset(fig, card_bbox, ndvi_zoom, zoom_land, bounds, sc, zoom_yx,
                               land_overview, title, fs=6.8, layout="mp4"):
    """Draw framed 25 x 25 km native 1 km NDVI zoom with Australia locator in its corner."""
    cx0, cy0, cw, ch = card_bbox
    bg = fig.add_axes(card_bbox, facecolor="white")
    bg.set_xlim(0.0, 1.0); bg.set_ylim(0.0, 1.0)
    bg.set_xticks([]); bg.set_yticks([])
    for sp in bg.spines.values():
        sp.set_color("#9A9AA0"); sp.set_linewidth(0.75)

    bg.text(0.035, 0.968, title, fontsize=fs + 0.15, fontweight="bold", color=INK, ha="left", va="top")

    vmin, vmax = float(bounds[0]), float(bounds[1])
    cm_ndvi = plt.get_cmap("YlGn").copy()
    cm_ndvi.set_bad(OCEAN_BLUE)
    nd_vals = ndvi_zoom[zoom_land].astype(np.float32)
    nd_mean = float(np.nanmean(nd_vals)) if nd_vals.size else 0.0
    nd_lo = float(np.nanmin(nd_vals)) if nd_vals.size else vmin
    nd_hi = float(np.nanmax(nd_vals)) if nd_vals.size else vmax

    if layout == "mp4":
        zw = 0.124
        zh = zw * 10.0 / 5.625  # 179 x 179 px exact square
        y_z_bot = cy0 + ch - 0.044 - zh
        ax_z = fig.add_axes([cx0 + 0.010, y_z_bot, zw, zh])
        cax = fig.add_axes([cx0 + 0.010 + zw + 0.008, y_z_bot + 0.005, 0.009, zh - 0.010])
        ori = "vertical"
        # Bigger Australia locator docked cleanly in bottom-right corner of the inset card
        aw = 0.134
        ah = 0.184
        ax_aus = fig.add_axes([cx0 + cw - 0.008 - aw, cy0 + 0.006, aw, ah])
        bg.text(0.035, 0.378, "Red frame:\n25 x 25 km zoom\n1 px = 1 x 1 km\n"
                             f"Mean: {nd_mean:.2f}\nRange: {nd_lo:.2f}..{nd_hi:.2f}",
                fontsize=fs - 0.35, color=INK, ha="left", va="top", linespacing=1.24)
        bg.text(0.035, 0.036, "Australia locator\n(same red outline)", fontsize=fs - 0.55,
                color=ZOOM_COL, fontweight="bold", ha="left", va="bottom", linespacing=1.15)
    else:
        # GIF inset card: 25x25 km NDVI on top-left + horizontal colorbar; bigger Australia in bottom-right corner
        fig_w, fig_h = fig.get_size_inches()
        zw = 0.136
        zh = zw * fig_w / fig_h
        ax_z = fig.add_axes([cx0 + 0.010, cy0 + ch - 0.042 - zh, zw, zh])
        cax = fig.add_axes([cx0 + 0.010, cy0 + 0.072, zw, 0.018])
        ori = "horizontal"
        aw = 0.134
        ah = aw * (218.0 / 257.0) * (fig_w / fig_h)
        ax_aus = fig.add_axes([cx0 + cw - 0.008 - aw, cy0 + 0.010, aw, min(ah, ch * 0.58)])
        bg.text(0.545, 0.855, f"Red frame: 25 x 25 km\nMean NDVI: {nd_mean:.2f}\nRange: {nd_lo:.2f}..{nd_hi:.2f}\n1 px = 1 x 1 km",
                fontsize=fs - 0.45, color=INK, ha="left", va="top", linespacing=1.24)
        bg.text(0.035, 0.018, "NDVI input", fontsize=fs - 0.65, color="#4A5568", ha="left", va="bottom")

    im = ax_z.imshow(np.ma.masked_where(~zoom_land, ndvi_zoom.astype(np.float32)),
                     cmap=cm_ndvi, vmin=vmin, vmax=vmax, interpolation="none")
    if (~zoom_land).any():
        ax_z.contour(zoom_land.astype(float), levels=[0.5], colors="black", linewidths=0.5)
    # 5 km scalebar (5 pixels at 1 km resolution)
    ax_z.plot([1.5, 6.5], [ZOOM_SIZE - 2.2, ZOOM_SIZE - 2.2], color="black", lw=1.6, solid_capstyle="butt", zorder=9)
    ax_z.text(4.0, ZOOM_SIZE - 3.1, "5 km", color=INK, fontsize=max(fs - 0.5, 6.4), fontweight="bold",
              ha="center", va="bottom", zorder=9,
              bbox=dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88))
    ax_z.set_xticks([]); ax_z.set_yticks([])
    for sp in ax_z.spines.values():
        sp.set_color(ZOOM_COL); sp.set_linewidth(2.0)

    cb = plt.colorbar(im, cax=cax, orientation=ori)
    mid_v = 0.5 * (vmin + vmax)
    cb.set_ticks([vmin, mid_v, vmax])
    cb.set_ticklabels([f"{vmin:.2f}", f"{mid_v:.2f}", f"{vmax:.2f}"])
    cb.ax.tick_params(labelsize=max(fs - 0.5, 6.4), length=2.0, width=0.5, pad=1.5, colors=INK)
    cb.outline.set_linewidth(0.5); cb.outline.set_edgecolor("#9A9AA0")

    _draw_locator_inset(ax_aus, land_overview, sc, zoom_yx=zoom_yx)


def _draw_scalar_field(ax, arr, land2, cmap_name, vmin, vmax, title="", fs=7.0, cbar_ax=None, cbar_ticks=None):
    """Draw a scalar spatial map masked to land over ocean blue with coastline."""
    cm_obj = plt.get_cmap(cmap_name).copy()
    cm_obj.set_bad(OCEAN_BLUE)
    im = ax.imshow(np.ma.masked_where(~land2, arr), cmap=cm_obj, vmin=vmin, vmax=vmax, interpolation="nearest")
    if (~land2).any():
        ax.contour(land2.astype(float), levels=[0.5], colors="black", linewidths=0.45)
    if title:
        ax.set_title(title, fontsize=fs, fontweight="bold", color=INK, loc="left", pad=2.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#9A9AA0"); sp.set_linewidth(0.55)
    if cbar_ax is not None:
        cb = plt.colorbar(im, cax=cbar_ax)
        if cbar_ticks is not None:
            cb.set_ticks(cbar_ticks)
        cb.ax.tick_params(labelsize=max(fs - 0.4, 6.6), length=2.0, width=0.5, pad=1.5, colors=INK)
        cb.outline.set_linewidth(0.5)
        cb.outline.set_edgecolor("#9A9AA0")


def _draw_lc_map(ax, lc_grid, title="", fs=7.0):
    ax.imshow(lc_grid, cmap=LC_CMAP, vmin=-0.5, vmax=len(LC_GROUPS) + 0.5, interpolation="none")
    land2 = lc_grid > 0
    if (~land2).any():
        ax.contour(land2.astype(float), levels=[0.5], colors="black", linewidths=0.45)
    if title:
        ax.set_title(title, fontsize=fs, fontweight="bold", color=INK, loc="left", pad=2.5)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#9A9AA0"); sp.set_linewidth(0.55)


def _clean_trend_axis(ax, dates, show_xticklabels=False, fs=7.0, max_ticks=5):
    _style_white(ax, grid=True, fs=fs, show_bottom=True, show_left=True)
    ax.set_xlim(-0.5, len(dates) - 0.5)
    step = max(1, int(np.ceil((len(dates) - 1) / max(max_ticks - 1, 1))))
    ticks = np.arange(0, len(dates), step)
    if len(dates) - 1 not in ticks and (len(dates) - 1 - ticks[-1]) >= max(3, int(round(step * 0.65))):
        ticks = np.append(ticks, len(dates) - 1)
    ax.set_xticks(ticks)
    if show_xticklabels:
        ax.set_xticklabels([dates[k][5:] for k in ticks], fontsize=fs)
    else:
        ax.set_xticklabels([])


def _draw_slow144_panel(ax, data, sc_key, play_day=None, day_col="#A60E00", fs=7.0,
                       title="(h) Slow branch (144 d): soil moisture, 8d rain & LAI",
                       show_legend=True):
    """Plot the full 144-day (18 x 8d) slow-branch curve aligned by calendar day with shaded scenario span."""
    p = f"{sc_key}_"
    s_days = data[p + "slow144_days"].astype(np.float64)
    s_dates = [str(d) for d in data[p + "slow144_dates"]]
    sm144 = data[p + "slow144_sm"].astype(np.float64)
    lai144 = data[p + "slow144_lai"].astype(np.float64)
    ppt144 = data[p + "slow144_ppt"].astype(np.float64)

    t_days = data[p + "trend_days"].astype(np.float64)
    offset = int(data[p + "anim_offset"])
    d_anim0, d_anim1 = float(t_days[offset]), float(t_days[-1])

    _style_white(ax, grid=True, fs=fs, show_bottom=True, show_left=True)
    ax.axvspan(d_anim0 - 0.5, d_anim1 + 0.5, color="#FDEBD0", alpha=0.65, zorder=0)
    if play_day is not None:
        ax.axvline(float(play_day), color=day_col, lw=1.4, alpha=0.90, zorder=7)

    ax_r = ax.twinx()
    ax_r.bar(s_days, ppt144, width=5.6, color="#63B3ED", alpha=0.45, label="Rain", zorder=1)
    ppt_top = max(float(np.nanmax(ppt144)), 10.0)
    ax_r.set_ylim(0, ppt_top * 1.48)
    ax_r.set_ylabel("8d Rain (mm)", fontsize=fs, color=INK, labelpad=2.5)
    _style_white(ax_r, grid=False, fs=fs, show_bottom=False, show_left=False)

    ax.set_zorder(ax_r.get_zorder() + 1)
    ax.patch.set_alpha(0.0)

    ax.plot(s_days, sm144, color=ACCENT, lw=1.6, marker="o", ms=2.2, label="SM", zorder=4)
    lai_scale = max(4.5, float(np.nanmax(lai144)) * 1.05)
    ax.plot(s_days, lai144 / lai_scale, color="#1E6B3A", lw=1.4, ls="--", label="LAI", zorder=3)
    # Show NDVI on the fast/recent window inside the shaded region
    ndvi_t = data[p + "ndvi_mean"].astype(np.float64)
    ok_nd = np.isfinite(ndvi_t)
    if ok_nd.any():
        ax.plot(t_days[ok_nd], ndvi_t[ok_nd], color="#2E7D4F", lw=1.5, label="NDVI", zorder=5)

    x_lo = float(s_days[0]) - 5.0
    x_hi = max(float(s_days[-1]), d_anim1) + 4.0
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(-0.02, 1.38)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.set_ylabel("SM / NDVI", fontsize=fs, color=INK)

    # Pick 4 evenly spaced calendar dates along the 144-day axis
    idxs = np.linspace(0, len(s_days) - 1, 4, dtype=int)
    ax.set_xticks(s_days[idxs])
    ax.set_xticklabels([s_dates[i][5:] for i in idxs], fontsize=fs)

    if show_legend:
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(
            h1 + h2, l1 + l2, loc="upper left", ncol=4, frameon=False,
            fontsize=max(fs - 0.3, 6.4), handlelength=1.0, columnspacing=0.6, borderaxespad=0.2,
        )
    if title:
        ax.set_title(title, fontsize=fs + 0.5, fontweight="bold", color=INK, loc="left", pad=3)


def _legend_handles(include_zoom=True):
    handles = [Patch(facecolor=c, edgecolor="#9A9AA0", lw=0.3, label=w) for c, w in zip(RAMP_WEB[::-1] + [LAND], RISK_WORDS)]
    handles += [
        Patch(facecolor=PAST_FIRE, label="fire of the 3 days before"),
        Patch(facecolor=LAND, edgecolor=STRIPE, hatch="////", linewidth=0, label="fire of the next 3 days"),
        Patch(facecolor=OCEAN_BLUE, edgecolor="#9A9AA0", lw=0.3, label="ocean"),
        wind_legend_handle("10 m wind"),
    ]
    if include_zoom:
        handles.append(Patch(facecolor="none", edgecolor=ZOOM_COL, lw=1.6, label="25 x 25 km NDVI zoom"))
    return handles


def _fmt_pct(v):
    return f"{v:.1f}" if v < 10.0 else f"{v:.0f}"


def _model_meta(model_name):
    if model_name == "compare":
        return dict(
            mode="compare",
            label="SMOLDER & XGBoost",
            short="SM / XGB",
            mp4_title="SMOLDER vs XGBoost 2020: Fire, Wind, Risk & Inputs",
            gif_title="SMOLDER vs XGBoost 2020: Fire, Wind & Risk",
            strip_title="SMOLDER vs XGBoost 2020 Overview: Fire, Wind, Risk Classes & Trends",
            suffix="",
        )
    if model_name == "xgboost":
        return dict(
            mode="single",
            label="XGBoost",
            short="XGB",
            mp4_title="XGBoost 2020: Risk Classes, Persistence & Causal Inputs",
            gif_title="XGBoost 2020: Risk Classes & Persistence",
            strip_title="XGBoost 2020 Overview: 2019 Risk Classes, Persistence & Input Trends",
            map_a_title="(a) XGBoost (2019 classes) & wind",
            gif_map_a_title="(a) XGBoost (2019 classes) & 10 m wind",
            strip_col_a="XGBoost (2019 classes)",
            line_col=TREE_COL,
            cls_key="xgb_cls",
            catch_key="xgb_catch",
            red_key="xgb_red_pct",
            any_key="xgb_any_pct",
            suffix="_xgboost",
        )
    return dict(
        mode="single",
        label="SMOLDER",
        short="SM",
        mp4_title="SMOLDER 2020: Risk Classes, Persistence & Causal Inputs",
        gif_title="SMOLDER 2020: Risk Classes & Persistence",
        strip_title="SMOLDER 2020 Overview: 2019 Risk Classes, Persistence & Causal Input Trends",
        map_a_title="(a) SMOLDER (2019 classes) & wind",
        gif_map_a_title="(a) SMOLDER (2019 classes) & 10 m wind",
        strip_col_a="SMOLDER (2019 classes)",
        line_col=ACCENT,
        cls_key="sm_cls",
        catch_key="s_catch",
        red_key="s_red_pct",
        any_key="s_any_pct",
        suffix="_smolder",
    )


def _render_context_intro_frame(data, sc, sc_idx, n_sc, dpi=144):
    """Render one 1440 x 810 static/slow input context slide shown before a scenario's daily animation."""
    from PIL import Image

    key = sc["key"]
    p = f"{key}_"
    land = data[p + "land"]
    land2 = land.reshape(SIZE // 2, 2, SIZE // 2, 2).any(axis=(1, 3))
    dates = [str(d) for d in data[p + "trend_dates"]]
    offset = int(data[p + "anim_offset"])
    kg_label = str(data[p + "kg_label"])
    lc_top = str(data[p + "lc_top"])

    fuel_age = data[p + "fuel_age_map"].astype(np.float32)
    agb = data[p + "agb_map"].astype(np.float32)
    lai = data[p + "lai_map"].astype(np.float32)
    elev = data[p + "elev_map"].astype(np.float32)
    slope = data[p + "slope_map"].astype(np.float32)
    lc_g = data[p + "lc_map"]

    FS = 7.2
    fig = plt.figure(figsize=(10.0, 5.625), dpi=dpi, facecolor="white")

    # ---- Top Banner
    fig.text(0.044, 0.958, "Scenario Context: Static Inputs & 144-Day Lead-Up",
             fontsize=10.2, fontweight="bold", color=INK, va="center")
    fig.text(
        0.460, 0.958, f"{sc_idx + 1}/{n_sc}: {sc['title']}",
        fontsize=7.6, fontweight="bold", color="white", va="center",
        bbox=dict(boxstyle="square,pad=0.24", facecolor=sc["badge_col"], edgecolor="none"),
    )
    lat_c = LAT0 - (sc["wy0"] + SIZE / 2) * PXLAT
    lon_c = LON0 + (sc["wx0"] + SIZE / 2) * PXLON
    fig.text(
        0.044, 0.916,
        f"{sc['subtitle']} ({abs(lat_c):.1f}\u00b0 S, {lon_c:.1f}\u00b0 E; 224 x 224 km)  |  {kg_label}  |  {lc_top}",
        fontsize=7.5, color=INK, va="center",
    )
    fig.text(
        0.980, 0.938, f"Context ({dates[offset][5:]}..{dates[-1][5:]})",
        fontsize=8.0, fontweight="bold", color="white", ha="right", va="center",
        bbox=dict(boxstyle="square,pad=0.24", facecolor=ACCENT, edgecolor="none"),
    )

    # ---- 3 cols x 2 rows of static/slow maps with vertical colorbars on right of each continuous panel
    sub_w = 0.104
    sub_h = sub_w * 10.0 / 5.625  # exact square (~0.185 = 150 px)
    col_x = [0.044, 0.236, 0.428]
    row_y = [0.666, 0.425]

    _, agb_hi = _finite_bounds(agb, land2, hi_pct=98, min_span=25.0, floor_zero=True)
    _, lai_hi = _finite_bounds(lai, land2, hi_pct=98, min_span=1.0, floor_zero=True)
    el_lo, el_hi = _finite_bounds(elev, land2, lo_pct=2, hi_pct=98, min_span=50.0)
    _, sl_hi = _finite_bounds(slope, land2, hi_pct=98, min_span=1.5, floor_zero=True)

    specs = [
        (0, 0, "(a) Fuel age (yr)", fuel_age, "YlOrBr_r", 0.0, 3.0, [0, 1.5, 3]),
        (1, 0, "(b) Biomass (Mg/ha)", agb, "YlGn", 0.0, agb_hi, None),
        (2, 0, "(c) Leaf area index (500 m)", lai, "YlGn", 0.0, lai_hi, None),
        (0, 1, "(d) Elevation (m)", elev, "terrain", el_lo, el_hi, None),
        (1, 1, "(e) Terrain slope (deg)", slope, "YlOrRd", 0.0, sl_hi, None),
    ]
    for ci, ri, ttl, arr, cm, vlo, vhi, tks in specs:
        ax = fig.add_axes([col_x[ci], row_y[ri], sub_w, sub_h])
        cax = fig.add_axes([col_x[ci] + sub_w + 0.006, row_y[ri], 0.009, sub_h])
        _draw_scalar_field(ax, arr, land2, cm, vlo, vhi, title=ttl, fs=FS, cbar_ax=cax, cbar_ticks=tks)
        if ci == 2 and ri == 0 and (p + "zoom_yx") in data:
            zr0, zc0 = data[p + "zoom_yx"]
            _draw_zoom_box(ax, int(zr0), int(zc0), factor=2.0, lw=1.3)

    ax_lc = fig.add_axes([col_x[2], row_y[1], sub_w, sub_h])
    _draw_lc_map(ax_lc, lc_g, title="(f) Land cover (LC100)", fs=FS)
    if (p + "zoom_yx") in data:
        zr0, zc0 = data[p + "zoom_yx"]
        _draw_zoom_box(ax_lc, int(zr0), int(zc0), factor=2.0, lw=1.3)

    # ---- Right column: Land cover legend + scenario summary + Australia locator
    lc_handles = [Patch(facecolor=c, edgecolor="#9A9AA0", lw=0.3, label=lbl) for lbl, _, c in LC_GROUPS]
    fig.legend(
        handles=lc_handles, loc="upper left", bbox_to_anchor=(0.618, 0.865),
        ncol=1, frameon=False, fontsize=FS, handlelength=1.1, labelspacing=0.20,
        handletextpad=0.45, borderaxespad=0.0, title="Land cover classes", title_fontsize=FS + 0.3,
    )

    nf_peak = int(data[p + "n_fire"][offset:].max())
    fa_med = float(np.nanmedian(fuel_age[land2]))
    agb_mean = float(np.nanmean(agb[land2]))
    el_mean = float(np.nanmean(elev[land2]))
    sl_mean = float(np.nanmean(slope[land2]))
    lai_mean = float(np.nanmean(lai[land2]))
    summary_text = (
        f"Static & slow window summary\n"
        f"Fuel age median: {fa_med:.2f} yr (0..3 yr)\n"
        f"Biomass mean: {agb_mean:.0f} Mg/ha\n"
        f"500 m LAI mean: {lai_mean:.2f}\n"
        f"Elev / slope mean: {el_mean:.0f} m / {sl_mean:.1f}\u00b0\n"
        f"Peak 3d fire: {nf_peak:,} px"
    ).replace(",", " ")
    fig.text(
        0.785, 0.848, summary_text, fontsize=FS, color=INK, va="top", linespacing=1.28,
        bbox=dict(boxstyle="square,pad=0.30", facecolor="white", edgecolor="black", lw=0.65),
    )

    ax_loc = fig.add_axes([0.790, 0.395, 0.175, 0.245])
    zoom_yx = data[p + "zoom_yx"] if (p + "zoom_yx") in data else None
    _draw_locator_inset(ax_loc, data["land_overview"], sc, zoom_yx=zoom_yx)

    # ---- Bottom full-width 144-day slow-branch pre-fire drying curve
    ax_h = fig.add_axes([0.056, 0.068, 0.875, 0.255])
    _draw_slow144_panel(
        ax_h, data, key, play_day=None, fs=FS,
        title="(g) Slow branch look-back (144 days = 18 x 8-day steps): SM, 8d rain, LAI & shaded forecast clip",
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def _render_mp4_frame(data, sc, sc_idx, n_sc, ai, model_name, dpi=144):
    """Render one 1440 x 810 daily dashboard frame in white README style (min 7.0 pt = 14.0 px)."""
    from PIL import Image

    m = _model_meta(model_name)
    key = sc["key"]
    p = f"{key}_"
    land = data[p + "land"]
    sm_cls = data[p + "sm_cls"][ai]
    xgb_cls = data[p + "xgb_cls"][ai]
    p_cls = data[p + "p_cls"][ai]
    recent = data[p + "recent"][ai]
    y = data[p + "y"][ai]
    frp_thumb = data[p + "frp_map"][ai].astype(np.float32)
    vpd_thumb = data[p + "vpd_map"][ai].astype(np.float32)
    tmax_thumb = data[p + "tmax_map"][ai].astype(np.float32)
    ppt_thumb = data[p + "ppt_map"][ai].astype(np.float32)
    ndvi_thumb = data[p + "ndvi_map"][ai].astype(np.float32)
    sm_thumb = data[p + "sm_map"][ai].astype(np.float32)
    qu = data[p + "wind_quiver_u"][ai].astype(np.float32)
    qv = data[p + "wind_quiver_v"][ai].astype(np.float32)
    qs = data[p + "quiver_coords"]

    offset = int(data[p + "anim_offset"])
    n_anim = int(data[p + "n_anim"])
    ti = offset + ai
    dates = [str(d) for d in data[p + "trend_dates"]]
    t_days = data[p + "trend_days"]
    date_str = dates[ti]
    cur_day = int(t_days[ti])
    kg_label = str(data[p + "kg_label"])

    n_fire = int(data[p + "n_fire"][ti])
    s_red, s_any, s_catch = float(data[p + "s_red_pct"][ti]), float(data[p + "s_any_pct"][ti]), float(data[p + "s_catch"][ti])
    x_red, x_any, x_catch = float(data[p + "xgb_red_pct"][ti]), float(data[p + "xgb_any_pct"][ti]), float(data[p + "xgb_catch"][ti])
    p_red, p_any, p_catch = float(data[p + "p_red_pct"][ti]), float(data[p + "p_any_pct"][ti]), float(data[p + "p_catch"][ti])
    wind_ms = float(data[p + "wind_mean"][ti])
    wind_to = wind_to_compass(float(data[p + "wind_u"][ti]), float(data[p + "wind_v"][ti]))
    vpd_kpa = float(data[p + "vpd_mean"][ti])
    tmax_c = float(data[p + "tmax_mean"][ti])
    frp_gw = float(data[p + "frp_gw"][ti])
    sm_val = float(data[p + "sm_mean"][ti])
    ppt_mm = float(data[p + "ppt_mean"][ti])

    # 10.0 x 5.625 in @ 144 dpi = exact 1440 x 810 px. Min font 7.0 pt = 14.0 px.
    FS = 7.0
    fig = plt.figure(figsize=(10.0, 5.625), dpi=dpi, facecolor="white")

    # ---- Top Banner
    fig.text(0.042, 0.958, m["mp4_title"], fontsize=10.2, fontweight="bold", color=INK, va="center")
    fig.text(
        0.548, 0.958, f"{sc_idx + 1}/{n_sc}: {sc['title']}",
        fontsize=7.6, fontweight="bold", color="white", va="center",
        bbox=dict(boxstyle="square,pad=0.24", facecolor=sc["badge_col"], edgecolor="none"),
    )
    lat_c = LAT0 - (sc["wy0"] + SIZE / 2) * PXLAT
    lon_c = LON0 + (sc["wx0"] + SIZE / 2) * PXLON
    fig.text(
        0.042, 0.916,
        f"{sc['subtitle']} ({abs(lat_c):.1f}\u00b0 S, {lon_c:.1f}\u00b0 E; 224 x 224 km)  |  {kg_label}  |  "
        f"Wind {wind_ms:.1f} m/s toward {wind_to}",
        fontsize=7.5, color=INK, va="center",
    )
    day_col = "#A60E00" if n_fire >= 200 else ACCENT
    fig.text(
        0.982, 0.938, f"{date_str} ({ai + 1}/{n_anim})",
        fontsize=8.3, fontweight="bold", color="white", ha="right", va="center",
        bbox=dict(boxstyle="square,pad=0.26", facecolor=day_col, edgecolor="none"),
    )

    land2 = land.reshape(SIZE // 2, 2, SIZE // 2, 2).any(axis=(1, 3))
    if (p + "zoom_yx") in data:
        zoom_yx = data[p + "zoom_yx"]
        zr0, zc0 = int(zoom_yx[0]), int(zoom_yx[1])
        ndvi_zoom = data[p + "ndvi_zoom"][ai].astype(np.float32)
        ndvi_z_bounds = data[p + "ndvi_zoom_bounds"]
    else:
        zoom_yx = np.array([96, 96], dtype=np.int32)
        zr0, zc0 = 96, 96
        ndvi_zoom = np.repeat(np.repeat(ndvi_thumb, 2, axis=0), 2, axis=1)[zr0:zr0 + ZOOM_SIZE, zc0:zc0 + ZOOM_SIZE]
        ndvi_z_bounds = np.array([0.1, 0.85], dtype=np.float32)
    land_zoom = land[zr0:zr0 + ZOOM_SIZE, zc0:zc0 + ZOOM_SIZE]
    weather_card_str = f"VPD {vpd_kpa:.1f} kPa  |  Tmax {tmax_c:.0f}\u00b0C  |  SM {sm_val:.2f}"

    if m["mode"] == "compare":
        # 4 maps side by side: (a) Fire (3d) & wind -> (b) Persistence -> (c) SMOLDER -> (d) XGBoost
        mw, mh = 0.120, 0.120 * 10.0 / 5.625  # ~0.2133 (173 x 173 px)
        my = 0.614
        w_arg = (qu, qv, qs)
        ax_a = fig.add_axes([0.036, my, mw, mh])
        _draw_truth_map(
            ax_a, land, recent, y, sc["wy0"], sc["wx0"],
            "(a) Fire (3d) & 10 m wind", lat_labels=True, fs=FS, show_scale=True, wind=w_arg, wind_scale=44, wind_width=0.0052,
        )
        _draw_zoom_box(ax_a, zr0, zc0, factor=1.0, lw=1.4)
        _draw_class_map(
            fig.add_axes([0.164, my, mw, mh]), land, p_cls, recent, y, sc["wy0"], sc["wx0"],
            "(b) Persistence (2019)", lat_labels=False, fs=FS, show_scale=False, wind=w_arg, wind_scale=44, wind_width=0.0052,
        )
        _draw_class_map(
            fig.add_axes([0.292, my, mw, mh]), land, sm_cls, recent, y, sc["wy0"], sc["wx0"],
            "(c) SMOLDER (2019)", lat_labels=False, fs=FS, show_scale=False, wind=w_arg, wind_scale=44, wind_width=0.0052,
        )
        _draw_class_map(
            fig.add_axes([0.420, my, mw, mh]), land, xgb_cls, recent, y, sc["wy0"], sc["wx0"],
            "(d) XGBoost (2019)", lat_labels=False, fs=FS, show_scale=False, wind=w_arg, wind_scale=44, wind_width=0.0052,
        )

        # Horizontal 3-column legend neatly tucked under the 4 map columns
        fig.legend(
            handles=_legend_handles(include_zoom=True), loc="upper left", bbox_to_anchor=(0.034, 0.562),
            ncol=3, frameon=False, fontsize=6.7, handlelength=1.05, labelspacing=0.14,
            handletextpad=0.36, columnspacing=0.90, borderaxespad=0.0,
        )

        # 3 cols x 2 rows = 6 dynamic spatial inputs (224 km window, with red 25 km zoom frame on NDVI)
        drivers = [
            ("(e1) FRP", np.log1p(frp_thumb), "inferno_r", 0.0, 5.0),
            ("(e2) VPD (kPa)", vpd_thumb, "YlOrBr", 0.3, 4.5),
            ("(e3) Tmax (\u00b0C)", tmax_thumb, "OrRd", 16.0, 42.0),
            ("(e4) Rain (mm)", ppt_thumb, "Blues", 0.0, 45.0),
            ("(e5) NDVI", ndvi_thumb, "YlGn", 0.1, 0.85),
            ("(e6) Soil moist.", sm_thumb, "PuBu", 0.0, 0.85),
        ]
        sw, sh = 0.055, 0.055 * 10.0 / 5.625  # ~0.0978 (79 x 79 px)
        d_coords = [
            (0.556, 0.730), (0.618, 0.730), (0.680, 0.730),
            (0.556, 0.604), (0.618, 0.604), (0.680, 0.604),
        ]
        for idx_i, ((mx, my_i), (mtitle, marr, mcmap, vmin, vmax)) in enumerate(zip(d_coords, drivers)):
            ax_in = fig.add_axes([mx, my_i, sw, sh])
            _draw_scalar_field(ax_in, marr, land2, mcmap, vmin, vmax, title=mtitle, fs=6.6)
            if idx_i == 4:
                _draw_zoom_box(ax_in, zr0, zc0, factor=2.0, lw=1.25)

        _draw_scorecard(
            fig, [0.556, 0.404, 0.184, 0.180], n_fire,
            col_specs=[("Pers.", PERSIST_COL), ("SMOLDER", ACCENT), ("XGB", TREE_COL)],
            row_specs=[
                ("Red (top 0.1%)", (p_red, s_red, x_red), True),
                ("Any risk colour", (p_any, s_any, x_any), False),
                ("At F2 cutoff", (p_catch, s_catch, x_catch), False),
            ],
            weather_str=weather_card_str,
            fs=6.5,
        )
        _draw_ndvi_australia_inset(
            fig, [0.750, 0.400, 0.238, 0.464],
            ndvi_zoom, land_zoom, ndvi_z_bounds, sc, zoom_yx, data["land_overview"],
            title="(f) 25 x 25 km NDVI input (1 km px)", fs=6.7, layout="mp4",
        )
    else:
        # Standalone spotlight (e.g. --model xgboost): 3 maps side by side (Fire & wind, Persistence, XGBoost), all with wind arrows
        m_cls = data[p + m["cls_key"]][ai]
        m_red = float(data[p + m["red_key"]][ti])
        m_any = float(data[p + m["any_key"]][ti])
        m_catch = float(data[p + m["catch_key"]][ti])
        mw, mh = 0.144, 0.144 * 10.0 / 5.625  # ~0.2560 (207 x 207 px)
        my = 0.580
        w_arg = (qu, qv, qs)
        ax_a = fig.add_axes([0.036, my, mw, mh])
        _draw_truth_map(
            ax_a, land, recent, y, sc["wy0"], sc["wx0"],
            "(a) Fire (3d) & 10 m wind", lat_labels=True, fs=FS, show_scale=True, wind=w_arg,
        )
        _draw_zoom_box(ax_a, zr0, zc0, factor=1.0, lw=1.45)
        _draw_class_map(
            fig.add_axes([0.188, my, mw, mh]), land, p_cls, recent, y, sc["wy0"], sc["wx0"],
            "(b) Persistence (2019)", lat_labels=False, fs=FS, show_scale=False, wind=w_arg,
        )
        _draw_class_map(
            fig.add_axes([0.340, my, mw, mh]), land, m_cls, recent, y, sc["wy0"], sc["wx0"],
            f"(c) {m['label']} (2019)", lat_labels=False, fs=FS, show_scale=False, wind=w_arg,
        )
        fig.legend(
            handles=_legend_handles(include_zoom=True), loc="upper left", bbox_to_anchor=(0.034, 0.532),
            ncol=3, frameon=False, fontsize=6.7, handlelength=1.05, labelspacing=0.14,
            handletextpad=0.36, columnspacing=0.90, borderaxespad=0.0,
        )
        drivers = [
            ("(d1) FRP", np.log1p(frp_thumb), "inferno_r", 0.0, 5.0),
            ("(d2) VPD (kPa)", vpd_thumb, "YlOrBr", 0.3, 4.5),
            ("(d3) Tmax (\u00b0C)", tmax_thumb, "OrRd", 16.0, 42.0),
            ("(d4) Rain (mm)", ppt_thumb, "Blues", 0.0, 45.0),
            ("(d5) NDVI", ndvi_thumb, "YlGn", 0.1, 0.85),
            ("(d6) Soil moist.", sm_thumb, "PuBu", 0.0, 0.85),
        ]
        sw, sh = 0.064, 0.064 * 10.0 / 5.625  # ~0.1138 (92 x 92 px)
        d_coords = [
            (0.506, 0.720), (0.582, 0.720), (0.658, 0.720),
            (0.506, 0.580), (0.582, 0.580), (0.658, 0.580),
        ]
        for idx_i, ((mx, my_i), (mtitle, marr, mcmap, vmin, vmax)) in enumerate(zip(d_coords, drivers)):
            ax_in = fig.add_axes([mx, my_i, sw, sh])
            _draw_scalar_field(ax_in, marr, land2, mcmap, vmin, vmax, title=mtitle, fs=FS)
            if idx_i == 4:
                _draw_zoom_box(ax_in, zr0, zc0, factor=2.0, lw=1.3)

        _draw_scorecard(
            fig, [0.506, 0.404, 0.228, 0.160], n_fire,
            col_specs=[("Pers.", PERSIST_COL), (m["short"], m["line_col"]), ("SMOLDER", ACCENT)],
            row_specs=[
                ("Red (top 0.1%)", (p_red, m_red, s_red), True),
                ("Any risk colour", (p_any, m_any, s_any), False),
                ("At F2 cutoff", (p_catch, m_catch, s_catch), False),
            ],
            weather_str=weather_card_str,
            fs=6.6,
        )
        _draw_ndvi_australia_inset(
            fig, [0.750, 0.400, 0.238, 0.464],
            ndvi_zoom, land_zoom, ndvi_z_bounds, sc, zoom_yx, data["land_overview"],
            title="(e) 25 x 25 km NDVI input (1 km px)", fs=6.7, layout="mp4",
        )

    # ---- Lower 2 x 2 Synchronized White Trend Dashboard
    xs = np.arange(len(dates))

    def _add_playhead(ax):
        if offset > 0:
            ax.axvspan(-0.5, offset - 0.5, color="#F2F3F5", alpha=1.0, zorder=0)
        ax.axvline(ti, color=day_col, lw=1.4, alpha=0.88, zorder=6)

    # (e) Top-Left: All three models overlaid (%) & target fire
    ax_d = fig.add_axes([0.050, 0.228, 0.382, 0.125])
    ax_df = ax_d.twinx()
    nf_ser = data[p + "n_fire"]
    bar_cols = ["#D8DCE2" if k != ti else "#F6AD55" for k in xs]
    ax_df.bar(xs, nf_ser, width=0.58, color=bar_cols, alpha=0.85, zorder=1)
    ax_df.set_ylim(0, max(float(nf_ser.max()), 50.0) * 1.48)
    ax_df.set_ylabel("Fire (px)", fontsize=FS, color=INK, labelpad=3)
    _style_white(ax_df, grid=False, fs=FS, show_bottom=False, show_left=False)

    ax_d.set_zorder(ax_df.get_zorder() + 1)
    ax_d.patch.set_alpha(0.0)
    sm_ser, xgb_ser, p_ser = data[p + "s_catch"], data[p + "xgb_catch"], data[p + "p_catch"]
    ax_d.plot(xs, sm_ser, color=ACCENT, lw=1.6, marker="o", ms=2.5, label="SMOLDER", zorder=5)
    ax_d.plot(xs, xgb_ser, color=TREE_COL, lw=1.4, marker="^", ms=2.4, label="XGBoost", zorder=4)
    ax_d.plot(xs, p_ser, color=PERSIST_COL, lw=1.2, ls="--", marker="s", ms=2.0, label="Persistence", zorder=3)
    ax_d.plot(xs[ti], sm_ser[ti], marker="o", ms=4.5, color=INK, zorder=6)
    ax_d.plot(xs[ti], xgb_ser[ti], marker="^", ms=4.3, color=INK, zorder=6)
    ax_d.set_ylim(-4, 148)
    ax_d.set_yticks([0, 50, 100])
    ax_d.set_ylabel("Caught (%)", fontsize=FS, color=INK)
    _clean_trend_axis(ax_d, dates, show_xticklabels=False, fs=FS)
    _add_playhead(ax_d)
    ch_tags = ("g", "h", "i", "j") if m["mode"] == "compare" else ("f", "g", "h", "i")
    ax_d.legend(loc="upper left", ncol=3, frameon=False, fontsize=FS, handlelength=1.2, columnspacing=0.9, borderaxespad=0.2)
    ax_d.set_title(f"({ch_tags[0]}) Daily share of fire caught (2019 F2) & burned area", fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=3)

    # Bottom-Left: FRP, Recent Detections & Fuel Age
    ax_e = fig.add_axes([0.050, 0.050, 0.382, 0.125])
    ax_ea = ax_e.twinx()
    fa_ser = data[p + "fuel_age_med"]
    ax_ea.plot(xs, fa_ser, color="#8C564B", lw=1.3, ls="--", label="Fuel age (yr)", zorder=3)
    ax_ea.set_ylim(0, 4.4)
    ax_ea.set_yticks([0, 1.5, 3.0])
    ax_ea.set_ylabel("Age (yr)", fontsize=FS, color=INK, labelpad=3)
    _style_white(ax_ea, grid=False, fs=FS, show_bottom=False, show_left=False)

    ax_e.set_zorder(ax_ea.get_zorder() + 1)
    ax_e.patch.set_alpha(0.0)
    frp_ser = data[p + "frp_gw"]
    rec_k = data[p + "n_rec"] / 1000.0
    ax_e.fill_between(xs, 0, frp_ser, color="#E8710A", alpha=0.22, zorder=2)
    ax_e.plot(xs, frp_ser, color="#D94418", lw=1.6, label="FRP (GW)", zorder=4)
    frp_top = max(float(frp_ser.max()), 0.5)
    ax_e.plot(xs, rec_k * (frp_top / max(float(rec_k.max()), 0.5)) * 0.82, color=PERSIST_COL, lw=1.1, ls=":", label="Recent fire", zorder=3)
    ax_e.set_ylim(-0.04 * frp_top, frp_top * 1.48)
    ax_e.set_ylabel("FRP (GW)", fontsize=FS, color=INK)
    _clean_trend_axis(ax_e, dates, show_xticklabels=True, fs=FS)
    _add_playhead(ax_e)
    h1, l1 = ax_e.get_legend_handles_labels()
    h2, l2 = ax_ea.get_legend_handles_labels()
    ax_e.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, frameon=False, fontsize=FS, handlelength=1.2, columnspacing=0.9, borderaxespad=0.2)
    ax_e.set_title(f"({ch_tags[1]}) Active fire power, detections & median fuel age", fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=3)

    # Top-Right: Fast Weather (VPD, Wind Speed, Tmax)
    ax_f = fig.add_axes([0.550, 0.228, 0.382, 0.125])
    ax_ft = ax_f.twinx()
    tm_ser, tmp90 = data[p + "tmax_mean"], data[p + "tmax_p90"]
    ax_ft.plot(xs, tm_ser, color="#A60E00", lw=1.4, ls="-.", label="Tmax", zorder=3)
    t_lo = max(10.0, float(tm_ser.min()) - 4.0)
    t_hi = max(float(tmp90.max()), float(tm_ser.max())) + 8.0
    ax_ft.set_ylim(t_lo, t_hi)
    ax_ft.set_ylabel("Tmax (\u00b0C)", fontsize=FS, color=INK, labelpad=3)
    _style_white(ax_ft, grid=False, fs=FS, show_bottom=False, show_left=False)

    ax_f.set_zorder(ax_ft.get_zorder() + 1)
    ax_f.patch.set_alpha(0.0)
    vp_m, vp_90 = data[p + "vpd_mean"], data[p + "vpd_p90"]
    wi_m = data[p + "wind_mean"]
    ax_f.fill_between(xs, vp_m, vp_90, color="#F28E2B", alpha=0.16, zorder=1)
    ax_f.plot(xs, vp_m, color="#E07A1A", lw=1.6, label="VPD (kPa)", zorder=4)
    ax_f.plot(xs, wi_m, color=ACCENT, lw=1.4, ls="--", label="Wind (m/s)", zorder=4)
    vw_top = max(float(vp_90.max()), float(wi_m.max()), 5.0)
    ax_f.set_ylim(0, vw_top * 1.48)
    ax_f.set_ylabel("VPD / Wind", fontsize=FS, color=INK)
    _clean_trend_axis(ax_f, dates, show_xticklabels=False, fs=FS)
    _add_playhead(ax_f)
    hf1, lf1 = ax_f.get_legend_handles_labels()
    hf2, lf2 = ax_ft.get_legend_handles_labels()
    ax_f.legend(hf1 + hf2, lf1 + lf2, loc="upper left", ncol=3, frameon=False, fontsize=FS, handlelength=1.2, columnspacing=0.9, borderaxespad=0.2)
    ax_f.set_title(f"({ch_tags[2]}) Daily weather: VPD, wind speed & Tmax", fontsize=7.6, fontweight="bold", color=INK, loc="left", pad=3)

    # Bottom-Right: Full 144-day Slow Branch (SM, 8d rain, LAI) + Window NDVI + Playhead D
    ax_g = fig.add_axes([0.550, 0.050, 0.382, 0.125])
    _draw_slow144_panel(
        ax_g, data, key, play_day=cur_day, day_col=day_col, fs=FS,
        title=f"({ch_tags[3]}) 144 d slow branch (SM, 8d rain, LAI) & window NDVI",
    )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def _render_gif_frame(data, sc, sc_idx, n_sc, ai, model_name, dpi=150):
    """Render one large map-only GIF frame (>= 1200 px wide) comparing models side by side."""
    from PIL import Image

    m = _model_meta(model_name)
    key = sc["key"]
    p = f"{key}_"
    land = data[p + "land"]
    sm_cls = data[p + "sm_cls"][ai]
    xgb_cls = data[p + "xgb_cls"][ai]
    p_cls = data[p + "p_cls"][ai]
    recent = data[p + "recent"][ai]
    y = data[p + "y"][ai]
    qu = data[p + "wind_quiver_u"][ai].astype(np.float32)
    qv = data[p + "wind_quiver_v"][ai].astype(np.float32)
    qs = data[p + "quiver_coords"]

    offset = int(data[p + "anim_offset"])
    n_anim = int(data[p + "n_anim"])
    ti = offset + ai
    dates = [str(d) for d in data[p + "trend_dates"]]
    date_str = dates[ti]
    kg_label = str(data[p + "kg_label"])

    n_fire = int(data[p + "n_fire"][ti])
    s_red, s_any, s_catch = float(data[p + "s_red_pct"][ti]), float(data[p + "s_any_pct"][ti]), float(data[p + "s_catch"][ti])
    x_red, x_any, x_catch = float(data[p + "xgb_red_pct"][ti]), float(data[p + "xgb_any_pct"][ti]), float(data[p + "xgb_catch"][ti])
    p_red, p_any, p_catch = float(data[p + "p_red_pct"][ti]), float(data[p + "p_any_pct"][ti]), float(data[p + "p_catch"][ti])
    wind_ms = float(data[p + "wind_mean"][ti])
    wind_to = wind_to_compass(float(data[p + "wind_u"][ti]), float(data[p + "wind_v"][ti]))
    vpd_kpa = float(data[p + "vpd_mean"][ti])
    tmax_c = float(data[p + "tmax_mean"][ti])
    frp_gw = float(data[p + "frp_gw"][ti])
    sm_val = float(data[p + "sm_mean"][ti])

    FS = 7.4
    w_arg = (qu, qv, qs)
    if (p + "zoom_yx") in data:
        zoom_yx = data[p + "zoom_yx"]
        zr0, zc0 = int(zoom_yx[0]), int(zoom_yx[1])
        ndvi_zoom = data[p + "ndvi_zoom"][ai].astype(np.float32)
        ndvi_z_bounds = data[p + "ndvi_zoom_bounds"]
    else:
        zoom_yx = np.array([96, 96], dtype=np.int32)
        zr0, zc0 = 96, 96
        ndvi_thumb = data[p + "ndvi_map"][ai].astype(np.float32)
        ndvi_zoom = np.repeat(np.repeat(ndvi_thumb, 2, axis=0), 2, axis=1)[zr0:zr0 + ZOOM_SIZE, zc0:zc0 + ZOOM_SIZE]
        ndvi_z_bounds = np.array([0.1, 0.85], dtype=np.float32)
    land_zoom = land[zr0:zr0 + ZOOM_SIZE, zc0:zc0 + ZOOM_SIZE]
    weather_card_str = f"VPD {vpd_kpa:.1f} kPa  |  Tmax {tmax_c:.0f}\u00b0C  |  SM {sm_val:.2f}"

    if m["mode"] == "compare":
        # 9.60 x 4.50 in @ 150 dpi = exact 1440 x 675 px (>= 1200 px wide)
        fig = plt.figure(figsize=(9.60, 4.50), dpi=dpi, facecolor="white")
        fig.text(0.036, 0.946, m["gif_title"], fontsize=10.2, fontweight="bold", color=INK, va="center")
        fig.text(
            0.470, 0.946, f"{sc_idx + 1}/{n_sc}: {sc['title']}",
            fontsize=7.6, fontweight="bold", color="white", va="center",
            bbox=dict(boxstyle="square,pad=0.24", facecolor=sc["badge_col"], edgecolor="none"),
        )
        lat_c = LAT0 - (sc["wy0"] + SIZE / 2) * PXLAT
        lon_c = LON0 + (sc["wx0"] + SIZE / 2) * PXLON
        fig.text(
            0.036, 0.892,
            f"{sc['subtitle']} ({abs(lat_c):.1f}\u00b0 S, {lon_c:.1f}\u00b0 E; 224 x 224 km)  |  {kg_label}  |  "
            f"Wind {wind_ms:.1f} m/s toward {wind_to}",
            fontsize=7.5, color=INK, va="center",
        )
        day_col = "#A60E00" if n_fire >= 200 else ACCENT
        fig.text(
            0.986, 0.922, f"{date_str} ({ai + 1}/{n_anim})",
            fontsize=8.3, fontweight="bold", color="white", ha="right", va="center",
            bbox=dict(boxstyle="square,pad=0.26", facecolor=day_col, edgecolor="none"),
        )

        mw = 0.155
        mh = mw * 9.60 / 4.50  # 0.3307 (223 x 223 px)
        my = 0.440
        ax_a = fig.add_axes([0.036, my, mw, mh])
        _draw_truth_map(
            ax_a, land, recent, y, sc["wy0"], sc["wx0"],
            "(a) Fire (3d) & 10 m wind", lat_labels=True, fs=FS, show_scale=True, wind=w_arg, wind_scale=42, wind_width=0.0050,
        )
        _draw_zoom_box(ax_a, zr0, zc0, factor=1.0, lw=1.45)
        _draw_class_map(
            fig.add_axes([0.198, my, mw, mh]), land, p_cls, recent, y, sc["wy0"], sc["wx0"],
            "(b) Persistence (2019)", lat_labels=False, fs=FS, show_scale=False, wind=w_arg, wind_scale=42, wind_width=0.0050,
        )
        _draw_class_map(
            fig.add_axes([0.360, my, mw, mh]), land, sm_cls, recent, y, sc["wy0"], sc["wx0"],
            "(c) SMOLDER (2019)", lat_labels=False, fs=FS, show_scale=False, wind=w_arg, wind_scale=42, wind_width=0.0050,
        )
        _draw_class_map(
            fig.add_axes([0.522, my, mw, mh]), land, xgb_cls, recent, y, sc["wy0"], sc["wx0"],
            "(d) XGBoost (2019)", lat_labels=False, fs=FS, show_scale=False, wind=w_arg, wind_scale=42, wind_width=0.0050,
        )

        _draw_scorecard(
            fig, [0.692, 0.624, 0.296, 0.228], n_fire,
            col_specs=[("Pers.", PERSIST_COL), ("SMOLDER", ACCENT), ("XGB", TREE_COL)],
            row_specs=[
                ("Red (top 0.1%)", (p_red, s_red, x_red), True),
                ("Any risk colour", (p_any, s_any, x_any), False),
                ("At F2 cutoff", (p_catch, s_catch, x_catch), False),
            ],
            weather_str=weather_card_str,
            fs=6.8,
        )
        _draw_ndvi_australia_inset(
            fig, [0.692, 0.150, 0.296, 0.456],
            ndvi_zoom, land_zoom, ndvi_z_bounds, sc, zoom_yx, data["land_overview"],
            title="(e) 25 x 25 km NDVI input (1 km px)", fs=6.8, layout="gif",
        )
        fig.legend(
            handles=_legend_handles(include_zoom=True), loc="lower center", ncol=3, frameon=False, fontsize=FS - 0.35,
            handlelength=1.1, handletextpad=0.38, columnspacing=1.05, labelspacing=0.22,
            bbox_to_anchor=(0.355, 0.015),
        )
    else:
        fig = plt.figure(figsize=(9.40, 4.50), dpi=dpi, facecolor="white")
        m_cls = data[p + m["cls_key"]][ai]
        m_red = float(data[p + m["red_key"]][ti])
        m_any = float(data[p + m["any_key"]][ti])
        m_catch = float(data[p + m["catch_key"]][ti])
        fig.text(0.038, 0.946, m["gif_title"], fontsize=10.5, fontweight="bold", color=INK, va="center")
        fig.text(
            0.440, 0.946, f"{sc_idx + 1}/{n_sc}: {sc['title']}",
            fontsize=7.8, fontweight="bold", color="white", va="center",
            bbox=dict(boxstyle="square,pad=0.25", facecolor=sc["badge_col"], edgecolor="none"),
        )
        lat_c = LAT0 - (sc["wy0"] + SIZE / 2) * PXLAT
        lon_c = LON0 + (sc["wx0"] + SIZE / 2) * PXLON
        fig.text(
            0.038, 0.892,
            f"{sc['subtitle']} ({abs(lat_c):.1f}\u00b0 S, {lon_c:.1f}\u00b0 E; 224 x 224 km)  |  {kg_label}  |  "
            f"Wind {wind_ms:.1f} m/s toward {wind_to}",
            fontsize=7.6, color=INK, va="center",
        )
        day_col = "#A60E00" if n_fire >= 200 else ACCENT
        fig.text(
            0.986, 0.922, f"{date_str} ({ai + 1}/{n_anim})",
            fontsize=8.5, fontweight="bold", color="white", ha="right", va="center",
            bbox=dict(boxstyle="square,pad=0.28", facecolor=day_col, edgecolor="none"),
        )
        mw = 0.194
        mh = mw * 9.40 / 4.50  # 0.4052 (274 x 274 px)
        my = 0.376
        ax_a = fig.add_axes([0.038, my, mw, mh])
        _draw_truth_map(
            ax_a, land, recent, y, sc["wy0"], sc["wx0"],
            "(a) Fire (3d) & 10 m wind", lat_labels=True, fs=FS, show_scale=True, wind=w_arg,
        )
        _draw_zoom_box(ax_a, zr0, zc0, factor=1.0, lw=1.5)
        _draw_class_map(
            fig.add_axes([0.242, my, mw, mh]), land, p_cls, recent, y, sc["wy0"], sc["wx0"],
            "(b) Persistence (2019)", lat_labels=False, fs=FS, show_scale=False, wind=w_arg,
        )
        _draw_class_map(
            fig.add_axes([0.446, my, mw, mh]), land, m_cls, recent, y, sc["wy0"], sc["wx0"],
            f"(c) {m['label']} (2019)", lat_labels=False, fs=FS, show_scale=False, wind=w_arg,
        )
        _draw_scorecard(
            fig, [0.660, 0.624, 0.326, 0.228], n_fire,
            col_specs=[("Pers.", PERSIST_COL), (m["short"], m["line_col"]), ("SMOLDER", ACCENT)],
            row_specs=[
                ("Red (top 0.1%)", (p_red, m_red, s_red), True),
                ("Any risk colour", (p_any, m_any, s_any), False),
                ("At F2 cutoff", (p_catch, m_catch, s_catch), False),
            ],
            weather_str=weather_card_str,
            fs=6.9,
        )
        _draw_ndvi_australia_inset(
            fig, [0.660, 0.150, 0.326, 0.456],
            ndvi_zoom, land_zoom, ndvi_z_bounds, sc, zoom_yx, data["land_overview"],
            title="(d) 25 x 25 km NDVI input (1 km px)", fs=6.9, layout="gif",
        )
        fig.legend(
            handles=_legend_handles(include_zoom=True), loc="lower center", ncol=3, frameon=False, fontsize=FS - 0.3,
            handlelength=1.1, handletextpad=0.38, columnspacing=1.05, labelspacing=0.22,
            bbox_to_anchor=(0.340, 0.014),
        )

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def _render_scenario_strip(data, sc_list, out_path, model_name):
    """Static 17.7 cm wide overview plate with README style, coastlines, degree ticks, and date labels on EVERY row."""
    m = _model_meta(model_name)
    n = len(sc_list)

    FS = 6.8
    W = 17.7
    top_h, leg_h = 0.88, 1.72
    short_names = {
        "black_summer": "NSW/VIC",
        "queensland_savanna": "N Queensland",
        "top_end_nt": "Top End NT",
        "wa_ignition": "SW WA",
    }

    if m["mode"] == "compare":
        row_head, map_s, tick_h, foot_h = 0.42, 2.00, 0.42, 0.56
        row_tot = row_head + map_s + tick_h + foot_h
        H = top_h + n * row_tot + leg_h
        fig = plt.figure(figsize=(W * CM, H * CM), facecolor="white")

        x_c0, x_c1, x_c2, x_c3 = 0.66, 2.79, 4.92, 7.05
        x_c4, w_c4 = 10.02, 3.24
        x_c5, w_c5 = 14.08, 2.94
        chart_h = map_s

        fig.text(0.5, 1.0 - 0.12 / H, m["strip_title"], fontsize=8.8, fontweight="bold", color=INK, ha="center", va="top")
        for x0, cw, ch in (
            (x_c0, map_s, "Fire & wind"),
            (x_c1, map_s, "Persistence"),
            (x_c2, map_s, "SMOLDER"),
            (x_c3, map_s, "XGBoost"),
            (x_c4, w_c4, "Daily fire caught (%)"),
            (x_c5, w_c5, "Weather & SM"),
        ):
            fig.text((x0 + cw / 2) / W, 1.0 - 0.50 / H, ch, fontsize=7.0, fontweight="bold", color=INK, ha="center", va="top")

        for row_i, sc in enumerate(sc_list):
            p = f"{sc['key']}_"
            land = data[p + "land"]
            offset = int(data[p + "anim_offset"])
            n_a = int(data[p + "n_anim"])
            nf = data[p + "n_fire"][offset: offset + n_a]
            sc_arr = data[p + "s_catch"][offset: offset + n_a]
            ai = int(np.argmax(nf * (sc_arr / 100.0 + 0.15)))
            ti = offset + ai
            dates = [str(d) for d in data[p + "trend_dates"]]
            sm_cls = data[p + "sm_cls"][ai]
            xgb_cls = data[p + "xgb_cls"][ai]
            p_cls = data[p + "p_cls"][ai]
            recent = data[p + "recent"][ai]
            y = data[p + "y"][ai]
            qu = data[p + "wind_quiver_u"][ai].astype(np.float32)
            qv = data[p + "wind_quiver_v"][ai].astype(np.float32)
            qs = data[p + "quiver_coords"]

            y_row_top = H - top_h - row_i * row_tot
            y_map_bot = y_row_top - row_head - map_s

            reg = short_names.get(sc["key"], sc["subtitle"])
            kg_label = str(data[p + "kg_label"])
            fig.text(
                x_c0 / W, (y_row_top - 0.04) / H,
                f"({row_i + 1}) {reg} | {kg_label} | {dates[offset]} to {dates[-1]} (map: {dates[ti]}, {int(nf[ai]):,} fire px)".replace(",", " "),
                fontsize=7.0, fontweight="bold", color=INK, ha="left", va="top",
            )

            w_arg = (qu, qv, qs)
            axt = fig.add_axes([x_c0 / W, y_map_bot / H, map_s / W, map_s / H])
            _draw_truth_map(
                axt, land, recent, y, sc["wy0"], sc["wx0"], "",
                lat_labels=True, fs=6.4, show_scale=(row_i == 0), wind=w_arg, wind_scale=48, wind_width=0.0044,
            )
            axt.text(
                0.5, -(tick_h + 0.04) / map_s, f"{int(nf[ai]):,} px".replace(",", " "),
                transform=axt.transAxes, fontsize=6.4, color=INK, ha="center", va="top",
            )

            for cx, cls_g, red_k, any_k in (
                (x_c1, p_cls, "p_red_pct", "p_any_pct"),
                (x_c2, sm_cls, "s_red_pct", "s_any_pct"),
                (x_c3, xgb_cls, "xgb_red_pct", "xgb_any_pct"),
            ):
                axm = fig.add_axes([cx / W, y_map_bot / H, map_s / W, map_s / H])
                _draw_class_map(
                    axm, land, cls_g, recent, y, sc["wy0"], sc["wx0"],
                    "", lat_labels=False, fs=6.4, show_scale=False, wind=w_arg, wind_scale=48, wind_width=0.0044,
                )
                r_v = float(data[p + red_k][ti])
                a_v = float(data[p + any_k][ti])
                axm.text(
                    0.5, -(tick_h + 0.04) / map_s, f"{_fmt_pct(r_v)} % red, {a_v:.0f} % any",
                    transform=axm.transAxes, fontsize=6.3, color=INK, ha="center", va="top",
                )

            ax3 = fig.add_axes([x_c4 / W, y_map_bot / H, w_c4 / W, chart_h / H])
            xs = np.arange(len(dates))
            if offset > 0:
                ax3.axvspan(-0.5, offset - 0.5, color="#F2F3F5", zorder=0)
            ax3.plot(xs, data[p + "s_catch"], color=ACCENT, lw=1.35, label="SMOLDER")
            ax3.plot(xs, data[p + "xgb_catch"], color=TREE_COL, lw=1.15, label="XGBoost")
            ax3.plot(xs, data[p + "p_catch"], color=PERSIST_COL, lw=1.0, ls="--", label="Pers.")
            ax3.axvline(ti, color="#A60E00", lw=1.0, alpha=0.80)
            ax3.set_ylim(-4, 134)
            ax3.set_yticks([0, 50, 100])
            ax3.set_ylabel("Caught (%)", fontsize=6.6, labelpad=2)
            _clean_trend_axis(ax3, dates, show_xticklabels=True, fs=6.5, max_ticks=4)
            if row_i == 0:
                ax3.legend(loc="upper left", ncol=3, frameon=False, fontsize=6.2, handlelength=1.0, columnspacing=0.55, borderaxespad=0.2)

            ax4 = fig.add_axes([x_c5 / W, y_map_bot / H, w_c5 / W, chart_h / H])
            if offset > 0:
                ax4.axvspan(-0.5, offset - 0.5, color="#F2F3F5", zorder=0)
            ax4.plot(xs, data[p + "vpd_mean"], color="#E07A1A", lw=1.25, label="VPD")
            ax4.plot(xs, data[p + "wind_mean"], color=ACCENT, lw=1.0, ls="--", label="Wind")
            v_top = max(float(data[p + "vpd_mean"].max()), float(data[p + "wind_mean"].max()), 4.0)
            ax4.set_ylim(0, v_top * 1.40)
            ax4.set_ylabel("VPD / Wind", fontsize=6.6, labelpad=2)
            _clean_trend_axis(ax4, dates, show_xticklabels=True, fs=6.5, max_ticks=3)

            ax4t = ax4.twinx()
            ax4t.plot(xs, data[p + "sm_mean"], color="#3182CE", lw=1.1, ls=":", label="SM")
            ax4t.plot(xs, data[p + "ndvi_mean"], color="#2E7D4F", lw=1.1, label="NDVI")
            ax4t.set_ylim(0, 1.40)
            ax4t.set_yticks([0.0, 0.5, 1.0])
            ax4t.set_ylabel("SM / NDVI", fontsize=6.6, labelpad=2)
            _style_white(ax4t, grid=False, fs=6.5, show_bottom=False, show_left=False)
            ax4.axvline(ti, color="#A60E00", lw=1.0, alpha=0.80)
            if row_i == 0:
                h1, l1 = ax4.get_legend_handles_labels()
                h2, l2 = ax4t.get_legend_handles_labels()
                ax4.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=False, fontsize=6.2, columnspacing=0.55, borderaxespad=0.2)
    else:
        FS = 6.9
        row_head, map_s, tick_h, foot_h = 0.42, 2.38, 0.42, 0.56
        row_tot = row_head + map_s + tick_h + foot_h
        H = top_h + n * row_tot + leg_h
        fig = plt.figure(figsize=(W * CM, H * CM), facecolor="white")

        x_c0, x_c1, x_c2 = 0.78, 3.30, 5.82
        x_c3, w_c3 = 9.02, 3.72
        x_c4, w_c4 = 13.56, 3.34
        chart_h = map_s

        fig.text(0.5, 1.0 - 0.12 / H, m["strip_title"], fontsize=8.8, fontweight="bold", color=INK, ha="center", va="top")
        for x0, cw, ch in (
            (x_c0, map_s, "Fire & wind"),
            (x_c1, map_s, "Persistence (2019)"),
            (x_c2, map_s, m["strip_col_a"]),
            (x_c3, w_c3, "Daily fire caught (%)"),
            (x_c4, w_c4, "Weather & soil moisture"),
        ):
            fig.text((x0 + cw / 2) / W, 1.0 - 0.50 / H, ch, fontsize=7.2, fontweight="bold", color=INK, ha="center", va="top")

        for row_i, sc in enumerate(sc_list):
            p = f"{sc['key']}_"
            land = data[p + "land"]
            offset = int(data[p + "anim_offset"])
            n_a = int(data[p + "n_anim"])
            nf = data[p + "n_fire"][offset: offset + n_a]
            sc_arr = data[p + m["catch_key"]][offset: offset + n_a]
            ai = int(np.argmax(nf * (sc_arr / 100.0 + 0.15)))
            ti = offset + ai
            dates = [str(d) for d in data[p + "trend_dates"]]
            m_cls = data[p + m["cls_key"]][ai]
            p_cls = data[p + "p_cls"][ai]
            recent = data[p + "recent"][ai]
            y = data[p + "y"][ai]
            qu = data[p + "wind_quiver_u"][ai].astype(np.float32)
            qv = data[p + "wind_quiver_v"][ai].astype(np.float32)
            qs = data[p + "quiver_coords"]

            y_row_top = H - top_h - row_i * row_tot
            y_map_bot = y_row_top - row_head - map_s

            reg = short_names.get(sc["key"], sc["subtitle"])
            fig.text(
                x_c0 / W, (y_row_top - 0.04) / H,
                f"({row_i + 1}) {reg} | {dates[offset]} to {dates[-1]} (map: {dates[ti]}, {int(nf[ai]):,} fire px)".replace(",", " "),
                fontsize=7.1, fontweight="bold", color=INK, ha="left", va="top",
            )

            w_arg = (qu, qv, qs)
            axt = fig.add_axes([x_c0 / W, y_map_bot / H, map_s / W, map_s / H])
            _draw_truth_map(axt, land, recent, y, sc["wy0"], sc["wx0"], "", lat_labels=True, fs=FS, show_scale=(row_i == 0), wind=w_arg, wind_scale=46, wind_width=0.0046)
            axt.text(0.5, -(tick_h + 0.04) / map_s, f"{int(nf[ai]):,} px".replace(",", " "),
                     transform=axt.transAxes, fontsize=FS, color=INK, ha="center", va="top")

            ax1 = fig.add_axes([x_c1 / W, y_map_bot / H, map_s / W, map_s / H])
            _draw_class_map(ax1, land, p_cls, recent, y, sc["wy0"], sc["wx0"], "", lat_labels=False, fs=FS, show_scale=False, wind=w_arg, wind_scale=46, wind_width=0.0046)
            p_r, p_a = float(data[p + "p_red_pct"][ti]), float(data[p + "p_any_pct"][ti])
            ax1.text(0.5, -(tick_h + 0.04) / map_s, f"{_fmt_pct(p_r)} % red, {p_a:.0f} % any",
                     transform=ax1.transAxes, fontsize=FS, color=INK, ha="center", va="top")

            ax2m = fig.add_axes([x_c2 / W, y_map_bot / H, map_s / W, map_s / H])
            _draw_class_map(ax2m, land, m_cls, recent, y, sc["wy0"], sc["wx0"], "", lat_labels=False, fs=FS, show_scale=False, wind=w_arg, wind_scale=46, wind_width=0.0046)
            m_r, m_a = float(data[p + m["red_key"]][ti]), float(data[p + m["any_key"]][ti])
            ax2m.text(0.5, -(tick_h + 0.04) / map_s, f"{_fmt_pct(m_r)} % red, {m_a:.0f} % any",
                      transform=ax2m.transAxes, fontsize=FS, color=INK, ha="center", va="top")

            ax2 = fig.add_axes([x_c3 / W, y_map_bot / H, w_c3 / W, chart_h / H])
            xs = np.arange(len(dates))
            if offset > 0:
                ax2.axvspan(-0.5, offset - 0.5, color="#F2F3F5", zorder=0)
            ax2.plot(xs, data[p + m["catch_key"]], color=m["line_col"], lw=1.35, label=f"{m['label']} %")
            ax2.plot(xs, data[p + "s_catch"], color=ACCENT, lw=1.0, ls=":", label="SMOLDER %")
            ax2.plot(xs, data[p + "p_catch"], color=PERSIST_COL, lw=1.0, ls="--", label="Pers. %")
            ax2.axvline(ti, color="#A60E00", lw=1.0, alpha=0.80)
            ax2.set_ylim(-4, 134)
            ax2.set_yticks([0, 50, 100])
            ax2.set_ylabel("Caught (%)", fontsize=FS, labelpad=2)
            _clean_trend_axis(ax2, dates, show_xticklabels=True, fs=FS, max_ticks=4)
            if row_i == 0:
                ax2.legend(loc="upper left", ncol=3, frameon=False, fontsize=6.4, handlelength=1.1, columnspacing=0.6, borderaxespad=0.2)

            ax3 = fig.add_axes([x_c4 / W, y_map_bot / H, w_c4 / W, chart_h / H])
            if offset > 0:
                ax3.axvspan(-0.5, offset - 0.5, color="#F2F3F5", zorder=0)
            ax3.plot(xs, data[p + "vpd_mean"], color="#E07A1A", lw=1.3, label="VPD")
            ax3.plot(xs, data[p + "wind_mean"], color=ACCENT, lw=1.05, ls="--", label="Wind")
            v_top = max(float(data[p + "vpd_mean"].max()), float(data[p + "wind_mean"].max()), 4.0)
            ax3.set_ylim(0, v_top * 1.38)
            ax3.set_ylabel("VPD / Wind", fontsize=FS, labelpad=2)
            _clean_trend_axis(ax3, dates, show_xticklabels=True, fs=FS, max_ticks=4)

            ax3t = ax3.twinx()
            ax3t.plot(xs, data[p + "sm_mean"], color="#3182CE", lw=1.1, ls=":", label="SM")
            ax3t.plot(xs, data[p + "ndvi_mean"], color="#2E7D4F", lw=1.1, label="NDVI")
            ax3t.set_ylim(0, 1.38)
            ax3t.set_yticks([0.0, 0.5, 1.0])
            ax3t.set_ylabel("SM / NDVI", fontsize=FS, labelpad=2)
            _style_white(ax3t, grid=False, fs=FS, show_bottom=False, show_left=False)
            ax3.axvline(ti, color="#A60E00", lw=1.0, alpha=0.80)
            if row_i == 0:
                h1, l1 = ax3.get_legend_handles_labels()
                h2, l2 = ax3t.get_legend_handles_labels()
                ax3.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=False, fontsize=6.5, columnspacing=0.7, borderaxespad=0.2)

    fig.legend(
        handles=_legend_handles(include_zoom=False), loc="lower center", ncol=3, frameon=False, fontsize=FS,
        handlelength=1.2, handletextpad=0.45, columnspacing=1.35, labelspacing=0.28,
        bbox_to_anchor=(0.50, 0.004),
    )
    fig.savefig(out_path, dpi=400, facecolor="white")
    plt.close(fig)
    print(f"wrote strip {out_path}", flush=True)


def _render_inputs_context_plate(data, sc_list, out_path):
    """Static 17.7 cm companion plate showing all static/slow spatial layers & 144-day lead-up curves."""
    n = len(sc_list)
    FS = 6.9
    W = 17.7
    top_h, leg_h = 0.88, 1.05
    row_head, map_s, foot_h = 0.42, 1.78, 0.48
    row_tot = row_head + map_s + foot_h
    H = top_h + n * row_tot + leg_h

    fig = plt.figure(figsize=(W * CM, H * CM), facecolor="white")

    col_xs = [0.35, 2.28, 4.21, 6.14, 8.07, 10.00]
    col_titles = ["Fuel age (yr)", "Biomass (Mg/ha)", "500 m LAI", "Elevation (m)", "Slope (deg)", "Land cover"]
    x_c6, w_c6 = 12.60, 4.18

    fig.text(
        0.5, 1.0 - 0.12 / H,
        "2020 Scenario Static & Slow Context: Terrain, Vegetation, Fuel Memory & 144-Day Lead-Up",
        fontsize=8.6, fontweight="bold", color=INK, ha="center", va="top",
    )
    for x0, ch in zip(col_xs, col_titles):
        fig.text((x0 + map_s / 2) / W, 1.0 - 0.50 / H, ch, fontsize=6.6, fontweight="bold", color=INK, ha="center", va="top")
    fig.text((x_c6 + w_c6 / 2) / W, 1.0 - 0.50 / H, "144 d slow branch (SM, 8d rain, LAI)", fontsize=6.9, fontweight="bold", color=INK, ha="center", va="top")

    short_names = {
        "black_summer": "NSW/VIC",
        "queensland_savanna": "N Queensland",
        "top_end_nt": "Top End NT",
        "wa_ignition": "SW WA",
    }

    for row_i, sc in enumerate(sc_list):
        key = sc["key"]
        p = f"{key}_"
        land = data[p + "land"]
        land2 = land.reshape(SIZE // 2, 2, SIZE // 2, 2).any(axis=(1, 3))
        dates = [str(d) for d in data[p + "trend_dates"]]
        offset = int(data[p + "anim_offset"])
        kg_label = str(data[p + "kg_label"])
        lc_top = str(data[p + "lc_top"])

        y_row_top = H - top_h - row_i * row_tot
        y_map_bot = y_row_top - row_head - map_s

        reg = short_names.get(key, sc["subtitle"])
        fig.text(
            col_xs[0] / W, (y_row_top - 0.04) / H,
            f"({row_i + 1}) {reg} | {dates[offset]} to {dates[-1]} | {kg_label} | {lc_top}",
            fontsize=7.0, fontweight="bold", color=INK, ha="left", va="top",
        )

        fuel_age = data[p + "fuel_age_map"].astype(np.float32)
        agb = data[p + "agb_map"].astype(np.float32)
        lai = data[p + "lai_map"].astype(np.float32)
        elev = data[p + "elev_map"].astype(np.float32)
        slope = data[p + "slope_map"].astype(np.float32)
        lc_g = data[p + "lc_map"]

        _, agb_hi = _finite_bounds(agb, land2, hi_pct=98, min_span=25.0, floor_zero=True)
        _, lai_hi = _finite_bounds(lai, land2, hi_pct=98, min_span=1.0, floor_zero=True)
        el_lo, el_hi = _finite_bounds(elev, land2, lo_pct=2, hi_pct=98, min_span=50.0)
        _, sl_hi = _finite_bounds(slope, land2, hi_pct=98, min_span=1.5, floor_zero=True)

        cont = [
            (col_xs[0], fuel_age, "YlOrBr_r", 0.0, 3.0, f"med {np.nanmedian(fuel_age[land2]):.2f} yr"),
            (col_xs[1], agb, "YlGn", 0.0, agb_hi, f"0..{agb_hi:.0f}"),
            (col_xs[2], lai, "YlGn", 0.0, lai_hi, f"0..{lai_hi:.1f}"),
            (col_xs[3], elev, "terrain", el_lo, el_hi, f"{el_lo:.0f}..{el_hi:.0f} m"),
            (col_xs[4], slope, "YlOrRd", 0.0, sl_hi, f"0..{sl_hi:.0f}\u00b0"),
        ]
        for cx, arr, cm, vlo, vhi, note in cont:
            axm = fig.add_axes([cx / W, y_map_bot / H, map_s / W, map_s / H])
            _draw_scalar_field(axm, arr, land2, cm, vlo, vhi, title="", fs=FS)
            axm.text(0.5, -0.05, note, transform=axm.transAxes, fontsize=6.4, color=INK, ha="center", va="top")

        ax_lc = fig.add_axes([col_xs[5] / W, y_map_bot / H, map_s / W, map_s / H])
        _draw_lc_map(ax_lc, lc_g, title="", fs=FS)
        ax_lc.text(0.5, -0.05, "LC100 classes", transform=ax_lc.transAxes, fontsize=6.4, color=INK, ha="center", va="top")

        ax_s = fig.add_axes([x_c6 / W, y_map_bot / H, w_c6 / W, map_s / H])
        _draw_slow144_panel(ax_s, data, key, play_day=None, fs=6.4, title="", show_legend=(row_i == 0))

    lc_handles = [Patch(facecolor=c, edgecolor="#9A9AA0", lw=0.3, label=lbl) for lbl, _, c in LC_GROUPS]
    fig.legend(
        handles=lc_handles, loc="lower center", ncol=5, frameon=False, fontsize=6.5,
        handlelength=1.0, handletextpad=0.35, columnspacing=1.0, labelspacing=0.22,
        bbox_to_anchor=(0.50, 0.005),
    )
    fig.savefig(out_path, dpi=400, facecolor="white")
    plt.close(fig)
    print(f"wrote context plate {out_path}", flush=True)


def _render_worker_init(cache_path):
    global _RENDER_DATA
    _apply_readme_rc()
    _RENDER_DATA = dict(np.load(cache_path, allow_pickle=False))


def _render_job_worker(task):
    kind, model_name, sc_idx, n_sc, sc, ai = task
    if kind == "intro":
        return _render_context_intro_frame(_RENDER_DATA, sc, sc_idx, n_sc, dpi=144)
    if kind == "mp4":
        return _render_mp4_frame(_RENDER_DATA, sc, sc_idx, n_sc, ai, model_name, dpi=144)
    return _render_gif_frame(_RENDER_DATA, sc, sc_idx, n_sc, ai, model_name, dpi=150)


def render(cache_path=CACHE, out_dir=HERE, scenario_filter=None, model_name="compare", preview_only=False):
    import imageio.v2 as imageio
    from PIL import Image

    _apply_readme_rc()
    data = dict(np.load(cache_path, allow_pickle=False))
    sc_list = json.loads(str(data["scenarios_meta"]))
    if scenario_filter:
        sc_list = [s for s in sc_list if s["key"] == scenario_filter]
        if not sc_list:
            raise ValueError(f"Unknown scenario {scenario_filter}")

    m = _model_meta(model_name)
    if preview_only:
        for s_idx, sc in enumerate(sc_list):
            nf = data[f"{sc['key']}_n_fire"][int(data[f"{sc['key']}_anim_offset"]):]
            ai = int(np.argmax(nf))
            intro_fr = _render_context_intro_frame(data, sc, s_idx, len(sc_list), dpi=144)
            mp4_fr = _render_mp4_frame(data, sc, s_idx, len(sc_list), ai, model_name, dpi=144)
            gif_fr = _render_gif_frame(data, sc, s_idx, len(sc_list), ai, model_name, dpi=150)
            Image.fromarray(intro_fr).save(os.path.join(out_dir, f"preview_{model_name}_intro_{sc['key']}.png"))
            Image.fromarray(mp4_fr).save(os.path.join(out_dir, f"preview_{model_name}_mp4_{sc['key']}.png"))
            Image.fromarray(gif_fr).save(os.path.join(out_dir, f"preview_{model_name}_gif_{sc['key']}.png"))
        _render_scenario_strip(data, sc_list, os.path.join(out_dir, f"preview_{model_name}_strip.png"), model_name)
        if m["mode"] == "compare":
            _render_inputs_context_plate(data, sc_list, os.path.join(out_dir, "preview_inputs_context.png"))
        print(f"wrote previews for {model_name}", flush=True)
        return

    # Build frame render task lists (spawn-parallelized so workers stay isolated across multi-model runs)
    intro_tasks = [("intro", model_name, s_idx, len(sc_list), sc, 0) for s_idx, sc in enumerate(sc_list)]
    mp4_tasks = [
        ("mp4", model_name, s_idx, len(sc_list), sc, ai)
        for s_idx, sc in enumerate(sc_list)
        for ai in range(int(data[f"{sc['key']}_n_anim"]))
    ]
    gif_tasks = [
        ("gif", model_name, s_idx, len(sc_list), sc, ai)
        for s_idx, sc in enumerate(sc_list)
        for ai in range(int(data[f"{sc['key']}_n_anim"]))
    ]
    all_tasks = intro_tasks + mp4_tasks + gif_tasks

    workers = min(int(os.environ.get("RENDER_WORKERS", 16)), len(all_tasks))
    with get_context("spawn").Pool(workers, initializer=_render_worker_init, initargs=(cache_path,)) as pool:
        rendered = pool.map(_render_job_worker, all_tasks, chunksize=2)

    n_intro = len(intro_tasks)
    n_mp4 = len(mp4_tasks)
    intro_imgs = rendered[:n_intro]
    mp4_daily = rendered[n_intro: n_intro + n_mp4]
    gif_daily = rendered[n_intro + n_mp4:]

    mp4_frames = []
    gif_frames = []
    pos = 0
    for s_idx, sc in enumerate(sc_list):
        n_a = int(data[f"{sc['key']}_n_anim"])
        # 5 frames (2.5 s) of scenario terrain/vegetation/fuel context, then daily forecast run + 2 pause frames
        mp4_frames.extend([intro_imgs[s_idx]] * 5)
        sc_mp4 = mp4_daily[pos: pos + n_a]
        sc_gif = gif_daily[pos: pos + n_a]
        pos += n_a
        mp4_frames.extend(sc_mp4)
        mp4_frames.extend([sc_mp4[-1], sc_mp4[-1]])
        gif_frames.extend(sc_gif)
        gif_frames.append(sc_gif[-1])

    s_suffix = f"_{scenario_filter}" if scenario_filter else "_2020"
    mp4_path = os.path.join(out_dir, f"fig_risk_timelapse{m['suffix']}{s_suffix}.mp4")
    # macro_block_size=2 preserves exact 1440 x 810 pixels without ffmpeg padding
    with imageio.get_writer(
        mp4_path, fps=2, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=2
    ) as writer:
        for fr in mp4_frames:
            assert fr.shape[:2] == (810, 1440), fr.shape
            writer.append_data(fr)
    print(f"wrote video {mp4_path} ({os.path.getsize(mp4_path) / (1024 * 1024):.2f} MB, 1440x810, {len(mp4_frames)} frames)", flush=True)

    gif_path = os.path.join(out_dir, f"fig_risk_timelapse{m['suffix']}{s_suffix}.gif")
    rgb_imgs = [Image.fromarray(fr) for fr in gif_frames]
    w_g, h_g = rgb_imgs[0].size
    assert w_g >= 1200, w_g
    n_pal = min(4, len(rgb_imgs))
    picks = np.linspace(0, len(rgb_imgs) - 1, n_pal, dtype=int)
    mosaic = Image.new("RGB", (w_g, h_g * n_pal))
    for i, pk in enumerate(picks):
        mosaic.paste(rgb_imgs[int(pk)], (0, h_g * i))
    master_pal = mosaic.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    pal_frames = [im.quantize(palette=master_pal, dither=Image.Dither.NONE) for im in rgb_imgs]
    pal_frames[0].save(
        gif_path, save_all=True, append_images=pal_frames[1:],
        duration=520, loop=0, optimize=True,
    )
    print(f"wrote gif {gif_path} ({os.path.getsize(gif_path) / (1024 * 1024):.2f} MB, {w_g}x{h_g}, {len(pal_frames)} frames)", flush=True)

    if not scenario_filter:
        strip_path = os.path.join(out_dir, f"fig_risk_timelapse{m['suffix']}_strip.png")
        _render_scenario_strip(data, sc_list, strip_path, model_name)
        if m["mode"] == "compare":
            ctx_path = os.path.join(out_dir, "fig_risk_timelapse_inputs_context.png")
            _render_inputs_context_plate(data, sc_list, ctx_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true", help="Build multi-scenario cache from stored SMOLDER, persistence, frozen XGBoost, and all model inputs")
    parser.add_argument("--add-ndvi-zoom", action="store_true", help="Patch native 1 km (25 x 25 px) causal NDVI zoom arrays into existing cache")
    parser.add_argument("--model", choices=("compare", "xgboost", "smolder", "all"), default="compare", help="Model view to render (compare = 3-way SMOLDER vs XGBoost vs Persistence; all = compare + xgboost)")
    parser.add_argument("--scenario", type=str, default=None, help="Optional single scenario key to render")
    parser.add_argument("--preview", action="store_true", help="Render representative frames per scenario into --out-dir")
    parser.add_argument("--out-dir", type=str, default=HERE, help="Output directory")
    args = parser.parse_args()
    if args.cache:
        build_cache()
    elif args.add_ndvi_zoom:
        add_ndvi_zoom_to_cache()
    else:
        models = ("compare", "xgboost") if args.model == "all" else (args.model,)
        for m in models:
            render(out_dir=args.out_dir, scenario_filter=args.scenario, model_name=m, preview_only=args.preview)


if __name__ == "__main__":
    main()
