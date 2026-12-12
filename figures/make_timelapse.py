"""Multi-scenario 2020 wildfire risk & causal input timelapse (SMOLDER and XGBoost).

Visualizes SMOLDER or Optuna-tuned XGBoost (Trial 18) against persistence
over four contrasting 2020 Australian wildfire regimes using the README
risk-class style (figures/make_v28_figures.py events_web() and
figures/readme/fig_events.png):
  1. SE Australia Temperate Forest (NSW/VIC Black Summer, 2020-01-19..02-05)
  2. Northern Queensland Savanna Spread (Event well 1, 2020-11-13..11-30)
  3. Northern Territory Top End Savanna (Event well 3, 2020-08-23..09-09)
  4. South-Western WA Sudden Ignition (Event poorly 3, 2020-01-31..02-13)

Uses only stored 2020 SMOLDER scores and the frozen 2019-tuned XGBoost model
applied to the four scenario windows (no retraining or re-tuning).

Usage:
  # Step 1 (Slurm CPU job, requires $SMOLDER_DATA):
  SMOLDER_DATA=/path/to/firecastnet python figures/make_timelapse.py --cache

  # Step 2 (renders 1440x810 MP4, >=1200 px map-only GIF, and 17.7 cm strip):
  SMOLDER_FONT_DIR=/path/to/fonts python figures/make_timelapse.py --model smolder
  SMOLDER_FONT_DIR=/path/to/fonts python figures/make_timelapse.py --model xgboost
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
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import Patch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import style_smolder  # noqa: E402,F401 (registers Aptos when SMOLDER_FONT_DIR is set)
from style_smolder import ACCENT, INK  # noqa: E402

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
PRE_DAYS = 8
PAD_DIST = 15
LON0, LAT0, PXLON, PXLAT = 112.904998779, -9.005000113999998, 0.009997566018978103, 0.009997121616580312
CM = 1.0 / 2.54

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

_CACHE_CTX = {}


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


def _style_white(ax, grid=True, fs=7.5, show_bottom=True, show_left=True):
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
    """Extract one (scenario, day) bundle across SMOLDER, persistence, and XGBoost inside a forked worker."""
    from scipy.ndimage import distance_transform_edt
    from smolder.trees.features import tile_features, tile_tasks

    sc, ti, D, date_str, wland, wr, wc, rel_sl, global_idx, sm_vec, rec_pad, rec, yt, save_anim, qy, qx = job
    ctx = _CACHE_CTX
    H, W = ctx["H"], ctx["W"]
    wy0, wx0 = sc["wy0"], sc["wx0"]

    b = ctx["ds_sc"].sample_at(D + 1, wy0, wx0)
    xf = b["x_fast"].numpy()[-1]
    xs = b["x_slow"].numpy()[-1]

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
            ndvi_map=_downsample_block(ndvi, wland, 2),
            sm_map=_downsample_block(sm, wland, 2),
            wind_quiver_u=u[qy, qx].astype(np.float16),
            wind_quiver_v=v[qy, qx].astype(np.float16),
        )
    return sc["key"], ti, date_str, scalars, anim_bundle, max_dx


def build_cache(scores_path=DEFAULT_SCORES, cache_path=CACHE):
    """Build multi-scenario 2020 cache for SMOLDER, persistence, and frozen XGBoost (fork-parallel)."""
    from multiprocessing import get_context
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

    ds_sc = DualWindowDataset(DualPatchConfig(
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
        ism=ism, ippt=ippt, ilai=ilai,
        vpd_stats=ds_sc.barra_stats["vpd"],
        tm_stats=ds_sc.barra_stats["tasmax"],
        u_stats=ds_sc.barra_stats["uas"],
        v_stats=ds_sc.barra_stats["vas"],
        w_stats=(float(stats["x_mean"][CH["WIND"]]), float(stats["x_std"][CH["WIND"]])),
        nd_stats=(float(stats["x_mean"][CH["NDVI"]]), float(stats["x_std"][CH["NDVI"]])),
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
                sm_vec, rec_pad, rec, yt, D >= d_start, qy, qx,
            ))

    workers = min(int(os.environ.get("CACHE_WORKERS", 16)), len(jobs))
    print(f"Dispatching {len(jobs)} scenario-days across {workers} fork workers...", flush=True)
    results = {sc["key"]: {} for sc in SCENARIOS}
    with get_context("fork").Pool(workers, initializer=_cache_worker_init) as pool:
        for i, res in enumerate(pool.imap_unordered(_cache_one_day, jobs, chunksize=1), 1):
            k_res, ti_res, date_str, scalars, anim_bundle, max_dx = res
            results[k_res][ti_res] = (date_str, scalars, anim_bundle, max_dx)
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
        ndvi_map = np.full((n_a, SIZE // 2, SIZE // 2), np.nan, dtype=np.float16)
        sm_map = np.full((n_a, SIZE // 2, SIZE // 2), np.nan, dtype=np.float16)
        wind_quiver_u = np.zeros((n_a, 8, 8), dtype=np.float16)
        wind_quiver_v = np.zeros((n_a, 8, 8), dtype=np.float16)

        ser_keys = list(results[key][0][1].keys())
        ser = {sk: np.zeros(n_t, dtype=np.float32) for sk in ser_keys}
        dates_t = []
        max_dx = 0.0

        for ti in range(n_t):
            date_str, scalars, anim_bundle, dx = results[key][ti]
            dates_t.append(date_str)
            max_dx = max(max_dx, dx)
            for sk in ser_keys:
                ser[sk][ti] = scalars[sk]
            if anim_bundle is not None:
                ai = ti - anim_offset
                sm_cls[ai] = anim_bundle["sm_cls"]
                xgb_cls[ai] = anim_bundle["xgb_cls"]
                p_cls[ai] = anim_bundle["p_cls"]
                recent[ai] = anim_bundle["recent"]
                target[ai] = anim_bundle["y"]
                frp_map[ai] = anim_bundle["frp_map"]
                vpd_map[ai] = anim_bundle["vpd_map"]
                ndvi_map[ai] = anim_bundle["ndvi_map"]
                sm_map[ai] = anim_bundle["sm_map"]
                wind_quiver_u[ai] = anim_bundle["wind_quiver_u"]
                wind_quiver_v[ai] = anim_bundle["wind_quiver_v"]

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
        out[p + "ndvi_map"] = ndvi_map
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
        print(
            f"cached {key}: {n_a} anim ({dates_t[anim_offset]}..{dates_t[-1]}), peak {int(ser['n_fire'].max())} px, "
            f"SM max {ser['s_catch'].max():.1f}% (red {ser['s_red_pct'].max():.1f}%), "
            f"XGB max {ser['xgb_catch'].max():.1f}% (red {ser['xgb_red_pct'].max():.1f}%), max|d_xgb|={max_dx:.5f}",
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"wrote cache {cache_path} ({os.path.getsize(cache_path) / (1024 * 1024):.2f} MB)", flush=True)


def _wind_to_compass(u, v):
    """Meteorological vector destination compass bearing (where wind blows toward)."""
    deg = (np.degrees(np.arctan2(u, v)) + 360.0) % 360.0
    dirs = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    return dirs[int((deg + 22.5) // 45) % 8]


def _stripes(shape, mask):
    """Diagonal stripes in #74747A: ((row + col) % 5) < 2 on fire of next 3 days."""
    ii, jj = np.indices(shape)
    return mask & (((ii + jj) % 5) < 2)


def _degree_ticks(ax, wy0, wx0, lat_labels=True, fs=7.5):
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
    ax.tick_params(length=2.4, width=0.55, labelsize=fs, pad=1.5, colors=INK)


def _draw_scale_bar(ax, px_len=50, label="50 km", fs=7.5):
    x0, y0 = 14, SIZE - 14
    ax.plot([x0, x0 + px_len], [y0, y0], color="black", lw=1.6, solid_capstyle="butt", zorder=8)
    ax.text(
        x0 + px_len / 2, y0 - 5, label, color=INK, fontsize=fs, fontweight="bold",
        ha="center", va="bottom", zorder=8,
        bbox=dict(boxstyle="square,pad=0.14", facecolor="white", edgecolor="none", alpha=0.86),
    )


def _draw_class_map(ax, land, cls_grid, recent, y, wy0, wx0, title, lat_labels=True, fs=7.5,
                    show_scale=True, wind=None):
    """Draw README-style rank-class map with striped future fire, filled past fire, coastline & degree ticks."""
    ax.imshow(np.where(land, cls_grid + 1, 0), cmap=RISK_CMAP, vmin=-0.5, vmax=6.5, interpolation="none")
    over = np.zeros(land.shape + (4,), dtype=np.float32)
    over[_stripes(land.shape, y & land)] = (*to_rgb(STRIPE), 1.0)
    over[recent & land] = (*to_rgb(PAST_FIRE), 1.0)
    ax.imshow(over, interpolation="none", zorder=5)
    if (~land).any():
        ax.contour(land.astype(float), levels=[0.5], colors="black", linewidths=0.7, zorder=6)
    if wind is not None:
        qu, qv, qs = wind
        qx, qy = np.meshgrid(qs, qs)
        land_q = land[qy, qx]
        ax.quiver(
            qx, qy, np.where(land_q, qu, np.nan), np.where(land_q, qv, np.nan),
            color="#1A202C", alpha=0.56, angles="uv", scale=38, width=0.0046,
            headwidth=3.5, headlength=4.5, zorder=7,
        )
    ax.set_xlim(-0.5, SIZE - 0.5)
    ax.set_ylim(SIZE - 0.5, -0.5)
    _degree_ticks(ax, wy0, wx0, lat_labels=lat_labels, fs=fs)
    if title:
        ax.set_title(title, fontsize=fs + 0.7, fontweight="bold", color=INK, loc="left", pad=4)
    for sp in ax.spines.values():
        sp.set_color("#9A9AA0")
        sp.set_linewidth(0.6)
    if show_scale:
        _draw_scale_bar(ax, fs=fs)


def _draw_locator_inset(ax, land_overview, sc):
    ov_rgb = np.where(land_overview[:, :, None], np.array([[[0.88, 0.88, 0.90]]]), np.array([[[0.93, 0.96, 0.98]]]))
    ax.imshow(ov_rgb, interpolation="nearest")
    ax.contour(land_overview.astype(float), levels=[0.5], colors="#505055", linewidths=0.45)
    ax.add_patch(
        Rectangle(
            (sc["wx0"] / 16.0, sc["wy0"] / 16.0), SIZE / 16.0, SIZE / 16.0,
            edgecolor=sc["badge_col"], facecolor=sc["badge_col"], alpha=0.35, lw=1.2,
        )
    )
    ax.add_patch(
        Rectangle(
            (sc["wx0"] / 16.0, sc["wy0"] / 16.0), SIZE / 16.0, SIZE / 16.0,
            edgecolor=sc["badge_col"], facecolor="none", lw=1.2,
        )
    )
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#9A9AA0"); sp.set_linewidth(0.5)


def _clean_trend_axis(ax, dates, show_xticklabels=False, fs=7.5):
    _style_white(ax, grid=True, fs=fs, show_bottom=True, show_left=True)
    ax.set_xlim(-0.5, len(dates) - 0.5)
    step = max(1, len(dates) // 5)
    ticks = np.arange(0, len(dates), step)
    if len(dates) - 1 not in ticks and (len(dates) - 1 - ticks[-1]) >= max(4, step - 1):
        ticks = np.append(ticks, len(dates) - 1)
    ax.set_xticks(ticks)
    if show_xticklabels:
        ax.set_xticklabels([dates[k][5:] for k in ticks], fontsize=fs)
    else:
        ax.set_xticklabels([])


def _legend_handles():
    handles = [Patch(facecolor=c, edgecolor="#9A9AA0", lw=0.3, label=w) for c, w in zip(RAMP_WEB[::-1] + [LAND], RISK_WORDS)]
    handles += [
        Patch(facecolor=PAST_FIRE, label="fire of the 3 days before"),
        Patch(facecolor=LAND, edgecolor=STRIPE, hatch="////", linewidth=0, label="fire of the next 3 days"),
        Patch(facecolor=OCEAN_BLUE, edgecolor="#9A9AA0", lw=0.3, label="ocean"),
    ]
    return handles


def _fmt_pct(v):
    return f"{v:.1f}%" if v < 10.0 else f"{v:.0f}%"


def _model_meta(model_name):
    if model_name == "smolder":
        return dict(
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
            suffix="",
        )
    return dict(
        label="XGBoost",
        short="XGB",
        mp4_title="XGBoost 2020: Risk Classes, Persistence & Causal Inputs",
        gif_title="XGBoost 2020: Risk Classes & Persistence",
        strip_title="XGBoost 2020 Overview: 2019 Risk Classes, Persistence & Causal Input Trends",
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


def _render_mp4_frame(data, sc, sc_idx, n_sc, ai, model_name, dpi=144):
    """Render one 1440 x 810 full-dashboard frame in white README style (min 7.5 pt = 15 px >= 14 px)."""
    from PIL import Image

    m = _model_meta(model_name)
    key = sc["key"]
    p = f"{key}_"
    land = data[p + "land"]
    m_cls = data[p + m["cls_key"]][ai]
    p_cls = data[p + "p_cls"][ai]
    recent = data[p + "recent"][ai]
    y = data[p + "y"][ai]
    frp_thumb = data[p + "frp_map"][ai].astype(np.float32)
    vpd_thumb = data[p + "vpd_map"][ai].astype(np.float32)
    ndvi_thumb = data[p + "ndvi_map"][ai].astype(np.float32)
    sm_thumb = data[p + "sm_map"][ai].astype(np.float32)
    qu = data[p + "wind_quiver_u"][ai].astype(np.float32)
    qv = data[p + "wind_quiver_v"][ai].astype(np.float32)
    qs = data[p + "quiver_coords"]

    offset = int(data[p + "anim_offset"])
    n_anim = int(data[p + "n_anim"])
    ti = offset + ai
    dates = [str(d) for d in data[p + "trend_dates"]]
    date_str = dates[ti]

    n_fire = int(data[p + "n_fire"][ti])
    m_red = float(data[p + m["red_key"]][ti])
    p_red = float(data[p + "p_red_pct"][ti])
    m_any = float(data[p + m["any_key"]][ti])
    p_any = float(data[p + "p_any_pct"][ti])
    m_catch = float(data[p + m["catch_key"]][ti])
    p_catch = float(data[p + "p_catch"][ti])
    wind_ms = float(data[p + "wind_mean"][ti])
    wind_to = _wind_to_compass(float(data[p + "wind_u"][ti]), float(data[p + "wind_v"][ti]))
    vpd_kpa = float(data[p + "vpd_mean"][ti])
    tmax_c = float(data[p + "tmax_mean"][ti])
    frp_gw = float(data[p + "frp_gw"][ti])
    sm_val = float(data[p + "sm_mean"][ti])
    lai_val = float(data[p + "lai_mean"][ti])

    # 10.0 x 5.625 in @ 144 dpi = exact 1440 x 810 px. Min font 7.5 pt = 15.0 px (>= 14 px everywhere).
    FS = 7.5
    fig = plt.figure(figsize=(10.0, 5.625), dpi=dpi, facecolor="white")

    # ---- Top Banner
    fig.text(0.048, 0.955, m["mp4_title"], fontsize=10.5, fontweight="bold", color=INK, va="center")
    fig.text(
        0.480, 0.955, f"{sc_idx + 1}/{n_sc}: {sc['title']}",
        fontsize=7.8, fontweight="bold", color="white", va="center",
        bbox=dict(boxstyle="square,pad=0.25", facecolor=sc["badge_col"], edgecolor="none"),
    )
    lat_c = LAT0 - (sc["wy0"] + SIZE / 2) * PXLAT
    lon_c = LON0 + (sc["wx0"] + SIZE / 2) * PXLON
    fig.text(
        0.048, 0.916,
        f"{sc['subtitle']} ({abs(lat_c):.1f}\u00b0 S, {lon_c:.1f}\u00b0 E; 224 x 224 km)  |  "
        f"Wind {wind_ms:.1f} m/s toward {wind_to}",
        fontsize=7.8, color=INK, va="center",
    )
    day_col = "#A60E00" if n_fire >= 200 else ACCENT
    fig.text(
        0.978, 0.938, f"{date_str} ({ai + 1}/{n_anim})",
        fontsize=8.5, fontweight="bold", color="white", ha="right", va="center",
        bbox=dict(boxstyle="square,pad=0.28", facecolor=day_col, edgecolor="none"),
    )

    # ---- Upper Row: (a) Model risk classes, (b) Persistence, (c) 2x2 Drivers, Right Legend + Metrics + Locator
    ax_a = fig.add_axes([0.048, 0.456, 0.220, 0.391])
    _draw_class_map(
        ax_a, land, m_cls, recent, y, sc["wy0"], sc["wx0"],
        m["map_a_title"], lat_labels=True, fs=FS,
        show_scale=True, wind=(qu, qv, qs),
    )

    ax_b = fig.add_axes([0.282, 0.456, 0.220, 0.391])
    _draw_class_map(
        ax_b, land, p_cls, recent, y, sc["wy0"], sc["wx0"],
        "(b) Persistence (2019 classes)", lat_labels=False, fs=FS,
        show_scale=False, wind=None,
    )

    land2 = land.reshape(SIZE // 2, 2, SIZE // 2, 2).any(axis=(1, 3))
    drivers = [
        ("(c1) FRP (MW)", np.ma.masked_where(~land2, np.log1p(frp_thumb)), "inferno_r", 0.0, 5.0),
        ("(c2) VPD (kPa)", np.ma.masked_where(~land2, vpd_thumb), "YlOrBr", 0.3, 4.5),
        ("(c3) NDVI", np.ma.masked_where(~land2, ndvi_thumb), "YlGn", 0.1, 0.85),
        ("(c4) Soil moisture", np.ma.masked_where(~land2, sm_thumb), "PuBu", 0.0, 0.85),
    ]
    coords = [(0.520, 0.691), (0.620, 0.691), (0.520, 0.456), (0.620, 0.456)]
    for (mx, my), (mtitle, marr, mcmap, vmin, vmax) in zip(coords, drivers):
        ax_m = fig.add_axes([mx, my, 0.088, 0.156])
        cm_obj = plt.get_cmap(mcmap).copy()
        cm_obj.set_bad(OCEAN_BLUE)
        ax_m.imshow(marr, cmap=cm_obj, vmin=vmin, vmax=vmax, interpolation="nearest")
        if (~land2).any():
            ax_m.contour(land2.astype(float), levels=[0.5], colors="black", linewidths=0.4)
        ax_m.set_title(mtitle, fontsize=FS, fontweight="bold", color=INK, loc="left", pad=2)
        ax_m.set_xticks([]); ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_color("#9A9AA0"); sp.set_linewidth(0.55)

    fig.legend(
        handles=_legend_handles(), loc="upper left", bbox_to_anchor=(0.728, 0.878),
        frameon=False, fontsize=FS, handlelength=1.15, labelspacing=0.22, handletextpad=0.45,
        borderaxespad=0.0,
    )

    score_lines = (
        f"Next 3d fire: {n_fire} px\n"
        f"In red (0.1%): {_fmt_pct(m_red)} vs {_fmt_pct(p_red)}\n"
        f"Any colour: {m_any:.0f}% vs {p_any:.0f}%\n"
        f"F2 caught: {m_catch:.0f}% vs {p_catch:.0f}%\n"
        f"VPD {vpd_kpa:.1f} | Tmax {tmax_c:.0f}\u00b0C\n"
        f"FRP {frp_gw:.0f} GW | SM {sm_val:.2f}"
    )
    fig.text(
        0.732, 0.605, score_lines, fontsize=FS, color=INK, va="top", linespacing=1.24,
        bbox=dict(boxstyle="square,pad=0.26", facecolor="white", edgecolor="black", lw=0.65),
    )

    ax_map = fig.add_axes([0.902, 0.456, 0.080, 0.116])
    _draw_locator_inset(ax_map, data["land_overview"], sc)

    # ---- Lower 2 x 2 Synchronized White Trend Dashboard
    xs = np.arange(len(dates))

    def _add_playhead(ax):
        if offset > 0:
            ax.axvspan(-0.5, offset - 0.5, color="#F2F3F5", alpha=1.0, zorder=0)
        ax.axvline(ti, color=day_col, lw=1.4, alpha=0.88, zorder=6)

    # (d) Top-Left: Forecast Skill & Target Fire
    ax_d = fig.add_axes([0.052, 0.228, 0.382, 0.125])
    ax_df = ax_d.twinx()
    nf_ser = data[p + "n_fire"]
    bar_cols = ["#D8DCE2" if k != ti else "#F6AD55" for k in xs]
    ax_df.bar(xs, nf_ser, width=0.58, color=bar_cols, alpha=0.85, zorder=1)
    ax_df.set_ylim(0, max(float(nf_ser.max()), 50.0) * 1.48)
    ax_df.set_ylabel("Fire (px)", fontsize=FS, color=INK, labelpad=3)
    _style_white(ax_df, grid=False, fs=FS, show_bottom=False, show_left=False)

    ax_d.set_zorder(ax_df.get_zorder() + 1)
    ax_d.patch.set_alpha(0.0)
    m_ser, p_ser = data[p + m["catch_key"]], data[p + "p_catch"]
    ax_d.plot(xs, m_ser, color=m["line_col"], lw=1.6, marker="o", ms=2.8, label=f"{m['label']} caught (%)", zorder=4)
    ax_d.plot(xs, p_ser, color=PERSIST_COL, lw=1.2, ls="--", marker="s", ms=2.2, label="Persistence (%)", zorder=3)
    ax_d.plot(xs[ti], m_ser[ti], marker="o", ms=4.8, color=INK, zorder=5)
    ax_d.set_ylim(-4, 148)
    ax_d.set_yticks([0, 50, 100])
    ax_d.set_ylabel("Caught (%)", fontsize=FS, color=INK)
    _clean_trend_axis(ax_d, dates, show_xticklabels=False, fs=FS)
    _add_playhead(ax_d)
    ax_d.legend(loc="upper left", ncol=2, frameon=False, fontsize=FS, handlelength=1.4, borderaxespad=0.2)
    ax_d.set_title("(d) Daily share of fire caught (2019 F2) & burned area", fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=3)

    # (e) Bottom-Left: FRP, Recent Detections & Fuel Age
    ax_e = fig.add_axes([0.052, 0.050, 0.382, 0.125])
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
    ax_e.set_title("(e) Active fire power, detections & fuel age", fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=3)

    # (f) Top-Right: Fast Weather (VPD, Wind Speed, Tmax)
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
    ax_f.set_title("(f) Daily weather: VPD, wind speed & Tmax", fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=3)

    # (g) Bottom-Right: Slow Moisture, Rain, NDVI & LAI
    ax_g = fig.add_axes([0.550, 0.050, 0.382, 0.125])
    ax_gp = ax_g.twinx()
    ppt_ser, lai_ser = data[p + "ppt_mean"], data[p + "lai_mean"]
    ax_gp.bar(xs, ppt_ser, width=0.52, color="#63B3ED", alpha=0.45, label="Rain", zorder=1)
    rain_top = max(float(ppt_ser.max()), 10.0)
    ax_gp.set_ylim(0, rain_top * 1.50)
    ax_gp.set_ylabel("8d Rain (mm)", fontsize=FS, color=INK, labelpad=3)
    _style_white(ax_gp, grid=False, fs=FS, show_bottom=False, show_left=False)

    ax_g.set_zorder(ax_gp.get_zorder() + 1)
    ax_g.patch.set_alpha(0.0)
    sm_ser, nd_ser = data[p + "sm_mean"], data[p + "ndvi_mean"]
    ax_g.plot(xs, sm_ser, color=ACCENT, lw=1.6, label="SM", zorder=4)
    ax_g.plot(xs, nd_ser, color="#2E7D4F", lw=1.5, label="NDVI", zorder=4)
    lai_max = max(float(lai_ser.max()), 1.0)
    ax_g.plot(xs, lai_ser / max(5.0, lai_max), color="#1E4620", lw=1.2, ls="--", label="LAI", zorder=3)
    ax_g.set_ylim(-0.02, 1.42)
    ax_g.set_yticks([0.0, 0.5, 1.0])
    ax_g.set_ylabel("SM / NDVI", fontsize=FS, color=INK)
    _clean_trend_axis(ax_g, dates, show_xticklabels=True, fs=FS)
    _add_playhead(ax_g)
    hg1, lg1 = ax_g.get_legend_handles_labels()
    hg2, lg2 = ax_gp.get_legend_handles_labels()
    ax_g.legend(hg1 + hg2, lg1 + lg2, loc="upper left", ncol=4, frameon=False, fontsize=FS, handlelength=1.0, columnspacing=0.8, borderaxespad=0.2)
    ax_g.set_title(f"(g) Fuel moisture, 8d rain, NDVI & LAI ({lai_val:.1f})", fontsize=8.0, fontweight="bold", color=INK, loc="left", pad=3)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"))


def _render_gif_frame(data, sc, sc_idx, n_sc, ai, model_name, dpi=150):
    """Render one large map-only GIF frame (1280 x 675 >= 1200 px wide) matching README fig_events style."""
    from PIL import Image

    m = _model_meta(model_name)
    key = sc["key"]
    p = f"{key}_"
    land = data[p + "land"]
    m_cls = data[p + m["cls_key"]][ai]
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

    n_fire = int(data[p + "n_fire"][ti])
    m_red = float(data[p + m["red_key"]][ti])
    p_red = float(data[p + "p_red_pct"][ti])
    m_any = float(data[p + m["any_key"]][ti])
    p_any = float(data[p + "p_any_pct"][ti])
    m_catch = float(data[p + m["catch_key"]][ti])
    p_catch = float(data[p + "p_catch"][ti])
    wind_ms = float(data[p + "wind_mean"][ti])
    wind_to = _wind_to_compass(float(data[p + "wind_u"][ti]), float(data[p + "wind_v"][ti]))
    vpd_kpa = float(data[p + "vpd_mean"][ti])
    tmax_c = float(data[p + "tmax_mean"][ti])
    frp_gw = float(data[p + "frp_gw"][ti])
    sm_val = float(data[p + "sm_mean"][ti])

    # 8.5333 x 4.50 in @ 150 dpi = 1280 x 675 px (>= 1200 px wide)
    FS = 7.6
    fig = plt.figure(figsize=(8.5333, 4.50), dpi=dpi, facecolor="white")

    fig.text(0.048, 0.946, m["gif_title"], fontsize=10.5, fontweight="bold", color=INK, va="center")
    fig.text(
        0.440, 0.946, f"{sc_idx + 1}/{n_sc}: {sc['title']}",
        fontsize=7.8, fontweight="bold", color="white", va="center",
        bbox=dict(boxstyle="square,pad=0.25", facecolor=sc["badge_col"], edgecolor="none"),
    )
    lat_c = LAT0 - (sc["wy0"] + SIZE / 2) * PXLAT
    lon_c = LON0 + (sc["wx0"] + SIZE / 2) * PXLON
    fig.text(
        0.048, 0.892,
        f"{sc['subtitle']} ({abs(lat_c):.1f}\u00b0 S, {lon_c:.1f}\u00b0 E; 224 x 224 km)  |  "
        f"Wind {wind_ms:.1f} m/s toward {wind_to}",
        fontsize=7.8, color=INK, va="center",
    )
    day_col = "#A60E00" if n_fire >= 200 else ACCENT
    fig.text(
        0.978, 0.922, f"{date_str} ({ai + 1}/{n_anim})",
        fontsize=8.5, fontweight="bold", color="white", ha="right", va="center",
        bbox=dict(boxstyle="square,pad=0.28", facecolor=day_col, edgecolor="none"),
    )

    ax_a = fig.add_axes([0.048, 0.175, 0.340, 0.645])
    _draw_class_map(
        ax_a, land, m_cls, recent, y, sc["wy0"], sc["wx0"],
        m["gif_map_a_title"], lat_labels=True, fs=FS,
        show_scale=True, wind=(qu, qv, qs),
    )

    ax_b = fig.add_axes([0.408, 0.175, 0.340, 0.645])
    _draw_class_map(
        ax_b, land, p_cls, recent, y, sc["wy0"], sc["wx0"],
        "(b) Persistence (2019 classes)", lat_labels=False, fs=FS,
        show_scale=False, wind=None,
    )

    score_lines = (
        f"Next 3d fire: {n_fire} px\n"
        f"In red (0.1%):\n  {m['short']} {_fmt_pct(m_red)} | Pers {_fmt_pct(p_red)}\n"
        f"Any colour (3%):\n  {m['short']} {m_any:.0f}% | Pers {p_any:.0f}%\n"
        f"F2 caught:\n  {m['short']} {m_catch:.0f}% | Pers {p_catch:.0f}%\n"
        f"VPD {vpd_kpa:.1f} | Tmax {tmax_c:.0f}\u00b0C\n"
        f"FRP {frp_gw:.0f} GW | SM {sm_val:.2f}"
    )
    fig.text(
        0.770, 0.805, score_lines, fontsize=FS, color=INK, va="top", linespacing=1.24,
        bbox=dict(boxstyle="square,pad=0.30", facecolor="white", edgecolor="black", lw=0.65),
    )
    ax_map = fig.add_axes([0.790, 0.205, 0.165, 0.250])
    _draw_locator_inset(ax_map, data["land_overview"], sc)

    fig.legend(
        handles=_legend_handles(), loc="lower center", ncol=3, frameon=False, fontsize=FS,
        handlelength=1.2, handletextpad=0.45, columnspacing=1.35, labelspacing=0.28,
        bbox_to_anchor=(0.50, 0.008),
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

    FS = 7.0
    W = 17.7
    top_h, leg_h = 0.88, 1.48
    row_head, map_s, tick_h, foot_h = 0.42, 2.95, 0.42, 0.56
    row_tot = row_head + map_s + tick_h + foot_h
    H = top_h + n * row_tot + leg_h

    fig = plt.figure(figsize=(W * CM, H * CM), facecolor="white")

    # Right chart trimmed slightly (w_c3 = 3.78 -> ends 16.80 cm) so right SM/NDVI label stays inside 17.7 cm
    x_c0, x_c1 = 0.85, 3.98
    x_c2, w_c2 = 7.92, 4.10
    x_c3, w_c3 = 13.02, 3.78
    chart_h = 2.95

    fig.text(0.5, 1.0 - 0.12 / H, m["strip_title"], fontsize=8.8, fontweight="bold", color=INK, ha="center", va="top")
    for x0, cw, ch in (
        (x_c0, map_s, m["strip_col_a"]),
        (x_c1, map_s, "Persistence (2019 classes)"),
        (x_c2, w_c2, "Daily fire caught (%)"),
        (x_c3, w_c3, "Weather & fuel moisture"),
    ):
        fig.text((x0 + cw / 2) / W, 1.0 - 0.50 / H, ch, fontsize=7.5, fontweight="bold", color=INK, ha="center", va="top")

    short_names = {
        "black_summer": "NSW/VIC",
        "queensland_savanna": "N Queensland",
        "top_end_nt": "Top End NT",
        "wa_ignition": "SW WA",
    }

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
            fontsize=7.3, fontweight="bold", color=INK, ha="left", va="top",
        )

        # Col 0: Model risk classes + wind + lat/lon degree ticks
        ax0 = fig.add_axes([x_c0 / W, y_map_bot / H, map_s / W, map_s / H])
        _draw_class_map(
            ax0, land, m_cls, recent, y, sc["wy0"], sc["wx0"],
            "", lat_labels=True, fs=FS, show_scale=(row_i == 0), wind=(qu, qv, qs),
        )
        m_r = float(data[p + m["red_key"]][ti])
        m_a = float(data[p + m["any_key"]][ti])
        mrs = f"{m_r:.1f}" if m_r < 10 else f"{m_r:.0f}"
        ax0.text(
            0.5, -(tick_h + 0.04) / map_s, f"{mrs} % in red, {m_a:.0f} % any colour",
            transform=ax0.transAxes, fontsize=FS, color=INK, ha="center", va="top",
        )

        # Col 1: Persistence risk classes (lon degree ticks only)
        ax1 = fig.add_axes([x_c1 / W, y_map_bot / H, map_s / W, map_s / H])
        _draw_class_map(
            ax1, land, p_cls, recent, y, sc["wy0"], sc["wx0"],
            "", lat_labels=False, fs=FS, show_scale=False, wind=None,
        )
        p_r = float(data[p + "p_red_pct"][ti])
        p_a = float(data[p + "p_any_pct"][ti])
        prs = f"{p_r:.1f}" if p_r < 10 else f"{p_r:.0f}"
        ax1.text(
            0.5, -(tick_h + 0.04) / map_s, f"{prs} % in red, {p_a:.0f} % any colour",
            transform=ax1.transAxes, fontsize=FS, color=INK, ha="center", va="top",
        )

        # Col 2: Daily share of fire caught (%) with date labels on EVERY row
        ax2 = fig.add_axes([x_c2 / W, y_map_bot / H, w_c2 / W, chart_h / H])
        xs = np.arange(len(dates))
        if offset > 0:
            ax2.axvspan(-0.5, offset - 0.5, color="#F2F3F5", zorder=0)
        ax2.plot(xs, data[p + m["catch_key"]], color=m["line_col"], lw=1.35, label=f"{m['label']} %")
        ax2.plot(xs, data[p + "p_catch"], color=PERSIST_COL, lw=1.0, ls="--", label="Persistence %")
        ax2.axvline(ti, color="#A60E00", lw=1.0, alpha=0.80)
        ax2.set_ylim(-4, 128)
        ax2.set_yticks([0, 50, 100])
        ax2.set_ylabel("Caught (%)", fontsize=FS, labelpad=2)
        _clean_trend_axis(ax2, dates, show_xticklabels=True, fs=FS)
        if row_i == 0:
            ax2.legend(loc="upper left", ncol=2, frameon=False, fontsize=FS, handlelength=1.4, borderaxespad=0.2)

        # Col 3: Inputs trend with date labels on EVERY row (no top/right spines)
        ax3 = fig.add_axes([x_c3 / W, y_map_bot / H, w_c3 / W, chart_h / H])
        if offset > 0:
            ax3.axvspan(-0.5, offset - 0.5, color="#F2F3F5", zorder=0)
        ax3.plot(xs, data[p + "vpd_mean"], color="#E07A1A", lw=1.3, label="VPD (kPa)")
        ax3.plot(xs, data[p + "wind_mean"], color=ACCENT, lw=1.05, ls="--", label="Wind (m/s)")
        v_top = max(float(data[p + "vpd_mean"].max()), float(data[p + "wind_mean"].max()), 4.0)
        ax3.set_ylim(0, v_top * 1.38)
        ax3.set_ylabel("VPD / Wind", fontsize=FS, labelpad=2)
        _clean_trend_axis(ax3, dates, show_xticklabels=True, fs=FS)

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
            ax3.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, frameon=False, fontsize=FS, columnspacing=0.8, borderaxespad=0.2)

    fig.legend(
        handles=_legend_handles(), loc="lower center", ncol=3, frameon=False, fontsize=FS,
        handlelength=1.2, handletextpad=0.45, columnspacing=1.35, labelspacing=0.30,
        bbox_to_anchor=(0.50, 0.004),
    )
    fig.savefig(out_path, dpi=400, facecolor="white")
    plt.close(fig)
    print(f"wrote strip {out_path}", flush=True)


def render(cache_path=CACHE, out_dir=HERE, scenario_filter=None, model_name="smolder", preview_only=False):
    import imageio.v2 as imageio
    from PIL import Image

    _apply_readme_rc()
    data = np.load(cache_path)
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
            mp4_fr = _render_mp4_frame(data, sc, s_idx, len(sc_list), ai, model_name, dpi=144)
            gif_fr = _render_gif_frame(data, sc, s_idx, len(sc_list), ai, model_name, dpi=150)
            Image.fromarray(mp4_fr).save(os.path.join(out_dir, f"preview_{model_name}_mp4_{sc['key']}.png"))
            Image.fromarray(gif_fr).save(os.path.join(out_dir, f"preview_{model_name}_gif_{sc['key']}.png"))
        _render_scenario_strip(data, sc_list, os.path.join(out_dir, f"preview_{model_name}_strip.png"), model_name)
        print(f"wrote previews for {model_name}", flush=True)
        return

    mp4_frames = []
    gif_frames = []
    for s_idx, sc in enumerate(sc_list):
        n_a = int(data[f"{sc['key']}_n_anim"])
        sc_mp4 = [_render_mp4_frame(data, sc, s_idx, len(sc_list), ai, model_name, dpi=144) for ai in range(n_a)]
        sc_gif = [_render_gif_frame(data, sc, s_idx, len(sc_list), ai, model_name, dpi=150) for ai in range(n_a)]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", action="store_true", help="Build multi-scenario cache from stored SMOLDER, persistence, and frozen XGBoost")
    parser.add_argument("--model", choices=("smolder", "xgboost", "all"), default="smolder", help="Model variant to render")
    parser.add_argument("--scenario", type=str, default=None, help="Optional single scenario key to render")
    parser.add_argument("--preview", action="store_true", help="Render representative frames per scenario into --out-dir")
    parser.add_argument("--out-dir", type=str, default=HERE, help="Output directory")
    args = parser.parse_args()
    if args.cache:
        build_cache()
    else:
        models = ("smolder", "xgboost") if args.model == "all" else (args.model,)
        for m in models:
            render(out_dir=args.out_dir, scenario_filter=args.scenario, model_name=m, preview_only=args.preview)


if __name__ == "__main__":
    main()
