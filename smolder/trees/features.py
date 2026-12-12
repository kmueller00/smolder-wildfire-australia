"""Pixel features for a gradient-boosted tree baseline with SMOLDER's inputs and context.

Every sample is built by the model's own data module (DualWindowDataset.sample_at, 384 px
tiles), so the trees read exactly the values the network reads, with the same delays.

For one pixel and one issue day the features are
  time     every input at the pixel on all 14 daily steps (fast) and all 18 8-day steps (slow),
           the static maps, land cover and climate class
  space    window means of summaries of every input, out to the reach of the network:
           5 x 5 kernels give radius 2 per ConvLSTM step plus 2 for the output convolution,
           so 30 px for the 14 daily steps and 38 px for the 18 slow steps
  direction  fire and elevation in windows north, south, east and west of the pixel
The distance-to-fire input exp(-d / 5 px) is floored at d = 30 px, so that it cannot tell the
trees about fire further away than the network can reach.

  train    every STRIDE_TRAIN-th issue day of 2015-2018: all fire pixels (at most N_FIRE a day),
           N_NEAR land pixels within 30 px of recent fire and N_FAR further away without fire,
           with weights that restore their shares
  eval     EVAL_YEAR: the pixels of the national evaluation (every fire pixel and the
           default_rng(0) 1-in-500 sample of the others), with the stored SMOLDER score and the
           persistence score of the same pixels

  set -a; source configs/smolder.env; source configs/smolder_new_runs.env; source configs/smolder_final.env; set +a
  COMPACT_STATICS=0 CAUSAL_INPUTS=1 OUT_DIR=<dir> SCORES=<SMOLDER scores of EVAL_YEAR> \\
    python -m smolder.trees.features
"""
import json
import os
import time
from multiprocessing import get_context

import numcodecs.blosc
import numpy as np
import torch
from scipy import ndimage

from smolder.data.io import daily_cube, open_zarr_root
from smolder.data.zarr_dual_datamodule import check_checkpoint_inputs, DualPatchConfig, DualWindowDataset
from smolder.evaluation.evaluate_national import (DILATE, NEG_FRAC, OFFSETS, PATCH, env_flag, tile_origins, valid_days)
from smolder.evaluation.evaluate_persistence import persistence_score

OUT_DIR = os.environ.get("OUT_DIR", "")
EVAL_YEAR = int(os.environ.get("EVAL_YEAR", 2019))
TRAIN_YEARS = tuple(int(v) for v in os.environ.get("TRAIN_YEARS", "2015,2016,2017,2018").split(","))
STRIDE_TRAIN = int(os.environ.get("STRIDE_TRAIN", 3))
N_FIRE = int(os.environ.get("N_FIRE", 6000))
N_NEAR = int(os.environ.get("N_NEAR", 4000))
N_FAR = int(os.environ.get("N_FAR", 4000))
WORKERS = int(os.environ.get("WORKERS", 64))
SPLITS = os.environ.get("SPLITS", "train,eval").split(",")
CKPT = os.environ.get("CKPT", "checkpoints/smolder_causal_swa.ckpt")
LIMIT_DAYS = int(os.environ.get("LIMIT_DAYS", 0))              # smoke test only

NEAR_PX = 30                                                    # reach of the fast branch
RAD_FAST = (1, 2, 4, 8, 16, 30)
RAD_SLOW = (1, 2, 4, 8, 16, 38)
DIRS = ((4, 3), (16, 12))                                       # (offset, half width) of the side windows
G = {}
numcodecs.blosc.use_threads = False                             # the workers are forked


# ---------------------------------------------------------------- data module
def make_dataset(year):
    cube = daily_cube(year)
    return DualWindowDataset(DualPatchConfig(
        zarr_paths=(cube,), stats_path="channel_stats_2015_2018.json", slow_cube_path="cube_slow_8day.zarr",
        day_offset=OFFSETS[year], patch_size=PATCH, samples_per_epoch=1, seed=0, deterministic=True,
        fire_history=True, fire_history_lags=(3, 4, 5), fire_history_distance=True,
        use_lightning=env_flag("USE_LIGHTNING"), use_elevation=env_flag("USE_ELEVATION"),
        use_slope_aspect=env_flag("USE_SLOPE_ASPECT"), use_fuel_age=env_flag("USE_FUEL_AGE"),
        use_wind_dir=env_flag("USE_WIND_DIR"), use_ffdi=env_flag("USE_FFDI"), use_fmc=env_flag("USE_FMC"),
        fmc_store=os.environ.get("FMC_STORE", "fmc_weekly_ff.zarr")))


def channels(ds):
    """Names and indices of the dynamic and static channels of x_fast and x_slow."""
    lay = ds.channel_layout()
    fast, slow = lay["fast"], lay["slow"]
    fh = fast["fire history"]
    assert len(fh) == 4, fh                                     # 3 history windows and the distance
    dyn = [("vpd", fast["VPD"][0]), ("tmax", fast["TMAX"][0]), ("wind", fast["WIND"][0]),
           ("fire_d0_2", fh[0]), ("fire_d1_3", fh[1]), ("fire_d2_4", fh[2]), ("fire_dist", fh[3]),
           ("fuel_age", fast["fuel age"][0])]
    dyn += [(f"frp_{n}", i) for n, i in zip(("sum", "ndet", "night"), fast["fire radiative power"])]
    dyn += [(n, i) for n, i in zip(("wind_u", "wind_v"), fast["wind u/v"])]
    dyn += [("ndvi", fast["NDVI (fast)"][0]), ("wind_align", fast["downwind alignment"][0])]
    sdyn = [("lai", slow["LAI"][0]), ("soil_moisture", slow["SM"][0]), ("precip", slow["PPT"][0])]
    stat = [("biomass", fast["biomass"][0]), ("landmask", fast["landmask"][0]), ("elevation", fast["elevation"][0]),
            ("slope", fast["slope"][0]), ("aspect_sin", fast["aspect"][0]), ("aspect_cos", fast["aspect"][1]),
            ("doy_sin", fast["day of year"][0]), ("doy_cos", fast["day of year"][1])]
    return dyn, sdyn, stat


def integral(m):
    out = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.float64)
    np.cumsum(m, axis=0, dtype=np.float64, out=out[1:, 1:])
    np.cumsum(out[1:, 1:], axis=1, out=out[1:, 1:])
    return out


def corners(rows, cols, dr, dc, half, shape):
    """Window of half width `half` centred (dr, dc) from each pixel, clipped to the patch."""
    H, W = shape
    r0 = np.clip(rows + dr - half, 0, H - 1); r1 = np.clip(rows + dr + half + 1, r0 + 1, H)
    c0 = np.clip(cols + dc - half, 0, W - 1); c1 = np.clip(cols + dc + half + 1, c0 + 1, W)
    return r0, r1, c0, c1, ((r1 - r0) * (c1 - c0)).astype(np.float64)


def window_mean(ii, box):
    r0, r1, c0, c1, area = box
    return (ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]) / area


def tile_features(ds, D, y0, x0, rows, cols):
    """Feature matrix (n pixels, F) float32 of local pixels (rows, cols) of one tile, and the names."""
    b = ds.sample_at(D + 1, y0, x0)
    xf, xs, xc = b["x_fast"].numpy(), b["x_slow"].numpy(), b["x_cat"].numpy()
    dyn, sdyn, stat = channels(ds)
    idx = dict(dyn)
    xf[..., idx["fire_dist"]] = np.maximum(xf[..., idx["fire_dist"]], np.float32(np.exp(-NEAR_PX / 5.0)))
    n, T, Ts = rows.size, xf.shape[0], xs.shape[0]
    names, cols_out = [], []

    # ---- the pixel itself, every time step
    for name, i in dyn:
        cols_out.append(xf[:, rows, cols, i].T)
        names += [f"pix|{name}|t-{T - 1 - j}" for j in range(T)]
    for name, i in sdyn:
        cols_out.append(xs[:, rows, cols, i].T)
        names += [f"pix|{name}|bin-{Ts - 1 - j}" for j in range(Ts)]
    cols_out.append(np.stack([xf[-1, rows, cols, i] for _, i in stat], axis=1))
    names += [f"pix|{name}|static" for name, _ in stat]
    cols_out.append(xc[rows, cols].astype(np.float32))
    names += ["pix|landcover|class", "pix|climate_zone|class"]

    # ---- window means of summary maps
    fast_maps = []
    for name, i in dyn:
        fast_maps.append((name, "last", xf[-1, :, :, i]))
        fast_maps.append((name, "mean14", xf[:, :, :, i].mean(axis=0)))
    union = xf[:, :, :, idx["fire_d0_2"]].max(axis=0)
    fast_maps.append(("fire_d0_2", "any16d", union))
    slow_maps = []
    for name, i in sdyn:
        slow_maps.append((name, "last", xs[-1, :, :, i]))
        slow_maps.append((name, "mean18", xs[:, :, :, i].mean(axis=0)))
        slow_maps.append((name, "mean4", xs[-4:, :, :, i].mean(axis=0)))
    stat_i = dict(stat)
    for name in ("biomass", "elevation", "slope", "landmask"):
        slow_maps.append((name, "static", xf[-1, :, :, stat_i[name]]))
    shape = xf.shape[1:3]
    for maps, radii in ((fast_maps, RAD_FAST), (slow_maps, RAD_SLOW)):
        boxes = [corners(rows, cols, 0, 0, r, shape) for r in radii]
        for name, what, m in maps:
            ii = integral(m)
            cols_out.append(np.stack([window_mean(ii, bx) for bx in boxes], axis=1))
            names += [f"win|{name}|{what}|r{r}" for r in radii]

    # ---- fire and elevation to the north, south, east and west
    sides = [(f"{d}{off}", corners(rows, cols, sr * off, sc * off, half, shape))
             for off, half in DIRS for d, sr, sc in (("N", -1, 0), ("S", 1, 0), ("W", 0, -1), ("E", 0, 1))]
    for name, what, m in (("fire_d0_2", "last", xf[-1, :, :, idx["fire_d0_2"]]), ("fire_d0_2", "any16d", union),
                          ("elevation", "static", xf[-1, :, :, stat_i["elevation"]])):
        ii = integral(m)
        cols_out.append(np.stack([window_mean(ii, bx) for _, bx in sides], axis=1))
        names += [f"dir|{name}|{what}|{s}" for s, _ in sides]

    X = np.concatenate(cols_out, axis=1).astype(np.float32)
    assert X.shape == (n, len(names)), (X.shape, len(names))
    return X, names


# ---------------------------------------------------------------- which pixels
def _days_init():
    torch.set_num_threads(1)


def _grid(year):
    if year not in G:
        g = open_zarr_root(daily_cube(year))
        G[year] = (np.asarray(g["landmask"][...]) > 0, g["y_fire_3d"])
    return G[year]


def plan_eval_day(args):
    """Persistence score, distance to recent fire and the new-fire flag at the sampled pixels."""
    D, idx = args
    land, yarr = _grid(EVAL_YEAR)
    y = (np.asarray(yarr[D]) > 0) & land
    recent = (np.asarray(yarr[D - 3]) > 0) & land
    score, dist = persistence_score(recent, np.random.default_rng([0, D]))
    new = y & ~ndimage.binary_dilation(recent, iterations=DILATE)
    return D, score.ravel()[idx].astype(np.float64), dist.ravel()[idx].astype(np.float32), new.ravel()[idx]


def plan_train_day(args):
    year, D = args
    land, yarr = _grid(year)
    rng = np.random.default_rng([year, D])
    y = (np.asarray(yarr[D]) > 0) & land
    recent = (np.asarray(yarr[D - 3]) > 0) & land
    near = (ndimage.distance_transform_edt(~recent) <= NEAR_PX) if recent.any() else np.zeros_like(land)
    idx, lab, w = [], [], []
    for mask, cap, label in ((y, N_FIRE, 1), (land & ~y & near, N_NEAR, 0), (land & ~y & ~near, N_FAR, 0)):
        pool = np.flatnonzero(mask)
        if pool.size == 0:
            continue
        take = pool if pool.size <= cap else rng.choice(pool, cap, replace=False)
        idx.append(take); lab.append(np.full(take.size, label, np.uint8))
        w.append(np.full(take.size, pool.size / take.size, np.float32))
    return year, D, np.concatenate(idx), np.concatenate(lab), np.concatenate(w)


def eval_pixels():
    land, yarr = _grid(EVAL_YEAR)
    days = [int(d) for d in valid_days(EVAL_YEAR, 1)[0]]
    sc = np.load(os.environ["SCORES"], mmap_mode="r")
    assert days == [int(d) for d in np.load(os.environ["SCORES"] + ".days.npy")], "scores and issue days differ"
    assert sc.shape == (len(days), int(land.sum()))
    land_index = np.full(land.size, -1, np.int64)
    land_index[np.flatnonzero(land)] = np.arange(int(land.sum()))
    rng = np.random.default_rng(0)                              # the stream of the national evaluation
    use = days[:LIMIT_DAYS] if LIMIT_DAYS else days
    rows = []
    for i, D in enumerate(use):
        y = (np.asarray(yarr[D]) > 0) & land
        neg = land & ~y & (rng.random(land.shape) < NEG_FRAC)
        idx = np.flatnonzero(y | neg)
        rows.append((D, idx, y.ravel()[idx].astype(np.uint8), np.asarray(sc[i], np.float32)[land_index[idx]]))
    with get_context("fork").Pool(min(WORKERS, 32), initializer=_days_init) as pool:
        extra = {r[0]: r[1:] for r in pool.imap_unordered(plan_eval_day, [(D, idx) for D, idx, _, _ in rows])}
    meta = dict(
        day=np.concatenate([np.full(idx.size, D, np.int32) for D, idx, _, _ in rows]),
        pixel=np.concatenate([r[1] for r in rows]),
        y=np.concatenate([r[2] for r in rows]),
        smolder=np.concatenate([r[3] for r in rows]),
        persistence=np.concatenate([extra[r[0]][0] for r in rows]),
        dist_px=np.concatenate([extra[r[0]][1] for r in rows]),
        new=np.concatenate([extra[r[0]][2] for r in rows]))
    meta["weight"] = np.where(meta["y"] > 0, 1.0, 1.0 / NEG_FRAC).astype(np.float32)
    return meta, [(EVAL_YEAR, D, idx) for D, idx, _, _ in rows]


def train_pixels():
    jobs = []
    for year in TRAIN_YEARS:
        days = [int(d) for d in valid_days(year, 1)[0]]
        if year == 2015:
            days = [d for d in days if d >= 176]                # 144 days of slow history and the LAI delay
        days = [d for d in days if d >= 18]                    # full fire history inside the year
        jobs += [(year, D) for D in days[::STRIDE_TRAIN]]
    if LIMIT_DAYS:
        jobs = jobs[::max(1, len(jobs) // LIMIT_DAYS)][:LIMIT_DAYS]
    with get_context("fork").Pool(min(WORKERS, 32), initializer=_days_init) as pool:
        res = sorted(pool.imap_unordered(plan_train_day, jobs), key=lambda r: (r[0], r[1]))
    meta = dict(year=np.concatenate([np.full(r[2].size, r[0], np.int16) for r in res]),
                day=np.concatenate([np.full(r[2].size, r[1], np.int32) for r in res]),
                pixel=np.concatenate([r[2] for r in res]), y=np.concatenate([r[3] for r in res]),
                weight=np.concatenate([r[4] for r in res]))
    return meta, [(r[0], r[1], r[2]) for r in res]


def tile_tasks(groups, H, W):
    """(year, day, y0, x0, local rows, local cols, output rows): each pixel in the tile in
    which it lies furthest from the edge."""
    ys, xs = tile_origins(H, W)

    def best(v, origins):
        m = np.stack([np.where((v >= o) & (v < o + PATCH), np.minimum(v - o, o + PATCH - 1 - v), -1)
                      for o in origins])
        return np.asarray(origins)[m.argmax(axis=0)]

    tasks, start = [], 0
    for year, D, idx in groups:
        r, c = np.divmod(idx, W)
        y0, x0 = best(r, ys), best(c, xs)
        key = y0 * 100000 + x0
        order = np.argsort(key, kind="stable")
        cut = np.r_[0, np.flatnonzero(np.diff(key[order])) + 1, idx.size]
        for a, b in zip(cut[:-1], cut[1:]):
            sel = order[a:b]
            tasks.append((year, D, int(y0[sel[0]]), int(x0[sel[0]]), (r[sel] - y0[sel[0]]).astype(np.int32),
                          (c[sel] - x0[sel[0]]).astype(np.int32), start + sel))
        start += idx.size
    return tasks, start


# ---------------------------------------------------------------- extraction
def _work_init(path):
    torch.set_num_threads(1)
    G["out"] = np.lib.format.open_memmap(path, mode="r+")


def work(args):
    year, D, y0, x0, rows, cols, out_rows = args
    X, _ = tile_features(G["ds"][year], D, y0, x0, rows, cols)
    G["out"][out_rows] = X.astype(np.float16)
    return out_rows.size


def run_split(split):
    t0 = time.time()
    meta, groups = eval_pixels() if split == "eval" else train_pixels()
    land = _grid(groups[0][0])[0]
    tasks, n = tile_tasks(groups, *land.shape)
    for year in sorted({g[0] for g in groups}):
        if year not in G.setdefault("ds", {}):
            G["ds"][year] = make_dataset(year)                  # opened before the fork, shared by the workers
    year, D, y0, x0, rows, cols, _ = tasks[0]
    t1 = time.time()
    X, names = tile_features(G["ds"][year], D, y0, x0, rows, cols)
    print(f"[tree] {split}: {n:,} pixels in {len(tasks):,} tiles, {len(names)} features; first tile "
          f"{time.time() - t1:.1f} s; {int(meta['y'].sum()):,} fire pixels", flush=True)
    path = os.path.join(OUT_DIR, f"{split}_X.npy")
    np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n, len(names))).flush()
    np.savez(os.path.join(OUT_DIR, f"{split}_meta.npz"), **meta)
    json.dump(names, open(os.path.join(OUT_DIR, "feature_names.json"), "w"))
    done = 0
    with get_context("fork").Pool(WORKERS, initializer=_work_init, initargs=(path,)) as pool:
        for i, k in enumerate(pool.imap_unordered(work, tasks, chunksize=4), 1):
            done += k
            if i % 2000 == 0:
                el = time.time() - t1
                print(f"  {i:,}/{len(tasks):,} tiles, {el:.0f} s, {el / i * (len(tasks) - i) / 60:.0f} min left",
                      flush=True)
    assert done == n, (done, n)
    open(os.path.join(OUT_DIR, f"{split}.done"), "w").write(f"{n} {len(names)}\n")
    print(f"[tree] {split} done in {(time.time() - t0) / 60:.1f} min", flush=True)


def main():
    if not OUT_DIR:
        raise RuntimeError("OUT_DIR environment variable must be set")
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(1)
    check_checkpoint_inputs(CKPT if os.path.isabs(CKPT) else os.path.join(os.path.dirname(__file__), "..", "..", CKPT))
    for split in SPLITS:
        run_split(split)


if __name__ == "__main__":
    main()
