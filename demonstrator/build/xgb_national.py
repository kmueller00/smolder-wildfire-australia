"""XGBoost risk maps for every land pixel of Australia on chosen issue days of 2020.

The tuned XGBoost of the repository (checkpoints/xgboost_tuned_all.ubj, 664 trees, 562 features)
is applied to every land pixel (STRIDE 1) or to every STRIDE-th pixel in both directions, with the
same feature code as the evaluation (smolder.trees.features.tile_features) and the same inputs as
the network (causal setting).  Per issue day D these files are written:

    xgb_<D>.npy        uint8 map, low three bits = rank class 0..5, bit 7 = flagged at the 2019 best F2
                       threshold (margin -1.4713, as in the README figures), 0 on ocean.  With STRIDE 1 and
                       FACTOR 2 the map is pooled to 2 km cells (maximum class, flag if any pixel is flagged);
                       without --factor it is the map of the scored pixels.
    xgbstats_<D>.json  flagged land pixels and fire pixels of days D+1 to D+3 caught, counted on the 1 km pixels

Rank classes use the fixed limits of 2019 (weighted land days of 2019), the same as the README
event figure.  Run from the data directory so that the relative cube paths resolve:

    cd $SMOLDER_DATA
    PYTHONPATH=<repo> python <repo>/demonstrator/build/xgb_national.py --days 100:103 --out <dir>

The check at the end compares the new margins at the pixels of the stored 2020 evaluation sample
(xgb_optuna/year2020) with the stored scores: the largest difference must be below 0.02.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

XGB_UBJ = os.path.join(REPO, "checkpoints", "xgboost_tuned_all.ubj")
XGB_META = os.path.join(REPO, "checkpoints", "xgboost_tuned_all.json")
CURVES = os.path.join(REPO, "results", "v28", "model_curves_2020.json")
XGBOOST_LIMITS = np.array([-0.5548497, -1.3201272, -2.6217065, -3.7565813, -4.8706803], dtype=np.float64)

CAUSAL_ENV = (
    ("CAUSAL_INPUTS", "1"), ("COMPACT_STATICS", "0"), ("FAST_STORES", "1"), ("FIRE_HISTORY", "1"),
    ("FIRE_HISTORY_LAGS", "3:4:5"), ("FIRE_HISTORY_DISTANCE", "1"), ("USE_LIGHTNING", "0"),
    ("USE_ELEVATION", "1"), ("USE_SLOPE_ASPECT", "1"), ("USE_FUEL_AGE", "1"), ("FUEL_AGE_LOOKBACK", "1095"),
    ("USE_WIND_DIR", "0"), ("USE_FFDI", "0"), ("USE_FMC", "0"), ("VPD_SOURCE", "barra"), ("USE_FRP", "1"),
    ("USE_BARRA_UV", "1"), ("SLOW_VEG", "lai500"), ("USE_FAST_NDVI", "1"), ("USE_WIND_ALIGN", "1"),
    ("USE_VPD_ANOMALY", "0"),
)
for _k, _v in CAUSAL_ENV:
    os.environ[_k] = _v

G = {}


def _init():
    import torch
    torch.set_num_threads(1)


def _tile(task):
    from smolder.trees.features import tile_features
    _, D, y0, x0, rows, cols, out_rows = task
    X, names = tile_features(G["ds"], D, y0, x0, rows, cols)
    return out_rows, X.astype(np.float16), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", required=True, help="a:b (half open) or comma list of issue day indices of 2020")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--factor", type=int, default=1, help="pool the 1 km map to cells of FACTOR x FACTOR (needs stride 1)")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--threads", type=int, default=72)
    ap.add_argument("--chunk", type=int, default=400000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true", help="compare with the stored evaluation sample")
    ap.add_argument("--skip-existing", action="store_true", help="skip days whose files exist (resume)")
    ap.add_argument("--reverse", action="store_true", help="process the days from the last to the first (a second job can work from the other end)")
    a = ap.parse_args()
    if ":" in a.days:
        lo, hi = a.days.split(":")
        days = list(range(int(lo), int(hi)))
    else:
        days = [int(v) for v in a.days.split(",")]
    if a.reverse:
        days = days[::-1]
    os.makedirs(a.out, exist_ok=True)

    import numcodecs.blosc
    import torch
    import xgboost as xgb
    from smolder.data.io import daily_cube, open_zarr_root
    from smolder.trees.features import make_dataset, tile_tasks

    numcodecs.blosc.use_threads = False
    torch.set_num_threads(1)
    g = open_zarr_root(daily_cube(2020))
    land = np.asarray(g["landmask"][...]) > 0
    H, W = land.shape
    y_arr = g["y_fire_3d"]
    assert a.factor == 1 or a.stride == 1
    ds = make_dataset(2020)
    G["ds"] = ds

    info = json.load(open(XGB_META))
    cols = info["columns"]
    n_it = int(info["best_iteration"]) + 1
    thr_margin = float(json.load(open(CURVES))["models"]["XGBoost"]["threshold_2019_best_f2"])   # F2 optimum of 2019
    booster = xgb.Booster()
    booster.load_model(XGB_UBJ)
    booster.set_param({"nthread": a.threads})

    s = a.stride
    sel = np.zeros((H, W), bool)
    sel[s // 2::s, s // 2::s] = True
    sel &= land
    idx_all = np.flatnonzero(sel.ravel()).astype(np.int64)
    oh, ow = -(-H // s), -(-W // s)
    out_r = ((idx_all // W) // s).astype(np.int64)
    out_c = ((idx_all % W) // s).astype(np.int64)
    print(f"land pixels scored per day: {idx_all.size} (stride {s}), output grid {oh}x{ow}", flush=True)

    sample = None
    if a.check:
        data_dir = os.environ.get("SMOLDER_DATA", ".")
        meta = np.load(os.path.join(data_dir, "xgb_optuna", "year2020", "eval_meta.npz"))
        st = np.load(os.path.join(data_dir, "xgb_optuna", "year2020", "eval_scores.npz"))["XGBoost_all_inputs"]
        sample = (np.asarray(meta["day"]), np.asarray(meta["pixel"], np.int64), np.asarray(st, np.float64))

    fnames_ref = None
    with get_context("fork").Pool(a.workers, initializer=_init) as pool:
        for D in days:
            if a.skip_existing and os.path.exists(os.path.join(a.out, f"xgbstats_{D:03d}.json")):
                continue
            if a.reverse:                                   # a day that the other end has begun is left to it
                try:
                    os.close(os.open(os.path.join(a.out, f"xgb_{D:03d}.lock"), os.O_CREAT | os.O_EXCL))
                except FileExistsError:
                    break
            t0 = time.time()
            tasks, n_px = tile_tasks([(2020, D, idx_all)], H, W)
            X = np.empty((n_px, len(cols)), np.float16)
            for out_rows, Xt, names in pool.imap_unordered(_tile, tasks, chunksize=1):
                if fnames_ref is None:
                    fnames_ref = names
                    assert len(names) == info["n_features"], len(names)
                X[out_rows] = Xt[:, cols]
            t1 = time.time()
            marg = np.empty(n_px, np.float64)
            ftypes = ["c" if fnames_ref[i].endswith("|class") else "q" for i in cols]
            fids = [f"f{i}" for i in cols]
            for lo in range(0, n_px, a.chunk):
                dm = xgb.DMatrix(X[lo:lo + a.chunk].astype(np.float32), feature_names=fids, feature_types=ftypes,
                                 enable_categorical=True)
                marg[lo:lo + a.chunk] = booster.predict(dm, iteration_range=(0, n_it), output_margin=True)
            cls = np.sum([marg >= lim for lim in XGBOOST_LIMITS], axis=0).astype(np.uint8)
            cls |= (marg >= thr_margin).astype(np.uint8) << 7
            m = np.zeros((oh, ow), np.uint8)
            m[out_r, out_c] = cls
            tgt = (np.asarray(y_arr[D]) > 0) & land
            if s == 1:
                flag = (m >> 7) > 0
                stats = dict(day=int(D), flagged=int(flag.sum()), caught=int((flag & tgt).sum()), fire=int(tgt.sum()))
                json.dump(stats, open(os.path.join(a.out, f"xgbstats_{D:03d}.json"), "w"))
            if a.factor > 1:
                f = a.factor
                hb, wb = -(-H // f), -(-W // f)
                pad = np.zeros((hb * f, wb * f), np.uint8)
                pad[:H, :W] = m
                b = pad.reshape(hb, f, wb, f)
                m = (b & 7).max(axis=(1, 3)) | ((b >> 7).max(axis=(1, 3)) << 7)
            np.save(os.path.join(a.out, f"xgb_{D:03d}.npy"), m.astype(np.uint8))
            msg = (f"day {D}: features {t1 - t0:.0f} s, predict {time.time() - t1:.0f} s, "
                   f"flagged {(marg >= thr_margin).mean() * 100:.4f} % of scored land, top class {(cls & 7 == 5).mean() * 100:.4f} %")
            if sample is not None:
                sd, sp, sm = sample
                k = sd == D
                if k.any():
                    # sample pixels as positions in the scored set (only those on the stride grid)
                    pos = np.searchsorted(idx_all, sp[k])
                    ok = (pos < idx_all.size) & (idx_all[np.minimum(pos, idx_all.size - 1)] == sp[k])
                    if ok.any():
                        diff = np.abs(marg[pos[ok]] - sm[k][ok])
                        msg += f", check on {int(ok.sum())} sample pixels: max diff {diff.max():.4f}"
                    else:
                        msg += ", no sample pixel on the stride grid for this day"
            print(msg, flush=True)


if __name__ == "__main__":
    main()
