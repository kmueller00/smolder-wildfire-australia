"""U-Net layer of the model use case demonstrator, on cells of FACTOR x FACTOR pixels, for the issue days of 2020.

The same recipe as the ConvLSTM layer of layers.py, with the stored national scores of the U-Net
(experiments_scores/unet_inputs_paperloss_seed123_2020.npy):

    unet_<D>.npy   low three bits = rank class 0..5 (the score limits of the top 0.05, 0.1, 0.3, 1 and 3 % of land and
                   days of 2019 of the U-Net, results/v28/risk_class_limits_2019.json), bit 7 = flagged at the best F2
                   threshold of 2019 (adaptive_budget_2019.json of the U-Net, as for the ConvLSTM)

Pooling takes the maximum class and the OR of the flag. The counts of the score card (flagged land, fire of days D+1 to
D+3 caught) are made on the 1 km grid and written to unet_meta.json. Nothing is chosen on 2020.

    cd $SMOLDER_DATA
    python <repo>/demonstrator/build/unet_layers.py --out <dir> [--factor 2]
"""
import argparse
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from layers import pool  # noqa: E402

TAG = "unet_inputs_paperloss_seed123"
SCORES = os.path.join(os.environ.get("SMOLDER_DATA", "."), "experiments_scores", f"{TAG}_2020.npy")
LIMITS = json.load(open(os.path.join(REPO, "results", "v28", "risk_class_limits_2019.json")))["U-Net"]["limits_logit"]
THR_LOGIT = float(json.load(open(os.path.join(REPO, "results", "experiments", "final", TAG, "adaptive_budget_2019.json")))
                  ["adaptive_best"]["SMOLDER"]["f2"]["threshold"])
G = {}


def _init():
    from smolder.data.io import daily_cube, open_zarr_root
    G["y"] = open_zarr_root(daily_cube(2020))["y_fire_3d"]
    G["scores"] = np.load(SCORES, mmap_mode="r")


def _day(job):
    D, row, factor, out = job
    land = G["land"]
    p = np.clip(np.asarray(G["scores"][row], np.float64), 1e-7, 1 - 1e-7)
    z = np.log(p / (1 - p))
    cls = np.sum([z >= lim for lim in LIMITS], axis=0).astype(np.uint8)
    flag = z >= THR_LOGIT
    m = np.zeros(land.shape, np.uint8)
    m[land] = cls | (flag.astype(np.uint8) << 7)
    tgt = (np.asarray(G["y"][D]) > 0) & land
    stats = dict(day=int(D), flagged=int(flag.sum()), caught=int((((m >> 7) > 0) & tgt).sum()), fire=int(tgt.sum()))
    cl = pool(m & 7, factor)
    fl = pool((m >> 7).astype(np.uint8), factor)
    np.save(os.path.join(out, f"unet_{D:03d}.npy"), cl | (fl << 7))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--days", default="")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from smolder.data.io import daily_cube, open_zarr_root
    land = np.asarray(open_zarr_root(daily_cube(2020))["landmask"][...]) > 0
    days_all = [int(d) for d in np.load(SCORES + ".days.npy")]
    sel = days_all
    if a.days:
        lo, hi = a.days.split(":")
        sel = [d for d in days_all if int(lo) <= d < int(hi)]
    row = {d: i for i, d in enumerate(days_all)}
    G["land"] = land
    print(f"{len(sel)} days, limits {np.round(LIMITS, 3).tolist()}, flag threshold logit {THR_LOGIT:.4f} (p {1 / (1 + np.exp(-THR_LOGIT)):.4f})", flush=True)
    stats = {}
    with get_context("fork").Pool(a.workers, initializer=_init) as pool_:
        for i, s in enumerate(pool_.imap_unordered(_day, [(d, row[d], a.factor, a.out) for d in sel], chunksize=1), 1):
            stats[s["day"]] = s
            if i % 25 == 0 or i == len(sel):
                print(f"  {i}/{len(sel)} days", flush=True)
    json.dump(dict(days=sel, stats=[stats[d] for d in sel], limits_logit=LIMITS, threshold_logit=THR_LOGIT),
              open(os.path.join(a.out, "unet_meta.json"), "w"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
