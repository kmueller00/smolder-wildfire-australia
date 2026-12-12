"""Daily layers of the model use case demonstrator: ConvLSTM, persistence and the fire that was observed.

For every scored issue day D of 2020 (days 13 to 362) this writes, on the 1 km grid and pooled to coarser
cells, one uint8 array per layer and day:

    convlstm_<D>.npy    low three bits = rank class 0..5 of the stored ConvLSTM probability (limits of 2019),
                        bit 7 = flagged at the 2019 best F2 threshold (logit 0.323, probability 0.5801, as in the README)
    persistence_<D>.npy low three bits = class from the distance to fire seen on days D-2 to D,
                        bit 7 = flagged within sqrt(2) pixels (2019 best F2)
    fire_<D>.npy        bit 0 = fire on days D-2 to D (what persistence sees),
                        bit 1 = fire on days D+1 to D+3 (what the models are asked about)

Pooling to cells of FACTOR x FACTOR pixels takes the maximum class, the OR of the flag and the OR of the fire bits,
so that small fires and the top class stay visible.  The numbers of the score card (flagged area, fire caught) are
counted on the 1 km grid and written to stats_<model>.json together with the dates.

    cd $SMOLDER_DATA
    python <repo>/demonstrator/build/layers.py --out <dir> --factors 2 [--days 100:110]
"""
import argparse
import json
import os
import sys
from multiprocessing import get_context

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

SCORES = os.path.join(os.environ.get("SMOLDER_DATA", "."), "experiments_scores", "causal_b_50ep_seed123_2020.npy")
ADAPTIVE_2019 = os.path.join(REPO, "results", "experiments", "final", "causal_b_50ep_seed123", "adaptive_budget_2019.json")
CONVLSTM_LIMITS = np.array([1.0052104, 0.3994284, -0.3149801, -0.6547145, -0.7932806])      # logits, 2019 land days
PERSIST_LIMITS = np.array([0.0, 1.0, np.sqrt(5.0), np.sqrt(32.0), np.sqrt(136.0)])           # pixels
G = {}


def pool(a, f, how="max"):
    H, W = a.shape
    hb, wb = -(-H // f), -(-W // f)
    pad = np.zeros((hb * f, wb * f), a.dtype)
    pad[:H, :W] = a
    b = pad.reshape(hb, f, wb, f)
    return b.max(axis=(1, 3)) if how == "max" else b.any(axis=(1, 3))


def _init():
    from smolder.data.io import daily_cube, open_zarr_root
    G["g"] = open_zarr_root(daily_cube(2020))
    G["y"] = G["g"]["y_fire_3d"]
    G["scores"] = np.load(SCORES, mmap_mode="r")


def _day(job):
    from scipy.ndimage import distance_transform_edt
    D, row, factors, out, thr_prob = job
    land, lidx, H, W = G["land"], G["lidx"], G["H"], G["W"]
    p = np.asarray(G["scores"][row], np.float64)
    p = np.clip(p, 1e-7, 1 - 1e-7)
    logit = np.log(p / (1 - p))
    c_cls = np.sum([logit >= lim for lim in CONVLSTM_LIMITS], axis=0).astype(np.uint8)
    c_flag = p >= thr_prob
    cm = np.zeros((H, W), np.uint8)
    cm[land] = c_cls | (c_flag.astype(np.uint8) << 7)

    rec = (np.asarray(G["y"][D - 3]) > 0) & land
    tgt = (np.asarray(G["y"][D]) > 0) & land
    if rec.any():
        dist = distance_transform_edt(~rec)
        p_cls = np.sum([dist <= lim + 1e-4 for lim in PERSIST_LIMITS], axis=0).astype(np.uint8)
        p_flag = dist <= np.sqrt(2.0) + 1e-4
    else:
        p_cls = np.zeros((H, W), np.uint8)
        p_flag = np.zeros((H, W), bool)
    pm = np.where(land, p_cls | (p_flag.astype(np.uint8) << 7), 0).astype(np.uint8)
    fm = rec.astype(np.uint8) | (tgt.astype(np.uint8) << 1)

    n_fire = int(tgt.sum())
    stats = dict(
        day=int(D),
        fire=n_fire,
        recent=int(rec.sum()),
        convlstm=dict(flagged=int(c_flag.sum()), caught=int((((cm >> 7) > 0) & tgt).sum())),
        persistence=dict(flagged=int(p_flag[land].sum()), caught=int((p_flag & tgt).sum())),
    )
    for f in factors:
        d = os.path.join(out, f"f{f}")
        for name, arr in (("convlstm", cm), ("persistence", pm), ("fire", fm)):
            if f == 1:
                m = arr
            elif name == "fire":
                m = pool(arr, f)
            else:
                cls = pool(arr & 7, f)
                flag = pool((arr >> 7).astype(np.uint8), f)
                m = cls | (flag << 7)
            np.save(os.path.join(d, f"{name}_{D:03d}.npy"), m)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--factors", default="2")
    ap.add_argument("--days", default="")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    factors = [int(v) for v in a.factors.split(",")]
    for f in factors:
        os.makedirs(os.path.join(a.out, f"f{f}"), exist_ok=True)

    from smolder.data.io import daily_cube, open_zarr_root
    g = open_zarr_root(daily_cube(2020))
    land = np.asarray(g["landmask"][...]) > 0
    H, W = land.shape
    times = [str(t)[:10] for t in g.attrs["time"]]
    days_all = np.load(SCORES + ".days.npy")
    sel = [int(d) for d in days_all]
    if a.days:
        if ":" in a.days:
            lo, hi = a.days.split(":")
            keep = set(range(int(lo), int(hi)))
        else:
            keep = {int(v) for v in a.days.split(",")}
        sel = [d for d in sel if d in keep]
    row_of = {int(d): i for i, d in enumerate(days_all)}
    thr_logit = float(json.load(open(ADAPTIVE_2019))["adaptive_best"]["SMOLDER"]["f2"]["threshold"])   # best F2 of 2019, a logit
    thr_prob = float(1.0 / (1.0 + np.exp(-thr_logit)))                                                   # 0.5801, as in the README
    print(f"{len(sel)} days, grid {H}x{W}, land {int(land.sum())}, ConvLSTM flag threshold {thr_prob:.4f}", flush=True)
    G.update(land=land, lidx=None, H=H, W=W)
    jobs = [(d, row_of[d], factors, a.out, thr_prob) for d in sel]
    stats = {}
    with get_context("fork").Pool(a.workers, initializer=_init) as pool_:
        for i, s in enumerate(pool_.imap_unordered(_day, jobs, chunksize=1), 1):
            stats[s["day"]] = s
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} days", flush=True)
    meta = dict(
        days=sel, dates=[times[d] for d in sel], H=int(H), W=int(W), land_pixels=int(land.sum()),
        stats=[stats[d] for d in sel], thr_prob=thr_prob,
    )
    json.dump(meta, open(os.path.join(a.out, "layers_meta.json"), "w"))
    np.save(os.path.join(a.out, "landmask.npy"), land)
    print("done", flush=True)


if __name__ == "__main__":
    main()
