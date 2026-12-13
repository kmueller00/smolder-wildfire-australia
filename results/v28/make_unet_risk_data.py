"""Adds the U-Net to the risk classes of the two Fig. 7 events of 2020.

The score limits of the classes are those of the U-Net on the weighted 2019 evaluation sample (the top 0.05, 0.1, 0.3, 1
and 3 % of land and days, fixed on 2019); the classes of the two event windows come from the stored national 2020 scores
of the U-Net. Nothing is chosen on 2020. Adds the key "U-Net" to risk_classes_2019.json and the keys <event>_U-Net to
event_risk_2020.npz (both next to this script); everything else in the two files stays as it is.

Reads the stored evaluation samples, the national scores of the U-Net and event_maps_2020_final.npz of the cluster run.
"""
import json
import os

import numpy as np

import unet_sample

D = os.environ.get("XGB_OPTUNA", "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/xgb_optuna")
HERE = os.path.dirname(os.path.abspath(__file__))
EV = os.path.join(HERE, "..", "..", "figures", "data", "event_maps_2020_final.npz")
LEVELS = (0.0005, 0.001, 0.003, 0.01, 0.03)
WIN = 192
EVENTS = ("well0", "poorly2")


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def classes(score, limits):
    return np.sum([score >= t for t in limits], axis=0).astype(np.int8)


def main():
    m = np.load(os.path.join(D, "eval_meta.npz"))
    y, w = m["y"] > 0, m["weight"].astype(np.float64)
    s = logit(unet_sample.sample_scores(2019, m["day"].astype(np.int64), m["pixel"].astype(np.int64)))
    order = np.argsort(-s, kind="stable")
    area = np.cumsum(w[order]) / w.sum()
    limits = [float(s[order][np.searchsorted(area, q)]) for q in LEVELS]
    k = classes(s, limits)
    rows = []
    for c in (5, 4, 3, 2, 1, 0):
        sel = k == c
        rows.append(dict(cls=c, land_percent=float(100 * w[sel].sum() / w.sum()),
                         burned_percent=float(100 * (w * y)[sel].sum() / w[sel].sum()),
                         share_of_all_fire_percent=float(100 * (w * y)[sel].sum() / (w * y).sum())))
        print(f"[risk] U-Net class {c}: {rows[-1]['land_percent']:.3f} % of land, {rows[-1]['burned_percent']:.2f} % burned, "
              f"{rows[-1]['share_of_all_fire_percent']:.1f} % of all fire", flush=True)
    stats = json.load(open(os.path.join(HERE, "risk_classes_2019.json")))
    stats["models"]["U-Net"] = rows
    json.dump(stats, open(os.path.join(HERE, "risk_classes_2019.json"), "w"), indent=1)

    ev = np.load(EV)
    risk = dict(np.load(os.path.join(HERE, "event_risk_2020.npz")))
    from smolder.data.io import daily_cube, open_zarr_root
    cube = open_zarr_root(daily_cube(2020))
    land = np.asarray(cube["landmask"][...]) > 0
    land_index = np.full(land.size, -1, np.int64)
    land_index[np.flatnonzero(land)] = np.arange(int(land.sum()))
    path = unet_sample.PATH.format(year=2020)
    sc = np.load(path, mmap_mode="r")
    days = [int(d) for d in np.load(path + ".days.npy")]
    for key in EVENTS:
        D_, r0, c0 = (int(v) for v in ev[key + "_meta"][:3])
        win = np.zeros_like(land)
        win[r0:r0 + WIN, c0:c0 + WIN] = True
        idx = np.flatnonzero(win & land)
        score = logit(np.asarray(sc[days.index(D_)], np.float32))[land_index[idx]]
        full = np.zeros(land.size, np.int8)
        full[idx] = classes(score, limits)
        sl = (slice(r0, r0 + WIN), slice(c0, c0 + WIN))
        risk[f"{key}_U-Net"] = full.reshape(land.shape)[sl]
        fire = risk[key + "_y"]
        kk = risk[f"{key}_U-Net"][fire]
        print(f"[risk] {key} U-Net: fire in the top 0.1 % {100 * (kk >= 4).mean():.1f} %, in the top 3 % {100 * (kk >= 1).mean():.1f} %", flush=True)
    np.savez_compressed(os.path.join(HERE, "event_risk_2020.npz"), **risk)
    out_limits = json.load(open(os.path.join(HERE, "risk_class_limits_2019.json"))) if os.path.exists(os.path.join(HERE, "risk_class_limits_2019.json")) else {}
    print("[risk] done", flush=True)


if __name__ == "__main__":
    main()
