"""Risk classes for the two Fig. 7 events of 2020: persistence, SMOLDER and the tuned XGBoost model.

A pixel's class says in which share of all land and days a model ranks it. The score limits of the
shares and the observed fire frequency of each class come from the 2019 evaluation sample; nothing is
chosen on 2020. For 2020 only the two events are drawn (author's go-ahead, 11 Dec 2026).

Writes event_risk_2020.npz and risk_classes_2019.json (the files next to this script).

This script is kept for transparency. It reads the stored national score arrays, the evaluation sample
and the tuned XGBoost model of the cluster run (paths below), which are not part of the repository.
"""
import json
import os

F = "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet"
OUT = F + "/figures/cowork_handoff/results/v28"
os.environ["OUT_DIR"] = OUT

import numpy as np
import xgboost as xgb

from smolder.data.io import daily_cube, open_zarr_root
from smolder.evaluation import tree_features as tf
from smolder.evaluation.evaluate_persistence import persistence_score

LEVELS = (0.0005, 0.001, 0.003, 0.01, 0.03)          # share of land and days, highest class first
MODELS = ("persistence", "SMOLDER", "XGBoost")
WIN = 192
EVENTS = ("well0", "poorly2")                        # the keys of Fig. 7 in event_maps_2020_final.npz


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def classes(score, limits, name):
    """5 = highest share ... 1 = lowest drawn share, 0 = below. Persistence fills whole distance rings."""
    slack = 1e-4 if name == "persistence" else 0.0
    return np.sum([score >= t - slack for t in limits], axis=0).astype(np.int8)


def main():
    os.makedirs(OUT, exist_ok=True)
    meta = np.load(F + "/xgb_optuna/eval_meta.npz")
    y, w = meta["y"] > 0, meta["weight"].astype(np.float64)
    sample = {"persistence": meta["persistence"].astype(np.float64), "SMOLDER": logit(meta["smolder"]),
              "XGBoost": np.load(F + "/xgb_optuna/eval_scores.npz")["XGBoost_all_inputs"].astype(np.float64)}
    stats = dict(year=2019, levels_percent=[100 * q for q in LEVELS], average_fire_percent=
                 float(100 * (w * y).sum() / w.sum()), models={})
    limits = {}
    for n, s in sample.items():
        order = np.argsort(-s, kind="stable")
        area = np.cumsum(w[order]) / w.sum()
        limits[n] = [float(s[order][np.searchsorted(area, q)]) for q in LEVELS]
        k = classes(s, limits[n], n)
        rows = []
        for c in (5, 4, 3, 2, 1, 0):
            m = k == c
            rows.append(dict(cls=c, land_percent=float(100 * w[m].sum() / w.sum()),
                             burned_percent=float(100 * (w * y)[m].sum() / w[m].sum()),
                             share_of_all_fire_percent=float(100 * (w * y)[m].sum() / (w * y).sum())))
        stats["models"][n] = rows
        print(f"[risk] {n}", flush=True)
        for r in rows:
            print(f"[risk]   class {r['cls']}: {r['land_percent']:.3f} % of land, {r['burned_percent']:.2f} % burned, "
                  f"{r['share_of_all_fire_percent']:.1f} % of all fire", flush=True)
    json.dump(stats, open(OUT + "/risk_classes_2019.json", "w"), indent=1)

    ev = np.load("/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet-australia/figures/data/event_maps_2020_final.npz")
    meta20 = np.load(F + "/xgb_optuna/year2020/eval_meta.npz")
    stored20 = np.load(F + "/xgb_optuna/year2020/eval_scores.npz")["XGBoost_all_inputs"]
    sc_path = F + "/experiments_scores/causal_b_50ep_seed123_2020.npy"
    sc = np.load(sc_path, mmap_mode="r")
    days = [int(d) for d in np.load(sc_path + ".days.npy")]
    cube = open_zarr_root(daily_cube(2020))
    land = np.asarray(cube["landmask"][...]) > 0
    yarr = cube["y_fire_3d"]
    H, W = land.shape
    land_index = np.full(land.size, -1, np.int64)
    land_index[np.flatnonzero(land)] = np.arange(int(land.sum()))
    info = json.load(open(F + "/xgb_optuna/models/all_OPTUNA.json"))
    booster = xgb.Booster()
    booster.load_model(F + "/xgb_optuna/models/all_OPTUNA.ubj")
    booster.set_param({"nthread": 36})
    names = json.load(open(F + "/xgb_baseline/feature_names.json"))
    cols = info["columns"]
    types = ["c" if names[i].endswith("|class") else "q" for i in cols]
    ds = tf.make_dataset(2020)

    out = {}
    for key in EVENTS:
        D, r0, c0 = (int(v) for v in ev[key + "_meta"][:3])
        win = np.zeros_like(land)
        win[r0:r0 + WIN, c0:c0 + WIN] = True
        idx = np.flatnonzero(win & land)
        tasks, n_px = tf.tile_tasks([(2020, D, idx)], H, W)
        X = np.empty((n_px, len(names)), np.float32)
        for _, day, y0, x0, rows, c, out_rows in tasks:
            feats, got = tf.tile_features(ds, day, y0, x0, rows, c)
            assert got == names
            X[out_rows] = feats.astype(np.float16)
        dm = xgb.DMatrix(X[:, cols], feature_names=[f"f{i}" for i in cols], feature_types=types,
                         enable_categorical=True)
        trees = booster.predict(dm, iteration_range=(0, info["best_iteration"] + 1), output_margin=True)
        recent = (np.asarray(yarr[D - 3]) > 0) & land
        fire = (np.asarray(yarr[D]) > 0) & land
        sl = (slice(r0, r0 + WIN), slice(c0, c0 + WIN))
        assert np.array_equal(fire[sl], ev[key + "_y"]) and np.array_equal(recent[sl], ev[key + "_recent"])
        _, dist = persistence_score(recent, np.random.default_rng([0, D]))
        score = {"persistence": -dist.ravel()[idx],
                 "SMOLDER": logit(np.asarray(sc[days.index(D)], np.float32))[land_index[idx]],
                 "XGBoost": trees.astype(np.float64)}
        # same scores as the stored 2020 evaluation sample at its pixels
        at = np.flatnonzero(meta20["day"] == D)
        at = at[np.isin(meta20["pixel"][at], idx)]
        pos = np.searchsorted(idx, meta20["pixel"][at])
        d_s = float(np.max(np.abs(score["SMOLDER"][pos] - logit(meta20["smolder"][at]))))
        d_x = float(np.max(np.abs(score["XGBoost"][pos] - stored20[at])))
        print(f"[risk] {ev[key + '_date']}: {at.size} sample pixels, largest differences SMOLDER {d_s:.5f}, "
              f"trees {d_x:.5f}", flush=True)
        assert d_s < 1e-3 and d_x < 1e-2
        out.update({key + "_date": ev[key + "_date"], key + "_land": land[sl], key + "_recent": recent[sl],
                    key + "_y": fire[sl]})
        for m in MODELS:
            full = np.zeros(land.size, np.int8)
            full[idx] = classes(score[m], limits[m], m)
            out[f"{key}_{m}"] = full.reshape(land.shape)[sl]
            k = out[f"{key}_{m}"][fire[sl]]
            print(f"[risk]   {m}: fire in the top 0.1 % {100 * (k >= 4).mean():.1f} %, in the top 3 % "
                  f"{100 * (k >= 1).mean():.1f} %", flush=True)
    np.savez_compressed(OUT + "/event_risk_2020.npz", **out)
    print("[risk] done", flush=True)


if __name__ == "__main__":
    main()
