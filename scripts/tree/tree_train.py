"""One XGBoost model on the features of tree_features.py.

VARIANT  all    every feature (all inputs, time steps, windows)
         fire   only what comes from the fire record (history, distance, fuel age, fire power)
         pixel  all inputs at the pixel, no windows
CONFIG   one entry of CONFIGS. Early stopping and the choice between configurations use the
         EVAL_YEAR pixels of every 5th issue day (2019, as for SMOLDER's own choices).

  DATA_DIR=<features> VARIANT=all CONFIG=A python -m smolder.evaluation.tree_train
"""
import json
import os
import time

import numpy as np
import xgboost as xgb

DATA = os.environ.get("DATA_DIR", "")
VARIANT = os.environ.get("VARIANT", "all")
CONFIG = os.environ.get("CONFIG", "A")
THREADS = int(os.environ.get("THREADS", 72))
ROUNDS = int(os.environ.get("ROUNDS", 3000))
BASE = dict(objective="binary:logistic", eval_metric="aucpr", tree_method="hist", max_bin=256, subsample=0.7,
            colsample_bytree=0.5, reg_lambda=5.0, seed=0, nthread=THREADS)
# weights: prior = inverse of the sampling share (the national base rate), tempered = its square root,
# flat = none. Fire pixels have weight 1 in all three.
CONFIGS = {"A": dict(max_depth=8, eta=0.05, min_child_weight=5, weights="prior"),
           "B": dict(max_depth=6, eta=0.05, min_child_weight=5, weights="prior"),
           "C": dict(max_depth=10, eta=0.03, min_child_weight=20, weights="prior"),
           "D": dict(max_depth=8, eta=0.05, min_child_weight=20, weights="tempered"),
           "E": dict(max_depth=6, eta=0.05, min_child_weight=20, weights="tempered"),
           "F": dict(max_depth=8, eta=0.05, min_child_weight=20, weights="flat")}
FIRE_INPUTS = ("fire_d0_2", "fire_d1_3", "fire_d2_4", "fire_dist", "fuel_age", "frp_sum", "frp_ndet", "frp_night",
               "landmask")


def columns(names, variant):
    if variant == "all":
        return list(range(len(names)))
    if variant == "fire":
        return [i for i, n in enumerate(names) if n.split("|")[1] in FIRE_INPUTS]
    if variant == "pixel":
        return [i for i, n in enumerate(names) if n.startswith("pix|")]
    raise ValueError(variant)


def load(split, cols, rows=None):
    """Selected rows and columns of <split>_X.npy as float32, read in blocks."""
    X = np.load(os.path.join(DATA, f"{split}_X.npy"), mmap_mode="r")
    rows = np.arange(X.shape[0]) if rows is None else rows
    out = np.empty((rows.size, len(cols)), np.float32)
    for a in range(0, rows.size, 200_000):
        out[a:a + 200_000] = np.asarray(X[rows[a:a + 200_000]])[:, cols]
    return out


def main():
    t0 = time.time()
    names = json.load(open(os.path.join(DATA, "feature_names.json")))
    cols = columns(names, VARIANT)
    cfg = dict(CONFIGS[CONFIG])
    mode = cfg.pop("weights")
    tr = np.load(os.path.join(DATA, "train_meta.npz"))
    ev = np.load(os.path.join(DATA, "eval_meta.npz"))
    y, w = tr["y"], tr["weight"].astype(np.float64)
    w = w / w[y > 0].mean()                                     # fire pixels weigh 1
    w = {"prior": w, "tempered": np.sqrt(w), "flat": np.ones_like(w)}[mode]
    types = ["c" if n.endswith("|class") else "q" for n in (names[i] for i in cols)]
    fnames = [f"f{i}" for i in cols]
    Xtr = load("train", cols)
    dtr = xgb.QuantileDMatrix(Xtr, label=y, weight=w, feature_names=fnames, feature_types=types,
                              enable_categorical=True, nthread=THREADS)
    del Xtr
    days = np.unique(ev["day"])
    rows = np.flatnonzero(np.isin(ev["day"], days[::5]))
    Xv = load("eval", cols, rows)
    dv = xgb.QuantileDMatrix(Xv, label=ev["y"][rows], weight=ev["weight"][rows], ref=dtr, feature_names=fnames,
                             feature_types=types, enable_categorical=True, nthread=THREADS)
    del Xv
    print(f"[tree] {VARIANT}/{CONFIG}: {dtr.num_row():,} training and {dv.num_row():,} validation pixels, "
          f"{len(cols)} features, weights {mode} ({time.time() - t0:.0f} s)", flush=True)
    hist = {}
    booster = xgb.train({**BASE, **cfg}, dtr, num_boost_round=ROUNDS, evals=[(dv, "val")], evals_result=hist,
                        early_stopping_rounds=150, verbose_eval=100)
    os.makedirs(os.path.join(DATA, "models"), exist_ok=True)
    stem = os.path.join(DATA, "models", f"{VARIANT}_{CONFIG}")
    booster.save_model(stem + ".ubj")
    json.dump(dict(variant=VARIANT, config=CONFIG, params={**BASE, **cfg}, weights=mode, n_features=len(cols),
                   columns=cols, best_iteration=int(booster.best_iteration), val_aucpr=float(booster.best_score),
                   val_days="every 5th issue day of the evaluation year", n_train=int(dtr.num_row()),
                   minutes=(time.time() - t0) / 60), open(stem + ".json", "w"), indent=1)
    print(f"[tree] {VARIANT}/{CONFIG}: best val aucpr {booster.best_score:.4f} at {booster.best_iteration} "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
