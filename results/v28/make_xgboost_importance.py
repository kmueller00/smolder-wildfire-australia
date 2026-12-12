"""Permutation importance of the tuned XGBoost model on the weighted evaluation sample of 2020.

Same measures as the ConvLSTM importance (results/experiments/.../explain_2020_adaptive_f2.json):
  retention  share of the pixels flagged at the threshold of 2019 that are still flagged after an input is shuffled
  ap_drop    relative fall of AUC-PR after the shuffle
  folds      5 blocks of time (consecutive days) and 5 west-east bands of the grid; the whiskers of the figure are the
             standard deviation of retention over the folds

How an input is shuffled. The ConvLSTM importance shuffles an input across the land pixels of a 384 x 384 patch of one
day, so that every pixel keeps a realistic time series but loses its location. Here every sampled pixel takes the whole
group of features of another pixel of the same day and the same 384 x 384 tile. The sample holds all fire pixels but only
1 in 500 other land pixels, so the partner is drawn with probability proportional to the sample weight, which gives the
distribution of all land pixels of the tile. A group is a set of inputs that belong together (for the tree features:
the value of the pixel, window means around it and the direction windows). The day of year has no counterpart in the
ConvLSTM and is constant within a day, so it is shuffled across days instead.

The threshold is the best F2 of 2019 (pooled, make_model_curves.py). The model is the Optuna trial 18 of the paper.
Reads the stored 2020 evaluation sample of the cluster run (XGB_OPTUNA, not part of the repository); writes
xgboost_importance_2020.json next to this file.
"""
import json
import os
import time

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score

D = os.environ.get("XGB_OPTUNA", "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/xgb_optuna")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "xgboost_importance_2020.json")
H, W, TILE, CHUNK, SEED = 3474, 4110, 384, 400_000, 0
N_TREES = 664                                                          # best iteration 663 of the Optuna trial 18
GROUPS = {
    "leaf area index (500 m)": ["lai"], "NDVI (fast branch)": ["ndvi"], "soil moisture": ["soil_moisture"],
    "precipitation": ["precip"], "vapour pressure deficit": ["vpd"], "maximum air temperature": ["tmax"],
    "wind speed": ["wind"], "fire history": ["fire_d0_2", "fire_d1_3", "fire_d2_4", "fire_dist"],
    "biomass": ["biomass"], "land cover": ["landcover"], "climate zone": ["climate_zone"],
    "fire radiative power": ["frp_sum", "frp_ndet", "frp_night"], "wind direction (u, v)": ["wind_u", "wind_v"],
    "fuel age": ["fuel_age"], "downwind alignment": ["wind_align"], "elevation": ["elevation"], "slope": ["slope"],
    "aspect": ["aspect_sin", "aspect_cos"],
    "slow inputs together": ["lai", "soil_moisture", "precip"],
}
DOY = ["doy_sin", "doy_cos"]


def columns(names, variables):
    return [i for i, n in enumerate(names) if n.split("|")[1] in variables]


def partners(group, w, rng):
    """For every row a partner row of the same group, drawn with probability proportional to the weight."""
    order = np.argsort(group, kind="stable")
    g = group[order]
    cw = np.cumsum(w[order])
    first = np.r_[0, np.nonzero(np.diff(g))[0] + 1]
    last = np.r_[first[1:], len(g)] - 1
    base = np.r_[0.0, cw][first]
    total = cw[last] - base
    gi = np.searchsorted(g[first], group)                                # row -> index of its group
    u = base[gi] + rng.random(len(group)) * total[gi]
    pos = np.clip(np.searchsorted(cw, u, side="right"), first[gi], last[gi])
    return order[pos]


def predict(model, X, cols=None, src=None, extra=None):
    """Margins for all rows; the columns `cols` come from the rows `src` (a shuffle), `extra` replaces single columns."""
    out = np.empty(len(X), np.float32)
    for a in range(0, len(X), CHUNK):
        b = min(a + CHUNK, len(X))
        x = np.asarray(X[a:b], np.float32)
        if cols is not None:
            x[:, cols] = np.asarray(X[src[a:b]][:, cols], np.float32)
        if extra is not None:
            for c, v in extra.items():
                x[:, c] = v[a:b]
        out[a:b] = model.inplace_predict(x, iteration_range=(0, N_TREES), predict_type="margin")
    return out


AP0 = {}


def measures(y, w, base_score, new_score, thr, sel, key):
    flag = base_score[sel] >= thr
    keep = (new_score[sel] >= thr) & flag
    ws = w[sel]
    if key not in AP0:
        AP0[key] = float(average_precision_score(y[sel], base_score[sel], sample_weight=ws))
    ap1 = average_precision_score(y[sel], new_score[sel], sample_weight=ws)
    return float(ws[keep].sum() / ws[flag].sum()), float((AP0[key] - ap1) / AP0[key]), AP0[key]


def main():
    t0 = time.time()
    d = os.path.join(D, "year2020")
    names = json.load(open(os.path.join(d, "feature_names.json")))
    m = np.load(os.path.join(d, "eval_meta.npz"))
    X = np.load(os.path.join(d, "eval_X.npy"), mmap_mode="r")
    X = np.asarray(X)                                                    # float16 in memory
    day, pix = m["day"].astype(np.int64), m["pixel"].astype(np.int64)
    y, w = m["y"].astype(np.float64), m["weight"].astype(np.float64)
    print(f"rows {len(y)}, features {X.shape[1]} ({X.dtype}), pixel {pix.min()}..{pix.max()}, grid {H * W}", flush=True)
    assert X.shape[1] == len(names) and pix.max() < H * W
    model = xgb.Booster()
    model.load_model(os.path.join(D, "models", "all_OPTUNA.ubj"))
    model.set_param({"nthread": os.cpu_count()})
    thr = json.load(open(os.path.join(HERE, "model_curves_2020.json")))["models"]["XGBoost"]["threshold_2019_best_f2"]
    stored = np.load(os.path.join(d, "eval_scores.npz"))["XGBoost_all_inputs"].astype(np.float32)
    base = predict(model, X)
    print(f"check: largest difference to the stored scores {np.abs(base - stored).max():.2e}, threshold {thr:.4f}, "
          f"flagged share {float(w[base >= thr].sum() / w.sum()):.5f}", flush=True)
    assert np.abs(base - stored).max() < 2e-2

    yy, xx = divmod(pix, W)
    tile = (yy // TILE) * (W // TILE + 1) + xx // TILE
    gid = day * 1000 + tile
    rng = np.random.default_rng(SEED)
    src = partners(gid, w, rng)
    days = np.unique(day)
    edges = [a[0] for a in np.array_split(days, 5)][1:]
    time_fold = np.searchsorted(np.array(edges), day, side="right")
    order = np.argsort(xx, kind="stable")
    cw = np.cumsum(w[order]) / w.sum()
    space_fold = np.empty(len(y), np.int64)
    space_fold[order] = np.minimum((cw * 5).astype(np.int64), 4)
    folds = {"time": time_fold, "space": space_fold}
    print("fold sizes (time)", np.bincount(time_fold), "(space)", np.bincount(space_fold), flush=True)

    allrows = np.ones(len(y), bool)
    res = {"n_rows": int(len(y)), "threshold_margin": thr, "base_auc_pr": None, "tile_px": TILE, "groups": {},
           "folds": {k: {"base_auc_pr": [], "groups": {}} for k in folds}, "uncovered_features": []}
    covered = set()
    for gname, vars_ in list(GROUPS.items()) + [("day of year", None)]:
        if vars_ is None:
            sin_c, cos_c = (columns(names, [v])[0] for v in DOY)
            first_row = np.unique(day, return_index=True)[1]
            shuffled = rng.permutation(len(days))
            di = np.searchsorted(days, day)
            new = {c: np.asarray(X[first_row, c], np.float32)[shuffled][di] for c in (sin_c, cos_c)}
            score = predict(model, X, extra=new)
            n_cols = 2
        else:
            cols = columns(names, vars_)
            covered.update(cols)
            score = predict(model, X, cols=cols, src=src)
            n_cols = len(cols)
        ret, drop, ap0 = measures(y, w, base, score, thr, allrows, "all")
        res["base_auc_pr"] = ap0
        res["groups"][gname] = {"retention": ret, "ap_drop": drop, "n_features": n_cols}
        for fk, fold in folds.items():
            r, a, b = [], [], []
            for k in range(5):
                rk, dk, apk = measures(y, w, base, score, thr, fold == k, (fk, k))
                r.append(rk), a.append(dk), b.append(apk)
            res["folds"][fk]["groups"][gname] = {"retention": r, "ap_drop": a}
            res["folds"][fk]["base_auc_pr"] = b
        print(f"[{(time.time() - t0) / 60:5.1f} min] {gname:28s} retention {ret:.3f}  AUC-PR fall {100 * drop:6.2f} %  "
              f"({n_cols} features)", flush=True)
    res["uncovered_features"] = [n for i, n in enumerate(names) if i not in covered and n.split("|")[1] not in DOY]
    json.dump(res, open(OUT, "w"), indent=1)
    print("uncovered:", sorted({n.split('|')[1] for n in res["uncovered_features"]}), "\nwrote", OUT, flush=True)


if __name__ == "__main__":
    main()
