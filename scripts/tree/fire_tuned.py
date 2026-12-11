"""Fire-input-only trees with the tuned setting of the all-input trees (xgb_optuna), 2019 only,
so that what weather, fuel and vegetation add is compared at one setting. Chosen on nothing new."""
import json

import numpy as np
import xgboost as xgb

from smolder.evaluation.tree_train import columns, load

F = "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet"
info = json.load(open(F + "/xgb_optuna/models/all_OPTUNA.json"))
names = json.load(open(F + "/xgb_baseline/feature_names.json"))
cols = columns(names, "fire")
types = ["c" if names[i].endswith("|class") else "q" for i in cols]
fn = [f"f{i}" for i in cols]
tr, ev = np.load(F + "/xgb_baseline/train_meta.npz"), np.load(F + "/xgb_baseline/eval_meta.npz")
y, w, day = ev["y"] > 0, ev["weight"].astype(np.float64), ev["day"]
days = np.unique(day)
sel = np.isin(day, days[::5])
wt = tr["weight"].astype(np.float64)
wt = (wt / wt[tr["y"] > 0].mean()) ** 0.75

dtr = xgb.QuantileDMatrix(load("train", cols), label=tr["y"], weight=wt, feature_names=fn, feature_types=types,
                          enable_categorical=True, nthread=72)
Xe = load("eval", cols)
dv = xgb.QuantileDMatrix(Xe[sel], label=ev["y"][sel], weight=ev["weight"][sel], ref=dtr, feature_names=fn,
                         feature_types=types, enable_categorical=True, nthread=72)
params = info["params"]
booster = xgb.train(params, dtr, 3000, evals=[(dv, "val")], verbose_eval=200,
                    early_stopping_rounds=max(150, int(round(7.5 / params["eta"]))))
booster.save_model(F + "/gains/fire_tuned/fire_trial18.ubj")
pred = lambda b, X, it, c: b.predict(xgb.DMatrix(X, feature_names=[f"f{i}" for i in c], enable_categorical=True,
                                                 feature_types=["c" if names[i].endswith("|class") else "q" for i in c]),
                                     iteration_range=(0, it + 1), output_margin=True).astype(np.float64)
fire = pred(booster, Xe, booster.best_iteration, cols)
del Xe, dtr, dv
full = xgb.Booster()
full.load_model(F + "/xgb_optuna/models/all_OPTUNA.ubj")
all_ = np.empty(y.size)
for a in range(0, y.size, 500_000):
    r = np.arange(a, min(a + 500_000, y.size))
    all_[r] = pred(full, load("eval", info["columns"], r), info["best_iteration"], info["columns"])
p = np.clip(ev["smolder"].astype(np.float64), 1e-7, 1 - 1e-7)
scores = {"trees, fire inputs": fire, "trees, all inputs": all_, "SMOLDER": np.log(p / (1 - p))}


def ranked(s, m):
    idx = np.flatnonzero(m)
    o = idx[np.argsort(-s[idx], kind="stable")]
    return o, np.r_[np.nonzero(np.diff(s[o]))[0], o.size - 1]


def ap(r, weight):
    o, last = r
    wi, yi = weight[o], y[o]
    tp, fp = np.cumsum(wi * yi)[last], np.cumsum(wi * ~yi)[last]
    keep = tp + fp > 0
    tp, fp = tp[keep], fp[keep]
    return float(np.sum(np.diff(np.r_[0.0, tp / tp[-1]]) * tp / (tp + fp)))


every = np.ones(y.size, bool)
r = {n: ranked(s, every) for n, s in scores.items()}
res = dict(year=2019, setting=info["params"], rounds_fire=int(booster.best_iteration),
           auc_pr={n: ap(x, w) for n, x in r.items()},
           auc_pr_held_out_days={n: ap(ranked(s, ~sel), w) for n, s in scores.items()})
rng = np.random.default_rng(0)
di = np.searchsorted(days, day)
boots = {n: [] for n in scores}
for _ in range(1000):
    wb = w * np.bincount(rng.integers(0, days.size, days.size), minlength=days.size)[di]
    for n in scores:
        boots[n].append(ap(r[n], wb))
for a, b in (("trees, all inputs", "trees, fire inputs"), ("SMOLDER", "trees, fire inputs")):
    d = np.array(boots[a]) - np.array(boots[b])
    res[f"{a} minus {b}"] = dict(auc_pr=res["auc_pr"][a] - res["auc_pr"][b],
                                 ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
json.dump(res, open(F + "/gains/fire_tuned/fire_tuned_2019.json", "w"), indent=1)
print("[fire]", json.dumps({k: v for k, v in res.items() if k != "setting"}), flush=True)
