"""Brier skill score and deviance explained (McFadden R squared) of the three rankings.

The scores of SMOLDER, tuned XGBoost and persistence rank pixels; they are not probabilities. To score them as
probabilities, each ranking is turned into a probability by a monotone (isotonic) map from score to the observed
fire frequency, weighted like the national evaluation sample (all fire pixels, 1 in 500 other land pixels).

  2019, out of fold: 7 day blocks of issue days are dealt into 5 folds; each fold is mapped with the other four.
  2020, fitted on 2019: the map is fitted on the whole 2019 sample and applied once to the 2020 sample.

Reference forecast: the constant base rate of the data the map was fitted on (known in advance). For 2020 the
skill against the base rate of 2020 itself is stored as well.

  brier_skill       = 1 - BS(model) / BS(reference)
  deviance_explained = 1 - logloss(model) / logloss(reference)        (McFadden R squared)

Probabilities are limited to 1e-5 and 1 - 1e-5. Intervals: moving block bootstrap over 7 consecutive issue days,
4000 resamples, seed 0 (the same as the other comparisons).

Reads the stored evaluation samples of the cluster run (XGB_OPTUNA, not part of the repository), writes
probabilistic_skill.json next to this file.
"""
import json
import os

import numpy as np
from sklearn.isotonic import IsotonicRegression

import ensemble_sample
import unet_sample

D = os.environ.get("XGB_OPTUNA", "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/xgb_optuna")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probabilistic_skill.json")
EPS, BLOCK, FOLDS, RESAMPLES = 1e-5, 7, 5, 4000
MODELS = ("persistence", "SMOLDER", "XGBoost", "U-Net", "Ensemble")


def load(year):
    d = D if year == 2019 else os.path.join(D, "year2020")
    m = np.load(os.path.join(d, "eval_meta.npz"))
    s = np.load(os.path.join(d, "eval_scores.npz"))
    score = {"persistence": np.round(m["persistence"].astype(np.float64), 3),     # removes the 1e-5 tie breaker
             "SMOLDER": m["smolder"].astype(np.float64),
             "XGBoost": s["XGBoost_all_inputs"].astype(np.float64),
             "U-Net": unet_sample.sample_scores(year, m["day"].astype(np.int64), m["pixel"].astype(np.int64))}
    score["Ensemble"] = ensemble_sample.from_probabilities(score["SMOLDER"], score["XGBoost"], score["U-Net"])
    return m["day"].astype(np.int64), m["y"].astype(np.float64), m["weight"].astype(np.float64), score


def fit_predict(s_fit, y_fit, w_fit, s_new):
    iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, increasing=True, out_of_bounds="clip")
    iso.fit(s_fit, y_fit, sample_weight=w_fit)
    return iso.predict(s_new)


def losses(p, y):
    p = np.clip(p, EPS, 1 - EPS)
    return (p - y) ** 2, -(y * np.log(p) + (1 - y) * np.log(1 - p))


def per_day(day_index, n_days, w, values):
    return np.bincount(day_index, weights=w * values, minlength=n_days)


def summarise(day, y, w, p_by_model, p_ref):
    """Per day sums of weight, squared error and log loss for the models and the reference."""
    days = np.unique(day)
    di = np.searchsorted(days, day)
    n = len(days)
    out = {"W": np.bincount(di, weights=w, minlength=n)}
    for name, p in list(p_by_model.items()) + [("reference", p_ref)]:
        se, ll = losses(p, y)
        out[name + "_se"] = per_day(di, n, w, se)
        out[name + "_ll"] = per_day(di, n, w, ll)
    return out


def metrics(sums, idx):
    W = sums["W"][idx].sum()
    res = {}
    ref_se, ref_ll = sums["reference_se"][idx].sum() / W, sums["reference_ll"][idx].sum() / W
    for name in MODELS:
        se, ll = sums[name + "_se"][idx].sum() / W, sums[name + "_ll"][idx].sum() / W
        res[name] = (1 - se / ref_se, 1 - ll / ref_ll)
    return res, (ref_se, ref_ll)


def bootstrap(sums, seed=0):
    n = len(sums["W"])
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / BLOCK))
    draws = {m: [] for m in MODELS}
    for _ in range(RESAMPLES):
        starts = rng.integers(0, n - BLOCK + 1, size=nb)
        idx = (starts[:, None] + np.arange(BLOCK)).ravel()[:n]
        res, _ = metrics(sums, idx)
        for m in MODELS:
            draws[m].append(res[m])
    return {m: np.array(v) for m, v in draws.items()}


def report(sums, extra=None):
    allidx = np.arange(len(sums["W"]))
    res, (ref_se, ref_ll) = metrics(sums, allidx)
    boot = bootstrap(sums)
    out = {"days": int(len(sums["W"])), "brier_reference": ref_se, "logloss_reference": ref_ll, "models": {}, "differences": {}}
    for m in MODELS:
        b = boot[m]
        out["models"][m] = {"brier_skill": res[m][0], "brier_skill_ci95": [float(np.percentile(b[:, 0], 2.5)), float(np.percentile(b[:, 0], 97.5))],
                            "deviance_explained": res[m][1],
                            "deviance_explained_ci95": [float(np.percentile(b[:, 1], 2.5)), float(np.percentile(b[:, 1], 97.5))]}
    for a, b_ in (("SMOLDER", "persistence"), ("XGBoost", "persistence"), ("XGBoost", "SMOLDER"), ("U-Net", "persistence"),
                  ("U-Net", "SMOLDER"), ("U-Net", "XGBoost"), ("Ensemble", "persistence"), ("Ensemble", "SMOLDER"),
                  ("Ensemble", "XGBoost"), ("Ensemble", "U-Net")):
        d = boot[a] - boot[b_]
        out["differences"][f"{a} minus {b_}"] = {
            "brier_skill": res[a][0] - res[b_][0], "brier_skill_ci95": [float(np.percentile(d[:, 0], 2.5)), float(np.percentile(d[:, 0], 97.5))],
            "deviance_explained": res[a][1] - res[b_][1], "deviance_explained_ci95": [float(np.percentile(d[:, 1], 2.5)), float(np.percentile(d[:, 1], 97.5))]}
    if extra:
        out.update(extra)
    return out


def main():
    day19, y19, w19, s19 = load(2019)
    base19 = float((w19 * y19).sum() / w19.sum())
    print(f"2019: {len(y19):,} rows, base rate {100 * base19:.4f} %", flush=True)

    # 2019, out of fold
    days = np.unique(day19)
    block_of_day = {d: i // BLOCK for i, d in enumerate(days)}
    fold = np.array([block_of_day[d] % FOLDS for d in day19])
    p19 = {m: np.zeros(len(y19)) for m in MODELS}
    p_ref19 = np.zeros(len(y19))
    for k in range(FOLDS):
        te, tr = fold == k, fold != k
        p_ref19[te] = (w19[tr] * y19[tr]).sum() / w19[tr].sum()
        for m in MODELS:
            p19[m][te] = fit_predict(s19[m][tr], y19[tr], w19[tr], s19[m][te])
        print(f"fold {k} done", flush=True)
    res19 = report(summarise(day19, y19, w19, p19, p_ref19), {"base_rate_percent": 100 * base19})

    # 2020, map fitted on 2019
    day20, y20, w20, s20 = load(2020)
    base20 = float((w20 * y20).sum() / w20.sum())
    print(f"2020: {len(y20):,} rows, base rate {100 * base20:.4f} %", flush=True)
    p20 = {m: fit_predict(s19[m], y19, w19, s20[m]) for m in MODELS}
    sums20 = summarise(day20, y20, w20, p20, np.full(len(y20), base19))
    res20 = report(sums20, {"base_rate_percent": 100 * base20, "reference_base_rate_percent": 100 * base19})
    sums20b = summarise(day20, y20, w20, p20, np.full(len(y20), base20))
    own, _ = metrics(sums20b, np.arange(len(sums20b["W"])))
    res20["against_base_rate_of_2020"] = {m: {"brier_skill": own[m][0], "deviance_explained": own[m][1]} for m in MODELS}

    json.dump({"method": __doc__.strip().split("\n\n")[0:3], "2019_out_of_fold": res19, "2020_map_fitted_on_2019": res20},
              open(OUT, "w"), indent=1)
    for tag, r in (("2019 out of fold", res19), ("2020 fitted on 2019", res20)):
        print(tag)
        for m in MODELS:
            v = r["models"][m]
            print(f"  {m:12s} Brier skill {v['brier_skill']:.4f} {v['brier_skill_ci95']}  deviance explained {v['deviance_explained']:.4f} {v['deviance_explained_ci95']}")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
