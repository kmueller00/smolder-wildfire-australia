"""Fire-input-only trees retrained at the Optuna Trial 18 hyperparameters (2019 only).

Compares what weather, fuel and vegetation add over fire history at a single
tuned tree configuration (562 all-input features vs 237 fire-record features).
Nothing new is selected or evaluated on 2020 here.
"""
import json
import os

import numpy as np
import xgboost as xgb

from smolder.trees.evaluate import Ranked, logit
from smolder.trees.train_grid import columns, load


def main():
    work_dir = os.environ.get("SMOLDER_WORK_DIR", ".")
    base_dir = os.environ.get("DATA_DIR", os.path.join(work_dir, "xgb_baseline"))
    optuna_dir = os.environ.get("OPTUNA_DIR", os.path.join(work_dir, "xgb_optuna"))
    out_dir = os.environ.get("OUT_DIR", os.path.join(work_dir, "gains", "fire_tuned"))
    threads = int(os.environ.get("THREADS", 72))

    info = json.load(open(os.path.join(optuna_dir, "models", "all_OPTUNA.json")))
    names = json.load(open(os.path.join(base_dir, "feature_names.json")))
    cols = columns(names, "fire")
    types = ["c" if names[i].endswith("|class") else "q" for i in cols]
    fnames = [f"f{i}" for i in cols]

    tr = np.load(os.path.join(base_dir, "train_meta.npz"))
    ev = np.load(os.path.join(base_dir, "eval_meta.npz"))
    y, w, day = ev["y"] > 0, ev["weight"].astype(np.float64), ev["day"]
    days = np.unique(day)
    sel = np.isin(day, days[::5])

    wt = tr["weight"].astype(np.float64)
    wp = float(info.get("weight_power", 0.75))
    wt = (wt / wt[tr["y"] > 0].mean()) ** wp

    os.environ["DATA_DIR"] = base_dir
    dtr = xgb.QuantileDMatrix(
        load("train", cols), label=tr["y"], weight=wt,
        feature_names=fnames, feature_types=types, enable_categorical=True, nthread=threads,
    )
    Xe = load("eval", cols)
    dv = xgb.QuantileDMatrix(
        Xe[sel], label=ev["y"][sel], weight=ev["weight"][sel], ref=dtr,
        feature_names=fnames, feature_types=types, enable_categorical=True, nthread=threads,
    )

    params = dict(info["params"], nthread=threads)
    booster = xgb.train(
        params, dtr, 3000, evals=[(dv, "val")], verbose_eval=200,
        early_stopping_rounds=max(150, int(round(7.5 / params["eta"]))),
    )
    os.makedirs(out_dir, exist_ok=True)
    booster.save_model(os.path.join(out_dir, "fire_trial18.ubj"))

    def _predict_margins(model, mat, best_it, col_ids):
        col_types = ["c" if names[i].endswith("|class") else "q" for i in col_ids]
        dm = xgb.DMatrix(
            mat, feature_names=[f"f{i}" for i in col_ids],
            feature_types=col_types, enable_categorical=True,
        )
        return model.predict(dm, iteration_range=(0, best_it + 1), output_margin=True).astype(np.float64)

    fire_scores = _predict_margins(booster, Xe, booster.best_iteration, cols)
    del Xe, dtr, dv

    full = xgb.Booster()
    full.load_model(os.path.join(optuna_dir, "models", "all_OPTUNA.ubj"))
    full.set_param({"nthread": threads})
    all_scores = np.empty(y.size, dtype=np.float64)
    for a in range(0, y.size, 500_000):
        rows = np.arange(a, min(a + 500_000, y.size))
        all_scores[rows] = _predict_margins(full, load("eval", info["columns"], rows), info["best_iteration"], info["columns"])

    scores = {
        "trees, fire inputs": fire_scores,
        "trees, all inputs": all_scores,
        "SMOLDER": logit(ev["smolder"]),
    }

    ranked = {n: Ranked(s, y) for n, s in scores.items()}
    res = dict(
        year=2019,
        setting=info["params"],
        rounds_fire=int(booster.best_iteration),
        auc_pr={n: r.ap(w) for n, r in ranked.items()},
        auc_pr_held_out_days={n: Ranked(s[~sel], y[~sel]).ap(w[~sel]) for n, s in scores.items()},
    )
    rng = np.random.default_rng(0)
    di = np.searchsorted(days, day)
    boots = {n: [] for n in scores}
    for _ in range(1000):
        wb = w * np.bincount(rng.integers(0, days.size, days.size), minlength=days.size)[di]
        for n, r in ranked.items():
            boots[n].append(r.ap(wb))
    for a, b in (("trees, all inputs", "trees, fire inputs"), ("SMOLDER", "trees, fire inputs")):
        diff = np.array(boots[a]) - np.array(boots[b])
        res[f"{a} minus {b}"] = dict(
            auc_pr=res["auc_pr"][a] - res["auc_pr"][b],
            ci95=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
        )
    out_json = os.path.join(out_dir, "fire_tuned_2019.json")
    json.dump(res, open(out_json, "w"), indent=1)
    print("[fire]", json.dumps({k: v for k, v in res.items() if k != "setting"}), flush=True)


if __name__ == "__main__":
    main()
