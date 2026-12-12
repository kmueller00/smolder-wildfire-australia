"""Leak-free Optuna hyperparameter search for the 562-feature XGBoost baseline.

Tunes strictly on the validation subset used by tree_train.py (every 5th issue
day of 2019, ~1.22M pixels), keeping the remaining 279 issue days of 2019 and
all of 2020 untouched for held-out evaluation.

Caches one QuantileDMatrix pair (train, val) per weight exponent in RAM so
trials start in milliseconds with zero repeated disk/binning overhead.
"""
import json
import os
import time

import numpy as np
import optuna
import xgboost as xgb

from smolder.trees.train_grid import BASE, columns, load

DATA = os.environ.get("DATA_DIR", "")
VARIANT = os.environ.get("VARIANT", "all")
THREADS = int(os.environ.get("THREADS", 72))
N_TRIALS = int(os.environ.get("N_TRIALS", 35))
TIMEOUT_SEC = int(os.environ.get("OPTUNA_TIMEOUT_SEC", 21600))
ROUNDS = int(os.environ.get("ROUNDS", 3000))
WEIGHT_POWERS = (0.0, 0.25, 0.5, 0.75)


class _PruneCallback(xgb.callback.TrainingCallback):
    def __init__(self, trial, eta):
        self.trial = trial
        self.eta = eta

    def after_iteration(self, model, epoch, evals_log):
        if epoch >= 150 and epoch % 50 == 0:
            score = evals_log["val"]["aucpr"][-1]
            # Normalize step by eta so slower learning rates aren't unfairly pruned early.
            norm_step = int(round(epoch * self.eta / 0.03))
            self.trial.report(score, step=norm_step)
            if self.trial.should_prune():
                raise optuna.TrialPruned()
        return False


def main():
    if not DATA:
        raise RuntimeError("DATA_DIR environment variable must be set")
    t0 = time.time()
    names = json.load(open(os.path.join(DATA, "feature_names.json")))
    cols = columns(names, VARIANT)
    tr = np.load(os.path.join(DATA, "train_meta.npz"))
    ev = np.load(os.path.join(DATA, "eval_meta.npz"))
    y_tr = tr["y"]
    w_raw = tr["weight"].astype(np.float64)
    w_prior = w_raw / w_raw[y_tr > 0].mean()

    days = np.unique(ev["day"])
    val_rows = np.flatnonzero(np.isin(ev["day"], days[::5]))
    y_val, w_val = ev["y"][val_rows], ev["weight"][val_rows]

    types = ["c" if n.endswith("|class") else "q" for n in (names[i] for i in cols)]
    fnames = [f"f{i}" for i in cols]

    Xtr = load("train", cols)
    Xv = load("eval", cols, val_rows)
    print(f"[optuna] loaded train={Xtr.shape} val={Xv.shape} in {time.time() - t0:.1f}s; building QuantileDMatrix cache...",
          flush=True)

    cache = {}
    for p in WEIGHT_POWERS:
        wt = np.ones_like(w_prior) if p == 0.0 else np.power(w_prior, p)
        dtr = xgb.QuantileDMatrix(Xtr, label=y_tr, weight=wt, feature_names=fnames, feature_types=types,
                                  enable_categorical=True, nthread=THREADS)
        dv = xgb.QuantileDMatrix(Xv, label=y_val, weight=w_val, ref=dtr, feature_names=fnames, feature_types=types,
                                 enable_categorical=True, nthread=THREADS)
        cache[p] = (dtr, dv)
    del Xtr, Xv
    print(f"[optuna] cached {len(cache)} weight regimes in {time.time() - t0:.1f}s", flush=True)

    os.makedirs(os.path.join(DATA, "models"), exist_ok=True)
    stem = os.path.join(DATA, "models", f"{VARIANT}_OPTUNA")
    study_path = os.path.join(DATA, f"optuna_{VARIANT}_trials.json")
    best_state = {"val_aucpr": -1.0, "trial": -1}
    records = []

    def objective(trial):
        t_tr = time.time()
        wp = trial.suggest_categorical("weight_power", list(WEIGHT_POWERS))
        eta = trial.suggest_float("eta", 0.015, 0.08, log=True)
        cfg = dict(
            max_depth=trial.suggest_int("max_depth", 3, 10),
            eta=eta,
            min_child_weight=trial.suggest_float("min_child_weight", 5.0, 1500.0, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 0.95),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.15, 0.85),
            colsample_bylevel=trial.suggest_float("colsample_bylevel", 0.3, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1.0, 200.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-2, 50.0, log=True),
            gamma=trial.suggest_float("gamma", 1e-3, 5.0, log=True),
            max_delta_step=trial.suggest_categorical("max_delta_step", [0.0, 1.0, 3.0, 5.0]),
        )
        params = {**BASE, **cfg}
        dtr, dv = cache[wp]
        patience = max(150, int(round(7.5 / eta)))
        try:
            booster = xgb.train(
                params,
                dtr,
                num_boost_round=ROUNDS,
                evals=[(dv, "val")],
                early_stopping_rounds=patience,
                callbacks=[_PruneCallback(trial, eta)],
                verbose_eval=False,
            )
        except optuna.TrialPruned:
            mins = (time.time() - t_tr) / 60.0
            records.append(dict(trial=trial.number, weight_power=wp, params=cfg, minutes=mins, state="PRUNED"))
            json.dump(dict(best=best_state, trials=records), open(study_path, "w"), indent=1)
            print(f"[optuna] trial {trial.number:02d}: PRUNED ({mins:.1f}m)", flush=True)
            raise

        score = float(booster.best_score)
        best_it = int(booster.best_iteration)
        mins = (time.time() - t_tr) / 60.0
        records.append(dict(
            trial=trial.number,
            val_aucpr=score,
            best_iteration=best_it,
            weight_power=wp,
            params=cfg,
            minutes=mins,
            state="COMPLETE",
        ))
        if score > best_state["val_aucpr"]:
            best_state["val_aucpr"] = score
            best_state["trial"] = trial.number
            booster.save_model(stem + ".ubj")
            json.dump(dict(
                variant=VARIANT,
                config="OPTUNA",
                params=params,
                weights=f"pow_{wp:g}",
                weight_power=wp,
                n_features=len(cols),
                columns=cols,
                best_iteration=best_it,
                val_aucpr=score,
                val_days="every 5th issue day of the evaluation year",
                n_train=int(dtr.num_row()),
                optuna_trial=trial.number,
                minutes=mins,
            ), open(stem + ".json", "w"), indent=1)
        json.dump(dict(best=best_state, trials=records), open(study_path, "w"), indent=1)
        print(f"[optuna] trial {trial.number:02d}: val_aucpr={score:.5f} @ iter={best_it} "
              f"(wp={wp}, depth={cfg['max_depth']}, eta={eta:.3f}, mcw={cfg['min_child_weight']:.1f}) "
              f"best={best_state['val_aucpr']:.5f} ({mins:.1f}m)", flush=True)
        return score

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=0),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=150, interval_steps=50),
    )
    try:
        study.optimize(objective, n_trials=N_TRIALS, timeout=TIMEOUT_SEC, show_progress_bar=False)
    finally:
        json.dump(dict(best=best_state, trials=records), open(study_path, "w"), indent=1)
    print(f"[optuna] done in {(time.time() - t0) / 60:.1f} min; best trial {best_state}", flush=True)


if __name__ == "__main__":
    main()
