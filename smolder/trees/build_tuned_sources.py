"""Build publication summaries for tuned XGBoost vs SMOLDER and persistence.

Read-only analysis of stored Optuna/fire-only models and stored scores:
- 2019: reads xgb_baseline/eval_meta.npz, stored all_OPTUNA 2019 margins from
  xgb_optuna/eval_scores.npz, and stored fire_trial18.ubj evaluated on 2019
  xgb_baseline/eval_X.npy.
- 2020: reads xgb_baseline/year2020/eval_meta.npz and ALREADY STORED 2020
  margins from xgb_optuna/year2020/eval_scores.npz. Does NOT open 2020 eval_X.npy
  and does NOT run any model on 2020. Leaves tuned fire-input trees empty on
  2020 because they were evaluated on 2019 only.
- Uncertainty: 95 % moving-block bootstrap (blocks of 7 consecutive issue days,
  4000 resamples, seed 0).
- No blend of SMOLDER and tree scores is used or reported as a result.
"""
import json
import os
from multiprocessing import Pool

import numpy as np
import xgboost as xgb
import zarr

from smolder.evaluation.evaluate_national import ap_auc
from smolder.trees.evaluate import Ranked, at_threshold, booster_gains, logit
from smolder.trees.train_grid import FIRE_INPUTS, columns

N_BOOT = 4000
BLOCK_LEN = 7
BOOT_SEED = 0
WORKERS = int(os.environ.get("WORKERS", 36))

SAMPLE_DESC = (
    "all fire pixels plus 1 in 500 other land pixels, weighted back "
    "(weight 1 on fire pixels, 500 on sampled non-fire land pixels)"
)

_G = {}


def _boot_worker(draw_chunk):
    w = _G["w"]
    day_i = _G["day_i"]
    n_days = _G["n_days"]
    ranked = _G["ranked"]
    res = {name: np.empty(len(draw_chunk), np.float64) for name in ranked}
    for i, draw in enumerate(draw_chunk):
        wb = w * np.bincount(draw, minlength=n_days)[day_i]
        for name, r in ranked.items():
            res[name][i] = r.ap(wb)
    return res


def moving_block_draws(n_days, n_boot=N_BOOT, block_len=BLOCK_LEN, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block_len))
    starts = rng.integers(0, n_days - block_len + 1, (n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block_len)).reshape(n_boot, -1)[:, :n_days]


def score_fire_tuned_2019(work_dir, names, threads=72):
    """Evaluate stored fire_trial18.ubj on 2019 eval_X.npy (read-only)."""
    cols = columns(names, "fire")
    types = ["c" if names[i].endswith("|class") else "q" for i in cols]
    fnames = [f"f{i}" for i in cols]
    fire_json = json.load(open(os.path.join(work_dir, "gains", "fire_tuned", "fire_tuned_2019.json")))
    best_it = int(fire_json["rounds_fire"])

    booster = xgb.Booster()
    booster.load_model(os.path.join(work_dir, "gains", "fire_tuned", "fire_trial18.ubj"))
    booster.set_param({"nthread": threads})

    X = np.load(os.path.join(work_dir, "xgb_baseline", "eval_X.npy"), mmap_mode="r")
    n = X.shape[0]
    out = np.empty(n, np.float64)
    for a in range(0, n, 500_000):
        b = min(a + 500_000, n)
        block = np.asarray(X[a:b])[:, cols].astype(np.float32)
        dm = xgb.DMatrix(block, feature_names=fnames, feature_types=types, enable_categorical=True)
        out[a:b] = booster.predict(dm, iteration_range=(0, best_it + 1), output_margin=True)

    by_input, by_scale = booster_gains(booster, names)
    opt_meta = json.load(open(os.path.join(work_dir, "xgb_optuna", "models", "all_OPTUNA.json")))
    info = dict(
        config="OPTUNA_trial18_fire_retrained",
        optuna_trial=int(opt_meta["optuna_trial"]),
        params=opt_meta["params"],
        weights=opt_meta["weights"],
        weight_power=float(opt_meta["weight_power"]),
        best_iteration=best_it,
        n_features=len(cols),
        n_train=int(opt_meta["n_train"]),
        early_stopping_patience=max(150, int(round(7.5 / opt_meta["params"]["eta"]))),
        val_days="every 5th issue day of 2019 (70 days)",
        gain_by_input=by_input,
        gain_by_scale=by_scale,
    )
    return out, info, fire_json


def load_all_tuned_info(work_dir, names):
    opt_meta = json.load(open(os.path.join(work_dir, "xgb_optuna", "models", "all_OPTUNA.json")))
    trials = json.load(open(os.path.join(work_dir, "xgb_optuna", "optuna_all_trials.json")))
    booster = xgb.Booster()
    booster.load_model(os.path.join(work_dir, "xgb_optuna", "models", "all_OPTUNA.ubj"))
    by_input, by_scale = booster_gains(booster, names)
    return dict(
        config="OPTUNA",
        optuna_trial=int(opt_meta["optuna_trial"]),
        params=opt_meta["params"],
        weights=opt_meta["weights"],
        weight_power=float(opt_meta["weight_power"]),
        best_iteration=int(opt_meta["best_iteration"]),
        val_aucpr=float(opt_meta["val_aucpr"]),
        n_features=int(opt_meta["n_features"]),
        n_train=int(opt_meta["n_train"]),
        early_stopping_patience=max(150, int(round(7.5 / opt_meta["params"]["eta"]))),
        val_days="every 5th issue day of 2019 (70 days)",
        n_trials_total=len(trials["trials"]),
        n_trials_complete=sum(1 for t in trials["trials"] if t["state"] == "COMPLETE"),
        n_trials_pruned=sum(1 for t in trials["trials"] if t["state"] == "PRUNED"),
        gain_by_input=by_input,
        gain_by_scale=by_scale,
    )


def evaluate_year(eval_year, meta_path, scores_dict, models_info, ref_2019=None, thr_label=None):
    ev = np.load(meta_path)
    y = ev["y"] > 0
    w = ev["weight"].astype(np.float64)
    day = ev["day"]
    dist = ev["dist_px"]
    new = ev["new"]

    days = np.unique(day)
    assert np.all(np.diff(days) == 1), f"Non-consecutive issue days in {eval_year}"
    day_i = np.searchsorted(days, day)
    ends = np.r_[0, np.cumsum(np.bincount(day_i))]
    assert np.all(np.diff(day_i) >= 0)

    fire_new = new | ~y
    base = float(w[y].sum() / w.sum())
    n_days = int(days.size)
    pixels_sampled = int(y.size)
    fire_pixels = int(y.sum())

    out = dict(
        eval_year=eval_year,
        n_days=n_days,
        pixels_sampled=pixels_sampled,
        fire_pixels=fire_pixels,
        other_land_pixels_sampled=int((~y).sum()),
        sample=SAMPLE_DESC,
        base_rate=base,
        thresholds="best F2 on this sample" if ref_2019 is None else (thr_label or "xgboost_tuned_2019.json"),
        bootstrap=dict(
            method="moving-block bootstrap of consecutive issue days",
            block_days=BLOCK_LEN,
            resamples=N_BOOT,
            seed=BOOT_SEED,
        ),
        blend_note="No blend of SMOLDER and tree scores is used or reported as a result.",
        rankings={},
    )

    ranked, daily = {}, {}
    for name in ("persistence", "SMOLDER", "trees all inputs tuned", "trees fire inputs tuned"):
        if name not in scores_dict or scores_dict[name] is None:
            out["rankings"][name] = {}
            continue
        s = scores_dict[name]
        r = ranked[name] = Ranked(s, y)
        ap, auc = ap_auc(s, y, w)
        ap_new, auc_new = ap_auc(s[fire_new], y[fire_new], w[fire_new])
        tp, fp = r.curve(w)
        if ref_2019 is None:
            rec, prec = tp / tp[-1], tp / (tp + fp)
            thr = r.thr[int(np.nanargmax(5 * prec * rec / np.maximum(4 * prec + rec, 1e-12)))]
        else:
            thr = ref_2019["rankings"][name]["best_f2"]["threshold"]
        daily[name] = np.array([ap_auc(s[a:b], y[a:b], w[a:b])[0] for a, b in zip(ends[:-1], ends[1:])])
        out["rankings"][name] = dict(
            auc_pr=ap,
            roc_auc=auc,
            auc_pr_new=ap_new,
            roc_auc_new=auc_new,
            n_days=n_days,
            pixels_sampled=pixels_sampled,
            fire_pixels=fire_pixels,
            sample=SAMPLE_DESC,
            daily_auc_pr_mean_on_sample=float(np.nanmean(daily[name])),
            best_f2=at_threshold(s, y, w, thr, dist),
        )

    share = out["rankings"]["SMOLDER"]["best_f2"]["flagged_share"]
    for name, r in ranked.items():
        s = scores_dict[name]
        tp, fp = r.curve(w)
        k = min(int(np.searchsorted((tp + fp) / w.sum(), share)), tp.size - 1)
        out["rankings"][name]["at_smolder_area"] = at_threshold(s, y, w, r.thr[k], dist)

    draws = moving_block_draws(n_days)
    _G["w"] = w
    _G["day_i"] = day_i
    _G["n_days"] = n_days
    _G["ranked"] = ranked
    chunks = np.array_split(draws, WORKERS)
    with Pool(WORKERS) as pool:
        parts = pool.map(_boot_worker, chunks)
    boots = {name: np.concatenate([p[name] for p in parts]) for name in ranked}
    assert all(v.shape == (N_BOOT,) for v in boots.values())

    def pair_diff(a, b):
        d_ap = float(out["rankings"][a]["auc_pr"] - out["rankings"][b]["auc_pr"])
        db = boots[a] - boots[b]
        dd = daily[a] - daily[b]
        dd_means = np.nanmean(dd[draws], axis=1)
        finite = np.isfinite(dd)
        return dict(
            auc_pr=d_ap,
            ci95=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
            daily_auc_pr_mean_difference=float(np.nanmean(dd)),
            daily_auc_pr_mean_ci95=[float(np.percentile(dd_means, 2.5)), float(np.percentile(dd_means, 97.5))],
            share_of_days_first_higher=float(np.mean(dd[finite] > 0)),
            share_of_days_second_higher=float(np.mean(dd[finite] < 0)),
            days_first_higher=int(np.sum(dd[finite] > 0)),
            days_second_higher=int(np.sum(dd[finite] < 0)),
            n_days_compared=int(np.sum(finite)),
        )

    for name in ranked:
        if name == "SMOLDER":
            continue
        pd_res = pair_diff(name, "SMOLDER")
        out["rankings"][name]["minus_SMOLDER"] = dict(
            auc_pr=pd_res["auc_pr"],
            ci95=pd_res["ci95"],
            daily_auc_pr_mean_difference=pd_res["daily_auc_pr_mean_difference"],
            daily_auc_pr_mean_ci95=pd_res["daily_auc_pr_mean_ci95"],
            share_of_days_higher_than_SMOLDER=pd_res["share_of_days_first_higher"],
            share_of_days_SMOLDER_higher=pd_res["share_of_days_second_higher"],
        )

    diffs = {}
    diffs["trees all inputs minus SMOLDER"] = pair_diff("trees all inputs tuned", "SMOLDER")
    diffs["share_of_days_SMOLDER_higher_than_trees_all_inputs"] = (
        diffs["trees all inputs minus SMOLDER"]["share_of_days_second_higher"]
    )
    if "trees fire inputs tuned" in ranked:
        diffs["SMOLDER minus trees fire inputs"] = pair_diff("SMOLDER", "trees fire inputs tuned")
        diffs["trees all inputs minus trees fire inputs"] = pair_diff(
            "trees all inputs tuned", "trees fire inputs tuned"
        )
        diffs["share_of_days_SMOLDER_higher_than_trees_fire_inputs"] = (
            diffs["SMOLDER minus trees fire inputs"]["share_of_days_first_higher"]
        )
        out["all_minus_fire_inputs"] = dict(
            auc_pr=diffs["trees all inputs minus trees fire inputs"]["auc_pr"],
            ci95=diffs["trees all inputs minus trees fire inputs"]["ci95"],
        )
    else:
        diffs["SMOLDER minus trees fire inputs"] = {}
        diffs["trees all inputs minus trees fire inputs"] = {}
        out["fire_inputs_tuned_note"] = (
            "The tuned fire-input trees were trained and scored on 2019 only "
            "and were not scored on 2020; left empty on 2020."
        )

    out["differences"] = diffs
    out["models"] = models_info

    held = ~np.isin(day, days[::5])
    wh = w * held
    out["held_out_days"] = dict(
        n_days=int(days.size - days[::5].size),
        auc_pr={name: r.ap(wh) for name, r in ranked.items()},
    )
    out["persistence_below_2px"] = at_threshold(scores_dict["persistence"], y, w, -1.99, dist)
    return out


def main():
    work_dir = os.environ.get("SMOLDER_WORK_DIR", os.environ.get("SMOLDER_DATA", ""))
    out_dir = os.environ.get("OUT_DIR", "")
    if not work_dir or not out_dir:
        raise RuntimeError("SMOLDER_WORK_DIR (or SMOLDER_DATA) and OUT_DIR must be set")

    names = json.load(open(os.path.join(work_dir, "xgb_baseline", "feature_names.json")))
    all_info = load_all_tuned_info(work_dir, names)
    fire_2019_scores, fire_info, _ = score_fire_tuned_2019(work_dir, names)

    z19 = zarr.open_group(os.path.join(work_dir, "cube_daily_smgrid_2019.zarr"), mode="r")
    times19 = [str(t) for t in z19.attrs["time"]]
    ev19 = np.load(os.path.join(work_dir, "xgb_baseline", "eval_meta.npz"))
    days19 = np.unique(ev19["day"])
    val_days19 = days19[::5]
    held_days19 = np.setdiff1d(days19, val_days19)
    val_sel19 = np.isin(ev19["day"], val_days19)

    selection_audit = dict(
        chosen_trial=int(all_info["optuna_trial"]),
        total_2019_issue_days=int(days19.size),
        total_2019_date_range=[times19[int(days19[0])], times19[int(days19[-1])]],
        selection_rule="every 5th valid issue day of 2019 (days[::5])",
        selection_n_days=int(val_days19.size),
        selection_day_indices=[int(d) for d in val_days19],
        selection_first_dates=[times19[int(d)] for d in val_days19[:3]],
        selection_last_dates=[times19[int(d)] for d in val_days19[-3:]],
        selection_pixels_sampled=int(val_sel19.sum()),
        selection_fire_pixels=int((ev19["y"][val_sel19] > 0).sum()),
        held_out_2019_n_days=int(held_days19.size),
        held_out_2019_pixels_sampled=int((~val_sel19).sum()),
        used_any_2020_data_or_score=False,
    )

    s19_npz = np.load(os.path.join(work_dir, "xgb_optuna", "eval_scores.npz"))
    scores_2019 = {
        "persistence": ev19["persistence"].astype(np.float64),
        "SMOLDER": logit(ev19["smolder"]),
        "trees all inputs tuned": s19_npz["XGBoost_all_inputs"].astype(np.float64),
        "trees fire inputs tuned": fire_2019_scores,
    }
    models_2019 = {
        "trees all inputs tuned": all_info,
        "trees fire inputs tuned": fire_info,
    }
    out_2019 = evaluate_year(
        2019, os.path.join(work_dir, "xgb_baseline", "eval_meta.npz"), scores_2019, models_2019
    )
    out_2019["selection_audit"] = selection_audit

    ev20 = np.load(os.path.join(work_dir, "xgb_baseline", "year2020", "eval_meta.npz"))
    s20_npz = np.load(os.path.join(work_dir, "xgb_optuna", "year2020", "eval_scores.npz"))
    scores_2020 = {
        "persistence": ev20["persistence"].astype(np.float64),
        "SMOLDER": logit(ev20["smolder"]),
        "trees all inputs tuned": s20_npz["XGBoost_all_inputs"].astype(np.float64),
        "trees fire inputs tuned": None,
    }
    models_2020 = {
        "trees all inputs tuned": all_info,
        "trees fire inputs tuned": {},
    }
    p19 = os.path.join(out_dir, "xgboost_tuned_2019.json")
    p20 = os.path.join(out_dir, "xgboost_tuned_2020.json")
    out_2020 = evaluate_year(
        2020,
        os.path.join(work_dir, "xgb_baseline", "year2020", "eval_meta.npz"),
        scores_2020,
        models_2020,
        ref_2019=out_2019,
        thr_label=p19,
    )

    os.makedirs(out_dir, exist_ok=True)
    for path, obj in ((p19, out_2019), (p20, out_2020)):
        txt = json.dumps(obj, indent=1, default=float)
        with open(path, "w") as fh:
            fh.write(txt + "\n")
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
