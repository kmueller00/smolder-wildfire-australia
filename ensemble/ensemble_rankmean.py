"""The ensemble: the mean of the ranks of the ConvLSTM, the XGBoost model and the U-Net, on the same samples as the other rankings.

The rank of a score is read from a fixed map, the quantiles of the same model's scores on the 2019 sample. Sample, metrics,
thresholds and uncertainty (helpers in bootstrap_helpers.py): all fire pixels plus 1 in 500 other land pixels weighted back;
AUC-PR, ROC-AUC, AUC-PR of new fire, the threshold with the best F2 on 2019 and its catch, and differences with a 95 %
moving block bootstrap (blocks of 7 consecutive issue days, 4000 resamples, seed 0). The U-Net is the run with additional
inputs. The key SMOLDER in the result files means the ConvLSTM, "trees all inputs tuned" means the XGBoost model.

    python ensemble_rankmean.py                      2019 only
    UNET_2020=<scores.npy> python ensemble_rankmean.py --year2020
                                                     also 2020, with the rank map and thresholds of 2019
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import zarr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bootstrap_helpers as T  # noqa: E402

F = T.F
OUT_DIR = os.path.join(HERE, "..", "results", "experiments", "ensemble")
UNET_2019 = F + "/experiments_scores/unet_inputs_paperloss_seed123_2019.npy"
BASE = ("persistence", "SMOLDER", "trees all inputs tuned", "U-Net extra inputs")
RM = "rank mean of the three trained models"
NAMES = BASE + (RM,)
THREE = ("SMOLDER", "trees all inputs tuned", "U-Net extra inputs")
Q = np.unique(np.r_[np.linspace(0, 1, 20001), 1 - np.logspace(-6, -2, 2001)])      # knots of the rank map, fine in the upper tail


def unet_sample_scores(path, meta_path, year):
    """Scores of the national run (probabilities) at the pixels of the evaluation sample, as logits."""
    ev = np.load(meta_path)
    day, pixel = ev["day"], ev["pixel"]
    g = zarr.open_group(F + f"/cube_daily_smgrid_{year}.zarr", mode="r")
    land = np.asarray(g["landmask"][...]) > 0
    land_index = np.full(land.size, -1, np.int64)
    land_index[np.flatnonzero(land)] = np.arange(int(land.sum()))
    s = np.load(path, mmap_mode="r")
    row = {int(d): i for i, d in enumerate(np.load(path + ".days.npy"))}
    days = np.unique(day)
    day_i = np.searchsorted(days, day)
    starts = np.r_[0, np.cumsum(np.bincount(day_i))]
    assert np.all(np.diff(day_i) >= 0)
    out = np.full(day.size, np.nan, np.float64)
    for k in range(days.size):
        a, b = starts[k], starts[k + 1]
        out[a:b] = np.asarray(s[row[int(days[k])]], np.float32)[land_index[pixel[a:b]]]
    assert np.isfinite(out).all() and (land_index[pixel] >= 0).all()
    return T.logit(out)


def evaluate(year, meta_path, scores, ref=None):
    ev = np.load(meta_path)
    y, w, day, dist, new = ev["y"] > 0, ev["weight"].astype(np.float64), ev["day"], ev["dist_px"], ev["new"]
    days = np.unique(day)
    assert np.all(np.diff(days) == 1)
    day_i = np.searchsorted(days, day)
    ends = np.r_[0, np.cumsum(np.bincount(day_i))]
    fire_new = new | ~y
    n_days = int(days.size)
    out = dict(eval_year=year, n_days=n_days, pixels_sampled=int(y.size), fire_pixels=int(y.sum()), sample=T.SAMPLE_DESC,
               base_rate=float(w[y].sum() / w.sum()),
               thresholds="best F2 on this sample" if ref is None else "best F2 on 2019 (four_models_2019.json)",
               bootstrap=dict(method="moving-block bootstrap of consecutive issue days", block_days=T.BLOCK_LEN,
                              resamples=T.N_BOOT, seed=T.BOOT_SEED),
               note="U-Net extra inputs: the U-Net also reads lightning climatology, population and roads, live fuel "
                    "moisture, a causal fire danger index and terrain statistics; one training run.",
               rankings={})
    ranked, daily = {}, {}
    for name in NAMES:
        s = scores[name]
        r = ranked[name] = T.Ranked(s, y)
        ap, auc = T.ap_auc(s, y, w)
        ap_new, auc_new = T.ap_auc(s[fire_new], y[fire_new], w[fire_new])
        tp, fp = r.curve(w)
        if ref is None:
            rec, prec = tp / tp[-1], tp / (tp + fp)
            thr = r.thr[int(np.nanargmax(5 * prec * rec / np.maximum(4 * prec + rec, 1e-12)))]
        else:
            thr = ref["rankings"][name]["best_f2"]["threshold"]
        daily[name] = np.array([T.ap_auc(s[a:b], y[a:b], w[a:b])[0] for a, b in zip(ends[:-1], ends[1:])])
        out["rankings"][name] = dict(auc_pr=ap, roc_auc=auc, auc_pr_new=ap_new, roc_auc_new=auc_new,
                                     daily_auc_pr_mean_on_sample=float(np.nanmean(daily[name])),
                                     best_f2=T.at_threshold(s, y, w, thr, dist))
        print(year, name, f"AUC-PR {ap:.4f} ROC {auc:.4f} new {ap_new:.4f}", flush=True)
    share = out["rankings"]["SMOLDER"]["best_f2"]["flagged_share"]
    for name, r in ranked.items():
        tp, fp = r.curve(w)
        k = min(int(np.searchsorted((tp + fp) / w.sum(), share)), tp.size - 1)
        out["rankings"][name]["at_smolder_area"] = T.at_threshold(scores[name], y, w, r.thr[k], dist)
        by = {}
        for band, lo, hi in (("0 to 2 km", -1, 2), ("2 to 5 km", 2, 5), ("5 to 25 km", 5, 25), ("beyond 25 km", 25, np.inf)):
            sel = (dist > lo) & (dist <= hi)
            by[band] = dict(zip(("auc_pr", "roc_auc"), T.ap_auc(scores[name][sel], y[sel], w[sel])))
        out["rankings"][name]["by_distance"] = by
    draws = T.moving_block_draws(n_days)
    T._G.update(w=w, day_i=day_i, n_days=n_days, ranked=ranked)
    with Pool(T.WORKERS) as pool:
        parts = pool.map(T._boot_worker, np.array_split(draws, T.WORKERS))
    boots = {n: np.concatenate([p[n] for p in parts]) for n in ranked}

    def pair(a, b):
        db = boots[a] - boots[b]
        dd = daily[a] - daily[b]
        fin = np.isfinite(dd)
        means = np.nanmean(dd[draws], axis=1)
        return dict(auc_pr=float(out["rankings"][a]["auc_pr"] - out["rankings"][b]["auc_pr"]),
                    ci95=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
                    daily_auc_pr_mean_difference=float(np.nanmean(dd)),
                    daily_auc_pr_mean_ci95=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                    share_of_days_first_higher=float(np.mean(dd[fin] > 0)),
                    share_of_days_second_higher=float(np.mean(dd[fin] < 0)), n_days_compared=int(fin.sum()))
    out["differences"] = {f"{a} minus {b}": pair(a, b) for a, b in (
        (RM, "SMOLDER"), (RM, "trees all inputs tuned"), (RM, "U-Net extra inputs"), (RM, "persistence"))}
    held = ~np.isin(day, days[::5])                  # the days not used to choose the XGBoost setting
    wh = w * held
    out["held_out_days"] = dict(n_days=int(days.size - days[::5].size), auc_pr={n: r.ap(wh) for n, r in ranked.items()})
    return out


def rank_map(scores):
    """The fixed map of the ensemble: for each model the quantiles of its scores on the 2019 sample (the rank of a score is
    the share of the 2019 sample below it). Fitted on 2019 only, applied unchanged to any other scores."""
    return {k: np.quantile(scores[k], Q) for k in THREE}


def apply_rank_map(knots, scores):
    return np.mean([np.interp(scores[k], knots[k], Q) for k in THREE], axis=0)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--year2020", action="store_true", help="also score 2020 once, with the fixed rank map and the thresholds of 2019")
    args = ap.parse_args()
    ev19 = np.load(F + "/xgb_baseline/eval_meta.npz")
    s19 = np.load(F + "/xgb_optuna/eval_scores.npz")
    scores19 = {"persistence": ev19["persistence"].astype(np.float64), "SMOLDER": T.logit(ev19["smolder"]),
                "trees all inputs tuned": s19["XGBoost_all_inputs"].astype(np.float64),
                "U-Net extra inputs": unet_sample_scores(UNET_2019, F + "/xgb_baseline/eval_meta.npz", 2019)}
    knots = rank_map(scores19)
    scores19[RM] = apply_rank_map(knots, scores19)
    out19 = evaluate(2019, F + "/xgb_baseline/eval_meta.npz", scores19)
    assert round(out19["rankings"]["SMOLDER"]["auc_pr"], 4) == 0.2091
    out19["note"] = ("Ensemble: the mean of the ranks of SMOLDER, the XGBoost model and the U-Net, each rank taken from a fixed map fitted on the 2019 sample "
                     "(ensemble_rankmean_map_2019.json). Thresholds best F2 on this 2019 sample. 2019 only.")
    json.dump(out19, open(os.path.join(OUT_DIR, "ensemble_rankmean_2019.json"), "w"), indent=1)
    json.dump({"models": list(THREE), "q": Q.tolist(), "knots": {k: v.tolist() for k, v in knots.items()},
               "note": "score of the ensemble = mean over the three models of np.interp(score, knots[model], q); scores are logits"},
              open(os.path.join(HERE, "..", "results", "v28", "ensemble_rankmean_map_2019.json"), "w"))
    print("wrote ensemble_rankmean_2019.json and the map", flush=True)
    if args.year2020:
        path = os.environ["UNET_2020"]
        meta20 = F + "/xgb_baseline/year2020/eval_meta.npz"
        ev20 = np.load(meta20)
        s20 = np.load(F + "/xgb_optuna/year2020/eval_scores.npz")
        scores20 = {"persistence": ev20["persistence"].astype(np.float64), "SMOLDER": T.logit(ev20["smolder"]),
                    "trees all inputs tuned": s20["XGBoost_all_inputs"].astype(np.float64),
                    "U-Net extra inputs": unet_sample_scores(path, meta20, 2020)}
        scores20[RM] = apply_rank_map(knots, scores20)
        out20 = evaluate(2020, meta20, scores20, ref=out19)
        assert round(out20["rankings"]["SMOLDER"]["auc_pr"], 4) == 0.1206
        out20["note"] = "Ensemble scored once on 2020 with the rank map and the thresholds fixed on 2019."
        json.dump(out20, open(os.path.join(OUT_DIR, "ensemble_rankmean_2020.json"), "w"), indent=1)
        print("wrote ensemble_rankmean_2020.json", flush=True)


if __name__ == "__main__":
    main()
