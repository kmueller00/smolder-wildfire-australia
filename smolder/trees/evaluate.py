"""XGBoost against SMOLDER and persistence on the pixels of the national evaluation.

For each variant the configuration with the highest validation AUC-PR is used. All rankings are
scored on the same pixels (every fire pixel and the 1-in-500 sample of the others, weighted back).
Thresholds: best F2 on this sample of 2019; for another year give THRESHOLDS_FROM=<json of 2019>.

  DATA_DIR=<features> EVAL_YEAR=2019 OUT=<json> python -m smolder.trees.evaluate
"""
import glob
import json
import os

import numpy as np
import xgboost as xgb

from smolder.evaluation.evaluate_national import ap_auc
from smolder.trees.train_grid import columns, load

DATA = os.environ.get("DATA_DIR", "")
OUT = os.environ.get("OUT", "")
EVAL_YEAR = int(os.environ.get("EVAL_YEAR", 2019))
N_BOOT = int(os.environ.get("N_BOOT", 1000))
BANDS = [("0 px", -1, 0.0), ("up to 1", 0.0, 1.0), ("1-2", 1.0, 2.0), ("2-3", 2.0, 3.0), ("3-5", 3.0, 5.0),
         ("5-10", 5.0, 10.0), ("10-25", 10.0, 25.0), ("> 25", 25.0, np.inf)]
GROUPS = {"within 2 px": (-1, 2.0), "2-5 px": (2.0, 5.0), "more than 5 px": (5.0, np.inf)}


def logit(p):
    """Numerically safe log-odds transform from probability scalar/array."""
    c = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(c / (1.0 - c))


def booster_gains(booster, names):
    """Aggregate total_gain feature importance by input variable and spatial scale."""
    imp = booster.get_score(importance_type="total_gain")
    tot = sum(imp.values())
    by_input, by_scale = {}, {}
    for f, g in imp.items():
        p = names[int(f[1:])].split("|")
        by_input[p[1]] = by_input.get(p[1], 0.0) + g / tot
        scale = "pixel" if p[0] == "pix" else ("direction" if p[0] == "dir" else p[-1])
        by_scale[scale] = by_scale.get(scale, 0.0) + g / tot
    return (
        dict(sorted(by_input.items(), key=lambda kv: -kv[1])),
        dict(sorted(by_scale.items(), key=lambda kv: -kv[1])),
    )


def predict(variant):
    metas = [json.load(open(p)) for p in glob.glob(os.path.join(DATA, "models", f"{variant}_*.json"))]
    best = max(metas, key=lambda m: m["val_aucpr"])
    booster = xgb.Booster()
    booster.load_model(os.path.join(DATA, "models", f"{variant}_{best['config']}.ubj"))
    names = json.load(open(os.path.join(DATA, "feature_names.json")))
    cols = columns(names, variant)
    assert cols == best["columns"]
    types = ["c" if names[i].endswith("|class") else "q" for i in cols]
    n = np.load(os.path.join(DATA, "eval_X.npy"), mmap_mode="r").shape[0]
    out = np.empty(n, np.float64)
    for a in range(0, n, 500_000):
        rows = np.arange(a, min(a + 500_000, n))
        d = xgb.DMatrix(load("eval", cols, rows), feature_names=[f"f{i}" for i in cols], feature_types=types,
                        enable_categorical=True)
        out[rows] = booster.predict(d, iteration_range=(0, best["best_iteration"] + 1), output_margin=True)
    by_input, by_scale = booster_gains(booster, names)
    info = dict(config=best["config"], params=best["params"], weights=best["weights"],
                best_iteration=best["best_iteration"], n_features=best["n_features"], n_train=best["n_train"],
                val_aucpr_by_config={m["config"]: m["val_aucpr"] for m in metas},
                gain_by_input=by_input,
                gain_by_scale=by_scale)
    return out, info


class Ranked:
    """Pixels of one ranking sorted once, highest score first; metrics for any pixel weights."""

    def __init__(self, score, y):
        self.order = np.argsort(-score, kind="stable")
        s = score[self.order]
        self.last = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]
        self.thr = s[self.last]
        self.y = y[self.order]

    def curve(self, w):
        w = w[self.order]
        tp = np.cumsum(w * self.y)[self.last]
        fp = np.cumsum(w * ~self.y)[self.last]
        return tp, fp

    def ap(self, w):
        tp, fp = self.curve(w)
        keep = tp + fp > 0
        tp, fp = tp[keep], fp[keep]
        return float(np.sum(np.diff(np.r_[0.0, tp / tp[-1]]) * tp / (tp + fp)))


def at_threshold(score, y, w, thr, dist):
    flag = score >= thr
    tp, fp, pos = w[flag & y].sum(), w[flag & ~y].sum(), w[y].sum()
    rec, prec = tp / pos, tp / (tp + fp)
    fire_d, fire_f = dist[y], flag[y]
    bands = {n: float(fire_f[(fire_d > lo) & (fire_d <= hi)].mean()) for n, lo, hi in BANDS}
    groups = {n: float(100 * fire_f[(fire_d > lo) & (fire_d <= hi)].sum() / fire_d.size)
              for n, (lo, hi) in GROUPS.items()}
    return dict(threshold=float(thr), recall=float(rec), precision=float(prec),
                flagged_share=float((tp + fp) / w.sum()), fp_per_tp=float(fp / tp),
                f2=float(5 * prec * rec / (4 * prec + rec)), recall_by_distance=bands,
                caught_percent_of_all_fire_by_group=groups)


def main():
    if not DATA or not OUT:
        raise RuntimeError("DATA_DIR and OUT environment variables must be set")
    ev = np.load(os.path.join(DATA, "eval_meta.npz"))
    y, w = ev["y"] > 0, ev["weight"].astype(np.float64)
    day, dist, new = ev["day"], ev["dist_px"], ev["new"]
    smolder = logit(ev["smolder"])
    scores, info = {"persistence": ev["persistence"], "SMOLDER": smolder}, {}
    for variant, name in (("fire", "XGBoost, fire inputs"), ("pixel", "XGBoost, all inputs, no windows"),
                          ("all", "XGBoost, all inputs")):
        if glob.glob(os.path.join(DATA, "models", f"{variant}_*.json")):
            scores[name], info[name] = predict(variant)
    if "XGBoost, all inputs" in scores:                          # equal weight, nothing tuned
        scores["mean of SMOLDER and XGBoost logits"] = 0.5 * (smolder + scores["XGBoost, all inputs"])

    ref = json.load(open(os.environ["THRESHOLDS_FROM"])) if os.environ.get("THRESHOLDS_FROM") else None
    days = np.unique(day)
    day_i = np.searchsorted(days, day)
    ends = np.r_[0, np.cumsum(np.bincount(day_i))]
    assert np.all(np.diff(day_i) >= 0)
    fire_new = new | ~y
    base = float(w[y].sum() / w.sum())
    out = dict(eval_year=EVAL_YEAR, n_days=int(days.size), pixels_sampled=int(y.size), fire_pixels=int(y.sum()),
               base_rate=base, thresholds="best F2 on this sample" if ref is None else os.environ["THRESHOLDS_FROM"],
               rankings={}, models=info)
    ranked, daily = {}, {}
    for name, s in scores.items():
        r = ranked[name] = Ranked(s, y)
        ap, auc = ap_auc(s, y, w)
        ap_new, auc_new = ap_auc(s[fire_new], y[fire_new], w[fire_new])
        tp, fp = r.curve(w)
        if ref is None:
            rec, prec = tp / tp[-1], tp / (tp + fp)
            thr = r.thr[int(np.nanargmax(5 * prec * rec / np.maximum(4 * prec + rec, 1e-12)))]
        else:
            thr = ref["rankings"][name]["best_f2"]["threshold"]
        daily[name] = np.array([ap_auc(s[a:b], y[a:b], w[a:b])[0] for a, b in zip(ends[:-1], ends[1:])])
        out["rankings"][name] = dict(auc_pr=ap, roc_auc=auc, auc_pr_new=ap_new, roc_auc_new=auc_new,
                                     daily_auc_pr_mean_on_sample=float(np.nanmean(daily[name])),
                                     best_f2=at_threshold(s, y, w, thr, dist))
    # the same flagged area as SMOLDER's best-F2 threshold, for every ranking
    share = out["rankings"]["SMOLDER"]["best_f2"]["flagged_share"]
    for name, s in scores.items():
        r = ranked[name]
        tp, fp = r.curve(w)
        k = min(int(np.searchsorted((tp + fp) / w.sum(), share)), tp.size - 1)
        out["rankings"][name]["at_smolder_area"] = at_threshold(s, y, w, r.thr[k], dist)

    # uncertainty of the differences: issue days resampled with replacement
    rng = np.random.default_rng(0)
    boots = {name: np.empty(N_BOOT) for name in scores}
    for i in range(N_BOOT):
        wb = w * np.bincount(rng.integers(0, days.size, days.size), minlength=days.size)[day_i]
        for name, r in ranked.items():
            boots[name][i] = r.ap(wb)
    for name in scores:
        if name == "SMOLDER":
            continue
        d = out["rankings"][name]["auc_pr"] - out["rankings"]["SMOLDER"]["auc_pr"]
        db = boots[name] - boots["SMOLDER"]
        dd = daily[name] - daily["SMOLDER"]
        out["rankings"][name]["minus_SMOLDER"] = dict(
            auc_pr=float(d), ci95=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))],
            daily_auc_pr_mean_difference=float(np.nanmean(dd)),
            share_of_days_higher_than_SMOLDER=float(np.mean(dd[np.isfinite(dd)] > 0)))

    # what the inputs beyond the fire record add to the trees
    if "XGBoost, all inputs" in boots and "XGBoost, fire inputs" in boots:
        a, b = "XGBoost, all inputs", "XGBoost, fire inputs"
        db = boots[a] - boots[b]
        out["all_minus_fire_inputs"] = dict(
            auc_pr=float(out["rankings"][a]["auc_pr"] - out["rankings"][b]["auc_pr"]),
            ci95=[float(np.percentile(db, 2.5)), float(np.percentile(db, 97.5))])

    # the issue days that played no part in early stopping or in the choice of a configuration
    held = ~np.isin(day, days[::5])
    wh = w * held
    out["held_out_days"] = dict(n_days=int(days.size - days[::5].size),
                                auc_pr={name: r.ap(wh) for name, r in ranked.items()})
    # persistence at the threshold of the paper (distance below 2 px), as a check against the stored value
    out["persistence_below_2px"] = at_threshold(scores["persistence"], y, w, -1.99, dist)
    np.savez(os.path.join(DATA, "eval_scores.npz"),
             **{n.replace(" ", "_").replace(",", ""): s.astype(np.float32) for n, s in scores.items()})

    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    for name, r in out["rankings"].items():
        b = r["best_f2"]
        print(f"{name:36s} AUC-PR {r['auc_pr']:.4f}  new {r['auc_pr_new']:.4f}  ROC {r['roc_auc']:.4f}  "
              f"F2 {b['f2']:.4f}  caught {100 * b['recall']:.1f} %  precision {100 * b['precision']:.1f} %  "
              f"area {100 * b['flagged_share']:.3f} %", flush=True)
        if "minus_SMOLDER" in r:
            m = r["minus_SMOLDER"]
            print(f"{'':36s} minus SMOLDER {m['auc_pr']:+.4f} (95 % {m['ci95'][0]:+.4f} to {m['ci95'][1]:+.4f}), "
                  f"higher on {100 * m['share_of_days_higher_than_SMOLDER']:.0f} % of days", flush=True)
    print("held-out days:", {n: round(v, 4) for n, v in out["held_out_days"]["auc_pr"].items()}, flush=True)
    print("all minus fire inputs:", out.get("all_minus_fire_inputs"), flush=True)
    pb = out["persistence_below_2px"]
    print(f"persistence below 2 px: recall {pb['recall']:.4f} area {pb['flagged_share']:.5f}", flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
