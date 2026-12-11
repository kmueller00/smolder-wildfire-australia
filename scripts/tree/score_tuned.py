"""Best setting of the tree search (chosen on 2019) against SMOLDER: 2019, and 2020 once.

Reads the saved model of xgb_optuna and the stored features of both years; nothing is trained or
chosen here. All rankings are scored on the same pixels. Author's go-ahead for 2020: 10 Dec 2026.

  python score_tuned.py <out.json>
"""
import json
import shutil
import sys

import numpy as np
import xgboost as xgb

F = "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet"
SEARCH = F + "/xgb_optuna/models/all_OPTUNA"
N_BOOT = 1000


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def predict(booster, folder, best_it, cols):
    X = np.load(folder + "/eval_X.npy", mmap_mode="r")
    names = json.load(open(F + "/xgb_baseline/feature_names.json"))
    assert json.load(open(folder + "/feature_names.json")) == names
    types = ["c" if names[i].endswith("|class") else "q" for i in cols]
    out = np.empty(X.shape[0], np.float64)
    for a in range(0, X.shape[0], 500_000):
        block = np.asarray(X[a:a + 500_000])[:, cols].astype(np.float32)
        d = xgb.DMatrix(block, feature_names=[f"f{i}" for i in cols], feature_types=types, enable_categorical=True)
        out[a:a + 500_000] = booster.predict(d, iteration_range=(0, best_it + 1), output_margin=True)
    return out


class Ranked:
    def __init__(self, s, y):
        self.o = np.argsort(-s, kind="stable")
        s = s[self.o]
        self.last = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]
        self.y = y[self.o]

    def curve(self, w):
        w = w[self.o]
        return np.cumsum(w * self.y)[self.last], np.cumsum(w * ~self.y)[self.last]

    def ap_auc(self, w):
        tp, fp = self.curve(w)
        keep = tp + fp > 0
        tp, fp = tp[keep], fp[keep]
        tpr, fpr = np.r_[0.0, tp / tp[-1]], np.r_[0.0, fp / fp[-1]]
        return float(np.sum(np.diff(tpr) * tp / (tp + fp))), float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def year(folder, booster, info, share=None):
    meta = np.load(folder + "/eval_meta.npz")
    y, w, day = meta["y"] > 0, meta["weight"].astype(np.float64), meta["day"]
    new, smolder = meta["new"], logit(meta["smolder"])
    trees = predict(booster, folder, info["best_iteration"], info["columns"])
    scores = {"persistence": meta["persistence"].astype(np.float64), "SMOLDER": smolder, "trees tuned": trees,
              "mean of SMOLDER and trees": 0.5 * (smolder + trees)}
    days = np.unique(day)
    day_i = np.searchsorted(days, day)
    ends = np.r_[0, np.cumsum(np.bincount(day_i))]
    assert np.all(np.diff(day_i) >= 0)
    ranked = {n: Ranked(s, y) for n, s in scores.items()}
    if share is None:                       # SMOLDER's flagged area at its best F2 on this year (2019 only)
        tp, fp = ranked["SMOLDER"].curve(w)
        rec, prec = tp / tp[-1], tp / (tp + fp)
        best = int(np.nanargmax(5 * prec * rec / np.maximum(4 * prec + rec, 1e-12)))
        thr = smolder[ranked["SMOLDER"].o][ranked["SMOLDER"].last][best]
        share_threshold = float(thr)
    else:
        share_threshold = share
    area = float(w[smolder >= share_threshold].sum() / w.sum())
    out = dict(days=int(days.size), smolder_threshold=share_threshold, smolder_area=area, rankings={})
    daily = {}
    for n, s in scores.items():
        ap, auc = ranked[n].ap_auc(w)
        ap_new = Ranked(s[new | ~y], y[new | ~y]).ap_auc(w[new | ~y])[0]
        tp, fp = ranked[n].curve(w)
        k = min(int(np.searchsorted((tp + fp) / w.sum(), area)), tp.size - 1)
        out["rankings"][n] = dict(auc_pr=ap, roc_auc=auc, auc_pr_new=ap_new, recall_on_smolder_area=float(tp[k] / tp[-1]))
        daily[n] = np.array([Ranked(s[a:b], y[a:b]).ap_auc(w[a:b])[0] for a, b in zip(ends[:-1], ends[1:])])
        if folder.endswith("xgb_baseline"):
            held = ~np.isin(day, days[::5])
            out["rankings"][n]["auc_pr_held_out_days"] = ranked[n].ap_auc(w * held)[0]
    rng = np.random.default_rng(0)
    boots = {n: np.empty(N_BOOT) for n in scores}
    for i in range(N_BOOT):
        wb = w * np.bincount(rng.integers(0, days.size, days.size), minlength=days.size)[day_i]
        for n in scores:
            boots[n][i] = ranked[n].ap_auc(wb)[0]
    for n in scores:
        if n == "SMOLDER":
            continue
        d = boots["SMOLDER"] - boots[n]
        dd = daily["SMOLDER"] - daily[n]
        out["rankings"][n]["smolder_minus_this"] = dict(
            auc_pr=out["rankings"]["SMOLDER"]["auc_pr"] - out["rankings"][n]["auc_pr"],
            ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            share_of_days_smolder_higher=float(np.mean(dd[np.isfinite(dd)] > 0)))
    for n, r in out["rankings"].items():
        m = r.get("smolder_minus_this")
        extra = f"  SMOLDER minus this {m['auc_pr']:+.4f} ({m['ci95'][0]:+.4f} to {m['ci95'][1]:+.4f})" if m else ""
        print(f"[{folder.split('/')[-1]}] {n:28s} AUC-PR {r['auc_pr']:.4f}  ROC {r['roc_auc']:.4f}  new {r['auc_pr_new']:.4f}{extra}",
              flush=True)
    return out


def main():
    out_path = sys.argv[1]
    shutil.copy(SEARCH + ".json", out_path.replace(".json", "_setting.json"))
    info = json.load(open(SEARCH + ".json"))
    booster = xgb.Booster()
    booster.load_model(SEARCH + ".ubj")
    booster.set_param({"nthread": 72})
    print("[tuned] trial", info.get("optuna_trial"), "val", info.get("val_aucpr"), "rounds", info.get("best_iteration"),
          "params", info.get("params"), flush=True)
    res = dict(setting={k: v for k, v in info.items() if k != "columns"})
    res["2019"] = year(F + "/xgb_baseline", booster, info)
    json.dump(res, open(out_path, "w"), indent=1)
    res["2020"] = year(F + "/xgb_baseline/year2020", booster, info, share=res["2019"]["smolder_threshold"])
    json.dump(res, open(out_path, "w"), indent=1)
    print("[tuned] done", flush=True)


if __name__ == "__main__":
    main()
