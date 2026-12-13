"""Paired comparison of new runs with the paper's SMOLDER on the 2019 national sample.

Every ranking is scored on the same pixels (every fire pixel and the 1-in-500 sample of the
others, weighted back), the sample the paper's national AUC-PR is computed on.

  SMOLDER_DATA=... PYTHONPATH=<code> python compare_on_sample.py <out.json> name=scores.npy [...]
"""
import json
import sys

import numpy as np

from smolder.data.io import daily_cube, open_zarr_root

F = "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet"
PAPER = F + "/experiments_scores/causal_b_50ep_seed123_2019.npy"
N_BOOT = 1000
BANDS = [("0 to 2 km", -1, 2), ("2 to 5 km", 2, 5), ("5 to 25 km", 5, 25), ("beyond 25 km", 25, np.inf)]

meta = np.load(F + "/xgb_baseline/eval_meta.npz")
y, w, day = meta["y"] > 0, meta["weight"].astype(np.float64), meta["day"]
pixel, dist, new = meta["pixel"], meta["dist_px"], meta["new"]
land = np.asarray(open_zarr_root(daily_cube(2019))["landmask"][...]) > 0
land_index = np.full(land.size, -1, np.int64)
land_index[np.flatnonzero(land)] = np.arange(int(land.sum()))
days = np.unique(day)
day_i = np.searchsorted(days, day)
starts = np.r_[0, np.cumsum(np.bincount(day_i))]
assert np.all(np.diff(day_i) >= 0)


def sample_scores(path, only=None):
    s = np.load(path, mmap_mode="r")
    row = {int(d): i for i, d in enumerate(np.load(path + ".days.npy"))}
    out = np.full(day.size, np.nan, np.float32)
    for k in range(days.size) if only is None else only:
        a, b = starts[k], starts[k + 1]
        out[a:b] = np.asarray(s[row[int(days[k])]], np.float32)[land_index[pixel[a:b]]]
    return out


class Ranked:
    def __init__(self, score, sel):
        s, self.sel = score[sel], np.flatnonzero(sel)
        o = np.argsort(-s, kind="stable")
        self.idx, s = self.sel[o], s[o]
        self.last = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]

    def metrics(self, weight):
        wi, yi = weight[self.idx], y[self.idx]
        tp = np.cumsum(wi * yi)[self.last]
        fp = np.cumsum(wi * ~yi)[self.last]
        keep = tp + fp > 0
        tp, fp = tp[keep], fp[keep]
        tpr, fpr = np.r_[0.0, tp / tp[-1]], np.r_[0.0, fp / fp[-1]]
        ap = float(np.sum(np.diff(tpr) * tp / (tp + fp)))
        return ap, float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def main():
    out_path, runs = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
    paper = meta["smolder"].astype(np.float64)
    check = sample_scores(PAPER, only=[3, 170, 340])                     # indexing check
    ok = np.isfinite(check)
    assert ok.any() and np.array_equal(check[ok], meta["smolder"][ok].astype(np.float32))

    scores = {"paper model": logit(paper)}
    for name, path in runs.items():
        scores[name] = logit(sample_scores(path))
    scores["mean of all of the above"] = np.mean(list(scores.values()), axis=0)

    everything = np.ones(y.size, bool)
    out = dict(eval_year=2019, n_days=int(days.size), fire_pixels=int(y.sum()), rankings={})
    ranked = {n: Ranked(s, everything) for n, s in scores.items()}
    for name, s in scores.items():
        ap, auc = ranked[name].metrics(w)
        r = dict(auc_pr=ap, roc_auc=auc)
        r["auc_pr_new"], r["roc_auc_new"] = Ranked(s, new | ~y).metrics(w)
        r["by_distance"] = {}
        for band, lo, hi in BANDS:
            a, c = Ranked(s, (dist > lo) & (dist <= hi)).metrics(w)
            r["by_distance"][band] = dict(auc_pr=a, roc_auc=c)
        r["score_median"] = float(np.median(1 / (1 + np.exp(-s[~y]))))
        out["rankings"][name] = r

    rng = np.random.default_rng(0)                   # issue days resampled with replacement
    boots = {n: np.empty(N_BOOT) for n in scores}
    for i in range(N_BOOT):
        wb = w * np.bincount(rng.integers(0, days.size, days.size), minlength=days.size)[day_i]
        for n, r in ranked.items():
            boots[n][i] = r.metrics(wb)[0]
    for n in scores:
        if n == "paper model":
            continue
        d = boots[n] - boots["paper model"]
        out["rankings"][n]["minus_paper_model"] = dict(
            auc_pr=out["rankings"][n]["auc_pr"] - out["rankings"]["paper model"]["auc_pr"],
            ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])

    json.dump(out, open(out_path, "w"), indent=1)
    for n, r in out["rankings"].items():
        m = r.get("minus_paper_model")
        extra = f"  minus paper {m['auc_pr']:+.4f} ({m['ci95'][0]:+.4f} to {m['ci95'][1]:+.4f})" if m else ""
        print(f"{n:28s} AUC-PR {r['auc_pr']:.4f}  new {r['auc_pr_new']:.4f}  ROC {r['roc_auc']:.4f}  "
              f"beyond 25 km ROC {r['by_distance']['beyond 25 km']['roc_auc']:.4f}{extra}", flush=True)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
