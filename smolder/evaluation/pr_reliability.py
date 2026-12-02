"""Precision-recall curves and score reliability of SMOLDER and persistence, from the
STORED national scores (the model is not run, nothing is chosen on the test year).

Sampling is that of evaluate_national.py / evaluate_persistence.py: every fire pixel
plus a random 1-in-500 sample of the other land pixels (NEG_FRAC = 0.002), each issue
day, the sample weighted back (weight 500) in every count.
  SMOLDER      one random stream default_rng(0) over the issue days in order, one
               draw per grid cell and day, as in evaluate_national.on_day
  persistence  default_rng([SEED, D]) per day, jitter first, then the negative draw,
               as in evaluate_persistence.one_day
If the national run of the paper also drew calibration-year numbers from the same
stream, the SMOLDER sample differs from the one of the paper's table by random
noise only; the AUC-PR printed here is checked against national_<year>.json and the
difference is reported (key check). EXTRA_SEEDS further negative samples of SMOLDER give the size of
that noise.

For both rankings and the year:
  pr             precision-recall curve (tie groups are one threshold step, as in
                 ap_auc), thinned to points at log-spaced recall, with the AUC-PR
  operating      the best-F2 threshold of THRESHOLDS_FROM (chosen on 2019) applied to the
                 sample: recall, precision, flagged share; next to the full-data values of
                 the adaptive_budget json of the same year
reliability      (SMOLDER) bins of the score by weighted rank from the top (the top 0.01 %,
                 0.01-0.03 %, ... 10-100 % of all land pixel-days): mean score, observed fraction
                 of pixels that burned in the next 3 days, pixels and fire pixels per bin

  SMOLDER_DATA=... CAUSAL_INPUTS=1 EVAL_YEAR=2019 SCORES=/p/causal_b_50ep_seed123_2019.npy \\
    THRESHOLDS_FROM=results/experiments/final/causal_b_50ep_seed123/adaptive_budget_2019.json \\
    NATIONAL=<national json of SMOLDER> NATIONAL_PERS=<national json of persistence> \\
    ADAPTIVE=<adaptive_budget json of this year> OUT=<json> OUT_NPZ=<npz> \\
    python -m smolder.evaluation.pr_reliability
CPU only.
"""
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from smolder.data.io import daily_cube, open_zarr_root
from smolder.evaluation.evaluate_national import NEG_FRAC, ap_auc, valid_days
from smolder.evaluation.evaluate_persistence import persistence_score

EVAL_YEAR = int(os.environ.get("EVAL_YEAR", 2019))
SCORES = os.environ["SCORES"]
OUT = os.environ["OUT"]
OUT_NPZ = os.environ["OUT_NPZ"]
WORKERS = int(os.environ.get("WORKERS", 16))
SEED = int(os.environ.get("SEED", 0))                   # persistence seed, as evaluate_persistence
EXTRA_SEEDS = int(os.environ.get("EXTRA_SEEDS", 4))
THR = json.load(open(os.environ["THRESHOLDS_FROM"]))["adaptive_best"]
TOP_EDGES = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0]    # fraction of all pixel-days from the top
N_CURVE = 3000
G = {}


# ---------------------------------------------------------------- helpers
def transform(name, s):
    """Score scale of adaptive_budget.py (thresholds are given on it)."""
    s = np.asarray(s, np.float64)
    if name == "persistence":
        return -np.log1p(-s)
    s = np.clip(s, 1e-7, 1 - 1e-7)
    return np.log(s / (1 - s))


def pr_curve(score, label, weight):
    """Recall and precision at the end of every tie group, highest score first (as ap_auc)."""
    label = np.asarray(label, bool)
    w = np.asarray(weight, np.float64)
    order = np.argsort(-score, kind="stable")
    s = score[order]
    tp = np.cumsum((w * label)[order])
    fp = np.cumsum((w * ~label)[order])
    last = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]
    tp, fp = tp[last], fp[last]
    rec, prec = tp / tp[-1], tp / (tp + fp)
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    return rec, prec, ap, s[last]


def thin(rec, prec, thr):
    idx = np.unique(np.r_[np.searchsorted(rec, np.geomspace(1e-5, 1.0, N_CURVE)).clip(0, rec.size - 1), rec.size - 1])
    return rec[idx], prec[idx], thr[idx]


def operating(name, s, y, w):
    """Recall, precision and flagged share of the best-F2 threshold of 2019 on the weighted sample."""
    flag = transform(name, s) >= THR[name]["f2"]["threshold"]
    tp = float(w[flag & y].sum())
    return dict(threshold=THR[name]["f2"]["threshold"], recall=tp / float(w[y].sum()),
                precision=tp / float(w[flag].sum()), flagged_share=float(w[flag].sum() / w.sum()))


def reliability(s, y, w):
    order = np.argsort(-s, kind="stable")
    s, y, w = s[order], y[order], w[order]
    cw = np.cumsum(w)
    tot = cw[-1]
    rows = []
    for lo, hi in zip(TOP_EDGES[:-1], TOP_EDGES[1:]):
        a = np.searchsorted(cw, lo * tot, side="right")
        b = np.searchsorted(cw, hi * tot, side="right") if hi < 1 else s.size
        if b <= a:
            continue
        ws, ys, ss = w[a:b], y[a:b], s[a:b]
        N = float(ws.sum()); k = float(ys.sum())             # fire pixels all have weight 1
        p = k / N
        z = 1.96                                             # Wilson interval on the k fire pixels
        den = 1 + z * z / N
        c = (p + z * z / (2 * N)) / den
        h = z * np.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / den
        rows.append(dict(top_from=lo, top_to=hi, mean_score=float(np.sum(ss * ws) / N), score_min=float(ss.min()),
                         score_max=float(ss.max()), pixels=N, fire_pixels=int(k), observed_fraction=p,
                         ci95_low=float(c - h), ci95_high=float(c + h)))
    return rows


# ---------------------------------------------------------------- samples
def smolder_sample(seed):
    g = open_zarr_root(daily_cube(EVAL_YEAR))
    land = np.asarray(g["landmask"][...]) > 0
    yarr = g["y_fire_3d"]
    sc = np.load(SCORES, mmap_mode="r")
    days = np.load(SCORES + ".days.npy")
    assert sc.shape == (len(days), int(land.sum())), (sc.shape, len(days), int(land.sum()))
    rng = np.random.default_rng(seed)
    S, Y = [], []
    for i, D in enumerate(days):
        y = (np.asarray(yarr[int(D)]) > 0) & land
        neg = land & ~y & (rng.random(land.shape) < NEG_FRAC)
        keep = (y | neg)[land]
        S.append(np.asarray(sc[i], np.float32)[keep]); Y.append(y[land][keep])
    s, y = np.concatenate(S), np.concatenate(Y)
    return s, y, np.where(y, 1.0, 1.0 / NEG_FRAC), [int(d) for d in days]


def _init():
    g = open_zarr_root(daily_cube(EVAL_YEAR))
    G["y"] = g["y_fire_3d"]
    G["land"] = np.asarray(g["landmask"][...]) > 0


def pers_day(D):
    land = G["land"]
    rng = np.random.default_rng([SEED, D])
    y = (np.asarray(G["y"][D]) > 0) & land
    recent = (np.asarray(G["y"][D - 3]) > 0) & land
    score, _ = persistence_score(recent, rng)
    keep = y | (land & ~y & (rng.random(land.shape) < NEG_FRAC))
    return score[keep], y[keep]


def persistence_sample(days):
    t0 = time.time()
    with Pool(WORKERS, initializer=_init) as pool:
        res = []
        for i, r in enumerate(pool.imap(pers_day, days), 1):
            res.append(r)
            if i % 50 == 0:
                print(f"  persistence {i}/{len(days)} days, {(time.time() - t0) / i:.1f} s/day", flush=True)
    s = np.concatenate([r[0] for r in res]); y = np.concatenate([r[1] for r in res])
    return s, y, np.where(y, 1.0, 1.0 / NEG_FRAC)


# ---------------------------------------------------------------- main
def main():
    t0 = time.time()
    ref_days = valid_days(EVAL_YEAR, 1)[0]
    s_s, y_s, w_s, days = smolder_sample(0)
    assert days == [int(d) for d in ref_days], "stored scores and valid_days differ"
    print(f"[pr] SMOLDER {EVAL_YEAR}: {len(days)} days, {s_s.size:,} sampled pixels, {int(y_s.sum()):,} fire "
          f"({time.time() - t0:.0f} s)", flush=True)
    s_p, y_p, w_p = persistence_sample(days)
    print(f"[pr] persistence: {s_p.size:,} sampled pixels, {int(y_p.sum()):,} fire ({time.time() - t0:.0f} s)", flush=True)

    out = dict(eval_year=EVAL_YEAR, n_days=len(days), neg_sample_frac=NEG_FRAC, scores=SCORES,
               thresholds_from=os.environ["THRESHOLDS_FROM"], rankings={})
    arrays = {}
    adaptive = json.load(open(os.environ["ADAPTIVE"]))["adaptive_best"]
    nat = {"SMOLDER": json.load(open(os.environ["NATIONAL"])), "persistence": json.load(open(os.environ["NATIONAL_PERS"]))}
    for name, (s, y, w) in {"SMOLDER": (s_s, y_s, w_s), "persistence": (s_p, y_p, w_p)}.items():
        rec, prec, ap, thr = pr_curve(s, y, w)
        ap_chk, auc_chk = ap_auc(s, y, w)
        base = float(w[y].sum() / w.sum())
        op = operating(name, s, y, w)
        full = adaptive[name]["f2"]
        out["rankings"][name] = dict(
            auc_pr=ap, auc_pr_ap_auc=ap_chk, roc_auc=auc_chk, base_rate=base,
            fire_px_sampled=int(y.sum()), pixels_weighted=float(w.sum()),
            operating_sample=op,
            operating_full_data=dict(recall=full["recall"], precision=full["precision"], f2=full["f2"],
                                     mean_share=full["mean_share"]),
            check=dict(auc_pr_in_national_json=nat[name]["pooled_auc_pr"],
                       difference=ap - nat[name]["pooled_auc_pr"], base_rate_in_national_json=nat[name]["base_rate"]))
        r, p, t = thin(rec, prec, thr)
        arrays[f"{name}_recall"], arrays[f"{name}_precision"], arrays[f"{name}_threshold"] = r, p, t
        print(f"[pr] {name}: AUC-PR {ap:.5f} (ap_auc {ap_chk:.5f}, national json {nat[name]['pooled_auc_pr']:.5f}), "
              f"base rate {base:.6f}; best-F2 point of 2019: recall {op['recall']:.4f} precision {op['precision']:.4f} "
              f"(full data {full['recall']:.4f} / {full['precision']:.4f})", flush=True)
    out["reliability_SMOLDER"] = reliability(s_s, y_s, w_s)

    # run-to-run noise of the negative sample (SMOLDER only)
    extra = []
    for sd in range(1, EXTRA_SEEDS + 1):
        s2, y2, w2, _ = smolder_sample(sd)
        extra.append(dict(seed=sd, auc_pr=ap_auc(s2, y2, w2)[0]))
        print(f"[pr] SMOLDER negative sample seed {sd}: AUC-PR {extra[-1]['auc_pr']:.5f}", flush=True)
    if extra:
        v = [e["auc_pr"] for e in extra] + [out["rankings"]["SMOLDER"]["auc_pr"]]
        out["sampling_noise_SMOLDER"] = dict(runs=extra, min=float(min(v)), max=float(max(v)), sd=float(np.std(v, ddof=1)))

    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1, default=float)
    os.makedirs(os.path.dirname(os.path.abspath(OUT_NPZ)), exist_ok=True)
    np.savez_compressed(OUT_NPZ, **arrays)
    print(f"wrote {OUT} and {OUT_NPZ} ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
