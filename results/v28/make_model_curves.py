"""Fire caught against the share of land flagged, and the catch by distance to recent fire, for the three rankings.

The figures of the README show ConvLSTM, XGBoost and persistence side by side. The ConvLSTM and persistence curves of
the paper are computed on the full national grid (results/experiments/.../fine_bands_area_2020.json). XGBoost was
scored on the weighted evaluation sample (all fire pixels, 1 in 500 other land pixels, weights make it unbiased), so
the three rankings are all computed here from that sample, and the ConvLSTM and persistence values are checked against
the stored national values.

  curve        one threshold for all days: share of land flagged against share of fire caught, 2020
  operating    the threshold that maximises F2 on 2019 (pooled over all days), applied unchanged to 2020:
               share of land flagged, share of all fire caught, and the catch in eight distance bands
  check        the same quantities from the stored national run (ConvLSTM and persistence), for comparison

Reads the stored evaluation samples of the cluster run (XGB_OPTUNA, not part of the repository) and
fine_bands_area_2020.json; writes model_curves_2020.json next to this file.
"""
import csv
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score

import ensemble_sample
import unet_sample

D = os.environ.get("XGB_OPTUNA", "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/xgb_optuna")
HERE = os.path.dirname(os.path.abspath(__file__))
STORED = os.path.join(HERE, "..", "experiments", "smolder", "causal_b_50ep_seed123", "test_2020",
                      "fine_bands_area_2020.json")
OUT = os.path.join(HERE, "model_curves_2020.json")
MODELS = ("persistence", "ConvLSTM", "XGBoost", "U-Net", "Ensemble")
EDGES = (0, 1, 2, 3, 5, 10, 25)                                       # pixels (1 pixel = 1 km)
BANDS = ["0 km", "up to 1 km", "1 to 2 km", "2 to 3 km", "3 to 5 km", "5 to 10 km", "10 to 25 km", "more than 25 km"]
GROUPS = {"within 2 km": slice(0, 3), "2 to 5 km": slice(3, 5), "more than 5 km": slice(5, 8)}


def load(year):
    d = D if year == 2019 else os.path.join(D, "year2020")
    m = np.load(os.path.join(d, "eval_meta.npz"))
    s = np.load(os.path.join(d, "eval_scores.npz"))
    score = {"persistence": np.round(m["persistence"].astype(np.float64), 3),     # removes the 1e-5 tie breaker
             "ConvLSTM": m["smolder"].astype(np.float64),
             "XGBoost": s["XGBoost_all_inputs"].astype(np.float64),
             "U-Net": unet_sample.sample_scores(year, m["day"].astype(np.int64), m["pixel"].astype(np.int64))}
    score["Ensemble"] = ensemble_sample.from_probabilities(score["ConvLSTM"], score["XGBoost"], score["U-Net"])
    return (score, m["y"].astype(np.float64), m["weight"].astype(np.float64), m["dist_px"].astype(np.float64),
            m["day"].astype(np.int64))


def band_of(dist):
    """0: no distance (fire on days D-2 to D at the pixel), then (0,1], (1,2], (2,3], (3,5], (5,10], (10,25], > 25."""
    b = np.zeros(len(dist), np.int8)
    b[dist > 0] = 1
    for k, e in enumerate(EDGES[1:], start=2):
        b[dist > e] = k
    return b


def ranking_curve(score, y, w):
    """Share of land flagged and share of fire caught for every distinct threshold (ties flagged together)."""
    order = np.argsort(-score, kind="stable")
    s, ww, fy = score[order], w[order], (w * y)[order]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    cw, cf = np.cumsum(ww)[last], np.cumsum(fy)[last]
    return s[last], cw / w.sum(), cf / (w * y).sum(), cf / cw


def best_f2(score, y, w):
    thr, share, recall, prec = ranking_curve(score, y, w)
    f2 = 5 * prec * recall / (4 * prec + recall)
    k = int(np.nanargmax(f2))
    return float(thr[k]), float(f2[k])


def operating(score, y, w, dist, thr):
    flag = score >= thr
    band = band_of(dist)
    fire = w * y
    share_fire = np.array([fire[band == k].sum() for k in range(8)]) / fire.sum()
    caught = np.array([fire[(band == k) & flag].sum() for k in range(8)]) / np.maximum(
        np.array([fire[band == k].sum() for k in range(8)]), 1e-30)
    got = share_fire * caught
    return {"share_flagged": float(w[flag].sum() / w.sum()), "recall_all": float(got.sum()),
            "precision": float(fire[flag].sum() / w[flag].sum()),
            "recall_by_band": [float(v) for v in caught], "caught_by_group": {k: float(got[g].sum()) for k, g in GROUPS.items()},
            "fire_share_by_band": [float(v) for v in share_fire],
            "fire_share_by_group": {k: float(share_fire[g].sum()) for k, g in GROUPS.items()}}


GRID_K = np.logspace(np.log10(0.0002), np.log10(0.3), 60)             # share of land flagged (fraction)
REL_EDGES = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)             # rank bins of the reliability figure
DAILY_CSV = os.path.join(HERE, "..", "national_2020_daily.csv")


def daily_fixed(score, y, w, day, grid):
    """Flag the same share of land every day. Pooled share of fire caught, false alarms per fire pixel caught and the
    mean over days of the lift over a random flagging (daily recall divided by the share flagged)."""
    order = np.lexsort((-score, day))
    d_s, sc, ws, fy = day[order], score[order], w[order], (w * y)[order]
    starts = np.r_[0, np.nonzero(np.diff(d_s))[0] + 1]
    ends = np.r_[starts[1:], len(d_s)]
    tp, fa, fire, lifts = np.zeros(len(grid)), np.zeros(len(grid)), 0.0, []
    for a, b in zip(starts, ends):
        s, cw, cf = sc[a:b], np.cumsum(ws[a:b]), np.cumsum(fy[a:b])
        last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
        share, cum = np.r_[0.0, cw[last] / cw[-1]], np.r_[0.0, cf[last]]
        got = np.interp(grid, share, cum)
        tp += got
        fa += grid * cw[-1] - got
        fire += cf[-1]
        if cf[-1] > 0:
            lifts.append(got / cf[-1] / grid)
    return {"recall": (tp / fire).tolist(), "fp_per_tp": (fa / tp).tolist(), "lift": np.mean(lifts, axis=0).tolist()}


def daily_ap(score, y, w, day):
    out = []
    for k in np.unique(day):
        sel = day == k
        out.append(float(average_precision_score(y[sel], score[sel], sample_weight=w[sel])) if y[sel].sum() > 0 else None)
    return out


def reliability(prob, y, w):
    """Mean score and observed fire frequency in rank bins (top 0.01 %, 0.01 to 0.03 %, ..., 3 to 10 %, the rest)."""
    order = np.argsort(-prob, kind="stable")
    cw = np.cumsum(w[order]) / w.sum()
    bins = np.searchsorted(cw, np.array(REL_EDGES), side="left")
    cuts = np.r_[0, bins, len(prob)]
    ms, fb = [], []
    for a, b in zip(cuts[:-1], cuts[1:]):
        idx = order[a:b]
        ms.append(float((prob[idx] * w[idx]).sum() / w[idx].sum()))
        fb.append(float((y[idx] * w[idx]).sum() / w[idx].sum()))
    return {"mean_score": ms, "fraction_burned": fb}


def docs_data(s19, y19, w19, day19, s20, y20, w20, day20):
    """Curves of the figures of the documentation pages (budget curves, lift and daily AUC-PR, precision and recall,
    reliability), for the three rankings from the same 2020 sample."""
    days = np.unique(day20)
    by_day = {int(r["day"]): r["date"] for r in csv.DictReader(open(DAILY_CSV))}
    dates = [by_day.get(int(k)) for k in days]
    assert all(dates), "the daily table of the national run does not cover every day of the sample"
    out = {"grid_share": GRID_K.tolist(), "n_days": int(len(days)), "dates": dates, "fixed_daily": {}, "daily_ap": {},
           "one_threshold": {}, "reliability": {"rank_bin_edges": list(REL_EDGES), "2019": {}, "2020": {}},
           "base_rate_2020": float((w20 * y20).sum() / w20.sum())}
    for name in MODELS:
        out["fixed_daily"][name] = daily_fixed(s20[name], y20, w20, day20, GRID_K)
        out["daily_ap"][name] = daily_ap(s20[name], y20, w20, day20)
        thr, share, recall, prec = ranking_curve(s20[name], y20, w20)
        fp = (1 - prec) / prec
        out["one_threshold"][name] = {
            "share": [float(v) for v in GRID_K], "recall": [float(v) for v in np.interp(GRID_K, share, recall)],
            "fp_per_tp": [float(v) for v in np.interp(GRID_K, share, fp)],
            "area_for_50_percent": float(np.interp(0.5, recall, share)), "area_for_75_percent": float(np.interp(0.75, recall, share))}
        pr_share = np.logspace(np.log10(1e-4), np.log10(0.5), 200)
        pr_share = pr_share[pr_share >= share[0]]                       # no flagged pixel below the first threshold
        rc = np.interp(pr_share, share, recall)
        out.setdefault("pr", {})[name] = {"recall": [float(v) for v in rc],
                                          "precision": [float(v) for v in rc * out["base_rate_2020"] / pr_share]}
        if name not in ("persistence", "Ensemble"):                     # distances and ranks are not probabilities
            for yr, (s, yy, ww) in (("2019", (s19, y19, w19)), ("2020", (s20, y20, w20))):
                p = s[name] if name in ("ConvLSTM", "U-Net") else 1 / (1 + np.exp(-s[name]))
                out["reliability"][yr][name] = reliability(p, yy, ww)
        print("docs data:", name, flush=True)
    return out


def main():
    s19, y19, w19, d19, day19 = load(2019)
    s20, y20, w20, d20, day20 = load(2020)
    grid = np.logspace(np.log10(0.0001), np.log10(0.3), 400)            # share of land flagged (fraction)
    out = {"note": "weighted evaluation samples of the cluster run; thresholds from 2019 (best F2, pooled), applied to 2020",
           "bands": BANDS, "groups": list(GROUPS), "models": {}}
    for name in MODELS:
        thr, f2 = best_f2(s19[name], y19, w19)
        _, share, recall, _ = ranking_curve(s20[name], y20, w20)
        out["models"][name] = {"threshold_2019_best_f2": thr, "f2_2019": f2,
                               "curve_2020": {"share": [float(v) for v in grid],
                                              "recall": [float(v) for v in np.interp(grid, share, recall)]},
                               "operating_2020": operating(s20[name], y20, w20, d20, thr)}
        o = out["models"][name]["operating_2020"]
        print(f"{name}: threshold {thr:.5g}, flags {100 * o['share_flagged']:.4f} % of land, catches "
              f"{100 * o['recall_all']:.2f} % of the fire of 2020", flush=True)
    st = json.load(open(STORED))
    fb = st["fine_bands"]
    # ConvLSTM at the threshold of the stored national run (best F2 on the full 2019 grid), for comparison with the
    # sample optimum above: the F2 curve is flat near its maximum, so the two thresholds differ a little
    t_stored = float(1 / (1 + np.exp(-st["thresholds_f2"]["SMOLDER"])))   # the stored thresholds are logits
    out["models"]["ConvLSTM"]["operating_2020_at_stored_threshold"] = {
        "threshold": t_stored, **operating(s20["ConvLSTM"], y20, w20, d20, t_stored)}
    _, sh19, rc19, pr19 = ranking_curve(s19["ConvLSTM"], y19, w19)
    for name, thr in (("sample optimum", out["models"]["ConvLSTM"]["threshold_2019_best_f2"]), ("stored", t_stored)):
        flag = s19["ConvLSTM"] >= thr
        p = (w19 * y19)[flag].sum() / w19[flag].sum()
        r = (w19 * y19)[flag].sum() / (w19 * y19).sum()
        print(f"ConvLSTM 2019 at the {name} threshold {thr:.4f}: flags {100 * w19[flag].sum() / w19.sum():.4f} %, "
              f"recall {100 * r:.2f} %, F2 {5 * p * r / (4 * p + r):.4f}", flush=True)
    area = fb["SMOLDER"]["mean_share_flagged"]                         # equal area: the share the stored ConvLSTM flags
    for name in MODELS:
        c = out["models"][name]["curve_2020"]
        out["models"][name]["recall_2020_at_equal_area"] = {"share": area, "recall": float(np.interp(area, c["share"], c["recall"]))}
        print(f"{name}: at {100 * area:.4f} % of land flagged it catches {100 * out['models'][name]['recall_2020_at_equal_area']['recall']:.2f} %", flush=True)
    chk = {"fire_share_stored": fb["fire_share"], "fire_share_sample": out["models"]["XGBoost"]["operating_2020"]["fire_share_by_band"],
           "stored_threshold_2019_logit": st["thresholds_f2"]}
    for sname, name in (("persistence", "persistence"), ("SMOLDER", "ConvLSTM")):
        o = out["models"][name]["operating_2020"]
        chk[name] = {"stored": {"mean_share_flagged": fb[sname]["mean_share_flagged"], "recall_all": fb[sname]["recall_all"],
                                "recall_by_band": fb[sname]["recall"]},
                     "sample": {"mean_share_flagged": o["share_flagged"], "recall_all": o["recall_all"],
                                "recall_by_band": o["recall_by_band"]}}
        print(f"check {name}: stored flags {100 * fb[sname]['mean_share_flagged']:.4f} % catches {100 * fb[sname]['recall_all']:.2f} %; "
              f"sample flags {100 * o['share_flagged']:.4f} % catches {100 * o['recall_all']:.2f} %", flush=True)
    print("fire share by band, stored :", np.round(fb["fire_share"], 4))
    print("fire share by band, sample :", np.round(chk["fire_share_sample"], 4))
    out["check"] = chk
    out["docs"] = docs_data(s19, y19, w19, day19, s20, y20, w20, day20)
    json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
