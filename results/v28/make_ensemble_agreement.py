"""Why the ensemble ranks better: how much the ConvLSTM, XGBoost and the U-Net agree.

On the weighted evaluation samples (all fire pixels, 1 in 500 other land pixels, weights make it unbiased) of 2019 and
2020, with the thresholds of 2019 (best F2, model_curves_2020.json):
  rank_correlation   Spearman correlation of the three scores, among the fire pixels and among all land pixels
  fire_by_votes      share of the fire that 0, 1, 2 or 3 of the three models flag
  false_alarms_by_votes   the same for the flagged pixels that do not burn (weighted), i.e. how often a false alarm is shared
  unique_fire        share of all fire that only one model flags, per model
  ensemble           what the ensemble flags among those groups
Reads the stored evaluation samples (not part of the repository); writes ensemble_agreement.json next to this script.
"""
import json
import os

import numpy as np
from scipy.stats import rankdata

import make_model_curves as M

HERE = os.path.dirname(os.path.abspath(__file__))
THREE = ("ConvLSTM", "XGBoost", "U-Net")


def wspear(a, b, w):
    ra, rb = rankdata(a), rankdata(b)
    ma, mb = np.average(ra, weights=w), np.average(rb, weights=w)
    c = np.average((ra - ma) * (rb - mb), weights=w)
    return float(c / np.sqrt(np.average((ra - ma) ** 2, weights=w) * np.average((rb - mb) ** 2, weights=w)))


def main():
    thr = {k: v["threshold_2019_best_f2"] for k, v in json.load(open(os.path.join(HERE, "model_curves_2020.json")))["models"].items()}
    out = {}
    for year in (2019, 2020):
        s, y, w, _, _ = M.load(year)
        y = y > 0
        flag = {k: s[k] >= thr[k] for k in THREE + ("Ensemble",)}
        votes = sum(flag[k].astype(int) for k in THREE)
        r = {"rank_correlation": {}, "fire_by_votes": {}, "false_alarms_by_votes": {}, "unique_fire": {}, "ensemble": {}}
        sub = np.random.default_rng(0).random(len(y)) < 0.25                              # the correlation on a quarter of the rows
        for a in range(3):
            for b in range(a + 1, 3):
                r["rank_correlation"][f"{THREE[a]} and {THREE[b]}"] = {
                    "fire_pixels": wspear(s[THREE[a]][y], s[THREE[b]][y], w[y]),
                    "all_land": wspear(s[THREE[a]][sub], s[THREE[b]][sub], w[sub])}
        wf, wn = w[y].sum(), None
        for v in range(4):
            sel = votes == v
            r["fire_by_votes"][str(v)] = float(w[y & sel].sum() / wf)
            r["ensemble"][f"fire_flagged_when_{v}_flag"] = float(w[y & sel & flag["Ensemble"]].sum() / max(w[y & sel].sum(), 1e-30))
        fa = (~y) & (votes >= 1)
        wfa = w[fa].sum()
        for v in range(1, 4):
            r["false_alarms_by_votes"][str(v)] = float(w[fa & (votes == v)].sum() / wfa)
            r["ensemble"][f"false_alarms_flagged_when_{v}_flag"] = float(w[fa & (votes == v) & flag["Ensemble"]].sum() / max(w[fa & (votes == v)].sum(), 1e-30))
        for k in THREE:
            others = sum(flag[o].astype(int) for o in THREE if o != k)
            r["unique_fire"][k] = float(w[y & flag[k] & (others == 0)].sum() / wf)
        r["flagged_pixels_share_of_land"] = {k: float(w[flag[k]].sum() / w.sum()) for k in THREE + ("Ensemble",)}
        r["fire_caught"] = {k: float(w[y & flag[k]].sum() / wf) for k in THREE + ("Ensemble",)}
        r["fire_caught_by_any_model"] = float(w[y & (votes >= 1)].sum() / wf)
        r["false_alarm_weight_share_flagged_by_all_three_of_any"] = float(w[(~y) & (votes == 3)].sum() / wfa)
        out[str(year)] = r
        print(year, json.dumps(r, indent=1), flush=True)
    json.dump(out, open(os.path.join(HERE, "ensemble_agreement.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
