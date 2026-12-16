"""Score limits of the risk classes (top 0.05, 0.1, 0.3, 1 and 3 % of all land and days of 2019).

The classes of the event figure and of the animation are ranks: each model ranks all land and days of 2019 (the
weighted national evaluation sample), and the score at which the top 0.05, 0.1, 0.3, 1 and 3 % end is the limit of a
class. The limits are fixed on 2019 and applied unchanged to 2020. Class = number of limits that a score reaches
(5 = highest ... 0 = low, the other 97 %).

  SMOLDER      score = logit(probability), the probability clipped to [1e-7, 1 - 1e-7]
  persistence  score = - distance in pixels to the fire of days D-2 to D (comparison: score >= limit - 1e-4,
               because persistence fills whole distance rings)
  XGBoost      score = margin (raw output of the tuned model)

Check: the classes of the two event windows (stored probabilities and fire of the 3 days before) are compared with
event_risk_2020.npz, which was made from the same limits. SMOLDER agrees on every pixel; persistence agrees except
at pixels whose nearest fire lies outside the window (the stored distances use the whole grid).

Reads the stored evaluation sample of the cluster run (XGB_OPTUNA), writes risk_class_limits_2019.json next to this file.
"""
import json
import os

import numpy as np
from scipy.ndimage import distance_transform_edt

import ensemble_sample
import unet_sample

D = os.environ.get("XGB_OPTUNA", "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/xgb_optuna")
HERE = os.path.dirname(os.path.abspath(__file__))
LEVELS = (0.0005, 0.001, 0.003, 0.01, 0.03)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def classes(score, limits, slack=0.0):
    return np.sum([score >= t - slack for t in limits], axis=0).astype(np.int8)


def main():
    m = np.load(os.path.join(D, "eval_meta.npz"))
    s = np.load(os.path.join(D, "eval_scores.npz"))
    w = m["weight"].astype(np.float64)
    sample = {"persistence": m["persistence"].astype(np.float64), "SMOLDER": logit(m["smolder"]),
              "XGBoost": s["XGBoost_all_inputs"].astype(np.float64),
              "U-Net": logit(unet_sample.sample_scores(2019, m["day"].astype(np.int64), m["pixel"].astype(np.int64)))}
    sample["Ensemble"] = ensemble_sample.rank_mean(sample["SMOLDER"], sample["XGBoost"], sample["U-Net"])
    limits = {}
    for name, sc in sample.items():
        order = np.argsort(-sc, kind="stable")
        area = np.cumsum(w[order]) / w.sum()
        limits[name] = [float(sc[order][np.searchsorted(area, q)]) for q in LEVELS]
        print(name, limits[name], flush=True)
    out = {
        "year": 2019, "levels_percent": [100 * q for q in LEVELS],
        "classes": "class = number of limits that the score reaches: 5 highest (top 0.05 %), 4 very high, 3 high, 2 raised, 1 slightly raised, 0 low (the other 97 %)",
        "SMOLDER": {"limits_logit": limits["SMOLDER"],
                    "limits_probability": [float(1 / (1 + np.exp(-v))) for v in limits["SMOLDER"]],
                    "score": "logit(p) with p clipped to [1e-7, 1 - 1e-7]; the stored 2020 scores are probabilities"},
        "persistence": {"limits_score": limits["persistence"],
                        "score": "- distance in pixels to the fire of days D-2 to D (scipy distance_transform_edt of the not burned pixels); "
                                 "class = number of limits with score >= limit - 1e-4"},
        "XGBoost": {"limits_margin": limits["XGBoost"], "score": "raw margin of the tuned model"},
        "U-Net": {"limits_logit": limits["U-Net"], "limits_probability": [float(1 / (1 + np.exp(-v))) for v in limits["U-Net"]],
                  "score": "logit(p) of the U-Net probability, as for SMOLDER"},
        "Ensemble": {"limits_rank": limits["Ensemble"],
                     "score": "mean of the three ranks of ConvLSTM, XGBoost and U-Net (ensemble_rankmean_map_2019.json), between 0 and 1"},
    }
    json.dump(out, open(os.path.join(HERE, "risk_class_limits_2019.json"), "w"), indent=1)

    # check against the event figure
    ev = np.load(os.path.join(HERE, "..", "..", "figures", "data", "event_maps_2020_final.npz"))
    risk = np.load(os.path.join(HERE, "event_risk_2020.npz"))
    for key in ("well0", "poorly2"):
        land = risk[key + "_land"]
        c_s = classes(logit(ev[key + "_prob"]), limits["SMOLDER"])
        dist = distance_transform_edt(~risk[key + "_recent"]) if risk[key + "_recent"].any() else np.full(land.shape, 1e9)
        c_p = classes(-dist, limits["persistence"], 1e-4)
        for name, c in (("SMOLDER", c_s), ("persistence", c_p)):
            stored = risk[f"{key}_{name}"]
            diff = int(np.sum((c != stored) & land))
            print(f"check {key} {name}: {diff} of {int(land.sum())} land pixels differ", flush=True)
            if name == "SMOLDER":
                assert diff == 0, (key, name, diff)
            else:   # the stored distances come from the whole grid, the window sees only fire inside it: stored >= window
                assert np.all(stored[land] >= c[land]) and diff < 0.01 * land.sum(), (key, name, diff)
    print("wrote risk_class_limits_2019.json")


if __name__ == "__main__":
    main()
