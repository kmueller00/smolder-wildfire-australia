"""The ensemble of ConvLSTM, XGBoost and the U-Net: the mean of the three ranks of a pixel and day.

The rank of a score is the share of the weighted 2019 evaluation sample that has a lower score of the same model, read
from the fixed map in ensemble_rankmean_map_2019.json (quantiles of the 2019 sample, knots dense in the upper tail).
The map is fitted on 2019 only and applied unchanged to every other score, so nothing is chosen on 2020. The ensemble
value lies between 0 and 1; it ranks pixels and is not a probability. Scores enter as logits (ConvLSTM, U-Net) and as the
raw margin (XGBoost). Persistence is not part of the ensemble (it lowered the AUC-PR of 2019 from 0.2236 to 0.2050).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_MAP = json.load(open(os.path.join(HERE, "ensemble_rankmean_map_2019.json")))
Q = np.asarray(_MAP["q"], np.float64)
KNOTS = {k: np.asarray(v, np.float64) for k, v in _MAP["knots"].items()}
NAMES = {"ConvLSTM": "SMOLDER", "XGBoost": "trees all inputs tuned", "U-Net": "U-Net extra inputs"}     # keys of the map


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def rank_mean(convlstm_logit, xgboost_margin, unet_logit):
    z = {"ConvLSTM": convlstm_logit, "XGBoost": xgboost_margin, "U-Net": unet_logit}
    return np.mean([np.interp(np.asarray(z[k], np.float64), KNOTS[NAMES[k]], Q) for k in NAMES], axis=0)


def from_probabilities(convlstm_prob, xgboost_margin, unet_prob):
    return rank_mean(logit(convlstm_prob), xgboost_margin, logit(unet_prob))
