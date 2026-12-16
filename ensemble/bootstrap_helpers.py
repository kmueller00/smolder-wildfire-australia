"""Sample metrics and the 7 day moving block bootstrap, shared by the two comparison scripts of this folder.

The functions are copied unchanged from the script of the cluster run that built the XGBoost result files.
"""
import os

import numpy as np

F = os.environ.get("SMOLDER_DATA", "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet")

N_BOOT = 4000
BLOCK_LEN = 7
BOOT_SEED = 0
WORKERS = int(os.environ.get("WORKERS", 36))

BANDS = [
    ("0 px", -1, 0.0), ("up to 1", 0.0, 1.0), ("1-2", 1.0, 2.0),
    ("2-3", 2.0, 3.0), ("3-5", 3.0, 5.0), ("5-10", 5.0, 10.0),
    ("10-25", 10.0, 25.0), ("> 25", 25.0, np.inf),
]
GROUPS = {
    "within 2 px": (-1, 2.0),
    "2-5 px": (2.0, 5.0),
    "more than 5 px": (5.0, np.inf),
}
SAMPLE_DESC = (
    "all fire pixels plus 1 in 500 other land pixels, weighted back "
    "(weight 1 on fire pixels, 500 on sampled non-fire land pixels)"
)


def ap_auc(score, label, weight=None):
    score = np.asarray(score, np.float64)
    label = np.asarray(label, bool)
    w = np.ones_like(score) if weight is None else np.asarray(weight, np.float64)
    pos_w = w * label
    neg_w = w * ~label
    P, N = pos_w.sum(), neg_w.sum()
    if P == 0 or N == 0:
        return np.nan, np.nan
    order = np.argsort(-score, kind="stable")
    s = score[order]
    tp = np.cumsum(pos_w[order])
    fp = np.cumsum(neg_w[order])
    last = np.r_[np.nonzero(np.diff(s))[0], s.size - 1]
    tp, fp = tp[last], fp[last]
    prec = tp / (tp + fp)
    rec = tp / P
    ap = float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
    fpr = np.r_[0.0, fp / N]
    tpr = np.r_[0.0, rec]
    auc = float(np.trapz(tpr, fpr))
    return ap, auc


class Ranked:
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
    groups = {
        n: float(100 * fire_f[(fire_d > lo) & (fire_d <= hi)].sum() / fire_d.size)
        for n, (lo, hi) in GROUPS.items()
    }
    return dict(
        threshold=float(thr),
        recall=float(rec),
        precision=float(prec),
        flagged_share=float((tp + fp) / w.sum()),
        fp_per_tp=float(fp / tp),
        f2=float(5 * prec * rec / (4 * prec + rec)),
        recall_by_distance=bands,
        caught_percent_of_all_fire_by_group=groups,
    )


def logit(p):
    c = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(c / (1 - c))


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
