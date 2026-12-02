"""Distances between the map colours of fig_events_*_2020_v2 as seen with normal vision, deuteranopia
and protanopia (Machado et al. 2009 simulation, severity 1; CIEDE2000). Writes
results/experiments/smolder/causal_b_50ep_seed123/test_2020/event_map_colours_cvd.json."""
import itertools
import json
import os

import numpy as np

from make_event_maps import FALSE, HIT, LAND, MISS, RECENT

M_DEUT = np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])
M_PROT = np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]])
M_TRIT = np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]])

def h2rgb(h): h = h.lstrip('#'); return np.array([int(h[i:i+2], 16) for i in (0, 2, 4)]) / 255.
def lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def delin(c): c = np.clip(c, 0, 1); return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
def sim(rgb, M): return delin(M @ lin(rgb))
def lab(rgb):
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = M @ lin(rgb) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])
def de2000(l1, l2):
    L1, a1, b1 = l1; L2, a2, b2 = l2
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2); Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360; h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dL = L2 - L1; dC = C2p - C1p
    dh = h2p - h1p
    if C1p * C2p == 0: dh = 0
    elif dh > 180: dh -= 360
    elif dh < -180: dh += 360
    dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lbp = (L1 + L2) / 2; Cbp = (C1p + C2p) / 2
    if C1p * C2p == 0: hbp = h1p + h2p
    elif abs(h1p - h2p) <= 180: hbp = (h1p + h2p) / 2
    elif h1p + h2p < 360: hbp = (h1p + h2p + 360) / 2
    else: hbp = (h1p + h2p - 360) / 2
    T = 1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp)) + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63))
    dth = 30 * np.exp(-((hbp - 275) / 25) ** 2)
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2); Sc = 1 + 0.045 * Cbp; Sh = 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dL / Sl) ** 2 + (dC / Sc) ** 2 + (dH / Sh) ** 2 + Rt * (dC / Sc) * (dH / Sh))


HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results", "experiments", "smolder", "causal_b_50ep_seed123", "test_2020",
                   "event_map_colours_cvd.json")


def distances(cols):
    names = list(cols)
    res = {}
    for tag, M in (("normal vision", None), ("deuteranopia", M_DEUT), ("protanopia", M_PROT)):
        labs = {n: lab(h2rgb(c) if M is None else sim(h2rgb(c), M)) for n, c in cols.items()}
        pairs = {f"{a} vs {b}": round(float(de2000(labs[a], labs[b])), 1) for a, b in itertools.combinations(names, 2)}
        res[tag] = dict(pairs=pairs, minimum=min(pairs.values()))
    return res


if __name__ == "__main__":
    used = dict(caught=HIT, missed=MISS, flagged_no_fire=FALSE, fire_before=RECENT, land=LAND)
    first = dict(caught="#1FA34A", missed="#D62728", flagged_no_fire="#F28E2B", fire_before=RECENT, land=LAND)
    out = dict(method="Machado et al. 2009 simulation, severity 1, CIEDE2000", used=dict(colours=used, **distances(used)),
               first_suggestion=dict(colours=first, **distances(first)))
    json.dump(out, open(OUT, "w"), indent=1)
    for k in ("used", "first_suggestion"):
        d = out[k]
        print(k, {t: (d[t]["pairs"]["caught vs missed"], d[t]["minimum"]) for t in ("normal vision", "deuteranopia", "protanopia")})
    print("wrote", OUT)
