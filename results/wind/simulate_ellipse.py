"""Does the detection based metric give a negative downwind alignment for ideal head fire spread?

A fire is lit at a point and spreads as a growing ellipse in steady wind (towards +x): head rate Rh, length to
breadth ratio LBR (grass model LBR = 1.1 U^0.464 for U in km/h, 1 below 5), backing ratio (1 - e) / (1 + e) with
e = sqrt(1 - 1/LBR^2). The arrival time of every 1 km pixel is exact (quadratic, see t_arrival). Two ways to
define 'recent' and 'new':

  detections:  a pixel is detected at an overpass (01:30 and 13:30 local) if it is burning, i.e. it arrived
               within the last tau hours; recent = days D-2..D, new = days D+1..D+3 (not in recent)
  burned area: recent = burned by the end of day D, new = burned during days D+1..D+3

Metric as in the check on real data: pixels 1 to 15 km from the nearest recent pixel, cos of the angle between the
wind and the direction from that nearest recent pixel to the pixel (+1 downwind, -1 upwind), mean over the new pixels.
Also the share downwind, the mean over all ring pixels (should be about 0) and the share of new pixels inside the ring.
"""
import itertools, json
import numpy as np
from scipy import ndimage

HALF = 700                       # km, half size of the grid
N = 2 * HALF + 1
OVERPASS = (1.5, 13.5)           # local hours
BANDS = [(1, 2), (3, 5), (6, 10), (11, 15)]
yy, xx = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
S, P = xx.astype(np.float64), (-yy).astype(np.float64)       # s along the wind (+x), p across


def lbr_of(U):
    return 1.0 if U < 5 else 1.1 * U ** 0.464


def t_arrival(Rh, LBR):
    e = np.sqrt(max(1 - 1 / LBR ** 2, 0.0))
    Rb = Rh * (1 - e) / (1 + e)
    c = (Rh - Rb) / 2
    q = Rh * Rb
    return (-S * c + np.sqrt((S * c) ** 2 + q * (S ** 2 + (LBR * P) ** 2))) / q, Rb


def metric(recent, new, lo=1, hi=15):
    d, (ir, ic) = ndimage.distance_transform_edt(~recent, return_indices=True)
    dx = (np.arange(N)[None, :] - ic).astype(np.float64)
    dd = np.maximum(d, 1e-9)
    cos = dx / dd                                     # wind towards +x, direction from nearest recent pixel
    out = {}
    ring = ~recent & (d >= lo) & (d <= hi)
    out["n_new_ring"] = int((ring & new).sum()); out["n_new_all"] = int((new & ~recent).sum())
    out["mean_cos_new"] = float(cos[ring & new].mean()) if (ring & new).any() else None
    out["share_downwind_new"] = float((cos[ring & new] > 0).mean()) if (ring & new).any() else None
    out["mean_cos_all_ring"] = float(cos[ring].mean()) if ring.any() else None
    far = ~recent & (d >= lo) & (d <= 200) & new
    out["mean_cos_new_1to200"] = float(cos[far].mean()) if far.any() else None
    for b0, b1 in BANDS:
        m = ~recent & (d >= b0) & (d <= b1) & new
        out[f"mean_cos_new_{b0}-{b1}"] = float(cos[m].mean()) if m.any() else None
    return out


res = []
for Rh, U, tau in itertools.product((0.25, 0.5, 1.0, 2.0, 4.0), (5, 10, 20), (3.0, 12.0)):
    LBR = lbr_of(U)
    T, Rb = t_arrival(Rh, LBR)
    for D in (2, 3, 4):
        det = {}
        for day in range(D - 2, D + 4):
            m = np.zeros((N, N), bool)
            for h in OVERPASS:
                to = 24 * day + h
                m |= (T <= to) & (T > to - tau)
            det[day] = m
        rec = np.logical_or.reduce([det[d] for d in (D - 2, D, D - 1)])
        new = np.logical_or.reduce([det[d] for d in (D + 1, D + 2, D + 3)]) & ~rec
        r1 = metric(rec, new)
        t_end = 24 * (D + 1)
        rec_b = T <= t_end
        new_b = (T > t_end) & (T <= t_end + 72)
        r2 = metric(rec_b, new_b)
        res.append(dict(Rh=Rh, U=U, LBR=round(LBR, 2), back_ratio=round(Rb / Rh, 3), tau=tau, D=D, detections=r1, burned_area=r2))
    print("done", Rh, U, tau, flush=True)

json.dump(res, open("/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/gains/wind_check/simulation.json", "w"), indent=1)


def avg(key, sub, **flt):
    v = [r[sub][key] for r in res if all(r[k] == val for k, val in flt.items()) and r[sub][key] is not None]
    return np.mean(v) if v else float("nan")


print("\nmean cos of new pixels in the 1 to 15 km ring (mean over D = 2, 3, 4); detections / burned area")
print("Rh km/h   tau=3h: U5      U10     U20   | tau=12h: U5     U10     U20")
for Rh in (0.25, 0.5, 1.0, 2.0, 4.0):
    row = []
    for tau in (3.0, 12.0):
        for U in (5, 10, 20):
            row.append(f"{avg('mean_cos_new','detections',Rh=Rh,U=U,tau=tau):+.2f}/{avg('mean_cos_new','burned_area',Rh=Rh,U=U,tau=tau):+.2f}")
    print(f"{Rh:5.2f}   " + "  ".join(row))
print("\nshare of new pixels inside the 15 km ring (detections), and mean cos by band (U=10, tau=3 h)")
for Rh in (0.25, 0.5, 1.0, 2.0, 4.0):
    rr = [r for r in res if r["Rh"] == Rh and r["U"] == 10 and r["tau"] == 3.0]
    share = np.mean([r["detections"]["n_new_ring"] / max(r["detections"]["n_new_all"], 1) for r in rr])
    bands = [np.nanmean([r["detections"][f"mean_cos_new_{b0}-{b1}"] if r["detections"][f"mean_cos_new_{b0}-{b1}"] is not None else np.nan for r in rr]) for b0, b1 in BANDS]
    print(f"Rh {Rh:4.2f}: share in ring {share:.2f}; bands 1-2 {bands[0]:+.2f}  3-5 {bands[1]:+.2f}  6-10 {bands[2]:+.2f}  11-15 {bands[3]:+.2f}; unrestricted 1-200 km {avg('mean_cos_new_1to200','detections',Rh=Rh,U=10,tau=3.0):+.2f}")
print("all ring pixels (sanity, should be about 0):", np.nanmean([r['detections']['mean_cos_all_ring'] for r in res if r['detections']['mean_cos_all_ring'] is not None]))
