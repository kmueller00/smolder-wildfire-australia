"""The wind check of wind_direction_check.py for the U-Net: where does the U-Net put its risk relative to the wind? Year 2019 only.
Same windows, same draws, the stored 2019 scores and the 2019 rank limits of the U-Net.

For fire-active 192 x 192 px windows on every 6th issue day D: pixels 1 to 15 px from the nearest fire of days D-2 to D
(not burning themselves), cos = cosine of the angle between the wind at the pixel on day D (BARRA-C2 u, v as the model
reads them) and the direction from the nearest recent fire pixel to the pixel (+1 downwind, -1 upwind).
Reported: observed new fire (days D+1 to D+3), SMOLDER risk (class >= 3 of the 2019 rank limits), all ring pixels,
by distance band; also with the mean wind of days D+1 to D+3, and the sign check against the model's own
'downwind alignment' input channel.
"""
import json, os, sys
import numpy as np
from scipy import ndimage

F = "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet"
from smolder.data.io import daily_cube, open_zarr_root
from smolder.data.zarr_dual_datamodule import DualPatchConfig, DualWindowDataset

SIZE, STEP, PER_DAY = 192, 6, 4
LIMITS = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "v28", "risk_class_limits_2019.json")))["U-Net"]["limits_logit"]   # U-Net logit limits, 2019
BANDS = [(1, 2), (3, 5), (6, 10), (11, 15)]
LAT0, PXLAT = -9.005000113999998, 0.009997121616580312

g = open_zarr_root(daily_cube(2019))
land = np.asarray(g["landmask"][...]) > 0
y_arr = g["y_fire_3d"]
H, W = land.shape
sc_path = F + "/experiments_scores/unet_inputs_paperloss_seed123_2019.npy"
scores = np.load(sc_path, mmap_mode="r")
days = [int(d) for d in np.load(sc_path + ".days.npy")]
ds = DualWindowDataset(DualPatchConfig(
    zarr_paths=("cube_daily_smgrid_2019.zarr",), stats_path="channel_stats_2015_2018.json", slow_cube_path="cube_slow_8day.zarr",
    day_offset=1461, patch_size=SIZE, samples_per_epoch=1, seed=0, deterministic=True, fast_stores=True, causal_inputs=True,
    fire_history=True, fire_history_lags=(3, 4, 5), fire_history_distance=True, use_elevation=True, use_slope_aspect=True,
    use_fuel_age=True, fuel_age_lookback=1095, vpd_source="barra", use_frp=True, use_barra_uv=True, slow_veg="lai500",
    use_fast_ndvi=True, use_wind_align=True))
lay = ds.channel_layout()["fast"]
iu, iv, ia = lay["wind u/v"][0], lay["wind u/v"][1], lay["downwind alignment"][0]
u_m, u_s = ds.barra_stats["uas"]; v_m, v_s = ds.barra_stats["vas"]
land_flat = np.flatnonzero(land.ravel())
rng = np.random.default_rng(0)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def wind_at(D, y0, x0):
    xf = ds.sample_at(D + 1, y0, x0)["x_fast"].numpy()[-1]
    return xf[..., iu] * u_s + u_m, xf[..., iv] * v_s + v_m, xf[..., ia]


acc = {}


def add(key, cos, ok_mask):
    acc.setdefault(key, []).append(cos[ok_mask])


for D in days[::STEP]:
    if D < 3 or D + 3 >= y_arr.shape[0]:
        continue
    R = (np.asarray(y_arr[D - 3]) > 0) & land
    if R.sum() < 20:
        continue
    Y = (np.asarray(y_arr[D]) > 0) & land
    smday = np.full(H * W, np.nan, np.float32); smday[land_flat] = scores[days.index(D)]
    smday = smday.reshape(H, W)
    rr0, cc0 = np.nonzero(R)
    for k in rng.choice(len(rr0), size=min(PER_DAY, len(rr0)), replace=False):
        y0 = int(np.clip(rr0[k] - SIZE // 2, 0, H - SIZE)); x0 = int(np.clip(cc0[k] - SIZE // 2, 0, W - SIZE))
        sl = (slice(y0, y0 + SIZE), slice(x0, x0 + SIZE))
        Rw, Yw, Lw, Sw = R[sl], Y[sl], land[sl], smday[sl]
        if Rw.sum() < 5:
            continue
        u0, v0, al = wind_at(D, y0, x0)
        fut = [wind_at(D + j, y0, x0)[:2] for j in (1, 2, 3)]
        uf = np.mean([a for a, b in fut], axis=0); vf = np.mean([b for a, b in fut], axis=0)
        d, (ir, ic) = ndimage.distance_transform_edt(~Rw, return_indices=True)
        rr, cc = np.indices(Rw.shape)
        dx = (cc - ic).astype(float); dy = -(rr - ir).astype(float); dd = np.hypot(dx, dy)
        cls = np.sum([logit(np.nan_to_num(Sw, nan=0.3)) >= t for t in LIMITS], axis=0)
        lat = LAT0 - (y0 + SIZE // 2) * PXLAT
        reg = "tropics" if lat > -23.5 else "south"
        for wname, (uu, vv) in (("dayD", (u0, v0)), ("next3", (uf, vf))):
            sp = np.hypot(uu, vv)
            cos = (dx * uu + dy * vv) / np.maximum(dd * sp, 1e-9)
            for b0, b1 in BANDS:
                ring = Lw & ~Rw & (d >= b0) & (d <= b1) & (sp > 0.5)
                for rg in ("all", reg):
                    add((wname, rg, f"{b0}-{b1}", "ring"), cos, ring)
                    add((wname, rg, f"{b0}-{b1}", "new fire"), cos, ring & Yw)
                    add((wname, rg, f"{b0}-{b1}", "U-Net class>=3"), cos, ring & (cls >= 3))
        if wname == "next3":
            pass
        # sign check against the model's own input channel (day D wind)
        sp0 = np.hypot(u0, v0); cos0 = (dx * u0 + dy * v0) / np.maximum(dd * sp0, 1e-9)
        m = Lw & ~Rw & (d >= 1) & (d <= 15) & (sp0 > 0.5)
        add(("check", "alignment channel", "", "corr"), np.stack([cos0[m], al[m]]).T, np.ones(m.sum(), bool))
    print("day", D, flush=True)

out = {}
for key, L in acc.items():
    if key[0] == "check":
        arr = np.concatenate(L); out["|".join(key)] = float(np.corrcoef(arr[:, 0], arr[:, 1])[0, 1]); continue
    c = np.concatenate(L)
    out["|".join(key)] = dict(n=int(len(c)), mean_cos=float(c.mean()) if len(c) else None,
                              share_downwind=float((c > 0).mean()) if len(c) else None)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "wind_check_unet_2019.json"), "w"), indent=1)
for key in sorted(out):
    v = out[key]
    if isinstance(v, dict) and key.split("|")[1] == "all":
        print(key, v)
print({k: v for k, v in out.items() if k.startswith("check")})
