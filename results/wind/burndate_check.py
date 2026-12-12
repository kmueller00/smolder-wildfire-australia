"""The wind check of wind_direction_check.py with the fire defined by BURN DATE (ESA FireCCI51, MODIS 250 m) instead of
VIIRS detections. Year 2019, January to September (the product's 2019 release ends in September).

burn date map: per 1 km pixel the earliest burn day of year of the 250 m pixels in it (GDAL min resampling).
  recent (burn date) = burned on days D-2..D;  new (burn date) = burned on days D+1..D+3 and not in recent
Both definitions are computed in the same windows (windows chosen at burn date recent pixels) and with the same wind.
Alignment as before: cosine of the angle between the wind and the direction from the nearest recent pixel to the pixel.
"""
import datetime, json, os
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import reproject, Resampling
from scipy import ndimage

F = "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet"
BD = F + "/burndate/x"
from smolder.data.io import daily_cube, open_zarr_root
from smolder.data.zarr_dual_datamodule import DualPatchConfig, DualWindowDataset

LON0, LAT0, PXLON, PXLAT = 112.904998779, -9.005000113999998, 0.009997566018978103, 0.009997121616580312
SIZE, STEP, PER_DAY = 192, 6, 4
LIMITS = [1.0052104, 0.3994284, -0.3149801, -0.6547145, -0.7932806]
BANDS = [(1, 2), (3, 5), (6, 10), (11, 15)]
MONTHS = range(1, 10)

g = open_zarr_root(daily_cube(2019))
land = np.asarray(g["landmask"][...]) > 0
y_arr = g["y_fire_3d"]
times = [str(t)[:10] for t in g.attrs["time"]]
H, W = land.shape
doy = lambda D: datetime.date.fromisoformat(times[D]).timetuple().tm_yday
print("cube days", len(times), times[0], times[-1], "grid", H, W, flush=True)

# ---- burn date map on the 1 km grid
DST = Affine(PXLON, 0, LON0, 0, -PXLAT, LAT0)
jd = np.full((H, W), 999, np.int16)
for m in MONTHS:
    fn = f"{BD}/2019{m:02d}01-ESACCI-L3S_FIRE-BA-MODIS-AREA_6-fv5.1-JD.tif"
    with rasterio.open(fn) as r:
        win = r.window(LON0 - 0.05, LAT0 - H * PXLAT - 0.05, LON0 + W * PXLON + 0.05, LAT0 + 0.05).round_offsets().round_lengths()
        a = r.read(1, window=win)
        tr = r.window_transform(win)
    src = np.where(a > 0, a, 999).astype(np.int16)
    dst = np.full((H, W), 999, np.int16)
    reproject(src, dst, src_transform=tr, src_crs="EPSG:4326", dst_transform=DST, dst_crs="EPSG:4326", resampling=Resampling.min)
    jd = np.minimum(jd, dst)
    print("month", m, "burned 1 km pixels", int((dst < 999).sum()), flush=True)
np.save(F + "/burndate/jd_1km_2019_jan_sep.npy", jd)

sc_path = F + "/experiments_scores/causal_b_50ep_seed123_2019.npy"
scores = np.load(sc_path, mmap_mode="r")
days = [int(d) for d in np.load(sc_path + ".days.npy")]
ds = DualWindowDataset(DualPatchConfig(
    zarr_paths=("cube_daily_smgrid_2019.zarr",), stats_path="channel_stats_2015_2018.json", slow_cube_path="cube_slow_8day.zarr",
    day_offset=1461, patch_size=SIZE, samples_per_epoch=1, seed=0, deterministic=True, fast_stores=True, causal_inputs=True,
    fire_history=True, fire_history_lags=(3, 4, 5), fire_history_distance=True, use_elevation=True, use_slope_aspect=True,
    use_fuel_age=True, fuel_age_lookback=1095, vpd_source="barra", use_frp=True, use_barra_uv=True, slow_veg="lai500",
    use_fast_ndvi=True, use_wind_align=True))
lay = ds.channel_layout()["fast"]
iu, iv = lay["wind u/v"][0], lay["wind u/v"][1]
u_m, u_s = ds.barra_stats["uas"]; v_m, v_s = ds.barra_stats["vas"]
land_flat = np.flatnonzero(land.ravel())
rng = np.random.default_rng(0)


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def wind_at(D, y0, x0):
    xf = ds.sample_at(D + 1, y0, x0)["x_fast"].numpy()[-1]
    return xf[..., iu] * u_s + u_m, xf[..., iv] * v_s + v_m


acc, agree = {}, {"det_new": 0, "det_new_in_ba_new": 0, "det_new_in_ba_any": 0, "ba_new": 0, "ba_new_in_det_new": 0}


def add(key, cos, mask):
    acc.setdefault(key, []).append(cos[mask])


for D in days[::STEP]:
    if D < 3 or D + 3 >= len(times) or doy(D + 3) > 273:
        continue
    Rba = np.isin(jd, [doy(D - 2), doy(D - 1), doy(D)]) & land
    Nba = np.isin(jd, [doy(D + 1), doy(D + 2), doy(D + 3)]) & land & ~Rba
    if Rba.sum() < 20:
        continue
    Rdet = (np.asarray(y_arr[D - 3]) > 0) & land
    Ydet = (np.asarray(y_arr[D]) > 0) & land
    smday = np.full(H * W, np.nan, np.float32); smday[land_flat] = scores[days.index(D)]; smday = smday.reshape(H, W)
    rr0, cc0 = np.nonzero(Rba)
    for k in rng.choice(len(rr0), size=min(PER_DAY, len(rr0)), replace=False):
        y0 = int(np.clip(rr0[k] - SIZE // 2, 0, H - SIZE)); x0 = int(np.clip(cc0[k] - SIZE // 2, 0, W - SIZE))
        sl = (slice(y0, y0 + SIZE), slice(x0, x0 + SIZE))
        Lw, Sw = land[sl], smday[sl]
        defs = {"burn date": (Rba[sl], Nba[sl]), "detections": (Rdet[sl], Ydet[sl] & ~Rdet[sl])}
        if defs["burn date"][0].sum() < 5 or defs["detections"][0].sum() < 5:
            continue
        agree["det_new"] += int(defs["detections"][1].sum()); agree["ba_new"] += int(defs["burn date"][1].sum())
        agree["det_new_in_ba_new"] += int((defs["detections"][1] & defs["burn date"][1]).sum())
        agree["det_new_in_ba_any"] += int((defs["detections"][1] & (jd[sl] < 999)).sum())
        agree["ba_new_in_det_new"] += int((defs["detections"][1] & defs["burn date"][1]).sum())
        u0, v0 = wind_at(D, y0, x0)
        fut = [wind_at(D + j, y0, x0) for j in (1, 2, 3)]
        uf = np.mean([a for a, b in fut], axis=0); vf = np.mean([b for a, b in fut], axis=0)
        cls = np.sum([logit(np.nan_to_num(Sw, nan=0.3)) >= t for t in LIMITS], axis=0)
        lat = LAT0 - (y0 + SIZE // 2) * PXLAT
        reg = "tropics" if lat > -23.5 else "south"
        for dname, (Rw, Nw) in defs.items():
            d, (ir, ic) = ndimage.distance_transform_edt(~Rw, return_indices=True)
            rr, cc = np.indices(Rw.shape)
            dx = (cc - ic).astype(float); dy = -(rr - ir).astype(float); dd = np.hypot(dx, dy)
            for wname, (uu, vv) in (("dayD", (u0, v0)), ("next3", (uf, vf))):
                sp = np.hypot(uu, vv)
                cos = (dx * uu + dy * vv) / np.maximum(dd * sp, 1e-9)
                for b0, b1 in BANDS:
                    ring = Lw & ~Rw & (d >= b0) & (d <= b1) & (sp > 0.5)
                    for rg in ("all", reg):
                        add((dname, wname, rg, f"{b0}-{b1}", "ring"), cos, ring)
                        add((dname, wname, rg, f"{b0}-{b1}", "new fire"), cos, ring & Nw)
                        add((dname, wname, rg, f"{b0}-{b1}", "SMOLDER class>=3"), cos, ring & (cls >= 3))
    print("day", D, flush=True)

out = {"agreement": agree}
for key, L in acc.items():
    c = np.concatenate(L)
    out["|".join(key)] = dict(n=int(len(c)), mean_cos=float(c.mean()) if len(c) else None, share_downwind=float((c > 0).mean()) if len(c) else None)
json.dump(out, open(F + "/gains/wind_check/burndate_check_2019.json", "w"), indent=1)
print(agree)
for dname in ("detections", "burn date"):
    for b0, b1 in BANDS:
        for wname in ("dayD", "next3"):
            v = out.get("|".join((dname, wname, "all", f"{b0}-{b1}", "new fire")))
            if v and v["n"]:
                print(dname, wname, f"{b0}-{b1}", f"n={v['n']} mean cos {v['mean_cos']:+.3f} downwind {100*v['share_downwind']:.0f} %")
