"""Shared 10 m wind quiver overlay and compact wind cache for 2020 figure scripts.

Extracts exact daily BARRA-C2 10 m wind (uas, vas) grids via DualWindowDataset
for all cached 2020 event and forecast windows into figures/data/event_wind_2020.npz,
so figure scripts remain standalone (reading only files inside the repository).

Usage:
  SMOLDER_DATA=/path/to/firecastnet python figures/wind_overlay.py --extract
"""
import argparse
import datetime
import os
import sys

import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
WIND_CACHE = os.environ.get("EVENT_WIND_CACHE", os.path.join(HERE, "data", "event_wind_2020.npz"))


def wind_to_compass(u, v):
    """Meteorological vector destination compass bearing (where wind blows toward)."""
    deg = (np.degrees(np.arctan2(u, v)) + 360.0) % 360.0
    dirs = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    return dirs[int((deg + 22.5) // 45) % 8]


def draw_wind_quiver(ax, land, u_grid, v_grid, coords, extent=None, scale=42.0,
                     width=0.0052, alpha=0.68, zorder=7, color="#151922", casing="white"):
    """Overlay 10 m wind vectors (m/s) over a land-masked event/forecast map.

    coords holds row/col pixel indices inside `land`; when `extent` is provided
    ([lon_min, lon_max, lat_min, lat_max] in degree coordinates), converts pixel
    centres cleanly to degree positions. Subtle casing preserves legibility
    over dark fire/red risk pixels without obscuring fine features.
    """
    H, W = land.shape
    qs = np.asarray(coords, dtype=int)
    qy, qx = np.meshgrid(qs, qs, indexing="ij")
    land_q = land[qy, qx]
    u_plot = np.where(land_q, np.asarray(u_grid, dtype=np.float32), np.nan)
    v_plot = np.where(land_q, np.asarray(v_grid, dtype=np.float32), np.nan)
    if extent is not None:
        lon0, lon1, lat0, lat1 = extent
        px = (lon1 - lon0) / W
        py = (lat1 - lat0) / H
        px_x = lon0 + (qx + 0.5) * px
        py_y = lat1 - (qy + 0.5) * py
    else:
        px_x, py_y = qx, qy

    kw = dict(angles="uv", scale=scale, headwidth=3.6, headlength=4.4, pivot="middle")
    ax.quiver(px_x, py_y, u_plot, v_plot, color=casing, alpha=0.55,
              width=width * 1.42, zorder=zorder, **kw)
    ax.quiver(px_x, py_y, u_plot, v_plot, color=color, alpha=alpha,
              width=width, zorder=zorder + 0.1, **kw)


def wind_legend_handle(label="10 m wind", color="#151922"):
    """Legend entry representing overlaid 10 m wind direction arrows."""
    return Line2D([0], [0], color=color, lw=1.25, marker=">", markersize=4.2,
                  markeredgewidth=0.4, label=label)


def load_wind_cache(cache_path=WIND_CACHE):
    if not os.path.exists(cache_path):
        return None
    return np.load(cache_path, allow_pickle=False)


def extract_all(cache_path=WIND_CACHE):
    """Extract BARRA-C2 10 m daily wind (u, v) grids for all cached 2020 event/forecast windows."""
    sys.path.insert(0, REPO)
    from smolder.data.io import daily_cube, open_zarr_root
    from smolder.data.zarr_dual_datamodule import DualPatchConfig, DualWindowDataset

    g = open_zarr_root(daily_cube(2020))
    land = np.asarray(g["landmask"][...]) > 0
    times = [str(t)[:10] for t in g.attrs["time"]]
    base2015 = datetime.date(2015, 1, 1)

    def make_ds(patch_sz):
        return DualWindowDataset(DualPatchConfig(
            zarr_paths=("cube_daily_smgrid_2020.zarr",),
            stats_path="channel_stats_2015_2018.json",
            slow_cube_path="cube_slow_8day.zarr",
            day_offset=1826,
            patch_size=patch_sz,
            samples_per_epoch=1,
            seed=0,
            deterministic=True,
            fast_stores=True,
            causal_inputs=True,
            fire_history=False,
            use_barra_uv=True,
            vpd_source="barra",
        ))

    ds192 = make_ds(192)
    ds384 = make_ds(384)
    out = {}

    # 1. Event windows (192x192): well0..7, poorly0..7 (includes well0 & poorly2 in results/v28)
    ev = np.load(os.path.join(HERE, "data", "event_maps_2020_final8.npz"), allow_pickle=True)
    qs192 = np.linspace(16, 192 - 17, 6, dtype=int)
    qy192, qx192 = np.meshgrid(qs192, qs192, indexing="ij")
    out["ev_coords"] = qs192
    for kind in ("well", "poorly"):
        n_k = sum(1 for k in ev.files if k.startswith(kind) and k.endswith("_meta"))
        for i in range(n_k):
            key = f"{kind}{i}"
            D, r0, c0 = (int(v) for v in ev[f"{key}_meta"][:3])
            iso = str(ev[f"{key}_date"])
            assert times[D] == iso, (key, D, times[D], iso)
            g_day = (datetime.date.fromisoformat(iso) - base2015).days
            assert g_day == D + 1826, (g_day, D)
            u = ds192._barra_patch("uas", [g_day], r0, c0)[0]
            v = ds192._barra_patch("vas", [g_day], r0, c0)[0]
            wland = land[r0:r0 + 192, c0:c0 + 192]
            um = float(np.nanmean(u[wland]))
            vm = float(np.nanmean(v[wland]))
            spd = float(np.nanmean(np.hypot(u[wland], v[wland])))
            out[f"ev_{key}_u"] = u[qy192, qx192].astype(np.float16)
            out[f"ev_{key}_v"] = v[qy192, qx192].astype(np.float16)
            out[f"ev_{key}_ms"] = np.float32(spd)
            out[f"ev_{key}_dir"] = np.array(wind_to_compass(um, vm))
            print(f"event {key:8s} {iso}: wind {spd:.1f} m/s toward {wind_to_compass(um, vm)}", flush=True)

    # 2. GT vs Pred 384x384 patches (both causal final and original caches)
    qs384 = np.linspace(24, 384 - 25, 8, dtype=int)
    qy384, qx384 = np.meshgrid(qs384, qs384, indexing="ij")
    out["gt_coords"] = qs384
    for tag, fname in (("gtf", "gt_vs_pred_2020_final.npz"), ("gto", "gt_vs_pred_2020.npz")):
        gp = os.path.join(HERE, "data", fname)
        if not os.path.exists(gp):
            continue
        zd = np.load(gp, allow_pickle=True)
        n_gt = int(zd["n"])
        for r in range(n_gt):
            y0, x0 = (int(v) for v in zd[f"yx_{r}"])
            iso = str(zd[f"date_{r}"])
            g_day = (datetime.date.fromisoformat(iso) - base2015).days
            u = ds384._barra_patch("uas", [g_day], y0, x0)[0]
            v = ds384._barra_patch("vas", [g_day], y0, x0)[0]
            wland = land[y0:y0 + 384, x0:x0 + 384]
            um = float(np.nanmean(u[wland]))
            vm = float(np.nanmean(v[wland]))
            spd = float(np.nanmean(np.hypot(u[wland], v[wland])))
            out[f"{tag}_{r}_u"] = u[qy384, qx384].astype(np.float16)
            out[f"{tag}_{r}_v"] = v[qy384, qx384].astype(np.float16)
            out[f"{tag}_{r}_ms"] = np.float32(spd)
            out[f"{tag}_{r}_dir"] = np.array(wind_to_compass(um, vm))
            print(f"{tag}_{r:d}       {iso}: wind {spd:.1f} m/s toward {wind_to_compass(um, vm)}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"wrote wind cache {cache_path} ({os.path.getsize(cache_path)} B)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true", help="Extract BARRA-C2 10 m wind grids into figures/data/event_wind_2020.npz")
    args = parser.parse_args()
    if args.extract:
        extract_all()


if __name__ == "__main__":
    main()
