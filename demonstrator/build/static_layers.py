"""Static basemap layers of the model use case demonstrator on cells of FACTOR x FACTOR pixels.

    static.npz   land       bool   a cell is land if any pixel in it is land
                 landcover  uint8  0 = ocean, 1..9 = land cover group (same groups and colours as the README)
                 elevation  uint8  metres / 8, clipped at 255 (0 to 2040 m), land cells only

    cd $SMOLDER_DATA
    python <repo>/demonstrator/build/static_layers.py --out <dir> --factor 2
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

LC_GROUPS = [
    ("closed forest", (111, 112, 113, 114, 115, 116)),
    ("open forest", (121, 122, 123, 124, 125, 126)),
    ("shrubland", (20,)),
    ("herbaceous vegetation", (30,)),
    ("cropland", (40,)),
    ("wetland", (90,)),
    ("urban", (50,)),
    ("bare or sparse", (60,)),
    ("water", (80,)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--factor", type=int, default=2)
    a = ap.parse_args()
    f = a.factor
    from smolder.data.io import daily_cube, open_zarr_root
    g = open_zarr_root(daily_cube(2020))
    land = np.asarray(g["landmask"][...]) > 0
    lc_raw = np.asarray(g["landcover"][...])
    elev = np.asarray(g["elevation"][...], np.float32)
    H, W = land.shape
    hb, wb = -(-H // f), -(-W // f)

    grp = np.zeros((H, W), np.uint8)
    for i, (_, codes) in enumerate(LC_GROUPS, 1):
        grp[np.isin(lc_raw, codes)] = i
    grp[~land] = 0

    def pad(x, fill):
        p = np.full((hb * f, wb * f), fill, x.dtype)
        p[:H, :W] = x
        return p

    land_c = pad(land, False).reshape(hb, f, wb, f).any(axis=(1, 3))
    centre = pad(grp, 0)[f // 2::f, f // 2::f][:hb, :wb]
    elev_c = np.where(land, np.clip(np.nan_to_num(elev, nan=0.0), 0, 2040) / 8.0, 0).astype(np.uint8)
    elev_c = pad(elev_c, 0)[f // 2::f, f // 2::f][:hb, :wb]
    # a land cell whose centre pixel is not classified takes the most common group of its land pixels
    blocks = pad(grp, 0).reshape(hb, f, wb, f).transpose(0, 2, 1, 3).reshape(hb, wb, f * f)
    counts = np.stack([(blocks == k).sum(axis=2) for k in range(1, len(LC_GROUPS) + 1)], axis=2)
    major = (counts.argmax(axis=2) + 1).astype(np.uint8)
    major[counts.sum(axis=2) == 0] = 0
    lc_c = np.where(centre > 0, centre, major).astype(np.uint8)
    lc_c[~land_c] = 0
    np.savez_compressed(os.path.join(a.out, "static.npz"), land=land_c, landcover=lc_c, elevation=elev_c)
    shares = {LC_GROUPS[k - 1][0]: round(float((lc_c == k).sum()) / float(land_c.sum()) * 100, 1) for k in range(1, 10)}
    print("cells", hb, wb, "land cells", int(land_c.sum()), "shares %", shares)


if __name__ == "__main__":
    main()
