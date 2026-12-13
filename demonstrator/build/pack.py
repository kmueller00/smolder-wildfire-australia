"""Pack the daily layers into the data files of the model use case demonstrator.

Input   LAYERS   output folder of layers.py and static_layers.py  (f2/convlstm_<D>.npy, persistence, fire,
                 layers_meta.json, static.npz)
        XGB      output folder of xgb_national.py                 (xgb_<D>.npy, xgbstats_<D>.json)
Output  <out>/data/manifest.json and convlstm.bin, xgboost.bin, persistence.bin, fire.bin, static.bin
        (one raw deflate stream per day, byte offsets in the manifest; the page inflates a day when it needs it)
        --standalone <file>: the page with all data inlined, to open from disk without a web server

    python pack.py --layers <dir> --xgb <dir> --out demonstrator [--standalone demonstrator_standalone.html]
"""
import argparse
import base64
import json
import os
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LON0, LAT0, PXLON, PXLAT = 112.904998779, -9.005000113999998, 0.009997566018978103, 0.009997121616580312
SCENARIOS = [
    dict(key="black_summer", title="Black Summer, New South Wales and Victoria", subtitle="Forests of the south east, 19 Jan to 5 Feb",
         wy0=2671, wx0=3515, d_start=18, d_end=35),
    dict(key="queensland_savanna", title="Northern Queensland savanna", subtitle="Savanna fires in the north east, 13 to 30 Nov",
         wy0=752, wx0=3056, d_start=317, d_end=334),
    dict(key="top_end_nt", title="Top End, Northern Territory", subtitle="Dry season savanna fires, 23 Aug to 9 Sep",
         wy0=432, wx0=1776, d_start=235, d_end=252),
    dict(key="wa_ignition", title="South western Western Australia", subtitle="Sudden ignitions, 31 Jan to 13 Feb",
         wy0=2288, wx0=560, d_start=30, d_end=43),
]


def deflate(b):
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return c.compress(b) + c.flush()


def write_bin(path, chunks):
    offs, pos = [0], 0
    with open(path, "wb") as fh:
        for ch in chunks:
            z = deflate(ch)
            fh.write(z)
            pos += len(z)
            offs.append(pos)
    return offs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", required=True)
    ap.add_argument("--xgb", required=True)
    ap.add_argument("--unet", default="", help="output folder of unet_layers.py (optional fourth model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--standalone", default="")
    ap.add_argument("--factor", type=int, default=2)
    a = ap.parse_args()
    f = a.factor
    meta = json.load(open(os.path.join(a.layers, "layers_meta.json")))
    days, dates = meta["days"], meta["dates"]
    data_dir = os.path.join(a.out, "data")
    os.makedirs(data_dir, exist_ok=True)

    def day_arrays(folder, prefix):
        for d in days:
            yield np.load(os.path.join(folder, f"{prefix}_{d:03d}.npy"))

    layers = {}
    first = np.load(os.path.join(a.layers, f"f{f}", f"convlstm_{days[0]:03d}.npy"))
    rows, cols = first.shape
    for name, folder, prefix in (("convlstm", os.path.join(a.layers, f"f{f}"), "convlstm"),
                                 ("persistence", os.path.join(a.layers, f"f{f}"), "persistence"),
                                 ("fire", os.path.join(a.layers, f"f{f}"), "fire"),
                                 ("xgboost", a.xgb, "xgb")) + ((("unet", a.unet, "unet"),) if a.unet else ()):
        def chunks():
            for arr in day_arrays(folder, prefix):
                assert arr.shape == (rows, cols) and arr.dtype == np.uint8, (name, arr.shape, arr.dtype)
                yield arr.tobytes()
        offs = write_bin(os.path.join(data_dir, f"{name}.bin"), chunks())
        layers[name] = dict(file=f"{name}.bin", offsets=offs)
        print(name, f"{offs[-1] / 1e6:.1f} MB", flush=True)

    st = np.load(os.path.join(a.layers, "static.npz"))
    land, lc, elev = st["land"], st["landcover"], st["elevation"]
    assert land.shape == (rows, cols)
    static = np.where(land & (lc == 0), 10, lc).astype(np.uint8)
    offs = write_bin(os.path.join(data_dir, "static.bin"), [static.tobytes(), elev.astype(np.uint8).tobytes()])
    layers["static"] = dict(file="static.bin", offsets=offs)

    stats = dict(fire=[], recent=[], convlstm=dict(flagged=[], caught=[]), persistence=dict(flagged=[], caught=[]),
                 xgboost=dict(flagged=[], caught=[]))
    lstats = {s["day"]: s for s in meta["stats"]}
    for d in days:
        s = lstats[d]
        x = json.load(open(os.path.join(a.xgb, f"xgbstats_{d:03d}.json")))
        assert x["fire"] == s["fire"], (d, x["fire"], s["fire"])
        stats["fire"].append(s["fire"])
        stats["recent"].append(s["recent"])
        for m, v in (("convlstm", s["convlstm"]), ("persistence", s["persistence"]), ("xgboost", x)):
            stats[m]["flagged"].append(v["flagged"])
            stats[m]["caught"].append(v["caught"])

    if a.unet:
        um = json.load(open(os.path.join(a.unet, "unet_meta.json")))
        assert um["days"] == days, "the U-Net days differ from the other layers"
        stats["unet"] = dict(flagged=[x["flagged"] for x in um["stats"]], caught=[x["caught"] for x in um["stats"]])
        assert [x["fire"] for x in um["stats"]] == stats["fire"]
    curves = json.load(open(os.path.join(HERE, "..", "..", "results", "v28", "model_curves_2020.json")))["models"]
    manifest = dict(
        title="Model use case demonstrator",
        grid=dict(rows=int(rows), cols=int(cols), factor=f, H=meta["H"], W=meta["W"], lon0=LON0, lat0=LAT0, dlon=PXLON, dlat=PXLAT),
        days=days, dates=dates, land_pixels=meta["land_pixels"], layers=layers, stats=stats, scenarios=SCENARIOS,
        thresholds=dict(convlstm=meta["thr_prob"], xgboost=curves["XGBoost"]["threshold_2019_best_f2"],
                        persistence=1.4142),
    )
    if a.unet:
        manifest["thresholds"]["unet"] = float(1.0 / (1.0 + np.exp(-um["threshold_logit"])))
    json.dump(manifest, open(os.path.join(data_dir, "manifest.json"), "w"), separators=(",", ":"))
    total = sum(os.path.getsize(os.path.join(data_dir, n)) for n in os.listdir(data_dir))
    print(f"data folder {total / 1e6:.1f} MB", flush=True)

    if a.standalone:
        html = open(os.path.join(a.out, "index.html"), encoding="utf-8").read()
        files = {}
        for name in ("convlstm", "xgboost", "persistence", "fire", "static") + (("unet",) if a.unet else ()):
            files[f"{name}.bin"] = base64.b64encode(open(os.path.join(data_dir, f"{name}.bin"), "rb").read()).decode()
        payload = "<script>window.DEMO_PAYLOAD=" + json.dumps(dict(manifest=manifest, files=files), separators=(",", ":")) + ";</script>"
        assert "<!--PAYLOAD-->" in html
        open(a.standalone, "w", encoding="utf-8").write(html.replace("<!--PAYLOAD-->", payload))
        print(f"standalone page {os.path.getsize(a.standalone) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
