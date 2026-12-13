"""Scores of the U-Net at the pixels of the stored evaluation samples (probabilities), read from the national score
files of the cluster run (experiments_scores/unet_inputs_paperloss_seed123_<year>.npy, written by evaluate_national).
The U-Net reads the inputs of the ConvLSTM and additional ones (lightning climatology, population and roads, live fuel
moisture, a causal fire danger index, terrain statistics); one training run, scored once on 2019 and once on 2020."""
import os

import numpy as np
import zarr

F = os.environ.get("SMOLDER_DATA", "/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet")
PATH = F + "/experiments_scores/unet_inputs_paperloss_seed123_{year}.npy"


def sample_scores(year, day, pixel):
    """Probability of the U-Net at (issue day, flat grid pixel) of every row of a sample; day and pixel as in eval_meta."""
    land = np.asarray(zarr.open_group(F + f"/cube_daily_smgrid_{year}.zarr", mode="r")["landmask"][...]) > 0
    land_index = np.full(land.size, -1, np.int64)
    land_index[np.flatnonzero(land)] = np.arange(int(land.sum()))
    path = PATH.format(year=year)
    s = np.load(path, mmap_mode="r")
    row = {int(d): i for i, d in enumerate(np.load(path + ".days.npy"))}
    days = np.unique(day)
    order = np.argsort(day, kind="stable")
    out = np.full(day.size, np.nan, np.float64)
    for d in days:
        sel = order[np.searchsorted(day[order], d):np.searchsorted(day[order], d, side="right")]
        out[sel] = np.asarray(s[row[int(d)]], np.float32)[land_index[pixel[sel]]]
    assert np.isfinite(out).all()
    return out
