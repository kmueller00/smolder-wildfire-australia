# Model use case demonstrator

An interactive replay of the test year 2020. Every day, the ConvLSTM, XGBoost, U-Net and persistence forecasts for the next
three days are shown on a map of Australia next to the fire that really followed. Step through the year, switch each
layer on and off, and compare the models on the same day and place.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/readme/fig_demonstrator_dark.png">
    <img src="../figures/readme/fig_demonstrator.png" width="100%" alt="The model use case demonstrator: ConvLSTM, XGBoost, persistence and U-Net risk classes over south eastern Australia on one day of the Black Summer, with the fire of the next three days as stripes">
  </picture>
</p>

## Open it

| way | how |
|---|---|
| online | the page is `demonstrator/index.html`, served by GitHub Pages at `https://kmueller00.github.io/smolder-wildfire-australia/demonstrator/` once Pages is switched on for the repository |
| on your computer | `cd demonstrator && python3 -m http.server` and open `http://localhost:8000` |
| one file | `python demonstrator/build/pack.py ... --standalone demonstrator.html` writes a single page with the data inside (about 50 MB), which opens by double click without a server |

The page needs a current browser (Chrome, Edge, Firefox, Safari). It follows the light or dark setting of the system and
has a switch for it.

## What it shows

| layer | what it is |
|---|---|
| ConvLSTM | the stored scores of the final network (`causal_b_50ep_seed123`), ranked into the five risk classes of the README |
| XGBoost | the tuned XGBoost model (`checkpoints/xgboost_tuned_all.ubj`, 664 trees, 562 features) applied to every land pixel on every issue day |
| U-Net | the stored national scores of the U-Net (also reads lightning climatology, population and roads, live fuel moisture and a fire danger index), ranked with the class limits of its own 2019 ranking, flagged at its own best-F2 threshold of 2019 ([../unet/README.md](../unet/README.md)) |
| persistence | classes from the distance to the fire of the last three days |
| fire that follows | fire detected on days D+1 to D+3 after the issue day D, the outcome the models are asked about |
| fire of the last three days | what persistence sees |
| land cover | optional basemap |

Colours are those of the figures of the report and this README. The risk classes of every model run from yellow (the top
3 % of land on the ranking of 2019) through orange and red to dark red (the top 0.05 %), fire of the last three days is
dark grey, fire of the next three days is drawn as diagonal stripes so that the class underneath stays visible, the ocean
is blue and the coastline black. Blue, orange, grey and green mark ConvLSTM, XGBoost, persistence and U-Net only in lists, lines and
labels, as in the curves.

Ways to compare the models: **one model** (any of the four), **side by side** (one map per model, two by two for four models, pan and zoom together),
**swipe** (two models under one draggable bar) and **agreement** (the flagged cells of two models: yellow where only the
first flags, orange where only the second, dark red where both).

The score card counts, for the selected day and for the year so far, the share of the fire pixels that each model
flagged and the share of land it flagged. Both are counted on the 1 km pixels. Over the whole year the ConvLSTM catches
30.5 % of the fire pixels on 0.071 % of the land, XGBoost 29.8 % on 0.066 %, the U-Net 30.5 % on 0.069 % and persistence 27.8 % on 0.140 %, the
numbers of the README.

Rules that keep the replay honest:

- Class limits and the flag thresholds were fixed on 2019 (best F2). Nothing on 2020 was used to set them.
- The scores of the ConvLSTM are the stored scores of the national run. The XGBoost map is computed here with the same
  feature code as the evaluation, and on every one of the 350 days its scores equal the stored 2020 evaluation scores at
  the 15,000 or so sampled pixels of that day (largest difference 0.0000).
- The map cells are 2 km wide. A cell takes the highest class and any flag or fire of its four 1 km pixels, so thin
  features stay visible. All numbers of the score card come from the 1 km pixels.

## Build it again

The data of the page are produced from the stored results by three scripts and packed by a fourth. They need the data
of the Zenodo record (see [docs/data.md](../docs/data.md)); the XGBoost step takes about 5 minutes per day on a 72 core
node.

```bash
cd $SMOLDER_DATA
python demonstrator/build/static_layers.py --out work/layers --factor 2
python demonstrator/build/layers.py --out work/layers --factors 2          # ConvLSTM, persistence, fire, counts
python demonstrator/build/xgb_national.py --days 13:363 --factor 2 --out work/xgb --check
python demonstrator/build/unet_layers.py --out work/unet --factor 2                # the U-Net layer
python demonstrator/build/pack.py --layers work/layers --xgb work/xgb --unet work/unet --out demonstrator
```

`data/manifest.json` lists the days, the counts of the score card and the byte offsets of every day inside the layer
files (`convlstm.bin`, `xgboost.bin`, `persistence.bin`, `fire.bin`, `static.bin`). Each day is one raw deflate stream
of a 1737 by 2055 byte map: the low three bits hold the class (0 to 5), bit 7 the flag, and in `fire.bin` bit 0 holds
fire of the last three days and bit 1 fire of the next three days.
