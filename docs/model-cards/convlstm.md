# Model card: ConvLSTM

The network of the project SMOLDER. [Model info sheet](../../MODEL_INFO_SHEET.md) | [Back to the overview](../../README.md)

## The model

- **What it does:** gives every 1 km land pixel of Australia a score for a fire detection on days D+1 to D+3.
- **Architecture:** two ConvLSTM branches (`smolder/models/conv_lstm_lit_dual.py`). Slow branch: 18 steps of 8 days with
  leaf area index, soil moisture and rain (11 channels). Fast branch: 14 daily maps of weather, NDVI and fire (23 channels).
  Both also get climate zone and land cover embeddings. Fusion by cross attention with 4 heads, hidden size 64, kernel 5 by 5,
  one layer per branch. 1.19 M parameters.
- **Weights:** `checkpoints/smolder_causal_swa.ckpt`, the average of the three best epochs on validation patches of 2019
  (run `causal_b_50ep_seed123`).
- **Training:** 2015 to 2018, 50 epochs, patches of 384 px, learning rate 3e-4 with a cosine schedule, batch 2 with 4
  accumulation steps, seed 123. About 13 hours on one GPU (the job, including the national scoring of 2019, took 17 h 21 min).
- **Loss:** cross entropy with a Dice term in the first epochs; soft targets (0.9 for fire, 0.02 for no fire); weight of
  fire pixels annealed from 100 to 20; extra weight on isolated fire; an auxiliary loss on the daily steps.

## Results

Thresholds and probability maps fixed on 2019. [2020 is not an untouched test year](../../MODEL_INFO_SHEET.md#read-this-first-2020-is-not-an-untouched-test-set).

| | 2019 (validation) | 2020 (later year) |
|---|---|---|
| pooled AUC-PR | 0.2091 | 0.1206 |
| pooled ROC-AUC | 0.9299 | 0.9302 |
| AUC-PR of new fire | 0.0093 | 0.0058 |
| Brier skill (95 % interval) | 0.128 (0.107 to 0.147) | 0.067 (0.053 to 0.083) |
| deviance explained | 0.396 | 0.349 |
| fire caught at the best-F2 threshold, national grid | 39.8 % | 30.5 % |
| land flagged per day, national grid | 0.111 % | 0.071 % |
| precision and F2, national grid | 0.195 and 0.329 | 0.137 and 0.245 |

## Tests on 2019 only

- **Seeds:** 0.2091 (this run), 0.2066 (456), 0.2064 (789). A range of 0.0027: differences below about 0.003 are within the
  variation between runs.
- **More inputs** (lightning climatology, population, road distance, live fuel moisture, fire danger index, terrain
  statistics): 0.2104, +0.0013 (-0.0018 to +0.0057).
- **No loss floor** (`soft_neg=0`): 0.1913, -0.0179 (-0.0229 to -0.0130); ROC-AUC rises to 0.947.

## What it depends on

Permutation importance on 2020: shuffling the fire history changes 83.1 % of the flagged pixels and lowers AUC-PR by 52 %;
fire radiative power changes 52.0 % and lowers it by 29 %. See [docs/importance.md](../importance.md).

## Limits

- The scores are not probabilities: land without fire sits near 0.29.
- 91 % of the fire it catches lies within 3 km of recent fire; fire that starts far away is mostly missed.
- Several settings were chosen with 2020 in view during early development (see the info sheet).
- Elevation was standardised with statistics that include the sea floor.
- `checkpoints/smolder_v1_swa.ckpt` is an older model that is kept for reference; do not use it for results.
