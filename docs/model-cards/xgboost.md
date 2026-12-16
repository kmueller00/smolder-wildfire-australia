# Model card: XGBoost model

[Model info sheet](../../MODEL_INFO_SHEET.md) | [Details](../xgboost.md) | [Back to the overview](../../README.md)

## The model

- **What it does:** the same forecast as the ConvLSTM, one pixel at a time.
- **Features:** 562 per pixel, built from the same inputs with the same time lags: the values of every input, window means
  around the pixel (up to 30 px for the daily inputs and 38 px for the slow ones) and fire and elevation in the four
  directions.
- **Settings:** `checkpoints/xgboost_tuned_all.ubj` (xgboost 3.2.0), 664 trees, depth 9, learning rate 0.0232, minimum
  child weight 637, column sample 0.15, L1 penalty 8.35, weight power 0.75. The best of a search with 30 trials.
- **Training:** 2015 to 2018, every third issue day, 4,647,835 rows (per day up to 6,000 fire pixels, 4,000 pixels near fire
  and 4,000 far from it).
- **Cost:** the search took 6.3 hours on one 72 core CPU node (building the features not counted). A map of the whole country
  for one day takes about 46 s of features and 212 s of prediction on such a node.

## Results

Thresholds and probability maps fitted on 2019. [2020 is not an untouched test year](../../MODEL_INFO_SHEET.md#read-this-first-2020-is-not-an-untouched-test-set).

| | 2019 (validation) | 2020 (later year) |
|---|---|---|
| pooled AUC-PR | 0.2097 | 0.1254 |
| pooled ROC-AUC | 0.9578 | 0.9619 |
| AUC-PR of new fire | 0.0107 | 0.0065 |
| Brier skill (95 % interval) | 0.129 (0.108 to 0.150) | 0.071 (0.056 to 0.086) |
| deviance explained | 0.419 | 0.381 |
| fire caught at the best-F2 threshold, sample | 40.2 % | 29.8 % |
| land flagged, sample | 0.114 % | 0.067 % |
| precision and F2 | 0.192 and 0.330 | 0.140 and 0.243 |
| AUC-PR minus ConvLSTM (95 % interval) | +0.0006 (-0.0078 to +0.0097) | +0.0048 (-0.0004 to +0.0094) |

Deviance explained is higher than for the networks in both years. It weighs the many low scores, which AUC-PR does not.
Whether the loss floor of the networks explains the gap has not been tested.

## Tests on 2019 only

- **The 279 days of 2019 not used for the search:** 0.2089 (ConvLSTM 0.2098).
- **Fire inputs only** (237 features): 0.1954; all inputs minus fire inputs +0.0144 (0.0083 to 0.0222).
- **More inputs** (lightning, population, roads, fuel moisture, peak wind, observed lightning): no gain; the fuel moisture
  group lowered AUC-PR by 0.009.
- **Longer burn memory** (January to September 2019): +0.0034 with six years of burn dates, +0.0022 (not clear of zero) with
  three.

## What it depends on

Permutation importance on 2020: shuffling fire radiative power changes 94.0 % of the flagged pixels and lowers AUC-PR by
74 %; fire history changes 84.5 % and lowers it by 58 %. See [docs/importance.md](../importance.md).

## Limits

- Four settings have a 2020 score: three of the first grid and the final one. The final one was chosen on 70 days of 2019,
  but the search was run after the first grid had been scored on 2020.
- The inputs it reads include some that were selected on 2020 during early development (see the info sheet).
- One training run; variation between runs was not measured.
- 93 % of the fire it catches lies within 3 km of recent fire.
