# The U-Net

A third model on the same task, next to the ConvLSTM and XGBoost: every analysis made for the ConvLSTM was made again for it, with
the same scripts and the same settings, on its stored national scores. [Back to the overview](../README.md)

**What it is.** A U-Net (four levels and a bottom block, blocks of two 3 x 3 convolutions with group normalisation and a residual
1 x 1 skip, max pooling and bilinear upsampling, 3.9 M weights against the ConvLSTM's 1.19 M) that reads all 14 daily and 18 slow steps at once: a shared 1 x 1
convolution per step, then the steps stacked as channels (about 220), and predicts the issue day. It is trained with the loss, the
patch size (384 px), the 50 epochs and the checkpoint rule of the ConvLSTM (the average of the three best epochs on the
validation patches of 2019). **It reads more than the ConvLSTM:** lightning climatology, population and distance to roads, live fuel
moisture, a fire danger index built without look-ahead, and terrain statistics over land. One training run (seed 123). Scored once on 2019
and once on 2020 with the thresholds of 2019. No setting of this run was tuned on 2020; the recipe it takes over from the
ConvLSTM was partly chosen with 2020 in view ([model info sheet](../MODEL_INFO_SHEET.md#read-this-first-2020-is-not-an-untouched-test-set)).

## Summary of both years

| | 2020: U-Net | ConvLSTM | persistence | 2019: U-Net | ConvLSTM | persistence |
|---|---|---|---|---|---|---|
| pooled AUC-PR | 0.1247 | 0.1206 | 0.0361 | 0.2100 | 0.2091 | 0.0609 |
| pooled ROC-AUC | 0.9322 | 0.9302 | 0.9358 | 0.9415 | 0.9299 | 0.9355 |
| AUC-PR of new fire | 0.0067 | 0.0058 | 0.0022 | 0.0119 | 0.0093 | 0.0036 |
| days with the higher daily AUC-PR than persistence | 99.4 % | 99.4 % |  | 100.0 % | 100.0 % |  |
| at the best-F2 threshold of 2019: fire caught | 30.5 % | 30.5 % | 27.8 % | 41.2 % | 39.8 % | 33.3 % |
| mean share of land flagged per day | 0.069 % | 0.071 % | 0.140 % | 0.115 % | 0.111 % | 0.191 % |
| precision | 0.1403 | 0.1365 | 0.0630 | 0.1940 | 0.1946 | 0.0945 |
| F2 | 0.2469 | 0.2445 | 0.1651 | 0.3364 | 0.3294 | 0.2214 |

Files: `results/experiments/unet/unet_inputs_paperloss_seed123/test_2020/` (2020) and `results/experiments/final/unet_inputs_paperloss_seed123/`
(2019), `national_<year>.json`, `adaptive_budget_<year>.json` (adaptive_best), `comparison_<year>.json`; the ConvLSTM and persistence as in
[results.md](results.md).

## The four rankings on the sample of the paper

All fire pixels and a 1-in-500 sample of the other land pixels, weighted back; thresholds of the best F2 on 2019; intervals from a
moving-block bootstrap over 7 consecutive issue days (4000 resamples). `results/experiments/unet/four_models_2019.json` and `four_models_2020.json`.

| ranking | AUC-PR 2019 | ROC-AUC 2019 | AUC-PR new fire 2019 | AUC-PR 2020 | ROC-AUC 2020 | AUC-PR new fire 2020 |
|---|---|---|---|---|---|---|
| persistence | 0.0597 | 0.9355 | 0.0036 | 0.0346 | 0.9358 | 0.0022 |
| ConvLSTM | 0.2091 | 0.9299 | 0.0093 | 0.1206 | 0.9302 | 0.0058 |
| XGBoost | 0.2097 | 0.9578 | 0.0107 | 0.1254 | 0.9619 | 0.0065 |
| U-Net | 0.2100 | 0.9415 | 0.0119 | 0.1247 | 0.9322 | 0.0067 |

| AUC-PR difference (95 % interval) | 2019 | 2020 |
|---|---|---|
| U-Net minus ConvLSTM | +0.0008 (-0.0054 to +0.0068) | +0.0041 (-0.0005 to +0.0082) |
| U-Net minus XGBoost | +0.0002 (-0.0062 to +0.0067) | -0.0007 (-0.0064 to +0.0048) |
| XGBoost minus ConvLSTM | +0.0006 (-0.0078 to +0.0097) | +0.0048 (-0.0004 to +0.0094) |
| U-Net minus persistence | +0.1503 (+0.1317 to +0.1684) | +0.0901 (+0.0752 to +0.1055) |

The three models are level: none of the differences between them is clearly different from zero. The U-Net ranks fire that starts away from
earlier fire and fire 2 to 25 km from recent fire higher than the ConvLSTM and the XGBoost model, fire within 2 km no better, and, in 2020, fire
more than 25 km away lower (AUC-PR by distance, `four_models_2020.json`: by_distance):

| AUC-PR by distance to recent fire | 2019 ConvLSTM | XGBoost | U-Net | 2020 ConvLSTM | XGBoost | U-Net |
|---|---|---|---|---|---|---|
| 0 to 2 km | 0.438 | 0.432 | 0.429 | 0.307 | 0.317 | 0.313 |
| 2 to 5 km | 0.154 | 0.163 | 0.172 | 0.0891 | 0.0925 | 0.109 |
| 5 to 25 km | 0.0168 | 0.0223 | 0.0251 | 0.0111 | 0.0131 | 0.0143 |
| beyond 25 km | 0.0030 | 0.0036 | 0.0029 | 0.0041 | 0.0044 | 0.0028 |

## Apples-to-apples controls: architecture versus inputs (2019 only)

The U-Net scored on both years reads six additional input groups that the ConvLSTM and XGBoost do not read. To separate
architecture from inputs without touching 2020, both cross-controls were trained once with the exact loss, recipe and seed
(123) of the ConvLSTM and scored on 2019 only: a ConvLSTM with the same additional inputs (`convlstm_extra_inputs_vs_paper_2019.json`)
and a U-Net on the exact inputs of the ConvLSTM (`unet_paperinputs_2019_apples.json`, `unet_paperinputs_vs_paper_2019.json`,
`unet_paperinputs_national_2019.json`). All five columns below are scored on the same 2019 sample with 7-day moving-block
bootstrap intervals (4000 resamples, seed 0) and 5-fold out-of-fold isotonic calibration:

| 2019 metric | ConvLSTM (paper inputs) | ConvLSTM (additional inputs) | U-Net (paper inputs) | U-Net (additional inputs) | XGBoost (paper inputs) |
|---|---|---|---|---|---|
| AUC-PR (all pixels) | 0.2091 | 0.2104 | 0.2099 | 0.2100 | 0.2097 |
| 0 to 2 km | 0.438 | 0.437 | 0.430 | 0.429 | 0.432 |
| 2 to 5 km | 0.154 | 0.165 | 0.164 | 0.172 | 0.163 |
| 5 to 25 km | 0.0168 | 0.0184 | 0.0243 | 0.0251 | 0.0223 |
| beyond 25 km | 0.0030 | 0.0029 | 0.0029 | 0.0029 | 0.0036 |
| AUC-PR of new fire | 0.0093 | 0.0098 | 0.0119 | 0.0119 | 0.0107 |
| ROC-AUC | 0.9299 | 0.9273 | 0.9446 | 0.9415 | 0.9578 |
| Brier skill (out-of-fold) | 0.1278 | 0.1301 | 0.1291 | 0.1292 | 0.1293 |
| R² (deviance explained) | 0.3961 | 0.3961 | 0.4108 | 0.4076 | 0.4189 |

Paired 2019 AUC-PR differences (95 % interval, 7-day blocks): U-Net (paper inputs) minus ConvLSTM `+0.0007 (-0.0052 to +0.0070)`,
U-Net (paper inputs) minus XGBoost `+0.0001 (-0.0071 to +0.0071)`, U-Net (paper inputs) minus U-Net (additional inputs)
`-0.0001 (-0.0034 to +0.0035)`, and ConvLSTM (additional inputs) minus ConvLSTM `+0.0013 (-0.0018 to +0.0057)`.

Removing the additional inputs leaves the U-Net's AUC-PR, Brier skill and new-fire AUC-PR unchanged (while ROC-AUC and R²
are slightly higher without them). The ConvLSTM, the XGBoost model and this U-Net on identical inputs sit within 0.0008 AUC-PR on 2019, less than
the 0.0027 spread across three seeds of the ConvLSTM. The U-Net's distance profile (higher AUC-PR for new fire and at 2 to
25 km, slightly lower within 2 km) appears identically on the paper inputs alone, though these are single runs and the values
by distance were not tested for run to run variation.

**Denser skip connections (2019 only).** A U-Net on the ConvLSTM's inputs whose decoder levels read all encoder levels, the
bottom and the deeper decoder outputs (3.5 M parameters, one run) reaches AUC-PR 0.2128: +0.0029 over the plain U-Net on the
same inputs (95 % interval 0.0001 to 0.0058) and +0.0036 over the ConvLSTM (-0.0019 to +0.0098);
`results/experiments/unet/unet_fullskip_vs_others_2019.json`.

## Operating point and distance to recent fire (2020, thresholds of 2019)

Share of the fire of each band that is caught at the best-F2 threshold of 2019 (`fine_bands_area_2020.json`: fine_bands; the XGBoost column
from the evaluation sample, `model_curves_2020.json`).

| band (share of all fire) | persistence | ConvLSTM | XGBoost | U-Net |
|---|---|---|---|---|
| 0 km (burned itself) (10.4 %) | 100.0 % | 89.6 % | 89.7 % | 86.6 % |
| up to 1 km (12.5 %) | 100.0 % | 78.8 % | 79.2 % | 75.6 % |
| 1 to 2 km (8.7 %) | 55.4 % | 63.0 % | 63.2 % | 62.9 % |
| 2 to 3 km (6.9 %) | 0.0 % | 44.6 % | 41.9 % | 46.0 % |
| 3 to 5 km (8.2 %) | 0.0 % | 23.9 % | 19.4 % | 27.6 % |
| 5 to 10 km (11.6 %) | 0.0 % | 4.4 % | 3.0 % | 7.6 % |
| 10 to 25 km (18.0 %) | 0.0 % | 0.4 % | 0.2 % | 0.7 % |
| more than 25 km (23.6 %) | 0.0 % | 0.7 % | 0.7 % | 0.3 % |

Of all fire of 2020 the U-Net catches 24.0 % within 2 km of recent fire, 5.5 % at 2 to 5 km and 1.07 % further away (ConvLSTM
24.7 %, 5.0 % and 0.74 %); 89.0 % of the fire it catches lies within 3 km of recent fire (ConvLSTM 91.1 %).

| area flagged to catch ... of the fire of 2020 (one threshold for all days) | 50 % | 75 % | 90 % |
|---|---|---|---|
| persistence | 0.979 % | 7.015 % | 20.1 % |
| ConvLSTM | 0.468 % | 3.632 % | 21.2 % |
| XGBoost (sample) | 0.422 % | 2.572 % | |
| U-Net | 0.426 % | 4.150 % | 21.7 % |

## Scored as probabilities, risk classes and reliability

The same isotonic map as for the other rankings (`results/v28/probabilistic_skill.json`, `make_probabilistic_skill.py`): 2019 out of fold, 2020 with the map fitted on 2019.

| ranking | Brier skill 2019 | Brier skill 2020 | R² 2019 | R² 2020 |
|---|---|---|---|---|
| persistence | 0.0403 | 0.0173 | 0.3206 | 0.2841 |
| ConvLSTM | 0.1278 | 0.0674 | 0.3961 | 0.3490 |
| XGBoost | 0.1293 | 0.0709 | 0.4189 | 0.3811 |
| U-Net | 0.1292 | 0.0715 | 0.4076 | 0.3513 |

In 2020 the highest 0.01 % of the U-Net scores (mean probability 0.91) burned in 37 % of the cases (ConvLSTM
0.91 and 37 %, XGBoost 0.69 and 36 %): like the ConvLSTM, whose loss it shares, the U-Net's scores are
compressed (the median score of land without fire is 0.29, `comparison` and `four_models`) and are rankings, not probabilities.

| risk class (rank on 2019) | share of land and days | fire frequency in 2019 | share of all fire |
|---|---|---|---|
| highest | top 0.05 % | 31.09 % | 28.6 % |
| very high | 0.05 to 0.1 % | 11.20 % | 10.3 % |
| high | 0.1 to 0.3 % | 3.91 % | 14.4 % |
| raised | 0.3 to 1 % | 1.01 % | 13.0 % |
| slightly raised | 1 to 3 % | 0.27 % | 9.9 % |
| low | the other 97 % | 0.01 % | 23.7 % |

Limits of the classes: `results/v28/risk_class_limits_2019.json` (key U-Net).

## What the U-Net depends on

Permutation importance on the 1500 fire-active patches of 2020, the script and the draws of the ConvLSTM (`smolder.evaluation.explain_topk`), flagged =
above the best-F2 threshold of 2019 of the U-Net; the groups of the additional inputs were added. Share of the flagged pixels that are no longer flagged,
and the relative fall of AUC-PR (base AUC-PR of the unshuffled U-Net on these patches 0.1377); `results/experiments/unet/unet_inputs_paperloss_seed123/test_2020/explain_2020_adaptive_f2.json`.

| input | U-Net: no longer flagged | U-Net: fall of AUC-PR | ConvLSTM: no longer flagged | XGBoost: no longer flagged |
|---|---|---|---|---|
| fire radiative power | 65.5 % | 27.4 % | 52.0 % | 94.0 % |
| fire history | 64.1 % | 27.6 % | 83.1 % | 84.5 % |
| NDVI (fast branch) | 18.2 % | 6.6 % | 15.8 % | 14.2 % |
| fuel age | 13.5 % | 9.1 % | 13.3 % | 17.3 % |
| slope | 6.7 % | 1.1 % | 7.4 % | 3.8 % |
| leaf area index (500 m) | 6.4 % | 0.5 % | 4.7 % | 13.0 % |
| aspect | 6.1 % | 0.9 % | 7.8 % | 0.2 % |
| road distance | 5.3 % | 1.4 % | not an input | not an input |
| downwind alignment | 4.7 % | 1.6 % | 5.6 % | 5.5 % |
| live fuel moisture | 4.5 % | 0.5 % | not an input | not an input |
| vapour pressure deficit | 4.2 % | 0.8 % | 7.0 % | 3.6 % |
| soil moisture | 3.7 % | 0.5 % | 2.7 % | 3.3 % |
| biomass | 3.4 % | 0.8 % | 5.0 % | 4.1 % |
| population | 3.3 % | 0.7 % | not an input | not an input |
| elevation | 3.1 % | 0.1 % | 1.0 % | 3.4 % |
| land cover | 3.1 % | 0.2 % | 2.9 % | 3.6 % |
| precipitation | 2.6 % | 0.0 % | 0.9 % | 2.9 % |
| wind direction (u, v) | 2.5 % | 0.6 % | 3.6 % | 2.8 % |
| maximum air temperature | 2.5 % | 0.2 % | 2.8 % | 2.2 % |
| lightning | 2.2 % | 0.2 % | not an input | not an input |
| climate zone | 1.5 % | 0.2 % | 2.2 % | 1.2 % |
| wind speed | 1.4 % | 0.1 % | 1.6 % | 2.1 % |
| fire danger index | 0.6 % | 0.1 % | not an input | not an input |
| the three slow inputs together | 8.5 % | 0.8 % | 5.8 % | 15.1 % |

The U-Net rests on the same two inputs as the other models and splits its dependence evenly between them (fire radiative power 65.5 % of the flagged
pixels, fire history 64.1 %, each lowering AUC-PR by 27 to 28 %), where the ConvLSTM leans on fire history and XGBoost on fire radiative power. Its additional inputs
matter little: road distance, live fuel moisture, population, lightning and the fire danger index each change 0.6 to 5.3 % of the flagged pixels and lower
AUC-PR by 0.1 to 1.4 %, which fits the finding that the same inputs added nothing to the ConvLSTM and the XGBoost model (the tests of the inputs for the XGBoost model are in [xgboost.md](xgboost.md)).

### Importance by land cover and climate zone

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/unet/fig_explain_importance_dark.png">
    <img src="../figures/docs/unet/fig_explain_importance.png" width="100%" alt="Permutation importance of the U-Net for the top 1 % risk area, by land cover and climate zone">
  </picture>
</p>

*The same test as a bar chart on a logarithmic axis, with the split by land cover and climate zone (the figure is made by `figures/make_explain_figures.py` for the U-Net).*

### Where the U-Net flags and what precedes the fire

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/unet/fig_explain_conditions_dark.png">
    <img src="../figures/docs/unet/fig_explain_conditions.png" width="100%" alt="Distance to recent fire by forecast outcome of the U-Net">
  </picture>
</p>

*Where the outcomes lie: 84.1 % of the fire pixels that the U-Net caught and 70.8 % of its false alarms are within 3 km of recent fire, while 60.1 % of the missed fire is more than 10 km away.* Within the temperate zone the caught pixels are also drier than other land: soil moisture 0.325 against 0.553 and vapour pressure deficit 2.30 against 1.39 kPa (medians; `figures/docs/unet/explain_figures_numbers.json`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../figures/docs/unet/fig_explain_prefire_dark.png">
    <img src="../figures/docs/unet/fig_explain_prefire.png" width="100%" alt="What precedes fire that the U-Net caught, missed and its false alarms">
  </picture>
</p>

*Fire that the U-Net caught, fire it missed and its false alarms, each minus other land of the same patch and day, over the look-back window (1500 fire-active patches, outcomes at the 2019 threshold of the U-Net; 95 % interval over patches).* The fire that the U-Net caught burned where the vegetation was denser than its surroundings (leaf area index 0.24 above other land, against 0.12 for the missed fire and 0.17 for the false alarms) and where the soil was drier (soil moisture 0.018 below other land in the last 8 day average, while the missed fire burned on soil 0.004 moister than its surroundings). The vapour pressure deficit of the issue day was 0.07 kPa below other land for the caught fire and 0.01 kPa below for the false alarms, so the false alarms lie in the driest air of the three groups. These are the same patterns as for the ConvLSTM (see [importance.md](importance.md)): the U-Net finds fire in vegetated, drying land near recent fire and misses fire that starts away from it.

## Wind direction near fire

The check of [limitations.md](limitations.md) (2019, 10 m wind of day D, +1 downwind, -1 upwind, share of the pixels on the downwind side in brackets), with the high-risk pixels (class 3 and up) of the U-Net next to those of the ConvLSTM (`results/wind/wind_check_unet_2019.json`):

| distance from recent fire | all ring pixels | observed new fire | ConvLSTM high risk | U-Net high risk |
|---|---|---|---|---|
| 1 to 2 km | -0.05 (47 %) | -0.15 (40 %) | -0.10 (43 %) | -0.12 (43 %) |
| 3 to 5 km | -0.02 (49 %) | -0.02 (49 %) | +0.06 (54 %) | +0.02 (51 %) |
| 6 to 10 km | -0.01 (49 %) | -0.01 (49 %) | +0.29 (69 %) | +0.13 (58 %) |
| 11 to 15 km | -0.02 (49 %) | -0.11 (42 %) | +0.30 (67 %) | +0.19 (63 %) |

Within 1 to 2 km of recent fire the U-Net's high-risk pixels lie slightly upwind, like new fire and like the ConvLSTM's; further out they lie downwind, less clearly than the ConvLSTM's (6 to 10 km: +0.13 against +0.29). The cause of the upwind lean near fire is not known (see limitations.md).

## What was not done for the U-Net

- **One training run.** The ConvLSTM has two more seeds (run to run range of AUC-PR on 2019: 0.003); the U-Net has none, so its differences from the
  ConvLSTM below about 0.003 on 2019 are within the variation between runs of one model type.
- **No tuning.** The U-Net uses the recipe of the ConvLSTM; its settings were not searched (XGBoost's were, on 2019).
- **The XGBoost-only tests** (burn dates, observed lightning, further inputs added to the XGBoost model) concern the XGBoost model.

Sources: see the files named in each section; the scripts are `demonstrator/build/unet_layers.py`, `results/v28/unet_sample.py` and the
analyses of `smolder.evaluation` (adaptive_budget, operating_point, fine_bands_area, roc_by_distance, pr_reliability, distance_band_diagnostic,
fire_distance_diagnostics, compare_national, report_derived, explain_topk) run on the stored scores `experiments_scores/unet_inputs_paperloss_seed123_<year>.npy`.
