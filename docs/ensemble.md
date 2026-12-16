# The ensemble

The mean of the ranks that the ConvLSTM, XGBoost and the U-Net give a pixel and day. It adds no model and no training: it combines the three
stored rankings. [Back to the overview](../README.md)

It is **not drawn in the figures, the maps or the demonstrator**: the gain over the single models is small (see below) and it needs all three, so the other pages show the three models and persistence.

**The recipe.** For each of the three models a score is turned into its rank, the share of the 2019 evaluation sample that the same model scored lower
(`results/v28/ensemble_rankmean_map_2019.json`, quantiles of the weighted 2019 sample, dense in the upper tail). The ensemble score is the mean of the three ranks, a
number between 0 and 1 that ranks pixels; it is not a probability. The map is fitted on 2019 only and applied unchanged to every other score, so nothing is
chosen on 2020. Thresholds and risk classes are fixed on 2019 like for the other models. The code is `results/v28/ensemble_sample.py`; the
2019 and 2020 comparison is made by `ensemble/ensemble_rankmean.py`.

**Why ranks, and why not persistence.** The three scores live on different scales (logits of two networks, an XGBoost margin); ranks put them on one scale. Averaging
the logits instead gave the same result (AUC-PR 0.2236 against 0.2240 in 2019, a difference inside the noise). Adding persistence to the mean lowered the AUC-PR of 2019 from
0.2236 to 0.2050, so it is not part of it.

**One caution.** The ensemble contains the U-Net with additional inputs (lightning climatology, population and roads, live fuel moisture, a fire danger index,
terrain statistics), so it is a mean of three models that do not read the same inputs, each from one training run. It costs the work of all three models.

## Summary of both years

**2019** (thresholds of the best F2 on 2019; Brier skill and deviance explained from the isotonic map of the repository, 2019 out of fold, 2020 fitted on 2019)

| | persistence | ConvLSTM | XGBoost | U-Net | Ensemble |
|---|---|---|---|---|---|
| pooled AUC-PR | 0.0597 | 0.2091 | 0.2097 | 0.2100 | 0.2240 |
| pooled ROC-AUC | 0.9355 | 0.9299 | 0.9578 | 0.9415 | 0.9537 |
| AUC-PR of new fire | 0.0036 | 0.0093 | 0.0107 | 0.0119 | 0.0114 |
| Brier skill score | 0.0403 | 0.1278 | 0.1293 | 0.1292 | 0.1378 |
| deviance explained | 0.321 | 0.396 | 0.419 | 0.408 | 0.422 |
| fire caught | 35.4 % | 39.5 % | 40.2 % | 40.6 % | 41.0 % |
| land flagged (sample) | 0.217 % | 0.107 % | 0.114 % | 0.112 % | 0.110 % |
| precision | 0.089 | 0.200 | 0.192 | 0.198 | 0.203 |
| F2 | 0.222 | 0.330 | 0.330 | 0.336 | 0.340 |

**2020** (thresholds of the best F2 on 2019; Brier skill and deviance explained from the isotonic map of the repository, 2019 out of fold, 2020 fitted on 2019)

| | persistence | ConvLSTM | XGBoost | U-Net | Ensemble |
|---|---|---|---|---|---|
| pooled AUC-PR | 0.0346 | 0.1206 | 0.1254 | 0.1247 | 0.1316 |
| pooled ROC-AUC | 0.9358 | 0.9302 | 0.9619 | 0.9322 | 0.9534 |
| AUC-PR of new fire | 0.0022 | 0.0058 | 0.0065 | 0.0067 | 0.0069 |
| Brier skill score | 0.0173 | 0.0674 | 0.0709 | 0.0715 | 0.0743 |
| deviance explained | 0.284 | 0.349 | 0.381 | 0.351 | 0.375 |
| fire caught | 29.5 % | 30.1 % | 29.8 % | 30.0 % | 30.8 % |
| land flagged (sample) | 0.164 % | 0.068 % | 0.067 % | 0.066 % | 0.066 % |
| precision | 0.057 | 0.140 | 0.140 | 0.143 | 0.147 |
| F2 | 0.161 | 0.245 | 0.243 | 0.246 | 0.252 |

The numbers of the ConvLSTM, XGBoost and U-Net are those of the other pages (the persistence threshold of this table is the best F2 of the sample, as in the paper note; the README uses the
sample threshold of its figures). All rows are computed on the weighted evaluation sample of the paper (every fire pixel and 1 in 500 other land pixels).

## Differences to the single models (95 % interval, 7 day blocks)

| AUC-PR difference of the ensemble to | 2019 | 2020 |
|---|---|---|
| ConvLSTM | +0.0148 (+0.0095 to +0.0204) | +0.0110 (+0.0077 to +0.0140) |
| XGBoost | +0.0142 (+0.0096 to +0.0183) | +0.0062 (+0.0032 to +0.0094) |
| U-Net | +0.0140 (+0.0096 to +0.0179) | +0.0069 (+0.0038 to +0.0105) |
| persistence | +0.1643 (+0.1432 to +0.1843) | +0.0970 (+0.0819 to +0.1132) |

In 2019 the ensemble is 0.014 above each single model; in 2020, the test year, 0.006 to 0.011 above, and no interval contains zero. The gain is about the size of the
gap between the models and persistence divided by ten, and five to six times the spread between training runs of the ConvLSTM (0.003 in 2019), so it comes from the
models making different mistakes, not from averaging noise. Brier skill rises from 0.129 to 0.138 in 2019 and from 0.071 to 0.074 in 2020.

| Brier skill difference of the ensemble to | 2020 (95 % interval) |
|---|---|
| ConvLSTM | +0.0069 (+0.0043 to +0.0089) |
| XGBoost | +0.0034 (+0.0010 to +0.0061) |
| U-Net | +0.0028 (+0.0006 to +0.0054) |

## By distance to recent fire (AUC-PR)

**2019**

| | persistence | ConvLSTM | XGBoost | U-Net | Ensemble |
|---|---|---|---|---|---|
| 0 to 2 km | 0.118 | 0.438 | 0.432 | 0.429 | 0.459 |
| 2 to 5 km | 0.024 | 0.154 | 0.163 | 0.172 | 0.177 |
| 5 to 25 km | 0.0040 | 0.017 | 0.022 | 0.025 | 0.026 |
| beyond 25 km | 0.0004 | 0.0030 | 0.0036 | 0.0029 | 0.0040 |

**2020**

| | persistence | ConvLSTM | XGBoost | U-Net | Ensemble |
|---|---|---|---|---|---|
| 0 to 2 km | 0.083 | 0.307 | 0.317 | 0.313 | 0.328 |
| 2 to 5 km | 0.014 | 0.089 | 0.092 | 0.109 | 0.107 |
| 5 to 25 km | 0.0026 | 0.011 | 0.013 | 0.014 | 0.015 |
| beyond 25 km | 0.0004 | 0.0041 | 0.0044 | 0.0028 | 0.0047 |

The ensemble is highest or level with the best single model in every band in 2020, and highest in the band within 2 km of recent fire.

## Operating point and area needed (2020, thresholds of 2019)

At its 2019 threshold the ensemble flags 0.066 % of the land and catches 30.8 % of the fire of 2020 (precision 0.147): within 2 km of recent fire 25.0 %,
2 to 5 km 5.07 %, beyond 5 km 0.69 %. At the area that the ConvLSTM flags it catches 31.4 % (ConvLSTM 30.5 %, XGBoost 30.3 %, U-Net 30.7 %).

| mean share of land to flag to catch ... of the fire of 2020, one threshold for all days | 50 % | 75 % |
|---|---|---|
| ConvLSTM | 0.470 % | 3.64 % |
| XGBoost | 0.422 % | 2.57 % |
| U-Net | 0.429 % | 4.15 % |
| Ensemble | 0.400 % | 2.69 % |
| persistence | 0.982 % | 7.03 % |

## Why the ensemble ranks better

Three things come together; the numbers are from `results/v28/make_ensemble_agreement.py` (2020, thresholds of 2019, `results/v28/ensemble_agreement.json`).

1. **The models agree where the fire is and disagree elsewhere.** The rank correlation (Spearman) of their scores among the fire pixels is 0.95 to 0.96, among all land pixels only 0.53 to 0.63.
   Near fire all three read the same strong signal (fire history and fire radiative power, see [importance.md](importance.md)); in the bulk of the land, which decides the false alarms, their mistakes are largely independent.
2. **False alarms are shared less than fire.** Of the fire that at least one model flags (34.5 % of all fire), 74 % is flagged by all three models and 13 % by one. Of the pixels that at least one model flags and that do not burn,
   only 38 % are flagged by all three and 39 % by one. A flag that two or three models agree on is therefore more likely to be fire than a flag that only one gives.
3. **The mean of the ranks keeps the agreed flags and drops the single ones.** The ensemble flags 100 % of the fire that all three flag, 91 % of the fire that two flag and 26 % of the fire that one flags,
   and 100 %, 87 % and 18 % of the corresponding false alarms. On about the same area as the single models it catches 30.8 % of the fire, they 30.1 %, 29.8 % and 30.0 %.
   Each model also finds a little fire that the other two do not (1.3 %, 1.6 % and 1.6 % of all fire for the ConvLSTM, XGBoost and the U-Net), which the mean can use.

This is the usual reason why an average of rankings helps: the members are about equally good (AUC-PR within 0.005 of each other) and their errors are only partly correlated, so the average has less noise than any of them.
It also explains the limits. Averaging two training runs of the ConvLSTM gained about 0.002 AUC-PR in 2019 because two runs of one architecture make nearly the same mistakes, while averaging three different
model families gained 0.014. And 65 % of the fire of 2020 is flagged by none of the three, mostly fire far from earlier fire (see [results.md](results.md)); all three share that blind spot, so no average of them can find it.
What it does not show is that the ensemble is a better *forecast model* in an operational sense: it needs all three models and was built from single training runs, one of them with additional inputs.

## The cost, and what it means for the choice of model

The ensemble needs the three models, so it costs their sum. From the logs of the runs (hardware differs, so the numbers are a guide, not a benchmark):

| | to set up | to score every land pixel of Australia for one day |
|---|---|---|
| XGBoost model | search of 30 settings: 6.3 h on one 72 core CPU node, no GPU (building the features not counted) | 46 s of features and 212 s of prediction on one 72 core node |
| ConvLSTM | about 13 h of training on one GPU | about 38 s with 16 data workers and a GPU |
| U-Net (additional inputs) | 21.5 h on one A100, one run | about 41 s with 12 data workers and a GPU (102 s with 4) |
| ensemble | the three above | the three above, plus the ranks |

So the XGBoost model is the cheapest to set up and tune (and to evaluate on the weighted sample, which needs only the sample rows), while a map of the whole country takes it longer than the ConvLSTM, because its 562 features per pixel have to be built first. Its skill is level with the two networks (AUC-PR within 0.005 of each other, the highest ROC-AUC and deviance explained of the three, equal Brier skill). The ensemble is 0.006 to 0.011 AUC-PR above the single models in 2020, which is small against the cost of running all three. This is why the repository shows the three models separately and keeps the ensemble to this page. It does not make the XGBoost model the best forecast: it is the best value for the effort of setting it up, on this task and this year.

## What was not done

- **No permutation importance.** The ensemble has no inputs of its own; the importance of each model is on [importance.md](importance.md) and [unet.md](unet.md).
- **No reliability curve.** The ensemble value is a rank, not a probability. The isotonic map of the Brier skill turns it into one.
- **No weights were fitted** (all three count equally), so there is nothing that could have been tuned on 2020.
- **The U-Net inside is the one with additional inputs.** If it is replaced by a U-Net on the inputs of the ConvLSTM, the map and every number of this page are rebuilt with the same scripts.
- **No maps, no national grid.** The statistics above use the weighted sample, as for the XGBoost model; the ensemble was not scored on the full national grid and is not in the demonstrator.
