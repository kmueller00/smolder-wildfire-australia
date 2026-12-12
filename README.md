# SMOLDER

**S**low-**M**emory **O**perator with **L**inked **D**ual branches for
**E**stimating fire **R**isk: a daily forecast of where wildfire will be
detected in the next three days, for every 1 km pixel of continental
Australia.

![architecture](figures/fig_smolder_architecture.png)

## In short

Every day, the models read what is known about each 1 km pixel of Australia up
to that day (the weather of the last two weeks, the state of vegetation and
soil over the last five months, and where fire has burned recently) and rank
every land pixel for how likely a satellite will detect fire there in the
next three days. Pixels above a fixed threshold chosen on 2019 are flagged.

How good is that? The natural yardstick is **persistence**, the rule a fire
manager would use without any model: "fire is likely next to fire that is
already burning". On the test year 2020, which played no part in building the
models, **SMOLDER** (a dual-branch ConvLSTM):

- flags about half as much land as persistence (0.071 % against 0.140 % of
  Australia per day on average) and still catches more of the fire that
  follows (30.5 % against 27.8 %), with about twice the precision (0.1365
  against 0.0630);
- ranks pixels better than persistence on 348 of 350 days (daily AUC-PR);
- reaches a pooled AUC-PR of 0.1206, 3.3 times that of persistence (0.0361),
  where a random ranking would score the base rate of 0.0317 %.

On the same causal inputs (extracted as 562 pixel, spatial-window, and
directional features), **gradient-boosted trees (Optuna-tuned XGBoost)** match
SMOLDER: AUC-PR `0.210` against `0.209` on 2019 (difference `+0.0006`, 95 %
moving-block CI `-0.0078` to `+0.0097`) and `0.125` against `0.121` on 2020
(difference `+0.0048`, 95 % CI `-0.0004` to `+0.0094`). What the models gain
over persistence can therefore be learned from these inputs by either model
type; further skill gains are more likely to come from new information than from
model architecture.

The validation year 2019, on which both models and their thresholds were chosen,
gives the same picture (SMOLDER AUC-PR `0.2091` against persistence `0.0609`);
fire was more common in 2019, and relative to each year's base rate SMOLDER's
skill is almost identical (`381` and `385` times the base rate).

What neither model can do: predict a fire that starts far from any fire already
burning. Of the fire SMOLDER catches in 2020, 91.1 % lies within 3 km of fire
detected in the last three days, and beyond 10 km (where 41.7 % of 2020 fire
lay) hardly any fire was caught (0.4 % at 10 to 25 km and 0.7 % further away,
persistence none). A lightning strike or a spark leaves no trace in 1 km daily
weather and vegetation data, and none of the static inputs tested changed that.

Every input contains only information that was available on the day the
forecast is issued. This was checked input by input (see
[Keeping later information out of the inputs](#keeping-later-information-out-of-the-inputs)),
because satellite products are often smoothed or gap-filled with later data,
which would make a forecast look better than it can be in practice.

## Multi-day wildfire risk timelapse (2020)

From stored 2020 predictions (`figures/make_timelapse.py`), without re-scoring:
20 consecutive issue days (`2020-11-12` to `2020-12-01`) over a `224 x 224 km`
window in northern Queensland centered on Figure 7 event `well 1`. High
predicted scores (`p >= 0.58`, the 2019 best-F2 alert border in teal) emerge
and cluster dynamically around active `D-2..D` detections, capturing spreading
fronts well beyond persistence's 8-neighbour zone (peaking at `92.5 %` caught
on `2020-11-19` vs `46.4 %` for persistence).

![2020 multi-day wildfire risk timelapse](figures/fig_risk_timelapse_2020.gif)

[Full-resolution MP4 clip (1280 x 720, 988 KB)](figures/fig_risk_timelapse_2020.mp4) | [Static 5-day snapshot strip](figures/fig_risk_timelapse_strip.png)

| | test year 2020: SMOLDER | persistence | validation year 2019: SMOLDER | persistence |
|---|---|---|---|---|
| issue days | 350 | 350 | 349 | 349 |
| base rate | 0.0317 % | | 0.0543 % | |
| pooled AUC-PR | 0.1206 | 0.0361 | 0.2091 | 0.0609 |
| pooled ROC-AUC | 0.9302 | 0.9358 | 0.9299 | 0.9355 |
| days with the higher daily AUC-PR | 99.4 % | | 100 % | |
| at the best-F2 threshold of 2019: fire caught | 30.5 % | 27.8 % | 39.8 % | 33.3 % |
| mean share of land flagged per day | 0.071 % | 0.140 % | 0.111 % | 0.191 % |
| precision | 0.1365 | 0.0630 | 0.1946 | 0.0945 |
| F2 | 0.2445 | 0.1651 | 0.3294 | 0.2214 |

Files: 2020 in `results/experiments/smolder/causal_b_50ep_seed123/test_2020/`
and `results/experiments/final/persistence_2020/`; 2019 in
`results/experiments/final/causal_b_50ep_seed123/` and
`results/experiments/final/persistence_2019/` (`national_<year>.json`,
`comparison_<year>.json`, `adaptive_budget_<year>.json`: adaptive_best).

## Terms used below

- **Issue day D.** The day a forecast is made. The target is fire on days D+1
  to D+3.
- **Base rate.** The share of land pixels that burn in a three-day window:
  0.0543 % in 2019, about one pixel in 1800. Any skill has to be judged
  against this rarity.
- **Persistence.** Ranks every pixel by its distance to the nearest fire
  detected on days D-2 to D. It is hard to beat because fire spreads and is
  re-detected.
- **AUC-PR (average precision).** Summarises how well burning pixels are
  ranked above non-burning ones over all thresholds; a random ranking scores
  the base rate, a perfect one 1. "Pooled" means all days and all land pixels
  of the year are ranked together, as in a national product.
- **Threshold, flagged area.** A pixel is flagged when its score is above one
  threshold, the same on every day. The threshold is chosen on 2019 and used
  unchanged on 2020, so the test year cannot influence it. The flagged area
  therefore changes from day to day with the fire situation.
- **Fire caught (recall), precision, F1, F2.** Fire caught is the share of
  burning pixels that were flagged; precision the share of flagged pixels
  that burned. F1 weighs both equally, F2 counts a missed fire twice as much
  as a false alarm, which suits a warning product. We report both operating
  points; F2 is the main one.
- **Distance bands.** Fire within 3 km, 3 to 10 km and more than 10 km of the
  nearest fire detected on days D-2 to D, to separate fire spreading from
  existing fires from new ignitions.

## Model Type 1: SMOLDER (Dual-Branch ConvLSTM)

Details and runnable setup: [smolder/models/README.md](smolder/models/README.md).

Fire needs fuel that is dry enough and weather that lets it ignite and
spread. The two change on different time scales: the fuel over months, the
fire weather over days. SMOLDER therefore has two branches.

![model inputs](figures/fig_model_inputs.png)

- **Slow branch:** 18 consecutive 8-day steps (144 days): means of leaf area
  index and soil moisture, and sums of precipitation, plus the static layers.
  Input tensor `(18, 384, 384, 11)`.
- **Fast branch:** 14 daily steps of wind (speed and direction), vapour
  pressure deficit, maximum air temperature, NDVI, fire history and distance
  to recent fire, fire radiative power, fuel age (days since the pixel last
  burned) and the alignment of the wind with the direction to the nearest
  fire, plus the static layers. Input tensor `(14, 384, 384, 23)`.
- **Both:** biomass, land mask, elevation, slope, aspect, day of year, and
  land cover and climate zone as learned embeddings (10 channels).

Each branch is a ConvLSTM (one layer, 64 hidden channels, 5 x 5 kernels) that
runs over its time steps. At every fast step, a learned projection of the
slow state is added to the fast state and normalised. With one slow state per
pixel this is what cross-attention reduces to, so the model is formally a
cross-attention fusion with a single key. The fused state and the slow state
(128 channels) go through a 5 x 5 convolution to the score. 1.19 M parameters
(1,187,842).

**Inputs and their timing** (all on the 0.01 degree SMIPS grid, 3474 x 4110 px,
EPSG:4326, origin 112.905 E / 9.005 S):

| input | source | native resolution | as the model reads it on issue day D |
|---|---|---|---|
| fire history (3 maps), distance to recent fire | VIIRS S-NPP 375 m active fire (NASA FIRMS), nominal and high confidence vegetation fires | 375 m, daily | detections up to day D |
| fire radiative power (3 channels) | same | same | sums over days D-2 to D |
| fuel age | same, since 2015 | daily | days since the pixel last burned, up to day D, capped at three years |
| wind speed, u, v | BARRA-C2 (Bureau of Meteorology) | 4.4 km, daily | day D |
| vapour pressure deficit at Tmax | BARRA-C2 | 4.4 km, daily | day D |
| maximum air temperature | BARRA-C2 | 4.4 km, daily | day D |
| NDVI | MODIS MOD09A1 | 500 m, 8-day composites | the newest composite whose 8 days have all passed (7-day lag) |
| leaf area index | HiQ-LAI (Yan et al. 2024) | 500 m, 8-day | delayed by 31 days, because the product is smoothed over three composites on either side |
| soil moisture | SMIPS (TERN) | 1 km, daily | 8-day averages ending on or before D |
| precipitation | ANUClimate 2.0 | 1 km, daily | 8-day sums ending on or before D |
| above-ground biomass | ESA CCI Biomass | 100 m, yearly | the map of the year before |
| land cover | Copernicus LC100 v3.0.1 | 100 m, yearly | the map of two years before (2015 for the first years) |
| elevation, slope, aspect | ETOPO1 | 1 arc-minute | static |
| climate zone | Koppen-Geiger 1991-2020 (Beck et al. 2023) | 1 km | static |

## Training

| setting | value |
|---|---|
| data | 2015 to 2018 for training (1283 issue days), 2019 for validation and every choice, 2020 for the test |
| patches | 384 x 384 px, 2000 per epoch; half of the draws contain at least 45 fire pixels, 30 % contain fire that is absent from the fire history |
| batch | 2, gradient accumulation 4 (effective batch 8) |
| optimiser | AdamW, learning rate 3e-4, weight decay 0.01, cosine schedule over 50 epochs, no early stopping |
| loss | binary cross-entropy on soft labels (fire 0.9, background 0.02), plus 0.3 x Dice for epochs 0 to 2; positive weight annealed from 100 to 20 over 8 epochs; isolated fire pixels weighted up (gamma = 2); auxiliary loss on every fast step (weight 0.3) |
| regularisation | fire-history inputs set to zero for 30 % of samples, so the model also has to learn from weather and fuel |
| weights | mean of the weights of epochs 20, 34 and 37, the three best by validation AP |

Configuration: [configs/smolder.env](configs/smolder.env),
[configs/smolder_new_runs.env](configs/smolder_new_runs.env) and
[configs/smolder_final.env](configs/smolder_final.env); weights:
`checkpoints/smolder_causal_swa.ckpt`.

## Model Type 2: Gradient-Boosted Trees (XGBoost)

Details and scripts: [smolder/trees/README.md](smolder/trees/README.md). To test
whether convolutional spatial recurrence adds skill beyond tabular tree
ensembles on identical inputs, `smolder.trees` builds tabular pixel features
directly from `DualWindowDataset.sample_at` (`384 x 384 px` causal tiles) so
the trees read the exact same values and causal delays as SMOLDER.

| setting | value |
|---|---|
| feature sets | `all` (`562` features), `pixel` (`274` pixel-only trajectories, no spatial windows), `fire` (`237` fire-record features only) |
| spatial & directional context | multiscale integral-image window means out to SMOLDER's spatial reach (`r <= 30 px` fast, `r <= 38 px` slow), plus N/S/E/W fire and elevation windows (`4` and `16 px`); `fire_dist = exp(-d / 5 px)` floored at `30 px` |
| training split (`2015` to `2018`) | every 3rd valid issue day, up to `6,000` fire + `4,000` near (`<= 30 px`) + `4,000` far-land pixels per day (`4,647,835` rows) |
| validation & Optuna search (`2019`) | strictly every 5th valid issue day of 2019 (`70` days from `2019-01-14` to `2019-12-25`, `1,220,580` pixels, `256,431` fire pixels); `279` held-out 2019 days and all `350` days of `2020` excluded from tuning |
| Trial 18 (`checkpoints/xgboost_tuned_all.ubj`, best of 30 trials) | `best_iteration = 663` (`664` trees), `weight_power = 0.75`, `max_depth = 9`, `eta = 0.0232`, `min_child_weight = 637.0`, `colsample_bytree = 0.1517`, `reg_alpha = 8.35`, patience `324` |
| fire-only ablation (`checkpoints/xgboost_tuned_fire.ubj`) | `237` fire-record inputs retrained at Trial 18 settings on `2019` (`best_iteration = 821` / `822` trees) |

Sources: [results/experiments/xgboost_baseline/](results/experiments/xgboost_baseline/) (initial 6-config grid `A` to `F`) and [results/v26/sources/](results/v26/sources/) (Optuna Trial 18, fire-only ablation, and moving-block bootstrap comparisons).

![training of the final model](figures/supplement/fig_training_v2.png)

The loss (weighted binary cross-entropy of the main output, training and validation) falls in steps over
the first 8 epochs while the positive weight is annealed from 100 to 20, and stays level afterwards, so the
loss scale follows the weight and validation AP is the measure of progress. Validation AP rises to about
0.35 by epoch 20 (about 950 times the base rate of 0.037 %) and changes little after that; the run with
random flips and rotations (dashed) ends at the same level. AP for new fire stays below 0.006 throughout.
Numbers: `results/experiments/final/causal_b_50ep_seed123/training_figure_numbers.json`.

## How it is evaluated

SMOLDER runs over the whole continent for every issue day, in overlapping
384 px tiles blended towards the tile centres, and every land pixel of the
year is ranked against every other, as in an operational product. Because
wildfire conditions persist from day to day, uncertainty of daily metrics and
cross-model AUC-PR differences is estimated with a **moving-block bootstrap**
over blocks of 7 consecutive issue days (`4,000` resamples, `seed = 0`). The
evaluation reports:

1. AUC-PR and ROC-AUC, pooled and per day, against persistence on the same
   days, with the share of days on which SMOLDER is higher and a 7-day
   moving-block bootstrap 95 % interval of the difference;
2. pooled AUC-PR, ROC-AUC, new-fire AUC-PR, and moving-block bootstrap
   comparisons between SMOLDER, Optuna-tuned XGBoost (`all` and `fire`
   variants), and persistence scored on the identical weighted national pixel
   sample (all fire pixels plus `1 in 500` other land pixels, weighted back);
3. fire caught, precision, false alarms per fire pixel caught, F1 and F2 at
   the two thresholds chosen on 2019 (best F1, best F2);
4. fire caught by distance to recent fire;
5. which inputs the flagged pixels depend on (permutation importance,
   including joint permutation of all slow inputs), and the conditions of
   caught, missed and falsely flagged pixels;
6. maps and a 20-day 2020 timelapse of wildfire risk clustering.

Model settings and thresholds were fixed on 2019 (or earlier). For SMOLDER,
2020 was evaluated once for a provisional model and once for the final model.
For XGBoost, four tree settings had a 2020 score computed across jobs `4598495`
(3 baseline grid variants) and `4599458`/`4599800` (Optuna Trial 18); Trial 18
was chosen strictly on the 70 validation days of 2019 (`days[::5]`), with zero
2020 input to hyperparameter choice.

## Results

### Validation year 2019

| 2019, 349 issue days | SMOLDER | persistence |
|---|---|---|
| pooled AUC-PR | 0.2091 | 0.0609 |
| mean daily AUC-PR | 0.1808 | 0.0595 |
| pooled ROC-AUC | 0.9299 | 0.9355 |
| AUC-PR for new fire (more than 3 px from fire of days D-2 to D) | 0.0093 | 0.0036 |
| fire caught at 0.5 % of the land | 54.1 % | 46.2 % |
| new fire caught at 0.5 % of the land | 24.9 % | 8.7 % |

SMOLDER has the higher daily AUC-PR on all 349 days (mean difference +0.1212,
7-day moving-block 95 % interval +0.1069 to +0.1362; SMOLDER mean daily AUC-PR
0.1808, 95 % interval 0.1584 to 0.2041). To catch as much fire as persistence does
with 0.5 % of the land, it needs 0.246 % (54 % fewer false alarms).
Persistence has the slightly higher ROC-AUC. In 2020 the gap (0.0058) comes
from fire 10 to 25 km from earlier fire: persistence ranks it above all land
further away by construction, while SMOLDER's proximity input exp(-d/5 km)
has faded there; within each distance band up to 25 km SMOLDER orders the
land better (ROC-AUC 0.86 against 0.70 within 3 km;
`test_2020/roc_by_distance_2020.json`). AUC-PR weighs the few top-ranked
pixels, which matter for a warning.

| 2019, thresholds | SMOLDER best F1 | SMOLDER best F2 | persistence best F1 | persistence best F2 |
|---|---|---|---|---|
| mean area flagged per day | 0.052 % | 0.111 % | 0.138 % | 0.191 % |
| fire caught | 29.2 % | 39.8 % | 28.0 % | 33.3 % |
| precision | 0.3036 | 0.1946 | 0.1100 | 0.0945 |
| false alarms per fire pixel caught | 2.3 | 4.1 | 8.1 | 9.6 |
| F1 | 0.2977 | 0.2615 | 0.1580 | 0.1473 |
| F2 | 0.2943 | 0.3294 | 0.2140 | 0.2214 |

| 2019, best-F2 threshold, fire caught | within 3 km | 3 to 10 km | more than 10 km |
|---|---|---|---|
| share of all fire in the band | 46.3 % | 21.1 % | 32.6 % |
| SMOLDER | 78.5 % | 15.7 % | 0.6 % |
| persistence | 72.0 % | 0.0 % | 0.0 % |

Persistence flags only the pixels that burned on the previous three days and
their eight neighbours at its best-F2 threshold, so it cannot catch anything
further away. SMOLDER's advantage
comes from ranking pixels near fire better and from the 3 to 10 km band;
beyond 10 km neither ranking has useful skill.

Sources: `results/experiments/final/causal_b_50ep_seed123/national_2019.json`,
`comparison_2019.json`, `adaptive_budget_2019.json` (adaptive_best),
`operating_point_2019.json` (bands.fire_share), `report_derived_2019.json`;
persistence in `results/experiments/final/persistence_2019/`.

### Test year 2020

The final model was evaluated once on 2020, with the thresholds of 2019
unchanged.

| 2020, 350 issue days | SMOLDER | persistence |
|---|---|---|
| pooled AUC-PR | 0.1206 | 0.0361 |
| mean daily AUC-PR | 0.1127 | 0.0377 |
| pooled ROC-AUC | 0.9302 | 0.9358 |
| AUC-PR for new fire (more than 3 px from fire of days D-2 to D) | 0.0058 | 0.0022 |
| fire caught at 0.5 % of the land | 45.9 % | 39.3 % |
| new fire caught at 0.5 % of the land | 20.7 % | 8.3 % |

SMOLDER has the higher daily AUC-PR on 348 of 350 days (mean difference
+0.0750, 7-day moving-block 95 % interval +0.0623 to +0.0894; SMOLDER mean
daily AUC-PR 0.1127, 95 % interval 0.0934 to 0.1348).

![national skill](figures/fig_national_skill.png)

*(a) Lift over a random selection against the share of land flagged, mean
over the days of 2020. (b) Daily AUC-PR, 7-day running mean.* Skill follows
the fire seasons: high in the northern dry season and spring, low in late
summer and autumn, when there is little fire to predict.

| 2020, thresholds of 2019 | SMOLDER best F1 | SMOLDER best F2 | persistence best F1 | persistence best F2 |
|---|---|---|---|---|
| mean area flagged per day | 0.028 % | 0.071 % | 0.096 % | 0.140 % |
| fire caught | 21.0 % | 30.5 % | 23.0 % | 27.8 % |
| precision | 0.2374 | 0.1365 | 0.0754 | 0.0630 |
| false alarms per fire pixel caught | 3.2 | 6.3 | 12.3 | 14.9 |
| F1 | 0.2228 | 0.1885 | 0.1135 | 0.1027 |
| F2 | 0.2149 | 0.2445 | 0.1629 | 0.1651 |

The thresholds chosen on 2019 flag less land in 2020 (0.071 % against
0.111 % for SMOLDER) because there was less fire: the flagged area follows
the fire situation, and its daily size is rank-correlated with the amount of
fire that followed (0.78). The threshold is close to the best possible on
2020: no threshold would have reached an F2 above 0.2447 (0.2445 at the 2019
threshold). Fire caught is lower than in 2019 for both rankings (SMOLDER 30.5
against 39.8 %), mainly because more of the 2020 fire lay more than 10 km from
earlier fire (41.7 against 32.6 %), which no ranking catches; this accounts for
about 6 of the 9.4 points, lower catch rates near fire for the rest
(`report_derived_2020.json`: f2_hindsight, decline_from_2019).

![fire caught and false alarms against the area flagged](figures/fig_budget_curves.png)

*(a) Fire caught and (b) false alarms per fire pixel caught against the mean
daily area flagged, 2020. Solid: the same share of land every day; dashed:
one threshold for all days. Circles: the thresholds chosen on 2019 (best F2).* To
catch half of the 2020 fire with one threshold, SMOLDER flags 0.468 % of the
land per day on average and persistence 0.979 %; for three quarters 3.632 %
and 7.015 % (diamonds). Catching 90 % or more needs a fifth of the land or
more for both (`fine_bands_area_2020.json`: area_for_recall).

| 2020, best-F2 threshold, fire caught | within 3 km | 3 to 10 km | more than 10 km |
|---|---|---|---|
| share of all fire in the band | 38.6 % | 19.8 % | 41.7 % |
| SMOLDER | 72.0 % | 12.5 % | 0.6 % |
| persistence | 72.0 % | 0.0 % | 0.0 % |

![fire caught by distance to recent fire](figures/fig_distance_bands.png)

In finer bands (`fine_bands_area_2020.json`), persistence catches all fire
up to 1 km from recent fire and nothing beyond 2 km; SMOLDER catches somewhat
less right at the fire (90 % and 79 %) but 45 % at 2 to 3 km and 24 % at 3 to
5 km. Close to recent fire both rankings catch the same share, but SMOLDER does it
with half the area; between 3 and 10 km only SMOLDER catches fire; beyond
10 km, where 41.7 % of the 2020 fire lay, hardly any fire was caught
(SMOLDER 0.4 % at 10 to 25 km and 0.7 % further away, persistence none).

**Events.** Fire-active 192 x 192 km windows, chosen automatically, at the
thresholds of 2019: where SMOLDER improved most on persistence, and where it
did worst (`event_maps_2020.json`).

Green is fire caught, red fire missed, orange flagged land without fire, grey fire of the three days
before; the number under each panel is the share of the fire of the next three days that was caught.

![events where SMOLDER works well](figures/fig_events_well_2020_v2.png)

Where SMOLDER works well, all four windows are savanna fires in the north.
Persistence flags only the last detections and their direct neighbours; SMOLDER flags
the area into which the fire spreads. On 21 November 2020 (17.6 S 144.6 E, 479 fire
pixels) SMOLDER caught 75.8 % with 290 false alarms, persistence 28.2 % with
689.

![events where SMOLDER works poorly](figures/fig_events_poorly_2020_v2.png)

Where it works poorly, fire appears far from earlier detections or as many
small, scattered fires. On 6 February 2020 (33.0 S 119.6 E, 1065 fire pixels)
the fire was not preceded by detections nearby; SMOLDER caught 0.7 %,
persistence 3.1 %.

**Precision-recall curves and score reliability.** From the stored scores, with the sampling of the
national evaluation (every fire pixel and a 1-in-500 sample of the other pixels; `smolder.evaluation.pr_reliability`,
`figures/make_eval_figures.py`). The AUC-PR of the curves is the one of `national_2019.json` and `national_2020.json`
(SMOLDER 0.209 and 0.121, persistence 0.061 and 0.036). The SMOLDER value of 2019 depends on which random sample of the
non-fire pixels is drawn: five samples give 0.203 to 0.213 (standard deviation 0.005), so the third decimal is not
reliable. Over all pixels (no subsample, 8000 score bins, `roc_by_distance_*.json`) it is 0.205 and 0.128 for SMOLDER,
0.058 and 0.033 for persistence.

![precision-recall curves](figures/supplement/fig_pr_curves.png)

SMOLDER has the higher precision at every recall up to about 0.9 (2.5 to 6 times that of persistence up to a
recall of 0.3, 1.5 to 2.2 times at 0.7 to 0.8); the curves cross at a recall of about 0.9 (2019: 0.90 to 0.91,
2020: 0.88 to 0.90), above which persistence is slightly ahead, as in the pooled ROC-AUC. The circles mark the
threshold chosen on 2019 (best F2), applied to both years.

The score ranks pixels; it is not a probability. In 2020, 97 % of all pixel-days have a mean score of 0.29 to
0.32, yet the fraction of pixels that burned differs by a factor of about 40 among them (0.00006 to 0.002); the
highest 0.01 % of scores (mean 0.91) burned in 37 % of the cases, in 2019 (mean 0.94) in 58 %.

![reliability of the score](figures/supplement/fig_score_reliability.png)

Sources: `results/experiments/smolder/causal_b_50ep_seed123/test_2020/`
(`national_2020.json`, `comparison_2020.json`, `adaptive_budget_2020.json`,
`operating_point_2020.json`, `report_derived_2020.json`, `event_maps_2020.json`),
persistence in `results/experiments/final/persistence_2020/`.

### SMOLDER vs gradient-boosted trees (XGBoost)

To test whether convolutional recurrence adds skill beyond tabular models on
the same inputs, XGBoost models (`smolder.trees`) were trained and compared on
the identical national evaluation sample (`all` fire pixels plus `1 in 500`
other land pixels, weighted back: `6,114,567` pixels across `349` days in
`2019`; `5,586,896` pixels across `350` days in `2020`). Note that on this
shared sample persistence scores `0.060` (`2019`) and `0.035` (`2020`),
differing by ~`0.001` from Table 3 where persistence uses its own sampled stream.

| ranking | AUC-PR 2019 | ROC-AUC 2019 | AUC-PR new 2019 | AUC-PR 2020 | ROC-AUC 2020 | AUC-PR new 2020 |
|---|---|---|---|---|---|---|
| persistence | 0.060 | 0.935 | 0.0036 | 0.035 | 0.936 | 0.0022 |
| trees, fire inputs tuned (`237` features) | 0.195 | 0.953 | 0.0107 | (not scored) | (not scored) | (not scored) |
| trees, all inputs tuned (`562` features) | 0.210 | 0.958 | 0.0107 | 0.125 | 0.962 | 0.0065 |
| SMOLDER (Dual ConvLSTM) | 0.209 | 0.930 | 0.0093 | 0.121 | 0.930 | 0.0058 |

Gradient-boosted trees on the same inputs ranked fire as well as SMOLDER:
`trees all inputs tuned - SMOLDER` = `+0.0006` on 2019 (`95 %` 7-day moving-block
CI `-0.0078` to `+0.0097`; SMOLDER higher on `151/349` days, `43.3 %`) and
`+0.0048` on 2020 (`95 %` CI `-0.0004` to `+0.0094`; SMOLDER higher on `154/350`
days, `44.0 %`). On 2019 held-out days (`279` days excluding the `70` Optuna
selection days), all-input trees score `0.2089` against SMOLDER `0.2098`.
Retraining only the `237` fire-record features at Trial 18 settings reaches
`0.1954` on 2019 (`all - fire` = `+0.0144`, `95 %` CI `+0.0083` to `+0.0222`),
confirming that weather, vegetation and topography add skill beyond fire history
even though the fire record provides most of the gain over persistence.

*2020 scoring disclosure:* Optuna Trial 18 was selected strictly on `70`
validation days of 2019 (`days[::5]`, `2019-01-14` to `2019-12-25`). Across
experiments, four tree settings had a 2020 score computed (`all_D`, `fire_F`,
`pixel_D` in job `4598495`, and Trial 18 `all_OPTUNA` in jobs `4599458` and
`4599800`). The fire-only tuned model was trained and scored on 2019 only, and
no blend of SMOLDER and tree scores is used or reported.
Sources: `results/v26/sources/` (`xgboost_tuned_2019.json`,
`xgboost_tuned_2020.json`, `fire_tuned_2019.json`, `optuna_all_trials.json`).

## What the forecast depends on

To see what the flagged pixels depend on, each input was shuffled across the
land pixels of a patch (every pixel keeps a realistic time series but loses
its location), on 1500 fire-active patches of 2020, and two things were
measured: the share of flagged pixels that are no longer flagged, and the
relative fall of AUC-PR. The patches were also split into 5 blocks of time and
5 regions to check that the result holds across season and space
(`explain_2020_adaptive_f2.json`).

![input importance](figures/fig_explain_importance.png)

| input | flagged pixels no longer flagged | fall of AUC-PR |
|---|---|---|
| fire history | 83.1 % | 52.4 % |
| fire radiative power | 52.0 % | 28.9 % |
| NDVI | 15.8 % | 7.1 % |
| fuel age | 13.3 % | 7.0 % |
| aspect, slope | 7.8 %, 7.5 % | 0.9 %, 1.3 % |
| vapour pressure deficit | 7.0 % | 0.3 % |
| downwind alignment | 5.6 % | 1.2 % |
| biomass, leaf area index | 5.0 %, 4.7 % | 1.0 %, 1.2 % |
| wind direction, wind speed | 3.6 %, 1.6 % | 0.5 %, 0.05 % |
| land cover, climate zone | 2.9 %, 2.2 % | 0.2 %, below 0 |
| maximum air temperature, soil moisture | 2.8 %, 2.7 % | 0.8 %, below 0 |
| elevation, precipitation | 1.0 %, 0.9 % | 0.1 %, below 0 |

The fire inputs decide the selection: fire history and fire radiative power
by far, then fuel age, which is also built from the fire record. Of the
weather and vegetation inputs, only NDVI moves the ranking noticeably.
When the three slow-branch inputs (`LAI`, `soil moisture` and `precipitation`)
are permuted together (`results/v26/sources/explain_2020_slowjoint.json`),
`94.2 %` of flagged pixels remain flagged and pooled sample AUC-PR falls by
`1.0 %` (`0.0101`), about as little as permuting `LAI` alone (`95.3 %` retained,
`1.2 %` drop). Note two methodological caveats: first, inputs are permuted among
pixels of the same `384 x 384` patch, measuring sensitivity to spatial contrast
within a patch rather than whole-patch levels; second, `elevation` was
standardised using whole-grid statistics including the sea floor (`mean = -1261 m`,
`std = 2192 m`), leaving a land standard deviation of `0.087` after scaling
(`results/v26/sources/audit.json`), so low permutation importance does not show
that terrain is irrelevant.

![conditions by forecast outcome](figures/fig_explain_conditions.png)

*Where the outcomes lie: 87.0 % of the caught fire pixels and 78.2 % of the
false alarms are within 3 km of recent fire, while 59.6 % of the missed fire
is more than 10 km away.* Within a climate zone, caught pixels are also drier
than other land: in the temperate zone soil moisture
0.337 against 0.549 and vapour pressure deficit 2.31 against 1.42 kPa
(`explain_figures_numbers.json`).

![what precedes fire](figures/fig_explain_prefire.png)

*Fire SMOLDER caught, fire it missed and its false alarms, each minus other
land of the same patch and day, over the model's look-back window (1500
fire-active patches, outcomes from the stored national scores at the 2019
threshold; 95 % interval over patches; `prefire_inputs_2020_numbers.json`).*
The fire SMOLDER caught burned where the vegetation was greenest and densest
relative to its surroundings (NDVI +0.068, leaf area index +0.24) and the
soil had dried out (soil moisture -0.015 in the last 8-day average). The fire
it missed burned on soil that was moister than the surroundings (+0.006) with
less vegetation (NDVI +0.041, leaf area index +0.13). False alarms lie in
between. Air temperature does not separate caught from missed fire. All
burned pixels had more rain three to four months before, which fits fuel that
grew after a wet period. So the model catches fire where the fuel signals
point to it and, beyond being far from earlier fire, misses fire where these
signals are weak.

## Keeping later information out of the inputs

A forecast for days D+1 to D+3 must not see anything that happened after day
D. Gridded satellite and reanalysis products often break this rule quietly:
composites span several days, products are smoothed over time, gaps are
filled from later observations. Each input was therefore checked against how
it is built, and then in an event study on the inputs exactly as the model
reads them.

**What was found and changed.** NDVI composites that had not yet ended were
replaced by the newest complete composite (7-day lag). HiQ-LAI, which smooths
over three composites on either side, is delayed by 31 days. Land surface
temperature, gap-filled with a spline over the whole year, was replaced by
the maximum air temperature of BARRA-C2. Biomass and land cover use the map
of an earlier year instead of a multi-year mean or mode. The 8-day averages
of the slow branch end on or before the issue day, and no target window
crosses the end of a split. The fire inputs match the raw VIIRS detections
pixel for pixel (`results/leak_audit_fire.json`).

**Event study** (`results/leak_audit_model_inputs_2019.json`,
`tests/leak_audit_model_inputs.py`). Around 320 new fires of 2019 in eight
fire regions, each input is compared between the fire pixel and a ring 15 to
40 px around it, for issue days from 16 days before to 40 days after the
first detection. For an issue day one to three days before the fire, the
fire lies inside the target window, so an input without look-ahead cannot yet
show it.

| input | final inputs: largest abs(z), 1 to 3 days before the fire | earlier inputs (control) |
|---|---|---|
| NDVI | 2.3, clean | 3.0, look-ahead |
| leaf area index | 0.5, clean | 4.7, look-ahead |
| maximum air temperature (earlier: land surface temperature) | 2.4, clean | 2.7 |
| vapour pressure deficit | 1.7, clean | 1.7 |
| wind speed, u, v | 1.6, 1.1, 0.6, clean | same |
| soil moisture, precipitation, biomass | 0.7, 2.0, 0.0, clean | same |

The test finds the look-ahead the fixes removed (NDVI, LAI). It does not flag
the earlier land surface temperature, whose look-ahead shows only from the
issue day on, so it finds strong look-ahead and cannot prove the absence of a
weak one. Removing the look-ahead did not lower the skill on 2019: on the
same 349 days the mean daily AUC-PR is 0.1808 with the final inputs and
0.1799 with the earlier ones (`report_derived_2019.json`, common_days).

## Further analyses

**How far back the inputs carry information**
(`results/lag_analysis_causal.json`, `results/lag_analysis_causal_long.json`).
For each input, the value at day t - lag is compared with fire on days t+1 to
t+3 (ROC-AUC over random pixels and days of 2015 to 2019; note the lag test
uses daily values whereas the slow branch reads 8-day means of LAI and soil
moisture and 8-day sums of precipitation). Soil moisture and precipitation
separate burning from non-burning pixels better the longer the lag, up to the
longest lag tested for them (180 days). LAI and NDVI, tested up to three
years, peak at 180 days; their skill then falls and recurs,
weaker, one and two years later, following the seasonal cycle (LAI 0.7901 at
180 days, 0.7708 at 550 days, 0.6811 at 730 days). Vapour pressure
deficit and maximum air temperature are most informative at lags of days
(best 1 and 10 days). While an earlier lag analysis included 2020, this causal
2015 to 2019 check supports the same split: 144 days in the slow branch and
14 days in the fast branch (`figures/supplement/fig_input_timescales.png`).

**Would perfect weather forecasts help?** A test run received, in addition,
the actual weather of the three target days (maximum wind speed, mean wind
components, maximum vapour pressure deficit, precipitation). Its 2019 AUC-PR
rose only from 0.2062 to 0.2153, and the fire caught at 0.5 % of the land from
54.2 % to 55.2 % (`results/experiments/smolder/full_model_cos40_seed123/`,
`full_model_perfect_forecast_seed123/`). Both runs used the earlier inputs;
the size of the gain is the information. Real forecasts would add less than
this upper bound.

## Limitations

- **New ignitions far from fire are not predictable with these inputs.**
  Skill is concentrated near recent fire: spread, flare-ups and
  re-detection. Fire danger indices, live fuel moisture, roads, population
  and lightning climatology were tested during development and did not
  change this.
- **Labels are satellite detections.** VIIRS misses fires under cloud or
  canopy, small or short-lived fires and fires between overpasses; missed
  detections enter as negatives, both as targets and in the fire history.
- **One validation year, one test year, one training seed.** 2020 includes
  the end of the 2019/20 Black Summer season.
- **The scale may be the wrong one for the predictable part.** In 2020, 58.3 %
  of the fire lay within 10 km of fire of the three days before; SMOLDER
  caught 51.8 % of it (persistence 47.6 %) and almost nothing of the rest
  (`report_derived_2020.json`: within_10km). Fire spread near active fires
  happens at hundreds of metres and hours, below the 1 km daily resolution.
  A model of spread in a window of about 25 km around active fires, at higher
  spatial and temporal resolution (375 m fire detections from both daily
  overpasses or geostationary satellites, hourly weather), is a more
  promising way to forecast that part; where new fires start remains a
  probabilistic problem for fire danger ratings.
- **Scores are rankings, not probabilities.** The positive-class weighting
  (weight 20) and soft target of 0.02 for land without fire place the loss
  minimum at 0.29, compressing the lowest 99 % of pixel-days into 0.29 to 0.32;
  `smolder.evaluation.fit_recalibration` fits an isotonic map on 2019 if
  probabilities are needed.
- **Elevation scaling.** Elevation was standardised with statistics that include
  the sea floor, leaving little variation over land (standard deviation 0.087
  after scaling), so its low permutation importance does not show that terrain
  is irrelevant.

## Earlier versions

Version 1.0 of this repository (September 2026) released a model whose
inputs contained later information in several places (LAI smoothing, the
gap-filled land surface temperature, the newest 8-day average reaching past
the issue day, multi-year biomass and land cover), and an earlier, withdrawn
version had a one-day overlap between the fire-history input and the target.
Its weights are kept as `checkpoints/smolder_v1_swa.ckpt` for reference, and
commit f53c893 holds its code and results. Everything above is from the
final model.

## Data

| Zenodo record | content |
|---|---|
| [10.5281/zenodo.23158319](https://doi.org/10.5281/zenodo.23158319) (version 2.0; all versions: [10.5281/zenodo.21749289](https://doi.org/10.5281/zenodo.21749289)) | every input the final model reads for 2020, 24.1 GB, CC BY-SA 4.0 |

| archive (version 2) | content | size |
|---|---|---|
| `cube_2020_zenodo.tar` | daily cube 2020: 10 m wind speed, the target `y_fire_3d`, land mask, climate zone, elevation, slope, aspect | 0.75 GB |
| `cube_slow_8day_lai500m_lag31.tar` | 8-day averages 2015-2020: LAI 500 m (31-day delay), soil moisture, precipitation | 15.06 GB |
| `fire_inputs_continental.tar` | fire history, fuel age and fire radiative power, 2015-2020 | 4.63 GB |
| `barra_c2_fast_tmax_2020.tar` | BARRA-C2 daily VPD at Tmax, u, v, maximum air temperature, from 31 December 2019 | 2.54 GB |
| `ndvi_composites_2020.tar` | MOD09A1 NDVI composites from December 2019 and the composite each day shows | 1.07 GB |
| `agb_yearly.tar`, `landcover_yearly.tar` | biomass maps 2010 and 2015-2020, land cover maps 2015-2019 | 0.02 GB, 0.01 GB |

Extract every archive into one directory and set `SMOLDER_DATA` to it. That
is enough to run the model on 2020; `tests/test_archive.py` checks that the
inputs built from the archives alone are identical to those built from the
full data (they are, for all 349 issue days). The training and validation
years 2015 to 2019 are not archived because of their size; they are built
from the public sources above with the scripts in `smolder/data/`.

`y_fire_3d` is 1 over the ocean; apply `landmask` before any metric or
distance computation.

The record is licensed CC BY-SA 4.0 because the precipitation is derived
from ANUClimate 2.0 (CC BY-SA 4.0). The other sources are CC BY 4.0 or open
data; please cite them (references below).

## Installation and use

```bash
git clone https://github.com/kmueller00/smolder-wildfire-australia
cd smolder-wildfire-australia
pip install -e .                  # core data + ConvLSTM; add .[trees,video] for XGBoost/timelapse

export SMOLDER_DATA=/path/to/extracted/archives
set -a; source configs/smolder.env; source configs/smolder_new_runs.env; source configs/smolder_final.env; set +a

# ---- Model Type 1: SMOLDER (Dual-Branch ConvLSTM)
python -m smolder.training.train                       # training (needs 2015-2019 inputs)
python -m smolder.evaluation.evaluate_national         # national evaluation of 2020 (~3.5 h on one A100)
python -m smolder.evaluation.explain_topk              # input permutation importance
python tests/test_archive.py                           # verify archives reproduce full-data inputs

# ---- Model Type 2: Gradient-Boosted Trees (XGBoost)
COMPACT_STATICS=0 CAUSAL_INPUTS=1 OUT_DIR=/path/to/xgb EVAL_YEAR=2019 \
  SCORES=/path/to/causal_b_50ep_seed123_2019.npy python -m smolder.trees.features
DATA_DIR=/path/to/xgb VARIANT=all N_TRIALS=30 python -m smolder.trees.tune_optuna
SMOLDER_WORK_DIR=/path/to/work python -m smolder.trees.train_fire_only
SMOLDER_WORK_DIR=/path/to/work OUT_DIR=results/v26/sources \
  python -m smolder.trees.build_tuned_sources

# ---- Figures and 2020 risk timelapse (from stored data / caches)
python figures/make_timelapse.py                       # renders MP4, GIF and snapshot strip
```

The scripts refuse to evaluate a ConvLSTM checkpoint with inputs it was not
trained with. Main paper figures (`figures/v26/`) and supplementary plots are
reproducible from `results/` and cached inputs via `figures/make_v26_figures.py`
and `figures/make_story_figures.py`.

```
smolder/
  data/         shared causal data pipeline, store builders, Zenodo packaging
  models/       Model Type 1: SMOLDER dual-branch ConvLSTM backbone & Lightning modules
  training/     SMOLDER training entry point and SWA checkpointing
  trees/        Model Type 2: XGBoost feature extraction, Optuna search, fire ablation, evaluation
  evaluation/   national scoring, persistence, moving-block bootstrap checks, permutation importance
configs/        configuration of the final SMOLDER ConvLSTM model
checkpoints/    trained weights: smolder_causal_swa.ckpt (ConvLSTM), xgboost_tuned_all.ubj, xgboost_tuned_fire.ubj (plus v1)
scripts/        Slurm job wrappers and entry-point shims (scripts/tree/, verify_v26.py)
results/        evaluation outputs for both SMOLDER (final/, smolder/, v26/) and XGBoost (xgboost_baseline/, v26/sources/)
figures/        paper figures (v26/), supplement plots (supplement/), and 2020 risk timelapse (fig_risk_timelapse_*)
tests/          leak audits, archive reproducibility, causal input and wind alignment tests
```

## References

- Beck, H. E. et al. (2023). High-resolution (1 km) Koppen-Geiger maps for 1901-2099 based on constrained CMIP6 projections. *Scientific Data* 10, 724.
- Buchhorn, M. et al. (2020). Copernicus Global Land Service: Land Cover 100 m, collection 3, epoch 2015-2019. Zenodo.
- Chen, T., Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proc. 22nd ACM SIGKDD*, 785-794. https://doi.org/10.1145/2939672.2939785
- Hutchinson, M. et al. (2021). ANUClimate 2.0. NCI Australia. https://doi.org/10.25914/60a10aa56dd1b
- NOAA National Geophysical Data Center (2009). ETOPO1 1 Arc-Minute Global Relief Model.
- Santoro, M., Cartus, O. ESA Biomass Climate Change Initiative (Biomass_cci): global datasets of forest above-ground biomass. Centre for Environmental Data Analysis.
- Schroeder, W. et al. (2014). The New VIIRS 375 m active fire detection data product. *Remote Sensing of Environment* 143, 85-96.
- Stenson, M. et al. (2021). Soil Moisture Integration and Prediction System (SMIPS). TERN.
- Su, C.-H. et al. (2025). The Australian regional atmospheric reanalysis system, version 2: BARRA2. *Journal of Southern Hemisphere Earth Systems Science* 75, ES25032. https://doi.org/10.1071/ES25032
- Vermote, E. (2021). MODIS/Terra Surface Reflectance 8-Day L3 Global 500m SIN Grid (MOD09A1). NASA LP DAAC.
- Yan, K. et al. (2024). HiQ-LAI: a high-quality reprocessed MODIS leaf area index dataset with better spatiotemporal consistency from 2000 to 2022. *Earth System Science Data* 16, 1601-1622.

## Citation

Please cite the software (metadata in [CITATION.cff](CITATION.cff)) and the
data record above.

```bibtex
@software{mueller_smolder_2026,
  author  = {Müller, Korbinian},
  title   = {SMOLDER: next-3-day wildfire risk for continental Australia at 1 km},
  year    = {2026},
  version = {2.1},
  url     = {https://github.com/kmueller00/smolder-wildfire-australia}
}
```

## License

MIT for the code (see LICENSE). Data: see [Data](#data).
