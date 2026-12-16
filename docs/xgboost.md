# The XGBoost model on the same inputs

Feature extraction, tuning and the comparison with ConvLSTM, including the disclosure of which settings were scored on 2020.

[Back to the overview](../README.md)

## Model Type 2: XGBoost model

Details and scripts: [smolder/trees/README.md](../smolder/trees/README.md). To test
whether convolutional spatial recurrence adds skill beyond tabular
models on identical inputs, `smolder.trees` builds tabular pixel features
directly from `DualWindowDataset.sample_at` (`384 x 384 px` causal tiles) so
the XGBoost model reads the exact same values and causal delays as ConvLSTM.

| setting | value |
|---|---|
| feature sets | `all` (`562` features), `pixel` (`274` pixel-only trajectories, no spatial windows), `fire` (`237` fire-record features only) |
| spatial & directional context | multiscale integral-image window means out to ConvLSTM's spatial reach (`r <= 30 px` fast, `r <= 38 px` slow), plus N/S/E/W fire and elevation windows (`4` and `16 px`); `fire_dist = exp(-d / 5 px)` floored at `30 px` |
| training split (`2015` to `2018`) | every 3rd valid issue day, up to `6,000` fire + `4,000` near (`<= 30 px`) + `4,000` far-land pixels per day (`4,647,835` rows) |
| validation & Optuna search (`2019`) | strictly every 5th valid issue day of 2019 (`70` days from `2019-01-14` to `2019-12-25`, `1,220,580` pixels, `256,431` fire pixels); `279` held-out 2019 days and all `350` days of `2020` excluded from tuning |
| Trial 18 (`checkpoints/xgboost_tuned_all.ubj`, best of 30 trials) | `best_iteration = 663` (`664` trees), `weight_power = 0.75`, `max_depth = 9`, `eta = 0.0232`, `min_child_weight = 637.0`, `colsample_bytree = 0.1517`, `reg_alpha = 8.35`, patience `324` |
| fire-only ablation (`checkpoints/xgboost_tuned_fire.ubj`) | `237` fire-record inputs retrained at Trial 18 settings on `2019` (`best_iteration = 821` / `822` trees) |

Sources: [results/experiments/xgboost_baseline/](../results/experiments/xgboost_baseline/) (initial 6-config grid `A` to `F`) and [results/v26/sources/](../results/v26/sources/) (Optuna Trial 18, fire-only ablation, and moving-block bootstrap comparisons).

### ConvLSTM vs the XGBoost model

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
| XGBoost model, fire inputs tuned (`237` features) | 0.195 | 0.953 | 0.0107 | (not scored) | (not scored) | (not scored) |
| XGBoost model, all inputs tuned (`562` features) | 0.210 | 0.958 | 0.0107 | 0.125 | 0.962 | 0.0065 |
| ConvLSTM (dual-branch) | 0.209 | 0.930 | 0.0093 | 0.121 | 0.930 | 0.0058 |

The XGBoost model on the same inputs ranked fire as well as ConvLSTM:
`XGBoost model all inputs tuned - ConvLSTM` = `+0.0006` on 2019 (`95 %` 7-day moving-block
CI `-0.0078` to `+0.0097`; ConvLSTM higher on `151/349` days, `43.3 %`) and
`+0.0048` on 2020 (`95 %` CI `-0.0004` to `+0.0094`; ConvLSTM higher on `154/350`
days, `44.0 %`). On 2019 held-out days (`279` days excluding the `70` Optuna
selection days), the all-input XGBoost model scores `0.2089` against ConvLSTM `0.2098`.
Retraining only the `237` fire-record features at Trial 18 settings reaches
`0.1954` on 2019 (`all - fire` = `+0.0144`, `95 %` CI `+0.0083` to `+0.0222`),
confirming that weather, vegetation and topography add skill beyond fire history
even though the fire record provides most of the gain over persistence.

*2020 scoring disclosure:* Optuna Trial 18 was selected strictly on `70`
validation days of 2019 (`days[::5]`, `2019-01-14` to `2019-12-25`). Across
experiments, four XGBoost settings had a 2020 score computed (`all_D`, `fire_F`,
`pixel_D` in job `4598495`, and Trial 18 `all_OPTUNA` in jobs `4599458` and
`4599800`). The fire-only tuned model was trained and scored on 2019 only, and
a mean of the ConvLSTM and XGBoost scores was computed once on 2020 in the first
comparison (0.124, `results/experiments/xgboost_baseline/xgboost_2020.json`); no result
of this repository uses it.
Sources: `results/v26/sources/` (`xgboost_tuned_2019.json`,
`xgboost_tuned_2020.json`, `fire_tuned_2019.json`, `optuna_all_trials.json`).

## Scored as probabilities: Brier skill and R²

Script: [results/v28/make_probabilistic_skill.py](../results/v28/make_probabilistic_skill.py), numbers:
[results/v28/probabilistic_skill.json](../results/v28/probabilistic_skill.json).

Plain R² (squared correlation or `1 - SSE/SST` of the score against fire) is not used. The outcome is yes or no and
occurs in 0.03 to 0.05 % of pixel-days, and the scores are rankings, not probabilities (97 % of the ConvLSTM scores lie
between 0.29 and 0.32), so it would be close to zero for every model and say nothing about the ranking. Instead each
ranking is turned into a probability by a monotone (isotonic) map from score to the observed fire frequency, weighted
like the national evaluation sample, and two skill measures are computed:

- **Brier skill** = 1 - BS(model) / BS(reference), the gain over always forecasting the constant base rate of the data
  the map was fitted on (known in advance).
- **R², deviance explained** (McFadden) = 1 - log loss(model) / log loss(reference). Probabilities are limited to 1e-5
  and 1 - 1e-5.

2019 is scored out of fold (blocks of 7 consecutive issue days dealt into 5 folds; each fold is mapped with the other
four, so adjacent blocks share at most the three day overlap of the targets). For 2020 the map is fitted on the whole
2019 sample and applied once; 2020 was not used to choose anything. Intervals are 95 % intervals of a moving-block
bootstrap over 7 consecutive issue days (4,000 resamples, seed 0). Persistence scores were rounded to 3 decimals so that
the tie breaker of the stored score does not enter the map.

| ranking | Brier skill 2019 | R² 2019 | Brier skill 2020 | R² 2020 |
|---|---|---|---|---|
| persistence | 0.040 (0.030 to 0.049) | 0.321 (0.295 to 0.347) | 0.017 (0.010 to 0.025) | 0.284 (0.261 to 0.304) |
| XGBoost model, all inputs | 0.129 (0.108 to 0.150) | 0.419 (0.397 to 0.446) | 0.071 (0.056 to 0.086) | 0.381 (0.361 to 0.399) |
| ConvLSTM | 0.128 (0.107 to 0.147) | 0.396 (0.373 to 0.423) | 0.067 (0.053 to 0.083) | 0.349 (0.328 to 0.368) |

| difference | Brier skill 2019 | R² 2019 | Brier skill 2020 | R² 2020 |
|---|---|---|---|---|
| ConvLSTM minus persistence | 0.087 (0.075 to 0.099) | 0.076 (0.070 to 0.083) | 0.050 (0.042 to 0.059) | 0.065 (0.058 to 0.072) |
| XGBoost model minus persistence | 0.089 (0.076 to 0.102) | 0.098 (0.094 to 0.106) | 0.054 (0.046 to 0.062) | 0.097 (0.091 to 0.103) |
| XGBoost model minus ConvLSTM | 0.002 (-0.003 to 0.007) | 0.023 (0.019 to 0.028) | 0.004 (-0.001 to 0.007) | 0.032 (0.028 to 0.036) |

Base rates: 0.0543 % in 2019 and 0.0316 % in 2020. Measured against the base rate of 2020
itself (hindsight) the 2020 Brier skills are 0.017 (persistence), 0.071 (XGBoost model) and
0.067 (ConvLSTM) and the R² values 0.270, 0.369 and 0.336.

Reading: Brier skill is small for all three because fire is rare and most of the squared error comes from the few
fire pixels, but both models have three to four times the skill of persistence. The XGBoost model and ConvLSTM tie on Brier skill;
the XGBoost model is ahead on R², which is a log loss and therefore weighs the many low risk pixels. ConvLSTM's scores are
compressed into 0.29 to 0.32 there (loss floor, see [limitations](limitations.md)); whether the floor explains the gap
has not been tested. The fire-only XGBoost model was not
scored this way.
