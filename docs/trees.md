# Gradient-boosted trees (XGBoost) on the same inputs

Feature extraction, tuning and the comparison with SMOLDER, including the disclosure of which settings were scored on 2020.

[Back to the overview](../README.md)

## Model Type 2: Gradient-Boosted Trees (XGBoost)

Details and scripts: [smolder/trees/README.md](../smolder/trees/README.md). To test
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

Sources: [results/experiments/xgboost_baseline/](../results/experiments/xgboost_baseline/) (initial 6-config grid `A` to `F`) and [results/v26/sources/](../results/v26/sources/) (Optuna Trial 18, fire-only ablation, and moving-block bootstrap comparisons).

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
