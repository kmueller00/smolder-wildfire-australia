# Model Type 2: Gradient-Boosted Trees (XGBoost)

`smolder.trees` trains and evaluates pixel-level gradient-boosted decision trees (`xgboost`, histogram tree method `hist`, `max_bin=256`, `binary:logistic`, `eval_metric=aucpr`) matched strictly to the causal inputs and spatial receptive field of SMOLDER (`ConvLSTMLitDual`).

## Feature Representation (`smolder/trees/features.py`)

Features are extracted directly via `DualWindowDataset.sample_at` over `384 x 384 px` tiles so every variable carries the exact causal lag and preprocessing used by the network. To prevent the tree from exploiting longer-range fire distance than the ConvLSTM can perceive, `fire_dist = exp(-d / 5 px)` is floored at `d = 30 px`.

Three nested feature sets are supported:
* **`all` (`562` features):** full spatiotemporal representation matching SMOLDER:
  1. **Pixel trajectories (`274` features):** all `14` daily fast steps, all `18` 8-day slow steps, `8` static channels, and categorical `landcover` and `climate_zone`.
  2. **Spatial context windows:** integral-image window means out to the two branches' spatial reach (radii `1, 2, 4, 8, 16, 30 px` for fast daily `last`, `mean14`, and 16-day fire union; radii `1, 2, 4, 8, 16, 38 px` for slow `last`, `mean18`, `mean4`, and statics `biomass`, `elevation`, `slope`, `landmask`).
  3. **Directional asymmetry (`N`, `S`, `W`, `E`):** offset windows at `(offset 4, half-width 3 px)` and `(offset 16, half-width 12 px)` for `fire_d0_2` (`last`, `any16d`) and `elevation`.
* **`fire` (`237` features):** fire-record inputs only (`fire_d0_2`, `fire_d1_3`, `fire_d2_4`, `fire_dist`, `fuel_age`, `frp_sum`, `frp_ndet`, `frp_night`, `landmask`).
* **`pixel` (`274` features):** pixel-level trajectories across all inputs with no spatial or directional windows.

## Training and Selection Protocol

* **Training sample (`2015` to `2018`):** every 3rd valid issue day (`STRIDE_TRAIN=3`), taking up to `6,000` fire pixels, `4,000` non-fire land pixels within `30 px` of recent fire, and `4,000` far-land pixels per day (`4,647,835` training rows). Class weights restore sampling shares raised to `weight_power` (`0.0` flat, `0.5` tempered, `0.75` tuned, `1.0` prior).
* **Validation and tuning (`2019` only):** early stopping and hyperparameter selection use strictly **every 5th valid issue day of 2019** (`70` days from `2019-01-14` to `2019-12-25`, `1,220,580` sampled pixels including `256,431` fire pixels). The remaining `279` held-out 2019 days (`4,893,987` sampled pixels) and all `350` days of `2020` play zero role in hyperparameter choice.
* **Initial 6-config grid (`smolder/trees/train_grid.py`):** configs `A` to `F` peaked early for `all` (`61` rounds, config `D`, 2019 `AUC-PR = 0.1939`, 2020 `0.1106`), reached `746` rounds for `fire` (`F`, 2019 `0.1881`, 2020 `0.1074`), and `102` rounds for `pixel` (`D`, 2019 `0.1582`, 2020 `0.0930`). Results in `results/experiments/xgboost_baseline/`.
* **Optuna TPE search (`smolder/trees/tune_optuna.py`):** 30 trials (`21 COMPLETE`, `9 PRUNED`) over `all` inputs. **Trial 18** (`checkpoints/xgboost_tuned_all.ubj`, `checkpoints/xgboost_tuned_all.json`) achieved the highest 70-day 2019 validation `AUC-PR` (`0.2172`) with `best_iteration = 663` (`664` trees), stronger leaf/feature regularization (`min_child_weight = 637.0`, `colsample_bytree = 0.1517`, `colsample_bylevel = 0.9774`, `reg_alpha = 8.3486`, `reg_lambda = 1.0287`, `gamma = 0.0095`, `max_delta_step = 1.0`, `subsample = 0.7867`, `max_depth = 9`, `eta = 0.02318`, `weight_power = 0.75`, patience `324`).
* **Fire-only retraining (`smolder/trees/train_fire_only.py`):** retrained `237` fire features at Trial 18 hyperparameters on 2019 (`best_iteration = 821` / `822` trees; checkpoint `checkpoints/xgboost_tuned_fire.ubj`). Results in `results/v26/sources/`.

## Results and 2020 Scoring Disclosure

Scored on the identical weighted national sample (`all` fire pixels plus `1 in 500` other land pixels; uncertainty by 7-day moving-block bootstrap, `4000` resamples, `seed 0`):

| Model | 2019 AUC-PR | 2019 ROC-AUC | 2019 New AUC-PR | 2020 AUC-PR | 2020 ROC-AUC | 2020 New AUC-PR |
|---|---|---|---|---|---|---|
| Persistence | `0.0597` | `0.9355` | `0.0036` | `0.0346` | `0.9358` | `0.0022` |
| XGBoost, fire inputs (Trial 18 settings) | `0.1954` | `0.9534` | `0.0107` | not scored | not scored | not scored |
| XGBoost, all inputs (Trial 18) | `0.2097` | `0.9578` | `0.0107` | `0.1254` | `0.9619` | `0.0065` |
| SMOLDER (Dual ConvLSTM) | `0.2091` | `0.9299` | `0.0093` | `0.1206` | `0.9302` | `0.0058` |

* **Tree vs SMOLDER difference (`all inputs tuned - SMOLDER`):** `+0.0006` in 2019 (95 % CI `-0.0078` to `+0.0097`; SMOLDER higher on `151/349` days = `43.3 %`) and `+0.0048` in 2020 (95 % CI `-0.0004` to `+0.0094`; SMOLDER higher on `154/350` days = `44.0 %`). On 2019 held-out days (`279` days excluding the 70 selection days), all-input trees score `0.2089` vs SMOLDER `0.2098`.
* **Value beyond the fire record (2019):** `all inputs - fire inputs` = `+0.0144` (95 % CI `+0.0083` to `+0.0222`); `SMOLDER - fire inputs` = `+0.0137` (95 % CI `+0.0066` to `+0.0212`).
* **2020 scoring disclosure:** Four tree settings were evaluated on 2020 (`all_D`, `fire_F`, `pixel_D` in job `4598495`, and `all_OPTUNA` Trial 18 in jobs `4599458`/`4599800`). No 2020 score entered Trial 18 selection. No SMOLDER/tree blend is used as a paper result.

## Running

```bash
# 1. Extract causal pixel features (example for 2019)
set -a; source configs/smolder.env; source configs/smolder_new_runs.env; source configs/smolder_final.env; set +a
COMPACT_STATICS=0 CAUSAL_INPUTS=1 OUT_DIR=/path/to/xgb EVAL_YEAR=2019 \
  SCORES=/path/to/causal_b_50ep_seed123_2019.npy python -m smolder.trees.features

# 2. Tune with Optuna on the 70 validation days of 2019
DATA_DIR=/path/to/xgb VARIANT=all N_TRIALS=30 python -m smolder.trees.tune_optuna

# 3. Retrain fire-only ablation at Trial 18 settings (2019)
SMOLDER_WORK_DIR=/path/to/work python -m smolder.trees.train_fire_only

# 4. Build moving-block bootstrap comparison JSONs
SMOLDER_WORK_DIR=/path/to/work OUT_DIR=results/v26/sources \
  python -m smolder.trees.build_tuned_sources
```
