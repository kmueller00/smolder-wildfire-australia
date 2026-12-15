# SMOLDER Model Info Sheet (Leakage and Reproducibility Disclosure)

This Model Info Sheet follows the reporting framework of **Kapoor and Narayanan (2022)** (*Leakage and the Reproducibility Crisis in ML-based Science*, arXiv:2207.07048) and **Mitchell et al. (2019)** (*Model Cards for Model Reporting*). It documents the shared task, data splits, leakage arguments (`L1` to `L3`), uncertainty quantification, limitations, and computational reproducibility across every model in this repository.

Individual model cards:
- [ConvLSTM (SMOLDER)](docs/model-cards/convlstm.md)
- [XGBoost model](docs/model-cards/xgboost.md)
- [U-Net (additional inputs, plus 2019 same-inputs Run A and full-skip Run B controls)](docs/model-cards/unet.md)

---

## 1. Scientific Claim, Estimand, Intended Use, and Limits (`[R1]`, `[R2]`)

- **Target (estimand):** binary VIIRS active-fire detection at 1 km resolution on any of the next three days (`D+1` to `D+3`) for each land pixel of continental Australia (6,885,750 land pixels per day).
- **Main scientific claim:** a dual-branch ConvLSTM, an Optuna-tuned XGBoost model, and a U-Net all beat a strong domain baseline (persistence) by roughly 3.5x in AUC-PR and Brier skill, and perform **level with each other** (within 95 % moving-block confidence intervals and within the 0.0027 three-seed spread of the ConvLSTM). On 2019, all three model families trained on identical inputs sit within 0.0008 AUC-PR (0.2091 to 0.2099; full-scale skip U-Net Run B reaches 0.2128, interval vs ConvLSTM still crosses zero).
- **Intended use:** scientific benchmark for continental next-3-day fire risk ranking and attribution.
- **Out-of-scope uses:**
  - **Not calibrated probabilities:** neural scores are compressed near 0.29 to 0.32 on 97 % of non-fire land because of `soft_neg = 0.02`; interpret maps as rank classes or post-hoc isotonic-mapped probabilities.
  - **Not operational dispatch or ignition warning:** 41.7 % of 2020 fire occurs more than 10 km from recent fire, and none of the models reliably predicts new ignitions far from earlier fire (89.0 % to 92.8 % of caught fire lies within 3 km of recent fire).
  - **Not validated outside Australia or beyond 2020.**
- **Strong baseline:** persistence (recent fire of days `D-2` to `D`, ranked by negative Euclidean distance).
- **Negative results and dead ends (reported openly to counter `[D2]` publication bias):**
  - Adding six extra input groups (lightning climatology, population, road distance, live fuel moisture, causal FFDI, terrain statistics) added at most +0.0013 AUC-PR to ConvLSTM, +0.0001 to U-Net, and nothing clear to XGBoost on 2019.
  - Removing the loss floor (`soft_neg = 0.0`) lowered ConvLSTM 2019 AUC-PR by -0.0179 (from 0.2091 to 0.1913) while raising ROC-AUC by +0.0174.
  - Switching architectures among ConvLSTM, XGBoost, and standard U-Net did not clearly move AUC-PR on either year.
  - A 3-model rank-mean ensemble gains +0.006 to +0.015 AUC-PR over individual models, but is kept out of main claims and figures because the gain is small relative to maintaining three separate models.

---

## 2. `[L1]` Clean Train-Test Separation (Info Sheet Q9 to Q17)

### `[L1.1]` Train, Validation, and Held-Out Test Split (plus 2020 Access Log)

| split | years | valid issue days | role |
|---|---|---|---|
| Training | 2015 to 2018 | 1,283 | model weight fitting (ConvLSTM, U-Net, XGBoost) |
| Validation / selection | 2019 | 349 | checkpoint averaging (top-3 `val_ap`), XGBoost Optuna tuning (`70` days, `days[::5]`), best-F2 thresholds, risk-class limits, isotonic calibration map, ensemble rank map |
| Held-out test | 2020 | 350 | final evaluation only; nothing was fitted, tuned, or selected on 2020 |

**Complete 2020 Test-Set Access Log** (to address Section 2.2 of Kapoor & Narayanan, where researchers have access to the full dataset):

| model / experiment | times scored on 2020 | details and source |
|---|---|---|
| ConvLSTM (`causal_b_50ep_seed123`) | 1 (final) | scored once after 2019 selection (`results/experiments/final/`); seeds 456 and 789 were scored on 2019 only |
| XGBoost model | 4 settings across experiments | initial 6-config grid scored `all_D`, `fire_F`, `pixel_D` (job `4598495`); Optuna Trial 18 (`all_OPTUNA`, selected strictly on 70 days of 2019) scored once (jobs `4599458`, `4599800`) plus full-grid replay (`demonstrator/`); fire-only tuned XGBoost scored on 2019 only ([docs/trees.md](docs/trees.md)) |
| U-Net (additional inputs, `unet_inputs_paperloss_seed123`) | 1 | scored once on 2020 (job `1909716`, 13 Dec) with checkpoint and thresholds frozen on 2019 ([docs/unet.md](docs/unet.md)) |
| 3-model rank-mean ensemble | 1 | scored once on 2020 (13 Dec) using rank map and thresholds fitted on 2019 only |
| U-Net (paper inputs, Run A), U-Net full-skip (Run B), ConvLSTM (additional inputs), `soft_neg=0`, extra-input ablations | 0 | strictly 2019 only; 2020 never touched |

### `[L1.2]` Pre-Processing Separation
- **Channel standardization:** `smolder/data/channel_stats_2015_2018.json` (MD5 `a0681783712da06e90d8ab5736398005`) was computed strictly on 2015 to 2018 training data and applied unchanged to 2019 and 2020.
- **Imputation and missing data:** no joint train-test imputation is used. Missing static/raster values are masked by the fixed land mask and handled causally per timestep (`nan_to_num` after training-set standardization).
- **Post-hoc calibration and thresholds:** best-F2 operating thresholds, 6-tier risk-class limits, isotonic probability maps, and ensemble rank maps are fitted on 2019 only (2019 probabilistic skill is scored 5-fold out-of-fold in 7-day blocks) and applied frozen to 2020.
- **Known pre-processing caveat disclosed:** elevation was standardized using statistics that included ocean/sea-floor pixels, compressing land elevation variance. This did not leak test data, but it likely depressed elevation permutation importance and is disclosed in the paper and [docs/limitations.md](docs/limitations.md).

### `[L1.3]` Feature Selection and Hyperparameter Tuning Separation
- **XGBoost Optuna search (30 trials):** evaluated strictly on every 5th valid issue day of 2019 (`70` days, `2019-01-14` to `2019-12-25`). The remaining `279` held-out days of 2019 (`0.2089` vs ConvLSTM `0.2098`) and all `350` days of 2020 played no role in selecting Trial 18.
- **Neural models:** hyperparameters were fixed prior to 2020; top-3 checkpoints per run were selected on 2019 validation patches only.
- **Ablations:** all input ablations (fire-only XGBoost, observed lightning, burn-date memory, ConvLSTM extra inputs, U-Net Run A and Run B) were evaluated on 2019 only.

### `[L1.4]` Duplicates and Overlapping Targets
- Each row/pixel-day is uniquely keyed by `(issue_day, row, col)` on the fixed 1 km Australian land grid (`3474 x 4110` raster, `6,885,750` land pixels); there are no duplicate pixel-days.
- Because the target window spans three consecutive days (`D+1` to `D+3`), consecutive issue days share overlapping target windows. This temporal overlap is explicitly handled in uncertainty estimation via a **7-day moving-block bootstrap** (not i.i.d. pixel resampling).

---

## 3. `[L2]` Legitimacy of Every Feature (Info Sheet Q21)

Every input was audited individually for look-ahead bias (temporal smoothing, multi-day composite end dates, gap-filling with future observations, or multi-year static summaries). Full audit and empirical event-study test (~320 new fires in 2019): [docs/leak-audit.md](docs/leak-audit.md) and `tests/leak_audit_model_inputs.py`.

| input group | causal rule enforced | legitimacy justification |
|---|---|---|
| Daily weather (BARRA-C2 Tmax, VPD, 10 m u/v wind, wind speed, downwind alignment) | historical/issue-day values up to day `D` only (`PERFECT_FORECAST=0`); replaced spline-gap-filled LST with BARRA-C2 Tmax | directly observable fire-weather state on issue day `D` |
| Daily vegetation (NDVI) | newest *completed* composite only (7-day lag) | removes look-ahead from ongoing multi-day composites |
| Slow branch (144 days / 18 8-day steps: HiQ-LAI, soil moisture, precipitation) | HiQ-LAI delayed 31 days to clear its 3-composite symmetric smoother; 8-day bins end on or before day `D` | captures seasonal fuel load and drying without future smoothing |
| Fire history and FRP (`D-13` to `D`, distance to recent fire, fuel age up to 1,095 days) | raw VIIRS detections matched pixel-for-pixel up to day `D` (`results/leak_audit_fire.json`) | legitimate for next-3-day spread and continuation; to prevent conflating spread with ignition, we also report `AUC-PR of new fire` and `by distance` |
| Static terrain, land cover, climate zone, biomass | prior-year maps (not multi-year averages covering test years) | fixed or prior-known landscape properties |
| Additional inputs (U-Net 2019/2020 and ConvLSTM 2019 control only: lightning climatology, population, road distance, live fuel moisture, causal FFDI, terrain stats) | climatology/static maps or strictly causal rolling indices up to day `D` | audited causal; shown via 2019 2x2 controls not to drive headline AUC-PR |

---

## 4. `[L3]` Test Set Matches Distribution of Scientific Interest (Q11, Q18 to Q20)

- **`[L3.1]` Temporal leakage:** strictly forward-in-time (`2015-2018 < 2019 < 2020`). No random or k-fold splitting across time is ever used. Every target window (`D+1` to `D+3`) ends inside its own calendar year split (349 valid issue days in 2019, 350 in 2020).
- **`[L3.2]` Train-test non-independence:** the same continental land grid is evaluated across years, and fires persist across days and neighbouring pixels. This matches the scientific claim (forecasting future fire across Australia given past Australian years). To avoid overoptimistic significance tests under spatial/temporal autocorrelation, all confidence intervals use a **7-day moving-block bootstrap over consecutive issue days (4,000 resamples, seed 0)**, and results are disaggregated by climate zone (`arid`, `temperate`, `tropical`), latitude band, and season.
- **`[L3.3]` Sampling bias and distribution shift:**
  - **No spatial selection bias:** all 6,885,750 Australian land pixels are evaluated (zero regional cherry-picking).
  - **Verified negative subsampling:** paired comparisons use all fire pixels plus a 1-in-500 sample of non-fire land pixels weighted back by `500` (`6,114,567` pixel-days in 2019; `5,586,896` in 2020). Sampled AUC-PR matches full-grid national evaluation to four decimal places (ConvLSTM `0.1206` vs `0.1206`; U-Net `0.1247` vs `0.1247`; Run A 2019 `0.2099` vs `0.2099`).
  - **Disclosed distribution shift:** 2020 includes the tail of the 2019/20 Black Summer and has a lower annual base rate (`0.0316 %` vs `0.0543 %` in 2019). Only one test year is evaluated; generalization to other continents or future climate regimes is untested.

---

## 5. Metrics, Uncertainty Quantification, and Computational Reproducibility (`[R4]`, `[R5]`)

- **Metric choice (Sect. 2.5):** accuracy is never used under 0.03 % to 0.05 % class imbalance. Primary metrics are **AUC-PR** (pooled and by distance band), **AUC-PR of new fire**, **Brier skill score** and **deviance explained (McFadden R²)** after out-of-fold / frozen isotonic calibration, and **recall / precision / F2 at fixed land area flagged**. ROC-AUC is reported alongside AUC-PR with explicit notes that high ROC-AUC is dominated by easy low-risk negatives.
- **Uncertainty and significance (Finding 2):** every pairwise model difference reports a 95 % moving-block bootstrap CI (7-day blocks, 4,000 resamples, seed 0). Multi-seed variance is quantified for ConvLSTM (3 seeds: 123, 456, 789; 2019 AUC-PR `0.2091`, `0.2066`, `0.2064`, spread `0.0027`); single-seed status is stated explicitly for XGBoost and all U-Net runs.
- **Computational reproducibility (`[R5]`):**
  - **Pinned environment:** [environment.lock.txt](environment.lock.txt) (Python `3.10.19`, `torch==2.5.1+cu121`, `pytorch-lightning==2.5.0`, `xgboost==3.2.0`, `optuna==4.9.0`, `numpy==1.26.4`, `scikit-learn==1.6.1`, `zarr==2.18.3`).
  - **Data archive:** Zenodo record [10.5281/zenodo.23158319](https://doi.org/10.5281/zenodo.23158319) ([docs/data.md](docs/data.md)).
  - **Stored results and figure scripts:** every number in the README, docs, and paper is read from JSON files in `results/` and reproducible via `figures/make_v28_figures.py` and `results/v28/make_*.py`.
  - **AI assistance disclosure:** code, evaluation scripts, documentation, and the interactive replay were developed with assistance from Claude Code, Claude Cowork, and Google Antigravity; every quantitative claim is verified directly against stored JSON outputs and logs.
