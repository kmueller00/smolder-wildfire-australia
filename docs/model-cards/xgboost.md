# Model Card: XGBoost Model

Part of the [SMOLDER Model Info Sheet](../../MODEL_INFO_SHEET.md) (Kapoor & Narayanan 2022; Mitchell et al. 2019). Full details: [docs/trees.md](../trees.md).

## 1. Model Identity
- **Name:** XGBoost model (`checkpoints/xgboost_tuned_all.ubj`, Optuna Trial 18).
- **Architecture:** gradient-boosted decision trees (`xgboost==3.2.0`, `best_iteration=663` / `664` trees, `max_depth=9`, `eta=0.0232`, `min_child_weight=637.0`, `colsample_bytree=0.1517`, `reg_alpha=8.35`, `weight_power=0.75`).
- **Features:** `562` tabular features per pixel extracted directly from `DualWindowDataset.sample_at` (`384 x 384 px` causal tiles) so every input value and causal lag matches ConvLSTM exactly, including multiscale integral-image window means (`r <= 30 px` fast, `r <= 38 px` slow) and N/S/E/W directional fire/elevation windows.
- **Training set (2015 to 2018):** every 3rd valid issue day (`4,647,835` rows: up to `6,000` fire + `4,000` near `<= 30 px` + `4,000` far-land pixels per day).
- **Training and tuning cost:** 30-trial Optuna search took `6 h 51 min` (`377.7 min`) on one 72-core CPU node (excluding feature extraction). Full-country daily scoring: ~46 s features + ~212 s prediction on one 72-core CPU node.

## 2. Quantitative Performance (2019 Validation, 2020 Held-Out Test)

Scored on the identical national evaluation sample (`6,114,567` pixel-days in 2019; `5,586,896` in 2020). Thresholds and isotonic map fitted on 2019 only.

| metric | 2019 (val) | 2020 (test) |
|---|---|---|
| Pooled AUC-PR | `0.2097` | `0.1254` |
| Pooled ROC-AUC | `0.9578` | `0.9619` |
| AUC-PR of new fire | `0.0107` | `0.0065` |
| Brier skill (isotonic) | `0.129` (`0.108` to `0.150`) | `0.071` (`0.056` to `0.086`) |
| Deviance explained (McFadden R²) | `0.419` | `0.381` |
| Fire caught at 2019 best-F2 threshold | `40.2 %` | `29.8 %` |
| Share of land flagged | `0.114 %` | `0.067 %` |
| Precision / F2 | `0.192` / `0.330` | `0.140` / `0.243` |
| Difference vs ConvLSTM (95 % 7-day block CI) | `+0.0006` (`-0.0078` to `+0.0097`) | `+0.0048` (`-0.0004` to `+0.0094`) |

## 3. Controls and Ablations (2019 Only)
- **Held-out 2019 days (`279` days excluded from Optuna tuning):** `0.2089` (ConvLSTM `0.2098`).
- **Fire-inputs-only ablation (`237` features, Trial 18 settings, `822` trees):** `0.1954` on 2019 (`all minus fire` = `+0.0144`, 95 % CI `+0.0083` to `+0.0222`). Not scored on 2020.
- **Additional-input ablations (2019 only):** observed lightning, lightning climatology, population, road distance, live fuel moisture, and peak wind added no clear gain; burn-date memory added ~2 %.

## 4. Known Limitations and 2020 Disclosure
- **2020 test-set access disclosure:** Optuna Trial 18 was chosen strictly on `70` days of 2019 (`days[::5]`). Across experiments, **four** XGBoost settings had a 2020 score computed: `all_D`, `fire_F`, `pixel_D` (initial 6-config grid, job `4598495`) and Trial 18 `all_OPTUNA` (jobs `4599458`, `4599800`). No setting or threshold was selected on 2020.
- **Single training run:** no multi-seed spread was computed for XGBoost.
- **Higher deviance explained (R²):** XGBoost leads on R² (`0.381` vs `0.349`) because R² is log-loss-sensitive to low-risk pixels where ConvLSTM scores are compressed by `soft_neg=0.02`; this is a separate calibration/tail property, not an overall ranking advantage.
- **Input dependence (2020 permutation):** leans primarily on FRP (`94.0 %` no longer flagged, `-74 %` AUC-PR) and fire history (`84.5 %`, `-58 %`).
