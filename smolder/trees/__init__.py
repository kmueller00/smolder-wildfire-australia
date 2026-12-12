"""Gradient-boosted tree (XGBoost) baseline models matched to SMOLDER's inputs.

Modules:
  features             Extract 562 pixel, window and directional features from
                       DualWindowDataset using identical causal lags and distance bounds.
  train_grid           Train 6 initial XGBoost configurations (A-F) across variants
                       (all inputs, fire inputs only, pixel-only without spatial windows).
  tune_optuna          Leak-free Optuna TPE hyperparameter search over all 562 inputs,
                       validated strictly on every 5th valid issue day of 2019 (70 days).
  train_fire_only      Retrain fire-input-only trees at the Optuna Trial 18 settings
                       on 2019 for a fair input ablation.
  evaluate             Evaluate trained tree variants alongside SMOLDER and Persistence.
  build_tuned_sources  Generate publication-grade JSON summaries with 7-day moving-block
                       bootstrap intervals (4000 resamples, seed 0).
"""

__all__ = [
    "features",
    "train_grid",
    "tune_optuna",
    "train_fire_only",
    "evaluate",
    "build_tuned_sources",
]
