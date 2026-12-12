# Installation and use

Commands for training, evaluation, trees and figures, and the layout of the repository.

[Back to the overview](../README.md)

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
FIG_OUT=figures/v28 python figures/make_v28_figures.py   # overview figures as in the paper (PDF and 600 dpi PNG)
FIG_WEB=1 FIG_OUT=figures/readme python figures/make_v28_figures.py   # the same for the README (larger text, 300 dpi PNG)
```

The scripts refuse to evaluate a ConvLSTM checkpoint with inputs it was not
trained with. The overview figures (`figures/v28/` as in the paper, `figures/readme/` with larger text and the map style of the README) are drawn from the stored results by
`figures/make_v28_figures.py` (all but the study area map, which needs the data archives; `results/v28/` holds the
class data of the event figure). Earlier paper figures (`figures/v26/`) and supplementary plots are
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
