#!/usr/bin/env bash
#SBATCH --partition=singlenode
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --output=/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/logs/%x_%j.log
#SBATCH --error=/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/logs/%x_%j.log
#
# Test year 2020 for the XGBoost baseline (author's go-ahead of 10 Dec 2026): pixel features of
# 2020, then the models, settings and thresholds chosen on 2019. Nothing is trained or chosen here.
set -euo pipefail
B=/home/saturn/gwgi/gwgi107h/wildfire_data
REPO=$B/firecastnet-australia
PY=/home/hpc/gwgi/gwgi107h/.conda/envs/firecastnet_py310/bin/python
CODE=$B/firecastnet/xgb_baseline/code_of_2019_results   # the scripts as they were for the 2019 results
export CKPT=$REPO/checkpoints/smolder_causal_swa.ckpt
export PYTHONPATH=$CODE SMOLDER_DATA=$B/firecastnet OMP_NUM_THREADS=1 DATA_DIR=$B/firecastnet/xgb_baseline/year2020
cd $B/firecastnet
echo "[tree2020] $(date) host=$(hostname)"
if [ ! -f $DATA_DIR/eval.done ]; then
  (
    set -a; source $REPO/configs/smolder.env; source $REPO/configs/smolder_new_runs.env; source $REPO/configs/smolder_final.env; set +a
    export COMPACT_STATICS=0 CAUSAL_INPUTS=1 OUT_DIR=$DATA_DIR EVAL_YEAR=2020 SPLITS=eval
    export SCORES=$B/firecastnet/experiments_scores/causal_b_50ep_seed123_2020.npy
    $PY -u -W ignore -m smolder.evaluation.tree_features 2>&1 | grep -v "dual-dataset"
  )
fi
cmp $DATA_DIR/feature_names.json $B/firecastnet/xgb_baseline/feature_names.json
cd $CODE
EVAL_YEAR=2020 OUT=$REPO/results/experiments/xgboost_baseline/xgboost_2020.json \
  THRESHOLDS_FROM=$REPO/results/experiments/xgboost_baseline/xgboost_2019.json THREADS=72 OMP_NUM_THREADS=72 \
  $PY -u -W ignore -m smolder.evaluation.tree_eval
echo "[tree2020] done $(date)"
