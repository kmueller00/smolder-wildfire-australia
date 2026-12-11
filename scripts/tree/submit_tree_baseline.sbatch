#!/usr/bin/env bash
#SBATCH --partition=singlenode
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --output=/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/logs/%x_%j.log
#SBATCH --error=/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/logs/%x_%j.log
#
# XGBoost baseline with SMOLDER's inputs and context (smolder/evaluation/tree_*.py).
#   STAGE=features  pixel features of 2015-2018 (training) and of 2019 (evaluation)
#   STAGE=train     one model; VARIANT=all|fire|pixel CONFIG=A..F, or as array job
#   STAGE=eval      best model per variant against SMOLDER and persistence on 2019
set -euo pipefail
: "${STAGE:?}"
B=/home/saturn/gwgi/gwgi107h/wildfire_data
REPO=$B/firecastnet-australia
PY=/home/hpc/gwgi/gwgi107h/.conda/envs/firecastnet_py310/bin/python
export PYTHONPATH=$REPO SMOLDER_DATA=$B/firecastnet OMP_NUM_THREADS=1 DATA_DIR=$B/firecastnet/xgb_baseline
cd $B/firecastnet
echo "[tree] $(date) host=$(hostname) STAGE=$STAGE"
case $STAGE in
  features)
    set -a; source $REPO/configs/smolder.env; source $REPO/configs/smolder_new_runs.env; source $REPO/configs/smolder_final.env; set +a
    export COMPACT_STATICS=0 CAUSAL_INPUTS=1 OUT_DIR=$DATA_DIR EVAL_YEAR=2019
    export SCORES=$B/firecastnet/experiments_scores/causal_b_50ep_seed123_2019.npy
    $PY -u -W ignore -m smolder.evaluation.tree_features 2>&1 | grep -v "dual-dataset" ;;
  train)
    if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
      V=(all fire pixel); C=(A B C D E F)
      export VARIANT=${V[$((SLURM_ARRAY_TASK_ID / 6))]} CONFIG=${C[$((SLURM_ARRAY_TASK_ID % 6))]}
    fi
    THREADS=72 OMP_NUM_THREADS=72 $PY -u -W ignore -m smolder.evaluation.tree_train ;;
  eval)
    cd $REPO
    EVAL_YEAR=2019 OUT=$REPO/results/experiments/xgboost_baseline/xgboost_2019.json THREADS=72 OMP_NUM_THREADS=72 \
      $PY -u -W ignore -m smolder.evaluation.tree_eval ;;
esac
