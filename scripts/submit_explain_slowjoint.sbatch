#!/usr/bin/env bash
#SBATCH --job-name=explain_slowjoint
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/logs/%x_%j.log
#SBATCH --error=/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/logs/%x_%j.log
#
# Input attribution of the final model with the three slow inputs shuffled together,
# on the 1500 patches of 2020 of explain_2020_adaptive_f2.json (same seed, same draws).
# Attribution only, nothing is chosen. The single slow inputs are recomputed as a check.
set -euo pipefail
B=/home/saturn/gwgi/gwgi107h/wildfire_data
REPO=$B/firecastnet-australia
PY=/home/hpc/gwgi/gwgi107h/.conda/envs/firecastnet_py310/bin/python
set -a; source $REPO/configs/smolder.env; source $REPO/configs/smolder_new_runs.env; source $REPO/configs/smolder_final.env; set +a
export SMOLDER_DATA=$B/firecastnet PYTHONPATH=$REPO CAUSAL_INPUTS=1 COMPACT_STATICS=0
OUT=$REPO/results/experiments/smolder/causal_b_50ep_seed123/test_2020/slow_joint
mkdir -p $OUT && cd $OUT
echo "[slowjoint] $(date) host=$(hostname)"
CKPT=$REPO/checkpoints/smolder_causal_swa.ckpt EVAL_YEAR=2020 THRESHOLD_CRIT=f2 OUT_TAG=_slowjoint \
  THRESHOLD_FROM=$REPO/results/experiments/final/causal_b_50ep_seed123/adaptive_budget_2019.json \
  JOINT_SLOW=1 GROUPS_ONLY="leaf area index (500 m);soil moisture;precipitation;slow inputs together" \
  srun --mem=100G $PY -u -W ignore -m smolder.evaluation.explain_topk
echo "[slowjoint] done $(date)"
