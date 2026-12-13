#!/usr/bin/env bash
# Permutation importance of the U-Net with additional inputs on the 1500 patches of 2020, as for the paper model
# (smolder.evaluation.explain_topk of gains/code_explain, threshold: best F2 of 2019 of the U-Net).
#   RUN=main   all input groups                  -> $R/explain_2020_adaptive_f2.json
#   RUN=slow   three slow inputs together        -> $R/slow_joint/explain_2020_slowjoint.json
#   RUN=smoke  4 patches on the CPU, top 1 %     -> a check that everything runs (nothing is kept)
set -euo pipefail
: "${RUN:?}"
B=/home/saturn/gwgi/gwgi107h/wildfire_data
G=$B/firecastnet/gains
CODE=$G/code_explain
PY=/home/hpc/gwgi/gwgi107h/.conda/envs/firecastnet_py310/bin/python
TAG=unet_inputs_paperloss_seed123
cd $CODE
set -a; source configs/smolder.env; source configs/smolder_new_runs.env; set +a
export MAX_EPOCHS=50 MIN_EPOCHS=50 COSINE_T_MAX=50 LR=3e-4 SLOW_VEG=lai500 USE_FRP=1 USE_BARRA_UV=1 \
       USE_WIND_ALIGN=1 USE_FUEL_AGE=1 FUEL_AGE_LOOKBACK=1095 USE_ELEVATION=1 USE_SLOPE_ASPECT=1 \
       PERFECT_FORECAST=0 USE_VPD_ANOMALY=0 PAST_FIRE_WEIGHT_A=0 PAST_FIRE_DIST_STORE=fire_dist30_continental.zarr
set -a; source $G/inputs_paperloss.env; set +a
unset SLOW_WINDOW_LEGACY
export BACKBONE=unet CAUSAL_INPUTS=1 COMPACT_STATICS=0
export SMOLDER_DATA=$B/firecastnet PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1
MODEL=$(ls $B/checkpoints/experiments/gains/$TAG/job_*/swa.ckpt | head -1)
F=$B/smolder-readme-story/results/experiments/final/$TAG
R=$B/smolder-readme-story/results/experiments/unet/$TAG/test_2020
echo "[explain] $(date) host=$(hostname) RUN=$RUN model=$MODEL"
case $RUN in
  main)
    mkdir -p $R && cd $R
    CKPT=$MODEL EVAL_YEAR=2020 THRESHOLD_FROM=$F/adaptive_budget_2019.json THRESHOLD_CRIT=f2 OUT_TAG=_adaptive_f2 \
      srun --mem=100G $PY -u -W ignore -m smolder.evaluation.explain_topk ;;
  slow)
    mkdir -p $R/slow_joint && cd $R/slow_joint
    CKPT=$MODEL EVAL_YEAR=2020 THRESHOLD_CRIT=f2 OUT_TAG=_slowjoint THRESHOLD_FROM=$F/adaptive_budget_2019.json \
      JOINT_SLOW=1 GROUPS_ONLY="leaf area index (500 m);soil moisture;precipitation;slow inputs together" \
      srun --mem=100G $PY -u -W ignore -m smolder.evaluation.explain_topk ;;
  smoke)
    D=$B/smolder_web_tmp/unet/explain_smoke; mkdir -p $D && cd $D
    CKPT=$MODEL EVAL_YEAR=2020 N_PATCH=4 PER_CLASS=5 JOINT_SLOW=1 $PY -u -W ignore -m smolder.evaluation.explain_topk ;;
esac
echo "[explain] done $(date)"
