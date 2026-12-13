#!/usr/bin/env bash
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/logs/%x_%j.log
#SBATCH --error=/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/logs/%x_%j.log
#
# One variant of the paper's SMOLDER model, changed in a single setting.
# Code: commit ea4e11d (the commit the paper's model was trained on), copied to code_ea4e11d.
# Settings: those the paper's run printed (logs/final_causal_b_1832147.log), then OVERRIDES.
# Same steps as submit_pfw_run.sbatch: train, average the 3 best epochs by val_ap, national
# scoring of 2019, then a paired comparison with the paper's model. Never touches 2020.
#
#   sbatch.tinygpu --job-name=<tag> --export=NONE,TAG=<tag>,SEED=123,OVERRIDES="SOFT_NEG=0.0" submit_gain_run.sbatch
set -euo pipefail
: "${TAG:?}" "${OVERRIDES:=}" "${SEED:=123}"
unset SLURM_EXPORT_ENV
B=/home/saturn/gwgi/gwgi107h/wildfire_data
G=$B/firecastnet/gains
CODE=${CODE_DIR:-$G/code_ea4e11d}                          # code_unet for the U-Net
PY=/home/hpc/gwgi/gwgi107h/.conda/envs/firecastnet_py310/bin/python
RUN_SEED=$SEED
cd $CODE
set -a; source configs/smolder.env; source configs/smolder_new_runs.env; set +a
# the final recipe, as printed by the paper's run
export MAX_EPOCHS=50 MIN_EPOCHS=50 COSINE_T_MAX=50 LR=3e-4 SLOW_VEG=lai500 USE_FRP=1 USE_BARRA_UV=1 \
       USE_WIND_ALIGN=1 USE_FUEL_AGE=1 FUEL_AGE_LOOKBACK=1095 USE_ELEVATION=1 USE_SLOPE_ASPECT=1 \
       PERFECT_FORECAST=0 USE_VPD_ANOMALY=0 ACCUM=4 BATCH_SIZE=2 NUM_WORKERS=16
export SEED=$RUN_SEED PAST_FIRE_WEIGHT_A=0 PAST_FIRE_DIST_STORE=fire_dist30_continental.zarr
for kv in $OVERRIDES; do export "$kv"; done                 # the one setting under test
if [ -n "${EXTRA_ENV:-}" ]; then set -a; source "$EXTRA_ENV"; set +a; fi   # e.g. inputs.env
unset SLOW_WINDOW_LEGACY
export RUN_TAG=experiments/gains/$TAG
export SMOLDER_DATA=$B/firecastnet SMOLDER_RUNS=$B/checkpoints PYTHONPATH=$CODE
RUN_DIR=$SMOLDER_RUNS/$RUN_TAG/job_${SLURM_JOB_ID}
OUT=$G/results/$TAG
SCORES=$B/firecastnet/experiments_scores/${TAG}_2019.npy
mkdir -p $OUT
echo "[gain] $(date) host=$(hostname) TAG=$TAG SEED=$SEED OVERRIDES='$OVERRIDES'"
env | grep -E "^(BACKBONE|TERRAIN|FFDI|SOFT_|POS_WEIGHT|ISOLATION|FIRE_HISTORY|NEW_FIRE|MAX_EPOCHS|MIN_EPOCHS|COSINE|LR=|SEED|SLOW_|FAST_|USE_|CAUSAL|VPD_|AUGMENT|COMPACT|COMPILE|SAMPLES|BATCH|ACCUM|PATCH|DICE|FOCAL|OHEM|WEIGHT_DECAY|FUSE|HIDDEN|KERNEL)" | sort | tr '\n' ' '; echo

# SNAPSHOT=1: score the newest checkpoint of a run that is still training, on every 5th day of 2019.
# The checkpoint is copied first; the training job is not touched.
if [ "${SNAPSHOT:-0}" = "1" ]; then
  LAST=$(ls -t $SMOLDER_RUNS/$RUN_TAG/job_*/lightning_logs/version_0/checkpoints/last.ckpt 2>/dev/null | head -1)
  [ -n "$LAST" ] || { echo "[snapshot] no checkpoint yet"; exit 1; }
  N=$($PY -c "import pandas as pd; m=pd.read_csv('$(dirname $(dirname $LAST))/metrics.csv'); print(int(m.dropna(subset=['val_ap'])['epoch'].max())+1)")
  S=$G/snapshots/$TAG/pass$N; mkdir -p $S; dd if=$LAST of=$S/model.ckpt bs=4M status=none
  echo "[snapshot] $TAG after $N passes"
  cd $S
  CKPT=$S/model.ckpt EVAL_YEAR=2019 DAY_STRIDE=5 SAVE_SCORES=$S/scores.npy WORKERS=${SCORE_WORKERS:-16} \
      srun --mem=100G $PY -u -W ignore -m smolder.evaluation.evaluate_national
  cd $B/firecastnet && $PY -u -W ignore $G/compare_days.py
  exit 0
fi

# A run cut off by the 24 h limit is continued by submitting the same job again (afterany): it does
# nothing if the run is complete, otherwise resumes from last.ckpt or only repeats averaging/scoring.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLOSC_NTHREADS=1      # no thread oversubscription in the loader workers
# MODE=stride5: score every 5th day of 2019 from the averaged model of the finished run, compare with the paper model on those days
if [ "${MODE:-full}" = "stride5" ]; then
  MODEL=$(ls $SMOLDER_RUNS/$RUN_TAG/job_*/swa.ckpt | head -1)
  S=$G/snapshots/$TAG/passfinal; mkdir -p $S; cd $S
  echo "[stride5] model $MODEL"
  CKPT=$MODEL EVAL_YEAR=2019 DAY_STRIDE=5 SAVE_SCORES=$S/scores.npy WORKERS=${SCORE_WORKERS:-16} \
      srun --mem=${SCORE_MEM:-100G} $PY -u -W ignore -m smolder.evaluation.evaluate_national
  cd $B/firecastnet && $PY -u -W ignore $G/compare_days.py
  echo "[stride5] done $(date)"
  exit 0
fi
# MODE=y2020: national scoring of 2020 from the averaged model of the finished run (one scoring, nothing is chosen on it).
# Only to be started after the author has approved scoring the U-Net on 2020.
if [ "${MODE:-full}" = "y2020" ]; then
  MODEL=$(ls $SMOLDER_RUNS/$RUN_TAG/job_*/swa.ckpt | head -1)
  mkdir -p $OUT/test_2020; cd $OUT/test_2020
  echo "[y2020] model $MODEL"
  CKPT=$MODEL EVAL_YEAR=2020 SAVE_SCORES=$B/firecastnet/experiments_scores/${TAG}_2020.npy WORKERS=${SCORE_WORKERS:-12} \
      srun --mem=${SCORE_MEM:-115G} $PY -u -W ignore -m smolder.evaluation.evaluate_national
  echo "[y2020] done $(date)"
  exit 0
fi
if [ -f $OUT/compare_with_paper_model.json ]; then echo "[gain] already complete, nothing to do"; exit 0; fi
PREV=$(ls -d $SMOLDER_RUNS/$RUN_TAG/job_* 2>/dev/null | grep -v "job_${SLURM_JOB_ID}$" || true)
LAST=""; LASTDIR=""; EPOCHS_DONE=0; MODEL=""
for d in $PREV; do
  [ -f $d/swa.ckpt ] && MODEL=$d/swa.ckpt
  if [ -f $d/lightning_logs/version_0/checkpoints/last.ckpt ]; then
    n=$($PY -c "import pandas as pd; m=pd.read_csv('$d/lightning_logs/version_0/metrics.csv'); print(int(m.dropna(subset=['val_ap'])['epoch'].max())+1)" 2>/dev/null || echo 0)
    if [ "$n" -ge "$EPOCHS_DONE" ]; then EPOCHS_DONE=$n; LAST=$d/lightning_logs/version_0/checkpoints/last.ckpt; LASTDIR=$d; fi
  fi
done
if [ -z "$MODEL" ]; then
  if [ "$EPOCHS_DONE" -lt "$MAX_EPOCHS" ]; then
    if [ -n "$LAST" ]; then export RESUME_CKPT=$LAST; echo "[gain] resuming after $EPOCHS_DONE epochs from $LAST"; fi
    srun --mem=100G $PY -u -m smolder.training.train
    LASTDIR=$RUN_DIR
  fi
  mkdir -p $RUN_DIR
  BEST=$(find $PREV $RUN_DIR -name "best-*.ckpt" | sort -t= -k3 -g -r | head -3 | tr "\n" ":")
  echo "[gain] averaging: $BEST"
  CKPTS=$BEST OUT=$RUN_DIR/swa.ckpt $PY -u -m smolder.evaluation.average_checkpoints
  echo "$BEST" > $OUT/averaged_checkpoints.txt
  cp $LASTDIR/lightning_logs/version_0/metrics.csv $OUT/training_metrics.csv 2>/dev/null || true
  cp $LASTDIR/lightning_logs/version_0/hparams.yaml $OUT/hparams.yaml 2>/dev/null || true
  MODEL=$RUN_DIR/swa.ckpt
else
  echo "[gain] reusing the averaged model $MODEL"
fi

cd $OUT
CKPT=$MODEL EVAL_YEAR=2019 SAVE_SCORES=$SCORES WORKERS=${SCORE_WORKERS:-16} \
    srun --mem=${SCORE_MEM:-100G} $PY -u -W ignore -m smolder.evaluation.evaluate_national
cd $B/firecastnet
$PY -u -W ignore $G/compare_on_sample.py $OUT/compare_with_paper_model.json $TAG=$SCORES
echo "[gain] done $(date)"
