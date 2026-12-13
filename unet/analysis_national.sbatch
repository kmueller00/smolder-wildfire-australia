#!/usr/bin/env bash
#SBATCH --partition=singlenode
#SBATCH --nodes=1
#SBATCH --time=06:00:00
#SBATCH --output=/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/logs/%x_%j.log
#SBATCH --error=/home/saturn/gwgi/gwgi107h/wildfire_data/firecastnet/logs/%x_%j.log
#
# Every national analysis that was made for the paper model (stored scores, CPU only), made again for the U-Net
# (unet_inputs_paperloss_seed123), with the same scripts, the same settings and the same persistence.
#   MODE=ab19    adaptive budget of 2019 (the best F1 and F2 thresholds that all other steps use)
#   MODE=y2019   operating points, fine bands and area, ROC by distance, PR and reliability, diagnostics, comparison
#   MODE=y2020   the same for 2020 with the thresholds of 2019, event maps, inputs before fire
# Usage: sbatch --job-name=unet_ab19 --export=ALL,MODE=ab19 unet_analysis.sbatch
# Results: results/experiments/final/unet_inputs_paperloss_seed123/ (2019) and results/experiments/unet/
# unet_inputs_paperloss_seed123/test_2020/ (2020) of the repository worktree.
set -euo pipefail
: "${MODE:?}"
B=/home/saturn/gwgi/gwgi107h/wildfire_data
REPO=$B/smolder-readme-story
PY=/home/hpc/gwgi/gwgi107h/.conda/envs/firecastnet_py310/bin/python
TAG=unet_inputs_paperloss_seed123
export PYTHONPATH=$REPO SMOLDER_DATA=$B/firecastnet OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd $REPO
set -a; source configs/smolder.env; source configs/smolder_new_runs.env; source configs/smolder_final.env; set +a
export COMPACT_STATICS=0 CAUSAL_INPUTS=1
S=$B/firecastnet/experiments_scores
S19=$S/${TAG}_2019.npy; S20=$S/${TAG}_2020.npy
F=results/experiments/final/$TAG
R=results/experiments/unet/$TAG/test_2020
G=$B/firecastnet/gains/results/$TAG
P19=results/experiments/final/persistence_2019/national_2019_persistence.json
P20=results/experiments/final/persistence_2020/national_2020_persistence.json
mkdir -p $F $R
cp -n $G/national_2019.json $G/national_2019_daily.csv $G/national_2019_maps.npz $F/ 2>/dev/null || true
cp -n $G/test_2020/national_2020.json $G/test_2020/national_2020_daily.csv $G/test_2020/national_2020_maps.npz $R/ 2>/dev/null || true
echo "[unet-analysis] $(date) host=$(hostname) MODE=$MODE"
case $MODE in
  ab19)
    EVAL_YEAR=2019 WORKERS=32 SCORES=$S19 OUT=$F/adaptive_budget_2019 \
      $PY -u -W ignore -m smolder.evaluation.adaptive_budget ;;
  y2019)
    EVAL_YEAR=2019 WORKERS=32 SCORES="unet=$S19" OUT=$F/operating_point_2019 \
      $PY -u -W ignore -m smolder.evaluation.operating_point
    EVAL_YEAR=2019 SCORES=$S19 THRESHOLDS_FROM=$F/adaptive_budget_2019.json OUT=$F/fine_bands_area_2019.json WORKERS=32 \
      $PY -u -W ignore -m smolder.evaluation.fine_bands_area
    EVAL_YEAR=2019 SCORES=$S19 OUT=$F/roc_by_distance_2019.json WORKERS=32 \
      $PY -u -W ignore -m smolder.evaluation.roc_by_distance
    EVAL_YEAR=2019 SCORES=$S19 THRESHOLDS_FROM=$F/adaptive_budget_2019.json ADAPTIVE=$F/adaptive_budget_2019.json \
      NATIONAL=$F/national_2019.json NATIONAL_PERS=$P19 OUT=$F/pr_reliability_2019.json \
      OUT_NPZ=$B/smolder_web_tmp/unet/pr_curves_2019.npz WORKERS=32 \
      $PY -u -W ignore -m smolder.evaluation.pr_reliability
    EVAL_YEAR=2019 SCORES=$S19 OUT=$F/distance_band_diagnostic_2019.json WORKERS=16 \
      $PY -u -W ignore -m smolder.evaluation.distance_band_diagnostic
    EVAL_YEAR=2019 SCORES=$S19 BLEND=0 OUT=$F/fire_distance_2019.json WORKERS=16 \
      $PY -u -W ignore -m smolder.evaluation.fire_distance_diagnostics
    RUNS="persistence=$P19,U-Net=$F/national_2019.json" REF=persistence OUT=$F/comparison_2019 \
      $PY -u -W ignore -m smolder.evaluation.compare_national
    YEAR=2019 RUN_DIR=$REPO/$F PERSIST=$REPO/$P19 OUT=$REPO/$F/report_derived_2019.json \
      $PY -u -W ignore -m smolder.evaluation.report_derived || echo "[unet-analysis] report_derived 2019 failed, not needed" ;;
  y2020)
    EVAL_YEAR=2020 WORKERS=32 SCORES=$S20 THRESHOLDS_FROM=$F/adaptive_budget_2019.json OUT=$R/adaptive_budget_2020 \
      $PY -u -W ignore -m smolder.evaluation.adaptive_budget
    EVAL_YEAR=2020 WORKERS=32 SCORES="unet=$S20" OUT=$R/operating_point_2020 \
      $PY -u -W ignore -m smolder.evaluation.operating_point
    EVAL_YEAR=2020 SCORES=$S20 THRESHOLDS_FROM=$F/adaptive_budget_2019.json OUT=$R/fine_bands_area_2020.json WORKERS=32 \
      $PY -u -W ignore -m smolder.evaluation.fine_bands_area
    EVAL_YEAR=2020 SCORES=$S20 OUT=$R/roc_by_distance_2020.json WORKERS=32 \
      $PY -u -W ignore -m smolder.evaluation.roc_by_distance
    EVAL_YEAR=2020 SCORES=$S20 THRESHOLDS_FROM=$F/adaptive_budget_2019.json ADAPTIVE=$R/adaptive_budget_2020.json \
      NATIONAL=$R/national_2020.json NATIONAL_PERS=$P20 OUT=$R/pr_reliability_2020.json \
      OUT_NPZ=$B/smolder_web_tmp/unet/pr_curves_2020.npz EXTRA_SEEDS=0 WORKERS=32 \
      $PY -u -W ignore -m smolder.evaluation.pr_reliability
    EVAL_YEAR=2020 SCORES=$S20 OUT=$R/distance_band_diagnostic_2020.json WORKERS=16 \
      $PY -u -W ignore -m smolder.evaluation.distance_band_diagnostic
    EVAL_YEAR=2020 SCORES=$S20 BLEND=0 OUT=$R/fire_distance_2020.json WORKERS=16 \
      $PY -u -W ignore -m smolder.evaluation.fire_distance_diagnostics
    RUNS="persistence=$P20,U-Net=$R/national_2020.json" REF=persistence OUT=$R/comparison_2020 \
      $PY -u -W ignore -m smolder.evaluation.compare_national
    YEAR=2020 RUN_DIR=$REPO/$R PERSIST=$REPO/$P20 OUT=$REPO/$R/report_derived_2020.json \
      $PY -u -W ignore -m smolder.evaluation.report_derived || echo "[unet-analysis] report_derived 2020 failed, not needed"
    EVAL_YEAR=2020 SCORES=$S20 THRESHOLDS_FROM=$F/adaptive_budget_2019.json OUT=$R/prefire_inputs_2020_pixels.csv.gz WORKERS=24 \
      $PY -u -W ignore -m smolder.evaluation.prefire_inputs 2>&1 | grep -v dual-dataset || true
    (cd figures && YEAR=2020 WORKERS=32 EVENT_SCORES=$S20 THRESHOLDS_FROM=$REPO/$F/adaptive_budget_2019.json \
       EVENT_CACHE=$B/smolder_web_tmp/unet/event_maps_2020_unet.npz EVENT_RES=$REPO/$R $PY -u -W ignore make_event_maps.py --compute && \
     YEAR=2020 EVENT_CACHE=$B/smolder_web_tmp/unet/event_maps_2020_unet.npz THRESHOLDS_FROM=$REPO/$F/adaptive_budget_2019.json \
       EVENT_RES=$REPO/$R $PY -u -W ignore make_event_maps.py --table) || echo "[unet-analysis] event maps failed, see log" ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
echo "[unet-analysis] done $(date)"
