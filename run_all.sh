#!/bin/bash
# Final project: reproduce every number, table and figure of the report from the keypoint files.
# About 1 h 10 min on a CPU (the cross-validation of E6 and E7 takes most of it). No video is needed.
#   bash run_all.sh            # everything
#   PY=python3 bash run_all.sh # another interpreter
set -e
cd "$(dirname "$0")"
PY=${PY:-python}

# 1. experiments: video-grouped 5-fold x 3 seeds for every row of scripts/experiments.py
$PY scripts/e1_run_experiment.py --all        # -> results/experiments/<ID>.json, _pred.npz, .png
for pair in "B0 E1" "E1 E2" "E3c E3" "E4 E5" "E5 E6" "E6 E7"; do
  $PY scripts/e2_diagnose.py $pair            # did the diagnosed problem shrink? -> compare_<A>_<B>.json
done
$PY scripts/e6_prediction_unit.py E7          # E8: window / 3 windows / whole clip
$PY scripts/e3_experiment_table.py            # -> docs/EXPERIMENT_LOG.md
$PY scripts/e7_video_predictions.py timeline E7
$PY scripts/e0_split_check.py                 # why the split is by video: window split 94% vs video split 68%

# 2. final models: trained on all training videos (seed 42)
$PY scripts/e4_train_final.py B0              # provided baseline  -> checkpoints/B0.pth
$PY scripts/e4_train_final.py E7              # final model        -> checkpoints/E7.pth

# 3. self-filmed test videos (data/test_keypoints): used for neither training nor validation
$PY scripts/e5_test_eval.py B0 E7             # -> results/test/<ID>.json, .png
$PY scripts/e8_test_analysis.py               # failure analysis   -> results/test/analysis.json, .png
$PY scripts/e7_video_predictions.py test-timeline E7

# 4. figures of the report (drawn from the saved results)
$PY scripts/r1_report_figures.py              # -> results/report/*.png
