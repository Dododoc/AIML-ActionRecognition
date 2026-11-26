#!/bin/bash
# Reproduce every number and figure of the report (after p1_create_raw_keypoints.py).
set -e
cd "$(dirname "$0")"
PY=${PY:-python}
$PY scripts/p1_2_post_processing.py            # provided + ours -> data/processed, Unity CSV
$PY scripts/a1_problem_analysis.py             # problem statistics          -> results/problem_stats.json
$PY scripts/a2_smoothing_experiment.py         # filter sweep + residual analysis -> results/smoothing_sweep.json
$PY scripts/a3_evaluate.py                     # before/after + ablations    -> results/eval_summary.json
$PY scripts/a4_classification_check.py         # downstream MLP check        -> results/classification_check.json
$PY scripts/a5_visualize.py strip  Azl5tkCzDcc_c0 r1_strip_jumpsquat.png
$PY scripts/a5_visualize.py series Azl5tkCzDcc_c0 r2_jump_timeseries.png
$PY scripts/a5_visualize.py video  Azl5tkCzDcc_c0 2W4ZNSwoW_4_c1 2PIPADMFYCA_c0
