# 3D Motion Data Post-Processing (Assignment 3) · 김건 20225650

> This is the README of Assignment 3, kept for reference. The final project is described in the top-level
> [`README.md`](../README.md). Paths below are relative to the repository root.

The data-preparation stage of the final project (video-based human action recognition).
Classes: **Squat · JumpSquat · JumpingJack · Lunge**, 33 YouTube videos → 42 curated clips.
Report: `report/3DMotion_Report_김건_20225650.pptx`

> **Assignment 3 (3D Motion Data Post-Processing) — for grading**
> - Submitted version: tag `assignment3` (later commits are final-project work)
> - Report (4 slides): `report/3DMotion_Report_김건_20225650.pptx`
> - Modified code: `scripts/p1_create_raw_keypoints.py`, `scripts/p1_2_post_processing.py` (provided method kept as
>   the baseline, our 7-step pipeline added via `process_clip()` in `utils/motion_pp.py`); originals in `scripts/original/`
> - Before/after videos (not in the repo, in the e-class zip): `results/videos/*_compare.mp4` (Viser-style 3D),
>   `results/videos/*_unity.mp4` (source video | Unity character: Raw · Provided · Ours)
> - Key result: provided method fixes the floor but erases every jump; ours keeps the floor, cuts jitter 63 %,
>   fixes bone length (CV 9.3 → 0.95 %) and restores jumps (JumpSquat feet up to 27 cm, physically consistent)
>
> Assignment 4 (project plan): `report/ProjectPlan_김건_20225650.pptx`

## What the problem is

BlazePose `pose_world_landmarks` are **centred at the hip in every frame**:

| | Raw | Provided (`create_height_corrected_target`) | Ours |
|---|---|---|---|
| feet below the floor (% frames) | 100 | 0 | 0 |
| jitter: mean joint acceleration (m/s²) | 25.1 | 26.5 | **9.3** |
| bone-length CV (%) | 9.3 | 9.3 | **0.95** |
| JumpSquat airborne frames / max foot height | – | 0 % / 0 cm | **21 % / 27 cm** |
| false flights in Squat / Lunge (should be 0) | – | 0 / 0 | 4 / 7 % |

The provided method fixes the floor but glues the lowest foot to y = 0 **in every frame**, so every
jump disappears. That removes the very cue that separates JumpSquat from Squat.

## Pipeline (`utils/motion_pp.py`, called by `scripts/p1_2_post_processing.py`)

| step | what | problem | how the setting was chosen |
|---|---|---|---|
| 0 | clip curation | intros, close-ups, scene cuts | from keypoints only (lower body visible, 2D teleport = cut) |
| 1 | gap filling | missing detections were dropped → broken time axis | linear interpolation |
| 2 | left/right swap fix | leg labels flicker in side views | Viterbi on 2D continuity; greedy and 3D versions failed (checked against video) |
| 3 | spike removal | single-frame glitches | ≤ 3 frames, > 10 cm jump or > 30 % long-bone change; a 7-frame Hampel filter erased real arm swings |
| 4 | zero-phase Butterworth | jitter | per-clip cut-off from Winter's residual analysis (mean 3.5 Hz); the 6 Hz hypothesis left 39 % more jitter |
| 5 | bone-length normalisation | bone lengths vary 9 % | keep direction, length = clip median |
| 6 | contact-aware root | no global motion, no jumps | lowest foot = floor + foot height measured in the 2D image; the 1st try (2D pelvis × scale) made feet float in 47 % of Squat frames |
| 7 | resample to 30 fps | 24/25/30/60 fps mixed | linear interpolation |

Validation without ground truth: for a ballistic flight, the time above height θ obeys
`h − θ = g·T²/8`. 82 % of JumpSquat flights fall within 2× of this (median ratio 1.31); all false flights
in Squat/Lunge fall outside it.

## Reproduce

```bash
pip install -r requirements.txt          # Python 3.10 (the conda file used at the time: docs/environment_assignment3.yml.txt)
# videos: data/raw_videos/<Class>/<youtube_id>.mp4 (not uploaded, see data/video_list.txt)
python scripts/p1_create_raw_keypoints.py   # -> data/raw_keypoints/<Class>/*.npz (uploaded)
bash run_assignment3.sh                     # every number and figure of the Assignment 3 report
python report/build_report.py               # rebuilds the pptx from results/*.json
```

| script | output |
|---|---|
| `scripts/p1_create_raw_keypoints.py` | modified: also saves 2D landmarks, fps, resolution; one tracker per video |
| `scripts/p1_2_post_processing.py` | provided method + ours → `data/processed/` (npy, Unity CSV), `data/processed_keypoints/` (p2 input format) |
| `scripts/a1_problem_analysis.py` | problem statistics |
| `scripts/a2_smoothing_experiment.py` | 5 filters × 6 strengths, residual analysis, PSD |
| `scripts/a3_evaluate.py` | Raw / Provided / Ours + ablations, physics check |
| `scripts/a4_classification_check.py` | baseline MLP (p2/p3 settings), video-grouped 5-fold × 3 seeds |
| `scripts/a5_visualize.py`, `a6_viser_snapshot.py` | figures, comparison videos, Viser screenshots |
| `scripts/a9_unity_export.py`, `unity/`, `a10_unity_video.py` | Unity character comparison (see below) |
| `scripts/a8_plan_frames.py`, `report/build_plan.py` | Assignment 4 project-plan slide |
| `scripts/original/` | the provided scripts, unchanged, for diffing |

Viewer: `python scripts/p1_2_post_processing.py --view Azl5tkCzDcc_c0` shows provided (left) and ours (right) in Viser.

## Unity visualisation (Raw | Provided | Ours on the course character)

The course Unity project (2022.3.62f3) opens in Unity 6 (6000.2.4f1) without changes; a copy was upgraded and used.

```bash
python scripts/a9_unity_export.py          # -> data/unity/<clip>/{raw,provided,ours}.csv, all at 30 fps (course CSV format)
cp unity/MotionCompareCapture.cs <UnityProject>/Assets/Editor/
PROJECT=<UnityProject> bash unity/render_all.sh   # Unity batch mode -> results/unity_frames/<clip>/f*.png
python scripts/a10_unity_video.py          # -> results/videos/<clip>_unity.mp4 (source video | Unity)
```

`MotionCompareCapture.cs` puts the same humanoid character (`Ch20_nonPBR.fbx`) three times side by side and drives
it from the CSVs: pelvis frame from hips/shoulders, then each limb bone is rotated so it points along the matching
BlazePose joint pair. A shadow-casting light makes floor contact visible: Raw sinks into the floor, Provided stays on
it even at the jump apex, Ours leaves a gap between feet and shadow. In the editor: *Tools > Motion Compare > Capture*.
