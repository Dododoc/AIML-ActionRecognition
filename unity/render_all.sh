#!/bin/bash
# Render every clip in data/unity/ with Unity (batch mode) -> results/unity_frames/<clip>/f*.png
# UNITY=path/to/Unity.exe  PROJECT=path/to/UnityProject (with Assets/Editor/MotionCompareCapture.cs)
UNITY=${UNITY:-"/c/Program Files/Unity/Hub/Editor/6000.2.4f1/Editor/Unity.exe"}
PROJECT=${PROJECT:-"D:/Projects/AI_ML_UnityProject/AI_ML_Unity_Final/UnityProject_U6"}
cd "$(dirname "$0")/.."
for d in data/unity/*/; do
  clip=$(basename "$d")
  out="results/unity_frames/$clip"; rm -rf "$out"; mkdir -p "$out"
  "$UNITY" -batchmode -quit -projectPath "$PROJECT" -executeMethod MotionCompareCapture.Run \
      -clipDir "$(pwd -W)/$d" -outDir "$(pwd -W)/$out" -logFile "$out/unity.log"
  echo "$clip: $(ls "$out"/*.png | wc -l) frames"
done
