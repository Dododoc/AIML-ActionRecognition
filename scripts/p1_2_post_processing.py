"""
p1_2_post_processing.py  (modified)

Provided method (kept, unchanged):
    create_height_corrected_target : per-frame ground alignment (lowest foot index -> y = 0) + clamp y >= 0

Added (see utils/motion_pp.py for the implementation of every step):
    [ADD-0] clip curation       : drop intro/outro/close-up frames, split at scene cuts
    [ADD-1] gap filling         : missing detections are interpolated instead of silently dropped
    [ADD-2] Hampel de-spiking   : single-frame outliers removed
    [ADD-3] root recovery       : pelvis trajectory (m) from 2D landmarks -> jumps exist in the data
    [ADD-4] Butterworth 6 Hz    : zero-phase low-pass (cut-off chosen by experiment, a2_smoothing_experiment.py)
    [ADD-5] bone normalisation  : constant bone lengths
    [ADD-6] clip-level ground   : ONE ground plane per clip instead of per frame (keeps jumps, no clamping)
    [ADD-7] resample to 30 fps  : 24/25/30/60 fps videos share one time base

Outputs (data/processed/<Class>/):
    <clip>_raw.npy     raw world landmarks of the clip                 (T,33,3)  native fps
    <clip>_target.npy  provided method applied to the clip             (T,33,3)  native fps
    <clip>_ours.npy    our pipeline                                    (T',33,3) 30 fps
    <clip>_target.csv / <clip>_ours.csv   Unity CSV (frame, landmark, x, y, z, visibility)
    data/processed_keypoints/<Class>/<clip>.npz   ours in the p1 'data' format (drop-in for p2_create_dataset.py)
    data/processed/summary.json   per-clip bookkeeping

Usage:
    python scripts/p1_2_post_processing.py                 # process everything
    python scripts/p1_2_post_processing.py --view CLIP     # Viser: provided (left) vs ours (right)
"""
import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils import motion_pp as pp

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")
OUT_KP_DIR = os.path.join(ROOT, "data", "processed_keypoints")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------- provided (unchanged)
def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    pts_seq = []
    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts_seq.append(group[["x", "y", "z"]].values)
    return np.array(pts_seq, dtype=np.float64)


create_height_corrected_target = pp.create_height_corrected_target   # identical code, moved to utils


def export_unity_csv(motion, output_path):
    """motion: (T, 33, 3) -> Unity-compatible CSV (vectorised version of the provided function)."""
    T, n, _ = motion.shape
    df = pd.DataFrame({
        "frame": np.repeat(np.arange(T), n),
        "landmark": np.tile(np.arange(n), T),
        "x": motion[..., 0].ravel(), "y": motion[..., 1].ravel(), "z": motion[..., 2].ravel(),
        "visibility": 1.0,
    })
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")


def save_p1_format(motion, path):
    """Save (T,33,3) in the p1 .npz 'data' layout so p2_create_dataset.py can read it unchanged."""
    T, n, _ = motion.shape
    data = np.column_stack([np.repeat(np.arange(T), n), np.tile(np.arange(n), T),
                            motion.reshape(-1, 3), np.ones(T * n)])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, data=data)


# ---------------------------------------------------------------- main
def process_all():
    summary = []
    for npz_path in sorted(glob(os.path.join(RAW_KEYPOINTS_DIR, "*", "*.npz"))):
        cls = os.path.basename(os.path.dirname(npz_path))
        vid = os.path.basename(npz_path)[:-4]
        rec = pp.load_npz(npz_path)
        detected, valid = pp.frame_validity(rec)
        segs = pp.curate_segments(rec)                                  # [ADD-0]
        print(f"[{cls}] {vid}: {rec['F']} frames @ {rec['fps']:.0f} fps, detected {detected.mean():.0%}, "
              f"full-body {valid.mean():.0%}, clips {len(segs)}")
        for k, (s, e) in enumerate(segs):
            clip = f"{vid}_c{k}"
            raw = rec["world"][s:e]
            gap = int(np.isnan(raw[:, 0, 0]).sum())
            raw_filled = pp.fill_gaps(raw)
            target = create_height_corrected_target(raw_filled)        # provided method
            ours, stages, info = pp.process_clip(rec, s, e)              # [ADD-1..7]
            od = os.path.join(OUT_DIR, cls)
            os.makedirs(od, exist_ok=True)
            np.save(os.path.join(od, f"{clip}_raw.npy"), raw_filled)
            np.save(os.path.join(od, f"{clip}_target.npy"), target)
            np.save(os.path.join(od, f"{clip}_ours.npy"), ours)
            np.save(os.path.join(od, f"{clip}_root.npy"), info["root"])
            export_unity_csv(target, os.path.join(od, f"{clip}_target.csv"))
            export_unity_csv(ours, os.path.join(od, f"{clip}_ours.csv"))
            save_p1_format(ours, os.path.join(OUT_KP_DIR, cls, f"{clip}.npz"))
            summary.append(dict(cls=cls, video=vid, clip=clip, start=s, end=e, fps=rec["fps"],
                                n_frames=e - s, gap_frames=gap, outlier_frames=info["n_outlier_frames"],
                                n_out_30fps=len(ours)))
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"\n{len(summary)} clips written to {OUT_DIR}")


def view(clip):
    """Dual Viser view: provided target (left, shifted -0.8 m) vs ours (right, +0.8 m)."""
    from utils.viser_test import PoseViser
    import time
    path = glob(os.path.join(OUT_DIR, "*", f"{clip}_target.npy"))[0]
    target = np.load(path)
    ours = np.load(path.replace("_target.npy", "_ours.npy"))
    fps = [r for r in json.load(open(os.path.join(OUT_DIR, "summary.json"))) if r["clip"] == clip][0]["fps"]
    target = pp.resample(target, fps, 30.0)
    n = min(len(target), len(ours))
    vis = PoseViser(fps=30)
    vis._init_dual_handles()
    off = np.array([0.8, 0, 0])
    while True:
        for t in range(n):
            a, b = target[t] - off, ours[t] - ours[0, [23, 24]].mean(0) * [1, 0, 1] + off
            vis.raw_points.points = a
            vis.raw_lines.points = np.array([[a[i], a[j]] for i, j in pp_connections()])
            vis.refined_points.points = b
            vis.refined_lines.points = np.array([[b[i], b[j]] for i, j in pp_connections()])
            time.sleep(1 / 30)


def pp_connections():
    from utils.viser_test import POSE_CONNECTIONS
    return POSE_CONNECTIONS


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default=None, help="clip name to visualise in Viser")
    args = ap.parse_args()
    if args.view:
        view(args.view)
    else:
        process_all()
