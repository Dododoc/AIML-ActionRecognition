# scripts/p1_create_raw_keypoints.py
"""
Extract BlazePose 3D keypoints from videos.

Changes vs. the provided reference code (marked [MOD]):
  [MOD-1] Local videos in data/raw_videos/<Class>/*.mp4 are processed class by class
          and saved to data/raw_keypoints/<Class>/<name>.npz (folder name = label, as in p2).
  [MOD-2] Besides the original `data` array (frame, landmark, x, y, z, visibility),
          the .npz also stores
             image : (T, 33, 4) normalized image landmarks (x, y, z, visibility), NaN if no detection
             fps, width, height, n_frames
          The 2D image landmarks are needed by the post-processing step to recover the
          root (pelvis) trajectory, which pose_world_landmarks do not contain
          (world landmarks are always centered at the hip midpoint).
  [MOD-3] `--test` reads the self-filmed test videos (data/raw_videos_test/<Class>/*.mp4|.mov) and
          writes data/test_keypoints/<Class>/<name>.npz. These videos are never used for training.
  The pose model settings are unchanged (model_complexity=2, smooth_landmarks=True).
"""
import os
import sys
import glob
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos_test")      # [MOD-3] self-filmed test videos

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose


def make_pose_model():
    # a fresh model per video: the tracker state must not leak between videos
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def download_youtube(url):
    """Kept from the reference code (pytubefix)."""
    from pytubefix import YouTube
    yt = YouTube(url)
    name = yt.title.replace(" ", "_").replace("/", "_")
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension="mp4").first().download(
        output_path=RAW_VIDEO_DIR, filename=f"{name}.mp4")
    print(f"Downloaded -> {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    pose_model = make_pose_model()

    pose_rows = []
    image_lms = []          # [MOD-2]
    frame_idx = 0
    pbar = tqdm(total=total_frames, desc=name[:20], ascii=True, dynamic_ncols=False)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })
            image_lms.append([[l.x, l.y, l.z, l.visibility]
                              for l in res.pose_landmarks.landmark])
        else:
            image_lms.append(np.full((33, 4), np.nan).tolist())   # [MOD-2] keep the gap

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()
    pose_model.close()

    df = pd.DataFrame(pose_rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy(),
             image=np.asarray(image_lms, dtype=np.float32),
             fps=fps, width=width, height=height, n_frames=frame_idx)
    n_det = df["frame"].nunique() if len(df) else 0
    print(f"Saved 3D keypoints -> {out_path}  ({n_det}/{frame_idx} frames detected, {fps:.1f} fps)")


def main():
    # [MOD-1] process every class folder of local videos
    # [MOD-3] --test: self-filmed test videos data/raw_videos_test/<Class>/ -> data/test_keypoints/<Class>/
    args = sys.argv[1:]
    test = "--test" in args
    video_dir, key_dir = (TEST_VIDEO_DIR, RAW_TEST_DIR) if test else (RAW_VIDEO_DIR, RAW_KEYPOINT_DIR)
    class_dirs = sorted(d for d in glob.glob(os.path.join(video_dir, "*"))   # "_..." = archive folders
                        if os.path.isdir(d) and not os.path.basename(d).startswith("_"))
    only = set(a for a in args if not a.startswith("--"))   # optional: ... p1_create_raw_keypoints.py Squat Lunge
    for cdir in class_dirs:
        cname = os.path.basename(cdir)
        if only and cname not in only:
            continue
        out_dir = os.path.join(key_dir, cname)
        os.makedirs(out_dir, exist_ok=True)
        videos = sorted(f for f in glob.glob(os.path.join(cdir, "*"))
                        if os.path.splitext(f)[1].lower() in (".mp4", ".mov"))
        for video_path in videos:
            name = os.path.splitext(os.path.basename(video_path))[0]
            if os.path.exists(os.path.join(out_dir, f"{name}.npz")):
                continue
            extract_3d_keypoints(video_path, out_dir, name)


if __name__ == "__main__":
    main()
