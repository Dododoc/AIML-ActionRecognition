"""
a8_plan_frames.py - one example frame per class with the MediaPipe 2D skeleton drawn on it
(for the project-plan slide). Picks the most characteristic frame inside a curated clip.
    results/figures/plan_frame_<Class>.png
"""
import os, sys
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils import motion_pp as pp

RAW = os.path.join(ROOT, "data", "raw_keypoints")
VID = os.path.join(ROOT, "data", "raw_videos")
FIG = os.path.join(ROOT, "results", "figures")

# (class, video, rule) - rule picks the frame index inside the curated clip from 2D image y (down = +)
PICKS = [
    ("Squat", "2PIPADMFYCA", "hip_low"),        # side view, bottom of the squat
    ("JumpSquat", "Azl5tkCzDcc", "feet_high"),  # apex of a jump
    ("JumpingJack", "uLVt6u15L98", "hands_high"),
    ("Lunge", "LlWTIjqtetY", "hip_low"),
]
COL = {"Squat": (184, 108, 0), "JumpSquat": (46, 87, 228), "JumpingJack": (106, 163, 41), "Lunge": (181, 91, 142)}
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32), (27, 29), (28, 30)]


def pick(img, rule):
    y = img[..., 1]
    if rule == "hip_low":
        s = np.nanmean(y[:, [23, 24]], 1) - np.nanmean(y[:, [27, 28]], 1)   # hip close to ankles
        return int(np.nanargmax(s))
    if rule == "feet_high":
        s = -np.nanmax(y[:, [27, 28, 31, 32]], 1)
        return int(np.nanargmax(s))
    if rule == "hands_high":
        s = np.nanmean(y[:, [11, 12]], 1) - np.nanmean(y[:, [15, 16]], 1)
        return int(np.nanargmax(s))


def main():
    for cls, vid, rule in PICKS:
        rec = pp.load_npz(os.path.join(RAW, cls, vid + ".npz"))
        s, e = pp.curate_segments(rec)[0]
        img = rec["image"][s:e, :, :2] * [rec["W"], rec["H"]]
        k = s + pick(img, rule)
        cap = cv2.VideoCapture(os.path.join(VID, cls, vid + ".mp4"))
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, frame = cap.read()
        cap.release()
        assert ok, (cls, vid, k)
        P = rec["image"][k, :, :2] * [rec["W"], rec["H"]]
        th = max(2, rec["H"] // 160)
        for a, b in EDGES:
            if np.all(np.isfinite(P[[a, b]])):
                cv2.line(frame, tuple(int(v) for v in P[a]), tuple(int(v) for v in P[b]), (255, 255, 255), th + 2, cv2.LINE_AA)
                cv2.line(frame, tuple(int(v) for v in P[a]), tuple(int(v) for v in P[b]), COL[cls], th, cv2.LINE_AA)
        for j in set(sum(EDGES, ())):
            if np.all(np.isfinite(P[j])):
                cv2.circle(frame, tuple(int(v) for v in P[j]), th + 1, (255, 255, 255), -1, cv2.LINE_AA)
        # crop to the person, 4:3 tile
        ok_pts = P[np.all(np.isfinite(P), 1)]
        x0, y0 = ok_pts.min(0); x1, y1 = ok_pts.max(0)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        h = max((y1 - y0) * 1.3, (x1 - x0) * 1.3 * 3 / 4)
        w = h * 4 / 3
        H, W = frame.shape[:2]
        h, w = min(h, H), min(w, W)
        xa = int(np.clip(cx - w / 2, 0, W - w)); ya = int(np.clip(cy - h / 2, 0, H - h))
        tile = cv2.resize(frame[ya:ya + int(h), xa:xa + int(w)], (640, 480), interpolation=cv2.INTER_AREA)
        out = os.path.join(FIG, f"plan_frame_{cls}.png")
        cv2.imwrite(out, tile)
        print("saved", out, "frame", k, f"({k / rec['fps']:.2f} s)")


if __name__ == "__main__":
    main()
