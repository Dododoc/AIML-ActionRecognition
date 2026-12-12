"""
See, video by video, what the model predicts over time.

  Training videos (cross-validation predictions: every window is predicted by a fold model that never saw
  that video, averaged over the 3 seeds):
    python scripts/e7_video_predictions.py timeline E7                 # all videos on one figure
    python scripts/e7_video_predictions.py video E7 hOzIP_sDfU0        # overlay MP4 for one video
    python scripts/e7_video_predictions.py video E7 --all              # overlay MP4 for every video

  Self-filmed test videos (final model checkpoints/<ID>.pth) - also used for the demo:
    python scripts/e7_video_predictions.py test-timeline E7
    python scripts/e7_video_predictions.py test-video E7 --all

Shown label = average class probability of 3 neighbouring windows (~3 s, E8). Frames without a judged
window (standing still, person not fully visible, before the first window) are marked "-".
Outputs: results/videos/ (MP4, NOT committed: contains the source videos) and results/experiments/*.png.
"""
import glob
import json
import os
import sys

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from e6_prediction_unit import smooth_probs  # noqa: E402
from utils import motion_pp as pp  # noqa: E402
from utils.exp_core import OUT_DIR, _windows, predict_proba  # noqa: E402
from utils.exp_data import CLASSES, _clips_from_file  # noqa: E402
from utils.plot_style import plt, C_TEXT  # noqa: E402

VID_DIR = os.path.join(ROOT, "results", "videos")
SRC = {"train": (os.path.join(ROOT, "data", "raw_keypoints"), os.path.join(ROOT, "data", "raw_videos")),
       "test": (os.path.join(ROOT, "data", "test_keypoints"), os.path.join(ROOT, "data", "raw_videos_test"))}
COLORS = ["#006CB8", "#F08A24", "#2E9E5B", "#B0418F"]          # Squat, JumpSquat, JumpingJack, Lunge
NONE_COLOR = "#D5DAE0"
K_SMOOTH = 3
FONT = "C:/Windows/Fonts/malgun.ttf"
FONT_B = "C:/Windows/Fonts/malgunbd.ttf"
BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (27, 31), (24, 26), (26, 28), (28, 32), (27, 29), (28, 30), (0, 11), (0, 12)]


def hex2rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


# ----------------------------------------------------------------------------------------------------
# window probabilities -> per-frame labels of the original video
# ----------------------------------------------------------------------------------------------------
def segment_starts(npz_path):
    """Video frame where each curated segment (clip <video>_c<k>) starts, and the video fps."""
    rec = pp.load_npz(npz_path)
    return [s for s, _ in pp.curate_segments(rec)], rec


def frame_labels(n_frames, fps, seg_start, clip, start, probs, seq_len, stride):
    """Per video frame: smoothed class probabilities (NaN where no window is judged).
    Window `start` is in the clip's 30 fps time; clip k starts at video frame seg_start[k]."""
    P = smooth_probs(probs, clip, start, K_SMOOTH, stride)
    out = np.full((n_frames, len(CLASSES)), np.nan)
    best = np.full(n_frames, np.inf)
    for c, s30, p in zip(clip, start, P):
        k = int(c.rsplit("_c", 1)[1])
        f0 = seg_start[k] + s30 * fps / 30.0                       # window in video frames
        f1 = f0 + seq_len * fps / 30.0
        mid = (f0 + f1) / 2
        for f in range(max(0, int(np.ceil(f0))), min(n_frames, int(f1))):
            d = abs(f - mid)
            if d < best[f]:                                          # nearest window centre wins
                best[f], out[f] = d, p
    return out


def cv_predictions(exp_id):
    with open(os.path.join(OUT_DIR, f"{exp_id}.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)["cfg"]
    p = np.load(os.path.join(OUT_DIR, f"{exp_id}_pred.npz"))
    return cfg, dict(probs=p["probs"].mean(0), y=p["y"], video=p["video"], clip=p["clip"], start=p["start"])


def model_predictions(exp_id, npz_path):
    import torch
    from utils.exp_models import build_model
    ck = torch.load(os.path.join(ROOT, "checkpoints", f"{exp_id}.pth"), weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg["model"], *ck["input_shape"], len(ck["classes"]))
    model.load_state_dict(ck["state_dict"]); model.eval()
    w = _windows(_clips_from_file(npz_path, cfg["prep"]), cfg)
    probs = predict_proba(model, w["F"]) if len(w["y"]) else np.zeros((0, len(CLASSES)), np.float32)
    return cfg, dict(probs=probs, y=w["y"], video=w["video"], clip=w["clip"], start=w["start"])


def items(split):
    """(class, name, keypoint path, video path or None) for every keypoint file of a split."""
    kp_dir, vid_dir = SRC[split]
    out = []
    for cls in CLASSES:
        for f in sorted(glob.glob(os.path.join(kp_dir, cls, "*.npz"))):
            name = os.path.basename(f)[:-4]
            vids = [v for e in (".mp4", ".mov", ".MP4", ".MOV")
                    for v in [os.path.join(vid_dir, cls, name + e)] if os.path.exists(v)]
            out.append((cls, name, f, vids[0] if vids else None))
    return out


def video_frame_probs(exp_id, split, cls, name, npz_path, cv=None):
    if split == "train":
        cfg, pr = cv
        m = pr["video"] == name
        pr = {k: v[m] for k, v in pr.items()}
    else:
        cfg, pr = model_predictions(exp_id, npz_path)
    seg_start, rec = segment_starts(npz_path)
    fp = frame_labels(rec["F"], rec["fps"], seg_start, pr["clip"], pr["start"], pr["probs"],
                      cfg["seq_len"], cfg["stride"])
    return fp, rec


# ----------------------------------------------------------------------------------------------------
# overview figure: one row per video
# ----------------------------------------------------------------------------------------------------
def timeline(exp_id, split):
    cv = cv_predictions(exp_id) if split == "train" else None
    rows = []
    for cls, name, f, _ in items(split):
        fp, rec = video_frame_probs(exp_id, split, cls, name, f, cv)
        judged = ~np.isnan(fp[:, 0])
        if split == "train" and not judged.any():
            continue                                      # video without any usable window (excluded)
        lab = np.where(judged, np.nan_to_num(fp).argmax(1), -1)
        acc = (lab[judged] == CLASSES.index(cls)).mean() if judged.any() else np.nan
        rows.append((cls, name, lab, rec["fps"], acc))
    fig, ax = plt.subplots(figsize=(10, 0.28 * len(rows) + 1.3))
    for i, (cls, name, lab, fps, acc) in enumerate(rows):
        yy = len(rows) - 1 - i
        ax.add_patch(plt.Rectangle((-2.2, yy - 0.35), 1.6, 0.7, color=COLORS[CLASSES.index(cls)]))
        # runs of equal label
        t = np.arange(len(lab) + 1) / fps
        cut = np.flatnonzero(np.diff(lab)) + 1
        for a, b in zip(np.r_[0, cut], np.r_[cut, len(lab)]):
            col = NONE_COLOR if lab[a] < 0 else COLORS[int(lab[a])]
            ax.add_patch(plt.Rectangle((t[a], yy - 0.35), t[b] - t[a], 0.7, color=col, lw=0))
        txt = "-" if np.isnan(acc) else f"{acc*100:.0f}%"
        ax.text(-2.5, yy, f"{name[:30]}  {txt}", ha="right", va="center", fontsize=7,
                color="#C0392B" if not np.isnan(acc) and acc < 0.7 else C_TEXT)
    tmax = max(len(r[2]) / r[3] for r in rows)
    ax.set_xlim(-2.4, tmax + 0.5); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_yticks([]); ax.set_xlabel("영상 시간 (s)"); ax.grid(False)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORS + [NONE_COLOR]]
    ax.legend(handles, CLASSES + ["판정 안 함 (정지·검출 실패)"], ncol=5, fontsize=7.5, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), frameon=False)
    src = "교차검증 (그 영상을 보지 않은 모델)" if split == "train" else "테스트 (최종 모델)"
    ax.set_title(f"{exp_id} 영상별 예측 타임라인 - {src}. 왼쪽 색 = 정답, 막대 = 예측", fontsize=9.5, pad=22)
    fig.tight_layout()
    path = os.path.join(OUT_DIR if split == "train" else os.path.join(ROOT, "results", "test"),
                        f"{exp_id}_timeline{'' if split == 'train' else '_test'}.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200); plt.close(fig)
    print("wrote", path)


# ----------------------------------------------------------------------------------------------------
# overlay video
# ----------------------------------------------------------------------------------------------------
def draw_overlay(frame, img_lm, p, gt, t_frac, strip, font, font_b, font_s):
    H, W = frame.shape[:2]
    if img_lm is not None and not np.isnan(img_lm[:, 0]).all():           # 2D skeleton
        xy = np.stack([img_lm[:, 0] * W, img_lm[:, 1] * H], 1)
        for a, b in BONES:
            if np.isfinite(xy[[a, b]]).all():
                cv2.line(frame, tuple(map(int, xy[a])), tuple(map(int, xy[b])), (255, 255, 255), 2, cv2.LINE_AA)
        for j in range(11, 33):
            if np.isfinite(xy[j]).all():
                cv2.circle(frame, tuple(map(int, xy[j])), 3, (0, 108, 184), -1, cv2.LINE_AA)
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im, "RGBA")
    pw = int(W * 0.34)
    d.rectangle([0, 0, pw, int(H * 0.40)], fill=(20, 26, 34, 190))
    if p is None or np.isnan(p).any():
        d.text((14, 10), "판정 안 함", font=font_b, fill=(200, 205, 212))
        d.text((14, 10 + font_b.size + 6), "(정지 / 전신 안 보임)", font=font_s, fill=(200, 205, 212))
    else:
        k = int(p.argmax())
        ok = gt is None or k == gt
        d.text((14, 8), CLASSES[k], font=font_b, fill=hex2rgb(COLORS[k]) if ok else (240, 80, 70))
        d.text((14, 8 + int(font_b.size * 1.3)), f"확신도 {p[k]*100:.0f}%" + ("" if gt is None else
               ("   정답" if ok else "   오답")), font=font_s,
               fill=(120, 220, 140) if ok else (240, 80, 70))
        y0 = 8 + int(font_b.size * 1.3) + font_s.size + 16
        bh = max(10, int(font_s.size * 1.1))
        for j, c in enumerate(CLASSES):
            yy = y0 + j * (bh + 6)
            d.text((14, yy - 2), c, font=font_s, fill=(230, 233, 237))
            x0 = 14 + int(pw * 0.42)
            d.rectangle([x0, yy, pw - 14, yy + bh], fill=(255, 255, 255, 40))
            d.rectangle([x0, yy, x0 + int((pw - 28 - pw * 0.42) * p[j]), yy + bh], fill=hex2rgb(COLORS[j]))
    if gt is not None:
        d.text((14, int(H * 0.40) - font_s.size - 8), f"정답: {CLASSES[gt]}", font=font_s, fill=(230, 233, 237))
    # timeline strip with playhead
    sh = max(10, H // 40)
    im.paste(strip.resize((W, sh)), (0, H - sh))
    x = int(t_frac * (W - 1))
    d.rectangle([x - 1, H - sh - 4, x + 1, H], fill=(255, 255, 255))
    return np.asarray(im)


def render_overlay(vpath, fp, rec, gt, out, progress=None):
    """Write `out`: the video with skeleton, shown label, confidence bars and a timeline strip.
    gt = true class index or None (unknown). progress(fraction) is called while rendering.
    Returns the per-frame shown label (-1 = not judged)."""
    lab = np.where(np.isnan(fp[:, 0]), -1, np.nan_to_num(fp).argmax(1))
    strip = Image.fromarray(np.array([[hex2rgb(NONE_COLOR) if l < 0 else hex2rgb(COLORS[l])
                                       for l in lab]], np.uint8))
    cap = cv2.VideoCapture(vpath)
    fps = cap.get(cv2.CAP_PROP_FPS) or rec["fps"]
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or len(fp)
    scale = min(1.0, 720 / max(1, cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer, t = None, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        frame = frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2]   # even size for H.264
        if writer is None:
            h = frame.shape[0]
            font_b = ImageFont.truetype(FONT_B, max(16, h // 14))
            font_s = ImageFont.truetype(FONT, max(11, h // 32))
            writer = imageio.get_writer(out, fps=fps, codec="libx264", quality=7, macro_block_size=2)
        fi = min(t, len(fp) - 1)
        img_lm = rec["image"][fi] if fi < len(rec["image"]) else None
        frame = draw_overlay(frame, img_lm, fp[fi], gt, t / max(1, len(fp) - 1), strip, None, font_b, font_s)
        writer.append_data(frame)
        t += 1
        if progress and t % 15 == 0:
            progress(min(1.0, t / max(1, n_total)))
    cap.release()
    if writer:
        writer.close()
    return lab


def overlay(exp_id, split, name_filter=None):
    cv = cv_predictions(exp_id) if split == "train" else None
    os.makedirs(VID_DIR, exist_ok=True)
    for cls, name, f, vpath in items(split):
        if name_filter and name not in name_filter:
            continue
        if vpath is None:
            print(f"skip {name}: video file not found"); continue
        fp, rec = video_frame_probs(exp_id, split, cls, name, f, cv)
        if split == "train" and np.isnan(fp[:, 0]).all():
            print(f"skip {name}: no judged window"); continue
        gt = CLASSES.index(cls)
        out = os.path.join(VID_DIR, f"{exp_id}_{split}_{name}.mp4")
        lab = render_overlay(vpath, fp, rec, gt, out)
        judged = lab >= 0
        print(f"{name:30s} {cls:12s} judged {judged.mean()*100:5.1f}% of frames, "
              f"correct {np.mean(lab[judged] == gt)*100 if judged.any() else float('nan'):5.1f}%  -> {out}")


if __name__ == "__main__":
    mode, exp_id, *rest = sys.argv[1:]
    names = None if (not rest or rest == ["--all"]) else rest
    {"timeline": lambda: timeline(exp_id, "train"),
     "test-timeline": lambda: timeline(exp_id, "test"),
     "video": lambda: overlay(exp_id, "train", names),
     "test-video": lambda: overlay(exp_id, "test", names)}[mode]()
