"""
a10_unity_video.py - source video | Unity render (Raw, Provided, Ours) side by side.
Needs data/unity/<clip>/meta.json (a9_unity_export.py) and results/unity_frames/<clip>/f*.png (unity/render_all.sh).
    results/videos/<clip>_unity.mp4                  (H.264, 30 fps)
    results/figures/u1_unity_<clip>_f<k>.png         (stills: python a10_unity_video.py --still CLIP FRAME)
"""
import os, sys, json, subprocess
from glob import glob
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils import motion_pp as pp

UNI = os.path.join(ROOT, "data", "unity")
FR = os.path.join(ROOT, "results", "unity_frames")
VID = os.path.join(ROOT, "data", "raw_videos")
RAW = os.path.join(ROOT, "data", "raw_keypoints")
OUTV = os.path.join(ROOT, "results", "videos")
FIG = os.path.join(ROOT, "results", "figures")
H, VW, UW = 720, 600, 1280                    # panel height, video panel width, unity panel width
LABELS = [("Raw", (154, 165, 177), 0.285), ("Provided", (240, 138, 36), 0.50), ("Ours", (0, 108, 184), 0.715)]
NOTE = {"Raw": "골반 원점 → 바닥 아래", "Provided": "매 프레임 발 = 바닥", "Ours": "접지 + 영상 속 발 높이"}
FONT = "C:/Windows/Fonts/malgunbd.ttf"
FONT_R = "C:/Windows/Fonts/malgun.ttf"


def video_crop(meta):
    """fixed crop around the person over the whole clip (2D keypoints), aspect VW:H."""
    rec = pp.load_npz(os.path.join(RAW, meta["cls"], meta["video"] + ".npz"))
    s = meta["start"]
    e = s + int(round(meta["n"] * meta["fps"] / 30.0))
    P = rec["image"][s:e, :, :2] * [rec["W"], rec["H"]]
    P = P[np.isfinite(P).all(-1)]
    x0, y0 = np.percentile(P, 1, axis=0); x1, y1 = np.percentile(P, 99, axis=0)
    h = min(rec["H"], (y1 - y0) * 1.25); w = h * VW / H
    if w > rec["W"]:
        w = rec["W"]; h = w * H / VW
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    xa = int(np.clip(cx - w / 2, 0, rec["W"] - w)); ya = int(np.clip(cy - h / 2, 0, rec["H"] - h))
    return xa, ya, int(w), int(h)


def compose(vframe, uframe, k, meta, fonts):
    big, small, tiny = fonts
    canvas = Image.new("RGB", (VW + UW, H), (255, 255, 255))
    canvas.paste(Image.fromarray(cv2.cvtColor(vframe, cv2.COLOR_BGR2RGB)).resize((VW, H), Image.LANCZOS), (0, 0))
    canvas.paste(Image.fromarray(cv2.cvtColor(uframe, cv2.COLOR_BGR2RGB)).resize((UW, H), Image.LANCZOS), (VW, 0))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((14, 14, 14 + 150, 14 + 40), 8, fill=(31, 42, 55))
    d.text((26, 18), "원본 영상", font=small, fill="white")
    d.text((VW + 18, 16), "Unity", font=small, fill=(31, 42, 55))
    for name, col, fx in LABELS:
        x = VW + UW * fx
        d.text((x, 62), name, font=big, fill=col, anchor="mm")
        d.text((x, 96), NOTE[name], font=tiny, fill=(91, 100, 114), anchor="mm")
    t = meta["start"] / meta["fps"] + k / 30.0
    d.text((VW + UW - 16, H - 14), f"{meta['cls']}  ·  {meta['video']}  ·  {t:5.2f} s", font=tiny,
           fill=(120, 128, 140), anchor="rd")
    return np.asarray(canvas)


def frames(clip, only=None):
    meta = json.load(open(os.path.join(UNI, clip, "meta.json")))
    files = sorted(glob(os.path.join(FR, clip, "f*.png")))
    if only is not None:
        files = [os.path.join(FR, clip, f"f{only:05d}.png")]
    xa, ya, w, h = video_crop(meta)
    cap = cv2.VideoCapture(os.path.join(VID, meta["cls"], meta["video"] + ".mp4"))
    fonts = (ImageFont.truetype(FONT, 34), ImageFont.truetype(FONT, 24), ImageFont.truetype(FONT_R, 19))
    pos, vf = -1, None                         # read forward instead of seeking every frame (seeking is slow)
    for path in files:
        k = int(os.path.basename(path)[1:6])
        vi = meta["start"] + int(round(k * meta["fps"] / 30.0))
        if pos < 0 or vi < pos or vi - pos > 60:
            cap.set(cv2.CAP_PROP_POS_FRAMES, vi); pos = vi - 1
        while pos < vi:
            ok, vf = cap.read(); pos += 1
            if not ok:
                break
        if not ok:
            break
        yield k, compose(vf[ya:ya + h, xa:xa + w], cv2.imread(path), k, meta, fonts)
    cap.release()


def make_video(clip):
    import imageio_ffmpeg
    os.makedirs(OUTV, exist_ok=True)
    out = os.path.join(OUTV, f"{clip}_unity.mp4")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{VW + UW}x{H}",
           "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", out]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = 0
    for _, im in frames(clip):
        p.stdin.write(im.tobytes()); n += 1
    p.stdin.close(); p.wait()
    print("saved", out, n, "frames")


def still(clip, k):
    for _, im in frames(clip, only=k):
        out = os.path.join(FIG, f"u1_unity_{clip}_f{k}.png")
        Image.fromarray(im).save(out)
        print("saved", out)


def slide_crop(clip="Azl5tkCzDcc_c0", k=357):
    """Unity render only, cropped to the three characters (labels are added on the slide)."""
    im = cv2.imread(os.path.join(FR, clip, f"f{k:05d}.png"))
    out = os.path.join(FIG, "u2_unity_apex.png")
    cv2.imwrite(out, im[110:740, 200:1400])
    print("saved", out)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--slide":
        slide_crop()
    elif len(sys.argv) > 1 and sys.argv[1] == "--still":
        still(sys.argv[2], int(sys.argv[3]))
    else:
        for c in (sys.argv[1:] or sorted(os.listdir(FR))):
            make_video(c)
