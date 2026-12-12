"""
Build the demo video (1-3 min) from the overlay videos of the self-filmed TEST videos.

    python scripts/e7_video_predictions.py test-video E7 --all     # results/videos/E7_test_*.mp4
    python scripts/e9_make_demo.py                                 # -> results/demo/demo.mp4

Every clip is an input the model never saw. Each frame shows the predicted label, the confidence and the
four class probabilities (drawn by e7_video_predictions.py); this script only adds captions and title cards.
All four classes are shown, followed by three failure scenes. The numbers on the last card are read from
results/test/*.json. The output is NOT committed (it contains the test videos).
"""
import json
import os
import sys

import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VID = os.path.join(ROOT, "results", "videos")
OUT_DIR = os.path.join(ROOT, "results", "demo")
W, H, FPS = 1280, 720, 30
FONT, FONT_B = "C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"
OK, BAD, GREY = (120, 220, 140), (240, 96, 84), (200, 205, 212)


SS = 3   # text is drawn 3x larger and scaled down: PIL breaks some Hangul glyphs of Malgun Gothic at small
         # sizes (e.g. "낮", "깊"), which showed up as garbled captions


def font(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size * SS)


def card(lines, seconds):
    """lines: list of (text, size, bold, colour). Centred on a dark background."""
    im = Image.new("RGB", (W * SS, H * SS), (20, 26, 34))
    d = ImageDraw.Draw(im)
    heights = [int(s * 1.55) * SS for _, s, _, _ in lines]
    y = (H * SS - sum(heights)) // 2
    for (text, size, bold, col), h in zip(lines, heights):
        f = font(size, bold)
        d.text(((W * SS - d.textlength(text, font=f)) // 2, y), text, font=f, fill=col)
        y += h
    return [np.asarray(im.resize((W, H), Image.LANCZOS))] * int(seconds * FPS)


def caption_layer(caption, sub, colour):
    """Transparent 1280x720 layer with the caption box at the top right."""
    im = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    f_cap, f_sub = font(26, True), font(20)
    bw = int(max(d.textlength(caption, font=f_cap), d.textlength(sub, font=f_sub))) + 36 * SS
    x0, x1, y0, y1 = W * SS - bw - 16 * SS, W * SS - 16 * SS, 16 * SS, 100 * SS
    d.rectangle([x0, y0, x1, y1], fill=(20, 26, 34, 205))
    d.rectangle([x0, y0, x0 + 6 * SS, y1], fill=colour + (255,))
    d.text((x0 + 18 * SS, 24 * SS), caption, font=f_cap, fill=(255, 255, 255, 255))
    d.text((x0 + 18 * SS, 62 * SS), sub, font=f_sub, fill=GREY + (255,))
    return im.resize((W, H), Image.LANCZOS)


def clip(name, t0, t1, caption, sub, colour):
    """Frames t0..t1 (s) of an overlay video, resampled to 30 fps, with a caption box at the top right."""
    cap = cv2.VideoCapture(os.path.join(VID, f"E7_test_{name}.mp4"))
    src_fps = cap.get(cv2.CAP_PROP_FRAME_COUNT) and cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    layer = caption_layer(caption, sub, colour)
    frames, cache, last, ok = [], {}, -1, True
    for k in range(int((t1 - t0) * FPS)):
        idx = min(n - 1, int(round((t0 + k / FPS) * src_fps)))
        if idx not in cache:
            while last < idx:                                    # sequential read (seeking is inexact)
                ok, fr = cap.read()
                last += 1
                if not ok:
                    break
            if not ok:
                break
            fr = cv2.cvtColor(cv2.resize(fr, (W, H)), cv2.COLOR_BGR2RGB)
            im = Image.alpha_composite(Image.fromarray(fr).convert("RGBA"), layer).convert("RGB")
            cache = {idx: np.asarray(im)}
        frames.append(cache[idx])
    cap.release()
    return frames


def main():
    with open(os.path.join(ROOT, "results", "test", "E7.json"), encoding="utf-8") as fh:
        e7 = json.load(fh)
    with open(os.path.join(ROOT, "results", "test", "B0.json"), encoding="utf-8") as fh:
        b0 = json.load(fh)
    with open(os.path.join(ROOT, "results", "test", "analysis.json"), encoding="utf-8") as fh:
        an = json.load(fh)
    white = (255, 255, 255)
    seq = []
    seq += card([("운동 동작 인식", 58, True, white),
                 ("Squat · JumpSquat · JumpingJack · Lunge", 30, False, GREY),
                 ("", 18, False, GREY),
                 ("입력: 직접 촬영한 테스트 영상 (학습·검증에 쓰지 않은 사람과 장소)", 26, False, white),
                 ("MediaPipe 3D 키포인트 → 후처리 → 1D-CNN (위치 + 속도, 2초 윈도우)", 26, False, white),
                 ("왼쪽 위: 예측 라벨 · 확신도 · 클래스별 확률    아래 띠: 영상 전체의 예측", 22, False, GREY)], 5)
    seq += clip("Squat_friend_front", 1.0, 9.0, "① Squat  정면", "사람 B · 처음 보는 영상", OK)
    seq += clip("JumpSquat_friend_side", 0.5, 8.5, "② JumpSquat  옆모습", "사람 B · 점프 높이 약 20 cm", OK)
    seq += clip("JumpingJack_self_45", 0.0, 6.8, "③ JumpingJack  45°", "사람 A", OK)
    seq += clip("Lunge_self_front", 0.5, 10.5, "④ Lunge  정면", "사람 A · 앞으로 내딛는 런지", OK)
    seq += card([("실패 사례", 54, True, BAD),
                 ("", 14, False, GREY),
                 ("1. 낮게 뛴 JumpSquat → Squat", 30, False, white),
                 ("2. 옆에서 찍은 JumpingJack → Lunge", 30, False, white),
                 ("3. 발이 화면 밖으로 나간 영상 → 판정 안 함", 30, False, white)], 4)
    seq += clip("JumpSquat_self_front_low", 0.5, 8.5, "실패 1: 낮은 점프 → Squat",
                "정답 JumpSquat · 점프 높이 2.7 cm", BAD)
    seq += clip("JumpingJack_friend_side", 0.0, 4.8, "실패 2: 옆모습 JumpingJack → Lunge",
                "팔다리 벌림이 깊이 방향이라 작게 측정됨", BAD)
    seq += clip("Squat_friend_45", 3.0, 8.0, "실패 3: 판정 안 함",
                "발이 화면 아래로 나감 (프레임의 71%)", BAD)
    cov = e7["coverage"]
    seq += card([("테스트 결과 (직접 촬영 21개 영상, 1회 평가)", 38, True, white),
                 ("", 14, False, GREY),
                 (f"윈도우 정확도   베이스라인 MLP {b0['acc']*100:.1f}%  →  최종 모델 {e7['acc']*100:.1f}%", 30, False, white),
                 (f"macro-F1   {b0['macro_f1']:.3f}  →  {e7['macro_f1']:.3f}", 30, False, white),
                 (f"같은 프레임에서 비교   {an['fair_frames']['acc']['B0']*100:.1f}%  →  "
                  f"{an['fair_frames']['acc']['E7']*100:.1f}%", 30, False, white),
                 (f"판정한 구간   영상 {cov['videos_judged']}/{cov['videos']}개, "
                  f"{cov['seconds_judged']:.0f}/{cov['seconds']:.0f}초", 26, False, GREY),
                 ("", 14, False, GREY),
                 ("남은 문제: 낮은 점프 · 옆모습 JumpingJack · 전신이 잘린 영상", 26, False, BAD)], 7)
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "demo.mp4")
    with imageio.get_writer(out, fps=FPS, codec="libx264", quality=8, macro_block_size=2) as wr:
        for fr in seq:
            wr.append_data(fr)
    print(f"wrote {out}  ({len(seq)/FPS:.1f} s, {os.path.getsize(out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
