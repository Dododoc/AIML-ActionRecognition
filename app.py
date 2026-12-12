"""
Exercise recognition demo app: upload a video -> keypoints -> post-processing -> model -> results.

    python app.py                 # opens http://127.0.0.1:7860
    python app.py --model B0      # use another checkpoint from checkpoints/

The prediction path is the one used for the test-set evaluation (scripts/e5_test_eval.py):
p1 keypoint extraction -> Assignment 3 post-processing -> windows (2 s, stride 0.5 s, idle windows not judged)
-> final model -> probabilities averaged over 3 neighbouring windows (E8). Nothing is uploaded anywhere:
the app runs locally and keeps its files in a temporary folder.
"""
import argparse
import os
import shutil
import sys
import tempfile
import warnings

import gradio as gr
import numpy as np
from scipy.signal import find_peaks

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from e7_video_predictions import (COLORS, NONE_COLOR, frame_labels, model_predictions,  # noqa: E402
                                  render_overlay, segment_starts)
from p1_create_raw_keypoints import extract_3d_keypoints  # noqa: E402
from utils.exp_data import CLASSES  # noqa: E402
from utils.plot_style import plt, C_TEXT  # noqa: E402

KO = {"Squat": "스쿼트", "JumpSquat": "점프 스쿼트", "JumpingJack": "팔벌려뛰기", "Lunge": "런지"}
WORK = tempfile.mkdtemp(prefix="exercise_app_")
warnings.filterwarnings("ignore", category=RuntimeWarning)       # nan-means over frames without a person
# Training videos: the final model has seen them, so their result says nothing about unseen videos.
TRAIN_IDS = {os.path.splitext(f)[0] for _, _, fs in os.walk(os.path.join(ROOT, "data", "raw_keypoints")) for f in fs}


# ----------------------------------------------------------------------------------------------------
# summary numbers
# ----------------------------------------------------------------------------------------------------
def count_reps(rec, lab, c):
    """Estimated repetitions when the video is class c: low points of a height signal from the 2D landmarks
    (pelvis; wrists for jumping jacks, whose low point is arms down) over all judged frames. Counting over the
    whole judged part (not only frames shown as c) keeps repetitions whose label flickered.
    A repetition must move by at least 15% of the body height (shoulder-ankle) and last >= 0.4 s."""
    img = rec["image"]
    joints = [15, 16] if CLASSES[c] == "JumpingJack" else [23, 24]
    y = -np.nanmean(img[:, joints, 1], 1)                        # image y points down -> flip
    body = np.nanmedian(np.abs(np.nanmean(img[:, [11, 12], 1], 1) - np.nanmean(img[:, [27, 28], 1], 1)))
    m = (lab >= 0) & np.isfinite(y)
    if m.sum() < 10 or not np.isfinite(body):
        return 0
    k = max(1, int(rec["fps"] * 0.15))                           # light smoothing (~0.15 s)
    ys = np.convolve(np.where(np.isfinite(y), y, np.nanmean(y)), np.ones(k) / k, mode="same")
    pk, _ = find_peaks(-ys, prominence=0.15 * body, distance=max(1, int(rec["fps"] * 0.4)))
    return int(m[pk].sum())                                      # low points inside the judged part


JUMP_SHARE = 0.30   # video-level rule, see decide()


def decide(share):
    """Video-level label. Default: the class shown for the longest time. Exception (asymmetric evidence):
    a jump squat contains squat-like stretches (descent, low jumps), but a squat never contains a jump, so if
    at least 30% of the judged time is JumpSquat while Squat is the longest, the video is JumpSquat.
    Checked on the cross-validation predictions of the training videos (video level, 3 seeds):
    longest-time 90.6 +- 2.6% -> this rule 91.7 +- 2.9% (20%: 89.6, 40%: 90.6)."""
    top = int(share.argmax())
    if CLASSES[top] == "Squat" and share[CLASSES.index("JumpSquat")] >= JUMP_SHARE:
        return CLASSES.index("JumpSquat"), True
    return top, False


def summary(rec, fp, lab):
    judged = lab >= 0
    detected = np.isfinite(rec["image"][:, 0, 0])
    res = dict(n=len(lab), fps=rec["fps"], judged=judged.mean() if len(lab) else 0.0,
               detected=detected.mean() if len(detected) else 0.0)
    if not judged.any():
        return res
    share = np.bincount(lab[judged], minlength=len(CLASSES)) / judged.sum()
    top, by_rule = decide(share)
    res.update(share=share, top=top, by_rule=by_rule, conf=float(np.nanmean(fp[lab == top, top])),
               reps={top: count_reps(rec, lab, top)})
    return res


def warnings_for(s):
    w = []
    if s["detected"] < 0.7:
        w.append(f"사람이 검출된 프레임이 {s['detected']*100:.0f}%뿐입니다. 전신이 화면에 들어오는지 확인하세요.")
    if s["judged"] < 0.4:
        w.append(f"판정된 구간이 {s['judged']*100:.0f}%입니다. 정지 구간이 길거나 전신이 잘린 구간이 많습니다.")
    if "conf" in s and s["conf"] < 0.6:
        w.append(f"평균 확신도가 {s['conf']*100:.0f}%로 낮습니다. 모델이 두 동작 사이에서 헷갈리고 있습니다.")
    return w


def summary_html(s, model_id):
    card = ("<div style='flex:1;min-width:150px;background:#F4F6F8;border-radius:10px;padding:14px 16px'>"
            "<div style='font-size:13px;color:#5B6675'>{}</div>"
            "<div style='font-size:26px;font-weight:700;color:{};margin-top:4px'>{}</div>"
            "<div style='font-size:12px;color:#5B6675;margin-top:2px'>{}</div></div>")
    if "top" not in s:
        cards = card.format("최종 판정", C_TEXT, "판정 불가", "움직이는 전신 구간이 없음")
    else:
        top = CLASSES[s["top"]]
        reps = s["reps"].get(s["top"], 0)
        sub = (f"점프 구간 {s['share'][1]*100:.0f}% ≥ {JUMP_SHARE*100:.0f}% (스쿼트엔 점프가 없음)"
               if s.get("by_rule") else KO[top])
        cards = (card.format("최종 판정", COLORS[s["top"]], top, sub)
                 + card.format("평균 확신도", C_TEXT, f"{s['conf']*100:.0f}%", "이 동작으로 표시된 구간의 평균 확률")
                 + card.format("반복 횟수 (추정)", C_TEXT, f"{reps}회", "골반 높이 (팔벌려뛰기: 손목)")
                 + card.format("판정된 구간", C_TEXT, f"{s['judged']*100:.0f}%",
                               f"영상 {s['n']/s['fps']:.1f}초 중 {s['judged']*s['n']/s['fps']:.1f}초"))
    bars = ""
    if "share" in s:
        for c, v in enumerate(s["share"]):
            bars += (f"<div style='display:flex;align-items:center;gap:8px;margin:3px 0'>"
                     f"<div style='width:100px;font-size:13px'>{CLASSES[c]}</div>"
                     f"<div style='flex:1;background:#E5E8EC;border-radius:4px;height:14px'>"
                     f"<div style='width:{v*100:.1f}%;background:{COLORS[c]};height:14px;border-radius:4px'></div></div>"
                     f"<div style='width:48px;text-align:right;font-size:13px'>{v*100:.0f}%</div></div>")
        bars = ("<div style='margin-top:14px'><div style='font-size:13px;color:#5B6675;margin-bottom:4px'>"
                "판정된 시간 중 동작별 비율</div>" + bars + "</div>")
    warn = "".join(f"<div style='margin-top:8px;padding:8px 12px;background:#FFF4E5;border-left:4px solid #F08A24;"
                   f"border-radius:4px;font-size:13px'>⚠ {w}</div>" for w in warnings_for(s))
    foot = (f"<div style='margin-top:10px;font-size:12px;color:#8A94A3'>모델 {model_id} · 사람 검출 프레임 "
            f"{s['detected']*100:.0f}% · 표시 라벨 = 인접 3개 윈도우(약 3초) 확률 평균</div>")
    return f"<div style='display:flex;gap:10px;flex-wrap:wrap'>{cards}</div>{bars}{warn}{foot}"


def prob_figure(fp, fps):
    t = np.arange(len(fp)) / fps
    fig, ax = plt.subplots(figsize=(9, 2.8))
    for c, name in enumerate(CLASSES):
        ax.plot(t, fp[:, c] * 100, color=COLORS[c], lw=1.8, label=name)
    nj = np.isnan(fp[:, 0])
    if nj.any():
        ax.fill_between(t, 0, 100, where=nj, color=NONE_COLOR, alpha=0.6, lw=0, label="판정 안 함")
    ax.set_ylim(0, 100); ax.set_xlim(0, max(t[-1], 0.1) if len(t) else 1)
    ax.set_xlabel("영상 시간 (s)"); ax.set_ylabel("확률 (%)")
    ax.legend(ncol=5, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------------------------------
# pipeline
# ----------------------------------------------------------------------------------------------------
def analyse(video_path, true_label, model_id, progress=gr.Progress()):
    if not video_path:
        raise gr.Error("영상을 먼저 올려 주세요.")
    job = tempfile.mkdtemp(dir=WORK)
    src = os.path.join(job, "input" + os.path.splitext(video_path)[1].lower())
    shutil.copy(video_path, src)
    progress(0.05, desc="1/3 관절 추출 (MediaPipe)")
    extract_3d_keypoints(src, job, "input")
    npz = os.path.join(job, "input.npz")
    progress(0.55, desc="2/3 후처리 · 모델 예측")
    cfg, pr = model_predictions(model_id, npz)
    seg_start, rec = segment_starts(npz)
    fp = frame_labels(rec["F"], rec["fps"], seg_start, pr["clip"], pr["start"], pr["probs"],
                      cfg["seq_len"], cfg["stride"])
    gt = None if true_label in (None, "", "모름") else CLASSES.index(true_label)
    out = os.path.join(job, "result.mp4")
    lab = render_overlay(src, fp, rec, gt, out,
                         progress=lambda f: progress(0.6 + 0.38 * f, desc="3/3 결과 영상 만들기"))
    s = summary(rec, fp, lab)
    if gt is not None and "top" in s:
        judged = lab >= 0
        s_acc = (lab[judged] == gt).mean()
        extra = (f"<div style='margin-top:8px;font-size:14px'>입력한 정답 <b>{true_label}</b> 기준: 판정 구간의 "
                 f"<b>{s_acc*100:.0f}%</b>가 정답</div>")
    else:
        extra = ""
    if os.path.splitext(os.path.basename(video_path))[0] in TRAIN_IDS:
        extra += ("<div style='margin-top:8px;padding:8px 12px;background:#FDECEA;border-left:4px solid #C0392B;"
                  "border-radius:4px;font-size:13px'>⚠ 학습에 사용한 영상입니다. 최종 모델은 이 영상을 이미 보았으므로 "
                  "이 결과는 처음 보는 영상에서의 성능을 뜻하지 않습니다 (교차검증 결과: "
                  "results/experiments/E7_timeline.png).</div>")
    return out, summary_html(s, model_id) + extra, prob_figure(fp, rec["fps"])


def build(model_id):
    with gr.Blocks(title="운동 동작 인식") as demo:
        gr.Markdown("## 운동 동작 인식 데모\n영상을 올리면 MediaPipe 관절 추출 → 후처리 → 1D-CNN 분류를 거쳐 "
                    "시간별 동작과 확신도를 보여 줍니다. 분류 대상: Squat · JumpSquat · JumpingJack · Lunge. "
                    "모든 처리는 이 컴퓨터에서만 이루어집니다.")
        with gr.Row():
            with gr.Column(scale=2):
                vin = gr.Video(label="입력 영상 (전신이 보이게, 가로 촬영 권장)", sources=["upload"])
                truth = gr.Dropdown(["모름"] + CLASSES, value="모름", label="정답 (알면 선택: 정답/오답 표시)")
                btn = gr.Button("분석", variant="primary")
            with gr.Column(scale=3):
                vout = gr.Video(label="결과 영상", interactive=False)
        info = gr.HTML()
        plot = gr.Plot(label="시간별 클래스 확률")
        def run(v, t, progress=gr.Progress()):       # gr.Progress must be a default argument here
            return analyse(v, t, model_id, progress)
        btn.click(run, inputs=[vin, truth], outputs=[vout, info, plot])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="E7", help="checkpoint id in checkpoints/ (default E7, the final model)")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if not os.path.exists(os.path.join(ROOT, "checkpoints", f"{a.model}.pth")):
        sys.exit(f"checkpoints/{a.model}.pth not found - run: python scripts/e4_train_final.py {a.model}")
    build(a.model).launch(server_name="127.0.0.1", server_port=a.port, theme=gr.themes.Soft(), inbrowser=True)
