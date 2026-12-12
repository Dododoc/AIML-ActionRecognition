"""
Figures of the final report, drawn from the saved results (no training, no model is run).

    python scripts/r1_report_figures.py            # -> results/report/*.png
    python scripts/r1_report_figures.py --frames   # also screenshots of the test overlay videos
                                                   #    -> results/report/frames/ (not uploaded: faces)
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.plot_style import plt, C_TEXT, C_OURS, C_PROV, C_RAW, CLASS_COLORS, CLASSES  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
EXP = os.path.join(ROOT, "results", "experiments")
TEST = os.path.join(ROOT, "results", "test")
OUT = os.path.join(ROOT, "results", "report")
os.makedirs(OUT, exist_ok=True)
SHORT = ["Squat", "JumpSq", "JJack", "Lunge"]
MUTED = "#6B7280"


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), facecolor="white", dpi=220)
    plt.close(fig)
    print("saved", name)


def row_pct(cm):
    cm = np.asarray(cm, float)
    return cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100


def draw_cm(ax, cm, title, mark=(), cmap="Blues"):
    """Row-normalised confusion matrix (%). mark = cells (true, pred) that the experiment aimed at."""
    P = row_pct(cm)
    ax.imshow(P, cmap=cmap, vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{P[i, j]:.0f}", ha="center", va="center", fontsize=10.5,
                    color="white" if P[i, j] > 55 else C_TEXT, fontweight="bold" if i == j else "normal")
    for (i, j) in mark:
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#E4572E", lw=2.4, zorder=5))
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(SHORT, fontsize=8.5); ax.set_yticklabels(SHORT, fontsize=8.5)
    ax.set_title(title, fontsize=10.5)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def cm_pair(a, b, name, mark=(), test=False, titles=None):
    d = TEST if test else EXP
    A, B = load(os.path.join(d, f"{a}.json")), load(os.path.join(d, f"{b}.json"))
    acc = (lambda r: r["acc"] * 100) if test else (lambda r: r["acc_mean"] * 100)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.05))
    for ax, r, k in zip(axes, (A, B), (0, 1)):
        t = titles[k] if titles else r["id"]
        draw_cm(ax, r["cm"], f"{t}   {acc(r):.1f}%", mark)
    axes[0].set_ylabel("정답 (행 기준 %)"); axes[0].set_xlabel("예측"); axes[1].set_xlabel("예측")
    axes[1].set_yticklabels([])
    fig.tight_layout(w_pad=1.2)
    save(fig, name)


def story():
    """Accuracy of every experiment in order; controls as hollow markers."""
    main = ["B0", "E1", "E2", "E3", "E4", "E5", "E6", "E7"]
    change = ["제공 코드\n그대로", "몸 방향\n정렬", "정지 구간\n제외", "과제 3 후처리\n(몸 높이)", "윈도우\n1초 → 2초",
              "MLP →\n1D CNN", "증강\n(학습 fold만)", "관절 속도\n추가"]
    R = {e: load(os.path.join(EXP, f"{e}.json")) for e in main + ["E3c", "E5c"]}
    m = np.array([R[e]["acc_mean"] for e in main]) * 100
    s = np.array([R[e]["acc_std"] for e in main]) * 100
    fig, ax = plt.subplots(figsize=(11.2, 3.5))
    x = np.arange(len(main))
    ax.plot(x, m, color=C_OURS, lw=2, zorder=3)
    ax.errorbar(x, m, yerr=s, fmt="o", color=C_OURS, ms=7, capsize=4, lw=1.6, zorder=4)
    for i, e in enumerate(main):
        ax.annotate(f"{m[i]:.1f}", (x[i], m[i] + s[i]), xytext=(0, 5), textcoords="offset points", ha="center",
                    fontsize=10.5, fontweight="bold", color=C_TEXT)
    for ctrl, at, lab, side in (("E3c", 3, "E3c 대조: 높이 제거", -1), ("E5c", 5, "E5c 대조: CNN, 1초", 1)):
        v = R[ctrl]["acc_mean"] * 100
        ax.scatter([at + side * 0.22], [v], s=60, facecolors="white", edgecolors=MUTED, lw=1.8, zorder=4)
        ax.annotate(f"{lab}\n{v:.1f}", (at + side * 0.22, v), xytext=(side * 8, -4), textcoords="offset points",
                    fontsize=8.2, color=MUTED, va="top", ha="left" if side > 0 else "right")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{e}\n{c}" for e, c in zip(main, change)], fontsize=9)
    for t in ax.get_xticklabels():
        t.set_color(C_TEXT)
    ax.set_ylabel("교차검증 정확도 (%)")
    ax.set_ylim(60, 93); ax.set_xlim(-0.4, len(main) - 0.4)
    ax.grid(axis="x", visible=False)
    save(fig, "story.png")


def baseline_diag():
    """B0: train vs validation gap, accuracy by facing direction, accuracy per video."""
    r = load(os.path.join(EXP, "B0.json"))
    c = load(os.path.join(EXP, "compare_B0_E1.json"))
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
    ax = axes[0]
    ep = np.arange(1, len(r["curve_train"]) + 1)
    ax.plot(ep, np.array(r["curve_train"]) * 100, color=C_RAW, lw=2, label="학습")
    ax.plot(ep, np.array(r["curve_val"]) * 100, color=C_OURS, lw=2, label="검증 (처음 보는 영상)")
    ax.set_ylim(0, 102); ax.set_xlabel("epoch"); ax.set_ylabel("정확도 (%)"); ax.legend(loc="lower right")
    ax.set_title("학습 99.6% vs 검증 68.1%")
    ax = axes[1]
    bins = [b for b in c["yaw"][0] if b["bin"].startswith("[")]
    ax.bar(range(len(bins)), [b["acc"] * 100 for b in bins], color=C_OURS, width=0.7)
    for i, b in enumerate(bins):
        ax.text(i, b["acc"] * 100 + 1.5, f"{b['acc'] * 100:.0f}", ha="center", fontsize=9, color=C_TEXT)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(["<-60°", "-60~-20°", "-20~20°", "20~60°", ">60°"], fontsize=8)
    ax.set_ylim(0, 100); ax.set_xlabel("몸이 향한 방향 (카메라 기준)"); ax.grid(axis="x", visible=False)
    ax.set_title("방향에 따라 50~81%")
    ax = axes[2]
    pv = sorted(r["per_video"].items(), key=lambda kv: kv[1]["acc"])
    ax.bar(range(len(pv)), [v["acc"] * 100 for _, v in pv], color=[CLASS_COLORS[v["cls"]] for _, v in pv], width=0.8)
    ax.set_xticks([]); ax.set_ylim(0, 102); ax.set_xlabel(f"학습 영상 {len(pv)}개 (정확도 순)")
    ax.grid(axis="x", visible=False)
    ax.set_title("오답이 몇 개 영상에 몰림")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[k]) for k in CLASSES], labels=CLASSES,
              loc="upper left", ncol=1, fontsize=8)
    fig.tight_layout(w_pad=1.5)
    save(fig, "baseline_diag.png")


def curves():
    """Train / validation curves of four steps: does the gap close?"""
    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.2), sharey=True)
    for ax, e in zip(axes, ["B0", "E7"]):
        r = load(os.path.join(EXP, f"{e}.json"))
        ep = np.arange(1, len(r["curve_train"]) + 1)
        ax.plot(ep, np.array(r["curve_train"]) * 100, color=C_RAW, lw=2, label="학습")
        ax.plot(ep, np.array(r["curve_val"]) * 100, color=C_OURS, lw=2, label="검증")
        ax.set_title(f"{e}  검증 {r['acc_mean'] * 100:.1f}%", fontsize=10)
        ax.set_ylim(40, 102); ax.set_xlabel("epoch")
    axes[0].set_ylabel("정확도 (%)"); axes[0].legend(loc="lower right")
    fig.tight_layout(w_pad=0.8)
    save(fig, "curves.png")


def test_panels():
    a = load(os.path.join(TEST, "analysis.json"))
    # same frames, per-class recall
    f = a["fair_frames"]
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    x = np.arange(4)
    for k, (m, col) in enumerate((("B0", C_PROV), ("E7", C_OURS))):
        v = [f["per_class_recall"][m][c] * 100 for c in CLASSES]
        ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=col, label=f"{m}  {f['acc'][m] * 100:.1f}%")
        for i, t in enumerate(v):
            ax.text(x[i] + (k - 0.5) * 0.38, t + 1.5, f"{t:.0f}", ha="center", fontsize=8.5, color=C_TEXT)
    ax.set_xticks(x); ax.set_xticklabels(SHORT); ax.set_ylim(0, 112); ax.set_ylabel("재현율 (%)")
    ax.grid(axis="x", visible=False); ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    ax.set_title(f"두 모델이 모두 판정한 {f['n_frames']:,}프레임", pad=14)
    save(fig, "test_fair.png")
    # JumpSquat by jump height
    h = a["jumpsquat_by_height"]
    keys = list(h)
    bins = list(h[keys[0]])
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for k, (name, col, lab) in enumerate(((keys[0], C_RAW, "교차검증 (학습 영상)"), (keys[1], C_OURS, "테스트 (직접 촬영)"))):
        v = [h[name][b]["acc"] * 100 for b in bins]
        ax.bar(np.arange(3) + (k - 0.5) * 0.38, v, 0.36, color=col, label=lab)
        for i, b in enumerate(bins):
            ax.text(i + (k - 0.5) * 0.38, v[i] + 1.5, f"{v[i]:.0f}%\nn={h[name][b]['n']}", ha="center", fontsize=8,
                    color=C_TEXT)
    ax.set_xticks(range(3)); ax.set_xticklabels(["10 cm 미만", "10~20 cm", "20 cm 이상"])
    ax.set_ylim(0, 125); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("JumpSquat 정답률 (%)")
    ax.set_xlabel("윈도우 안에서 발이 뜬 최대 높이"); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    save(fig, "jump_height.png")
    # jumping jack opening by view
    o = a["jumpingjack_opening"]
    names = list(o)
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for k, (key, col, lab) in enumerate((("wrist_cm", C_OURS, "손목 사이"), ("ankle_cm", C_PROV, "발목 사이"))):
        v = [o[n][key] for n in names]
        ax.bar(np.arange(len(names)) + (k - 0.5) * 0.38, v, 0.36, color=col, label=lab)
        for i, t in enumerate(v):
            ax.text(i + (k - 0.5) * 0.38, t + 1.2, f"{t:.0f}", ha="center", fontsize=8.5, color=C_TEXT)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["테스트\n정면", "테스트\n45°", "테스트\n옆", "학습 영상\n전체"])
    ax.set_ylim(0, 95); ax.set_ylabel("좌우로 벌어지는 폭 (cm)"); ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.12))
    save(fig, "jj_opening.png")


def frames():
    """Screenshots of the overlay videos (what the demo shows). Needs results/videos/E7_test_*.mp4."""
    import cv2
    out = os.path.join(OUT, "frames")
    os.makedirs(out, exist_ok=True)
    shots = [("Squat_friend_front", 5.0), ("JumpSquat_friend_side", 4.0), ("JumpingJack_self_45", 3.0),
             ("Lunge_self_front", 5.0), ("JumpSquat_self_front_low", 4.0), ("JumpingJack_friend_side", 2.5),
             ("Squat_friend_45", 5.0), ("JumpSquat_self_front", 3.2)]
    for name, t in shots:
        path = os.path.join(ROOT, "results", "videos", f"E7_test_{name}.mp4")
        cap = cv2.VideoCapture(path)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        cap.release()
        if not ok:
            print("missing", path)
            continue
        cv2.imwrite(os.path.join(out, f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("frame", name, img.shape)


if __name__ == "__main__":
    story()
    baseline_diag()
    curves()
    cm_pair("B0", "E7", "cm_cv_B0_E7.png", mark=[(1, 0), (2, 3), (3, 1)], titles=["B0 베이스라인", "E7 최종"])
    cm_pair("E1", "E2", "cm_E1_E2.png", mark=[(2, 3)])
    cm_pair("E3c", "E3", "cm_E3c_E3.png", mark=[(1, 0)], titles=["E3c 높이 제거", "E3 높이 포함"])
    cm_pair("E4", "E5", "cm_E4_E5.png", mark=[(3, 0), (3, 1)])
    cm_pair("E5", "E6", "cm_E5_E6.png", mark=[(1, 0), (0, 1)])
    cm_pair("E6", "E7", "cm_E6_E7.png", mark=[(1, 0), (0, 1)])
    cm_pair("B0", "E7", "cm_test_B0_E7.png", mark=[(1, 0), (2, 3)], test=True, titles=["B0 테스트", "E7 테스트"])
    test_panels()
    if "--frames" in sys.argv:
        frames()
