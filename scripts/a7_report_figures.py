"""
a7_report_figures.py - compact figures sized for the report slides (reads results/*.json).
"""
import os, sys, json
import numpy as np
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils import motion_pp as pp
from utils.plot_style import *  # noqa

RES = os.path.join(ROOT, "results")
RAW = os.path.join(ROOT, "data", "raw_keypoints")


def timeline():
    """curation timeline grouped by class."""
    items = []
    for c in CLASSES:
        for path in sorted(glob(os.path.join(RAW, c, "*.npz"))):
            rec = pp.load_npz(path)
            det, val = pp.frame_validity(rec)
            segs = pp.curate_segments(rec)
            items.append((c, rec["fps"], det, segs, np.where(pp.detect_cuts(rec))[0]))
    fig, ax = plt.subplots(figsize=(4.9, 2.55))
    y = 0
    centers = []
    for c in CLASSES:
        ys = []
        for (cc, fps, det, segs, cuts) in [it for it in items if it[0] == c]:
            dt = 1 / fps
            def spans(m):
                m = np.concatenate([[0], m.astype(int), [0]]); d = np.diff(m)
                return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
            ax.broken_barh([(0, len(det) * dt)], (y, 0.62), color="#EEF1F4")
            ax.broken_barh([(a * dt, (b - a) * dt) for a, b in spans(det)], (y, 0.62), color="#C9D3DE")
            # one bar per clip, with a small white gap so adjacent clips can be counted
            ax.broken_barh([(a * dt, (b - a) * dt - 0.35) for a, b in segs], (y, 0.62), color=CLASS_COLORS[c])
            for k in cuts:
                ax.plot([k * dt] * 2, [y - 0.05, y + 0.67], color="#D62828", lw=0.8)
            ys.append(y); y += 1
        centers.append(np.mean(ys) + 0.4)
        y += 0.8
    ax.set_yticks(centers); ax.set_yticklabels(CLASSES, fontsize=8)
    for t, c in zip(ax.get_yticklabels(), CLASSES):
        t.set_color(CLASS_COLORS[c]); t.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlabel("time (s)", fontsize=8.5)
    ax.grid(False)                                  # grid lines drawn over the bars hid clip boundaries
    ax.set_axisbelow(True)
    ax.set_xlim(0, 45)
    ax.tick_params(axis="y", length=0)
    save(fig, "p1_timeline_compact.png")


def jitter_bones():
    fig, axes = plt.subplots(1, 2, figsize=(4.75, 1.85))
    # (a) side-view lunge: left/right ankle labels flicker
    rec = pp.load_npz(os.path.join(RAW, "Lunge", "LlWTIjqtetY.npz"))
    s, e = pp.curate_segments(rec)[0]
    _, st, _ = pp.process_clip(rec, s, e, dict(fps_out=None))
    fps = rec["fps"]
    t = np.arange(e - s) / fps
    m = (t > 6.2) & (t < 8.4)
    ax = axes[0]
    ax.plot(t[m], st["raw"][m, 27, 0] * 100, color="#E4572E", lw=0.9, label="왼발목 Raw")
    ax.plot(t[m], st["raw"][m, 28, 0] * 100, color=C_RAW, lw=0.9, label="오른발목 Raw")
    ax.plot(t[m], st["bones"][m, 27, 0] * 100, color=C_OURS, lw=1.6, label="왼발목 Ours")
    ax.set_title("좌우 뒤바뀜 (옆모습 런지)", fontsize=8.5)
    ax.set_ylabel("x (cm)", fontsize=8); ax.set_xlabel("time (s)", fontsize=8)
    ax.text(0.98, 0.96, "주황·회색 Raw 좌·우\n파랑 Ours 왼발목", transform=ax.transAxes, ha="right", va="top",
            fontsize=6.3, color="#4B5563", bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    # (b) bone lengths in a side-view squat
    rec = pp.load_npz(os.path.join(RAW, "Squat", "2PIPADMFYCA.npz"))
    s, e = pp.curate_segments(rec)[0]
    ours, st, _ = pp.process_clip(rec, s, e, dict(fps_out=None))
    raw = st["raw"]
    t = np.arange(len(raw)) / rec["fps"]
    ax = axes[1]
    for (a, b), nm in [((23, 25), "허벅지"), ((25, 27), "정강이")]:
        ax.plot(t, np.linalg.norm(raw[:, a] - raw[:, b], axis=1) * 100, color=C_RAW, lw=1.0)
        L = np.linalg.norm(ours[:, a] - ours[:, b], axis=1) * 100
        ax.plot(t, L, color=C_OURS, lw=1.5)
        ax.text(t[-1], L[-1] - 2.2, nm, ha="right", fontsize=7.5, color=C_OURS)
    ax.set_title("뼈 길이 (옆모습 스쿼트)", fontsize=8.5)
    ax.set_ylabel("cm", fontsize=8); ax.set_xlabel("time (s)", fontsize=8)
    for a in axes:
        a.tick_params(labelsize=7.5)
    fig.tight_layout(w_pad=1.0)
    save(fig, "p2_jitter_bones.png")


def root_attempts():
    ev = json.load(open(os.path.join(RES, "eval_summary.json"), encoding="utf8"))
    v1, v2 = ev["1st try: 2D pelvis root"], ev["Ours"]
    fig, ax = plt.subplots(figsize=(3.7, 2.05))
    x = np.arange(4)
    w = 0.38
    a1 = [v1[c]["airborne"] for c in CLASSES]
    a2 = [v2[c]["airborne"] for c in CLASSES]
    b1 = ax.bar(x - w / 2, a1, w, color="#C9D3DE", label="1차: 2D 골반 궤적")
    b2 = ax.bar(x + w / 2, a2, w, color=C_OURS, label="2차: 접지 + 2D 발 높이")
    for b, v in list(zip(b1, a1)) + list(zip(b2, a2)):
        ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center", fontsize=7.5,
                color=C_TEXT if b in b1 else C_OURS, fontweight="bold" if b in b2 else None)
    ax.set_xticks(x); ax.set_xticklabels(["Squat", "JumpSq", "JJack", "Lunge"], fontsize=8)
    for t, c in zip(ax.get_xticklabels(), CLASSES):
        t.set_color(CLASS_COLORS[c])
    ax.set_ylabel("발이 4cm 이상 뜬 프레임 (%)", fontsize=7.5)
    ax.set_ylim(0, 68)
    ax.legend(fontsize=7, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=1.0,
              columnspacing=0.8)
    save(fig, "r3_root_attempts.png")


if __name__ == "__main__":
    timeline()
    jitter_bones()
    root_attempts()
