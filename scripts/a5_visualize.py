"""
a5_visualize.py
Before / after figures and video.
  python scripts/a5_visualize.py figures            -> results/figures/*.png
  python scripts/a5_visualize.py video CLIP_NAME     -> results/videos/CLIP_NAME_compare.mp4
"""
import os, sys, json
import numpy as np
import cv2
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils import motion_pp as pp
from utils.plot_style import *  # noqa
from utils.viser_test import POSE_CONNECTIONS
from mpl_toolkits.mplot3d.art3d import Line3DCollection

RAW = os.path.join(ROOT, "data", "raw_keypoints")
VID = os.path.join(ROOT, "data", "raw_videos")
RES = os.path.join(ROOT, "results")
CONN = POSE_CONNECTIONS + [(0, 11), (0, 12)]      # + head for readability


def load_clip(clip):
    vid, k = clip.rsplit("_c", 1)
    path = glob(os.path.join(RAW, "*", f"{vid}.npz"))[0]
    cls = os.path.basename(os.path.dirname(path))
    rec = pp.load_npz(path)
    s, e = pp.curate_segments(rec)[int(k)]
    raw = pp.fill_gaps(rec["world"][s:e])
    prov = pp.create_height_corrected_target(raw)
    ours, stages, info = pp.process_clip(rec, s, e, dict(fps_out=None))      # native fps for alignment
    return dict(cls=cls, vid=vid, rec=rec, s=s, e=e, raw=raw, prov=prov, ours=ours, info=info,
                video=os.path.join(VID, cls, f"{vid}.mp4"))


def to3d(p):
    """(…,3) x right, y up, z depth -> matplotlib (X=x, Y=-z, Z=y)."""
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1)


def draw_skeleton3d(ax, pts, color, center_xz=None, lw=2.0, ground=True, title=None, zlim=(-1.0, 2.0)):
    P = to3d(pts)
    if center_xz is not None:
        P = P - np.array([center_xz[0], -center_xz[1], 0])
    if ground:
        g = np.linspace(-1, 1, 6)
        for v in g:
            ax.plot([v, v], [-1, 1], [0, 0], color="#C9D1DA", lw=0.6)
            ax.plot([-1, 1], [v, v], [0, 0], color="#C9D1DA", lw=0.6)
    segs = [[P[a], P[b]] for a, b in CONN]
    ax.add_collection3d(Line3DCollection(segs, colors=color, linewidths=lw))
    ax.scatter(P[11:, 0], P[11:, 1], P[11:, 2], s=3, color=color, depthshade=False)
    ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.9, 0.9); ax.set_zlim(*zlim)
    ax.set_box_aspect((1.8, 1.8, zlim[1] - zlim[0]))
    ax.view_init(elev=8, azim=-75)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=9, pad=-2)


def video_frame(path, idx, crop_h=None):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, fr = cap.read()
    cap.release()
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None


def pick_keyframes(c):
    """crouch / take-off / apex / landing of the highest jump (ours)."""
    lf = pp.lowest_foot(c["ours"])
    ph = pp.pelvis_height(c["ours"])
    fps = c["rec"]["fps"]
    apex = int(np.argmax(lf))
    lo = max(0, apex - int(fps * 0.8))
    bottom = lo + int(np.argmin(ph[lo:apex]))
    up = np.where(lf[bottom:apex] < 0.01)[0]
    take = bottom + (int(up[-1]) + 1 if len(up) else (apex - bottom) // 2)
    dn = np.where(lf[apex:] < 0.01)[0]
    land = apex + (int(dn[0]) if len(dn) else 0)
    return [bottom, take, apex, min(land + 2, len(lf) - 1)], ["웅크림", "도약", "최고점", "착지"]


def fig_strip(clip, name):
    c = load_clip(clip)
    kf, names = pick_keyframes(c)
    fps = c["rec"]["fps"]
    rows = [("Video", None), ("Raw", (c["raw"], C_RAW, (-1.05, 0.95))),
            ("Provided", (c["prov"], C_PROV, (-0.08, 1.92))), ("Ours", (c["ours"], C_OURS, (-0.08, 1.92)))]
    n = len(kf)
    fig = plt.figure(figsize=(1.55 * n + 0.45, 6.6))
    hip0 = c["ours"][:, [23, 24]].mean(1)
    H = [0.3, 0.233, 0.233, 0.234]
    y_top = 0.975
    for r, (rname, data) in enumerate(rows):
        h = H[r] * 0.95
        y0 = y_top - sum(H[:r + 1]) * 0.95
        for i, k in enumerate(kf):
            rect = [0.06 + i * (0.94 / n), y0, 0.94 / n, h]
            if data is None:
                ax = fig.add_axes(rect)
                fr = video_frame(c["video"], c["s"] + k)
                if fr is not None:
                    Hh, W = fr.shape[:2]
                    px = pp._image_px(c["rec"]["image"][c["s"] + k][None], c["rec"]["W"], c["rec"]["H"])[0]
                    cx = np.nanmean(px[11:, 0]); ys = px[11:, 1]
                    top, bot = np.nanmin(ys), np.nanmax(ys)
                    hh = (bot - top) * 1.3; ww = hh * 0.78
                    yy0 = int(max(0, (top + bot) / 2 - hh / 2)); yy1 = int(min(Hh, yy0 + hh))
                    xx0 = int(max(0, cx - ww / 2)); xx1 = int(min(W, xx0 + ww))
                    ax.imshow(fr[yy0:yy1, xx0:xx1])
                ax.set_axis_off()
                ax.set_title(f"{names[i]}  ({k / fps:.2f}s)", fontsize=9.5, pad=3)
            else:
                seq, col, zl = data
                ax = fig.add_axes(rect, projection="3d")
                ctr = (hip0[k, 0], hip0[k, 2]) if rname == "Ours" else None
                draw_skeleton3d(ax, seq[k], col, center_xz=ctr, zlim=zl, lw=2.2)
                if rname != "Raw":
                    clr = pp.lowest_foot(seq)[k] * 100
                    ax.text2D(0.5, 0.02, f"발 높이 {clr:.0f} cm", transform=ax.transAxes, ha="center",
                              fontsize=8.5, color=col, fontweight="bold")
                else:
                    ax.text2D(0.5, 0.02, f"발 {pp.lowest_foot(seq)[k] * 100:.0f} cm", transform=ax.transAxes,
                              ha="center", fontsize=8.5, color="#6B7280")
            if i == 0:
                fig.text(0.012, y0 + h / 2, rname, rotation=90, va="center", ha="center", fontsize=10.5,
                         fontweight="bold", color={"Raw": C_RAW, "Provided": C_PROV, "Ours": C_OURS}.get(rname, C_TEXT))
    return save(fig, name)


def fig_jump_timeseries(clip, name):
    c = load_clip(clip)
    fps = c["rec"]["fps"]
    t = np.arange(len(c["raw"])) / fps
    fig, axes = plt.subplots(2, 1, figsize=(4.6, 3.3), sharex=True)
    ax = axes[0]
    ax.plot(t, pp.pelvis_height(c["raw"]) * 100, color=C_RAW, lw=1.6, label="Raw")
    ax.plot(t, pp.pelvis_height(c["prov"]) * 100, color=C_PROV, lw=1.6, label="Provided")
    ax.plot(t, pp.pelvis_height(c["ours"]) * 100, color=C_OURS, lw=1.8, label="Ours")
    ax.set_ylabel("골반 높이 (cm)")
    ax.legend(ncol=3, loc="upper right", fontsize=7.5, bbox_to_anchor=(1, 1.22))
    ax = axes[1]
    ax.plot(t, pp.lowest_foot(c["raw"]) * 100, color=C_RAW, lw=1.6)
    ax.plot(t, pp.lowest_foot(c["prov"]) * 100, color=C_PROV, lw=1.6)
    ax.plot(t, pp.lowest_foot(c["ours"]) * 100, color=C_OURS, lw=1.8)
    ax.axhline(0, color="#6B7280", lw=0.8)
    ax.set_ylabel("가장 낮은 발 (cm)")
    ax.set_xlabel("time (s)")
    lo = min(-90, pp.lowest_foot(c["raw"]).min() * 100 - 5)
    ax.set_ylim(lo, max(40, pp.lowest_foot(c["ours"]).max() * 100 + 8))
    return save(fig, name)


def fig_jitter_bones(clip, joint, name):
    c = load_clip(clip)
    fps = c["rec"]["fps"]
    t = np.arange(len(c["raw"])) / fps
    ours_c = c["ours"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.1))
    ax = axes[0]
    ax.plot(t, c["raw"][:, joint, 2] * 100, color=C_RAW, lw=1.1, label="Raw")
    ax.plot(t, ours_c[:, joint, 2] * 100, color=C_OURS, lw=1.6, label="Ours")
    ax.set_ylabel("깊이 z (cm)"); ax.set_xlabel("time (s)")
    ax.legend(ncol=2, fontsize=7.5)
    ax = axes[1]
    for (a, b), ls in [((23, 25), "-"), ((25, 27), "--")]:
        ax.plot(t, np.linalg.norm(c["raw"][:, a] - c["raw"][:, b], axis=1) * 100, color=C_RAW, lw=1.1, ls=ls)
        ax.plot(t, np.linalg.norm(ours_c[:, a] - ours_c[:, b], axis=1) * 100, color=C_OURS, lw=1.6, ls=ls)
    ax.set_ylabel("뼈 길이 (cm)"); ax.set_xlabel("time (s)")
    ax.text(0.02, 0.95, "실선 허벅지 · 점선 정강이", transform=ax.transAxes, fontsize=7.5, va="top", color="#4B5563")
    return save(fig, name)


def video(clip, out_fps=None):
    c = load_clip(clip)
    fps = c["rec"]["fps"]
    os.makedirs(os.path.join(RES, "videos"), exist_ok=True)
    out = os.path.join(RES, "videos", f"{clip}_compare.mp4")
    cap = cv2.VideoCapture(c["video"])
    cap.set(cv2.CAP_PROP_POS_FRAMES, c["s"])
    hip0 = c["ours"][:, [23, 24]].mean(1)
    writer = None
    fig = plt.figure(figsize=(12.8, 4.0), dpi=100)
    for k in range(len(c["raw"])):
        ok, fr = cap.read()
        if not ok:
            break
        fig.clf()
        ax0 = fig.add_axes([0.0, 0.0, 0.25, 0.92])
        img = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        px = pp._image_px(c["rec"]["image"][c["s"] + k][None], c["rec"]["W"], c["rec"]["H"])[0]
        for a, b in POSE_CONNECTIONS:
            cv2.line(img, tuple(px[a].astype(int)), tuple(px[b].astype(int)), (0, 108, 184), 3)
        ax0.imshow(img); ax0.set_axis_off(); ax0.set_title("Input + 2D landmarks", fontsize=11)
        for i, (nm, seq, col) in enumerate([("Raw (hip-centred)", c["raw"], C_RAW),
                                            ("Provided (per-frame ground)", c["prov"], C_PROV),
                                            ("Ours", c["ours"], C_OURS)]):
            ax = fig.add_axes([0.25 + i * 0.25, 0.0, 0.25, 0.92], projection="3d")
            ctr = (hip0[k, 0], hip0[k, 2]) if nm == "Ours" else None
            draw_skeleton3d(ax, seq[k], col, center_xz=ctr, lw=2.4)
            ax.set_title(nm, fontsize=11, color=col, fontweight="bold")
        fig.text(0.995, 0.01, f"{c['cls']}  {clip}  t={k / fps:5.2f}s", ha="right", fontsize=8, color="#6B7280")
        fig.canvas.draw()
        im = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        if writer is None:
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (im.shape[1], im.shape[0]))
        writer.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    writer.release()
    cap.release()
    print("saved", out)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "video":
        for clip in sys.argv[2:]:
            video(clip)
    elif mode == "strip":
        fig_strip(sys.argv[2], sys.argv[3])
    elif mode == "series":
        fig_jump_timeseries(sys.argv[2], sys.argv[3])
    elif mode == "jitter":
        fig_jitter_bones(sys.argv[2], int(sys.argv[3]), sys.argv[4])
