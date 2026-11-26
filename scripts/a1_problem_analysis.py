"""
a1_problem_analysis.py
Quantify the problems of the raw BlazePose data and of the provided post-processing.
Writes results/problem_stats.json and figures in results/figures/.
"""
import os, sys, json
import numpy as np
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils import motion_pp as pp
from utils.plot_style import *  # noqa

RAW = os.path.join(ROOT, "data", "raw_keypoints")
RES = os.path.join(ROOT, "results")


def main():
    rows, timelines = [], []
    per_clip = []
    for path in sorted(glob(os.path.join(RAW, "*", "*.npz"))):
        cls = os.path.basename(os.path.dirname(path))
        vid = os.path.basename(path)[:-4]
        rec = pp.load_npz(path)
        detected, valid = pp.frame_validity(rec)
        cuts = pp.detect_cuts(rec)
        segs = pp.curate_segments(rec)
        kept = np.zeros(rec["F"], bool)
        for s, e in segs:
            kept[s:e] = True
        timelines.append(dict(cls=cls, vid=vid, detected=detected, valid=valid, kept=kept,
                              cuts=np.where(cuts)[0], fps=rec["fps"]))
        rows.append(dict(cls=cls, vid=vid, F=rec["F"], fps=rec["fps"], detected=int(detected.sum()),
                         valid=int(valid.sum()), kept=int(kept.sum()), clips=len(segs),
                         n_cuts=int(cuts.sum())))

        # ---- problems measured on the frames that the provided pipeline would use ----
        seq_prov_input, frames = pp.provided_raw_sequence(path)        # detected frames only (gaps dropped)
        frame_jumps = np.diff(frames)
        for s, e in segs:
            raw = pp.fill_gaps(rec["world"][s:e])
            fps = rec["fps"]
            prov = pp.create_height_corrected_target(raw)
            # heel / ankle clamping by the provided per-joint clamp
            shifted = raw.copy()
            shifted[..., 1] -= np.minimum(raw[:, 31, 1], raw[:, 32, 1])[:, None]
            clamped = (shifted[..., 1] < 0)
            _, out = pp.hampel_filter(raw)
            lf_raw = pp.lowest_foot(raw)
            per_clip.append(dict(
                cls=cls, vid=vid, s=s, e=e, fps=fps,
                accel_raw=pp.accel(raw, fps),
                bone_cv_raw=pp.bone_cv(raw)[0],
                bone_cv_each=pp.bone_cv(raw)[1],
                lowest_foot_raw_mean=float(lf_raw.mean()),
                pelvis_raw_std=float(np.std(pp.pelvis_height(raw))),
                clamp_frames_pct=float(clamped.any(1).mean() * 100),
                clamp_heel_pct=float(clamped[:, [29, 30]].any(1).mean() * 100),
                clamp_depth_cm=float(-shifted[..., 1][clamped].mean() * 100) if clamped.any() else 0.0,
                outlier_frames_pct=float(out.any(-1).mean() * 100),
                outlier_samples_pct=float(out[:, pp.BODY_JOINTS].mean() * 100),
                gap_frames=int(np.isnan(rec["world"][s:e, 0, 0]).sum()),
                lr_flips=pp.count_lr_flips(raw),
                lr_swapped_frames=int(pp.fix_lr_swaps(raw, pp.fill_gaps(pp._image_px(rec["image"][s:e], rec["W"], rec["H"])))[2].sum()),
                n_frames=int(e - s),
            ))
        rows[-1]["dropped_frames"] = int(rec["F"] - len(frames))
        rows[-1]["max_frame_jump"] = int(frame_jumps.max()) if len(frame_jumps) else 0

    stats = dict(videos=rows, clips=per_clip)
    with open(os.path.join(RES, "problem_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)

    # ------------------------------------------------------------------ text summary
    print(f"{'class':12s} {'vids':>4s} {'frames':>7s} {'det%':>5s} {'full%':>6s} {'kept%':>6s} {'clips':>5s}")
    for c in CLASSES:
        r = [x for x in rows if x["cls"] == c]
        F = sum(x["F"] for x in r)
        print(f"{c:12s} {len(r):4d} {F:7d} {100*sum(x['detected'] for x in r)/F:5.1f} "
              f"{100*sum(x['valid'] for x in r)/F:6.1f} {100*sum(x['kept'] for x in r)/F:6.1f} "
              f"{sum(x['clips'] for x in r):5d}")
    pc = per_clip
    print("\nper-clip means:")
    for k in ["accel_raw", "bone_cv_raw", "lowest_foot_raw_mean", "clamp_frames_pct", "clamp_heel_pct",
              "clamp_depth_cm", "outlier_frames_pct", "outlier_samples_pct"]:
        print(f"  {k:22s} {np.mean([x[k] for x in pc]):8.3f}")
    print("  L/R swapped frames:", sum(x["lr_swapped_frames"] for x in pc),
          " clips with swaps:", sum(x["lr_swapped_frames"] > 0 for x in pc))
    print("  total dropped frames (no detection):", sum(x["dropped_frames"] for x in rows),
          "/", sum(x["F"] for x in rows))

    # ------------------------------------------------------------------ figure: curation timeline
    fig, ax = plt.subplots(figsize=(6.4, 0.2 * len(timelines) + 0.8))
    yt, yl = [], []
    for i, tl in enumerate(timelines):
        y = len(timelines) - 1 - i
        t = np.arange(len(tl["detected"])) / tl["fps"]
        dt = 1 / tl["fps"]
        def spans(mask):
            m = np.concatenate([[False], mask, [False]]).astype(int)
            d = np.diff(m)
            return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))
        ax.broken_barh([(0, len(t) * dt)], (y - 0.35, 0.7), color="#EEF1F4")
        ax.broken_barh([(a * dt, (b - a) * dt) for a, b in spans(tl["detected"])], (y - 0.35, 0.7), color="#C9D3DE")
        ax.broken_barh([(a * dt, (b - a) * dt) for a, b in spans(tl["kept"])], (y - 0.35, 0.7),
                       color=CLASS_COLORS[tl["cls"]])
        for c in tl["cuts"]:
            ax.plot([c * dt, c * dt], [y - 0.45, y + 0.45], color="#D62828", lw=0.9)
        yt.append(y); yl.append(tl["vid"][:6])
    ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=6)
    ax.set_xlabel("time (s)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, None)
    save(fig, "p0_curation_timeline.png")


if __name__ == "__main__":
    main()
