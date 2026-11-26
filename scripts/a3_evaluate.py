"""
a3_evaluate.py
Before / after comparison of raw, provided method, ours, and ablations of ours.
Metrics (per clip, then averaged per class):
  jitter      mean joint acceleration (m/s^2)
  bone_cv     bone-length coefficient of variation over time (%)
  penetr      % frames with a foot joint > 2 cm below the ground
  float       mean lowest-foot height (cm)  [Squat / Lunge: feet should stay on the ground -> ~0]
  airborne    % frames with lowest foot > 4 cm
  clearance   max lowest-foot height (cm)   [jump classes]
Physics check: for every detected flight, ballistic height g*T^2/8 from the flight time T vs. measured
apex clearance (independent validation of the recovered root trajectory).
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
G = 9.81

VARIANTS = {
    "Raw": None,
    "Provided": "provided",
    "Ours": {},
    "1st try: 2D pelvis root": dict(root="hip2d"),
    "Ours w/o clearance (per-frame)": dict(root="frame"),
    "Ours w/o root (clip ground)": dict(root="none"),
    "Ours w/o L/R fix": dict(lrfix=False),
    "Ours w/o spike removal": dict(hampel=False),
    "Ours w/o smoothing": dict(smooth=None),
    "Ours w/o bone norm.": dict(bones=False),
    "Ours, fixed 6 Hz": dict(cutoff=6.0),
}


def flights(h, fps, theta=0.02, min_peak=0.04):
    """Flights in a clearance signal h(t) (m). Crossings of height theta are located with sub-frame linear
    interpolation; for a ballistic flight the time spent above theta obeys  h_apex - theta = g*T^2/8,
    so h_ball = g*T^2/8 is compared with the measured (h_apex - theta)."""
    from scipy.ndimage import median_filter
    h = median_filter(h, size=3, mode="nearest")
    above = h > theta
    out, t = [], 1
    while t < len(h):
        if above[t] and not above[t - 1]:
            s = t
            while t < len(h) and above[t]:
                t += 1
            if t >= len(h):
                break
            t_up = (s - 1) + (theta - h[s - 1]) / (h[s] - h[s - 1])
            t_dn = (t - 1) + (h[t - 1] - theta) / (h[t - 1] - h[t])
            T = (t_dn - t_up) / fps
            peak = h[s:t].max()
            if peak >= min_peak and T > 0:
                out.append(dict(T=float(T), h_meas=float(peak - theta), h_ball=float(G * T ** 2 / 8)))
        t += 1
    return out


def metrics(seq, fps):
    lf = pp.lowest_foot(seq)
    return dict(jitter=pp.accel(seq, fps), bone_cv=pp.bone_cv(seq)[0], lr_flips=pp.count_lr_flips(seq),
                penetr=float(np.mean(lf < -0.02) * 100), float=float(np.mean(lf) * 100),
                airborne=float(np.mean(lf > 0.04) * 100), clearance=float(lf.max() * 100))


def main():
    rows, fl = [], []
    examples = {}
    for path in sorted(glob(os.path.join(RAW, "*", "*.npz"))):
        cls = os.path.basename(os.path.dirname(path))
        vid = os.path.basename(path)[:-4]
        rec = pp.load_npz(path)
        for k, (s, e) in enumerate(pp.curate_segments(rec)):
            raw = pp.fill_gaps(rec["world"][s:e])
            for name, cfg in VARIANTS.items():
                if cfg is None:
                    seq, fps = raw, rec["fps"]
                elif cfg == "provided":
                    seq, fps = pp.create_height_corrected_target(raw), rec["fps"]
                else:
                    seq, _, info = pp.process_clip(rec, s, e, cfg)
                    fps = 30.0
                m = metrics(seq, fps)
                rows.append(dict(cls=cls, clip=f"{vid}_c{k}", variant=name, **m))
                if name in ("Provided", "Ours", "1st try: 2D pelvis root"):
                    for f in flights(pp.lowest_foot(seq), fps):
                        fl.append(dict(cls=cls, clip=f"{vid}_c{k}", variant=name, **f))
                if name == "Ours":
                    for f in flights(info["clearance_raw"], rec["fps"]):
                        fl.append(dict(cls=cls, clip=f"{vid}_c{k}", variant="Ours (2D clearance, unsmoothed)", **f))
    with open(os.path.join(RES, "eval_metrics.json"), "w") as fh:
        json.dump(dict(rows=rows, flights=fl), fh, indent=1)

    # ---------------- summary tables
    keys = ["jitter", "bone_cv", "penetr", "float", "airborne", "clearance", "lr_flips"]
    summary = {}
    print(f"{'variant':26s} {'class':12s} " + " ".join(f"{k:>9s}" for k in keys))
    for v in VARIANTS:
        summary[v] = {}
        for c in CLASSES + ["ALL"]:
            r = [x for x in rows if x["variant"] == v and (c == "ALL" or x["cls"] == c)]
            summary[v][c] = {k: float(np.mean([x[k] for x in r])) for k in keys}
            summary[v][c]["n"] = len(r)
            print(f"{v:26s} {c:12s} " + " ".join(f"{summary[v][c][k]:9.2f}" for k in keys))
        print()
    for v in ["Provided", "Ours", "Ours (2D clearance, unsmoothed)", "1st try: 2D pelvis root"]:
        f = [x for x in fl if x["variant"] == v]
        for c in CLASSES:
            fc = [x for x in f if x["cls"] == c]
            print(f"flights {v:9s} {c:12s} n={len(fc):3d}", end="")
            if fc:
                hm = np.array([x["h_meas"] for x in fc]); hb = np.array([x["h_ball"] for x in fc])
                print(f"  meas {hm.mean()*100:5.1f} cm  ballistic {hb.mean()*100:5.1f} cm", end="")
            print()
    for v in ["Ours", "Ours (2D clearance, unsmoothed)", "1st try: 2D pelvis root"]:
        f2 = [x for x in fl if x["variant"] == v and x["cls"] in ("JumpSquat", "JumpingJack")]
        if len(f2) > 2:
            a = np.array([x["h_meas"] for x in f2]); b = np.array([x["h_ball"] for x in f2])
            print(f"   {v:34s} n={len(f2):3d} r={np.corrcoef(a, b)[0, 1]:.3f} MAE={np.mean(np.abs(a - b)) * 100:.1f} cm"
                  f"  mean meas {a.mean() * 100:.1f} / ballistic {b.mean() * 100:.1f} cm")
    fo = [x for x in fl if x["variant"] == "Ours (2D clearance, unsmoothed)" and x["cls"] in ("JumpSquat", "JumpingJack")]
    if len(fo) > 2:
        hm = np.array([x["h_meas"] for x in fo]); hb = np.array([x["h_ball"] for x in fo])
        r = np.corrcoef(hm, hb)[0, 1]
        mae = np.mean(np.abs(hm - hb)) * 100
        print(f"physics check (jump classes, ours): n={len(fo)}, r={r:.3f}, MAE={mae:.1f} cm")
        summary["physics"] = dict(n=len(fo), r=float(r), mae_cm=float(mae))
    with open(os.path.join(RES, "eval_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)

    # ---------------- figure: physics check (all classes, log-log)
    plt.rcParams.update({"font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 8,
                         "legend.fontsize": 6.5})
    fa = [x for x in fl if x["variant"] == "Ours (2D clearance, unsmoothed)"]
    ratio = {c: [x["h_ball"] / x["h_meas"] for x in fa if x["cls"] == c] for c in CLASSES}
    summary["physics_ratio_median"] = {c: float(np.median(v)) if v else None for c, v in ratio.items()}
    summary["physics_within_2x"] = {c: float(np.mean(np.array(v) < 2) * 100) if v else None for c, v in ratio.items()}
    print("ballistic/measured ratio (median):", summary["physics_ratio_median"])
    print("% flights within 2x of ballistic:", summary["physics_within_2x"])
    with open(os.path.join(RES, "eval_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    fig, ax = plt.subplots(figsize=(2.6, 2.35))
    lo, hi = 1.5, 400
    ax.fill_between([lo, hi], [lo / 2, hi / 2], [lo * 2, hi * 2], color="#E8F1FA", lw=0)
    ax.plot([lo, hi], [lo, hi], color=C_OURS, lw=1, ls="--")
    for c in CLASSES:
        fc = [x for x in fa if x["cls"] == c]
        ax.scatter([x["h_meas"] * 100 for x in fc], [x["h_ball"] * 100 for x in fc], s=13,
                   color=CLASS_COLORS[c], alpha=0.85, label=f"{c} ({len(fc)})", edgecolor="none")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, 60); ax.set_ylim(lo, hi)
    ax.set_xlabel("영상에서 잰 점프 높이 (cm)")
    ax.set_ylabel("체공시간으로 계산한 높이 (cm)")
    from matplotlib.patches import Patch
    h, l = ax.get_legend_handles_labels()
    h.append(Patch(color="#E8F1FA")); l.append("±2배 = 물리적으로 일관")
    ax.legend(h, l, fontsize=6, loc="lower right", handletextpad=0.3, borderaxespad=0.2, labelspacing=0.2)
    save(fig, "e2_physics_check.png")


if __name__ == "__main__":
    main()
