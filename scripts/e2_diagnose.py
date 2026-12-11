"""
Diagnosis tools: compare two experiments the way the Final Guide asks
("did the problem found in the previous result actually shrink, and did another class get worse?").

    python scripts/e2_diagnose.py B0 E1

Prints: overall / per-class F1 change, confusion-matrix change, accuracy by body-facing angle,
per-video accuracy changes. Saves results/experiments/compare_<A>_<B>.json.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")  # Korean text and symbols in the Windows console
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.exp_core import OUT_DIR  # noqa: E402
from utils.exp_data import CLASSES, facing_angle, load_clips, make_windows  # noqa: E402

YAW_BINS = [(-180, -60), (-60, -20), (-20, 20), (20, 60), (60, 180)]


def load(exp_id):
    with open(os.path.join(OUT_DIR, f"{exp_id}.json"), encoding="utf-8") as fh:
        r = json.load(fh)
    p = np.load(os.path.join(OUT_DIR, f"{exp_id}_pred.npz"))
    correct = (p["probs"].argmax(2) == p["y"]).mean(0)        # per window, averaged over seeds
    return r, p, correct


def window_yaw(cfg):
    """Facing angle of each window in camera coordinates (before any alignment), degrees, keyed by window."""
    w = make_windows(load_clips(cfg["prep"]), cfg["seq_len"], cfg["stride"])
    yaw = np.degrees(facing_angle(w["X"]))
    return {(c, int(s)): a for c, s, a in zip(w["clip"], w["start"], yaw)}


def yaw_table(cfg, correct, keys):
    lut = window_yaw(cfg)
    yaw = np.array([lut[k] for k in keys])
    rows = []
    for lo, hi in YAW_BINS:
        m = (yaw >= lo) & (yaw < hi)
        rows.append(dict(bin=f"[{lo},{hi})", n=int(m.sum()), acc=float(correct[m].mean())))
    rows.append(dict(bin="yaw<0", n=int((yaw < 0).sum()), acc=float(correct[yaw < 0].mean())))
    rows.append(dict(bin="yaw>=0", n=int((yaw >= 0).sum()), acc=float(correct[yaw >= 0].mean())))
    return rows


def main(a, b):
    ra, pa, ca = load(a)
    rb, pb, cb = load(b)
    out = dict(a=a, b=b)
    # compare on the windows both experiments evaluated (E2+ drop idle windows)
    ka = [(c, int(s)) for c, s in zip(pa["clip"], pa["start"])]
    kb = {(c, int(s)): i for i, (c, s) in enumerate(zip(pb["clip"], pb["start"]))}
    common = [i for i, k in enumerate(ka) if k in kb]
    ib = [kb[ka[i]] for i in common]
    keys = [ka[i] for i in common]
    ca, cb = ca[common], cb[ib]
    print(f"common windows: {len(common)} (of {len(ka)} / {len(kb)});  acc there: "
          f"{a} {ca.mean()*100:.1f}  {b} {cb.mean()*100:.1f}")
    print(f"{a}: acc {ra['acc_mean']*100:.1f}  F1 {ra['macro_f1_mean']:.3f}  train {ra['train_acc_mean']*100:.1f}")
    print(f"{b}: acc {rb['acc_mean']*100:.1f}  F1 {rb['macro_f1_mean']:.3f}  train {rb['train_acc_mean']*100:.1f}")
    print("\nper-class F1")
    out["per_class_f1"] = {}
    for c in CLASSES:
        fa, fb = ra["per_class"][c]["f1"], rb["per_class"][c]["f1"]
        out["per_class_f1"][c] = [fa, fb]
        print(f"  {c:12s} {fa:.3f} -> {fb:.3f}  ({fb - fa:+.3f})")
    na = np.array(ra["cm"], float); na = na / na.sum(1, keepdims=True) * 100
    nb = np.array(rb["cm"], float); nb = nb / nb.sum(1, keepdims=True) * 100
    print("\nconfusion matrix change (row %, B - A)")
    print("              " + " ".join(f"{c[:8]:>9s}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f"  {c:12s}" + " ".join(f"{nb[i, j] - na[i, j]:+9.1f}" for j in range(4)))
    out["cm_row_pct"] = [na.tolist(), nb.tolist()]

    if ra["cfg"]["prep"] == rb["cfg"]["prep"] and ra["cfg"]["seq_len"] == rb["cfg"]["seq_len"]:
        ya = yaw_table(ra["cfg"], ca, keys)
        yb = yaw_table(rb["cfg"], cb, keys)
        print("\naccuracy by body-facing angle (camera coordinates)")
        for r1, r2 in zip(ya, yb):
            print(f"  {r1['bin']:12s} n={r1['n']:4d}  {r1['acc']*100:5.1f} -> {r2['acc']*100:5.1f}")
        out["yaw"] = [ya, yb]

    print("\nper-video accuracy (largest changes)")
    pv = [(v, ra["per_video"][v]["cls"], ra["per_video"][v]["acc"], rb["per_video"][v]["acc"])
          for v in ra["per_video"] if v in rb["per_video"]]
    pv.sort(key=lambda t: t[3] - t[2])
    for v, c, x, y in pv[:5] + [("...", "", 0, 0)] + pv[-5:]:
        print(f"  {v:14s} {c:12s} {x*100:5.1f} -> {y*100:5.1f}" if v != "..." else "  ...")
    out["per_video"] = pv
    with open(os.path.join(OUT_DIR, f"compare_{a}_{b}.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
