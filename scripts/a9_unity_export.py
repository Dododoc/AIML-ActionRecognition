"""
a9_unity_export.py - time-aligned Unity CSVs for the Raw | Provided | Ours character comparison.
Raw and Provided are at the video's native fps -> resampled to 30 fps like Ours, so frame k is the
same instant in all three files (and in the source video at time start/fps + k/30).
    data/unity/<clip>/{raw,provided,ours}.csv   (frame, landmark, x, y, z, visibility - course format)
    data/unity/<clip>/meta.json
"""
import os, sys, json
import numpy as np
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils import motion_pp as pp

PROC = os.path.join(ROOT, "data", "processed")
OUT = os.path.join(ROOT, "data", "unity")
CLIPS = ["Azl5tkCzDcc_c0", "2PIPADMFYCA_c0", "uLVt6u15L98_c0", "LlWTIjqtetY_c0"]


def write_csv(motion, path):
    T, n, _ = motion.shape
    rows = np.column_stack([np.repeat(np.arange(T), n), np.tile(np.arange(n), T),
                            motion.reshape(-1, 3), np.ones(T * n)])
    with open(path, "w", encoding="utf8", newline="\n") as f:
        f.write("frame,landmark,x,y,z,visibility\n")
        for r in rows:
            f.write(f"{int(r[0])},{int(r[1])},{r[2]:.5f},{r[3]:.5f},{r[4]:.5f},1.0\n")


def main(clips):
    summary = {r["clip"]: r for r in json.load(open(os.path.join(PROC, "summary.json")))}
    for clip in clips:
        s = summary[clip]
        base = glob(os.path.join(PROC, "*", f"{clip}_ours.npy"))[0][: -len("_ours.npy")]
        ours = np.load(base + "_ours.npy")
        raw = pp.resample(np.load(base + "_raw.npy"), s["fps"], 30.0)
        prov = pp.resample(np.load(base + "_target.npy"), s["fps"], 30.0)
        n = min(len(raw), len(prov), len(ours))
        od = os.path.join(OUT, clip)
        os.makedirs(od, exist_ok=True)
        for name, m in [("raw", raw), ("provided", prov), ("ours", ours)]:
            write_csv(m[:n], os.path.join(od, f"{name}.csv"))
        json.dump(dict(clip=clip, cls=s["cls"], video=s["video"], start=s["start"], fps=s["fps"], n=n),
                  open(os.path.join(od, "meta.json"), "w"), indent=1)
        print(clip, n, "frames ->", od)


if __name__ == "__main__":
    main(sys.argv[1:] or CLIPS)
