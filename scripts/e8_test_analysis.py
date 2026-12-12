"""
Failure analysis of the single test-set run (no retraining, no change of the models; reads the saved
predictions of scripts/e5_test_eval.py and the E7 cross-validation predictions).

    python scripts/e8_test_analysis.py

 1. fair B0 vs E7: frame-level accuracy on the frames both models judged (B0 judges every detected frame,
    E7 only clean full-body moving parts)
 2. JumpSquat accuracy by jump height (highest point of the lowest foot in the window): CV vs test
 3. accuracy by camera view (front / 45 deg / side, from the test file names)
 4. side-view jumping jack: how wide the arms/legs open sideways in the 3D keypoints, by view
 5. uncertainty: 95% bootstrap intervals, resampling the 21 test VIDEOS (windows of one video are not
    independent, so videos are the unit)
Writes results/test/analysis.json and analysis.png.
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from utils import motion_pp as pp  # noqa: E402
from utils.exp_core import OUT_DIR as CV_DIR  # noqa: E402
from utils.exp_data import CLASSES, align_facing, load_clips, make_windows  # noqa: E402
from utils.plot_style import plt, C_OURS, C_PROV, C_TEXT  # noqa: E402

TEST_DIR = os.path.join(ROOT, "results", "test")
TEST_KP = os.path.join(ROOT, "data", "test_keypoints")
BINS = [(-1, 0.10, "<10 cm"), (0.10, 0.20, "10-20 cm"), (0.20, 9, "≥20 cm")]


def load(exp_id):
    with open(os.path.join(TEST_DIR, f"{exp_id}.json"), encoding="utf-8") as fh:
        r = json.load(fh)
    return r, np.load(os.path.join(TEST_DIR, f"{exp_id}_pred.npz"))


def windows_for(cfg, split):
    """Windows in the same order as in evaluation (same filters), with raw X for measurements."""
    w = make_windows(load_clips(cfg["prep"], split), cfg["seq_len"], cfg["stride"])
    if cfg["min_speed"] > 0:
        keep = w["speed"] >= cfg["min_speed"]
        w = {k: v[keep] for k, v in w.items()}
    return w


def view_of(video):
    return "side" if "_side" in video else "45°" if "_45" in video else "front"


def frame_preds(cfg, w, pred):
    """video -> per-frame label (-1 = not judged), nearest window centre wins."""
    out = {}
    for path in sorted(glob.glob(os.path.join(TEST_KP, "*", "*.npz"))):
        v = os.path.basename(path)[:-4]
        rec = pp.load_npz(path)
        n, fps = rec["F"], rec["fps"]
        lab, best = np.full(n, -1), np.full(n, np.inf)
        m = np.flatnonzero(w["video"] == v)
        if cfg["prep"] == "raw":
            frames = np.unique(np.load(path, allow_pickle=True)["data"][:, 0].astype(int))
            spans = [(frames[w["start"][i]], frames[min(len(frames) - 1, w["start"][i] + cfg["seq_len"] - 1)] + 1)
                     for i in m]
        else:
            seg = [s for s, _ in pp.curate_segments(rec)]
            spans = []
            for i in m:
                f0 = seg[int(w["clip"][i].rsplit("_c", 1)[1])] + w["start"][i] * fps / 30.0
                spans.append((f0, f0 + cfg["seq_len"] * fps / 30.0))
        for i, (f0, f1) in zip(m, spans):
            mid = (f0 + f1) / 2
            for f in range(max(0, int(np.ceil(f0))), min(n, int(f1))):
                if abs(f - mid) < best[f]:
                    best[f], lab[f] = abs(f - mid), pred[i]
        out[v] = (lab, CLASSES.index(os.path.basename(os.path.dirname(path))))
    return out


def main():
    rb, pb = load("B0")
    re_, pe = load("E7")
    res = {}

    # 1. fair comparison on frames judged by both ----------------------------------------------------
    wb, we = windows_for(rb["cfg"], "test"), windows_for(re_["cfg"], "test")
    assert (wb["clip"] == pb["clip"]).all() and (we["clip"] == pe["clip"]).all()
    fb = frame_preds(rb["cfg"], wb, pb["probs"].argmax(1))
    fe = frame_preds(re_["cfg"], we, pe["probs"].argmax(1))
    both = {"B0": [], "E7": [], "y": [], "view": []}
    for v in fb:
        lb, y = fb[v]
        le, _ = fe[v]
        m = (lb >= 0) & (le >= 0)
        both["B0"] += list(lb[m]); both["E7"] += list(le[m]); both["y"] += [y] * m.sum(); both["view"] += [view_of(v)] * m.sum()
    y = np.array(both["y"])
    fair = {k: float((np.array(both[k]) == y).mean()) for k in ("B0", "E7")}
    per_cls = {k: {c: float((np.array(both[k])[y == i] == i).mean()) for i, c in enumerate(CLASSES)} for k in ("B0", "E7")}
    res["fair_frames"] = dict(n_frames=int(len(y)), acc=fair, per_class_recall=per_cls)
    print(f"1. frames judged by both models: {len(y)}  B0 {fair['B0']*100:.1f}%  E7 {fair['E7']*100:.1f}%")
    for c in CLASSES:
        print(f"     {c:12s} recall B0 {per_cls['B0'][c]*100:5.1f}%  E7 {per_cls['E7'][c]*100:5.1f}%")

    # 2. JumpSquat by jump height: CV vs test ---------------------------------------------------------
    def jump_table(w, pred, y):
        fl = w["X"][:, :, pp.FOOT_JOINTS, 1].min(2).max(1)
        rows = {}
        for lo, hi, name in BINS:
            m = (y == 1) & (fl >= lo) & (fl < hi)
            rows[name] = dict(n=int(m.sum()), acc=float((pred[m] == 1).mean()) if m.any() else None,
                              to_squat=float((pred[m] == 0).mean()) if m.any() else None)
        return rows
    cv = np.load(os.path.join(CV_DIR, "E7_pred.npz"))
    wcv = windows_for(re_["cfg"], "train")
    assert (wcv["clip"] == cv["clip"]).all()
    jt = {"CV (학습 영상, 처음 보는 fold)": jump_table(wcv, cv["probs"].mean(0).argmax(1), cv["y"]),
          "테스트": jump_table(we, pe["probs"].argmax(1), pe["y"])}
    res["jumpsquat_by_height"] = jt
    print("2. E7 JumpSquat windows by jump height")
    for k, rows in jt.items():
        cells = []
        for n, r in rows.items():
            acc = "-" if r["acc"] is None else f"{r['acc'] * 100:.0f}%"
            cells.append(f"{n} n={r['n']} acc={acc}")
        print(f"     {k}: " + "  ".join(cells))

    # 3. by camera view (window level, each model on its own windows) -------------------------------
    vt = {}
    for k, w, p in (("B0", wb, pb), ("E7", we, pe)):
        pr, yy = p["probs"].argmax(1), p["y"]
        views = np.array([view_of(v) for v in w["video"]])
        vt[k] = {vv: dict(n=int((views == vv).sum()), acc=float((pr[views == vv] == yy[views == vv]).mean()))
                 for vv in ("front", "45°", "side")}
    res["by_view"] = vt
    print("3. by view: " + "  ".join(f"{vv}: B0 {vt['B0'][vv]['acc']*100:.0f}% / E7 {vt['E7'][vv]['acc']*100:.0f}%"
                                     for vv in ("front", "45°", "side")))

    # 4. jumping jack sideways opening by view ------------------------------------------------------
    def opening(w, sel):
        Xa = align_facing(w["X"][sel])                              # body left-right = x after alignment
        wr = np.abs(Xa[:, :, 15, 0] - Xa[:, :, 16, 0])               # wrist-to-wrist sideways distance
        an = np.abs(Xa[:, :, 27, 0] - Xa[:, :, 28, 0])               # ankle-to-ankle
        return (wr.max(1) - wr.min(1)), (an.max(1) - an.min(1))
    jj = {}
    for vv in ("front", "45°", "side"):
        sel = (we["y"] == 2) & np.array([view_of(v) == vv for v in we["video"]])
        if sel.any():
            a, b = opening(we, sel)
            jj[f"테스트 {vv}"] = dict(n=int(sel.sum()), wrist_cm=float(np.median(a) * 100), ankle_cm=float(np.median(b) * 100))
    sel = wcv["y"] == 2
    a, b = opening(wcv, sel)
    jj["학습 영상 전체"] = dict(n=int(sel.sum()), wrist_cm=float(np.median(a) * 100), ankle_cm=float(np.median(b) * 100))
    res["jumpingjack_opening"] = jj
    print("4. JumpingJack sideways opening (median range within a window)")
    for k, r in jj.items():
        print(f"     {k:14s} n={r['n']:3d}  wrists {r['wrist_cm']:5.1f} cm  ankles {r['ankle_cm']:5.1f} cm")

    # 5. bootstrap over videos -----------------------------------------------------------------------
    rng = np.random.default_rng(0)
    vids = sorted(fb)
    def per_video(w, p):                       # video -> (correct windows, windows)
        ok = p["probs"].argmax(1) == p["y"]
        return {v: (int(ok[w["video"] == v].sum()), int((w["video"] == v).sum())) for v in vids}
    cb, ce = per_video(wb, pb), per_video(we, pe)
    fr = {v: (int(((fb[v][0] == fb[v][1]) & (fb[v][0] >= 0) & (fe[v][0] >= 0)).sum()),
              int(((fe[v][0] == fe[v][1]) & (fb[v][0] >= 0) & (fe[v][0] >= 0)).sum()),
              int(((fb[v][0] >= 0) & (fe[v][0] >= 0)).sum())) for v in vids}
    stats = {"B0 window acc": [], "E7 window acc": [], "E7 - B0 (own windows)": [], "E7 - B0 (same frames)": []}
    for _ in range(10000):
        pick = rng.choice(len(vids), len(vids))
        sv = [vids[i] for i in pick]
        nb, ne = sum(cb[v][1] for v in sv), sum(ce[v][1] for v in sv)
        nf = sum(fr[v][2] for v in sv)
        if not (nb and ne and nf):
            continue
        ab, ae = sum(cb[v][0] for v in sv) / nb, sum(ce[v][0] for v in sv) / ne
        stats["B0 window acc"].append(ab); stats["E7 window acc"].append(ae)
        stats["E7 - B0 (own windows)"].append(ae - ab)
        stats["E7 - B0 (same frames)"].append((sum(fr[v][1] for v in sv) - sum(fr[v][0] for v in sv)) / nf)
    res["bootstrap_95"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in stats.items()}
    res["bootstrap_95"]["P(E7 > B0, same frames)"] = float(np.mean(np.array(stats["E7 - B0 (same frames)"]) > 0))
    print("5. 95% bootstrap intervals over the 21 test videos (10,000 resamples)")
    for k, v in res["bootstrap_95"].items():
        print(f"     {k:26s} " + (f"{v[0]*100:5.1f} .. {v[1]*100:5.1f} %p" if isinstance(v, list) else f"{v*100:.1f}%"))

    with open(os.path.join(TEST_DIR, "analysis.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)

    # figure ------------------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
    x = np.arange(len(CLASSES))
    ax[0].bar(x - 0.2, [per_cls["B0"][c] * 100 for c in CLASSES], 0.4, color=C_PROV, label="B0")
    ax[0].bar(x + 0.2, [per_cls["E7"][c] * 100 for c in CLASSES], 0.4, color=C_OURS, label="E7")
    ax[0].set_xticks(x); ax[0].set_xticklabels(["Squat", "JumpSq", "JJack", "Lunge"], fontsize=8)
    ax[0].set_ylim(0, 105); ax[0].set_ylabel("재현율 (%)"); ax[0].legend(fontsize=8, loc="center", bbox_to_anchor=(0.38, 0.62))
    ax[0].set_title(f"같은 프레임 비교 ({len(y)}프레임)\nB0 {fair['B0']*100:.1f}% vs E7 {fair['E7']*100:.1f}%", fontsize=9)
    names = [n for _, _, n in BINS]
    for off, (k, col) in zip((-0.2, 0.2), zip(jt, ("#9AA5B1", C_OURS))):
        vals = [np.nan if jt[k][n]["acc"] is None else jt[k][n]["acc"] * 100 for n in names]
        ax[1].bar(np.arange(3) + off, vals, 0.4, color=col, label=k)
        for i, n in enumerate(names):
            ax[1].text(i + off, 2, f"n={jt[k][n]['n']}", ha="center", fontsize=7, color="white" if jt[k][n]["n"] else C_TEXT)
    ax[1].set_xticks(range(3)); ax[1].set_xticklabels(names, fontsize=8); ax[1].set_ylim(0, 105)
    ax[1].set_xlabel("윈도우 안 점프 높이"); ax[1].set_ylabel("JumpSquat 정답률 (%)")
    ax[1].legend(fontsize=7, loc="upper left"); ax[1].set_title("E7 JumpSquat: 낮게 뛰면 Squat으로", fontsize=9)
    keys = list(jj)
    ax[2].bar(np.arange(len(keys)) - 0.2, [jj[k]["wrist_cm"] for k in keys], 0.4, color=C_OURS, label="손목")
    ax[2].bar(np.arange(len(keys)) + 0.2, [jj[k]["ankle_cm"] for k in keys], 0.4, color=C_PROV, label="발목")
    ax[2].set_xticks(range(len(keys))); ax[2].set_xticklabels([k.replace("테스트 ", "") for k in keys], fontsize=8)
    ax[2].set_ylabel("좌우로 벌어지는 폭 (cm)"); ax[2].legend(fontsize=8)
    ax[2].set_title("JumpingJack: 옆에서 찍으면 벌림이 작게 측정", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(TEST_DIR, "analysis.png"), dpi=200); plt.close(fig)
    print("wrote results/test/analysis.json, analysis.png")


if __name__ == "__main__":
    main()
