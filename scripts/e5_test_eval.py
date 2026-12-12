"""
Evaluate saved models on the self-filmed TEST videos (data/test_keypoints/), which were used for neither
training nor validation. Run this once, after the final settings were fixed by cross-validation.

    python scripts/p1_create_raw_keypoints.py --test      # videos -> data/test_keypoints/<Class>/*.npz
    python scripts/e5_test_eval.py B0 E7                  # baseline vs final model

Writes results/test/<ID>.json and <ID>.png (confusion matrix) and per-clip accuracy.
"""
import glob
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from e6_prediction_unit import smooth_probs  # noqa: E402
from utils import motion_pp as pp  # noqa: E402
from utils.exp_core import _windows, predict_proba  # noqa: E402
from utils.exp_data import CLASSES, load_clips  # noqa: E402
from utils.exp_models import build_model  # noqa: E402
from utils.plot_style import plt, C_TEXT  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "test")
TEST_KP = os.path.join(ROOT, "data", "test_keypoints")
JUMP_SHARE = 0.30          # same video-level rule as app.py decide() (fixed before the test evaluation)


def decide(share):
    top = int(share.argmax())
    if CLASSES[top] == "Squat" and share[CLASSES.index("JumpSquat")] >= JUMP_SHARE:
        return CLASSES.index("JumpSquat")
    return top


def coverage(cfg, w, video):
    """Seconds of the video covered by at least one judged window / video length."""
    path = glob.glob(os.path.join(TEST_KP, "*", f"{video}.npz"))[0]
    rec = pp.load_npz(path)
    fps, n = rec["fps"], rec["F"]
    covered = np.zeros(n, bool)
    m = w["video"] == video
    if cfg["prep"] == "raw":                       # provided loader: detected frames only, native fps
        frames = np.unique(np.load(path, allow_pickle=True)["data"][:, 0].astype(int))
        for st in w["start"][m]:
            covered[frames[st:st + cfg["seq_len"]]] = True
    else:                                          # curated segments resampled to 30 fps
        seg = [s for s, _ in pp.curate_segments(rec)]
        for c, st in zip(w["clip"][m], w["start"][m]):
            f0 = seg[int(c.rsplit("_c", 1)[1])] + st * fps / 30.0
            covered[int(np.ceil(f0)):min(n, int(f0 + cfg["seq_len"] * fps / 30.0))] = True
    return float(covered.mean()), n / fps


SHORT = ["Squat", "JumpSq", "JJack", "Lunge"]


def load_model(exp_id):
    ck = torch.load(os.path.join(ROOT, "checkpoints", f"{exp_id}.pth"), weights_only=False)
    T, F = ck["input_shape"]
    model = build_model(ck["cfg"]["model"], T, F, len(ck["classes"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["cfg"]


def evaluate(exp_id):
    model, cfg = load_model(exp_id)
    clips = load_clips(cfg["prep"], "test", rebuild=True)
    w = _windows(clips, cfg)
    P = predict_proba(model, w["F"])
    y, pred = w["y"], P.argmax(1)
    n = len(CLASSES)
    cm = confusion_matrix(y, pred, labels=range(n))
    per_clip = {c: dict(cls=CLASSES[int(y[w["clip"] == c][0])], n=int((w["clip"] == c).sum()),
                        acc=float((pred[w["clip"] == c] == y[w["clip"] == c]).mean()),
                        pred_counts=np.bincount(pred[w["clip"] == c], minlength=n).tolist())
                for c in sorted(set(w["clip"]))}
    # video level (as shown in the demo app): 3-window smoothing, share of windows, jump-evidence rule.
    # Videos without any judged window count as "not judged" (wrong) - they are part of the test set.
    Ps = smooth_probs(P, w["clip"], w["start"], 3, cfg["stride"])
    videos = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(TEST_KP, "*", "*.npz")))
    per_video = {}
    for v in videos:
        cls = os.path.basename(os.path.dirname(glob.glob(os.path.join(TEST_KP, "*", f"{v}.npz"))[0]))
        m = w["video"] == v
        cov, dur = coverage(cfg, w, v)
        if m.any():
            share = np.bincount(Ps[m].argmax(1), minlength=n) / m.sum()
            vp = decide(share)
        else:
            share, vp = np.zeros(n), -1
        per_video[v] = dict(cls=cls, n_windows=int(m.sum()), seconds=round(dur, 1), coverage=round(cov, 3),
                            window_acc=float((pred[m] == y[m]).mean()) if m.any() else None,
                            video_pred=CLASSES[vp] if vp >= 0 else "not judged", share=share.round(3).tolist())
    vid_ok = [r["video_pred"] == r["cls"] for r in per_video.values()]
    tot = sum(r["seconds"] for r in per_video.values())
    res_cov = dict(videos_judged=int(sum(r["n_windows"] > 0 for r in per_video.values())), videos=len(per_video),
                   seconds_judged=round(sum(r["seconds"] * r["coverage"] for r in per_video.values()), 1),
                   seconds=round(tot, 1))
    res = dict(id=exp_id, cfg=cfg, n_windows=int(len(y)), n_clips=len(per_clip),
               video_acc=float(np.mean(vid_ok)), coverage=res_cov, per_video=per_video,
               acc=float((pred == y).mean()), macro_f1=float(f1_score(y, pred, average="macro")),
               f1=dict(zip(CLASSES, f1_score(y, pred, average=None, labels=range(n)).tolist())),
               cm=cm.tolist(), per_clip=per_clip)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{exp_id}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(OUT_DIR, f"{exp_id}_pred.npz"), probs=P, y=y, clip=w["clip"],
                        start=w["start"])
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{cmn[i, j]:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if cmn[i, j] > 55 else C_TEXT)
    ax.set_xticks(range(n)); ax.set_xticklabels(SHORT, fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(SHORT, fontsize=8)
    ax.set_xlabel("예측"); ax.set_ylabel("정답"); ax.grid(False)
    ax.set_title(f"테스트 {exp_id}  acc {res['acc']*100:.1f}%", fontsize=9.5)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, f"{exp_id}.png"), dpi=200); plt.close(fig)
    print(f"{exp_id}: test acc {res['acc']*100:.1f}%  macro-F1 {res['macro_f1']:.3f}  "
          f"({res['n_windows']} windows, {res['n_clips']} clips)")
    c = res["coverage"]
    print(f"   video level: {res['video_acc']*100:.1f}% of {c['videos']} videos  |  coverage: "
          f"{c['videos_judged']}/{c['videos']} videos, {c['seconds_judged']}/{c['seconds']} s judged")
    for v, r in per_video.items():
        wa = "  -  " if r["window_acc"] is None else f"{r['window_acc']*100:5.1f}"
        print(f"   {v:30s} {r['cls']:12s} windows {r['n_windows']:3d} cover {r['coverage']*100:4.0f}%  "
              f"window acc {wa}%  video -> {r['video_pred']}")
    return res


if __name__ == "__main__":
    for e in sys.argv[1:]:
        evaluate(e)
