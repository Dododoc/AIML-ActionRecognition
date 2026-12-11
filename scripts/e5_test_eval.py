"""
Evaluate saved models on the self-filmed TEST videos (data/test_keypoints/), which were used for neither
training nor validation. Run this once, after the final settings were fixed by cross-validation.

    python scripts/p1_create_raw_keypoints.py --test      # videos -> data/test_keypoints/<Class>/*.npz
    python scripts/e5_test_eval.py B0 E7                  # baseline vs final model

Writes results/test/<ID>.json and <ID>.png (confusion matrix) and per-clip accuracy.
"""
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
from utils.exp_core import _windows, predict_proba  # noqa: E402
from utils.exp_data import CLASSES, load_clips  # noqa: E402
from utils.exp_models import build_model  # noqa: E402
from utils.plot_style import plt, C_TEXT  # noqa: E402

OUT_DIR = os.path.join(ROOT, "results", "test")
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
    res = dict(id=exp_id, cfg=cfg, n_windows=int(len(y)), n_clips=len(per_clip),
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
    for c, r in per_clip.items():
        print(f"   {c:30s} {r['cls']:12s} acc {r['acc']*100:5.1f}%  predicted {r['pred_counts']}")
    return res


if __name__ == "__main__":
    for e in sys.argv[1:]:
        evaluate(e)
