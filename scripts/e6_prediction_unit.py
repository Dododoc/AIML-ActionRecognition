"""
E8 - how to present predictions (Final Guide p.2: window / segment / video unit is free, explain the choice).
No retraining: re-uses the cross-validation probabilities of an experiment (default E7) and averages the
class probabilities of k neighbouring windows of the same clip (centred), or of the whole clip.

    python scripts/e6_prediction_unit.py E7

Reports accuracy, macro-F1 and how often the shown label changes between consecutive windows (flicker).
Writes results/experiments/E8_prediction_unit.json and .png.
"""
import json
import os
import sys

import numpy as np
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils.exp_core import OUT_DIR  # noqa: E402
from utils.plot_style import plt, C_OURS, C_PROV  # noqa: E402


def smooth_probs(P, clip, start, k, stride):
    """Average of the k centred neighbouring windows of the same clip (only windows that are adjacent in
    time; windows removed as idle break the run)."""
    if k == 1:
        return P
    out = np.zeros_like(P)
    for c in np.unique(clip):
        idx = np.where(clip == c)[0]
        idx = idx[np.argsort(start[idx])]
        for j, i in enumerate(idx):
            nb = [idx[t] for t in range(max(0, j - k // 2), min(len(idx), j + k // 2 + 1))
                  if abs(start[idx[t]] - start[i]) <= stride * (k // 2)]
            out[i] = P[nb].mean(0)
    return out


def flicker(pred, clip, start):
    ch = []
    for c in np.unique(clip):
        idx = np.where(clip == c)[0]
        idx = idx[np.argsort(start[idx])]
        ch += list(pred[idx][1:] != pred[idx][:-1])
    return float(np.mean(ch))


def main(exp_id="E7"):
    with open(os.path.join(OUT_DIR, f"{exp_id}.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)["cfg"]
    p = np.load(os.path.join(OUT_DIR, f"{exp_id}_pred.npz"))
    P, y, clip, start = p["probs"], p["y"], p["clip"], p["start"]
    rows = []
    for k in [1, 3, 5, 7]:
        accs, f1s, fls = [], [], []
        for s in range(len(P)):
            pr = smooth_probs(P[s], clip, start, k, cfg["stride"]).argmax(1)
            accs.append((pr == y).mean()); f1s.append(f1_score(y, pr, average="macro"))
            fls.append(flicker(pr, clip, start))
        span = (cfg["seq_len"] + cfg["stride"] * (k - 1)) / 30
        rows.append(dict(unit=f"{k} windows", k=k, span_s=span, acc=float(np.mean(accs)), acc_std=float(np.std(accs)),
                         macro_f1=float(np.mean(f1s)), flicker=float(np.mean(fls))))
        print(f"k={k} (~{span:.1f} s): acc {np.mean(accs)*100:.1f} ± {np.std(accs)*100:.1f}  "
              f"macro-F1 {np.mean(f1s):.3f}  label changes {np.mean(fls)*100:.1f}%")
    accs = []
    for s in range(len(P)):
        accs.append(np.mean([P[s][clip == c].mean(0).argmax() == y[clip == c][0] for c in np.unique(clip)]))
    rows.append(dict(unit="whole clip", acc=float(np.mean(accs)), acc_std=float(np.std(accs)),
                     n_clips=int(len(np.unique(clip)))))
    print(f"whole clip: acc {np.mean(accs)*100:.1f} ± {np.std(accs)*100:.1f} ({len(np.unique(clip))} clips)")
    with open(os.path.join(OUT_DIR, "E8_prediction_unit.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(source=exp_id, rows=rows, chosen_k=3), fh, indent=1, ensure_ascii=False)

    r = [x for x in rows if "k" in x]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.plot([x["span_s"] for x in r], [x["acc"] * 100 for x in r], "o-", color=C_OURS, label="정확도 (%)")
    ax2 = ax.twinx()
    ax2.plot([x["span_s"] for x in r], [x["flicker"] * 100 for x in r], "s--", color=C_PROV, label="라벨 변경 (%)")
    ax.set_xlabel("예측에 쓰는 시간 (s)"); ax.set_ylabel("정확도 (%)"); ax2.set_ylabel("인접 윈도우 라벨 변경 (%)")
    ax2.grid(False)
    ax.axvline(r[1]["span_s"], color="#9AA5B1", lw=1, ls=":")
    fig.legend(loc="upper center", fontsize=8, ncol=2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "E8_prediction_unit.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:2])
