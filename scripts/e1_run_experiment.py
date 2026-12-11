"""
Run experiments from scripts/experiments.py with the shared protocol (utils/exp_core.py).

    python scripts/e1_run_experiment.py B0            # one experiment
    python scripts/e1_run_experiment.py B0 E1 E2      # several
    python scripts/e1_run_experiment.py --all         # every experiment in the table

Writes results/experiments/<ID>.json, <ID>_pred.npz and <ID>.png (confusion matrix + learning curve).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")  # Korean text and symbols in the Windows console
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from utils.plot_style import plt, C_TEXT, C_OURS, C_RAW  # noqa: E402
from utils.exp_core import OUT_DIR, run_cv  # noqa: E402
from utils.exp_data import CLASSES  # noqa: E402
from experiments import EXPERIMENTS, config  # noqa: E402

SHORT = ["Squat", "JumpSq", "JJack", "Lunge"]


def figure(res):
    cm = np.array(res["cm"], float)
    cmn = cm / cm.sum(1, keepdims=True) * 100
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw=dict(width_ratios=[1, 1.15]))
    a.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            a.text(j, i, f"{cmn[i, j]:.0f}", ha="center", va="center", fontsize=9,
                   color="white" if cmn[i, j] > 55 else C_TEXT)
    a.set_xticks(range(4)); a.set_xticklabels(SHORT, fontsize=8)
    a.set_yticks(range(4)); a.set_yticklabels(SHORT, fontsize=8)
    a.set_xlabel("예측"); a.set_ylabel("정답"); a.grid(False)
    a.set_title(f"{res['id']}  acc {res['acc_mean']*100:.1f}%  F1 {res['macro_f1_mean']:.3f}", fontsize=9.5)
    ep = np.arange(1, len(res["curve_train"]) + 1)
    b.plot(ep, np.array(res["curve_train"]) * 100, color=C_RAW, label="학습")
    b.plot(ep, np.array(res["curve_val"]) * 100, color=C_OURS, label="검증 (영상 단위)")
    b.set_xlabel("epoch"); b.set_ylabel("정확도 (%)"); b.set_ylim(0, 100); b.legend(fontsize=8)
    b.set_title("학습 곡선 (15회 평균)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, f"{res['id']}.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    ids = list(EXPERIMENTS) if a.all else a.ids
    for exp_id in ids:
        cfg = config(exp_id)
        print(f"\n=== {exp_id}: {EXPERIMENTS[exp_id]['change']}")
        print("    " + json.dumps(cfg, ensure_ascii=False))
        res = run_cv(exp_id, cfg)
        figure(res)
        pc = "  ".join(f"{c} {res['per_class'][c]['f1']:.2f}" for c in CLASSES)
        print(f"--> {exp_id}: acc {res['acc_mean']*100:.1f} ± {res['acc_std']*100:.1f}  "
              f"macro-F1 {res['macro_f1_mean']:.3f} ± {res['macro_f1_std']:.3f}  "
              f"train acc {res['train_acc_mean']*100:.1f}  ({res['n_windows']} windows, {res['seconds']} s)")
        print(f"    per-class F1: {pc}")
        a = res["active"]
        print(f"    on moving windows ({a['n_windows']}): acc {a['acc_mean']*100:.1f} ± {a['acc_std']*100:.1f}  "
              f"macro-F1 {a['macro_f1_mean']:.3f}")


if __name__ == "__main__":
    main()
