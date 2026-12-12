"""
Why the split is made by VIDEO: the same baseline (B0) evaluated with two kinds of 5-fold split.

    python scripts/e0_split_check.py        # -> results/experiments/split_check.json

  video  : all windows of a video are in the same fold (the protocol of every experiment)
  window : windows are shuffled regardless of the video they come from. Neighbouring windows overlap by
           half (stride 15 of 30 frames), so the model is tested on scenes it has already seen.
"""
import json
import os
import sys

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from experiments import config  # noqa: E402
from utils.exp_core import OUT_DIR, predict_proba, prepare, train_one, video_folds  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def main():
    cfg = config("B0")
    _, w, _ = prepare(cfg, "train")
    X, y, video = w["F"], w["y"], w["video"]
    out = {}
    for kind in ("video", "window"):
        accs = []
        for seed in cfg["seeds"]:
            if kind == "video":
                fold = video_folds(video, y, cfg["folds"], seed)
            else:
                fold = np.zeros(len(y), int)
                for k, (_, te) in enumerate(StratifiedKFold(cfg["folds"], shuffle=True, random_state=seed).split(X, y)):
                    fold[te] = k
            pred = np.zeros(len(y), int)
            for k in range(cfg["folds"]):
                tr, te = fold != k, fold == k
                model, _ = train_one(cfg, X[tr], y[tr], None, None, seed)
                pred[te] = predict_proba(model, X[te]).argmax(1)
            accs.append(float((pred == y).mean()))
            print(f"{kind:6s} split  seed {seed}: {accs[-1] * 100:.1f}%")
        out[kind] = dict(acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)), per_seed=accs)
    print(f"video split {out['video']['acc_mean'] * 100:.1f}%  vs  window split {out['window']['acc_mean'] * 100:.1f}%")
    with open(os.path.join(OUT_DIR, "split_check.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
