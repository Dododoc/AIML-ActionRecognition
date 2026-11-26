"""
a4_classification_check.py
Does the post-processing matter for the final-project task?
Same baseline as the course (p2 windows: 30 frames, stride 15, 99 features; p3 ActionMLP, Adam 1e-3,
batch 16, 30 epochs). Only the motion data changes: Raw / Provided / Ours (all resampled to 30 fps so
that only the spatial processing differs).
Evaluation: 5-fold cross-validation split BY VIDEO (no video in train and test), 3 seeds.
"""
import os, sys, json
import numpy as np
import torch
import torch.nn as nn
from glob import glob
from torch.utils.data import TensorDataset, DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from utils import motion_pp as pp
from utils.plot_style import *  # noqa
from p3_train_mlp import ActionMLP

RAW = os.path.join(ROOT, "data", "raw_keypoints")
RES = os.path.join(ROOT, "results")
SEQ, STRIDE, K, SEEDS, EPOCHS = 30, 15, 5, [42, 43, 44], 30
torch.set_num_threads(4)


def windows(m):
    return [m[s:s + SEQ].reshape(SEQ, 99) for s in range(0, len(m) - SEQ + 1, STRIDE)]


def build():
    data = {v: [] for v in ["Raw", "Provided", "Ours"]}
    for path in sorted(glob(os.path.join(RAW, "*", "*.npz"))):
        cls = os.path.basename(os.path.dirname(path))
        vid = os.path.basename(path)[:-4]
        rec = pp.load_npz(path)
        for s, e in pp.curate_segments(rec):
            raw = pp.fill_gaps(rec["world"][s:e])
            seqs = {"Raw": pp.resample(raw, rec["fps"]),
                    "Provided": pp.resample(pp.create_height_corrected_target(raw), rec["fps"]),
                    "Ours": pp.process_clip(rec, s, e)[0]}
            for v, m in seqs.items():
                for w in windows(m):
                    data[v].append((w.astype(np.float32), CLASSES.index(cls), vid))
    return data


def folds_by_video(items, rng):
    vids_by_cls = {}
    for _, y, v in items:
        vids_by_cls.setdefault(y, set()).add(v)
    fold_of = {}
    for y, vs in vids_by_cls.items():
        vs = sorted(vs)
        rng.shuffle(vs)
        for i, v in enumerate(vs):
            fold_of[v] = i % K
    return fold_of


def train_eval(Xtr, ytr, Xte, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ActionMLP(num_classes=len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss()
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(ytr)), batch_size=16, shuffle=True, generator=g)
    for _ in range(EPOCHS):
        model.train()
        for X, y in dl:
            opt.zero_grad()
            crit(model(X), y).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xte)).argmax(1).numpy()


def main():
    data = build()
    for v in data:
        print(v, len(data[v]), "windows")
    res = {}
    for v, items in data.items():
        X = np.stack([i[0] for i in items]); y = np.array([i[1] for i in items], dtype=np.int64); vid = np.array([i[2] for i in items])
        accs, cms = [], []
        for seed in SEEDS:
            fold_of = folds_by_video(items, np.random.default_rng(seed))
            f = np.array([fold_of[x] for x in vid])
            pred = np.zeros_like(y)
            for k in range(K):
                te = f == k
                pred[te] = train_eval(X[~te], y[~te], X[te], seed)
            accs.append(float((pred == y).mean() * 100))
            cm = np.zeros((4, 4), int)
            for a, b in zip(y, pred):
                cm[a, b] += 1
            cms.append(cm)
        cm = np.sum(cms, 0)
        recall = (np.diag(cm) / cm.sum(1) * 100).tolist()
        res[v] = dict(acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)), accs=accs,
                      recall=dict(zip(CLASSES, recall)), cm=cm.tolist(),
                      squat_jumpsquat_conf=float((cm[0, 1] + cm[1, 0]) / (cm[0].sum() + cm[1].sum()) * 100))
        print(f"{v:9s} acc {np.mean(accs):5.1f} ± {np.std(accs):.1f}  recall " +
              " ".join(f"{c}:{r:5.1f}" for c, r in zip(CLASSES, recall)) +
              f"  Squat<->JumpSquat confusion {res[v]['squat_jumpsquat_conf']:.1f}%")
    # ---- is the jump information present? 1-feature test: Squat vs JumpSquat,
    # feature = max lowest-foot height in the window, threshold fitted on the training folds only
    one = {}
    for v, items in data.items():
        sel = [i for i in items if i[1] in (0, 1)]
        X = np.stack([i[0] for i in sel]).reshape(len(sel), SEQ, 33, 3)
        feat = X[:, :, pp.FOOT_JOINTS, 1].min(2).max(1)                    # max over time of lowest foot
        y = np.array([i[1] for i in sel]); vid = np.array([i[2] for i in sel])
        accs = []
        for seed in SEEDS:
            fold_of = folds_by_video(sel, np.random.default_rng(seed))
            f = np.array([fold_of[x] for x in vid]); pred = np.zeros_like(y)
            for k in range(K):
                tr, te = f != k, f == k
                cands = np.unique(feat[tr])
                best = max(cands, key=lambda th: np.mean([((feat[tr] > th) == (y[tr] == 1))[y[tr] == c].mean() for c in (0, 1)]))
                pred[te] = (feat[te] > best).astype(int)
            accs.append(float(np.mean([(pred == y)[y == c].mean() for c in (0, 1)]) * 100))
        one[v] = dict(bal_acc_mean=float(np.mean(accs)), bal_acc_std=float(np.std(accs)))
        print(f"1-feature Squat vs JumpSquat ({v:8s}): balanced acc {np.mean(accs):5.1f} +- {np.std(accs):.1f}")
    res["one_feature_squat_vs_jumpsquat"] = one
    with open(os.path.join(RES, "classification_check.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    # figure: confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    short = ["Squat", "JumpSq", "JJack", "Lunge"]
    for ax, v in zip(axes, ["Raw", "Provided", "Ours"]):
        cm = np.array(res[v]["cm"], float)
        cmn = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cmn[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > 55 else C_TEXT)
        ax.set_xticks(range(4)); ax.set_xticklabels(short, fontsize=7, rotation=30)
        ax.set_yticks(range(4)); ax.set_yticklabels(short if v == "Raw" else [], fontsize=7)
        ax.grid(False)
        ax.set_title(f"{v}  {res[v]['acc_mean']:.1f}%", fontsize=9.5)
    save(fig, "e3_confusion.png")


if __name__ == "__main__":
    main()
