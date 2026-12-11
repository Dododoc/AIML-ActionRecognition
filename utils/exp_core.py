"""
Evaluation protocol shared by every experiment (so that only the one changed setting differs):

  * 5-fold cross-validation split BY VIDEO, stratified by class (no video in train and validation).
    Clips cut from the same YouTube video always stay in the same fold.
  * 3 seeds (42, 43, 44). The seed changes both the fold assignment and the network initialisation.
  * Fixed number of epochs, no model selection on the validation fold.
  * Reported: window accuracy and macro-F1 (mean +- std over seeds), per-class F1,
    confusion matrix (summed over seeds), per-video accuracy, train accuracy and learning curves
    (for over/under-fitting diagnosis).
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, TensorDataset

from utils.exp_data import ALIGN, CLASSES, IDLE_SPEED, augment_clips, featurize, load_clips, make_windows
from utils.exp_models import build_model, n_params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results", "experiments")
torch.set_num_threads(8)


def video_folds(video, y, k, seed):
    """fold index per window; every video of a class is dealt to the folds in a shuffled order."""
    rng = np.random.default_rng(seed)
    fold_of = {}
    for c in range(len(CLASSES)):
        vids = sorted(set(video[y == c]))
        rng.shuffle(vids)
        for i, v in enumerate(vids):
            fold_of[v] = i % k
    return np.array([fold_of[v] for v in video])


def _loader(X, y, batch, seed, shuffle):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                      batch_size=batch, shuffle=shuffle, generator=g)


@torch.no_grad()
def predict_proba(model, X, batch=512):
    model.eval()
    out = [torch.softmax(model(torch.from_numpy(X[i:i + batch])), 1) for i in range(0, len(X), batch)]
    return torch.cat(out).numpy()


def train_one(cfg, Xtr, ytr, Xva, yva, seed, Xaug=None, yaug=None):
    """Train from scratch; returns model and per-epoch (train acc, val acc) for diagnosis only.
    Xaug/yaug: augmented copies of the training windows, used for fitting only (not for the curves)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_model(cfg["model"], Xtr.shape[1], Xtr.shape[2], len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    crit = nn.CrossEntropyLoss()
    Xfit, yfit = (Xtr, ytr) if Xaug is None else (np.concatenate([Xtr, Xaug]), np.concatenate([ytr, yaug]))
    dl = _loader(Xfit, yfit, cfg["batch"], seed, True)
    curve = []
    for _ in range(cfg["epochs"]):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
        tr = (predict_proba(model, Xtr).argmax(1) == ytr).mean()
        va = (predict_proba(model, Xva).argmax(1) == yva).mean() if Xva is not None and len(Xva) else np.nan
        curve.append((float(tr), float(va)))
    return model, curve


def _windows(clips, cfg):
    w = make_windows(clips, cfg["seq_len"], cfg["stride"])
    if cfg["min_speed"] > 0:                       # label rule: idle windows are not an exercise
        keep = w["speed"] >= cfg["min_speed"]
        w = {k: v[keep] for k, v in w.items()}
    w["F"] = featurize(ALIGN[cfg["align"]](w["X"]), cfg["feat"])
    return w


def prepare(cfg, split="train"):
    """Original windows (evaluated) and, if cfg['aug'] is set, augmented windows (training only)."""
    clips = load_clips(cfg["prep"], split)
    w = _windows(clips, cfg)
    wa = _windows(augment_clips(clips, cfg["aug"]), cfg) if cfg.get("aug") else None
    return clips, w, wa


def run_cv(exp_id, cfg, verbose=True):
    t0 = time.time()
    clips, w, wa = prepare(cfg)
    X, y, video = w["F"], w["y"], w["video"]
    n = len(CLASSES)
    per_seed, probs, curves, train_accs = [], [], [], []
    for seed in cfg["seeds"]:
        fold = video_folds(video, y, cfg["folds"], seed)
        P = np.zeros((len(y), n), np.float32)
        for k in range(cfg["folds"]):
            te = fold == k
            aug = {}
            if wa is not None:                     # augmented copies of the TRAINING videos only
                test_videos = set(video[te])
                ma = np.array([v not in test_videos for v in wa["video"]])
                aug = dict(Xaug=wa["F"][ma], yaug=wa["y"][ma])
            model, curve = train_one(cfg, X[~te], y[~te], X[te], y[te], seed, **aug)
            P[te] = predict_proba(model, X[te])
            curves.append(curve)
            train_accs.append(curve[-1][0])
        pred = P.argmax(1)
        per_seed.append(dict(seed=seed, acc=float((pred == y).mean()),
                             macro_f1=float(f1_score(y, pred, average="macro")),
                             f1=f1_score(y, pred, average=None, labels=range(n)).tolist()))
        probs.append(P)
        if verbose:
            print(f"  seed {seed}: acc {per_seed[-1]['acc']*100:5.1f}  macro-F1 {per_seed[-1]['macro_f1']:.3f}")

    preds = [p.argmax(1) for p in probs]
    cm = sum(confusion_matrix(y, p, labels=range(n)) for p in preds)
    prec, rec, f1, _ = precision_recall_fscore_support(np.tile(y, len(preds)), np.concatenate(preds),
                                                       labels=range(n), zero_division=0)
    vids = sorted(set(video))
    per_video = {v: dict(cls=CLASSES[int(y[video == v][0])], n=int((video == v).sum()),
                         acc=float(np.mean([(p[video == v] == y[video == v]).mean() for p in preds])))
                 for v in vids}
    curve = np.mean(np.array(curves), 0)
    accs = [s["acc"] for s in per_seed]
    f1s = [s["macro_f1"] for s in per_seed]
    # common yardstick for every experiment: windows in which the body actually moves
    act = w["speed"] >= IDLE_SPEED
    act_acc = [float((p[act] == y[act]).mean()) for p in preds]
    act_f1 = [float(f1_score(y[act], p[act], average="macro")) for p in preds]
    act_cm = sum(confusion_matrix(y[act], p[act], labels=range(n)) for p in preds)
    res = dict(
        id=exp_id, cfg=cfg,
        n_windows=int(len(y)), n_clips=len(clips), n_videos=len(vids),
        n_aug_windows=0 if wa is None else int(len(wa["y"])),
        windows_per_class={c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
        videos_per_class={c: len(set(video[y == i])) for i, c in enumerate(CLASSES)},
        input_shape=[int(X.shape[1]), int(X.shape[2])],
        n_params=n_params(build_model(cfg["model"], X.shape[1], X.shape[2], n)),
        acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs)),
        macro_f1_mean=float(np.mean(f1s)), macro_f1_std=float(np.std(f1s)),
        train_acc_mean=float(np.mean(train_accs)),
        active=dict(n_windows=int(act.sum()), acc_mean=float(np.mean(act_acc)), acc_std=float(np.std(act_acc)),
                    macro_f1_mean=float(np.mean(act_f1)), macro_f1_std=float(np.std(act_f1)),
                    cm=act_cm.tolist()),
        per_class={c: dict(precision=float(prec[i]), recall=float(rec[i]), f1=float(f1[i]))
                   for i, c in enumerate(CLASSES)},
        cm=cm.tolist(), per_seed=per_seed, per_video=per_video,
        curve_train=curve[:, 0].tolist(), curve_val=curve[:, 1].tolist(),
        seconds=round(time.time() - t0, 1),
    )
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, f"{exp_id}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False)
    np.savez_compressed(os.path.join(OUT_DIR, f"{exp_id}_pred.npz"), probs=np.stack(probs), y=y,
                        video=video, clip=w["clip"], start=w["start"], speed=w["speed"])
    return res
