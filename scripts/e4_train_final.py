"""
Train a model on ALL training videos with the settings of one experiment and save it.
(Cross-validation chose the settings; this is the model that is then used on the test videos and in the demo.)

    python scripts/e4_train_final.py E7          # -> checkpoints/E7.pth
    python scripts/e4_train_final.py B0          # baseline, for the test-set comparison

Same training as in cross-validation: fixed epochs, seed 42, training-only augmentation if configured.
"""
import os
import sys

import torch

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from experiments import EXPERIMENTS, config  # noqa: E402
from utils.exp_core import prepare, train_one  # noqa: E402
from utils.exp_data import CLASSES  # noqa: E402

CKPT_DIR = os.path.join(ROOT, "checkpoints")
SEED = 42


def main(exp_id):
    cfg = config(exp_id)
    print(f"=== train {exp_id} on all training videos: {EXPERIMENTS[exp_id]['change']}")
    clips, w, wa = prepare(cfg, "train")
    aug = {} if wa is None else dict(Xaug=wa["F"], yaug=wa["y"])
    model, curve = train_one(cfg, w["F"], w["y"], None, None, SEED, **aug)
    os.makedirs(CKPT_DIR, exist_ok=True)
    path = os.path.join(CKPT_DIR, f"{exp_id}.pth")
    torch.save(dict(state_dict=model.state_dict(), cfg=cfg, classes=CLASSES, exp_id=exp_id,
                    input_shape=list(w["F"].shape[1:]), n_train_windows=int(len(w["y"])),
                    n_aug_windows=0 if wa is None else int(len(wa["y"])), seed=SEED), path)
    n_aug = 0 if wa is None else len(wa["y"])
    print(f"train acc {curve[-1][0]*100:.1f}%  ({len(w['y'])} windows + {n_aug} augmented) -> {path}")


if __name__ == "__main__":
    for e in sys.argv[1:]:
        main(e)
