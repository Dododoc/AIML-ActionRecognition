"""
Data for the final-project experiments:  keypoint files -> clips -> 30-frame windows -> model input.

Two ways to turn a keypoint file into clips ("prep"):
  raw  : exactly what the provided p2_create_dataset.py does. The whole video, detected frames only,
         at the video's own frame rate, hip-centred MediaPipe world coordinates. (course baseline)
  ours : Assignment 3 post-processing (utils/motion_pp.process_clip): curated full-body segments,
         left/right fix, spike removal, low-pass, bone normalisation, contact-aware root, 30 fps.
         The root restores how high the whole body is above the floor (e.g. the flight of a jump).
  ours_local : control for 'ours' - identical cleaning, then hip-centred again (root removed).

Clips are cached in data/cache/ (not uploaded; rebuilt automatically).
"""
import os
import glob
import pickle
import numpy as np

from utils import motion_pp as pp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["Squat", "JumpSquat", "JumpingJack", "Lunge"]
SOURCES = {"train": os.path.join(ROOT, "data", "raw_keypoints"),
           "test": os.path.join(ROOT, "data", "test_keypoints")}
CACHE_DIR = os.path.join(ROOT, "data", "cache")
CACHE_VERSION = 1


def _clips_from_file(path, prep):
    cls = os.path.basename(os.path.dirname(path))
    video = os.path.basename(path)[:-4]
    if cls not in CLASSES:          # a file outside the class folders (e.g. a video uploaded to the demo app)
        cls = None
    base = dict(cls=cls, y=CLASSES.index(cls) if cls else -1, video=video)
    if prep == "raw":
        seq, _ = pp.provided_raw_sequence(path)
        z = np.load(path, allow_pickle=True)
        return [dict(base, clip=video, fps=float(z["fps"]), seq=seq.astype(np.float32))]
    if prep in ("ours", "ours_local"):
        rec = pp.load_npz(path)
        out = []
        for k, (s, e) in enumerate(pp.curate_segments(rec)):
            seq = pp.process_clip(rec, s, e)[0]
            if prep == "ours_local":     # control: same cleaning, but hip-centred again (no root motion)
                seq = seq - seq[:, [23, 24]].mean(1, keepdims=True)
            out.append(dict(base, clip=f"{video}_c{k}", fps=30.0, seq=seq.astype(np.float32)))
        return out
    raise ValueError(f"unknown prep: {prep}")


def load_clips(prep, split="train", rebuild=False):
    """List of dicts: cls, y, video, clip, fps, seq (T, 33, 3)."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(SOURCES[split], "*", "*.npz")))
    if not files:
        raise RuntimeError(f"no keypoint files in {SOURCES[split]}")
    stamp = [(os.path.relpath(f, ROOT), os.path.getmtime(f)) for f in files]
    cache = os.path.join(CACHE_DIR, f"{split}_{prep}.pkl")
    if not rebuild and os.path.exists(cache):
        with open(cache, "rb") as fh:
            c = pickle.load(fh)
        if c.get("version") == CACHE_VERSION and c.get("stamp") == stamp:
            return c["clips"]
    clips = []
    for f in files:
        clips += _clips_from_file(f, prep)
    with open(cache, "wb") as fh:
        pickle.dump(dict(version=CACHE_VERSION, stamp=stamp, clips=clips), fh)
    return clips


# ----------------------------------------------------------------------------
# augmentation (training folds only): new clips that keep the label
# ----------------------------------------------------------------------------
# MediaPipe left/right landmark pairs (eyes, ears, mouth, shoulders, elbows, wrists, hands, hips, knees, feet)
LR_SWAP = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20),
           (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
PERM = np.arange(33)
for _a, _b in LR_SWAP:
    PERM[_a], PERM[_b] = _b, _a


def mirror(seq):
    """Left-right mirror image: x -> -x and swap left/right joint labels (a left-leg lunge becomes right-leg)."""
    out = seq[:, PERM].copy()
    out[..., 0] *= -1
    return out


def time_stretch(seq, factor):
    """Play the clip `factor` times faster (factor 1.25 = 25% faster) by linear interpolation in time."""
    n = len(seq)
    m = max(2, int(round(n / factor)))
    t = np.linspace(0, n - 1, m)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, n - 1)
    a = (t - i0)[:, None, None]
    return ((1 - a) * seq[i0] + a * seq[i1]).astype(np.float32)


AUGMENT = {"mirror": mirror,
           "fast": lambda s: time_stretch(s, 1.25),
           "slow": lambda s: time_stretch(s, 0.8)}


def augment_clips(clips, kinds):
    """One extra copy of every clip per augmentation kind (same label, same video id)."""
    return [dict(c, clip=f"{c['clip']}|{k}", seq=AUGMENT[k](c["seq"])) for k in kinds for c in clips]


IDLE_SPEED = 0.1   # m/s; below this mean body-joint speed a window is "standing still / holding a pose"


def body_speed(W, fps):
    """Mean speed (m/s) of the body joints (shoulders..feet) relative to the hip centre, per window."""
    mid = W[:, :, [23, 24]].mean(2, keepdims=True)
    rel = W[:, :, 11:33] - mid
    return np.linalg.norm(np.diff(rel, axis=1), axis=-1).mean((1, 2)) * fps


def make_windows(clips, seq_len=30, stride=15):
    """Same windowing as the provided p2 (30 frames, stride 15). Returns a dict of arrays."""
    X, y, video, clip, start, fps = [], [], [], [], [], []
    for c in clips:
        m = c["seq"]
        for s in range(0, len(m) - seq_len + 1, stride):
            X.append(m[s:s + seq_len])
            y.append(c["y"]); video.append(c["video"]); clip.append(c["clip"]); start.append(s)
            fps.append(c["fps"])
    X = np.asarray(X, np.float32).reshape(-1, seq_len, 33, 3)     # keeps its shape when there is no window
    fps = np.asarray(fps, np.float32)
    return dict(X=X, y=np.asarray(y, np.int64), video=np.asarray(video), clip=np.asarray(clip),
                start=np.asarray(start), fps=fps, speed=body_speed(X, fps))


# ----------------------------------------------------------------------------
# alignment of each window before the features: (N, seq, 33, 3) -> same shape
# ----------------------------------------------------------------------------
L_HIP, R_HIP = 23, 24


def facing_angle(W):
    """Per window: angle of the hip axis (left hip - right hip) in the horizontal x-z plane, radians.
    0 = hip axis along +x (person facing the camera)."""
    h = (W[:, :, L_HIP] - W[:, :, R_HIP]).mean(1)
    return np.arctan2(h[:, 2], h[:, 0])


def align_facing(W):
    """Rotate every window about the vertical (y) axis so that its mean hip axis points along +x.
    Removes where the camera stands around the person; keeps the motion itself."""
    th = facing_angle(W)
    c, s = np.cos(th)[:, None, None], np.sin(th)[:, None, None]
    # where the person stands in the room is arbitrary: remove the window's mean horizontal pelvis position
    # (no effect on 'raw', which is already hip-centred; height y is kept)
    pel = W[:, :, [L_HIP, R_HIP]].mean(2).mean(1)                       # (N, 3)
    W = W - np.stack([pel[:, 0], np.zeros(len(W)), pel[:, 2]], -1)[:, None, None, :]
    x, y, z = W[..., 0], W[..., 1], W[..., 2]
    return np.stack([x * c + z * s, y, -x * s + z * c], -1)


ALIGN = {"none": lambda W: W, "facing": align_facing}


# ----------------------------------------------------------------------------
# input features: (N, seq, 33, 3) -> (N, seq, F)
# ----------------------------------------------------------------------------
def feat_xyz(W):
    """Provided input: 33 joints x (x, y, z) = 99 numbers per frame."""
    return W.reshape(len(W), W.shape[1], 99)


def feat_xyz_vel(W, fps=30.0):
    """Positions + velocities: 99 positions and 99 velocities (m/s, frame difference x fps; first frame
    repeats the second) = 198 numbers per frame. Velocity per frame is ~1 cm against a 2 m coordinate range,
    so it is given to the model explicitly instead of being left buried in the positions."""
    v = np.diff(W, axis=1) * fps
    v = np.concatenate([v[:, :1], v], 1)
    return np.concatenate([feat_xyz(W), feat_xyz(v)], -1)


FEATURES = {"xyz": feat_xyz, "xyz_vel": feat_xyz_vel}


def featurize(W, name):
    return FEATURES[name](W).astype(np.float32)
