"""
Motion post-processing library for BlazePose 3D keypoints (33 joints).

Pipeline (ours), applied per clip:
  0. curate_segments      : split a video into clean clips (scene cuts, missing / partial-body frames)
  1. fill_gaps            : linear interpolation of short detection gaps (time axis stays uniform)
  1b fix_lr_swaps         : undo left/right leg identity swaps (side views)
  2. hampel_filter        : remove spikes (<= 3 frames; median jump > 10 cm or long-bone change > 30 %)
  3. lowpass              : zero-phase Butterworth low-pass, cut-off per clip by Winter's residual analysis
  4. normalize_bones      : constant bone lengths (median per bone), rebuilt along the kinematic tree
  5. contact_aware_root   : per-frame foot contact (provided idea) + foot clearance measured in the 2D image
                            -> feet stay on the floor in contact AND jumps are kept
  6. resample             : common frame rate (30 fps) for every clip

The provided method (create_height_corrected_target) is kept unchanged for comparison.
Coordinates: x right, y up (already flipped in p1), z depth. Units: metres.
"""
import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.ndimage import gaussian_filter1d, uniform_filter1d, median_filter

N_J = 33
L_HIP, R_HIP = 23, 24
L_SH, R_SH = 11, 12
FOOT_JOINTS = [27, 28, 29, 30, 31, 32]        # ankles, heels, foot indices
BODY_JOINTS = list(range(11, 33))             # without face
LOWER_VIS_JOINTS = [27, 28, 29, 30, 31, 32]

# kinematic tree (parent -> child); root = hip centre (virtual)
BONES = [
    (L_HIP, 25), (25, 27), (27, 29), (29, 31), (27, 31),        # left leg + foot
    (R_HIP, 26), (26, 28), (28, 30), (30, 32), (28, 32),        # right leg + foot
    (L_HIP, L_SH), (R_HIP, R_SH),                               # torso sides
    (L_SH, 13), (13, 15), (15, 17), (15, 19), (15, 21),         # left arm + hand
    (R_SH, 14), (14, 16), (16, 18), (16, 20), (16, 22),         # right arm + hand
]
LONG_BONES = [(23, 25), (25, 27), (24, 26), (26, 28), (11, 13), (13, 15), (12, 14), (14, 16),
              (23, 11), (24, 12)]
# bones used for the length-consistency metric (anatomical, rigid)
METRIC_BONES = {
    "L upper arm": (11, 13), "R upper arm": (12, 14),
    "L forearm": (13, 15), "R forearm": (14, 16),
    "L thigh": (23, 25), "R thigh": (24, 26),
    "L shin": (25, 27), "R shin": (26, 28),
    "L foot": (29, 31), "R foot": (30, 32),
    "shoulder width": (11, 12), "hip width": (23, 24),
}


# ----------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------
def load_npz(path):
    """Return dict with world (F,33,3) NaN-padded, vis (F,33), image (F,33,4), fps, W, H."""
    z = np.load(path, allow_pickle=True)
    data = z["data"].astype(np.float64)
    image = z["image"].astype(np.float64)
    F = int(z["n_frames"])
    world = np.full((F, N_J, 3), np.nan)
    vis = np.zeros((F, N_J))
    if len(data):
        f = data[:, 0].astype(int)
        j = data[:, 1].astype(int)
        world[f, j] = data[:, 2:5]
        vis[f, j] = data[:, 5]
    return dict(world=world, vis=vis, image=image, fps=float(z["fps"]),
                W=int(z["width"]), H=int(z["height"]), F=F)


def provided_raw_sequence(path):
    """Exactly what the provided load_raw_keypoints returns: detected frames only (T,33,3)."""
    z = np.load(path, allow_pickle=True)
    data = z["data"].astype(np.float64)
    frames = np.unique(data[:, 0].astype(int))
    seq = data[:, 2:5].reshape(len(frames), N_J, 3)
    return seq, frames


# ----------------------------------------------------------------------------
# provided method (unchanged logic from p1_2_post_processing.py)
# ----------------------------------------------------------------------------
def create_height_corrected_target(raw_seq):
    seq = raw_seq.copy()
    LEFT_FOOT, RIGHT_FOOT = 31, 32
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


# ----------------------------------------------------------------------------
# 0. clip curation
# ----------------------------------------------------------------------------
def _image_px(image, W, H):
    px = image[..., :2].copy()
    px[..., 0] *= W
    px[..., 1] *= H
    return px


def frame_validity(rec, vis_thr=0.5, margin=0.02):
    img = rec["image"]
    detected = ~np.isnan(img[:, 0, 0])
    with np.errstate(invalid="ignore"):
        # lower body in frame: for ankle / heel / toe at least ONE side visible
        # (in side views the far leg is self-occluded but still in the picture)
        v = img[:, LOWER_VIS_JOINTS, 3].reshape(len(img), 3, 2)
        lower_vis = np.all(np.nanmax(v, axis=2) > vis_thr, axis=1)
        xy = img[:, BODY_JOINTS, :2]
        inside = np.all((xy > -margin) & (xy < 1 + margin), axis=(1, 2))
    return detected, detected & lower_vis & inside


def detect_cuts(rec, jump_thr=0.35, scale_thr=1.33):
    """Scene cut between t-1 and t if the 2D body teleports or changes size abruptly."""
    px = _image_px(rec["image"], rec["W"], rec["H"])
    hip = px[:, [L_HIP, R_HIP]].mean(1)
    sh = px[:, [L_SH, R_SH]].mean(1)
    torso = np.linalg.norm(sh - hip, axis=1)
    cut = np.zeros(rec["F"], bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.linalg.norm(hip[1:] - hip[:-1], axis=1) / torso[:-1]
        r = torso[1:] / torso[:-1]
        cut[1:] = (d > jump_thr) | (r > scale_thr) | (r < 1 / scale_thr)
    return np.nan_to_num(cut, nan=False).astype(bool)


def curate_segments(rec, min_sec=2.0, max_gap=6):
    """Return list of (start, end) frame ranges (end exclusive) of clean clips."""
    detected, valid = frame_validity(rec)
    cut = detect_cuts(rec)
    segs, start, last_valid, gap = [], None, None, 0
    for t in range(rec["F"]):
        if start is not None and cut[t]:
            segs.append((start, last_valid + 1)); start = None
        if valid[t]:
            if start is None:
                start = t
            last_valid, gap = t, 0
        elif start is not None:
            gap += 1
            if gap > max_gap:
                segs.append((start, last_valid + 1)); start = None
    if start is not None:
        segs.append((start, last_valid + 1))
    min_len = int(round(min_sec * rec["fps"]))
    return [(s, e) for s, e in segs if e - s >= min_len]


# ----------------------------------------------------------------------------
# 1. gaps / 2. outliers
# ----------------------------------------------------------------------------
def fill_gaps(x):
    """Linear interpolation over NaN frames along axis 0 for any (T, ...) array."""
    x = x.copy()
    flat = x.reshape(len(x), -1)
    t = np.arange(len(x))
    for k in range(flat.shape[1]):
        v = flat[:, k]
        m = np.isnan(v)
        if m.all():
            continue
        if m.any():
            v[m] = np.interp(t[m], t[~m], v[~m])
    return flat.reshape(x.shape)


LR_PAIRS = [(23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]          # hips, knees, ankles, heels, toes


def fix_lr_swaps(world, image_px=None, swap_penalty=0.05):
    """Left/right leg identity swaps (BlazePose flickers between legs in side views).
    Global labelling with Viterbi over 2 states per frame (0 = keep raw labels, 1 = swap legs):
        cost = sum_t  || legs2D(t, s_t) - legs2D(t-1, s_{t-1}) || / torso_px      (identity continuity)
             + swap_penalty * (#swapped frames)                 (ambiguous frames keep the raw labels)
    The cost uses the 2D IMAGE landmarks (a planted foot stays on the same pixel); the 3D world landmarks
    have noisy depth when the legs overlap side-on. History: (1) greedy frame-by-frame -> one ambiguous
    frame flipped the next 0.9 s; (2) Viterbi on 3D world -> wrong on overlapping legs (checked against
    the video); (3) Viterbi on 2D (this). Real leg crossings are continuous -> never swapped.
    Returns corrected world, corrected image_px, boolean mask of swapped frames."""
    L = [a for a, b in LR_PAIRS]; R = [b for a, b in LR_PAIRS]
    if image_px is not None:
        torso = np.linalg.norm(image_px[:, [L_SH, R_SH], :2].mean(1) - image_px[:, [L_HIP, R_HIP], :2].mean(1), axis=1)
        ref = image_px[..., :2] / np.median(torso)
    else:
        ref = world
    legs = [ref[:, L + R], ref[:, R + L]]                        # state 0 / state 1 (L and R exchanged)
    T = len(world)
    D = np.zeros((T, 2))
    back = np.zeros((T, 2), int)
    D[0] = [0.0, swap_penalty]
    for t in range(1, T):
        for st in (0, 1):
            c = [D[t - 1, sp] + np.linalg.norm(legs[st][t] - legs[sp][t - 1], axis=1).sum() for sp in (0, 1)]
            back[t, st] = int(np.argmin(c))
            D[t, st] = min(c) + swap_penalty * st
    state = np.zeros(T, int)
    state[-1] = int(np.argmin(D[-1]))
    for t in range(T - 1, 0, -1):
        state[t - 1] = back[t, state[t]]
    swapped = state == 1
    w = world.copy()
    w[np.ix_(swapped, L + R)] = world[np.ix_(swapped, R + L)]
    im = None
    if image_px is not None:
        im = image_px.copy()
        im[np.ix_(swapped, L + R)] = image_px[np.ix_(swapped, R + L)]
    return w, im, swapped


def count_lr_flips(world, ratio=0.6, min_jump=0.05):
    """frames whose leg labels look swapped w.r.t. the previous frame (diagnostic, no correction)."""
    L = [a for a, b in LR_PAIRS]; R = [b for a, b in LR_PAIRS]
    keep = np.linalg.norm(world[1:, L] - world[:-1, L], axis=2).sum(1) + np.linalg.norm(world[1:, R] - world[:-1, R], axis=2).sum(1)
    swap = np.linalg.norm(world[1:, R] - world[:-1, L], axis=2).sum(1) + np.linalg.norm(world[1:, L] - world[:-1, R], axis=2).sum(1)
    return int(np.sum((swap < ratio * keep) & (keep / len(L) / 2 > min_jump / 2)))


def hampel_filter(x, window=5, jump_thr=0.10, bone_tol=0.30, max_run=3):
    """Spike removal for (T,33,3). A joint sample is an outlier if
         (a) it lies > jump_thr (m) from its 5-frame moving median  (|a| > ~2*jump_thr*fps^2, e.g. > 115 m/s^2
             at 24 fps - physically implausible for these exercises), or
         (b) it changes an adjacent bone's length by more than bone_tol (30 %) w.r.t. the clip median
             (anatomically impossible).
    and (c) the flagged run is at most max_run (3) frames long - a spike is short by definition.
    History: a plain per-coordinate Hampel filter (7 frames, 3 MAD) flagged 33 % of frames, because real
    fast motion deviates from a moving median too; without (c) a 16-frame arm swing (checked against the
    video) was erased. Longer runs are real motion; their length errors are fixed by normalize_bones.
    Returns (filtered, outlier_mask (T,33))."""
    med = median_filter(x, size=(window, 1, 1), mode="nearest")
    out = np.linalg.norm(x - med, axis=-1) > jump_thr
    for a, b in LONG_BONES:                                    # short hand/foot bones are too noisy
        L = np.linalg.norm(x[:, a] - x[:, b], axis=1)
        bad = np.abs(L / np.median(L) - 1) > bone_tol
        out[bad, b] = True                                     # blame the distal joint
    for j in range(out.shape[1]):                              # (c) keep only short runs
        m = np.concatenate([[0], out[:, j].astype(int), [0]])
        d = np.diff(m)
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            if b - a > max_run:
                out[a:b, j] = False
    y = x.copy()
    y[out] = np.nan
    return fill_gaps(y), out


# ----------------------------------------------------------------------------
# 3. root trajectory recovery
# ----------------------------------------------------------------------------
def estimate_scale(world, image_px, joints=BODY_JOINTS):
    """Per-frame weak-perspective scale s [m/px]: world_xy ~= s * image_xy (both centred).
    Image y points down, world y up -> flip image y."""
    w = world[:, joints, :2]
    p = image_px[:, joints, :2].copy()
    p[..., 1] *= -1
    w = w - w.mean(1, keepdims=True)
    p = p - p.mean(1, keepdims=True)
    num = np.sum(w * p, axis=(1, 2))
    den = np.sum(p * p, axis=(1, 2))
    return num / np.maximum(den, 1e-9)


def recover_root(world, image_px, fps, scale_smooth_sec=1.0):
    """Root (hip-centre) displacement in metres, relative to the first frame.
    x/y from the 2D pelvis motion times a smoothed metres-per-pixel scale.
    z (depth) is not observable from a single camera -> 0."""
    s = estimate_scale(world, image_px)
    k = max(3, int(round(scale_smooth_sec * fps)) | 1)
    s = median_filter(s, size=k, mode="nearest")
    s = uniform_filter1d(s, size=k, mode="nearest")
    hip = image_px[:, [L_HIP, R_HIP], :2].mean(1)
    d = hip - hip[0]
    root = np.zeros((len(world), 3))
    root[:, 0] = d[:, 0] * s
    root[:, 1] = -d[:, 1] * s
    return root, s


def foot_clearance_2d(image_px, scale, fps, win_sec=1.0, q=95):
    """Height (m) of the body's lowest foot above the floor, measured in the IMAGE.
    For each foot: lowest image point (max y over ankle/heel/toe); its local floor line = rolling 95th
    percentile over +-win_sec (a jump lasts < 0.6 s, so the window always contains contact frames);
    clearance_i = (floor_i - y_i) * scale. Body clearance = min over both feet (flight only if BOTH feet
    are off the floor -> a stepping lunge foot does not count)."""
    from scipy.ndimage import percentile_filter
    k = max(3, int(round(2 * win_sec * fps)) | 1)
    cs = []
    for joints in ([27, 29, 31], [28, 30, 32]):
        y = image_px[:, joints, 1].max(1)
        floor = percentile_filter(y, q, size=k, mode="nearest")
        cs.append(np.maximum(floor - y, 0) * scale)
    return np.minimum(cs[0], cs[1])


def contact_aware_root(local, image_px, fps, cutoff):
    """Root (m) that puts the lowest foot exactly at the 2D-measured clearance:
         y_root(t) = -lowest_foot_local(t) + clearance_2d(t)          (feet on the floor whenever in contact)
         x_root(t) = 2D pelvis displacement * scale                  (side-ways travel)
         z_root    = 0                                               (depth not observable)"""
    _, s = recover_root(local, image_px, fps)
    clr_raw = foot_clearance_2d(image_px, s, fps)
    hip = image_px[:, [L_HIP, R_HIP], 0].mean(1)
    root = np.zeros((len(local), 3))
    root[:, 0] = (hip - hip[0]) * s
    root[:, 0] = lowpass(root[:, 0], fps, cutoff)
    clr = np.maximum(lowpass(clr_raw, fps, cutoff), 0)
    root[:, 1] = -lowest_foot(local) + clr
    return root, s, clr, clr_raw


# ----------------------------------------------------------------------------
# 4. smoothing filters
# ----------------------------------------------------------------------------
def lowpass(x, fps, cutoff=6.0, order=4):
    if cutoff >= 0.95 * fps / 2:
        return x.copy()
    b, a = butter(order, cutoff / (fps / 2), btype="low")
    return filtfilt(b, a, x, axis=0, padtype="odd", padlen=min(3 * max(len(a), len(b)), len(x) - 1))


def winter_cutoff(x, fps, fcs=None):
    """Winter's residual analysis: R(fc)=RMS(x-LPF(x,fc)); a line fitted to the high-fc (noise-only) part
    of R extrapolates to the noise RMS at fc=0; the optimal cut-off is where R drops to that level."""
    if fcs is None:
        fcs = np.arange(1.0, 11.01, 0.25)
    flat = x.reshape(len(x), -1)
    hi = min(10.0, 0.8 * fps / 2)
    fcs = fcs[fcs <= hi]
    R = np.array([np.sqrt(np.mean((flat - lowpass(flat, fps, fc)) ** 2)) for fc in fcs])
    m = fcs >= hi - 3
    _, icpt = np.polyfit(fcs[m], R[m], 1)
    return float(fcs[np.argmax(R <= icpt)])


def moving_average(x, fps, win_sec):
    k = max(1, int(round(win_sec * fps)))
    return uniform_filter1d(x, size=k, axis=0, mode="nearest")


def gaussian(x, fps, sigma_sec):
    return gaussian_filter1d(x, sigma=sigma_sec * fps, axis=0, mode="nearest")


def savgol(x, fps, win_sec, poly=3):
    k = max(poly + 2, int(round(win_sec * fps)) | 1)
    return savgol_filter(x, k, poly, axis=0, mode="interp")


def one_euro(x, fps, min_cutoff=1.0, beta=0.5, d_cutoff=1.0):
    """Causal One-Euro filter (Casiez et al. 2012), vectorised over joints."""
    def alpha(c):
        tau = 1.0 / (2 * np.pi * c)
        return 1.0 / (1.0 + tau * fps)
    y = np.empty_like(x)
    y[0] = x[0]
    dx_prev = np.zeros_like(x[0])
    for t in range(1, len(x)):
        dx = (x[t] - y[t - 1]) * fps
        a_d = alpha(d_cutoff)
        dx_hat = a_d * dx + (1 - a_d) * dx_prev
        c = min_cutoff + beta * np.abs(dx_hat)
        a = alpha(c)
        y[t] = a * x[t] + (1 - a) * y[t - 1]
        dx_prev = dx_hat
    return y


# ----------------------------------------------------------------------------
# 5. bone length normalisation
# ----------------------------------------------------------------------------
def normalize_bones(seq):
    """Keep every bone's direction, set its length to the clip median. Joints are rebuilt from the
    hip centre outwards; joints not in the tree (face) move rigidly with the shoulder centre."""
    out = seq.copy()
    hipc = seq[:, [L_HIP, R_HIP]].mean(1)
    # hips: keep direction from hip centre, fix half-width
    for j in (L_HIP, R_HIP):
        v = seq[:, j] - hipc
        L = np.median(np.linalg.norm(v, axis=1))
        out[:, j] = hipc + v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) * L
    done = {L_HIP, R_HIP}
    for p, c in BONES:
        if c in done:
            continue
        v = seq[:, c] - seq[:, p]
        n = np.linalg.norm(v, axis=1, keepdims=True)
        L = np.median(n)
        out[:, c] = out[:, p] + v / np.maximum(n, 1e-9) * L
        done.add(c)
    shc_old = seq[:, [L_SH, R_SH]].mean(1)
    shc_new = out[:, [L_SH, R_SH]].mean(1)
    for j in range(11):                       # face joints
        out[:, j] = seq[:, j] - shc_old + shc_new
    return out


# ----------------------------------------------------------------------------
# 6. ground / 7. resample
# ----------------------------------------------------------------------------
def lowest_foot(seq):
    return seq[:, FOOT_JOINTS, 1].min(1)


def align_ground(seq, contact_quantile=0.3):
    """One ground height per clip = median lowest-foot height over the 30% lowest frames
    (frames in contact). No per-joint clamping."""
    lf = lowest_foot(seq)
    thr = np.quantile(lf, contact_quantile)
    g = np.median(lf[lf <= thr])
    out = seq.copy()
    out[..., 1] -= g
    return out, g


def resample(seq, fps_in, fps_out=30.0):
    T = len(seq)
    t_in = np.arange(T) / fps_in
    t_out = np.arange(0, t_in[-1] + 1e-9, 1.0 / fps_out)
    flat = seq.reshape(T, -1)
    res = np.stack([np.interp(t_out, t_in, flat[:, k]) for k in range(flat.shape[1])], 1)
    return res.reshape((len(t_out),) + seq.shape[1:])


# ----------------------------------------------------------------------------
# full pipeline on one clip
# ----------------------------------------------------------------------------
DEFAULT_CFG = dict(lrfix=True, hampel=True, smooth="butter", cutoff="auto", bones=True,
                   root="contact", fps_out=30.0)
# root options:
#   "contact" : (final) per-frame foot contact + 2D-measured foot clearance  -> jumps kept, feet planted
#   "hip2d"   : (1st attempt) 2D pelvis displacement * scale + one clip-level ground plane
#   "frame"   : provided per-frame ground (lowest foot = 0 in every frame) -> no jumps
#   "none"    : hip-centred local pose + one clip-level ground plane


def _smooth(seq, fps, cfg):
    sm = cfg["smooth"]
    fc = None
    if sm == "butter":
        fc = winter_cutoff(seq[:, BODY_JOINTS], fps) if cfg["cutoff"] == "auto" else cfg["cutoff"]
        seq = lowpass(seq, fps, fc)
    elif sm == "savgol":
        seq = savgol(seq, fps, cfg.get("win", 0.33))
    elif sm == "gauss":
        seq = gaussian(seq, fps, cfg.get("sigma", 0.05))
    elif sm == "ma":
        seq = moving_average(seq, fps, cfg.get("win", 0.2))
    elif sm == "oneeuro":
        seq = one_euro(seq, fps, cfg.get("min_cutoff", 1.0), cfg.get("beta", 0.5))
    return seq, fc


def process_clip(rec, s, e, cfg=None):
    """Local pose cleaning first (despike -> low-pass -> bones), then placement in the world (root)."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    fps = rec["fps"]
    local = fill_gaps(rec["world"][s:e])                                   # [1] gaps
    image_px = fill_gaps(_image_px(rec["image"][s:e], rec["W"], rec["H"]))
    stages = {"raw": local.copy()}
    n_swap = 0
    if cfg["lrfix"]:                                                       # [1b] left/right swaps
        local, image_px, sw = fix_lr_swaps(local, image_px)
        n_swap = int(sw.sum())
    stages["lrfixed"] = local.copy()
    n_out = 0
    if cfg["hampel"]:                                                      # [2] spikes
        local, out = hampel_filter(local)
        n_out = int(out.any(-1).sum())
    stages["despiked"] = local.copy()
    local, fc = _smooth(local, fps, cfg)                                   # [3] jitter
    stages["smoothed"] = local.copy()
    if cfg["bones"]:                                                       # [4] bone lengths
        local = normalize_bones(local)
    stages["bones"] = local.copy()
    clr, clr_raw, scale = None, None, None
    mode = cfg["root"]                                                     # [5] root + ground
    if mode == "contact":
        root, scale, clr, clr_raw = contact_aware_root(local, image_px, fps, fc or 6.0)
        seq = local + root[:, None, :]
    elif mode == "hip2d":
        root, scale = recover_root(local, image_px, fps)
        root = lowpass(root, fps, fc or 6.0)
        seq, _ = align_ground(local + root[:, None, :])
    elif mode == "frame":
        seq = create_height_corrected_target(local)
        root = seq[:, [L_HIP, R_HIP]].mean(1) - local[:, [L_HIP, R_HIP]].mean(1)
    else:
        seq, _ = align_ground(local)
        root = np.zeros((len(local), 3))
    stages["final_native_fps"] = seq.copy()
    if cfg["fps_out"]:                                                     # [6] common frame rate
        seq = resample(seq, fps, cfg["fps_out"])
    info = dict(n_swap_frames=n_swap, n_outlier_frames=n_out, root=root, scale=scale, cutoff=fc, clearance=clr,
                clearance_raw=clr_raw)
    return seq, stages, info


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def accel(seq, fps):
    """Mean joint acceleration magnitude (m/s^2) over body joints."""
    a = (seq[2:] - 2 * seq[1:-1] + seq[:-2]) * fps ** 2
    return float(np.mean(np.linalg.norm(a[:, BODY_JOINTS], axis=-1)))


def jerk(seq, fps):
    j = np.diff(seq, n=3, axis=0) * fps ** 3
    return float(np.mean(np.linalg.norm(j[:, BODY_JOINTS], axis=-1)))


def bone_cv(seq):
    """Mean coefficient of variation (%) of bone lengths over time."""
    cvs = {}
    for name, (a, b) in METRIC_BONES.items():
        L = np.linalg.norm(seq[:, a] - seq[:, b], axis=1)
        cvs[name] = float(np.std(L) / np.mean(L) * 100)
    return float(np.mean(list(cvs.values()))), cvs


def foot_stats(seq):
    lf = lowest_foot(seq)
    return dict(penetration=float(np.mean(lf < -0.02) * 100),    # % frames foot > 2 cm below ground
                lowest_foot_mean=float(np.mean(lf)),
                lowest_foot_p95=float(np.percentile(lf, 95)))


def pelvis_height(seq):
    return seq[:, [L_HIP, R_HIP], 1].mean(1)
