"""
a2_smoothing_experiment.py
Which smoothing filter / strength? Sweep 5 filter families on every curated clip and measure
  jitter      : mean joint acceleration after / before filtering (%)          -> lower is smoother
  retention   : robust motion range (P95-P5) after / before, mean over joints (%) -> 100 = no motion lost
  lag         : cross-correlation lag vs. input (ms)                          -> causal filters lag
Also: power spectrum of the raw trajectories (where is the motion energy?).
Writes results/smoothing_sweep.json and figures.
"""
import os, sys, json
import numpy as np
from glob import glob
from scipy.signal import welch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from utils import motion_pp as pp
from utils.plot_style import *  # noqa

RAW = os.path.join(ROOT, "data", "raw_keypoints")
RES = os.path.join(ROOT, "results")
J = pp.BODY_JOINTS

FAMILIES = {
    "Butterworth (zero-phase)": ("butter", [1.5, 2, 3, 4, 5, 6, 8, 10], lambda x, f, p: pp.lowpass(x, f, p),
                                 lambda p: f"{p:g} Hz"),
    "Savitzky-Golay": ("savgol", [0.15, 0.25, 0.35, 0.5, 0.7, 1.0], lambda x, f, p: pp.savgol(x, f, p),
                       lambda p: f"{p:g} s"),
    "Gaussian": ("gauss", [0.02, 0.035, 0.05, 0.075, 0.1, 0.15], lambda x, f, p: pp.gaussian(x, f, p),
                 lambda p: f"σ {p:g} s"),
    "Moving average": ("ma", [0.08, 0.12, 0.17, 0.25, 0.33, 0.5], lambda x, f, p: pp.moving_average(x, f, p),
                       lambda p: f"{p:g} s"),
    "One-Euro (causal)": ("oneeuro", [8, 4, 2, 1, 0.5, 0.25], lambda x, f, p: pp.one_euro(x, f, p, beta=0.3),
                          lambda p: f"fc {p:g}"),
}


def robust_range(x):
    return np.percentile(x, 95, axis=0) - np.percentile(x, 5, axis=0)


def lag_ms(a, b, fps, max_lag=10):
    """lag (ms) of b relative to a from cross-correlation of velocities (mean over joints)."""
    va = np.diff(a[:, J], axis=0).reshape(len(a) - 1, -1)
    vb = np.diff(b[:, J], axis=0).reshape(len(b) - 1, -1)
    best, bl = -np.inf, 0
    for L in range(-max_lag, max_lag + 1):
        if L >= 0:
            c = np.sum(va[: len(va) - L] * vb[L:])
        else:
            c = np.sum(va[-L:] * vb[: len(vb) + L])
        if c > best:
            best, bl = c, L
    return bl / fps * 1000


def load_clips():
    clips = []
    for path in sorted(glob(os.path.join(RAW, "*", "*.npz"))):
        cls = os.path.basename(os.path.dirname(path))
        rec = pp.load_npz(path)
        for s, e in pp.curate_segments(rec):
            world = pp.fill_gaps(rec["world"][s:e])
            img = pp.fill_gaps(pp._image_px(rec["image"][s:e], rec["W"], rec["H"]))
            world, _ = pp.hampel_filter(world)
            root, _ = pp.recover_root(world, img, rec["fps"])
            clips.append(dict(cls=cls, fps=rec["fps"], x=world + root[:, None]))
    return clips


def main():
    clips = load_clips()
    print(len(clips), "clips")
    results = {}
    for fam, (key, params, fn, lab) in FAMILIES.items():
        results[fam] = []
        for p in params:
            jit, ret, lag, rmse = [], [], [], []
            for c in clips:
                x, fps = c["x"], c["fps"]
                y = fn(x, fps, p)
                jit.append(pp.accel(y, fps) / pp.accel(x, fps) * 100)
                ret.append(np.mean(robust_range(y[:, J]) / np.maximum(robust_range(x[:, J]), 1e-6)) * 100)
                lag.append(lag_ms(x, y, fps))
                rmse.append(np.sqrt(np.mean((y[:, J] - x[:, J]) ** 2)) * 100)
            results[fam].append(dict(param=p, label=lab(p), jitter=float(np.mean(jit)),
                                     retention=float(np.mean(ret)), lag=float(np.mean(lag)),
                                     rmse_cm=float(np.mean(rmse))))
            r = results[fam][-1]
            print(f"{fam:26s} {r['label']:>9s} jitter {r['jitter']:6.1f}%  retention {r['retention']:6.2f}%  "
                  f"lag {r['lag']:6.1f} ms  rmse {r['rmse_cm']:.2f} cm")

    # ---------------- Winter residual analysis (Winter, Biomechanics and Motor Control of Human Movement)
    # R(fc) = RMS(x - LPF(x, fc)). At high fc only noise is removed -> R is linear in fc; the intercept of that
    # line at fc = 0 estimates the noise RMS. Optimal fc: where R(fc) falls to that noise level.
    fcs = np.arange(1.0, 11.01, 0.25)
    opt_fc, curves = [], []
    for c in clips:
        x = c["x"][:, J].reshape(len(c["x"]), -1)
        hi = min(10.0, 0.8 * c["fps"] / 2)
        R = np.array([np.sqrt(np.mean((x - pp.lowpass(x, c["fps"], fc)) ** 2)) for fc in fcs])
        m = (fcs >= hi - 3) & (fcs <= hi)
        slope, icpt = np.polyfit(fcs[m], R[m], 1)
        k = np.argmax(R <= icpt)
        opt_fc.append(float(fcs[k]))
        curves.append(dict(cls=c["cls"], R=R.tolist(), icpt=float(icpt), slope=float(slope), fc=float(fcs[k])))
    print("Winter residual analysis: optimal cut-off per clip  mean %.2f  median %.2f  [%s]" %
          (np.mean(opt_fc), np.median(opt_fc), ", ".join(f"{v:g}" for v in opt_fc)))
    for cls in CLASSES:
        v = [cv["fc"] for cv in curves if cv["cls"] == cls]
        print(f"   {cls:12s} mean {np.mean(v):.2f} Hz  (n={len(v)})")
    winter = dict(fcs=fcs.tolist(), curves=curves, mean=float(np.mean(opt_fc)), median=float(np.median(opt_fc)),
                  by_class={cls: float(np.mean([cv["fc"] for cv in curves if cv["cls"] == cls])) for cls in CLASSES})

    # ---------------- power spectrum
    psd_cls = {}
    cum99 = {}
    for cls in CLASSES:
        P = []
        for c in [c for c in clips if c["cls"] == cls]:
            x = c["x"][:, J].reshape(len(c["x"]), -1)
            x = x - x.mean(0)
            f, p = welch(x, fs=c["fps"], nperseg=min(128, len(x)), axis=0)
            fi = np.linspace(0, 12, 121)
            P.append(np.interp(fi, f, p.mean(1)))
        P = np.mean(P, 0)
        psd_cls[cls] = P
        cum = np.cumsum(P) / P.sum()
        cum99[cls] = float(fi[np.searchsorted(cum, 0.99)])
    print("99% power below (Hz):", cum99)

    with open(os.path.join(RES, "smoothing_sweep.json"), "w") as fh:
        json.dump(dict(results=results, power99_hz=cum99, winter=winter), fh, indent=1)

    # ---------------- figure: trade-off
    plt.rcParams.update({"font.size": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 8,
                         "legend.fontsize": 6.5})
    fam_colors = {"Butterworth (zero-phase)": C_OURS, "Savitzky-Golay": "#29A36A", "Gaussian": "#8E5BB5",
                  "Moving average": C_RAW, "One-Euro (causal)": C_PROV}
    fig, ax = plt.subplots(figsize=(3.05, 2.25))
    for fam, rs in results.items():
        ax.plot([r["jitter"] for r in rs], [r["retention"] for r in rs], "-o", ms=3.2, lw=1.4,
                color=fam_colors[fam], label=fam)
    bw = results["Butterworth (zero-phase)"]
    h6 = [r for r in bw if r["param"] == 6][0]
    ax.scatter([h6["jitter"]], [h6["retention"]], s=60, marker="o", facecolor="white", edgecolor=C_OURS,
               zorder=5, lw=1.4)
    ax.annotate("처음 가정 6 Hz", (h6["jitter"], h6["retention"]), xytext=(0, 8), ha="center",
                textcoords="offset points", color="#4B5563", fontsize=7)
    # selected: Winter residual analysis (~3.5 Hz) -> interpolate between the 3 and 4 Hz points
    r3 = [r for r in bw if r["param"] == 3][0]; r4 = [r for r in bw if r["param"] == 4][0]
    fsel = winter["mean"]; a = (fsel - 3) / 1.0
    jx = r3["jitter"] + a * (r4["jitter"] - r3["jitter"]); ry = r3["retention"] + a * (r4["retention"] - r3["retention"])
    ax.scatter([jx], [ry], s=170, marker="*", color=C_OURS, edgecolor="white", zorder=6, lw=0.8)
    ax.annotate(f"선택: 잔차분석 ~{fsel:.1f} Hz", (jx, ry), xytext=(12, -30), textcoords="offset points",
                color=C_OURS, fontweight="bold", fontsize=7.5, ha="left")
    ax.set_ylim(80, 101.2)
    ax.set_xlabel("남은 떨림 (원본 대비 %)  ← 부드러움", fontsize=8)
    ax.set_ylabel("동작 크기 보존 (%)", fontsize=8)
    ax.legend(loc="lower right", fontsize=6.3, handlelength=1.2, labelspacing=0.2, borderaxespad=0.1)
    save(fig, "s1_smoothing_tradeoff.png")

    # residual-analysis figure (mean curve per class, normalised by its noise intercept)
    fig, ax = plt.subplots(figsize=(3.1, 2.25))
    for cls in CLASSES:
        cv = [x for x in curves if x["cls"] == cls]
        Rn = np.mean([np.array(x["R"]) / x["icpt"] for x in cv], 0)
        ax.plot(fcs, Rn, color=CLASS_COLORS[cls], lw=1.6, label=f"{cls} {winter['by_class'][cls]:.1f} Hz")
    ax.axhline(1.0, color="#6B7280", lw=1, ls="--")
    ax.text(10.9, 1.08, "노이즈 수준", ha="right", fontsize=7, color="#6B7280")
    ax.axvline(6, color="#9AA5B1", lw=1.0, ls=":")
    ax.text(6.1, ax.get_ylim()[1] * 0.92, "6 Hz (가정)", fontsize=6.5, color="#6B7280")
    ax.set_xlabel("cut-off frequency (Hz)")
    ax.set_ylabel("잔차 / 노이즈 수준", fontsize=8)
    ax.legend(fontsize=6.5, handlelength=1.2, labelspacing=0.2)
    save(fig, "s3_residual_analysis.png")

    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    fi = np.linspace(0, 12, 121)
    for cls in CLASSES:
        ax.semilogy(fi, psd_cls[cls], color=CLASS_COLORS[cls], lw=1.4, label=cls)
    lo_fc = min(cv["fc"] for cv in curves); hi_fc = max(cv["fc"] for cv in curves)
    ax.axvspan(lo_fc, hi_fc, color=C_OURS, alpha=0.12, lw=0)
    ax.text(hi_fc + 0.2, ax.get_ylim()[1] * 0.3, "선택된 cut-off\n" + f"{lo_fc:g}–{hi_fc:g} Hz", color=C_OURS,
            fontsize=8.5, fontweight="bold", va="top")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power (log)")
    ax.set_yticklabels([])
    ax.tick_params(axis="y", which="both", length=0)
    ax.legend(ncol=2, fontsize=7.5)
    save(fig, "s2_psd.png")


if __name__ == "__main__":
    main()
