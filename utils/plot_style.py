"""Shared figure style (matches the CAU report template: blue 006CB8, Malgun Gothic)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

C_RAW = "#9AA5B1"       # raw (grey)
C_PROV = "#F08A24"      # provided method (orange)
C_OURS = "#006CB8"      # ours (CAU blue)
C_TEXT = "#1F2A37"
C_GRID = "#E5E8EC"
CLASS_COLORS = {"Squat": "#006CB8", "JumpSquat": "#E4572E", "JumpingJack": "#29A36A", "Lunge": "#8E5BB5"}
CLASSES = ["Squat", "JumpSquat", "JumpingJack", "Lunge"]

for f in ["C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/malgunbd.ttf"]:
    if os.path.exists(f):
        font_manager.fontManager.addfont(f)

# Korean-capable font of this OS (Windows / macOS / Linux); DejaVu Sans if none is installed
_installed = {f.name for f in font_manager.fontManager.ttflist}
_family = next((n for n in ["Malgun Gothic", "AppleGothic", "Apple SD Gothic Neo", "Noto Sans CJK KR", "NanumGothic"]
                if n in _installed), "DejaVu Sans")

plt.rcParams.update({
    "font.family": _family,
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#B8C0CA",
    "axes.labelcolor": C_TEXT,
    "axes.titlecolor": C_TEXT,
    "xtick.color": "#4B5563",
    "ytick.color": "#4B5563",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.color": C_GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
})


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    print("saved", path)
    return path
