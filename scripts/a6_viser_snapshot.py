"""
a6_viser_snapshot.py
Static Viser scene for screenshots: Raw | Provided | Ours side by side at one frame of a clip,
on the same ground grid as utils/viser_test.py (y = 0 plane).
    python scripts/a6_viser_snapshot.py CLIP FRAME [PORT]
Open http://localhost:PORT (or capture it headless) - the server stays alive for 60 s.
"""
import os, sys, time
import numpy as np
import viser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from utils.viser_test import POSE_CONNECTIONS
from a5_visualize import load_clip

COLORS = {"raw": (0.60, 0.65, 0.69), "prov": (0.94, 0.54, 0.14), "ours": (0.0, 0.42, 0.72)}


def main():
    clip, frame = sys.argv[1], int(sys.argv[2])
    port = int(sys.argv[3]) if len(sys.argv) > 3 else 8080
    c = load_clip(clip)
    server = viser.ViserServer(port=port)
    server.gui.configure_theme(control_layout="floating", show_logo=False, show_share_button=False)
    # ground grid (same as PoseViser)
    gs, sp = 2.6, 0.2
    xs = np.arange(-gs, gs + 1e-6, sp)
    grid = np.concatenate([np.array([[[x, 0, -1.2], [x, 0, 1.2]] for x in xs]),
                           np.array([[[-gs, 0, z], [gs, 0, z]] for z in np.arange(-1.2, 1.2 + 1e-6, sp)])])
    server.scene.add_line_segments("/grid", points=grid, colors=np.full((len(grid), 2, 3), 0.78), line_width=1.5)
    hip = c["ours"][frame, [23, 24]].mean(0)
    for i, (key, off) in enumerate([("raw", -1.6), ("prov", 0.0), ("ours", 1.6)]):
        p = c[key][frame].copy()
        if key == "ours":
            p[:, [0, 2]] -= hip[[0, 2]]
        p[:, 0] += off
        seg = np.array([[p[a], p[b]] for a, b in POSE_CONNECTIONS])
        col = np.array(COLORS[key])
        server.scene.add_line_segments(f"/{key}/lines", points=seg, colors=np.tile(col, (len(seg), 2, 1)),
                                       line_width=5.0)
        server.scene.add_point_cloud(f"/{key}/pts", points=p[11:], colors=np.tile(col, (len(p) - 11, 1)),
                                     point_size=0.022)
    server.scene.set_up_direction("+y")
    server.initial_camera.position = (0.0, 0.55, 6.2)
    server.initial_camera.look_at = (0.0, 0.35, 0.0)
    server.initial_camera.up = (0.0, 1.0, 0.0)
    server.initial_camera.fov = 0.72
    time.sleep(float(os.environ.get("VISER_ALIVE", 60)))


if __name__ == "__main__":
    main()
