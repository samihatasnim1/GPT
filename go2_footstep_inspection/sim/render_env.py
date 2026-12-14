"""Render the simulation environment with the Go2 before any inspection (no footstep markers).

Two versions of each view:
  *_hidden.png  - voids hidden under the cover, exactly what the robot faces
  *_voids.png   - same view with the void positions drawn in red (ground truth, for explanation)

  MUJOCO_GL=egl python3 sim/render_env.py --robot-xml <menagerie>/unitree_go2/go2.xml
"""
import argparse
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import world  # noqa: E402
from world import make_layout, PANEL_LEN  # noqa: E402
from render_sim import build_render_model, ROOT  # noqa: E402


def stamp(path, title, note=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = plt.imread(path)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    fs = 14 if w >= 1600 else 12
    ax.text(12, 30, title, color="white", fontsize=fs, va="center",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=6))
    if note:
        ax.text(12, h - 24, note, color="white", fontsize=fs - 2, va="center",
                bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=5))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-xml", default=world.ROBOT_XML)
    ap.add_argument("--layout", type=int, default=40)
    ap.add_argument("--lam", type=float, default=0.001)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "media", "environment"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    lay = make_layout(a.layout, a.lam)
    m = build_render_model(lay, a.robot_xml)
    void_geoms = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"void{d.panel}_g") for d in lay.defects]
    void_rgba = m.geom_rgba[void_geoms].copy()
    # hidden: give each void patch the colour of the panel it sits in
    hidden_rgba = []
    for d, g in zip(lay.defects, void_geoms):
        pg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"p{d.panel}_0")
        hidden_rgba.append(m.geom_rgba[pg].copy() if pg >= 0 else np.array([0.75, 0.75, 0.72, 1.0]))

    # robot standing at the start of the lane, settled under joint PD
    d = mujoco.MjData(m)
    d.qpos[0:3] = [-0.45, 0.0, 0.30]
    d.qpos[3:7] = [1, 0, 0, 0]
    q0 = np.array([0, 0.9, -1.8] * 4)
    d.qpos[7:19] = q0
    for _ in range(int(1.5 / m.opt.timestep)):
        d.ctrl[:] = 60.0 * (q0 - d.qpos[7:19]) - 2.0 * d.qvel[6:18]
        mujoco.mj_step(m, d)

    L = lay.n_panels * PANEL_LEN
    views = {
        "01_robot_closeup": ([-0.40, 0.0, 0.20], 1.5, 135, -18, (1280, 720),
                             "Simulated Unitree Go2 (MuJoCo) at the start of the inspection lane"),
        "02_robot_side": ([-0.40, 0.0, 0.20], 1.6, 90, -8, (1280, 720),
                          "Side view: Go2 standing, body height about 0.30 m"),
        "03_lane_from_robot": ([1.6, 0.0, 0.0], 3.6, 0, -20, (1280, 720),
                               "View along the lane from behind the robot"),
        "04_lane_overview": ([L / 2 - 0.6, 0.0, 0.0], 7.6, 35, -26, (1920, 1080),
                             f"Inspection lane: {lay.n_panels} concrete panels x {PANEL_LEN} m = {L:.0f} m, robot at the start"),
        "05_top_view": ([L / 2 - 0.3, 0.0, 0.0], 4.9, 90, -89.9, (1920, 1080),
                        "Top view of the lane before the inspection pass"),
    }
    import matplotlib.pyplot as plt
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    opt = mujoco.MjvOption()
    renderers = {}
    for name, (look, dist, az, el, (w, h), title) in views.items():
        if (w, h) not in renderers:
            renderers[(w, h)] = mujoco.Renderer(m, h, w)
        ren = renderers[(w, h)]
        cam.lookat[:] = look
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        for version in ("hidden", "voids"):
            for g, rh, rv in zip(void_geoms, hidden_rgba, void_rgba):
                m.geom_rgba[g] = rh if version == "hidden" else rv
            ren.update_scene(d, cam, opt)
            f = os.path.join(a.out, f"{name}_{version}.png")
            plt.imsave(f, ren.render())
            note = ("Voids are hidden under the surface - this is what the robot faces" if version == "hidden"
                    else "Red = hidden void positions (drawn for explanation only; 10-30 cm wide, 2-6 cm deep)")
            stamp(f, title, note)
    print("stills in", a.out, sorted(os.listdir(a.out)))


if __name__ == "__main__":
    main()
