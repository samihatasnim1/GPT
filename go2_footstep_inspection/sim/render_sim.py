"""Render pictures and a video of one simulated inspection trial.

Replays exactly the trial used in the dataset (same layout, speed, lateral offset, payload and gait
period, so the physics is identical) and draws:
  * hidden voids as translucent red patches (in reality the floor looks uniform)
  * every footstep, as it happens, as a disc coloured by the trained 1D-CNN's prediction
    (green = predicted sound, red = predicted defect, white ring = ground truth on a void)

    MUJOCO_GL=egl python sim/render_sim.py --robot-xml /path/to/mujoco_menagerie/unitree_go2/go2.xml

--robot-xml: the full Menagerie go2.xml with its mesh assets gives the realistic look; the default
collision-only model in this repo also works (robot drawn as boxes/cylinders).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import world  # noqa: E402
from world import make_layout, build_xml, PANEL_LEN  # noqa: E402
from controller import TrotController, quat_to_rpy  # noqa: E402

SCENE_EXTRA = """
  <visual>
    <headlight diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="1920" offheight="1080"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.55 0.7 0.85" rgb2="0.95 0.95 0.97" width="512" height="3072"/>
    <texture type="2d" name="grid" builtin="checker" mark="edge" rgb1="0.32 0.34 0.36" rgb2="0.30 0.32 0.34"
      markrgb="0.45 0.45 0.45" width="300" height="300"/>
    <material name="ground" texture="grid" texuniform="true" texrepeat="4 4" reflectance="0.05"/>
  </asset>
"""


def build_render_model(layout, robot_xml):
    robot_xml = os.path.abspath(robot_xml)
    txt = open(robot_xml).read()
    if 'meshdir="assets"' in txt:   # make the mesh path absolute so it resolves when included from a string
        fixed = os.path.join(os.path.dirname(robot_xml), "_go2_render_abs.xml")
        meshdir = os.path.join(os.path.dirname(robot_xml), "assets")
        open(fixed, "w").write(txt.replace('meshdir="assets"', f'meshdir="{meshdir}"'))
        robot_xml = fixed
    old = world.ROBOT_XML
    world.ROBOT_XML = robot_xml
    xml = build_xml(layout)
    world.ROBOT_XML = old
    xml = xml.replace('<mujoco model="go2_inspection_lane">', '<mujoco model="go2_inspection_lane">' + SCENE_EXTRA, 1)
    xml = xml.replace('<geom name="floor" type="plane" size="0 0 0.05" pos="0 0 -0.3"',
                      '<geom name="floor" type="plane" size="0 0 0.05" pos="0 0 -0.3" material="ground"')
    xml = xml.replace('<light pos="0 0 3" dir="0 0 -1" directional="true"/>',
                      '<light pos="2 -2 4" dir="-0.3 0.4 -1" directional="true" castshadow="true" diffuse="0.6 0.6 0.6"/>')
    m = mujoco.MjModel.from_xml_string(xml)
    for d in layout.defects:   # make the hidden voids visible for the figure
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"void{d.panel}_g")
        m.geom_rgba[g] = [0.85, 0.2, 0.2, 0.55]
    return m


def footstep_markers(L, speed, y_off, model_name="cnn", seed=0):
    """(time, x, y, prob, is_void, thr) for every footstep of this trial in the test set."""
    z = np.load(os.path.join(ROOT, "data", "footsteps_main.npz"))
    p = np.load(os.path.join(ROOT, "results", "preds", f"main_{model_name}_s{seed}.npz"))
    idx, prob, thr = p["idx_all"], p["p_all"], float(p["thr"])
    m = (z["layout"][idx] == L) & np.isclose(z["speed"][idx], speed) & np.isclose(z["y_offset"][idx], y_off)
    ii = idx[m]
    t = z["td_idx"][ii] * 0.002 + 0.02
    return t, z["true_x"][ii], z["true_y"][ii], prob[m], z["label"][ii], thr


def add_disc(scn, x, y, rgba, r=0.022, h=0.002, z=0.0008):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([r, h, 0.0]), np.array([x, y, z + h]),
                        np.eye(3).flatten(), np.array(rgba, np.float32))
    scn.ngeom += 1


def make_legend(path, width):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    fig = plt.figure(figsize=(width / 100, 0.62), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(0, 62)
    ax.axis("off")
    fig.patch.set_alpha(0.0)
    ax.add_patch(Rectangle((0, 0), width, 62, color="black", alpha=0.55))
    items = [("void hidden under the cover (shown for clarity)", "rect", (0.85, 0.2, 0.2)),
             ("footstep predicted SOUND by 1D-CNN", "dot", (0.15, 0.75, 0.3)),
             ("footstep predicted DEFECT", "dot", (0.9, 0.15, 0.1)),
             ("white ring = foot truly on a void", "ring", (1, 1, 1))]
    fs = 11 if width >= 1600 else 9
    total = sum(len(l) for l, _, _ in items) + 8 * len(items)
    x = 18
    for label, kind, c in items:
        if kind == "rect":
            ax.add_patch(Rectangle((x - 9, 22), 18, 18, color=c))
        elif kind == "dot":
            ax.add_patch(Circle((x, 31), 9, color=c))
        else:
            ax.add_patch(Circle((x, 31), 10, color="white"))
            ax.add_patch(Circle((x, 31), 6, color=(0.4, 0.4, 0.4)))
        ax.text(x + 16, 31, label, color="white", va="center", fontsize=fs)
        x += (width - 36) * (len(label) + 8) / total
    fig.savefig(path, dpi=100, transparent=True)
    plt.close(fig)


def stamp(img_path, legend_path, title):
    """Put legend (bottom) and a title (top) on a still image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = plt.imread(img_path)
    leg = plt.imread(legend_path)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img)
    ax.imshow(leg, extent=[0, w, h, h - leg.shape[0] * w / leg.shape[1]])
    ax.text(12, 30, title, color="white", fontsize=14, va="center",
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=6))
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    fig.savefig(img_path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot-xml", default=world.ROBOT_XML)
    ap.add_argument("--layout", type=int, default=40)
    ap.add_argument("--speed", type=float, default=0.5)
    ap.add_argument("--y-offset", type=float, default=0.0)
    ap.add_argument("--lam", type=float, default=0.001)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "media"))
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    lay = make_layout(a.layout, a.lam)
    m = build_render_model(lay, a.robot_xml)
    d = mujoco.MjData(m)
    # identical random draws to sim/run_sim.py::run_trial -> identical physics
    run_seed = hash((a.layout, round(a.speed, 2), round(a.y_offset, 3), round(a.lam, 6))) % (2 ** 31)
    rng = np.random.default_rng(run_seed)
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    m.body_mass[base] += rng.uniform(0.0, 2.0)
    mujoco.mj_setConst(m, mujoco.MjData(m))
    d = mujoco.MjData(m)
    d.qpos[0:3] = [-0.6, a.y_offset, 0.30]
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[7:19] = [0, 0.9, -1.8] * 4
    mujoco.mj_forward(m, d)
    ctrl = TrotController(m, period=0.40 * rng.uniform(0.97, 1.03), rng=rng)

    try:
        fs = footstep_markers(a.layout, a.speed, a.y_offset)
    except (FileNotFoundError, KeyError):
        fs = None
        print("no predictions found: footstep markers disabled")

    ren = mujoco.Renderer(m, a.height, a.width)
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    def frame(lookat, dist, azim, elev, t_now, show_steps=True):
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = dist, azim, elev
        ren.update_scene(d, cam, opt)
        if fs is not None and show_steps:
            ts, xs, ys, ps, ls, thr = fs
            for t, x, y, p, l in zip(*fs[:5]):
                if t <= t_now:
                    if l:   # ground truth: void footstep -> white ring underneath
                        add_disc(ren.scene, x, y, [1, 1, 1, 1], r=0.033, h=0.001, z=0.0)
                    add_disc(ren.scene, x, y, [0.9, 0.15, 0.1, 1] if p >= thr else [0.15, 0.75, 0.3, 1])
        return ren.render()

    x_end = lay.n_panels * PANEL_LEN + 0.35
    dt = m.opt.timestep
    steps_per_frame = int(round(1.0 / a.fps / dt))
    vid = os.path.join(a.out, f"go2_inspection_L{a.layout}_v{a.speed}.mp4")
    legend = os.path.join(a.out, "_legend.png")
    make_legend(legend, a.width)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                           "-s", f"{a.width}x{a.height}", "-r", str(a.fps), "-i", "-", "-i", legend,
                           "-filter_complex", "[0:v][1:v]overlay=0:main_h-overlay_h", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "20", vid], stdin=subprocess.PIPE)
    stills = {2.0: "closeup_start", 9.0: "side_midlane", 14.0: "rear_view"}
    tau = np.zeros(12)
    k = 0
    n_frames = 0
    while d.qpos[0] < x_end and d.time < 60:
        t = d.time
        if k % 2 == 0:
            ramp = min(1.0, t / 1.0)
            _, _, yaw = quat_to_rpy(d.qpos[3:7])
            vy = np.clip(-1.5 * (d.qpos[1] - a.y_offset), -0.2, 0.2)
            tau, _ = ctrl.compute(d, t, np.array([a.speed * ramp, vy]), -2.0 * yaw)
            d.ctrl[:] = tau
        mujoco.mj_step(m, d)
        k += 1
        if k % steps_per_frame == 0:
            p = d.qpos[0:3].copy()
            # tracking camera: slowly orbits from front-side to side to rear-side
            az = 150 - 90 * min(1.0, d.time / 18.0)
            img = frame([p[0], p[1], 0.18], 1.9, az, -22, d.time)
            ff.stdin.write(img.tobytes())
            n_frames += 1
            for ts_, name in list(stills.items()):
                if d.time >= ts_:
                    import matplotlib.pyplot as plt
                    plt.imsave(os.path.join(a.out, f"{name}.png"), img)
                    del stills[ts_]
    ff.stdin.close()
    ff.wait()
    # final overview of the whole lane with all footsteps
    big = mujoco.Renderer(m, 1080, 1920)
    for name, (look, dist, az, el) in {
        "overview_lane": ([3.9, 0.0, 0.0], 8.2, 140, -30),
        "top_view_map": ([3.95, 0.0, 0.0], 4.7, 90, -89.9),
    }.items():
        cam.lookat[:] = look
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        big.update_scene(d, cam, opt)
        if fs is not None:
            for t, x, y, p, l in zip(*fs[:5]):
                if l:
                    add_disc(big.scene, x, y, [1, 1, 1, 1], r=0.033, h=0.001, z=0.0)
                add_disc(big.scene, x, y, [0.9, 0.15, 0.1, 1] if p >= fs[5] else [0.15, 0.75, 0.3, 1])
        import matplotlib.pyplot as plt
        plt.imsave(os.path.join(a.out, f"{name}.png"), big.render())
    titles = {"closeup_start": "Simulated Unitree Go2 trotting over the inspection lane (MuJoCo)",
              "side_midlane": f"Mid-lane, {a.speed} m/s: each disc = one footstep, coloured by the model's prediction",
              "rear_view": "Rear view: feet sample four narrow tracks, so some voids are never stepped on",
              "overview_lane": f"Test layout {a.layout}: 16 panels x 0.5 m, voids 10-30 cm, cover 2-6 cm (E_eff = 30 MPa mock-up)",
              "top_view_map": "Top view after one pass: footsteps vs. hidden voids"}
    for name, title in titles.items():
        f = os.path.join(a.out, f"{name}.png")
        if os.path.exists(f):
            stamp(f, legend, title)
    os.remove(legend)
    print(f"video {vid}: {n_frames} frames ({n_frames / a.fps:.1f} s); stills in {a.out}")


if __name__ == "__main__":
    main()
