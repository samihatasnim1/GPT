"""Procedural inspection lane: concrete panels, some with subsurface voids.

Physical model of a void
------------------------
The concrete cover above a void of plan size s (m) at depth t (m, = cover
thickness) is treated as a clamped square plate. Its centre stiffness under a
point load is

    k = D / (0.0056 * s^2),   D = E t^3 / (12 (1 - nu^2))

(Timoshenko & Woinowsky-Krieger, clamped square plate, centre load).
The plate is represented in MuJoCo as a rigid "patch" on a vertical spring
(slide joint) with that stiffness, a modal mass of 0.2 x plate mass and
damping ratio zeta. Sound concrete is rigid.

E_eff = lambda * 30 GPa. lambda = 1 is real concrete; lambda < 1 represents
softer mock-up specimens or badly cracked/debonded toppings. K_MAX caps the
stiffness for numerical stability; anything at K_MAX deflects < 50 um under a
100 N footstep, i.e. it is already indistinguishable from rigid ground, so the
cap can only make detection easier (optimistic), never harder.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT_XML = os.path.join(HERE, "go2_model", "go2_collision.xml")

E_CONCRETE = 30e9
NU = 0.2
RHO = 2400.0
K_MAX = 2.0e6
PANEL_LEN = 0.5      # m, along walking direction (x)
LANE_WIDTH = 0.8     # m
GAP = 0.001          # m, clearance between void patch and surrounding slab
SLAB_T = 0.10        # m, slab thickness of the ground boxes


def plate_stiffness(size: float, depth: float, lam: float) -> float:
    E = lam * E_CONCRETE
    D = E * depth ** 3 / (12 * (1 - NU ** 2))
    return D / (0.0056 * size ** 2)


@dataclass
class Defect:
    panel: int
    cx: float
    cy: float
    size: float
    depth: float
    k: float = 0.0
    k_raw: float = 0.0
    mass: float = 0.0
    damping: float = 0.0

    def contains(self, x, y, margin=0.0):
        h = self.size / 2 + margin
        return (abs(x - self.cx) <= h) & (abs(y - self.cy) <= h)


@dataclass
class Layout:
    seed: int
    lam: float
    n_panels: int
    defects: list = field(default_factory=list)
    panel_friction: list = field(default_factory=list)
    panel_dz: list = field(default_factory=list)

    def to_dict(self):
        d = asdict(self)
        return d


def make_layout(seed: int, lam: float, n_panels: int = 16, p_defect: float = 0.7,
                sizes=(0.10, 0.20, 0.30), depths=(0.02, 0.04, 0.06), zeta: float = 0.1,
                clip: str = "cap") -> Layout:
    """clip='cap': stiffness above K_MAX is capped (optimistic). clip='rigid': such covers are rigid
    (the physically closer limit; used as a control for the real-concrete level)."""
    rng = np.random.default_rng(seed)
    lay = Layout(seed=seed, lam=lam, n_panels=n_panels)
    for i in range(n_panels):
        # confounders that exist in real floors: friction and small level steps at joints
        lay.panel_friction.append(float(rng.uniform(0.5, 0.9)))
        lay.panel_dz.append(float(rng.uniform(-0.0015, 0.0015)))
        if i == 0 or rng.random() > p_defect:   # first panel always sound (start-up)
            continue
        s = float(rng.choice(sizes))
        t = float(rng.choice(depths))
        x0 = i * PANEL_LEN
        cx = float(rng.uniform(x0 + s / 2 + 0.02, x0 + PANEL_LEN - s / 2 - 0.02))
        cy = float(rng.uniform(-LANE_WIDTH / 2 + s / 2 + 0.02, LANE_WIDTH / 2 - s / 2 - 0.02))
        k_raw = plate_stiffness(s, t, lam)
        k = min(k_raw, K_MAX)
        m = max(0.2 * RHO * s * s * t, 0.3)
        c = 2 * zeta * np.sqrt(k * m)
        if clip == "rigid" and k_raw > K_MAX:
            k, c = -1.0, 0.0           # marker: no joint, cover is rigid
        lay.defects.append(Defect(i, cx, cy, s, t, k, k_raw, m, float(c)))
    return lay


def _box(name, cx, cy, sx, sy, top_z, fric, rgba):
    return (f'<geom name="{name}" type="box" pos="{cx:.5f} {cy:.5f} {top_z - SLAB_T / 2:.5f}" '
            f'size="{sx / 2:.5f} {sy / 2:.5f} {SLAB_T / 2:.5f}" friction="{fric:.3f} 0.02 0.01" '
            f'contype="0" conaffinity="1" rgba="{rgba}"/>')


def build_xml(layout: Layout, start_x: float = -0.6) -> str:
    W = LANE_WIDTH
    geoms, bodies = [], []
    # approach pad (rigid) before the first panel and run-out pad after the last one
    geoms.append(_box("pad_in", start_x / 2 - 0.25, 0, -start_x + 0.5, W, 0.0, 0.8, "0.5 0.5 0.5 1"))
    x_end = layout.n_panels * PANEL_LEN
    geoms.append(_box("pad_out", x_end + 0.5, 0, 1.0, W, 0.0, 0.8, "0.5 0.5 0.5 1"))
    dmap = {d.panel: d for d in layout.defects}
    for i in range(layout.n_panels):
        x0, x1 = i * PANEL_LEN, (i + 1) * PANEL_LEN
        fr, dz = layout.panel_friction[i], layout.panel_dz[i]
        col = "0.62 0.62 0.6 1" if i % 2 == 0 else "0.68 0.68 0.66 1"
        y0, y1 = -W / 2, W / 2
        if i not in dmap:
            geoms.append(_box(f"p{i}", (x0 + x1) / 2, 0, PANEL_LEN, W, dz, fr, col))
            continue
        d = dmap[i]
        h = d.size / 2 + GAP
        # frame of sound concrete around the void
        parts = [
            (x0, d.cx - h, y0, y1), (d.cx + h, x1, y0, y1),
            (d.cx - h, d.cx + h, y0, d.cy - h), (d.cx - h, d.cx + h, d.cy + h, y1),
        ]
        for j, (ax, bx, ay, by) in enumerate(parts):
            if bx - ax > 1e-4 and by - ay > 1e-4:
                geoms.append(_box(f"p{i}_{j}", (ax + bx) / 2, (ay + by) / 2, bx - ax, by - ay, dz, fr, col))
        # compliant cover plate over the void (spring-mounted patch)
        joint = ("" if d.k < 0 else
                 f'<joint name="void{i}_z" type="slide" axis="0 0 1" stiffness="{d.k:.6g}" damping="{d.damping:.6g}" '
                 f'range="-0.02 0.005" limited="true" armature="0"/>')
        bodies.append(
            f'<body name="void{i}" pos="{d.cx:.5f} {d.cy:.5f} {dz:.5f}" gravcomp="1">'
            f'{joint}'
            f'<geom name="void{i}_g" type="box" pos="0 0 {-SLAB_T / 2:.5f}" size="{d.size / 2:.5f} {d.size / 2:.5f} {SLAB_T / 2:.5f}" '
            f'mass="{d.mass:.5g}" friction="{fr:.3f} 0.02 0.01" contype="0" conaffinity="1" rgba="0.62 0.62 0.6 1"/>'
            f'</body>')
    xml = f"""<mujoco model="go2_inspection_lane">
  <include file="{ROBOT_XML}"/>
  <option timestep="0.0005" integrator="implicitfast" cone="elliptic" impratio="100"/>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" pos="0 0 -0.3" contype="0" conaffinity="1"/>
    {''.join(geoms)}
    {''.join(bodies)}
  </worldbody>
  <sensor>
    <accelerometer name="acc" site="imu"/>
    <gyro name="gyro" site="imu"/>
  </sensor>
</mujoco>"""
    return xml
