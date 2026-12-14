"""Run walking trials over inspection lanes and log Go2-like /lowstate signals at 500 Hz.

Usage:
    python sim/run_sim.py --regime main  --lam 0.01 --layouts 0-49 --speeds 0.3 0.5 0.7 --offsets -0.12 0 0.12
    python sim/run_sim.py --regime sweep_lam1 --lam 1.0 --layouts 100-119 --speeds 0.5 --offsets -0.12 0 0.12

Each trial is saved as data/raw/<regime>/L<layout>_v<speed>_y<offset>.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from world import make_layout, build_xml, PANEL_LEN  # noqa: E402
from controller import TrotController, quat_to_rpy, LEGS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG_HZ = 500
CTRL_EVERY = 2          # physics 2 kHz, control 1 kHz
LOG_EVERY = 4           # 500 Hz, the rate of Go2 rt/lowstate

# Assumed output-side torque constants (N m / A) of Go2 joint actuators (gear ratio included).
KT = np.array([0.63, 0.63, 0.95] * 4)


def parse_range(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


class SensorModel:
    """Noise / bias / quantisation roughly matching what Go2 rt/lowstate delivers."""

    def __init__(self, rng):
        self.rng = rng
        self.acc_bias = rng.normal(0, 0.05, 3)
        self.gyro_bias = rng.normal(0, 0.003, 3)
        self.ff_gain = rng.uniform(0.85, 1.15, 4)     # foot-force sensors differ per foot
        self.ff_offset = rng.uniform(10, 30, 4)       # and have a zero offset
        self.kt = KT * rng.uniform(0.95, 1.05, 12)

    def __call__(self, tau, q, dq, ffN, acc, gyro):
        r = self.rng
        tau_est = tau + r.normal(0, 0.12, 12)
        # current includes viscous + Coulomb friction that the torque estimate does not see
        cur = (tau + 0.02 * dq + 0.15 * np.tanh(dq / 0.1)) / self.kt + r.normal(0, 0.06, 12)
        q_m = q + r.normal(0, 2e-4, 12)
        dq_m = dq + r.normal(0, 0.02, 12)
        ff = np.round(self.ff_gain * ffN + self.ff_offset + r.normal(0, 2.0, 4))
        acc_m = acc + self.acc_bias + r.normal(0, 0.05, 3)
        gyro_m = gyro + self.gyro_bias + r.normal(0, 0.003, 3)
        return tau_est, cur, q_m, dq_m, ff, acc_m, gyro_m


class PoseEstimate:
    """LiDAR-inertial odometry stand-in: per-run offset + slowly varying OU error (m)."""

    def __init__(self, rng, sigma_bias=0.02, sigma_ou=0.015, tau=2.0):
        self.rng = rng
        self.bias = rng.normal(0, sigma_bias, 2)
        self.e = np.zeros(2)
        self.sigma, self.tau = sigma_ou, tau

    def step(self, dt):
        a = np.exp(-dt / self.tau)
        self.e = a * self.e + np.sqrt(1 - a * a) * self.rng.normal(0, self.sigma, 2)
        return self.bias + self.e


def run_trial(args):
    regime, lam, layout_seed, speed, y_off, out_dir, clip = args
    fname = os.path.join(out_dir, f"L{layout_seed:03d}_v{speed:.1f}_y{y_off:+.2f}.npz")
    if os.path.exists(fname):
        return fname, 0.0, "cached"
    run_seed = hash((layout_seed, round(speed, 2), round(y_off, 3), round(lam, 6))) % (2 ** 31)
    rng = np.random.default_rng(run_seed)
    lay = make_layout(layout_seed, lam, clip=clip)
    m = mujoco.MjModel.from_xml_string(build_xml(lay))
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    payload = rng.uniform(0.0, 2.0)
    m.body_mass[base] += payload
    mujoco.mj_setConst(m, mujoco.MjData(m))
    d = mujoco.MjData(m)
    d.qpos[0:3] = [-0.6, y_off, 0.30]
    d.qpos[3:7] = [1, 0, 0, 0]
    d.qpos[7:19] = [0, 0.9, -1.8] * 4
    mujoco.mj_forward(m, d)
    ctrl = TrotController(m, period=0.40 * rng.uniform(0.97, 1.03), rng=rng)
    sens = SensorModel(rng)
    pose = PoseEstimate(rng)
    foot_g = ctrl.foot_gid
    acc_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "acc")]
    gyr_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "gyro")]
    x_end = lay.n_panels * PANEL_LEN + 0.35
    dt = m.opt.timestep
    max_steps = int((x_end + 1.0) / speed / dt * 1.6) + int(3 / dt)
    logs = {k: [] for k in ["t", "tau", "cur", "q", "dq", "ff", "acc", "gyro", "base_xyz", "base_rpy",
                            "est_xy", "foot_xyz", "ff_true", "stance_plan"]}
    tau = np.zeros(12)
    stance = np.ones(4, bool)
    cf = np.zeros(6)
    t0 = time.time()
    fell = False
    for k in range(max_steps):
        t = d.time
        if k % CTRL_EVERY == 0:
            ramp = min(1.0, t / 1.0)
            _, _, yaw = quat_to_rpy(d.qpos[3:7])
            vy = np.clip(-1.5 * (d.qpos[1] - y_off), -0.2, 0.2)
            tau, stance = ctrl.compute(d, t, np.array([speed * ramp, vy]), -2.0 * yaw)
            d.ctrl[:] = tau
        mujoco.mj_step(m, d)
        if k % LOG_EVERY == 0:
            ffN = np.zeros(4)
            for c_i in range(d.ncon):
                con = d.contact[c_i]
                for leg, g in enumerate(foot_g):
                    if con.geom1 == g or con.geom2 == g:
                        mujoco.mj_contactForce(m, d, c_i, cf)
                        ffN[leg] += abs(cf[0])
            q = d.qpos[7:19].copy()
            dq = d.qvel[6:18].copy()
            acc = d.sensordata[acc_adr:acc_adr + 3].copy()
            gyro = d.sensordata[gyr_adr:gyr_adr + 3].copy()
            tau_act = d.actuator_force[:12].copy()
            te, cu, qm, dqm, ff, am, gm = sens(tau_act, q, dq, ffN, acc, gyro)
            e = pose.step(LOG_EVERY * dt)
            logs["t"].append(t)
            logs["tau"].append(te); logs["cur"].append(cu); logs["q"].append(qm); logs["dq"].append(dqm)
            logs["ff"].append(ff); logs["acc"].append(am); logs["gyro"].append(gm)
            logs["base_xyz"].append(d.qpos[0:3].copy())
            logs["base_rpy"].append(np.array(quat_to_rpy(d.qpos[3:7])))
            logs["est_xy"].append(d.qpos[0:2] + e)
            logs["foot_xyz"].append(np.array([d.geom_xpos[g] for g in foot_g]))
            logs["ff_true"].append(ffN)
            logs["stance_plan"].append(stance.copy())
        if d.qpos[2] < 0.15:
            fell = True
            break
        if d.qpos[0] > x_end:
            break
    out = {k: np.asarray(v, dtype=np.float32) for k, v in logs.items()}
    out["t"] = np.asarray(logs["t"], dtype=np.float64)
    meta = dict(regime=regime, lam=lam, layout_seed=layout_seed, speed=speed, y_offset=y_off,
                payload=payload, fell=fell, layout=lay.to_dict(), sim_time=float(d.time), clip=clip)
    np.savez_compressed(fname, meta=json.dumps(meta), **out)
    return fname, time.time() - t0, "fell" if fell else "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regime", required=True)
    ap.add_argument("--lam", type=float, required=True)
    ap.add_argument("--layouts", required=True)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.5])
    ap.add_argument("--offsets", type=float, nargs="+", default=[0.0])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--clip", default="cap", choices=["cap", "rigid"])
    a = ap.parse_args()
    out_dir = os.path.join(ROOT, "data", "raw", a.regime)
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(a.regime, a.lam, L, v, y, out_dir, a.clip) for L in parse_range(a.layouts) for v in a.speeds for y in a.offsets]
    t0 = time.time()
    n_fell = 0
    with Pool(a.workers) as p:
        for i, (f, dt, status) in enumerate(p.imap_unordered(run_trial, jobs)):
            n_fell += status == "fell"
            if i % 20 == 0 or status == "fell":
                print(f"[{i + 1}/{len(jobs)}] {os.path.basename(f)} {status} {dt:.1f}s  elapsed {time.time() - t0:.0f}s", flush=True)
    print(f"done {len(jobs)} trials, fell={n_fell}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
