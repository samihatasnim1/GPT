"""Trotting controller for the MuJoCo Go2 model.

Stance legs: quasi-static ground-reaction-force distribution (virtual model
control of the trunk). Swing legs: Cartesian PD on a foot trajectory with
Raibert foot placement. Torques are clipped to the Go2 motor limits.
This plays the role of Unitree's built-in locomotion controller: the
inspection method only *reads* the resulting proprioceptive signals.
"""
from __future__ import annotations

import numpy as np
import mujoco

LEGS = ["FL", "FR", "RL", "RR"]
TAU_MAX = np.array([23.7, 23.7, 45.43] * 4)
FOOT_R = 0.022


def quat_to_rpy(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


class TrotController:
    def __init__(self, model: mujoco.MjModel, period=0.40, duty=0.55, swing_h=0.07,
                 body_h=0.30, rng=None):
        self.m = model
        self.T = period
        self.duty = duty
        self.swing_h = swing_h
        self.body_h = body_h
        self.rng = rng or np.random.default_rng(0)
        self.foot_gid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in LEGS]
        self.foot_bid = [model.geom_bodyid[g] for g in self.foot_gid]
        self.hip_bid = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{n}_thigh") for n in LEGS]
        self.base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        self.mass = model.body_subtreemass[self.base_bid]
        self.v_int = np.zeros(2)
        self.offsets = np.array([0.0, 0.5, 0.5, 0.0])   # FL & RR together, FR & RL together
        self.jacp = np.zeros((3, model.nv))
        self.liftoff = np.zeros((4, 3))
        self.was_stance = np.ones(4, bool)
        self.I_body = np.diag([0.07, 0.26, 0.24])   # approx. trunk + legs inertia
        self.t0 = None

    def phase(self, t):
        return ((t / self.T) + self.offsets) % 1.0

    def compute(self, d: mujoco.MjData, t: float, v_cmd: np.ndarray, yaw_cmd_rate: float):
        m = self.m
        pos = d.qpos[0:3]
        quat = d.qpos[3:7]
        roll, pitch, yaw = quat_to_rpy(quat)
        vel = d.qvel[0:3].copy()
        R = d.xmat[self.base_bid].reshape(3, 3)
        omega_w = R @ d.qvel[3:6]
        cy, sy = np.cos(yaw), np.sin(yaw)
        Ryaw = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        v_des_w = Ryaw @ np.array([v_cmd[0], v_cmd[1], 0.0])

        ph = self.phase(t)
        stance = ph < self.duty
        tau = np.zeros(12)
        com = d.subtree_com[self.base_bid]

        feet = np.array([d.geom_xpos[g] for g in self.foot_gid])
        jacs = []
        for i in range(4):
            mujoco.mj_jac(m, d, self.jacp, None, feet[i], self.foot_bid[i])
            jacs.append(self.jacp[:, 6 + 3 * i: 9 + 3 * i].copy())

        # ---------- stance: GRF distribution ----------
        idx = np.where(stance)[0]
        if len(idx) > 0:
            kp_v, kp_z, kd_z = 12.0, 3000.0, 150.0
            a = np.zeros(3)
            self.v_int = np.clip(self.v_int + (v_des_w[0:2] - vel[0:2]) * 0.001, -0.3, 0.3)
            a[0:2] = kp_v * (v_des_w[0:2] - vel[0:2]) + 25.0 * self.v_int
            a[2] = kp_z * (self.body_h - pos[2]) / self.mass * 1.0 - kd_z * vel[2] / self.mass
            F = self.mass * (a + np.array([0, 0, 9.81]))
            att_err = np.array([-roll, -pitch, 0.0])
            yaw_rate_err = yaw_cmd_rate - omega_w[2]
            Mom = np.array([180.0, 220.0, 0.0]) * att_err - np.array([12.0, 15.0, 0.0]) * omega_w
            Mom[2] = 15.0 * yaw_rate_err
            W = np.concatenate([F, Mom])
            A = np.zeros((6, 3 * len(idx)))
            for k, i in enumerate(idx):
                A[0:3, 3 * k:3 * k + 3] = np.eye(3)
                A[3:6, 3 * k:3 * k + 3] = skew(feet[i] - com)
            wts = np.diag([1, 1, 1, 20, 20, 20])
            H = A.T @ wts @ A + 1e-3 * np.eye(A.shape[1])
            f = np.linalg.solve(H, A.T @ wts @ W)
            for k, i in enumerate(idx):
                fi = f[3 * k:3 * k + 3]
                fi[2] = np.clip(fi[2], 5.0, 250.0)
                ft = np.linalg.norm(fi[0:2])
                if ft > 0.6 * fi[2]:
                    fi[0:2] *= 0.6 * fi[2] / ft
                tau[3 * i:3 * i + 3] = -jacs[i].T @ fi
                # small damping to keep stance feet from sliding
                vf = jacs[i] @ d.qvel[6 + 3 * i: 9 + 3 * i] + vel
                tau[3 * i:3 * i + 3] += jacs[i].T @ (-np.array([5.0, 5.0, 0.0]) * 0 * vf)

        # ---------- swing: Raibert placement + Cartesian PD ----------
        t_stance = self.duty * self.T
        t_swing = (1 - self.duty) * self.T
        for i in range(4):
            if stance[i]:
                self.was_stance[i] = True
                continue
            if self.was_stance[i]:
                self.liftoff[i] = feet[i].copy()
                self.was_stance[i] = False
            s = (ph[i] - self.duty) / (1 - self.duty)  # 0..1
            hip = d.xpos[self.hip_bid[i]].copy()
            side = 1.0 if i in (0, 2) else -1.0
            hip_nom = hip + Ryaw @ np.array([0, side * 0.0, 0])  # thigh body already includes abduction offset
            # predict hip at touchdown
            hip_td = hip_nom + vel * (1 - s) * t_swing
            target = hip_td + vel * t_stance / 2 + 0.08 * (vel - v_des_w)
            target[2] = FOOT_R
            # smooth (minimum-jerk-ish) xy interpolation, sinusoidal lift
            sm = 3 * s ** 2 - 2 * s ** 3
            dsm = (6 * s - 6 * s ** 2) / t_swing
            p_des = self.liftoff[i] + sm * (target - self.liftoff[i])
            v_des = dsm * (target - self.liftoff[i])
            # lift profile with low touchdown velocity (64 s^3 (1-s)^3 peaks at 1), ending 1 cm below ground
            p_des[2] = FOOT_R - 0.01 * s + self.swing_h * 64 * s ** 3 * (1 - s) ** 3
            v_des[2] = (-0.01 + self.swing_h * 64 * (3 * s ** 2 * (1 - s) ** 3 - 3 * s ** 3 * (1 - s) ** 2)) / t_swing
            vf = jacs[i] @ d.qvel[6 + 3 * i: 9 + 3 * i] + vel + np.cross(omega_w, feet[i] - pos)
            Fsw = np.array([500.0, 500.0, 500.0]) * (p_des - feet[i]) + np.array([12.0, 12.0, 12.0]) * (v_des - vf)
            tau[3 * i:3 * i + 3] = jacs[i].T @ Fsw + d.qfrc_bias[6 + 3 * i: 9 + 3 * i]
        tau = np.clip(tau, -TAU_MAX, TAU_MAX)
        return tau, stance
