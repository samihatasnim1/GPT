"""STAGE-1 feasibility check: is there ANY measurable footstep difference between sound and void regions?

Run it while the robot walks (or steps in place) on one surface, then on the other, changing
the 'condition' parameter between runs. Each footstep's features are appended to a CSV, and
running per-leg means are printed. Compare the two CSVs with
    python analysis/signal_check_report.py sound.csv void.csv
before collecting a full dataset: if the effect size (Cohen's d) is ~0 for every feature,
no classifier will fix that, and the specimen/gait must change first.

    ros2 run go2_footstep_logger signal_check --ros-args -p condition:=sound -p out:=sound.csv
"""
import csv
import time
from collections import deque

import numpy as np
import rclpy
from rclpy.node import Node
from unitree_go.msg import LowState

from .go2_defs import JOINT_MAP, LEG_MAP, TOPIC_LOWSTATE

PRE, POST = 20, 80


class SignalCheck(Node):
    def __init__(self):
        super().__init__("signal_check")
        self.condition = self.declare_parameter("condition", "unknown").value
        self.out = self.declare_parameter("out", f"signal_check_{int(time.time())}.csv").value
        self.calib_s = self.declare_parameter("calib_s", 8.0).value
        self.buf = deque(maxlen=2000)
        self.calib = []
        self.th = None
        self.state = [False] * 4
        self.last_change = [0] * 4
        self.pending = []           # (leg, sample index of touchdown)
        self.n = 0
        self.stats = {l: [] for l in range(4)}
        self.f = open(self.out, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["condition", "t", "leg", "ff_peak", "ff_rise_slope", "knee_tau_peak", "knee_tau_60ms",
                         "thigh_tau_60ms", "knee_dq_min", "accz_peak2peak", "stance_s"])
        self.create_subscription(LowState, TOPIC_LOWSTATE, self.cb, 50)
        self.get_logger().info(f"calibrating contact thresholds for {self.calib_s}s - keep walking")

    def cb(self, m):
        tau = np.array([m.motor_state[j].tau_est for j in range(12)])[JOINT_MAP]
        dq = np.array([m.motor_state[j].dq for j in range(12)])[JOINT_MAP]
        ff = np.array(list(m.foot_force), float)[LEG_MAP]
        accz = m.imu_state.accelerometer[2]
        self.buf.append((time.time(), tau, dq, ff, accz))
        self.n += 1
        if self.th is None:
            self.calib.append(ff)
            if len(self.calib) > self.calib_s * 500:
                c = np.array(self.calib)
                lo, hi = np.percentile(c, 5, 0), np.percentile(c, 90, 0)
                self.th = (lo + 0.35 * (hi - lo), lo + 0.20 * (hi - lo))
                self.get_logger().info(f"thresholds on={self.th[0].round(1)} off={self.th[1].round(1)}")
            return
        on, off = self.th
        for l in range(4):
            if not self.state[l] and ff[l] > on[l] and self.n - self.last_change[l] > 25:
                self.state[l], self.last_change[l] = True, self.n
                self.pending.append((l, self.n))
            elif self.state[l] and ff[l] < off[l]:
                self.state[l], self.last_change[l] = False, self.n
        ready = [p for p in self.pending if self.n - p[1] >= POST]
        for p in ready:
            self.pending.remove(p)
            self.features(*p)

    def features(self, leg, td_n):
        k0 = len(self.buf) - (self.n - td_n) - 1
        if k0 - PRE < 0:
            return
        w = list(self.buf)[k0 - PRE: k0 + POST]
        ff = np.array([s[3][leg] for s in w])
        knee = np.array([s[1][3 * leg + 2] for s in w])
        thigh = np.array([s[1][3 * leg + 1] for s in w])
        kdq = np.array([s[2][3 * leg + 2] for s in w])
        az = np.array([s[4] for s in w])
        stance = float(np.sum(ff > self.th[1][leg]) / 500.0)
        row = [self.condition, w[PRE][0], leg, ff.max(), np.max(np.diff(ff[PRE:PRE + 25])) * 500,
               knee.max(), knee[PRE + 30], thigh[PRE + 30], kdq.min(), az.max() - az.min(), stance]
        self.w.writerow(row)
        self.stats[leg].append(row[3:])
        if sum(len(v) for v in self.stats.values()) % 40 == 0:
            self.f.flush()
            for l in range(4):
                if self.stats[l]:
                    a = np.array(self.stats[l])
                    self.get_logger().info(f"[{self.condition}] leg{l} n={len(a)} ff_peak={a[:, 0].mean():.1f}"
                                           f" knee_tau60={a[:, 3].mean():.2f} accz_p2p={a[:, 6].mean():.2f}")


def main():
    rclpy.init()
    n = SignalCheck()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.f.close()
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
