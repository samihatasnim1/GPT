"""Online footstep classification + defect map on the robot (or on a laptop on the robot's network).

Loads a TorchScript model exported by ml/export_model.py (model.pt + norm.npz) and, for every
detected footstep, publishes:
  /footstep/prob     visualization_msgs/Marker (sphere at the foot, colour = defect probability)
  /footstep/map      nav_msgs/OccupancyGrid  (0..100 = fused defect probability, -1 = not observed)

    ros2 run go2_footstep_logger online_detector --ros-args -p model:=model.pt -p norm:=norm.npz -p speed:=0.3

NOTE: a model trained only in simulation will NOT transfer to the real Go2 as-is (different
contact physics, sensor scales, controller). Fine-tune / retrain on real Stage-2 data first.
"""
import time
from collections import deque

import numpy as np
import rclpy
import torch
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from unitree_go.msg import LowState, SportModeState
from visualization_msgs.msg import Marker

from .go2_defs import JOINT_MAP, KT, LEG_MAP, TOPIC_LOWSTATE, TOPIC_SPORTSTATE

PRE, POST = 20, 80
CELL, SIGMA = 0.025, 0.03


class OnlineDetector(Node):
    def __init__(self):
        super().__init__("online_detector")
        self.model = torch.jit.load(self.declare_parameter("model", "model.pt").value).eval()
        nz = np.load(self.declare_parameter("norm", "norm.npz").value)
        self.mu, self.sd = nz["mu"], nz["sd"]
        self.speed = self.declare_parameter("speed", 0.3).value
        self.thr = float(nz["thr"]) if "thr" in nz else 0.5
        self.frame = self.declare_parameter("frame", "odom").value
        L, W = self.declare_parameter("map_len", 10.0).value, self.declare_parameter("map_width", 2.0).value
        self.nx, self.ny = int(L / CELL), int(W / CELL)
        self.ox, self.oy = -1.0, -W / 2
        self.Wm = np.zeros((self.nx, self.ny))
        self.WP = np.zeros_like(self.Wm)
        self.buf = deque(maxlen=1500)
        self.pose = None
        self.calib, self.th = [], None
        self.state, self.last, self.pending, self.n = [False] * 4, [0] * 4, [], 0
        self.pub_m = self.create_publisher(Marker, "/footstep/prob", 50)
        self.pub_g = self.create_publisher(OccupancyGrid, "/footstep/map", 2)
        self.create_subscription(SportModeState, TOPIC_SPORTSTATE, self.on_sport, 20)
        self.create_subscription(LowState, TOPIC_LOWSTATE, self.on_low, 50)
        self.create_timer(1.0, self.publish_map)

    def on_sport(self, m):
        self.pose = m

    def on_low(self, m):
        tau = np.array([m.motor_state[j].tau_est for j in range(12)])[JOINT_MAP]
        q = np.array([m.motor_state[j].q for j in range(12)])[JOINT_MAP]
        dq = np.array([m.motor_state[j].dq for j in range(12)])[JOINT_MAP]
        ff = np.array(list(m.foot_force), float)[LEG_MAP]
        imu = np.r_[list(m.imu_state.accelerometer), list(m.imu_state.gyroscope)]
        foot_w = None
        if self.pose is not None:
            p = self.pose
            qw, qx, qy, qz = p.imu_state.quaternion
            yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            fb = np.array(list(p.foot_position_body)).reshape(4, 3)[LEG_MAP]
            c, s = np.cos(yaw), np.sin(yaw)
            foot_w = np.c_[p.position[0] + c * fb[:, 0] - s * fb[:, 1], p.position[1] + s * fb[:, 0] + c * fb[:, 1]]
        self.buf.append((tau, q, dq, ff, imu, foot_w))
        self.n += 1
        if self.th is None:
            self.calib.append(ff)
            if len(self.calib) > 4000:
                c = np.array(self.calib)
                lo, hi = np.percentile(c, 5, 0), np.percentile(c, 90, 0)
                self.th = (lo + 0.35 * (hi - lo), lo + 0.20 * (hi - lo))
            return
        on, off = self.th
        for l in range(4):
            if not self.state[l] and ff[l] > on[l] and self.n - self.last[l] > 25:
                self.state[l], self.last[l] = True, self.n
                self.pending.append((l, self.n))
            elif self.state[l] and ff[l] < off[l]:
                self.state[l], self.last[l] = False, self.n
        for p in [p for p in self.pending if self.n - p[1] >= POST]:
            self.pending.remove(p)
            self.classify(*p)

    def classify(self, leg, td_n):
        k0 = len(self.buf) - (self.n - td_n) - 1
        if k0 - PRE < 0:
            return
        w = list(self.buf)[k0 - PRE: k0 + POST]
        others = [k for k in range(4) if k != leg]
        j = slice(3 * leg, 3 * leg + 3)
        X = np.array([np.r_[s[0][j], s[0][j] / KT[j], s[2][j], s[1][j], s[3][leg], s[4], s[3][others]] for s in w])
        X = (X[None] - self.mu) / self.sd
        S = np.r_[np.eye(4)[leg], self.speed][None]
        with torch.no_grad():
            p = float(torch.sigmoid(self.model(torch.tensor(X, dtype=torch.float32), torch.tensor(S, dtype=torch.float32))))
        fw = w[min(PRE + 10, len(w) - 1)][5]
        if fw is None:
            return
        x, y = fw[leg]
        self.add_to_map(x, y, p)
        mk = Marker()
        mk.header.frame_id, mk.header.stamp = self.frame, self.get_clock().now().to_msg()
        mk.ns, mk.id, mk.type, mk.action = "footsteps", int(time.time() * 1000) % 2 ** 31, Marker.SPHERE, Marker.ADD
        mk.pose.position.x, mk.pose.position.y = float(x), float(y)
        mk.scale.x = mk.scale.y = mk.scale.z = 0.05
        mk.color.r, mk.color.g, mk.color.b, mk.color.a = p, 1 - p, 0.0, 0.9
        self.pub_m.publish(mk)

    def add_to_map(self, x, y, p):
        i, j = int((x - self.ox) / CELL), int((y - self.oy) / CELL)
        r = 4
        for a in range(max(i - r, 0), min(i + r + 1, self.nx)):
            for b in range(max(j - r, 0), min(j + r + 1, self.ny)):
                cx, cy = self.ox + (a + 0.5) * CELL, self.oy + (b + 0.5) * CELL
                wgt = np.exp(-0.5 * ((cx - x) ** 2 + (cy - y) ** 2) / SIGMA ** 2)
                self.Wm[a, b] += wgt
                self.WP[a, b] += wgt * p

    def publish_map(self):
        g = OccupancyGrid()
        g.header.frame_id, g.header.stamp = self.frame, self.get_clock().now().to_msg()
        g.info.resolution, g.info.width, g.info.height = CELL, self.nx, self.ny
        g.info.origin.position.x, g.info.origin.position.y = self.ox, self.oy
        sc = np.where(self.Wm > 0.5, self.WP / np.maximum(self.Wm, 1e-9) * 100, -1).astype(np.int8)
        g.data = sc.T.flatten().tolist()   # row-major, y rows
        self.pub_g.publish(g)


def main():
    rclpy.init()
    n = OnlineDetector()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
