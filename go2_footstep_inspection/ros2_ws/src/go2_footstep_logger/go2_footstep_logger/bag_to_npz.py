"""Convert a recorded Go2 trial (rosbag2, mcap or sqlite3) to the .npz format used by ml/footsteps.py.

    ros2 run go2_footstep_logger bag_to_npz BAG_DIR OUT.npz --lane config/lane_layout.yaml \
        --speed 0.3 --y-offset 0.0 [--odom-topic /odom_lio]

Pose source: the LIO odometry topic if present in the bag, otherwise /sportmodestate
(leg-inertial, drifts more). Foot positions = pose (+) foot_position_body from /sportmodestate.
Positions are expressed in the LANE frame: origin and heading = the robot pose at trial start,
plus the start-mark offset given in the lane YAML. Labels come from the void footprints in that YAML.
"""
import argparse
import json
import math

import numpy as np
import yaml
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import rosbag2_py

from .go2_defs import JOINT_MAP, KT, LEG_MAP, TOPIC_LOWSTATE, TOPIC_SPORTSTATE


def read_bag(path, topics):
    storage = "mcap" if any(p.endswith(".mcap") for p in __import__("os").listdir(path)) else "sqlite3"
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
           rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
    types = {t.name: t.type for t in r.get_all_topics_and_types()}
    out = {t: [] for t in topics if t in types}
    while r.has_next():
        topic, data, t_ns = r.read_next()
        if topic in out:
            out[topic].append((t_ns * 1e-9, deserialize_message(data, get_message(types[topic]))))
    return out


def quat_yaw(w, x, y, z):
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bag")
    ap.add_argument("out")
    ap.add_argument("--lane", required=True, help="lane layout YAML with void footprints")
    ap.add_argument("--speed", type=float, required=True)
    ap.add_argument("--y-offset", type=float, default=0.0)
    ap.add_argument("--odom-topic", default="/odom_lio")
    a = ap.parse_args()

    msgs = read_bag(a.bag, [TOPIC_LOWSTATE, TOPIC_SPORTSTATE, a.odom_topic])
    low = msgs[TOPIC_LOWSTATE]
    if not low:
        raise SystemExit("no /lowstate in bag")
    t = np.array([m[0] for m in low])
    ms = [m[1] for m in low]
    tau_u = np.array([[ms_.motor_state[j].tau_est for j in range(12)] for ms_ in ms])
    q_u = np.array([[ms_.motor_state[j].q for j in range(12)] for ms_ in ms])
    dq_u = np.array([[ms_.motor_state[j].dq for j in range(12)] for ms_ in ms])
    ff_u = np.array([list(ms_.foot_force) for ms_ in ms], dtype=float)
    acc = np.array([list(ms_.imu_state.accelerometer) for ms_ in ms])
    gyro = np.array([list(ms_.imu_state.gyroscope) for ms_ in ms])
    temp = np.array([[ms_.motor_state[j].temperature for j in range(12)] for ms_ in ms])[:, JOINT_MAP]
    tau, q, dq = tau_u[:, JOINT_MAP], q_u[:, JOINT_MAP], dq_u[:, JOINT_MAP]
    ff = ff_u[:, LEG_MAP]
    cur = tau / KT     # Go2 publishes no per-motor current: equivalent current from tau_est

    # ---- resample everything onto a uniform 500 Hz clock (DDS delivery jitters) ----
    tu = np.arange(t[0], t[-1], 1 / 500.0)

    def rs(x):
        x = np.asarray(x, float)
        return np.stack([np.interp(tu, t, x[:, i]) for i in range(x.shape[1])], 1)
    tau, cur, q, dq, ff, acc, gyro, temp = map(rs, (tau, cur, q, dq, ff, acc, gyro, temp))

    # ---- pose ----
    sport = msgs.get(TOPIC_SPORTSTATE, [])
    ts = np.array([m[0] for m in sport])
    fpb = np.array([list(m[1].foot_position_body) for m in sport]).reshape(-1, 4, 3)[:, LEG_MAP]
    odom = msgs.get(a.odom_topic, [])
    if odom:
        to = np.array([m[0] for m in odom])
        P = np.array([[m[1].pose.pose.position.x, m[1].pose.pose.position.y, m[1].pose.pose.position.z] for m in odom])
        Y = np.array([quat_yaw(m[1].pose.pose.orientation.w, m[1].pose.pose.orientation.x,
                               m[1].pose.pose.orientation.y, m[1].pose.pose.orientation.z) for m in odom])
        src = a.odom_topic
    else:
        to = ts
        P = np.array([list(m[1].position) for m in sport])
        Y = np.array([quat_yaw(*m[1].imu_state.quaternion) for m in sport])
        src = TOPIC_SPORTSTATE
    Yu = np.unwrap(Y)
    px, py, yaw = (np.interp(tu, to, P[:, 0]), np.interp(tu, to, P[:, 1]), np.interp(tu, to, Yu))
    fb = np.stack([np.stack([np.interp(tu, ts, fpb[:, l, k]) for k in range(3)], 1) for l in range(4)], 1)

    lane = yaml.safe_load(open(a.lane))
    sx, sy = lane["start_mark"]["x"], lane["start_mark"]["y"]
    x0, y0, yaw0 = px[0], py[0], yaw[0]
    c0, s0 = math.cos(yaw0), math.sin(yaw0)
    lx = sx + c0 * (px - x0) + s0 * (py - y0)
    ly = sy - s0 * (px - x0) + c0 * (py - y0)
    lyaw = yaw - yaw0
    est_foot = np.zeros((len(tu), 4, 2))
    for l in range(4):
        bx, by = fb[:, l, 0], fb[:, l, 1]
        est_foot[:, l, 0] = lx + np.cos(lyaw) * bx - np.sin(lyaw) * by
        est_foot[:, l, 1] = ly + np.sin(lyaw) * bx + np.cos(lyaw) * by

    defects = [dict(cx=d["cx"], cy=d["cy"], size=d["size"], depth=d["depth"], k_raw=d.get("k_est", 0.0))
               for d in lane.get("voids", [])]
    meta = dict(regime="real", lam=None, layout_seed=lane.get("layout_id", 0), speed=a.speed, y_offset=a.y_offset,
                fell=False, layout=dict(defects=defects), pose_source=src, bag=a.bag)
    np.savez_compressed(a.out, meta=json.dumps(meta), t=tu, tau=tau, cur=cur, q=q, dq=dq, ff=ff, acc=acc,
                        gyro=gyro, motor_temp=temp, base_xyz=np.stack([lx, ly, np.zeros_like(lx)], 1),
                        est_xy=np.stack([lx, ly], 1), est_foot_xy=est_foot)
    print(f"wrote {a.out}: {len(tu)} samples ({len(tu) / 500:.1f} s), pose from {src}, "
          f"lowstate mean rate {len(t) / (t[-1] - t[0]):.0f} Hz")


if __name__ == "__main__":
    main()
