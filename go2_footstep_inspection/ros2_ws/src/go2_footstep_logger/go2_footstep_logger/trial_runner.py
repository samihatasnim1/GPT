"""Walk the Go2 straight along an inspection lane at a constant speed, then stop.

Uses the high-level Sport API (the robot's own locomotion controller stays in charge),
so it works without low-level control. Heading and lateral offset are held with a
simple P-controller on the pose from /sportmodestate (or a LIO odometry topic).

    ros2 run go2_footstep_logger trial_runner --ros-args -p speed:=0.3 -p distance:=8.0 -p y_offset:=0.0

Safety: aborts (StopMove) on excessive roll/pitch, timeout, or any message on /footstep/estop.
Always have the Unitree remote in hand: its emergency damp overrides everything.
"""
import json
import math
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Empty, String
from unitree_api.msg import Request
from unitree_go.msg import SportModeState

from .go2_defs import TOPIC_SPORT_REQ, TOPIC_SPORTSTATE, SPORT_API_MOVE, SPORT_API_STOPMOVE


def yaw_from_quat(q):  # q = [w, x, y, z] (Unitree order)
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class TrialRunner(Node):
    def __init__(self):
        super().__init__("trial_runner")
        self.speed = self.declare_parameter("speed", 0.3).value
        self.distance = self.declare_parameter("distance", 8.0).value
        self.y_offset = self.declare_parameter("y_offset", 0.0).value
        self.max_tilt = math.radians(self.declare_parameter("max_tilt_deg", 20.0).value)
        self.ramp = self.declare_parameter("ramp_s", 1.0).value
        self.pub = self.create_publisher(Request, TOPIC_SPORT_REQ, 10)
        self.evt = self.create_publisher(String, "/footstep/trial_event", 10)
        self.create_subscription(SportModeState, TOPIC_SPORTSTATE, self.on_state, 10)
        self.create_subscription(Empty, "/footstep/estop", lambda _: self.abort("estop topic"), 10)
        self.start_pose = None
        self.state = None
        self.t_start = None
        self.done = False
        self.timeout = self.distance / max(self.speed, 0.05) * 2.0 + 10.0
        self.timer = self.create_timer(0.05, self.tick)   # 20 Hz command stream
        self.get_logger().info(f"trial: v={self.speed} m/s, d={self.distance} m, y_offset={self.y_offset} m")

    def on_state(self, msg):
        self.state = msg

    def send(self, api_id, param=None):
        r = Request()
        r.header.identity.id = int(time.time() * 1e6) % (2 ** 31)
        r.header.identity.api_id = api_id
        r.parameter = json.dumps(param) if param is not None else ""
        self.pub.publish(r)

    def abort(self, why):
        if not self.done:
            self.get_logger().error(f"ABORT: {why}")
            self.evt.publish(String(data=f"abort:{why}"))
        self.finish()

    def finish(self):
        for _ in range(5):
            self.send(SPORT_API_STOPMOVE)
        if not self.done:
            self.evt.publish(String(data="end"))
        self.done = True

    def tick(self):
        if self.done or self.state is None:
            return
        s = self.state
        x, y = s.position[0], s.position[1]
        yaw = yaw_from_quat(s.imu_state.quaternion)
        roll, pitch = s.imu_state.rpy[0], s.imu_state.rpy[1]
        if self.start_pose is None:
            self.start_pose = (x, y, yaw)
            self.t_start = time.time()
            self.evt.publish(String(data=f"start:{json.dumps(dict(speed=self.speed, y_offset=self.y_offset))}"))
            return
        x0, y0, yaw0 = self.start_pose
        # position in lane frame (x along the start heading)
        dx, dy = x - x0, y - y0
        lx = math.cos(yaw0) * dx + math.sin(yaw0) * dy
        ly = -math.sin(yaw0) * dx + math.cos(yaw0) * dy
        if abs(roll) > self.max_tilt or abs(pitch) > self.max_tilt:
            return self.abort(f"tilt roll={roll:.2f} pitch={pitch:.2f}")
        if time.time() - self.t_start > self.timeout:
            return self.abort("timeout")
        if lx >= self.distance:
            self.get_logger().info(f"reached {lx:.2f} m")
            return self.finish()
        ramp = min(1.0, (time.time() - self.t_start) / self.ramp)
        yaw_err = math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))
        vy = max(-0.15, min(0.15, -1.0 * (ly - self.y_offset)))
        vyaw = max(-0.3, min(0.3, -1.5 * yaw_err))
        self.send(SPORT_API_MOVE, {"x": self.speed * ramp, "y": vy, "z": vyaw})


def main():
    rclpy.init()
    n = TrialRunner()
    try:
        while rclpy.ok() and not n.done:
            rclpy.spin_once(n, timeout_sec=0.1)
    except KeyboardInterrupt:
        n.abort("ctrl-c")
    finally:
        n.finish()
        rclpy.spin_once(n, timeout_sec=0.2)
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
