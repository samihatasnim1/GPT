"""Go2 constants shared by the nodes.

!! Verify on YOUR robot/firmware before the first trial (ros2 topic list / ros2 interface show):
   - topic names below are the ones published by Go2 firmware with unitree_ros2
   - Unitree's motor and foot order is FR, FL, RR, RL (index 0..3); the analysis code uses
     FL, FR, RL, RR, so we re-order here once, in one place.
"""
import numpy as np

TOPIC_LOWSTATE = "/lowstate"                 # unitree_go/msg/LowState, ~500 Hz
TOPIC_SPORTSTATE = "/sportmodestate"         # unitree_go/msg/SportModeState (body pose/vel, foot pos)
TOPIC_LIDAR = "/utlidar/cloud"               # sensor_msgs/PointCloud2 (L1 LiDAR)
TOPIC_LIDAR_IMU = "/utlidar/imu"             # sensor_msgs/Imu
TOPIC_ODOM = "/odom_lio"                     # nav_msgs/Odometry from FAST-LIO2/Point-LIO (set in your LIO launch)
TOPIC_SPORT_REQ = "/api/sport/request"       # unitree_api/msg/Request

SPORT_API_MOVE = 1008                        # SportClient::Move(vx, vy, vyaw)
SPORT_API_STOPMOVE = 1003
SPORT_API_BALANCESTAND = 1002

UNITREE_LEG_ORDER = ["FR", "FL", "RR", "RL"]
ANALYSIS_LEG_ORDER = ["FL", "FR", "RL", "RR"]
# analysis leg i  <- unitree leg LEG_MAP[i]
LEG_MAP = [UNITREE_LEG_ORDER.index(n) for n in ANALYSIS_LEG_ORDER]
# 12 joint indices in analysis order (hip, thigh, calf per leg)
JOINT_MAP = np.array([3 * u + j for u in LEG_MAP for j in range(3)])

# Output-side torque constants used only to express tau_est as an equivalent current.
# Go2 LowState has NO per-motor current field: tau_est is itself computed from motor current.
KT = np.array([0.63, 0.63, 0.95] * 4)
