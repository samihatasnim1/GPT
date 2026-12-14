"""Record one trial: rosbag (all signals) + trial_runner.

    ros2 launch go2_footstep_logger record_trial.launch.py speed:=0.3 y_offset:=0.0 trial:=L01_v0.3_y0
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, RegisterEventHandler, EmitEvent
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration as LC, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    runner = Node(package="go2_footstep_logger", executable="trial_runner", output="screen",
                  parameters=[{"speed": LC("speed"), "distance": LC("distance"), "y_offset": LC("y_offset")}])
    bag = ExecuteProcess(cmd=["ros2", "bag", "record", "-s", "mcap", "-o", PathJoinSubstitution([LC("bag_dir"), LC("trial")]),
                              "/lowstate", "/sportmodestate", "/utlidar/cloud", "/utlidar/imu", "/odom_lio",
                              "/footstep/trial_event", "/tf", "/tf_static"], output="screen")
    return LaunchDescription([
        DeclareLaunchArgument("speed", default_value="0.3"),
        DeclareLaunchArgument("distance", default_value="8.0"),
        DeclareLaunchArgument("y_offset", default_value="0.0"),
        DeclareLaunchArgument("trial", default_value="trial"),
        DeclareLaunchArgument("bag_dir", default_value="bags"),
        bag, runner,
        # stop recording 2 s after the runner exits
        RegisterEventHandler(OnProcessExit(target_action=runner, on_exit=[EmitEvent(event=Shutdown(reason="trial done"))])),
    ])
