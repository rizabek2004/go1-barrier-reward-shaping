"""The real Go1: go1_bridge (unitree_legged_sdk UDP) + policy_node.

  ros2 launch go1_policy robot.launch.py                                   # listen only (allow_motion:=false)
  ros2 launch go1_policy robot.launch.py allow_motion:=true policy:=trotdrbfposvel_s1 max_vx:=0.5

Before: the PC on 192.168.123.x (tools/setup_network.sh), the robot in low-level mode (remote: L2+A, L2+A, L2+B,
L1+L2+START), hung in a harness for the first runs. Remote: R2 stand up / start / stop, A sit, L2 or B e-stop."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bridge_cfg = os.path.join(get_package_share_directory("go1_bridge"), "config", "bridge.yaml")
    policy_cfg = os.path.join(get_package_share_directory("go1_policy"), "config", "policy.yaml")
    arg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument("allow_motion", default_value="false",
                              description="true lets the bridge apply stiffness (the robot moves)"),
        DeclareLaunchArgument("policy", default_value="trotdrbfposvel_s1"),
        DeclareLaunchArgument("max_vx", default_value="0.5"),
        DeclareLaunchArgument("max_vy", default_value="0.3"),
        DeclareLaunchArgument("max_wz", default_value="0.8"),
        DeclareLaunchArgument("robot_ip", default_value="192.168.123.10"),
        Node(package="go1_bridge", executable="go1_bridge_node", name="go1_bridge", output="screen",
             parameters=[bridge_cfg, {"allow_motion": arg("allow_motion"), "robot_ip": arg("robot_ip")}]),
        Node(package="go1_policy", executable="policy_node", name="go1_policy", output="screen",
             parameters=[policy_cfg, {"policy": arg("policy"), "max_vx": arg("max_vx"), "max_vy": arg("max_vy"),
                                      "max_wz": arg("max_wz")}]),
    ])
