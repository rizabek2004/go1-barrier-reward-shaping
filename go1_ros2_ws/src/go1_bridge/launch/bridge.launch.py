"""Go1 low-level bridge alone (for connection tests): ros2 launch go1_bridge bridge.launch.py [allow_motion:=true]."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cfg = os.path.join(get_package_share_directory("go1_bridge"), "config", "bridge.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("allow_motion", default_value="false",
                              description="true lets commands with stiffness move the robot"),
        DeclareLaunchArgument("robot_ip", default_value="192.168.123.10"),
        Node(package="go1_bridge", executable="go1_bridge_node", name="go1_bridge", output="screen",
             parameters=[cfg, {"allow_motion": LaunchConfiguration("allow_motion"),
                               "robot_ip": LaunchConfiguration("robot_ip")}]),
    ])
