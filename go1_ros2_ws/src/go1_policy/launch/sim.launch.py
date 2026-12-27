"""The MuJoCo stand-in instead of the robot: sim_bridge + policy_node, same topics and messages.

  ros2 launch go1_policy sim.launch.py                      # viewer; drive it with: ros2 run go1_policy keyboard_remote
  ros2 launch go1_policy sim.launch.py scenario:=true viewer:=false   # scripted end-to-end check, exits with its result
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    policy_cfg = os.path.join(get_package_share_directory("go1_policy"), "config", "policy.yaml")
    arg = LaunchConfiguration
    scenario = Node(package="go1_policy", executable="sim_scenario", name="go1_sim_scenario", output="screen",
                    parameters=[{"max_vx": arg("max_vx"), "max_vy": arg("max_vy"), "max_wz": arg("max_wz")}],
                    condition=IfCondition(arg("scenario")))
    return LaunchDescription([
        DeclareLaunchArgument("policy", default_value="trotdrbfposvel_s1"),
        DeclareLaunchArgument("viewer", default_value="true"),
        DeclareLaunchArgument("scenario", default_value="false"),
        DeclareLaunchArgument("max_vx", default_value="0.5"),
        DeclareLaunchArgument("max_vy", default_value="0.3"),
        DeclareLaunchArgument("max_wz", default_value="0.8"),
        DeclareLaunchArgument("action_delay_ms", default_value="0.0",
                              description="extra actuation delay in the stand-in (the policies trained with 30 ms)"),
        DeclareLaunchArgument("joint_damping", default_value="0.1"),
        Node(package="go1_policy", executable="sim_bridge", name="go1_sim_bridge", output="screen",
             parameters=[{"viewer": arg("viewer"), "action_delay_ms": arg("action_delay_ms"),
                          "joint_damping": arg("joint_damping")}]),
        Node(package="go1_policy", executable="policy_node", name="go1_policy", output="screen",
             parameters=[policy_cfg, {"policy": arg("policy"), "max_vx": arg("max_vx"), "max_vy": arg("max_vy"),
                                      "max_wz": arg("max_wz"), "log_dir": "~/go1_logs/sim"}]),
        scenario,
        RegisterEventHandler(OnProcessExit(target_action=scenario, on_exit=[EmitEvent(event=Shutdown())])),
    ])
