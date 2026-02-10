#!/usr/bin/env python3
"""
YAX F1TENTH Autonomy Launch File
Yonsei Autonomous eXperience

Launches autonomous driving components.
Select the algorithm using the 'algorithm' argument.

Available algorithms:
    - wall_follow: Follow the right wall at a fixed distance
    - gap_follow: Follow the largest gap (reactive obstacle avoidance)
    - pure_pursuit: Track a predefined waypoint path
    - stanley: Stanley controller for path tracking
    - e2e: End-to-end neural network inference

Usage:
    ros2 launch yax_bringup autonomy.launch.py algorithm:=wall_follow
    ros2 launch yax_bringup autonomy.launch.py algorithm:=gap_follow
    ros2 launch yax_bringup autonomy.launch.py algorithm:=pure_pursuit waypoints_file:=/path/to/waypoints.csv
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Get package directories
    yax_bringup_share = get_package_share_directory("yax_bringup")
    yax_autonomy_share = get_package_share_directory("yax_autonomy")
    yax_ml_share = get_package_share_directory("yax_ml")

    # Declare launch arguments
    algorithm_arg = DeclareLaunchArgument(
        "algorithm",
        default_value="wall_follow",
        description="Autonomy algorithm: wall_follow, gap_follow, pure_pursuit, stanley, e2e",
    )

    max_speed_arg = DeclareLaunchArgument(
        "max_speed", default_value="2.0", description="Maximum autonomous speed in m/s"
    )

    waypoints_file_arg = DeclareLaunchArgument(
        "waypoints_file",
        default_value="",
        description="Path to waypoints CSV file (for pure_pursuit/stanley)",
    )

    model_path_arg = DeclareLaunchArgument(
        "model_path", default_value="", description="Path to TensorRT model (for e2e)"
    )

    vehicle_params_arg = DeclareLaunchArgument(
        "vehicle_params_file",
        default_value=os.path.join(yax_bringup_share, "config", "vehicle_params.yaml"),
        description="Path to vehicle parameters file",
    )

    # Get launch configurations
    algorithm = LaunchConfiguration("algorithm")
    max_speed = LaunchConfiguration("max_speed")
    waypoints_file = LaunchConfiguration("waypoints_file")
    model_path = LaunchConfiguration("model_path")
    vehicle_params = LaunchConfiguration("vehicle_params_file")

    # Wall Follow Node
    wall_follow_node = Node(
        package="yax_autonomy",
        executable="wall_follow_node",
        name="wall_follow_node",
        parameters=[
            vehicle_params,
            {
                "desired_distance": 0.8,
                "lookahead_distance": 1.5,
                "max_speed": max_speed,
                "kp": 1.0,
                "kd": 0.1,
                "follow_side": "right",
            },
        ],
        remappings=[
            ("/drive_cmd", "/autonomy_cmd"),
        ],
        output="screen",
        condition=LaunchConfigurationEquals("algorithm", "wall_follow"),
    )

    # Gap Follow Node
    gap_follow_node = Node(
        package="yax_autonomy",
        executable="gap_follow_node",
        name="gap_follow_node",
        parameters=[
            vehicle_params,
            {
                "max_speed": max_speed,
                "disparity_threshold": 0.3,
                "safe_distance": 0.5,
                "bubble_radius": 0.3,
            },
        ],
        remappings=[
            ("/drive_cmd", "/autonomy_cmd"),
        ],
        output="screen",
        condition=LaunchConfigurationEquals("algorithm", "gap_follow"),
    )

    # Pure Pursuit Node
    pure_pursuit_node = Node(
        package="yax_autonomy",
        executable="pure_pursuit_node",
        name="pure_pursuit_node",
        parameters=[
            vehicle_params,
            {
                "max_speed": max_speed,
                "lookahead_distance": 1.0,
                "waypoints_file": waypoints_file,
            },
        ],
        remappings=[
            ("/drive_cmd", "/autonomy_cmd"),
        ],
        output="screen",
        condition=LaunchConfigurationEquals("algorithm", "pure_pursuit"),
    )

    # Stanley Controller Node
    stanley_node = Node(
        package="yax_autonomy",
        executable="stanley_node",
        name="stanley_node",
        parameters=[
            vehicle_params,
            {
                "max_speed": max_speed,
                "k_gain": 0.5,
                "k_soft": 1.0,
                "waypoints_file": waypoints_file,
            },
        ],
        remappings=[
            ("/drive_cmd", "/autonomy_cmd"),
        ],
        output="screen",
        condition=LaunchConfigurationEquals("algorithm", "stanley"),
    )

    # E2E Inference Node
    e2e_node = Node(
        package="yax_ml",
        executable="inference_node",
        name="inference_node",
        parameters=[
            vehicle_params,
            {
                "model_path": model_path,
                "max_speed": max_speed,
                "use_tensorrt": True,
            },
        ],
        remappings=[
            ("/drive_cmd", "/autonomy_cmd"),
        ],
        output="screen",
        condition=LaunchConfigurationEquals("algorithm", "e2e"),
    )

    return LaunchDescription(
        [
            # Arguments
            algorithm_arg,
            max_speed_arg,
            waypoints_file_arg,
            model_path_arg,
            vehicle_params_arg,
            # Algorithm nodes (only one will run based on condition)
            wall_follow_node,
            gap_follow_node,
            pure_pursuit_node,
            stanley_node,
            e2e_node,
        ]
    )
