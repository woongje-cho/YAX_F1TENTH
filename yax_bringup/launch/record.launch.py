#!/usr/bin/env python3
"""
YAX F1TENTH Data Recording Launch File
Yonsei Autonomous eXperience

Records sensor data and control commands to rosbag2 for:
- Dataset collection for ML training
- Debugging and analysis
- Replay and simulation

Topics recorded by default:
    - /scan (LiDAR)
    - /camera/color/image_raw (Camera)
    - /drive (Final drive commands)
    - /odom (Odometry)
    - /joy (Joystick inputs)
    - /tf, /tf_static (Transforms)

Usage:
    ros2 launch yax_bringup record.launch.py
    ros2 launch yax_bringup record.launch.py bag_name:=my_dataset
    ros2 launch yax_bringup record.launch.py record_depth:=true
"""

import os
from datetime import datetime
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Get package directories
    yax_data_share = get_package_share_directory("yax_data_collection")

    # Default bag directory
    default_bag_dir = os.path.join(os.path.expanduser("~"), "yax_bags")

    # Default bag name with timestamp
    default_bag_name = datetime.now().strftime("yax_%Y%m%d_%H%M%S")

    # Declare launch arguments
    bag_dir_arg = DeclareLaunchArgument(
        "bag_dir",
        default_value=default_bag_dir,
        description="Directory to save bag files",
    )

    bag_name_arg = DeclareLaunchArgument(
        "bag_name",
        default_value=default_bag_name,
        description="Name of the bag file (without extension)",
    )

    record_depth_arg = DeclareLaunchArgument(
        "record_depth",
        default_value="false",
        description="Record depth images (increases file size)",
    )

    record_all_arg = DeclareLaunchArgument(
        "record_all",
        default_value="false",
        description="Record all topics (warning: large files)",
    )

    compression_arg = DeclareLaunchArgument(
        "compression", default_value="zstd", description="Compression mode: none, zstd"
    )

    max_bag_size_arg = DeclareLaunchArgument(
        "max_bag_size",
        default_value="0",
        description="Maximum bag size in bytes (0 = unlimited)",
    )

    # Get launch configurations
    bag_dir = LaunchConfiguration("bag_dir")
    bag_name = LaunchConfiguration("bag_name")
    record_depth = LaunchConfiguration("record_depth")
    record_all = LaunchConfiguration("record_all")
    compression = LaunchConfiguration("compression")
    max_bag_size = LaunchConfiguration("max_bag_size")

    # Base topics to record
    base_topics = [
        "/scan",  # LiDAR
        "/camera/color/image_raw",  # Camera RGB
        "/drive",  # Final drive commands
        "/teleop_cmd",  # Teleop commands
        "/autonomy_cmd",  # Autonomy commands
        "/safety_cmd",  # Safety commands
        "/safety_status",  # Safety status
        "/mux_status",  # Mux status
        "/odom",  # Odometry
        "/joy",  # Joystick
        "/tf",  # Transforms
        "/tf_static",  # Static transforms
    ]

    # Depth topics (optional)
    depth_topics = [
        "/camera/depth/image_rect_raw",
        "/camera/aligned_depth_to_color/image_raw",
    ]

    # Build topic list
    topics_str = " ".join(base_topics)

    # Record specific topics
    record_cmd = ExecuteProcess(
        cmd=[
            "ros2",
            "bag",
            "record",
            "-o",
            [bag_dir, "/", bag_name],
            "--compression-mode",
            compression,
            "--max-bag-size",
            max_bag_size,
            "--storage",
            "sqlite3",
        ]
        + base_topics,
        output="screen",
        condition=IfCondition(
            PythonExpression(["not ", record_all, " and not ", record_depth])
        ),
    )

    # Record with depth
    record_with_depth_cmd = ExecuteProcess(
        cmd=[
            "ros2",
            "bag",
            "record",
            "-o",
            [bag_dir, "/", bag_name],
            "--compression-mode",
            compression,
            "--max-bag-size",
            max_bag_size,
            "--storage",
            "sqlite3",
        ]
        + base_topics
        + depth_topics,
        output="screen",
        condition=IfCondition(
            PythonExpression([record_depth, " and not ", record_all])
        ),
    )

    # Record all topics
    record_all_cmd = ExecuteProcess(
        cmd=[
            "ros2",
            "bag",
            "record",
            "-a",  # All topics
            "-o",
            [bag_dir, "/", bag_name],
            "--compression-mode",
            compression,
            "--max-bag-size",
            max_bag_size,
            "--storage",
            "sqlite3",
        ],
        output="screen",
        condition=IfCondition(record_all),
    )

    return LaunchDescription(
        [
            # Arguments
            bag_dir_arg,
            bag_name_arg,
            record_depth_arg,
            record_all_arg,
            compression_arg,
            max_bag_size_arg,
            # Recording commands (only one will execute based on conditions)
            record_cmd,
            record_with_depth_cmd,
            record_all_cmd,
        ]
    )
