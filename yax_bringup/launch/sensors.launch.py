#!/usr/bin/env python3
"""
YAX F1TENTH Sensors Launch File
Yonsei Autonomous eXperience

Launches sensor drivers:
- Hokuyo UST-10LX LiDAR (via urg_node2)
- Intel RealSense D435 Camera (via realsense2_camera)

Usage:
    ros2 launch yax_bringup sensors.launch.py
    ros2 launch yax_bringup sensors.launch.py enable_camera:=false
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Get package directories
    yax_drivers_share = get_package_share_directory("yax_drivers")

    # Declare launch arguments
    use_sim_arg = DeclareLaunchArgument(
        "use_sim",
        default_value="false",
        description="Use simulation instead of real hardware",
    )

    enable_lidar_arg = DeclareLaunchArgument(
        "enable_lidar", default_value="true", description="Enable LiDAR sensor"
    )

    enable_camera_arg = DeclareLaunchArgument(
        "enable_camera", default_value="true", description="Enable RealSense camera"
    )

    lidar_params_arg = DeclareLaunchArgument(
        "lidar_params_file",
        default_value=os.path.join(yax_drivers_share, "config", "lidar_params.yaml"),
        description="Path to LiDAR parameters file",
    )

    camera_params_arg = DeclareLaunchArgument(
        "camera_params_file",
        default_value=os.path.join(yax_drivers_share, "config", "camera_params.yaml"),
        description="Path to camera parameters file",
    )

    # Get launch configurations
    use_sim = LaunchConfiguration("use_sim")
    enable_lidar = LaunchConfiguration("enable_lidar")
    enable_camera = LaunchConfiguration("enable_camera")
    lidar_params = LaunchConfiguration("lidar_params_file")
    camera_params = LaunchConfiguration("camera_params_file")

    # Hokuyo UST-10LX LiDAR (urg_node2)
    lidar_node = Node(
        package="urg_node2",
        executable="urg_node2",
        name="urg_node",
        parameters=[lidar_params],
        output="screen",
        condition=IfCondition(enable_lidar),
    )

    # Intel RealSense D435 Camera
    camera_node = Node(
        package="realsense2_camera",
        executable="realsense2_camera_node",
        name="camera",
        namespace="camera",
        parameters=[camera_params],
        output="screen",
        condition=IfCondition(enable_camera),
    )

    # LiDAR processor node
    lidar_processor_node = Node(
        package="yax_perception",
        executable="lidar_processor_node",
        name="lidar_processor",
        parameters=[lidar_params],
        output="screen",
        condition=IfCondition(enable_lidar),
    )

    # Camera processor node
    camera_processor_node = Node(
        package="yax_perception",
        executable="camera_processor_node",
        name="camera_processor",
        parameters=[camera_params],
        output="screen",
        condition=IfCondition(enable_camera),
    )

    return LaunchDescription(
        [
            # Arguments
            use_sim_arg,
            enable_lidar_arg,
            enable_camera_arg,
            lidar_params_arg,
            camera_params_arg,
            # Sensor drivers
            lidar_node,
            camera_node,
            # Processor nodes
            lidar_processor_node,
            camera_processor_node,
        ]
    )
