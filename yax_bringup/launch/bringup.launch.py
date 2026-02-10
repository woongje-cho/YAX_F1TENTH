#!/usr/bin/env python3
"""
YAX F1TENTH Full Bringup Launch File
Yonsei Autonomous eXperience

Launches all core components for the F1TENTH vehicle:
- Sensors (LiDAR, Camera, VESC)
- Control nodes (Safety, Mux)
- Static transforms

Usage:
    ros2 launch yax_bringup bringup.launch.py
    ros2 launch yax_bringup bringup.launch.py use_sim:=true
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Get package directories
    yax_bringup_share = get_package_share_directory("yax_bringup")
    yax_drivers_share = get_package_share_directory("yax_drivers")

    # Declare launch arguments
    use_sim_arg = DeclareLaunchArgument(
        "use_sim",
        default_value="false",
        description="Use simulation instead of real hardware",
    )

    vehicle_params_arg = DeclareLaunchArgument(
        "vehicle_params_file",
        default_value=os.path.join(yax_bringup_share, "config", "vehicle_params.yaml"),
        description="Path to vehicle parameters file",
    )

    lidar_params_arg = DeclareLaunchArgument(
        "lidar_params_file",
        default_value=os.path.join(yax_drivers_share, "config", "lidar_params.yaml"),
        description="Path to LiDAR parameters file",
    )

    vesc_params_arg = DeclareLaunchArgument(
        "vesc_params_file",
        default_value=os.path.join(yax_drivers_share, "config", "vesc_params.yaml"),
        description="Path to VESC parameters file",
    )

    # Get launch configurations
    use_sim = LaunchConfiguration("use_sim")
    vehicle_params = LaunchConfiguration("vehicle_params_file")
    lidar_params = LaunchConfiguration("lidar_params_file")
    vesc_params = LaunchConfiguration("vesc_params_file")

    # Include sensors launch (LiDAR, Camera)
    sensors_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [os.path.join(yax_bringup_share, "launch", "sensors.launch.py")]
        ),
        launch_arguments={
            "use_sim": use_sim,
            "lidar_params_file": lidar_params,
        }.items(),
        condition=UnlessCondition(use_sim),
    )

    # VESC driver node (real hardware only)
    vesc_driver_node = Node(
        package="vesc_driver",
        executable="vesc_driver_node",
        name="vesc_driver",
        parameters=[vesc_params],
        output="screen",
        condition=UnlessCondition(use_sim),
    )

    # VESC to Ackermann node
    vesc_ackermann_node = Node(
        package="vesc_ackermann",
        executable="vesc_to_odom_node",
        name="vesc_to_odom",
        parameters=[vesc_params],
        output="screen",
        condition=UnlessCondition(use_sim),
    )

    vesc_ackermann_cmd_node = Node(
        package="vesc_ackermann",
        executable="ackermann_to_vesc_node",
        name="ackermann_to_vesc",
        parameters=[vesc_params],
        remappings=[("/ackermann_cmd", "/drive")],
        output="screen",
        condition=UnlessCondition(use_sim),
    )

    # Safety node
    safety_node = Node(
        package="yax_control",
        executable="safety_node",
        name="safety_node",
        parameters=[vehicle_params],
        output="screen",
    )

    # Mux node
    mux_node = Node(
        package="yax_control",
        executable="mux_node",
        name="mux_node",
        parameters=[vehicle_params],
        output="screen",
    )

    # Static transforms
    # base_link to laser
    base_to_laser_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="base_to_laser_tf",
        arguments=["0.27", "0", "0.12", "0", "0", "0", "base_link", "laser"],
    )

    # base_link to camera_link
    base_to_camera_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="base_to_camera_tf",
        arguments=["0.25", "0", "0.15", "0", "0", "0", "base_link", "camera_link"],
    )

    return LaunchDescription(
        [
            # Arguments
            use_sim_arg,
            vehicle_params_arg,
            lidar_params_arg,
            vesc_params_arg,
            # Sensors
            sensors_launch,
            # VESC
            vesc_driver_node,
            vesc_ackermann_node,
            vesc_ackermann_cmd_node,
            # Control
            safety_node,
            mux_node,
            # Transforms
            base_to_laser_tf,
            base_to_camera_tf,
        ]
    )
