#!/usr/bin/env python3
"""
YAX F1TENTH Teleop Launch File
Yonsei Autonomous eXperience

Launches teleoperation components:
- Joy node (joystick driver)
- Teleop node (command conversion)

Usage:
    ros2 launch yax_bringup teleop.launch.py
    ros2 launch yax_bringup teleop.launch.py joy_dev:=/dev/input/js1

Joystick Controls (default for Logitech F710):
    - Left Stick Y: Throttle (forward/reverse)
    - Right Stick X: Steering (left/right)
    - RB (Right Bumper): Enable driving (deadman switch)
    - LB (Left Bumper): Turbo mode (1.5x speed)
"""

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Get package directories
    yax_bringup_share = get_package_share_directory("yax_bringup")

    # Declare launch arguments
    joy_dev_arg = DeclareLaunchArgument(
        "joy_dev", default_value="/dev/input/js0", description="Joystick device path"
    )

    max_speed_arg = DeclareLaunchArgument(
        "max_speed", default_value="2.0", description="Maximum speed in m/s"
    )

    max_steering_arg = DeclareLaunchArgument(
        "max_steering_angle",
        default_value="0.35",
        description="Maximum steering angle in radians",
    )

    vehicle_params_arg = DeclareLaunchArgument(
        "vehicle_params_file",
        default_value=os.path.join(yax_bringup_share, "config", "vehicle_params.yaml"),
        description="Path to vehicle parameters file",
    )

    # Get launch configurations
    joy_dev = LaunchConfiguration("joy_dev")
    max_speed = LaunchConfiguration("max_speed")
    max_steering = LaunchConfiguration("max_steering_angle")
    vehicle_params = LaunchConfiguration("vehicle_params_file")

    # Joy node (joystick driver)
    joy_node = Node(
        package="joy",
        executable="joy_node",
        name="joy_node",
        parameters=[
            {
                "device_id": 0,
                "device_name": "",
                "deadzone": 0.1,
                "autorepeat_rate": 20.0,
                "sticky_buttons": False,
                "coalesce_interval_ms": 1,
            }
        ],
        remappings=[
            ("/joy", "/joy"),
        ],
        output="screen",
    )

    # Teleop node
    teleop_node = Node(
        package="yax_control",
        executable="teleop_node",
        name="teleop_node",
        parameters=[
            vehicle_params,
            {
                "max_speed": max_speed,
                "max_steering_angle": max_steering,
                "axis_linear": 1,  # Left stick Y
                "axis_angular": 3,  # Right stick X
                "button_enable": 5,  # RB
                "button_turbo": 4,  # LB
                "turbo_factor": 1.5,
                "deadzone": 0.1,
                "invert_steering": False,
                "invert_throttle": False,
            },
        ],
        output="screen",
    )

    return LaunchDescription(
        [
            # Arguments
            joy_dev_arg,
            max_speed_arg,
            max_steering_arg,
            vehicle_params_arg,
            # Nodes
            joy_node,
            teleop_node,
        ]
    )
