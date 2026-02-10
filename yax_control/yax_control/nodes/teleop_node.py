#!/usr/bin/env python3
"""
Teleop Node - Joystick Teleoperation for YAX F1TENTH
Yonsei Autonomous eXperience

Converts joystick inputs to AckermannDriveStamped commands.
Supports Logitech F710, Xbox, and PS4 controllers.

Topics:
    Subscriptions:
        /joy (sensor_msgs/Joy): Joystick input
    Publications:
        /teleop_cmd (ackermann_msgs/AckermannDriveStamped): Teleop drive command

Parameters:
    max_speed (float): Maximum speed in m/s (default: 2.0)
    max_steering_angle (float): Maximum steering angle in rad (default: 0.35)
    axis_linear (int): Joystick axis for throttle (default: 1, left stick Y)
    axis_angular (int): Joystick axis for steering (default: 3, right stick X)
    deadzone (float): Joystick deadzone threshold (default: 0.1)
    button_enable (int): Button to enable driving (default: 5, RB)
    button_turbo (int): Button for turbo mode (default: 4, LB)
    turbo_factor (float): Speed multiplier for turbo mode (default: 1.5)
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from ackermann_msgs.msg import AckermannDriveStamped


class TeleopNode(Node):
    """Joystick teleoperation node for F1TENTH vehicle."""

    def __init__(self):
        super().__init__("teleop_node")

        # Declare parameters
        self.declare_parameter("max_speed", 2.0)
        self.declare_parameter("max_steering_angle", 0.35)
        self.declare_parameter("axis_linear", 1)  # Left stick Y
        self.declare_parameter("axis_angular", 3)  # Right stick X
        self.declare_parameter("deadzone", 0.1)
        self.declare_parameter("button_enable", 5)  # RB button
        self.declare_parameter("button_turbo", 4)  # LB button
        self.declare_parameter("turbo_factor", 1.5)
        self.declare_parameter("invert_steering", False)
        self.declare_parameter("invert_throttle", False)

        # Get parameters
        self.max_speed = self.get_parameter("max_speed").value
        self.max_steering = self.get_parameter("max_steering_angle").value
        self.axis_linear = self.get_parameter("axis_linear").value
        self.axis_angular = self.get_parameter("axis_angular").value
        self.deadzone = self.get_parameter("deadzone").value
        self.button_enable = self.get_parameter("button_enable").value
        self.button_turbo = self.get_parameter("button_turbo").value
        self.turbo_factor = self.get_parameter("turbo_factor").value
        self.invert_steering = self.get_parameter("invert_steering").value
        self.invert_throttle = self.get_parameter("invert_throttle").value

        # Publisher
        self.drive_pub = self.create_publisher(AckermannDriveStamped, "/teleop_cmd", 10)

        # Subscriber
        self.joy_sub = self.create_subscription(Joy, "/joy", self.joy_callback, 10)

        # State
        self.enabled = False
        self.turbo = False

        self.get_logger().info(
            f"Teleop node started. "
            f"Hold button {self.button_enable} to enable driving. "
            f"Max speed: {self.max_speed} m/s"
        )

    def apply_deadzone(self, value: float) -> float:
        """Apply deadzone to joystick input."""
        if abs(value) < self.deadzone:
            return 0.0
        # Scale the remaining range to [0, 1]
        sign = 1.0 if value > 0 else -1.0
        return sign * (abs(value) - self.deadzone) / (1.0 - self.deadzone)

    def joy_callback(self, msg: Joy):
        """Process joystick input and publish drive command."""
        # Check if enable button is pressed
        if len(msg.buttons) > self.button_enable:
            self.enabled = msg.buttons[self.button_enable] == 1
        else:
            self.enabled = False

        # Check turbo button
        if len(msg.buttons) > self.button_turbo:
            self.turbo = msg.buttons[self.button_turbo] == 1
        else:
            self.turbo = False

        # Create drive message
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = "base_link"

        if self.enabled:
            # Get axis values with deadzone
            linear = 0.0
            angular = 0.0

            if len(msg.axes) > self.axis_linear:
                linear = self.apply_deadzone(msg.axes[self.axis_linear])
                if self.invert_throttle:
                    linear = -linear

            if len(msg.axes) > self.axis_angular:
                angular = self.apply_deadzone(msg.axes[self.axis_angular])
                if self.invert_steering:
                    angular = -angular

            # Calculate speed with optional turbo
            speed_factor = self.turbo_factor if self.turbo else 1.0
            speed = linear * self.max_speed * min(speed_factor, 1.5)  # Cap turbo

            # Calculate steering (negative because joystick right is positive)
            steering = -angular * self.max_steering

            drive_msg.drive.speed = speed
            drive_msg.drive.steering_angle = steering
            drive_msg.drive.acceleration = 0.0
            drive_msg.drive.jerk = 0.0
            drive_msg.drive.steering_angle_velocity = 0.0
        else:
            # Not enabled - send zero command
            drive_msg.drive.speed = 0.0
            drive_msg.drive.steering_angle = 0.0

        self.drive_pub.publish(drive_msg)


def main(args=None):
    """Main entry point."""
    rclpy.init(args=args)

    node = TeleopNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Send stop command before shutting down
        stop_msg = AckermannDriveStamped()
        stop_msg.header.stamp = node.get_clock().now().to_msg()
        stop_msg.drive.speed = 0.0
        stop_msg.drive.steering_angle = 0.0
        node.drive_pub.publish(stop_msg)

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
