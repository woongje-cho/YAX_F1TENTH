#!/usr/bin/env python3
"""
Mux Node - Command Priority Multiplexer for YAX F1TENTH
Yonsei Autonomous eXperience

Multiplexes drive commands from multiple sources (teleop, autonomy, safety)
based on priority. Safety always has highest priority.

Command Priority (highest to lowest):
    1. Safety (emergency stop) - Always override
    2. Teleop (manual control) - When enabled
    3. Autonomy (autonomous driving) - Default when no teleop

Topics:
    Subscriptions:
        /teleop_cmd (ackermann_msgs/AckermannDriveStamped): Teleop commands
        /autonomy_cmd (ackermann_msgs/AckermannDriveStamped): Autonomy commands
        /safety_cmd (ackermann_msgs/AckermannDriveStamped): Safety override
        /safety_status (std_msgs/Bool): Emergency stop status
    Publications:
        /drive (ackermann_msgs/AckermannDriveStamped): Final command to VESC
        /mux_status (std_msgs/String): Current active source

Parameters:
    teleop_timeout (float): Teleop command timeout in seconds (default: 0.5)
    autonomy_timeout (float): Autonomy command timeout in seconds (default: 0.5)
    publish_rate (float): Output publish rate in Hz (default: 40.0)
    max_speed (float): Maximum allowed speed in m/s (default: 3.0)
    max_steering (float): Maximum steering angle in rad (default: 0.43)
"""

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from ackermann_msgs.msg import AckermannDriveStamped
from std_msgs.msg import Bool, String


class MuxNode(Node):
    """Command priority multiplexer node."""

    # Priority levels
    PRIORITY_SAFETY = 100
    PRIORITY_TELEOP = 10
    PRIORITY_AUTONOMY = 5

    def __init__(self):
        super().__init__("mux_node")

        # Declare parameters
        self.declare_parameter("teleop_timeout", 0.5)
        self.declare_parameter("autonomy_timeout", 0.5)
        self.declare_parameter("publish_rate", 40.0)
        self.declare_parameter("max_speed", 3.0)
        self.declare_parameter("max_steering", 0.43)

        # Get parameters
        self.teleop_timeout = self.get_parameter("teleop_timeout").value
        self.autonomy_timeout = self.get_parameter("autonomy_timeout").value
        publish_rate = self.get_parameter("publish_rate").value
        self.max_speed = self.get_parameter("max_speed").value
        self.max_steering = self.get_parameter("max_steering").value

        # Publishers
        self.drive_pub = self.create_publisher(AckermannDriveStamped, "/drive", 10)
        self.status_pub = self.create_publisher(String, "/mux_status", 10)

        # Subscribers
        self.teleop_sub = self.create_subscription(
            AckermannDriveStamped, "/teleop_cmd", self.teleop_callback, 10
        )
        self.autonomy_sub = self.create_subscription(
            AckermannDriveStamped, "/autonomy_cmd", self.autonomy_callback, 10
        )
        self.safety_cmd_sub = self.create_subscription(
            AckermannDriveStamped, "/safety_cmd", self.safety_cmd_callback, 10
        )
        self.safety_status_sub = self.create_subscription(
            Bool, "/safety_status", self.safety_status_callback, 10
        )

        # State - last received commands
        self.teleop_cmd = None
        self.teleop_time = Time()

        self.autonomy_cmd = None
        self.autonomy_time = Time()

        self.safety_cmd = None
        self.safety_time = Time()

        self.emergency_stop = False
        self.caution_factor = 1.0  # Speed reduction factor

        self.active_source = "none"

        # Timer for publishing
        self.timer = self.create_timer(1.0 / publish_rate, self.timer_callback)

        self.get_logger().info(
            f"Mux node started. "
            f"Max speed: {self.max_speed} m/s, "
            f"Max steering: {self.max_steering} rad"
        )

    def teleop_callback(self, msg: AckermannDriveStamped):
        """Store teleop command."""
        self.teleop_cmd = msg
        self.teleop_time = self.get_clock().now()

    def autonomy_callback(self, msg: AckermannDriveStamped):
        """Store autonomy command."""
        self.autonomy_cmd = msg
        self.autonomy_time = self.get_clock().now()

    def safety_cmd_callback(self, msg: AckermannDriveStamped):
        """Store safety command and extract caution factor."""
        self.safety_cmd = msg
        self.safety_time = self.get_clock().now()

        # Safety node sends speed as caution factor (0-1)
        if not self.emergency_stop and msg.drive.speed < 1.0:
            self.caution_factor = msg.drive.speed
        else:
            self.caution_factor = 1.0

    def safety_status_callback(self, msg: Bool):
        """Update emergency stop status."""
        self.emergency_stop = msg.data

    def is_valid(self, cmd_time, timeout: float) -> bool:
        """Check if a command is still valid (not timed out)."""
        if cmd_time.nanoseconds == 0:
            return False
        elapsed = (self.get_clock().now() - cmd_time).nanoseconds / 1e9
        return elapsed < timeout

    def clamp(self, value: float, min_val: float, max_val: float) -> float:
        """Clamp value between min and max."""
        return max(min_val, min(value, max_val))

    def timer_callback(self):
        """Select command source and publish."""
        now = self.get_clock().now()

        # Create output message
        output = AckermannDriveStamped()
        output.header.stamp = now.to_msg()
        output.header.frame_id = "base_link"

        # Priority 1: Emergency stop
        if self.emergency_stop:
            output.drive.speed = 0.0
            output.drive.steering_angle = 0.0
            self.active_source = "safety_stop"

        # Priority 2: Teleop (if active and has non-zero command)
        elif (
            self.is_valid(self.teleop_time, self.teleop_timeout)
            and self.teleop_cmd is not None
            and (
                abs(self.teleop_cmd.drive.speed) > 0.01
                or abs(self.teleop_cmd.drive.steering_angle) > 0.01
            )
        ):
            speed = self.teleop_cmd.drive.speed * self.caution_factor
            steering = self.teleop_cmd.drive.steering_angle

            output.drive.speed = self.clamp(speed, -self.max_speed, self.max_speed)
            output.drive.steering_angle = self.clamp(
                steering, -self.max_steering, self.max_steering
            )
            self.active_source = "teleop"

        # Priority 3: Autonomy
        elif (
            self.is_valid(self.autonomy_time, self.autonomy_timeout)
            and self.autonomy_cmd is not None
        ):
            speed = self.autonomy_cmd.drive.speed * self.caution_factor
            steering = self.autonomy_cmd.drive.steering_angle

            output.drive.speed = self.clamp(speed, -self.max_speed, self.max_speed)
            output.drive.steering_angle = self.clamp(
                steering, -self.max_steering, self.max_steering
            )
            self.active_source = "autonomy"

        # No valid command - stop
        else:
            output.drive.speed = 0.0
            output.drive.steering_angle = 0.0
            self.active_source = "none"

        # Publish drive command
        self.drive_pub.publish(output)

        # Publish status
        status = String()
        status.data = self.active_source
        if self.caution_factor < 1.0:
            status.data += f" (caution:{self.caution_factor:.1f})"
        self.status_pub.publish(status)


def main(args=None):
    """Main entry point."""
    rclpy.init(args=args)

    node = MuxNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Publish stop command
        stop_msg = AckermannDriveStamped()
        stop_msg.header.stamp = node.get_clock().now().to_msg()
        stop_msg.drive.speed = 0.0
        stop_msg.drive.steering_angle = 0.0
        node.drive_pub.publish(stop_msg)

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
