#!/usr/bin/env python3
"""
Safety Node - Emergency Stop and Collision Avoidance for YAX F1TENTH
Yonsei Autonomous eXperience

Monitors LiDAR data and triggers emergency stop when obstacles are detected
in the collision zone. This node has the highest priority in the command chain.

Topics:
    Subscriptions:
        /scan (sensor_msgs/LaserScan): LiDAR scan data
    Publications:
        /safety_cmd (ackermann_msgs/AckermannDriveStamped): Safety override command
        /safety_status (std_msgs/Bool): True if collision imminent

Parameters:
    emergency_distance (float): Distance to trigger e-stop (default: 0.25m)
    caution_distance (float): Distance to start slowing down (default: 0.8m)
    caution_speed_factor (float): Speed reduction in caution zone (default: 0.5)
    arc_min (float): Minimum angle of collision arc in rad (default: -1.047, -60deg)
    arc_max (float): Maximum angle of collision arc in rad (default: 1.047, +60deg)
    timeout_ms (int): Command timeout in milliseconds (default: 500)
"""

import math
import rclpy
from rclpy.node import Node
from rclpy.duration import Duration
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool
from ackermann_msgs.msg import AckermannDriveStamped


class SafetyNode(Node):
    """Emergency stop and collision avoidance node."""

    def __init__(self):
        super().__init__("safety_node")

        # Declare parameters
        self.declare_parameter("emergency_distance", 0.25)
        self.declare_parameter("caution_distance", 0.8)
        self.declare_parameter("caution_speed_factor", 0.5)
        self.declare_parameter("arc_min", -1.047)  # -60 degrees
        self.declare_parameter("arc_max", 1.047)  # +60 degrees
        self.declare_parameter("timeout_ms", 500)
        self.declare_parameter("publish_rate", 40.0)

        # Get parameters
        self.emergency_dist = self.get_parameter("emergency_distance").value
        self.caution_dist = self.get_parameter("caution_distance").value
        self.caution_factor = self.get_parameter("caution_speed_factor").value
        self.arc_min = self.get_parameter("arc_min").value
        self.arc_max = self.get_parameter("arc_max").value
        self.timeout_ms = self.get_parameter("timeout_ms").value
        publish_rate = self.get_parameter("publish_rate").value

        # Publishers
        self.safety_cmd_pub = self.create_publisher(
            AckermannDriveStamped, "/safety_cmd", 10
        )
        self.safety_status_pub = self.create_publisher(Bool, "/safety_status", 10)

        # Subscriber
        self.scan_sub = self.create_subscription(
            LaserScan, "/scan", self.scan_callback, 10
        )

        # State
        self.emergency_stop = False
        self.caution_mode = False
        self.min_distance = float("inf")
        self.last_scan_time = self.get_clock().now()

        # Timer for watchdog and status publishing
        self.timer = self.create_timer(1.0 / publish_rate, self.timer_callback)

        self.get_logger().info(
            f"Safety node started. "
            f"E-stop distance: {self.emergency_dist}m, "
            f"Caution distance: {self.caution_dist}m"
        )

    def scan_callback(self, msg: LaserScan):
        """Process LiDAR scan and check for obstacles."""
        self.last_scan_time = self.get_clock().now()

        # Find minimum distance in the collision arc
        min_dist = float("inf")

        for i, distance in enumerate(msg.ranges):
            # Calculate angle for this reading
            angle = msg.angle_min + i * msg.angle_increment

            # Check if angle is within collision arc
            if self.arc_min <= angle <= self.arc_max:
                # Ignore invalid readings
                if msg.range_min <= distance <= msg.range_max:
                    if distance < min_dist:
                        min_dist = distance

        self.min_distance = min_dist

        # Determine safety state
        prev_emergency = self.emergency_stop

        if min_dist <= self.emergency_dist:
            self.emergency_stop = True
            self.caution_mode = False
        elif min_dist <= self.caution_dist:
            self.emergency_stop = False
            self.caution_mode = True
        else:
            self.emergency_stop = False
            self.caution_mode = False

        # Log state changes
        if self.emergency_stop and not prev_emergency:
            self.get_logger().warn(f"EMERGENCY STOP! Obstacle at {min_dist:.2f}m")
        elif prev_emergency and not self.emergency_stop:
            self.get_logger().info("Emergency stop cleared")

    def timer_callback(self):
        """Publish safety status and check for timeout."""
        now = self.get_clock().now()

        # Check for scan timeout
        time_since_scan = (now - self.last_scan_time).nanoseconds / 1e6  # ms
        scan_timeout = time_since_scan > self.timeout_ms

        if scan_timeout:
            self.emergency_stop = True
            if time_since_scan > self.timeout_ms * 2:
                self.get_logger().warn(
                    f"LiDAR timeout! No scan for {time_since_scan:.0f}ms",
                    throttle_duration_sec=1.0,
                )

        # Publish safety status
        status_msg = Bool()
        status_msg.data = self.emergency_stop
        self.safety_status_pub.publish(status_msg)

        # Publish safety command
        safety_msg = AckermannDriveStamped()
        safety_msg.header.stamp = now.to_msg()
        safety_msg.header.frame_id = "base_link"

        if self.emergency_stop:
            # Full stop
            safety_msg.drive.speed = 0.0
            safety_msg.drive.steering_angle = 0.0
        elif self.caution_mode:
            # Indicate caution mode - mux will apply speed reduction
            # Speed value indicates max allowed (will be enforced by mux)
            safety_msg.drive.speed = self.caution_factor
            safety_msg.drive.steering_angle = 0.0
        else:
            # All clear - indicate no restriction
            safety_msg.drive.speed = 1.0  # Full speed allowed
            safety_msg.drive.steering_angle = 0.0

        self.safety_cmd_pub.publish(safety_msg)


def main(args=None):
    """Main entry point."""
    rclpy.init(args=args)

    node = SafetyNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        # Publish final stop command
        stop_msg = AckermannDriveStamped()
        stop_msg.header.stamp = node.get_clock().now().to_msg()
        stop_msg.drive.speed = 0.0
        stop_msg.drive.steering_angle = 0.0
        node.safety_cmd_pub.publish(stop_msg)

        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
