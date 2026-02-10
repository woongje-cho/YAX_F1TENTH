#!/usr/bin/env python3
"""
Stanley Node - Path tracking algorithm using Stanley control method.

This node implements the Stanley control algorithm for F1TENTH autonomous vehicles.
The Stanley controller is a geometric path-tracking algorithm originally developed
for Stanford's autonomous vehicle "Stanley" which won the 2005 DARPA Grand Challenge.

=== KEY CONCEPT: Front Axle Reference ===
Unlike Pure Pursuit which uses the rear axle, Stanley uses the FRONT AXLE as
the reference point. This is crucial because:
1. The front wheels determine the vehicle's steering
2. Cross-track error measured at front axle directly affects steering response
3. Results in more intuitive error correction behavior

=== STANLEY CONTROL LAW ===
The steering angle δ consists of two components:
    δ = θ_e + arctan2(k * e, v + k_soft)

Where:
- θ_e: Heading error (difference between vehicle heading and path heading)
- e: Cross-track error (signed perpendicular distance from front axle to path)
- k: Cross-track error gain (how aggressively to correct lateral error)
- v: Vehicle velocity
- k_soft: Softening constant to prevent division by zero at low speeds
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped

import numpy as np
import csv
import os
from math import sin, cos, atan2, sqrt, pi


def normalize_angle(angle: float) -> float:
    """
    Normalize an angle to the range [-π, π].

    This is essential for computing heading errors correctly. Without normalization,
    an error of 350° would cause a huge steering command, when it should really
    be treated as -10°.

    Args:
        angle: Angle in radians (any value)

    Returns:
        Normalized angle in range [-π, π]
    """
    while angle > pi:
        angle -= 2.0 * pi
    while angle < -pi:
        angle += 2.0 * pi
    return angle


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """
    Extract yaw (heading) angle from a quaternion.

    In 2D navigation on a flat plane, we only care about rotation around the
    vertical (z) axis, which is the yaw angle.

    Args:
        qx, qy, qz, qw: Quaternion components

    Returns:
        Yaw angle in radians
    """
    # Standard formula for extracting yaw from quaternion
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return atan2(siny_cosp, cosy_cosp)


class StanleyNode(Node):
    """
    Stanley path tracking algorithm node.

    This controller loads waypoints from a CSV file and uses the Stanley
    algorithm to compute steering commands that minimize both heading error
    and cross-track error relative to the path.
    """

    def __init__(self):
        """Initialize the Stanley node with parameters, subscribers, and publishers."""
        super().__init__("stanley_node")

        # =====================================================================
        # PARAMETER DECLARATIONS
        # =====================================================================
        # These parameters can be configured via launch file or command line

        # Cross-track error gain: Higher values = more aggressive correction
        # Typical range: 0.5 - 3.0
        self.declare_parameter("k_gain", 1.0)

        # Softening constant: Prevents instability at low speeds
        # This is added to velocity in the denominator to avoid division by zero
        self.declare_parameter("k_soft", 0.5)

        # Path to CSV file containing waypoints (x, y, heading)
        self.declare_parameter("waypoints_file", "")

        # F1TENTH wheelbase: distance from rear axle to front axle
        # Standard F1TENTH wheelbase is 0.33 meters
        self.declare_parameter("wheelbase", 0.33)

        # Maximum commanded speed in m/s
        self.declare_parameter("max_speed", 2.0)

        # Maximum steering angle in radians
        # F1TENTH physical limit is approximately 0.43 radians (~25 degrees)
        self.declare_parameter("max_steering_angle", 0.43)

        # Topic names for ROS2 communication
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("drive_topic", "/drive_cmd")

        # =====================================================================
        # GET PARAMETER VALUES
        # =====================================================================
        self.k_gain = self.get_parameter("k_gain").value
        self.k_soft = self.get_parameter("k_soft").value
        self.waypoints_file = self.get_parameter("waypoints_file").value
        self.wheelbase = self.get_parameter("wheelbase").value
        self.max_speed = self.get_parameter("max_speed").value
        self.max_steering_angle = self.get_parameter("max_steering_angle").value

        odom_topic = self.get_parameter("odom_topic").value
        drive_topic = self.get_parameter("drive_topic").value

        # =====================================================================
        # STATE VARIABLES
        # =====================================================================
        # Current vehicle pose (from odometry)
        self.current_x = 0.0
        self.current_y = 0.0
        self.current_yaw = 0.0
        self.current_velocity = 0.0

        # Flag to check if we've received odometry data
        self.odom_received = False

        # Waypoints: list of (x, y, heading) tuples
        self.waypoints = []
        self.waypoints_loaded = False

        # =====================================================================
        # LOAD WAYPOINTS FROM CSV
        # =====================================================================
        if self.waypoints_file:
            self.load_waypoints(self.waypoints_file)
        else:
            self.get_logger().warn(
                "No waypoints file specified! Set 'waypoints_file' parameter."
            )

        # =====================================================================
        # ROS2 SUBSCRIBERS AND PUBLISHERS
        # =====================================================================
        # Subscribe to odometry for current vehicle state
        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self.odom_callback, 10
        )

        # Publisher for Ackermann drive commands
        self.drive_pub = self.create_publisher(AckermannDriveStamped, drive_topic, 10)

        # Control loop timer (10 Hz = 100ms interval)
        # This frequency is suitable for most path tracking applications
        self.timer = self.create_timer(0.1, self.control_loop)

        self.get_logger().info(
            f"Stanley Node initialized:\n"
            f"  k_gain: {self.k_gain}\n"
            f"  k_soft: {self.k_soft}\n"
            f"  wheelbase: {self.wheelbase}m\n"
            f"  max_speed: {self.max_speed}m/s\n"
            f"  max_steering: {self.max_steering_angle:.3f}rad"
        )

    def load_waypoints(self, filepath: str) -> bool:
        """
        Load waypoints from a CSV file.

        Expected CSV format:
            x,y,heading
            1.0,2.0,0.5
            1.5,2.1,0.6
            ...

        Where heading is in radians.

        Args:
            filepath: Path to the CSV file

        Returns:
            True if waypoints loaded successfully, False otherwise
        """
        if not os.path.exists(filepath):
            self.get_logger().error(f"Waypoints file not found: {filepath}")
            return False

        try:
            self.waypoints = []
            with open(filepath, "r") as f:
                reader = csv.reader(f)

                # Skip header row if present
                first_row = next(reader)
                # Check if first row is header (non-numeric)
                try:
                    x, y, heading = (
                        float(first_row[0]),
                        float(first_row[1]),
                        float(first_row[2]),
                    )
                    self.waypoints.append((x, y, heading))
                except ValueError:
                    # First row was header, skip it
                    pass

                # Read remaining rows
                for row in reader:
                    if len(row) >= 3:
                        x = float(row[0])
                        y = float(row[1])
                        heading = float(row[2])
                        self.waypoints.append((x, y, heading))

            if len(self.waypoints) < 2:
                self.get_logger().error(
                    f"Need at least 2 waypoints, got {len(self.waypoints)}"
                )
                return False

            self.waypoints_loaded = True
            self.get_logger().info(
                f"Loaded {len(self.waypoints)} waypoints from {filepath}"
            )
            return True

        except Exception as e:
            self.get_logger().error(f"Error loading waypoints: {e}")
            return False

    def odom_callback(self, msg: Odometry) -> None:
        """
        Update current vehicle pose from odometry message.

        The odometry message contains both pose (position + orientation) and
        velocity information. We extract x, y, yaw, and linear velocity.

        Args:
            msg: Odometry message from /odom topic
        """
        # Extract position
        self.current_x = msg.pose.pose.position.x
        self.current_y = msg.pose.pose.position.y

        # Extract yaw from quaternion orientation
        q = msg.pose.pose.orientation
        self.current_yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)

        # Extract velocity magnitude from twist
        # We use the linear x velocity (forward velocity in body frame)
        self.current_velocity = msg.twist.twist.linear.x

        self.odom_received = True

    def compute_front_axle_position(self) -> tuple:
        """
        Compute the position of the front axle.

        === WHY FRONT AXLE? ===
        The Stanley controller uses the front axle position because:
        1. It's where the steering happens - the front wheels pivot
        2. Cross-track error at the front directly relates to steering correction
        3. Results in more responsive and stable tracking behavior

        The front axle is located one wheelbase ahead of the rear axle
        in the direction the vehicle is heading.

        Returns:
            Tuple of (front_x, front_y)
        """
        # Front axle = rear axle + wheelbase in heading direction
        front_x = self.current_x + self.wheelbase * cos(self.current_yaw)
        front_y = self.current_y + self.wheelbase * sin(self.current_yaw)

        return front_x, front_y

    def find_nearest_waypoint(self, front_x: float, front_y: float) -> int:
        """
        Find the index of the waypoint nearest to the front axle.

        We find the closest waypoint to use as our reference for computing
        cross-track error and path heading.

        Args:
            front_x: Front axle x position
            front_y: Front axle y position

        Returns:
            Index of the nearest waypoint
        """
        min_dist = float("inf")
        nearest_idx = 0

        for i, (wp_x, wp_y, _) in enumerate(self.waypoints):
            dist = sqrt((front_x - wp_x) ** 2 + (front_y - wp_y) ** 2)
            if dist < min_dist:
                min_dist = dist
                nearest_idx = i

        return nearest_idx

    def compute_cross_track_error(
        self,
        front_x: float,
        front_y: float,
        wp_x: float,
        wp_y: float,
        path_heading: float,
    ) -> float:
        """
        Compute the signed cross-track error.

        === CROSS-TRACK ERROR (CTE) ===
        CTE is the perpendicular distance from the front axle to the path.
        The sign indicates which side of the path the vehicle is on:
        - Positive: vehicle is to the left of the path
        - Negative: vehicle is to the right of the path

        This signed error tells us WHICH WAY to steer to get back on the path.

        === FORMULA DERIVATION ===
        Given:
        - A point P (front axle position)
        - A path line through waypoint W with heading θ

        The signed perpendicular distance is:
            CTE = (Px - Wx) * sin(θ) - (Py - Wy) * cos(θ)

        This is essentially projecting the vector (W -> P) onto the path's
        normal vector (perpendicular to path heading).

        Args:
            front_x, front_y: Front axle position
            wp_x, wp_y: Nearest waypoint position
            path_heading: Path heading at the waypoint (radians)

        Returns:
            Signed cross-track error (positive = left of path, negative = right)
        """
        # Vector from waypoint to front axle
        dx = front_x - wp_x
        dy = front_y - wp_y

        # Project onto path normal (perpendicular to path heading)
        # Path direction: (cos(heading), sin(heading))
        # Path normal (90° CCW): (-sin(heading), cos(heading))
        # But we use convention: sin(heading), -cos(heading) for right-hand rule
        cte = dx * sin(path_heading) - dy * cos(path_heading)

        return cte

    def compute_heading_error(self, path_heading: float) -> float:
        """
        Compute the heading error between vehicle and path.

        === HEADING ERROR ===
        This is simply the difference between where the vehicle is pointing
        and where the path is heading at the nearest waypoint.

        The result is normalized to [-π, π] to ensure we always take the
        shortest rotation direction.

        Args:
            path_heading: Desired heading from the path (radians)

        Returns:
            Normalized heading error (radians)
        """
        heading_error = path_heading - self.current_yaw
        return normalize_angle(heading_error)

    def compute_stanley_steering(
        self, heading_error: float, cte: float, velocity: float
    ) -> float:
        """
        Compute steering angle using the Stanley control law.

        === STANLEY CONTROL LAW ===

            δ = θ_e + arctan2(k * e, v + k_soft)

        Where:
        - δ (delta): Output steering angle
        - θ_e: Heading error (aligns vehicle with path direction)
        - k: Cross-track error gain
        - e: Cross-track error (brings vehicle back to path)
        - v: Vehicle velocity
        - k_soft: Softening constant (prevents division issues at low speed)

        === TWO-PART CONTROL ===
        1. Heading error term (θ_e):
           - Corrects for angular misalignment with the path
           - Dominant when vehicle is parallel to but misaligned with path

        2. Cross-track error term (arctan2(k*e, v+k_soft)):
           - Corrects for lateral offset from the path
           - Inversely proportional to speed (less aggressive at high speed)
           - The arctan2 naturally limits the contribution to [-π/2, π/2]

        Args:
            heading_error: Angle difference between vehicle and path (radians)
            cte: Signed cross-track error (meters)
            velocity: Current vehicle velocity (m/s)

        Returns:
            Steering angle command (radians)
        """
        # Cross-track correction term
        # - Numerator: k * cte drives correction proportional to error
        # - Denominator: velocity + k_soft prevents singularity at v=0
        # - Higher speed = gentler correction (better stability)
        cte_correction = atan2(self.k_gain * cte, abs(velocity) + self.k_soft)

        # Combined Stanley steering law
        steering = heading_error + cte_correction

        # Clamp to physical steering limits
        steering = max(-self.max_steering_angle, min(self.max_steering_angle, steering))

        return steering

    def control_loop(self) -> None:
        """
        Main control loop - executed at 10 Hz.

        This function:
        1. Checks if we have valid data
        2. Computes front axle position
        3. Finds nearest waypoint
        4. Computes heading and cross-track errors
        5. Applies Stanley control law
        6. Publishes drive command
        """
        # =====================================================================
        # SAFETY CHECKS
        # =====================================================================
        if not self.odom_received:
            self.get_logger().debug(
                "Waiting for odometry data...", throttle_duration_sec=2.0
            )
            return

        if not self.waypoints_loaded or len(self.waypoints) == 0:
            self.get_logger().debug(
                "Waiting for waypoints...", throttle_duration_sec=2.0
            )
            return

        # =====================================================================
        # STEP 1: COMPUTE FRONT AXLE POSITION
        # =====================================================================
        # Stanley uses front axle, not rear axle!
        front_x, front_y = self.compute_front_axle_position()

        # =====================================================================
        # STEP 2: FIND NEAREST WAYPOINT
        # =====================================================================
        nearest_idx = self.find_nearest_waypoint(front_x, front_y)
        wp_x, wp_y, path_heading = self.waypoints[nearest_idx]

        # =====================================================================
        # STEP 3: COMPUTE HEADING ERROR
        # =====================================================================
        heading_error = self.compute_heading_error(path_heading)

        # =====================================================================
        # STEP 4: COMPUTE CROSS-TRACK ERROR
        # =====================================================================
        cte = self.compute_cross_track_error(front_x, front_y, wp_x, wp_y, path_heading)

        # =====================================================================
        # STEP 5: APPLY STANLEY CONTROL LAW
        # =====================================================================
        steering = self.compute_stanley_steering(
            heading_error, cte, self.current_velocity
        )

        # =====================================================================
        # STEP 6: COMPUTE SPEED COMMAND
        # =====================================================================
        # Use max speed (could be modulated based on curvature or error)
        speed = self.max_speed

        # =====================================================================
        # STEP 7: PUBLISH DRIVE COMMAND
        # =====================================================================
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = "base_link"
        drive_msg.drive.speed = float(speed)
        drive_msg.drive.steering_angle = float(steering)

        self.drive_pub.publish(drive_msg)

        # Log debug info periodically
        self.get_logger().debug(
            f"Steering: {steering:.3f}rad | "
            f"Heading err: {heading_error:.3f}rad | "
            f"CTE: {cte:.3f}m | "
            f"WP idx: {nearest_idx}",
            throttle_duration_sec=0.5,
        )


def main(args=None):
    """Main entry point for the Stanley node."""
    rclpy.init(args=args)
    node = StanleyNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down Stanley Node...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
