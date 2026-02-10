#!/usr/bin/env python3
"""
Wall Follow Node - Autonomous driving algorithm that follows walls.

This node implements a wall-following algorithm for F1TENTH autonomous vehicles.
It subscribes to LiDAR scan data and publishes steering commands using a PD controller.

Algorithm Overview:
-------------------
The wall following algorithm uses two LiDAR rays to estimate the distance and
orientation relative to a wall:
  - One ray perpendicular to the wall (90 degrees from forward)
  - One ray at 45 degrees from the perpendicular ray

Using these two measurements, we can calculate:
  1. The current perpendicular distance to the wall (D_t)
  2. The angle of the car relative to the wall (alpha)
  3. A projected future distance using a lookahead (D_t+1)

The error between desired distance and projected distance is fed into a PD
controller to compute the steering angle.

LiDAR Configuration (Hokuyo UST-10LX):
--------------------------------------
  - 1081 points covering 270 degrees FOV
  - Angular resolution: 0.25 degrees per point
  - Index 0 = right-rear (-135 degrees from forward)
  - Index 540 = front (0 degrees)
  - Index 1080 = left-rear (+135 degrees from forward)
  - Right 90 degrees: index ~135
  - Right 45 degrees: index ~270
"""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped


class WallFollowNode(Node):
    """
    Wall Follow algorithm node using PD control.

    This node subscribes to LiDAR scans and publishes Ackermann drive commands
    to make the vehicle follow a wall at a specified distance.

    The algorithm supports following either the left or right wall by mirroring
    the LiDAR ray indices.
    """

    # Physical constraints of the F1TENTH vehicle
    MAX_STEERING_ANGLE = 0.43  # radians (~24.6 degrees)

    # LiDAR sensor specifications (Hokuyo UST-10LX)
    LIDAR_POINTS = 1081
    LIDAR_FOV_DEG = 270.0
    LIDAR_ANGLE_INCREMENT = 0.25  # degrees per point

    # Precomputed indices for key angles
    # Index formula: (angle_from_right_rear) / 0.25
    # Right-rear is at -135 deg from forward, so:
    #   Right 90 deg = -90 deg from forward = 45 deg from right-rear = index 180
    #   Right 45 deg = -45 deg from forward = 90 deg from right-rear = index 360
    # Actually using the given context:
    #   Right 90° is around index 135
    #   Right 45° is around index 270
    RIGHT_90_DEG_IDX = 135  # Perpendicular to right side
    RIGHT_45_DEG_IDX = 270  # 45 degrees from right side toward front

    # Left side indices (mirrored)
    LEFT_90_DEG_IDX = 945  # Perpendicular to left side (1080 - 135)
    LEFT_45_DEG_IDX = 810  # 45 degrees from left side toward front (1080 - 270)

    def __init__(self):
        """
        Initialize the Wall Follow node.

        Sets up ROS2 parameters, subscribers, and publishers.
        Initializes PD controller state variables.
        """
        super().__init__("wall_follow_node")

        # =====================================================================
        # Parameter Declarations
        # =====================================================================
        # These parameters can be adjusted at runtime or via launch files

        # Topic configuration
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("drive_topic", "/drive_cmd")

        # Wall following parameters
        self.declare_parameter("desired_distance", 0.8)  # meters from wall
        self.declare_parameter("lookahead", 1.0)  # meters ahead for projection
        self.declare_parameter("follow_side", "right")  # "left" or "right"

        # PD controller gains
        self.declare_parameter("kp", 1.0)  # Proportional gain
        self.declare_parameter("kd", 0.1)  # Derivative gain

        # Speed parameters
        self.declare_parameter("max_speed", 2.0)  # m/s at low steering
        self.declare_parameter("min_speed", 0.5)  # m/s at high steering
        self.declare_parameter("steering_speed_factor", 3.0)  # speed reduction factor

        # Safety parameters
        self.declare_parameter("min_valid_range", 0.1)  # minimum valid LiDAR range
        self.declare_parameter("max_valid_range", 10.0)  # maximum valid LiDAR range

        # =====================================================================
        # Get Parameter Values
        # =====================================================================
        self.scan_topic = self.get_parameter("scan_topic").value
        self.drive_topic = self.get_parameter("drive_topic").value
        self.desired_distance = self.get_parameter("desired_distance").value
        self.lookahead = self.get_parameter("lookahead").value
        self.follow_side = self.get_parameter("follow_side").value
        self.kp = self.get_parameter("kp").value
        self.kd = self.get_parameter("kd").value
        self.max_speed = self.get_parameter("max_speed").value
        self.min_speed = self.get_parameter("min_speed").value
        self.steering_speed_factor = self.get_parameter("steering_speed_factor").value
        self.min_valid_range = self.get_parameter("min_valid_range").value
        self.max_valid_range = self.get_parameter("max_valid_range").value

        # =====================================================================
        # PD Controller State
        # =====================================================================
        self.prev_error = 0.0  # Previous error for derivative calculation
        self.prev_time = None  # Previous timestamp for dt calculation

        # =====================================================================
        # ROS2 Subscribers and Publishers
        # =====================================================================
        self.scan_sub = self.create_subscription(
            LaserScan, self.scan_topic, self.scan_callback, 10
        )

        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, self.drive_topic, 10
        )

        # Log initialization info
        self.get_logger().info(
            f"Wall Follow Node initialized:\n"
            f"  Scan topic: {self.scan_topic}\n"
            f"  Drive topic: {self.drive_topic}\n"
            f"  Follow side: {self.follow_side}\n"
            f"  Desired distance: {self.desired_distance} m\n"
            f"  Lookahead: {self.lookahead} m\n"
            f"  PD gains: Kp={self.kp}, Kd={self.kd}\n"
            f"  Speed range: {self.min_speed}-{self.max_speed} m/s"
        )

    def get_range_at_index(self, ranges: np.ndarray, index: int) -> float:
        """
        Safely get a range value at a specific index with validation.

        Handles edge cases common in LiDAR data:
        - NaN values (no return)
        - Inf values (too far)
        - Out of valid range values
        - Index out of bounds

        Args:
            ranges: Array of LiDAR range measurements
            index: Index to read from the ranges array

        Returns:
            Valid range value, or max_valid_range if the reading is invalid
        """
        # Check index bounds
        if index < 0 or index >= len(ranges):
            self.get_logger().warn(f"Index {index} out of bounds for ranges array")
            return self.max_valid_range

        value = ranges[index]

        # Check for NaN or Inf
        if math.isnan(value) or math.isinf(value):
            return self.max_valid_range

        # Check for out-of-range values
        if value < self.min_valid_range:
            return self.min_valid_range
        if value > self.max_valid_range:
            return self.max_valid_range

        return value

    def get_smoothed_range(
        self, ranges: np.ndarray, center_idx: int, window_size: int = 5
    ) -> float:
        """
        Get a smoothed range value by averaging nearby readings.

        LiDAR readings can be noisy, so averaging a small window of
        readings around the target index provides more stable measurements.

        Args:
            ranges: Array of LiDAR range measurements
            center_idx: Center index for the averaging window
            window_size: Number of readings to average (odd number recommended)

        Returns:
            Averaged range value from valid readings in the window
        """
        half_window = window_size // 2
        start_idx = max(0, center_idx - half_window)
        end_idx = min(len(ranges), center_idx + half_window + 1)

        valid_readings = []
        for i in range(start_idx, end_idx):
            val = self.get_range_at_index(ranges, i)
            if val < self.max_valid_range:  # Only include valid readings
                valid_readings.append(val)

        if not valid_readings:
            return self.max_valid_range

        return float(np.mean(valid_readings))

    def calculate_wall_distance(self, ranges: np.ndarray) -> tuple:
        """
        Calculate current and projected distance to the wall.

        Uses the two-ray method to estimate wall distance and orientation:

        Geometry:
        ---------
                      wall
                        |
            a           |
           /            |
          / theta       |
         /______________|
                 b      |
                        |
        car ------>     |

        Where:
        - b is the perpendicular distance (90 deg ray)
        - a is the angled distance (45 deg ray)
        - theta is the angle between rays (45 degrees)
        - alpha is the car's angle relative to the wall

        Formulas:
        - alpha = arctan2(a*cos(theta) - b, a*sin(theta))
        - D_t = b * cos(alpha)  (current perpendicular distance)
        - D_t+1 = D_t + L * sin(alpha)  (projected distance with lookahead L)

        Args:
            ranges: Array of LiDAR range measurements

        Returns:
            Tuple of (current_distance, projected_distance, alpha_angle)
        """
        # Select appropriate indices based on which wall to follow
        if self.follow_side == "right":
            idx_90 = self.RIGHT_90_DEG_IDX
            idx_45 = self.RIGHT_45_DEG_IDX
        else:  # left
            idx_90 = self.LEFT_90_DEG_IDX
            idx_45 = self.LEFT_45_DEG_IDX

        # Get smoothed range values to reduce noise
        b = self.get_smoothed_range(ranges, idx_90, window_size=5)  # 90 deg ray
        a = self.get_smoothed_range(ranges, idx_45, window_size=5)  # 45 deg ray

        # Angle between the two rays (45 degrees in radians)
        theta = np.radians(45.0)

        # Calculate the car's angle relative to the wall
        # alpha > 0: car is angled toward the wall
        # alpha < 0: car is angled away from the wall
        numerator = a * np.cos(theta) - b
        denominator = a * np.sin(theta)

        # Avoid division by zero
        if abs(denominator) < 1e-6:
            alpha = 0.0
        else:
            alpha = np.arctan2(numerator, denominator)

        # Current perpendicular distance to wall
        D_t = b * np.cos(alpha)

        # Projected distance at lookahead point
        # If alpha > 0 (angled toward wall), D_t+1 < D_t
        # If alpha < 0 (angled away), D_t+1 > D_t
        D_t1 = D_t + self.lookahead * np.sin(alpha)

        return D_t, D_t1, alpha

    def compute_steering(self, error: float, dt: float) -> float:
        """
        Compute steering angle using PD control.

        PD Controller:
        - Proportional term (P): Responds to current error magnitude
        - Derivative term (D): Responds to rate of error change (damping)

        steering = Kp * error + Kd * (error - prev_error) / dt

        Args:
            error: Distance error (desired - actual)
            dt: Time since last control update in seconds

        Returns:
            Steering angle in radians, clamped to vehicle limits
        """
        # Proportional term: steer proportionally to error
        p_term = self.kp * error

        # Derivative term: dampen oscillations based on error rate
        if dt > 0:
            d_term = self.kd * (error - self.prev_error) / dt
        else:
            d_term = 0.0

        # Combine terms for total steering command
        steering = p_term + d_term

        # For right wall following:
        #   - Positive error (too far from wall) -> steer right (negative angle)
        #   - Negative error (too close to wall) -> steer left (positive angle)
        # For left wall following, the sign is already correct
        if self.follow_side == "right":
            steering = -steering

        # Clamp to physical steering limits
        steering = np.clip(steering, -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE)

        # Update previous error for next iteration
        self.prev_error = error

        return float(steering)

    def compute_speed(self, steering_angle: float) -> float:
        """
        Compute speed based on steering angle.

        Reduces speed when making sharp turns for stability and safety.
        Uses an exponential decay based on steering magnitude.

        Speed decreases as steering increases:
        - Straight (steering=0): max_speed
        - Sharp turn (steering=max): min_speed

        Args:
            steering_angle: Current steering angle in radians

        Returns:
            Velocity in m/s
        """
        # Normalize steering angle to [0, 1] range
        steering_ratio = abs(steering_angle) / self.MAX_STEERING_ANGLE

        # Exponential speed reduction based on steering
        # Higher steering_speed_factor = more aggressive speed reduction
        speed_factor = np.exp(-self.steering_speed_factor * steering_ratio)

        # Interpolate between min and max speed
        speed = self.min_speed + (self.max_speed - self.min_speed) * speed_factor

        return float(speed)

    def scan_callback(self, msg: LaserScan) -> None:
        """
        Process LiDAR scan data and publish drive command.

        This is the main control loop callback that:
        1. Validates incoming LiDAR data
        2. Calculates wall distance using two-ray method
        3. Computes error relative to desired distance
        4. Applies PD control to compute steering
        5. Modulates speed based on steering angle
        6. Publishes the drive command

        Args:
            msg: LaserScan message containing LiDAR range data
        """
        # Convert ranges to numpy array for efficient processing
        ranges = np.array(msg.ranges)

        # Validate that we have expected number of points
        if len(ranges) < self.LIDAR_POINTS:
            self.get_logger().warn(
                f"Unexpected LiDAR points: {len(ranges)}, expected {self.LIDAR_POINTS}"
            )
            # Adjust indices if needed for different LiDAR configurations
            return

        # Calculate time delta for derivative term
        current_time = self.get_clock().now()
        if self.prev_time is None:
            dt = 0.1  # Default dt for first iteration
        else:
            dt = (current_time - self.prev_time).nanoseconds * 1e-9
        self.prev_time = current_time

        # Prevent very small or zero dt (numerical stability)
        if dt < 0.001:
            dt = 0.001

        # =====================================================================
        # Step 1: Calculate wall distance using two-ray method
        # =====================================================================
        D_t, D_t1, alpha = self.calculate_wall_distance(ranges)

        # =====================================================================
        # Step 2: Compute error (positive = too far, negative = too close)
        # =====================================================================
        error = self.desired_distance - D_t1

        # =====================================================================
        # Step 3: Compute steering angle using PD control
        # =====================================================================
        steering_angle = self.compute_steering(error, dt)

        # =====================================================================
        # Step 4: Compute speed based on steering magnitude
        # =====================================================================
        speed = self.compute_speed(steering_angle)

        # =====================================================================
        # Step 5: Publish drive command
        # =====================================================================
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = current_time.to_msg()
        drive_msg.header.frame_id = "base_link"
        drive_msg.drive.speed = speed
        drive_msg.drive.steering_angle = steering_angle

        self.drive_pub.publish(drive_msg)

        # Debug logging (can be disabled in production)
        self.get_logger().debug(
            f"Wall follow - D_t: {D_t:.2f}m, D_t+1: {D_t1:.2f}m, "
            f"alpha: {np.degrees(alpha):.1f}deg, error: {error:.2f}m, "
            f"steering: {np.degrees(steering_angle):.1f}deg, speed: {speed:.1f}m/s"
        )


def main(args=None):
    """
    Main entry point for the Wall Follow node.

    Initializes the ROS2 context, creates the node, and spins
    until shutdown is requested.
    """
    rclpy.init(args=args)
    node = WallFollowNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Wall Follow Node stopped by user")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
