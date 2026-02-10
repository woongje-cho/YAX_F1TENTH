#!/usr/bin/env python3
"""
Gap Follow Node - Follow The Gap / Disparity Extender Algorithm for F1TENTH.

This node implements a reactive gap-following algorithm for autonomous racing.
The algorithm:
1. Processes LiDAR data to find obstacles
2. Creates a safety bubble around the closest obstacle
3. Extends disparities to prevent corner clipping
4. Finds the largest drivable gap
5. Steers toward the best point in that gap

Key Concepts:
- Safety Bubble: Zero out readings near the closest obstacle to ensure we don't
  drive into it, even with sensor noise or vehicle width considerations.
- Disparity Extension: When there's a sudden depth change (disparity) between
  adjacent LiDAR readings, we extend the closer reading to cover the width of
  the car. This prevents the car from clipping corners.
- Gap Finding: After processing, find the longest contiguous region of safe
  (non-zero) readings - this is our drivable corridor.
"""

import math
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from ackermann_msgs.msg import AckermannDriveStamped


class GapFollowNode(Node):
    """
    Gap Follow algorithm node implementing Follow The Gap with Disparity Extension.

    This reactive algorithm is excellent for unknown environments because it
    doesn't require a map - it simply finds and follows the largest open space.
    """

    def __init__(self):
        """Initialize the Gap Follow node with parameters and ROS interfaces."""
        super().__init__("gap_follow_node")

        # =====================================================================
        # PARAMETER DECLARATIONS
        # These control the algorithm behavior and can be tuned for different
        # tracks, speeds, and vehicle configurations.
        # =====================================================================

        # Topic configuration
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("drive_topic", "/drive_cmd")

        # Range processing parameters
        self.declare_parameter("max_range", 10.0)  # Maximum usable LiDAR range (meters)
        self.declare_parameter("min_range", 0.1)  # Minimum valid range (filters noise)

        # Safety bubble parameters
        # The bubble ensures we don't get too close to the nearest obstacle
        self.declare_parameter(
            "bubble_radius", 0.3
        )  # Radius around closest point (meters)

        # Disparity extension parameters
        # When there's a sudden depth change, extend the closer reading
        self.declare_parameter(
            "disparity_threshold", 0.3
        )  # Min depth change to trigger (meters)
        self.declare_parameter(
            "car_width", 0.3
        )  # Vehicle width for extension calculation (meters)

        # Steering parameters
        self.declare_parameter(
            "max_steering_angle", 0.43
        )  # Maximum steering angle (radians)

        # Speed parameters - adaptive speed based on environment
        self.declare_parameter("max_speed", 4.0)  # Speed when path is clear (m/s)
        self.declare_parameter("min_speed", 1.0)  # Speed when obstacles are close (m/s)
        self.declare_parameter(
            "speed_distance_threshold", 3.0
        )  # Distance for speed scaling (meters)

        # Gap finding parameters
        self.declare_parameter(
            "gap_threshold", 0.5
        )  # Minimum range to consider as "open" (meters)
        self.declare_parameter("best_point_method", "deepest")  # "deepest" or "center"

        # =====================================================================
        # PARAMETER RETRIEVAL
        # =====================================================================
        self.scan_topic = self.get_parameter("scan_topic").value
        self.drive_topic = self.get_parameter("drive_topic").value
        self.max_range = self.get_parameter("max_range").value
        self.min_range = self.get_parameter("min_range").value
        self.bubble_radius = self.get_parameter("bubble_radius").value
        self.disparity_threshold = self.get_parameter("disparity_threshold").value
        self.car_width = self.get_parameter("car_width").value
        self.max_steering_angle = self.get_parameter("max_steering_angle").value
        self.max_speed = self.get_parameter("max_speed").value
        self.min_speed = self.get_parameter("min_speed").value
        self.speed_distance_threshold = self.get_parameter(
            "speed_distance_threshold"
        ).value
        self.gap_threshold = self.get_parameter("gap_threshold").value
        self.best_point_method = self.get_parameter("best_point_method").value

        # LiDAR geometry (will be updated from first scan message)
        self.angle_min = -2.356  # -135 degrees in radians
        self.angle_increment = 0.0043  # ~0.25 degrees per reading
        self.num_readings = 1081  # Typical for Hokuyo/RPLIDAR

        # =====================================================================
        # ROS INTERFACES
        # =====================================================================
        self.scan_sub = self.create_subscription(
            LaserScan, self.scan_topic, self.scan_callback, 10
        )

        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, self.drive_topic, 10
        )

        self.get_logger().info(
            f"Gap Follow Node initialized:\n"
            f"  Scan topic: {self.scan_topic}\n"
            f"  Drive topic: {self.drive_topic}\n"
            f"  Max range: {self.max_range}m, Bubble radius: {self.bubble_radius}m\n"
            f"  Disparity threshold: {self.disparity_threshold}m, Car width: {self.car_width}m\n"
            f"  Speed range: {self.min_speed}-{self.max_speed} m/s"
        )

    def preprocess_lidar(self, ranges: np.ndarray) -> np.ndarray:
        """
        Preprocess LiDAR data to handle invalid readings and limit range.

        LiDAR sensors can return inf (no return), nan (error), or values
        outside useful range. This function cleans the data for processing.

        Args:
            ranges: Raw LiDAR range array

        Returns:
            Cleaned range array with inf/nan replaced and values clipped
        """
        # Create a copy to avoid modifying the original
        processed = np.array(ranges, dtype=np.float64)

        # Replace inf and nan with max_range
        # inf typically means no obstacle detected within sensor range
        # nan indicates sensor error - treat as max range for safety
        processed = np.where(np.isinf(processed), self.max_range, processed)
        processed = np.where(np.isnan(processed), self.max_range, processed)

        # Clip to valid range
        # Values below min_range are likely noise or sensor artifacts
        # Values above max_range are beyond our planning horizon
        processed = np.clip(processed, self.min_range, self.max_range)

        return processed

    def find_closest_point(self, ranges: np.ndarray) -> tuple:
        """
        Find the index and distance of the closest obstacle.

        This is critical for safety - we need to know where the nearest
        obstacle is to create a safety bubble around it.

        Args:
            ranges: Preprocessed LiDAR range array

        Returns:
            Tuple of (closest_index, closest_distance)
        """
        closest_idx = np.argmin(ranges)
        closest_dist = ranges[closest_idx]
        return closest_idx, closest_dist

    def apply_safety_bubble(self, ranges: np.ndarray, closest_idx: int) -> np.ndarray:
        """
        Create a safety bubble around the closest obstacle.

        We zero out readings within bubble_radius of the closest point.
        This ensures we won't try to drive through a narrow gap near
        the closest obstacle, accounting for vehicle width and sensor noise.

        The bubble size is calculated based on the angle subtended by
        bubble_radius at the distance of the closest point.

        Args:
            ranges: Preprocessed LiDAR range array
            closest_idx: Index of closest reading

        Returns:
            Range array with safety bubble applied (zeros near closest point)
        """
        processed = ranges.copy()
        closest_dist = ranges[closest_idx]

        # Calculate how many indices the bubble covers
        # At distance d, an arc of length L subtends angle theta = L/d
        # Number of points = theta / angle_increment
        if closest_dist > 0.01:  # Avoid division by zero
            bubble_angle = self.bubble_radius / closest_dist
            bubble_points = int(bubble_angle / self.angle_increment)
        else:
            bubble_points = 50  # Large bubble if very close

        # Ensure minimum bubble size for safety
        bubble_points = max(bubble_points, 5)

        # Zero out readings within the bubble
        start_idx = max(0, closest_idx - bubble_points)
        end_idx = min(len(processed), closest_idx + bubble_points + 1)
        processed[start_idx:end_idx] = 0.0

        return processed

    def apply_disparity_extension(self, ranges: np.ndarray) -> np.ndarray:
        """
        Extend disparities to prevent the car from clipping corners.

        DISPARITY EXTENSION EXPLAINED:
        When there's a wall with a corner, LiDAR sees a sudden change in depth.
        For example: [2.0, 2.0, 2.0, 5.0, 5.0, 5.0]
                                    ^ corner here

        Without disparity extension, the algorithm might try to drive through
        the "gap" right at index 3, but the car has width! It would clip the
        corner of the wall at index 2.

        Solution: When we detect a disparity (sudden depth change), we extend
        the CLOSER reading to cover enough indices that the car width would
        be accounted for at that distance.

        Number of indices to extend = car_width / (distance * angle_increment)

        This is computed trigonometrically: at distance d, an arc of length
        car_width subtends an angle of car_width/d radians.

        Args:
            ranges: Range array (after safety bubble)

        Returns:
            Range array with disparities extended
        """
        processed = ranges.copy()
        n = len(processed)

        # Scan from left to right, looking for positive disparities
        # (near to far transitions)
        for i in range(n - 1):
            # Skip if current reading is zero (in safety bubble)
            if processed[i] < 0.01:
                continue

            diff = processed[i + 1] - processed[i]

            # Positive disparity: current is closer, next is farther
            # We need to extend the closer (current) reading to the right
            if diff > self.disparity_threshold:
                # Calculate extension based on the CLOSER distance
                closer_dist = processed[i]
                if closer_dist > 0.01:
                    # Arc length = distance * angle
                    # We need angle = car_width / distance
                    # Number of points = angle / angle_increment
                    extend_angle = self.car_width / closer_dist
                    extend_points = int(extend_angle / self.angle_increment)
                    extend_points = max(extend_points, 1)

                    # Extend the closer reading to the right
                    end_extend = min(n, i + 1 + extend_points)
                    for j in range(i + 1, end_extend):
                        # Only reduce the reading, never increase
                        processed[j] = min(processed[j], closer_dist)

            # Negative disparity: next is closer, current is farther
            # We need to extend the closer (next) reading to the left
            elif diff < -self.disparity_threshold:
                closer_dist = processed[i + 1]
                if closer_dist > 0.01:
                    extend_angle = self.car_width / closer_dist
                    extend_points = int(extend_angle / self.angle_increment)
                    extend_points = max(extend_points, 1)

                    # Extend the closer reading to the left
                    start_extend = max(0, i - extend_points + 1)
                    for j in range(start_extend, i + 1):
                        processed[j] = min(processed[j], closer_dist)

        return processed

    def find_max_gap(self, ranges: np.ndarray) -> tuple:
        """
        Find the largest contiguous gap of open space.

        A "gap" is a contiguous sequence of readings above the gap_threshold.
        We want the LARGEST gap because it gives us the most room to maneuver.

        Args:
            ranges: Processed range array (after bubble and disparity extension)

        Returns:
            Tuple of (start_index, end_index) of the largest gap.
            Returns (0, len-1) if no valid gap found (fallback).
        """
        n = len(ranges)

        # Create binary mask: 1 where range > threshold, 0 otherwise
        open_space = ranges > self.gap_threshold

        # Find contiguous gaps
        best_start = 0
        best_end = 0
        best_length = 0

        current_start = None

        for i in range(n):
            if open_space[i]:
                # Start of a new gap or continuation
                if current_start is None:
                    current_start = i
            else:
                # End of current gap
                if current_start is not None:
                    current_length = i - current_start
                    if current_length > best_length:
                        best_length = current_length
                        best_start = current_start
                        best_end = i - 1
                    current_start = None

        # Check if gap extends to the end
        if current_start is not None:
            current_length = n - current_start
            if current_length > best_length:
                best_length = current_length
                best_start = current_start
                best_end = n - 1

        # Fallback if no gap found - use center region
        if best_length == 0:
            center = n // 2
            quarter = n // 4
            best_start = center - quarter
            best_end = center + quarter
            self.get_logger().warn("No valid gap found, using center region")

        return best_start, best_end

    def find_best_point(self, ranges: np.ndarray, start_idx: int, end_idx: int) -> int:
        """
        Find the best point to aim for within the gap.

        Two strategies:
        1. "deepest": Aim for the point with maximum range (most clearance)
           - Pros: Maximizes distance from obstacles
           - Cons: Can cause oscillation if there are multiple deep points

        2. "center": Aim for the geometric center of the gap
           - Pros: Smooth, predictable behavior
           - Cons: Might not maximize clearance

        Args:
            ranges: Processed range array
            start_idx: Start index of the gap
            end_idx: End index of the gap

        Returns:
            Index of the best point to aim for
        """
        if start_idx >= end_idx:
            return start_idx

        gap_ranges = ranges[start_idx : end_idx + 1]

        if self.best_point_method == "deepest":
            # Find the point with maximum range within the gap
            local_best = np.argmax(gap_ranges)
            return start_idx + local_best
        else:
            # Use the center of the gap
            return (start_idx + end_idx) // 2

    def calculate_steering_angle(self, best_idx: int, num_readings: int) -> float:
        """
        Convert the best point index to a steering angle.

        LiDAR readings are arranged from right to left (negative to positive angle).
        The center index corresponds to straight ahead (0 steering).

        Steering angle = (best_idx - center_idx) * angle_increment

        This is then clamped to the maximum steering angle.

        Args:
            best_idx: Index of the target point
            num_readings: Total number of LiDAR readings

        Returns:
            Steering angle in radians (positive = left, negative = right)
        """
        center_idx = num_readings // 2

        # Calculate raw steering angle
        # Positive index offset -> positive angle -> steer left
        angle_offset = (best_idx - center_idx) * self.angle_increment

        # Clamp to maximum steering angle
        steering_angle = np.clip(
            angle_offset, -self.max_steering_angle, self.max_steering_angle
        )

        return float(steering_angle)

    def calculate_speed(self, closest_distance: float, steering_angle: float) -> float:
        """
        Calculate adaptive speed based on environment and steering.

        Speed is reduced when:
        1. Obstacles are close (need time to react)
        2. Steering angle is large (turning requires slower speed)

        This creates safer, more controlled behavior.

        Args:
            closest_distance: Distance to closest obstacle
            steering_angle: Current steering command

        Returns:
            Speed in m/s
        """
        # Distance-based speed scaling
        # Linearly interpolate between min and max speed based on distance
        distance_factor = np.clip(
            closest_distance / self.speed_distance_threshold, 0.0, 1.0
        )

        # Steering-based speed reduction
        # Slow down for sharp turns
        steering_factor = 1.0 - 0.5 * (abs(steering_angle) / self.max_steering_angle)

        # Combine factors
        speed = (
            self.min_speed
            + (self.max_speed - self.min_speed) * distance_factor * steering_factor
        )

        return float(speed)

    def scan_callback(self, msg: LaserScan) -> None:
        """
        Process LiDAR scan and publish drive command.

        This is the main algorithm loop, called for each LiDAR scan:
        1. Preprocess the LiDAR data (handle inf/nan, clip range)
        2. Find the closest obstacle
        3. Apply safety bubble around closest point
        4. Apply disparity extension to prevent corner clipping
        5. Find the largest gap in the processed data
        6. Find the best point to aim for in that gap
        7. Calculate steering angle to that point
        8. Calculate adaptive speed
        9. Publish drive command

        Args:
            msg: LaserScan message from LiDAR sensor
        """
        # Update LiDAR geometry from message (in case it differs from defaults)
        self.angle_min = msg.angle_min
        self.angle_increment = msg.angle_increment
        self.num_readings = len(msg.ranges)

        # =====================================================================
        # STEP 1: Preprocess LiDAR data
        # =====================================================================
        ranges = self.preprocess_lidar(msg.ranges)

        # =====================================================================
        # STEP 2: Find closest obstacle (before any modification)
        # =====================================================================
        closest_idx, closest_dist = self.find_closest_point(ranges)

        # =====================================================================
        # STEP 3: Apply safety bubble
        # Zero out readings near the closest point to ensure we don't
        # try to squeeze through a gap right next to an obstacle
        # =====================================================================
        ranges = self.apply_safety_bubble(ranges, closest_idx)

        # =====================================================================
        # STEP 4: Apply disparity extension
        # This is CRITICAL for safety - it prevents the car from trying to
        # drive through gaps that are too narrow for the car width
        # =====================================================================
        ranges = self.apply_disparity_extension(ranges)

        # =====================================================================
        # STEP 5: Find the largest gap
        # This is our drivable corridor - the widest open space
        # =====================================================================
        gap_start, gap_end = self.find_max_gap(ranges)

        # =====================================================================
        # STEP 6: Find the best point in the gap
        # Either the deepest point (most clearance) or the center
        # =====================================================================
        best_idx = self.find_best_point(ranges, gap_start, gap_end)

        # =====================================================================
        # STEP 7: Calculate steering angle
        # Convert the target point index to a steering command
        # =====================================================================
        steering_angle = self.calculate_steering_angle(best_idx, len(ranges))

        # =====================================================================
        # STEP 8: Calculate adaptive speed
        # Slow down when obstacles are close or turning sharply
        # =====================================================================
        speed = self.calculate_speed(closest_dist, steering_angle)

        # =====================================================================
        # STEP 9: Publish drive command
        # =====================================================================
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = "base_link"
        drive_msg.drive.speed = speed
        drive_msg.drive.steering_angle = steering_angle

        self.drive_pub.publish(drive_msg)


def main(args=None):
    """Main entry point for the Gap Follow node."""
    rclpy.init(args=args)
    node = GapFollowNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Gap Follow Node shutting down...")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
