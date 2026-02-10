#!/usr/bin/env python3
"""
Pure Pursuit Node - Path tracking algorithm using pure pursuit control.

This node implements the pure pursuit algorithm for F1TENTH autonomous vehicles.
It loads waypoints from a CSV file, subscribes to vehicle odometry, and publishes
Ackermann steering commands to follow the desired path.

=== PURE PURSUIT ALGORITHM OVERVIEW ===

Pure pursuit is a geometric path tracking algorithm that:
1. Finds a "lookahead point" on the path at a fixed distance ahead of the vehicle
2. Computes the steering angle needed to drive in an arc to that point
3. The arc is determined by the curvature: kappa = 2 * sin(alpha) / L
   where alpha is the angle to the lookahead point and L is the lookahead distance

Key insight: The algorithm "looks ahead" to smooth out path tracking, similar to
how a human driver looks at the road ahead rather than directly in front.

References:
- R. Craig Coulter, "Implementation of the Pure Pursuit Path Tracking Algorithm", 1992
- F1TENTH Lab Documentation
"""

import csv
import math
from typing import List, Optional, Tuple

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import Point
from std_msgs.msg import Header


# =============================================================================
# WAYPOINT DATA STRUCTURE
# =============================================================================
class Waypoint:
    """
    Represents a single waypoint on the path.

    A waypoint stores its global position (x, y) and an optional target velocity.
    The velocity can be used for speed profiling - slowing down for curves, etc.
    """

    def __init__(self, x: float, y: float, velocity: Optional[float] = None):
        self.x = x
        self.y = y
        self.velocity = velocity  # Optional speed at this waypoint

    def distance_to(self, other_x: float, other_y: float) -> float:
        """Calculate Euclidean distance from this waypoint to a point."""
        return math.sqrt((self.x - other_x) ** 2 + (self.y - other_y) ** 2)


# =============================================================================
# PURE PURSUIT NODE
# =============================================================================
class PurePursuitNode(Node):
    """
    Pure Pursuit path tracking algorithm node.

    This node implements the complete pure pursuit control loop:
    1. Load waypoints from CSV at startup
    2. Subscribe to odometry for vehicle pose
    3. Transform waypoints to vehicle-local frame
    4. Find the lookahead point on the path
    5. Compute steering angle using pure pursuit geometry
    6. Publish drive commands

    The algorithm handles closed-loop tracks by wrapping around waypoint indices.
    """

    # =========================================================================
    # CONSTANTS
    # =========================================================================
    # F1TENTH vehicle parameters
    DEFAULT_WHEELBASE = 0.33  # Distance between front and rear axles [m]
    DEFAULT_MAX_STEERING = 0.43  # Maximum steering angle [rad] (~25 degrees)

    # Pure pursuit tuning
    DEFAULT_LOOKAHEAD_DIST = 1.0  # Base lookahead distance [m]
    MIN_LOOKAHEAD_DIST = 0.5  # Minimum lookahead (prevents oscillation)
    MAX_LOOKAHEAD_DIST = 2.5  # Maximum lookahead (maintains path accuracy)
    LOOKAHEAD_SPEED_GAIN = (
        0.5  # Gain for speed-dependent lookahead: L = base + gain * speed
    )

    # Safety
    DEFAULT_MAX_SPEED = 3.0  # Maximum speed [m/s]
    MIN_SPEED = 0.5  # Minimum speed to maintain [m/s]

    def __init__(self):
        """Initialize the Pure Pursuit node with parameters and ROS interfaces."""
        super().__init__("pure_pursuit_node")

        # =====================================================================
        # PARAMETER DECLARATION
        # =====================================================================
        # Declare all configurable parameters with defaults
        self.declare_parameter("waypoints_file", "")
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("drive_topic", "/drive_cmd")
        self.declare_parameter("lookahead_distance", self.DEFAULT_LOOKAHEAD_DIST)
        self.declare_parameter("wheelbase", self.DEFAULT_WHEELBASE)
        self.declare_parameter("max_speed", self.DEFAULT_MAX_SPEED)
        self.declare_parameter("max_steering_angle", self.DEFAULT_MAX_STEERING)
        self.declare_parameter("dynamic_lookahead", True)  # Scale lookahead with speed
        self.declare_parameter("control_rate", 20.0)  # Control loop frequency [Hz]

        # =====================================================================
        # GET PARAMETERS
        # =====================================================================
        self.waypoints_file = self.get_parameter("waypoints_file").value
        self.odom_topic = self.get_parameter("odom_topic").value
        self.drive_topic = self.get_parameter("drive_topic").value
        self.base_lookahead = self.get_parameter("lookahead_distance").value
        self.wheelbase = self.get_parameter("wheelbase").value
        self.max_speed = self.get_parameter("max_speed").value
        self.max_steering_angle = self.get_parameter("max_steering_angle").value
        self.dynamic_lookahead_enabled = self.get_parameter("dynamic_lookahead").value
        control_rate = self.get_parameter("control_rate").value

        # =====================================================================
        # STATE VARIABLES
        # =====================================================================
        self.waypoints: List[Waypoint] = []  # Loaded path waypoints
        self.current_pose = None  # Latest vehicle pose from odometry
        self.current_velocity = 0.0  # Current vehicle speed [m/s]
        self.nearest_waypoint_idx = 0  # Index of closest waypoint (for efficiency)
        self.is_path_loaded = False  # Flag to track if waypoints are loaded

        # =====================================================================
        # LOAD WAYPOINTS FROM CSV
        # =====================================================================
        if self.waypoints_file:
            self._load_waypoints(self.waypoints_file)
        else:
            self.get_logger().warn(
                "No waypoints_file parameter provided! "
                "Set the 'waypoints_file' parameter to a CSV path."
            )

        # =====================================================================
        # ROS SUBSCRIBERS
        # =====================================================================
        # Subscribe to odometry for vehicle pose and velocity
        self.odom_sub = self.create_subscription(
            Odometry, self.odom_topic, self._odom_callback, 10
        )

        # =====================================================================
        # ROS PUBLISHERS
        # =====================================================================
        # Publish Ackermann drive commands (steering + speed)
        self.drive_pub = self.create_publisher(
            AckermannDriveStamped, self.drive_topic, 10
        )

        # =====================================================================
        # CONTROL LOOP TIMER
        # =====================================================================
        # Create timer for the main control loop
        timer_period = 1.0 / control_rate
        self.timer = self.create_timer(timer_period, self._control_loop)

        # =====================================================================
        # STARTUP LOG
        # =====================================================================
        self.get_logger().info(
            f"Pure Pursuit Node initialized:\n"
            f"  Waypoints: {len(self.waypoints)} points loaded\n"
            f"  Lookahead: {self.base_lookahead}m (dynamic: {self.dynamic_lookahead_enabled})\n"
            f"  Wheelbase: {self.wheelbase}m\n"
            f"  Max speed: {self.max_speed} m/s\n"
            f"  Max steering: {math.degrees(self.max_steering_angle):.1f} degrees"
        )

    # =========================================================================
    # WAYPOINT LOADING
    # =========================================================================
    def _load_waypoints(self, filepath: str) -> None:
        """
        Load waypoints from a CSV file.

        Expected CSV format:
            x, y [, velocity]

        The velocity column is optional. If not provided, max_speed is used.
        Lines starting with '#' are treated as comments.

        Args:
            filepath: Path to the CSV file containing waypoints
        """
        try:
            with open(filepath, "r") as f:
                reader = csv.reader(f)

                for row_num, row in enumerate(reader, start=1):
                    # Skip empty lines and comments
                    if not row or row[0].strip().startswith("#"):
                        continue

                    try:
                        # Parse x, y coordinates (required)
                        x = float(row[0].strip())
                        y = float(row[1].strip())

                        # Parse optional velocity
                        velocity = None
                        if len(row) >= 3 and row[2].strip():
                            velocity = float(row[2].strip())

                        self.waypoints.append(Waypoint(x, y, velocity))

                    except (ValueError, IndexError) as e:
                        self.get_logger().warn(
                            f"Skipping invalid waypoint at line {row_num}: {row} ({e})"
                        )

            self.is_path_loaded = len(self.waypoints) > 0

            if self.is_path_loaded:
                self.get_logger().info(
                    f"Loaded {len(self.waypoints)} waypoints from {filepath}"
                )
            else:
                self.get_logger().error(f"No valid waypoints found in {filepath}")

        except FileNotFoundError:
            self.get_logger().error(f"Waypoints file not found: {filepath}")
        except Exception as e:
            self.get_logger().error(f"Error loading waypoints: {e}")

    # =========================================================================
    # ODOMETRY CALLBACK
    # =========================================================================
    def _odom_callback(self, msg: Odometry) -> None:
        """
        Process odometry message to update vehicle state.

        Extracts:
        - Vehicle pose (position and orientation)
        - Current velocity (for dynamic lookahead calculation)

        Args:
            msg: Odometry message from the simulator or localization
        """
        self.current_pose = msg.pose.pose

        # Extract linear velocity magnitude from twist
        # Note: In odom frame, this gives the velocity in the vehicle's direction
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        self.current_velocity = math.sqrt(vx**2 + vy**2)

    # =========================================================================
    # QUATERNION TO YAW CONVERSION
    # =========================================================================
    def _quaternion_to_yaw(self, orientation) -> float:
        """
        Convert quaternion orientation to yaw angle (heading).

        The yaw angle represents the vehicle's heading in the global frame,
        measured counter-clockwise from the positive x-axis.

        Formula derivation:
        For a rotation purely about the z-axis (yaw only):
            q = [cos(yaw/2), 0, 0, sin(yaw/2)]
        The yaw can be recovered using atan2.

        Args:
            orientation: Quaternion from pose message (has x, y, z, w attributes)

        Returns:
            Yaw angle in radians [-pi, pi]
        """
        # Extract quaternion components
        qx = orientation.x
        qy = orientation.y
        qz = orientation.z
        qw = orientation.w

        # Compute yaw from quaternion
        # This is the standard formula for yaw from a quaternion
        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return yaw

    # =========================================================================
    # COORDINATE TRANSFORMATION
    # =========================================================================
    def _transform_to_vehicle_frame(
        self, wp_x: float, wp_y: float, veh_x: float, veh_y: float, heading: float
    ) -> Tuple[float, float]:
        """
        Transform a global waypoint to the vehicle's local coordinate frame.

        The vehicle frame has:
        - Origin at the vehicle's rear axle (or center, depending on odometry)
        - X-axis pointing forward (direction of travel)
        - Y-axis pointing left

        Transformation steps:
        1. Translate: shift origin to vehicle position
        2. Rotate: align axes with vehicle heading (rotate by -heading)

        Args:
            wp_x, wp_y: Waypoint position in global frame
            veh_x, veh_y: Vehicle position in global frame
            heading: Vehicle heading (yaw) in radians

        Returns:
            (local_x, local_y): Waypoint position in vehicle frame
                - local_x > 0 means waypoint is ahead of vehicle
                - local_y > 0 means waypoint is to the left
        """
        # Step 1: Translate to vehicle origin
        dx = wp_x - veh_x
        dy = wp_y - veh_y

        # Step 2: Rotate by negative heading to align with vehicle frame
        # Rotation matrix for angle -heading:
        # [cos(-h), -sin(-h)]   [cos(h),  sin(h)]
        # [sin(-h),  cos(-h)] = [-sin(h), cos(h)]
        cos_h = math.cos(heading)
        sin_h = math.sin(heading)

        local_x = dx * cos_h + dy * sin_h
        local_y = -dx * sin_h + dy * cos_h

        return local_x, local_y

    # =========================================================================
    # LOOKAHEAD DISTANCE CALCULATION
    # =========================================================================
    def _get_lookahead_distance(self) -> float:
        """
        Calculate the lookahead distance, optionally scaling with speed.

        Dynamic lookahead improves tracking:
        - At low speed: shorter lookahead for tighter curves
        - At high speed: longer lookahead for stability

        Formula: L = L_base + k * v

        Returns:
            Lookahead distance in meters
        """
        if not self.dynamic_lookahead_enabled:
            return self.base_lookahead

        # Scale lookahead with speed
        dynamic_L = (
            self.base_lookahead + self.LOOKAHEAD_SPEED_GAIN * self.current_velocity
        )

        # Clamp to reasonable bounds
        return max(self.MIN_LOOKAHEAD_DIST, min(dynamic_L, self.MAX_LOOKAHEAD_DIST))

    # =========================================================================
    # FIND NEAREST WAYPOINT
    # =========================================================================
    def _find_nearest_waypoint(self, veh_x: float, veh_y: float) -> int:
        """
        Find the index of the nearest waypoint to the vehicle.

        Optimization: We search starting from the previous nearest waypoint,
        assuming the vehicle moves forward along the path. This makes the
        search O(1) amortized instead of O(n).

        Args:
            veh_x, veh_y: Vehicle position in global frame

        Returns:
            Index of the nearest waypoint
        """
        if not self.waypoints:
            return 0

        num_waypoints = len(self.waypoints)
        min_dist = float("inf")
        nearest_idx = self.nearest_waypoint_idx

        # Search in a window around the current nearest waypoint
        # This handles both forward progress and minor backtracking
        search_window = min(50, num_waypoints // 2)

        for offset in range(-search_window // 4, search_window):
            # Wrap around for closed-loop tracks
            idx = (self.nearest_waypoint_idx + offset) % num_waypoints
            dist = self.waypoints[idx].distance_to(veh_x, veh_y)

            if dist < min_dist:
                min_dist = dist
                nearest_idx = idx

        return nearest_idx

    # =========================================================================
    # FIND LOOKAHEAD POINT
    # =========================================================================
    def _find_lookahead_point(
        self, veh_x: float, veh_y: float, heading: float, lookahead_dist: float
    ) -> Optional[Tuple[float, float, float]]:
        """
        Find the lookahead point on the path.

        The lookahead point is the intersection of:
        - A circle of radius L centered on the vehicle
        - The path ahead of the vehicle

        We find this by searching waypoints ahead of the nearest point until
        we find one that is approximately at the lookahead distance.

        Args:
            veh_x, veh_y: Vehicle position in global frame
            heading: Vehicle heading in radians
            lookahead_dist: Target lookahead distance

        Returns:
            (local_x, local_y, target_velocity) of lookahead point in vehicle frame,
            or None if no valid lookahead point found
        """
        if not self.waypoints:
            return None

        num_waypoints = len(self.waypoints)

        # Find the nearest waypoint as starting point
        self.nearest_waypoint_idx = self._find_nearest_waypoint(veh_x, veh_y)

        # Search forward from nearest waypoint to find lookahead point
        # We look for the first waypoint that is >= lookahead distance away
        for i in range(num_waypoints):
            # Wrap around for closed-loop tracks
            idx = (self.nearest_waypoint_idx + i) % num_waypoints
            wp = self.waypoints[idx]

            dist = wp.distance_to(veh_x, veh_y)

            if dist >= lookahead_dist:
                # Found a waypoint at or beyond lookahead distance
                # Transform to vehicle frame
                local_x, local_y = self._transform_to_vehicle_frame(
                    wp.x, wp.y, veh_x, veh_y, heading
                )

                # Only consider points ahead of the vehicle (positive x)
                if local_x > 0:
                    # Get velocity from waypoint, or use max_speed
                    target_vel = (
                        wp.velocity if wp.velocity is not None else self.max_speed
                    )
                    return local_x, local_y, target_vel

        # If no point found ahead at lookahead distance, use the farthest ahead point
        # This handles cases where the vehicle is far from the path
        best_point = None
        best_x = -float("inf")

        for i in range(num_waypoints):
            idx = (self.nearest_waypoint_idx + i) % num_waypoints
            wp = self.waypoints[idx]

            local_x, local_y = self._transform_to_vehicle_frame(
                wp.x, wp.y, veh_x, veh_y, heading
            )

            # Find the point that is farthest ahead within lookahead
            if local_x > best_x and local_x > 0:
                best_x = local_x
                target_vel = wp.velocity if wp.velocity is not None else self.max_speed
                best_point = (local_x, local_y, target_vel)

        return best_point

    # =========================================================================
    # PURE PURSUIT STEERING CALCULATION
    # =========================================================================
    def _compute_steering_angle(
        self, lookahead_x: float, lookahead_y: float, lookahead_dist: float
    ) -> float:
        """
        Compute the steering angle using the pure pursuit formula.

        === PURE PURSUIT GEOMETRY ===

        Given a lookahead point (x, y) in the vehicle frame:

        1. The angle to the lookahead point is:
           alpha = atan2(y, x)

        2. The curvature of the arc to reach the lookahead point is:
           kappa = 2 * sin(alpha) / L
           where L is the distance to the lookahead point

        3. For an Ackermann-steered vehicle, the steering angle is:
           delta = atan(wheelbase * kappa)
                 = atan(2 * wheelbase * sin(alpha) / L)

        Intuition:
        - If lookahead is straight ahead (y=0), steering = 0
        - If lookahead is to the left (y>0), steer left (positive)
        - Larger y relative to x means sharper turn

        Args:
            lookahead_x, lookahead_y: Lookahead point in vehicle frame
            lookahead_dist: Actual distance to the lookahead point

        Returns:
            Steering angle in radians (positive = left, negative = right)
        """
        # Calculate angle to lookahead point
        alpha = math.atan2(lookahead_y, lookahead_x)

        # Pure pursuit steering formula
        # steering = atan(2 * L_wheelbase * sin(alpha) / L_lookahead)
        steering = math.atan2(2.0 * self.wheelbase * math.sin(alpha), lookahead_dist)

        return steering

    # =========================================================================
    # MAIN CONTROL LOOP
    # =========================================================================
    def _control_loop(self) -> None:
        """
        Execute the pure pursuit control algorithm.

        This is called periodically by the timer. It:
        1. Checks if we have valid pose and waypoints
        2. Finds the lookahead point
        3. Computes the steering angle
        4. Publishes the drive command
        """
        # =====================================================================
        # CHECK PRECONDITIONS
        # =====================================================================
        if self.current_pose is None:
            self.get_logger().debug(
                "Waiting for odometry...", throttle_duration_sec=2.0
            )
            return

        if not self.is_path_loaded:
            self.get_logger().warn("No waypoints loaded!", throttle_duration_sec=5.0)
            self._publish_stop_command()
            return

        # =====================================================================
        # EXTRACT VEHICLE STATE
        # =====================================================================
        veh_x = self.current_pose.position.x
        veh_y = self.current_pose.position.y
        heading = self._quaternion_to_yaw(self.current_pose.orientation)

        # =====================================================================
        # CALCULATE LOOKAHEAD DISTANCE
        # =====================================================================
        lookahead_dist = self._get_lookahead_distance()

        # =====================================================================
        # FIND LOOKAHEAD POINT
        # =====================================================================
        lookahead_result = self._find_lookahead_point(
            veh_x, veh_y, heading, lookahead_dist
        )

        if lookahead_result is None:
            # Vehicle is likely off-track or path is too short
            self.get_logger().warn(
                "Could not find valid lookahead point. Vehicle may be off-track.",
                throttle_duration_sec=1.0,
            )
            self._publish_stop_command()
            return

        local_x, local_y, target_velocity = lookahead_result

        # Actual distance to the lookahead point (may differ from target lookahead_dist)
        actual_lookahead = math.sqrt(local_x**2 + local_y**2)

        # =====================================================================
        # COMPUTE STEERING ANGLE
        # =====================================================================
        steering_angle = self._compute_steering_angle(
            local_x, local_y, actual_lookahead
        )

        # Clamp steering to maximum allowable angle
        steering_angle = max(
            -self.max_steering_angle, min(steering_angle, self.max_steering_angle)
        )

        # =====================================================================
        # COMPUTE SPEED
        # =====================================================================
        # Use the target velocity from waypoint, clamped to max_speed
        speed = min(target_velocity, self.max_speed)

        # Optionally reduce speed for sharp turns (simple heuristic)
        # This improves stability in tight corners
        steering_ratio = abs(steering_angle) / self.max_steering_angle
        if steering_ratio > 0.5:
            # Reduce speed proportionally for sharp turns
            speed_reduction = 0.5 * (steering_ratio - 0.5) / 0.5  # 0 to 0.5 reduction
            speed = max(self.MIN_SPEED, speed * (1.0 - speed_reduction))

        # =====================================================================
        # PUBLISH DRIVE COMMAND
        # =====================================================================
        self._publish_drive_command(speed, steering_angle)

        # =====================================================================
        # DEBUG LOGGING
        # =====================================================================
        self.get_logger().debug(
            f"Pose: ({veh_x:.2f}, {veh_y:.2f}, {math.degrees(heading):.1f}deg) | "
            f"Lookahead: {actual_lookahead:.2f}m at ({local_x:.2f}, {local_y:.2f}) | "
            f"Steering: {math.degrees(steering_angle):.1f}deg | "
            f"Speed: {speed:.2f} m/s"
        )

    # =========================================================================
    # DRIVE COMMAND PUBLISHING
    # =========================================================================
    def _publish_drive_command(self, speed: float, steering_angle: float) -> None:
        """
        Publish an AckermannDriveStamped command.

        Args:
            speed: Desired speed in m/s
            steering_angle: Desired steering angle in radians
        """
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = "base_link"
        drive_msg.drive.speed = float(speed)
        drive_msg.drive.steering_angle = float(steering_angle)

        self.drive_pub.publish(drive_msg)

    def _publish_stop_command(self) -> None:
        """Publish a command to stop the vehicle."""
        self._publish_drive_command(0.0, 0.0)


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================
def main(args=None):
    """
    Main entry point for the Pure Pursuit node.
    
    Usage:
        ros2 run yax_autonomy pure_pursuit_node --ros-args \
            -p waypoints_file:=/path/to/waypoints.csv \
            -p lookahead_distance:=1.0 \
            -p max_speed:=2.0
    """
    rclpy.init(args=args)
    node = PurePursuitNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Pure Pursuit node stopped by user")
    finally:
        # Ensure the vehicle stops on shutdown
        node._publish_stop_command()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
