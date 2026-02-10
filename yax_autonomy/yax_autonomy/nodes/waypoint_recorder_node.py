#!/usr/bin/env python3
"""
Waypoint Recorder Node - Records vehicle trajectory for path planning.

This node subscribes to vehicle odometry and records waypoints at regular
intervals or distances. The recorded waypoints can be saved to a file for
later use in path tracking algorithms.
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
import json
import os
from datetime import datetime


class WaypointRecorderNode(Node):
    """Waypoint recording node."""

    def __init__(self):
        """Initialize the Waypoint Recorder node."""
        super().__init__("waypoint_recorder_node")

        # Declare parameters
        self.declare_parameter("odom_topic", "/odom")
        self.declare_parameter("path_topic", "/recorded_path")
        self.declare_parameter("record_distance", 0.1)  # Record every 0.1m
        self.declare_parameter("output_dir", "/tmp/waypoints")

        # Get parameters
        self.odom_topic = self.get_parameter("odom_topic").value
        self.path_topic = self.get_parameter("path_topic").value
        self.record_distance = self.get_parameter("record_distance").value
        self.output_dir = self.get_parameter("output_dir").value

        # State variables
        self.waypoints = []
        self.last_recorded_pose = None
        self.is_recording = False

        # Create subscribers and publishers
        self.odom_sub = self.create_subscription(
            Odometry, self.odom_topic, self.odom_callback, 10
        )

        self.path_pub = self.create_publisher(Path, self.path_topic, 10)

        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)

        self.get_logger().info(
            f"Waypoint Recorder Node initialized. Output directory: {self.output_dir}"
        )

    def odom_callback(self, msg: Odometry) -> None:
        """
        Process odometry data and record waypoints.

        Args:
            msg: Odometry message
        """
        pose = msg.pose.pose

        # Check if we should record this waypoint
        if self.last_recorded_pose is None:
            self.record_waypoint(msg)
            self.last_recorded_pose = pose
        else:
            # Calculate distance from last recorded pose
            dx = pose.position.x - self.last_recorded_pose.position.x
            dy = pose.position.y - self.last_recorded_pose.position.y
            distance = (dx**2 + dy**2) ** 0.5

            if distance >= self.record_distance:
                self.record_waypoint(msg)
                self.last_recorded_pose = pose

    def record_waypoint(self, msg: Odometry) -> None:
        """
        Record a waypoint from odometry message.

        Args:
            msg: Odometry message
        """
        pose_stamped = PoseStamped()
        pose_stamped.header = msg.header
        pose_stamped.pose = msg.pose.pose

        self.waypoints.append(pose_stamped)

        # Publish current path
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = "map"
        path_msg.poses = self.waypoints

        self.path_pub.publish(path_msg)

        self.get_logger().debug(
            f"Recorded waypoint {len(self.waypoints)}: "
            f"({pose_stamped.pose.position.x:.2f}, "
            f"{pose_stamped.pose.position.y:.2f})"
        )

    def save_waypoints(self, filename: str = None) -> None:
        """
        Save recorded waypoints to a file.

        Args:
            filename: Output filename (default: timestamp-based)
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"waypoints_{timestamp}.json"

        filepath = os.path.join(self.output_dir, filename)

        waypoint_data = []
        for wp in self.waypoints:
            waypoint_data.append(
                {
                    "x": float(wp.pose.position.x),
                    "y": float(wp.pose.position.y),
                    "z": float(wp.pose.position.z),
                    "qx": float(wp.pose.orientation.x),
                    "qy": float(wp.pose.orientation.y),
                    "qz": float(wp.pose.orientation.z),
                    "qw": float(wp.pose.orientation.w),
                }
            )

        with open(filepath, "w") as f:
            json.dump(waypoint_data, f, indent=2)

        self.get_logger().info(f"Saved {len(self.waypoints)} waypoints to {filepath}")

    def clear_waypoints(self) -> None:
        """Clear all recorded waypoints."""
        self.waypoints = []
        self.last_recorded_pose = None
        self.get_logger().info("Cleared all waypoints")


def main(args=None):
    """Main entry point for the Waypoint Recorder node."""
    rclpy.init(args=args)
    node = WaypointRecorderNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        # Save waypoints before exiting
        node.save_waypoints()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
