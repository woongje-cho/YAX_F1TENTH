#!/usr/bin/env python3
"""ROS2 bag recording script for YAX F1TENTH data collection.

This script records specified ROS2 topics to a rosbag2 file for later analysis
and dataset extraction.
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

import rclpy
from rclpy.node import Node


class BagRecorder(Node):
    """Node for recording ROS2 topics to a bag file."""

    def __init__(self, topics, output_dir, bag_name=None):
        """Initialize the bag recorder node.

        Args:
            topics: List of topic names to record
            output_dir: Directory to save the bag file
            bag_name: Optional custom name for the bag file
        """
        super().__init__("bag_recorder")
        self.topics = topics
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        if bag_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            bag_name = f"yax_recording_{timestamp}"

        self.bag_path = self.output_dir / bag_name

        self.get_logger().info(f"Recording topics: {self.topics}")
        self.get_logger().info(f"Output path: {self.bag_path}")


def main(args=None):
    """Main entry point for the bag recording script."""
    parser = argparse.ArgumentParser(description="Record ROS2 topics to a rosbag2 file")
    parser.add_argument("topics", nargs="+", help="Topic names to record")
    parser.add_argument(
        "-o",
        "--output",
        default="./bags",
        help="Output directory for bag files (default: ./bags)",
    )
    parser.add_argument(
        "-n", "--name", help="Custom name for the bag file (without extension)"
    )

    parsed_args = parser.parse_args(args)

    rclpy.init(args=args)

    try:
        recorder = BagRecorder(
            topics=parsed_args.topics,
            output_dir=parsed_args.output,
            bag_name=parsed_args.name,
        )

        recorder.get_logger().info("Bag recorder initialized. Press Ctrl+C to stop.")
        rclpy.spin(recorder)

    except KeyboardInterrupt:
        recorder.get_logger().info("Recording stopped by user.")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    finally:
        rclpy.shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())
