#!/usr/bin/env python3
"""Dataset extraction script for YAX F1TENTH data collection.

This script extracts data from rosbag2 files and converts them into structured
datasets suitable for machine learning training.
"""

import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any

import rclpy
from rclpy.node import Node


class DatasetExtractor(Node):
    """Node for extracting datasets from rosbag2 files."""

    def __init__(self, bag_path, output_dir, topics=None):
        """Initialize the dataset extractor node.

        Args:
            bag_path: Path to the rosbag2 file
            output_dir: Directory to save extracted datasets
            topics: Optional list of specific topics to extract
        """
        super().__init__("dataset_extractor")
        self.bag_path = Path(bag_path)
        self.output_dir = Path(output_dir)
        self.topics = topics or []

        if not self.bag_path.exists():
            raise FileNotFoundError(f"Bag file not found: {self.bag_path}")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.get_logger().info(f"Bag file: {self.bag_path}")
        self.get_logger().info(f"Output directory: {self.output_dir}")
        if self.topics:
            self.get_logger().info(f"Topics to extract: {self.topics}")

    def extract(self) -> bool:
        """Extract data from the bag file.

        Returns:
            True if extraction was successful, False otherwise
        """
        try:
            self.get_logger().info("Starting dataset extraction...")
            # Extraction logic would be implemented here
            self.get_logger().info("Dataset extraction completed.")
            return True
        except Exception as e:
            self.get_logger().error(f"Extraction failed: {e}")
            return False


def main(args=None):
    """Main entry point for the dataset extraction script."""
    parser = argparse.ArgumentParser(description="Extract datasets from rosbag2 files")
    parser.add_argument("bag_file", help="Path to the rosbag2 file")
    parser.add_argument(
        "-o",
        "--output",
        default="./datasets",
        help="Output directory for extracted datasets (default: ./datasets)",
    )
    parser.add_argument(
        "-t", "--topics", nargs="+", help="Specific topics to extract (optional)"
    )
    parser.add_argument(
        "--format",
        choices=["csv", "hdf5", "npz"],
        default="csv",
        help="Output format for datasets (default: csv)",
    )

    parsed_args = parser.parse_args(args)

    rclpy.init(args=args)

    try:
        extractor = DatasetExtractor(
            bag_path=parsed_args.bag_file,
            output_dir=parsed_args.output,
            topics=parsed_args.topics,
        )

        success = extractor.extract()
        return 0 if success else 1

    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
