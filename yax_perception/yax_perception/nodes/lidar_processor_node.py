"""LiDAR processor node for filtering and preprocessing point cloud data."""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


class LiDARProcessorNode(Node):
    """Node for processing LiDAR sensor data."""

    def __init__(self):
        """Initialize the LiDAR processor node."""
        super().__init__("lidar_processor_node")

        # Declare parameters
        self.declare_parameter("input_topic", "/scan")
        self.declare_parameter("output_topic", "/scan/filtered")
        self.declare_parameter("min_range", 0.1)
        self.declare_parameter("max_range", 30.0)

        # Get parameters
        self.input_topic = self.get_parameter("input_topic").value
        self.output_topic = self.get_parameter("output_topic").value
        self.min_range = self.get_parameter("min_range").value
        self.max_range = self.get_parameter("max_range").value

        # Create subscription and publisher
        self.subscription = self.create_subscription(
            LaserScan, self.input_topic, self.scan_callback, 10
        )
        self.publisher = self.create_publisher(LaserScan, self.output_topic, 10)

        self.get_logger().info(
            f"LiDAR Processor Node initialized\n"
            f"  Input: {self.input_topic}\n"
            f"  Output: {self.output_topic}\n"
            f"  Range: [{self.min_range}, {self.max_range}]"
        )

    def scan_callback(self, msg: LaserScan) -> None:
        """
        Process incoming LaserScan message.

        Args:
            msg: LaserScan message from sensor
        """
        # Filter ranges based on min/max range
        filtered_ranges = []
        for r in msg.ranges:
            if self.min_range <= r <= self.max_range:
                filtered_ranges.append(r)
            else:
                filtered_ranges.append(float("inf"))

        # Create filtered message
        filtered_msg = LaserScan()
        filtered_msg.header = msg.header
        filtered_msg.angle_min = msg.angle_min
        filtered_msg.angle_max = msg.angle_max
        filtered_msg.angle_increment = msg.angle_increment
        filtered_msg.time_increment = msg.time_increment
        filtered_msg.scan_time = msg.scan_time
        filtered_msg.range_min = self.min_range
        filtered_msg.range_max = self.max_range
        filtered_msg.ranges = filtered_ranges
        filtered_msg.intensities = msg.intensities

        self.publisher.publish(filtered_msg)


def main(args=None):
    """Main entry point for the LiDAR processor node."""
    rclpy.init(args=args)
    node = LiDARProcessorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
