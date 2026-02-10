"""Camera processor node for image preprocessing and filtering."""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2


class CameraProcessorNode(Node):
    """Node for processing camera sensor data."""

    def __init__(self):
        """Initialize the camera processor node."""
        super().__init__("camera_processor_node")

        # Declare parameters
        self.declare_parameter("input_topic", "/camera/image_raw")
        self.declare_parameter("output_topic", "/camera/image_processed")
        self.declare_parameter("enable_blur", False)
        self.declare_parameter("blur_kernel_size", 5)
        self.declare_parameter("enable_equalization", False)

        # Get parameters
        self.input_topic = self.get_parameter("input_topic").value
        self.output_topic = self.get_parameter("output_topic").value
        self.enable_blur = self.get_parameter("enable_blur").value
        self.blur_kernel_size = self.get_parameter("blur_kernel_size").value
        self.enable_equalization = self.get_parameter("enable_equalization").value

        # Initialize CV bridge
        self.bridge = CvBridge()

        # Create subscription and publisher
        self.subscription = self.create_subscription(
            Image, self.input_topic, self.image_callback, 10
        )
        self.publisher = self.create_publisher(Image, self.output_topic, 10)

        self.get_logger().info(
            f"Camera Processor Node initialized\n"
            f"  Input: {self.input_topic}\n"
            f"  Output: {self.output_topic}\n"
            f"  Blur: {self.enable_blur} (kernel={self.blur_kernel_size})\n"
            f"  Equalization: {self.enable_equalization}"
        )

    def image_callback(self, msg: Image) -> None:
        """
        Process incoming Image message.

        Args:
            msg: Image message from camera
        """
        try:
            # Convert ROS Image to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

            # Apply preprocessing
            processed_image = cv_image.copy()

            if self.enable_blur:
                # Ensure kernel size is odd
                kernel_size = self.blur_kernel_size
                if kernel_size % 2 == 0:
                    kernel_size += 1
                processed_image = cv2.GaussianBlur(
                    processed_image, (kernel_size, kernel_size), 0
                )

            if self.enable_equalization:
                # Convert to grayscale for equalization
                gray = cv2.cvtColor(processed_image, cv2.COLOR_BGR2GRAY)
                equalized = cv2.equalizeHist(gray)
                # Convert back to BGR
                processed_image = cv2.cvtColor(equalized, cv2.COLOR_GRAY2BGR)

            # Convert back to ROS Image
            output_msg = self.bridge.cv2_to_imgmsg(processed_image, encoding="bgr8")
            output_msg.header = msg.header

            self.publisher.publish(output_msg)

        except Exception as e:
            self.get_logger().error(f"Error processing image: {e}")


def main(args=None):
    """Main entry point for the camera processor node."""
    rclpy.init(args=args)
    node = CameraProcessorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
