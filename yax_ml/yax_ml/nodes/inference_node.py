"""ROS2 node for ML model inference with ONNX Runtime and TensorRT support."""

import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from sensor_msgs.msg import Image

try:
    import onnxruntime as ort
except ImportError:
    ort = None


# ImageNet normalization constants
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class InferenceNode(Node):
    """Node for running E2E driving ML inference on camera inputs.

    This node subscribes to camera images, runs inference using an ONNX model,
    and publishes steering commands. Supports TensorRT, CUDA, and CPU execution
    providers with automatic fallback.

    Parameters
    ----------
    model_path : str
        Path to the ONNX model file.
    input_width : int
        Width of the model input (default: 224).
    input_height : int
        Height of the model input (default: 224).
    max_speed : float
        Maximum speed for driving commands (default: 2.0 m/s).
    use_tensorrt : bool
        Whether to attempt TensorRT provider (default: True).
    steering_scale : float
        Scale factor for steering output (default: 1.0).
    output_speed : bool
        Whether model outputs speed as second output (default: False).
    """

    def __init__(self):
        super().__init__("inference_node")

        # Declare parameters
        self.declare_parameter("model_path", "")
        self.declare_parameter("input_width", 224)
        self.declare_parameter("input_height", 224)
        self.declare_parameter("max_speed", 2.0)
        self.declare_parameter("use_tensorrt", True)
        self.declare_parameter("steering_scale", 1.0)
        self.declare_parameter("output_speed", False)
        self.declare_parameter("log_inference_time", True)

        # Get parameters
        self.model_path = (
            self.get_parameter("model_path").get_parameter_value().string_value
        )
        self.input_width = (
            self.get_parameter("input_width").get_parameter_value().integer_value
        )
        self.input_height = (
            self.get_parameter("input_height").get_parameter_value().integer_value
        )
        self.max_speed = (
            self.get_parameter("max_speed").get_parameter_value().double_value
        )
        self.use_tensorrt = (
            self.get_parameter("use_tensorrt").get_parameter_value().bool_value
        )
        self.steering_scale = (
            self.get_parameter("steering_scale").get_parameter_value().double_value
        )
        self.output_speed = (
            self.get_parameter("output_speed").get_parameter_value().bool_value
        )
        self.log_inference_time = (
            self.get_parameter("log_inference_time").get_parameter_value().bool_value
        )

        # Initialize cv_bridge
        self.bridge = CvBridge()

        # Initialize ONNX session
        self.session: Optional[ort.InferenceSession] = None
        self.input_name: Optional[str] = None
        self.output_names: Optional[List[str]] = None
        self._model_loaded = False

        # Load the model
        if not self._load_model():
            self.get_logger().error(
                "Failed to load model. Node will run but inference is disabled."
            )
        else:
            self._model_loaded = True
            self.get_logger().info(
                f"Model loaded successfully. Input: {self.input_name}, "
                f"Outputs: {self.output_names}"
            )

        # Inference timing stats
        self._inference_times: List[float] = []
        self._max_timing_samples = 100

        # Create subscriptions
        self.image_sub = self.create_subscription(
            Image, "/camera/color/image_raw", self.image_callback, 10
        )

        # Create publishers
        self.drive_pub = self.create_publisher(AckermannDriveStamped, "/drive_cmd", 10)

        self.get_logger().info(
            f"Inference node initialized. "
            f"Input size: {self.input_width}x{self.input_height}, "
            f"Max speed: {self.max_speed} m/s"
        )

    def _get_execution_providers(self) -> List[Tuple[str, dict]]:
        """Get ordered list of execution providers based on configuration.

        Returns
        -------
        List[Tuple[str, dict]]
            List of (provider_name, options) tuples in priority order.
        """
        providers = []

        if self.use_tensorrt:
            # TensorRT provider with optimizations
            trt_options = {
                "trt_max_workspace_size": 2147483648,  # 2GB
                "trt_fp16_enable": True,
                "trt_engine_cache_enable": True,
                "trt_engine_cache_path": "/tmp/trt_cache",
            }
            providers.append(("TensorrtExecutionProvider", trt_options))

        # CUDA provider as fallback
        cuda_options = {
            "device_id": 0,
            "arena_extend_strategy": "kNextPowerOfTwo",
            "gpu_mem_limit": 2 * 1024 * 1024 * 1024,  # 2GB
            "cudnn_conv_algo_search": "EXHAUSTIVE",
        }
        providers.append(("CUDAExecutionProvider", cuda_options))

        # CPU provider as final fallback
        providers.append(("CPUExecutionProvider", {}))

        return providers

    def _load_model(self) -> bool:
        """Load the ONNX model with the best available execution provider.

        Returns
        -------
        bool
            True if model loaded successfully, False otherwise.
        """
        if ort is None:
            self.get_logger().error(
                "ONNX Runtime is not installed. "
                "Install with: pip install onnxruntime-gpu"
            )
            return False

        if not self.model_path:
            self.get_logger().error(
                "Model path is not set. Set the 'model_path' parameter."
            )
            return False

        model_file = Path(self.model_path)
        if not model_file.exists():
            self.get_logger().error(f"Model file not found: {self.model_path}")
            return False

        if not model_file.suffix.lower() == ".onnx":
            self.get_logger().warning(
                f"Model file does not have .onnx extension: {model_file.suffix}"
            )

        # Get available providers
        available_providers = ort.get_available_providers()
        self.get_logger().info(f"Available ONNX providers: {available_providers}")

        # Build provider list based on availability
        requested_providers = self._get_execution_providers()
        active_providers = []

        for provider_name, options in requested_providers:
            if provider_name in available_providers:
                active_providers.append((provider_name, options))
            else:
                self.get_logger().debug(f"Provider not available: {provider_name}")

        if not active_providers:
            self.get_logger().error("No execution providers available!")
            return False

        self.get_logger().info(f"Using providers: {[p[0] for p in active_providers]}")

        try:
            # Create session options
            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = (
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            )

            # Create inference session
            self.session = ort.InferenceSession(
                str(model_file),
                sess_options=sess_options,
                providers=active_providers,
            )

            # Get input/output names
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [out.name for out in self.session.get_outputs()]

            # Log the actual provider being used
            actual_provider = self.session.get_providers()[0]
            self.get_logger().info(f"Model loaded with provider: {actual_provider}")

            # Validate input shape
            input_shape = self.session.get_inputs()[0].shape
            self.get_logger().info(f"Model input shape: {input_shape}")

            return True

        except Exception as e:
            self.get_logger().error(f"Failed to load ONNX model: {e}")
            return False

    def preprocess(self, cv_image: np.ndarray) -> np.ndarray:
        """Preprocess image for model inference.

        Converts BGR to RGB, resizes, normalizes with ImageNet stats,
        and transposes to NCHW format.

        Parameters
        ----------
        cv_image : np.ndarray
            Input image in BGR format (from cv_bridge).

        Returns
        -------
        np.ndarray
            Preprocessed image tensor in NCHW format with batch dimension.
        """
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

        # Resize to model input size
        resized = cv2.resize(
            rgb_image,
            (self.input_width, self.input_height),
            interpolation=cv2.INTER_LINEAR,
        )

        # Convert to float32 and normalize to [0, 1]
        normalized = resized.astype(np.float32) / 255.0

        # Apply ImageNet normalization: (x - mean) / std
        normalized = (normalized - IMAGENET_MEAN) / IMAGENET_STD

        # Transpose from HWC to CHW format
        chw_image = np.transpose(normalized, (2, 0, 1))

        # Add batch dimension: (C, H, W) -> (1, C, H, W)
        batch_image = np.expand_dims(chw_image, axis=0)

        return batch_image.astype(np.float32)

    def _interpret_output(self, outputs: List[np.ndarray]) -> Tuple[float, float]:
        """Interpret model outputs as steering and speed commands.

        Parameters
        ----------
        outputs : List[np.ndarray]
            List of model output tensors.

        Returns
        -------
        Tuple[float, float]
            (steering_angle, speed) tuple.
        """
        # First output is always steering angle (in radians)
        steering_output = outputs[0]

        # Handle different output shapes
        if steering_output.ndim > 1:
            steering_angle = float(steering_output.flatten()[0])
        else:
            steering_angle = (
                float(steering_output[0])
                if steering_output.size > 0
                else float(steering_output)
            )

        # Apply steering scale
        steering_angle = steering_angle * self.steering_scale

        # Clamp steering to reasonable range (-0.4 to 0.4 radians typical for F1TENTH)
        steering_angle = np.clip(steering_angle, -0.4, 0.4)

        # Get speed from second output or use max_speed
        if self.output_speed and len(outputs) > 1:
            speed_output = outputs[1]
            if speed_output.ndim > 1:
                speed = float(speed_output.flatten()[0])
            else:
                speed = (
                    float(speed_output[0])
                    if speed_output.size > 0
                    else float(speed_output)
                )
            # Clamp speed
            speed = np.clip(speed, 0.0, self.max_speed)
        else:
            # Use constant speed based on steering magnitude
            # Slow down for sharp turns
            speed_factor = 1.0 - (abs(steering_angle) / 0.4) * 0.5
            speed = self.max_speed * speed_factor

        return steering_angle, speed

    def image_callback(self, msg: Image) -> None:
        """Process incoming image and run inference.

        Parameters
        ----------
        msg : Image
            ROS Image message from camera.
        """
        if not self._model_loaded or self.session is None:
            return

        try:
            # Convert ROS Image to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except CvBridgeError as e:
            self.get_logger().error(f"CV Bridge error: {e}")
            return

        # Preprocess image
        input_tensor = self.preprocess(cv_image)

        # Run inference with timing
        start_time = time.perf_counter()

        try:
            outputs = self.session.run(
                self.output_names, {self.input_name: input_tensor}
            )
        except Exception as e:
            self.get_logger().error(f"Inference error: {e}")
            return

        inference_time = (time.perf_counter() - start_time) * 1000  # ms

        # Log inference time
        if self.log_inference_time:
            self._inference_times.append(inference_time)
            if len(self._inference_times) > self._max_timing_samples:
                self._inference_times.pop(0)

            # Log every 50 frames
            if len(self._inference_times) % 50 == 0:
                avg_time = np.mean(self._inference_times)
                max_time = np.max(self._inference_times)
                min_time = np.min(self._inference_times)
                fps = 1000.0 / avg_time if avg_time > 0 else 0
                self.get_logger().info(
                    f"Inference: avg={avg_time:.2f}ms, "
                    f"min={min_time:.2f}ms, max={max_time:.2f}ms, "
                    f"fps={fps:.1f}"
                )

        # Interpret outputs
        steering_angle, speed = self._interpret_output(outputs)

        # Create and publish drive command
        drive_msg = AckermannDriveStamped()
        drive_msg.header.stamp = self.get_clock().now().to_msg()
        drive_msg.header.frame_id = "base_link"
        drive_msg.drive.steering_angle = steering_angle
        drive_msg.drive.speed = speed

        self.drive_pub.publish(drive_msg)


def main(args=None):
    """Main entry point for inference node."""
    rclpy.init(args=args)

    node = InferenceNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
