"""Export PyTorch models to ONNX format."""

import argparse
import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn


def setup_logging():
    """Configure logging for export."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


class PilotNet(nn.Module):
    """NVIDIA PilotNet architecture for end-to-end autonomous driving.

    Based on the paper: End to End Learning for Self-Driving Cars (2016)
    Input: RGB image (3, H, W)
    Output: Steering angle prediction
    """

    def __init__(self, num_outputs: int = 1):
        """Initialize PilotNet model.

        Args:
            num_outputs: Number of output values (default: 1 for steering angle)
        """
        super().__init__()

        # Normalization layer
        self.normalize = nn.BatchNorm2d(3)

        # Convolutional layers
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(24, 36, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(36, 48, kernel_size=5, stride=2),
            nn.ReLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        )

        # Fully connected layers (will be initialized based on input size)
        self.fc_layers = None
        self.num_outputs = num_outputs
        self._fc_input_size = None

    def _initialize_fc_layers(self, fc_input_size: int):
        """Initialize fully connected layers based on conv output size."""
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(fc_input_size, 100),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(100, 50),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(50, 10),
            nn.ReLU(),
            nn.Linear(10, self.num_outputs),
        )
        self._fc_input_size = fc_input_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through PilotNet.

        Args:
            x: Input tensor of shape (batch, 3, H, W)

        Returns:
            Output tensor of shape (batch, num_outputs)
        """
        x = self.normalize(x)
        x = self.conv_layers(x)

        # Initialize FC layers on first forward pass
        if self.fc_layers is None:
            fc_input_size = x.view(x.size(0), -1).size(1)
            self._initialize_fc_layers(fc_input_size)
            self.fc_layers = self.fc_layers.to(x.device)

        x = self.fc_layers(x)
        return x


def get_model_summary(model: nn.Module, input_shape: Tuple[int, ...]) -> str:
    """Generate model summary string.

    Args:
        model: PyTorch model
        input_shape: Input tensor shape (C, H, W)

    Returns:
        Summary string with model info
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    summary_lines = [
        "=" * 60,
        "MODEL SUMMARY",
        "=" * 60,
        f"Model: {model.__class__.__name__}",
        f"Input shape: (batch, {input_shape[0]}, {input_shape[1]}, {input_shape[2]})",
        f"Output shape: (batch, {model.num_outputs})",
        f"Total parameters: {total_params:,}",
        f"Trainable parameters: {trainable_params:,}",
        "=" * 60,
    ]
    return "\n".join(summary_lines)


def load_checkpoint(
    checkpoint_path: str, model: nn.Module, logger: logging.Logger
) -> nn.Module:
    """Load model weights from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        model: Model instance to load weights into
        logger: Logger instance

    Returns:
        Model with loaded weights
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(f"Loading checkpoint from: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    logger.info("Checkpoint loaded successfully")

    return model


def export_to_onnx(
    model: nn.Module,
    output_path: str,
    input_size: Tuple[int, int],
    opset_version: int,
    logger: logging.Logger,
) -> str:
    """Export PyTorch model to ONNX format.

    Args:
        model: PyTorch model in eval mode
        output_path: Path for output ONNX file
        input_size: Input image size as (height, width)
        opset_version: ONNX opset version
        logger: Logger instance

    Returns:
        Path to exported ONNX model
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create dummy input with batch size 1
    dummy_input = torch.randn(1, 3, input_size[0], input_size[1])

    # Run a forward pass to initialize FC layers
    with torch.no_grad():
        _ = model(dummy_input)

    logger.info(f"Exporting model to ONNX (opset version {opset_version})...")

    # Export to ONNX with dynamic batch size
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=opset_version,
        input_names=["input"],
        output_names=["steering"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "steering": {0: "batch_size"},
        },
        do_constant_folding=True,
        verbose=False,
    )

    logger.info(f"Model exported to: {output_path}")
    return str(output_path)


def verify_onnx_model(onnx_path: str, logger: logging.Logger) -> onnx.ModelProto:
    """Verify exported ONNX model.

    Args:
        onnx_path: Path to ONNX model file
        logger: Logger instance

    Returns:
        Loaded ONNX model
    """
    logger.info("Verifying ONNX model...")

    # Load and check model
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    logger.info("ONNX model verification passed")

    # Print input/output info
    logger.info("Model inputs:")
    for inp in onnx_model.graph.input:
        shape = [
            dim.dim_value if dim.dim_value > 0 else "dynamic"
            for dim in inp.type.tensor_type.shape.dim
        ]
        logger.info(f"  - {inp.name}: {shape}")

    logger.info("Model outputs:")
    for out in onnx_model.graph.output:
        shape = [
            dim.dim_value if dim.dim_value > 0 else "dynamic"
            for dim in out.type.tensor_type.shape.dim
        ]
        logger.info(f"  - {out.name}: {shape}")

    return onnx_model


def test_onnx_inference(
    onnx_path: str,
    input_size: Tuple[int, int],
    logger: logging.Logger,
) -> np.ndarray:
    """Run test inference with ONNX Runtime.

    Args:
        onnx_path: Path to ONNX model file
        input_size: Input image size as (height, width)
        logger: Logger instance

    Returns:
        Inference output array
    """
    logger.info("Running test inference with ONNX Runtime...")

    # Create inference session
    session = ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"],
    )

    # Create test inputs with different batch sizes
    for batch_size in [1, 4]:
        test_input = np.random.randn(
            batch_size, 3, input_size[0], input_size[1]
        ).astype(np.float32)
        outputs = session.run(None, {"input": test_input})

        logger.info(f"  Batch size {batch_size}:")
        logger.info(f"    Input shape: {test_input.shape}")
        logger.info(f"    Output shape: {outputs[0].shape}")
        logger.info(f"    Output values: {outputs[0].flatten()[:4]}...")

    # Return single batch output for final validation
    single_input = np.random.randn(1, 3, input_size[0], input_size[1]).astype(
        np.float32
    )
    result = session.run(None, {"input": single_input})

    logger.info("ONNX Runtime inference test passed")
    return result[0]


def compare_pytorch_onnx(
    model: nn.Module,
    onnx_path: str,
    input_size: Tuple[int, int],
    logger: logging.Logger,
    tolerance: float = 1e-5,
) -> bool:
    """Compare PyTorch and ONNX model outputs.

    Args:
        model: PyTorch model
        onnx_path: Path to ONNX model file
        input_size: Input image size as (height, width)
        logger: Logger instance
        tolerance: Maximum allowed difference

    Returns:
        True if outputs match within tolerance
    """
    logger.info("Comparing PyTorch and ONNX outputs...")

    # Create test input
    test_input = torch.randn(1, 3, input_size[0], input_size[1])

    # PyTorch inference
    model.eval()
    with torch.no_grad():
        pytorch_output = model(test_input).numpy()

    # ONNX inference
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    onnx_output = session.run(None, {"input": test_input.numpy()})[0]

    # Compare outputs
    max_diff = np.max(np.abs(pytorch_output - onnx_output))
    logger.info(f"  Max difference: {max_diff:.2e}")

    if max_diff < tolerance:
        logger.info("  PyTorch and ONNX outputs match within tolerance")
        return True
    else:
        logger.warning(f"  Outputs differ by more than tolerance ({tolerance})")
        return False


def parse_input_size(size_str: str) -> Tuple[int, int]:
    """Parse input size string to tuple.

    Args:
        size_str: Size string in format "HxW" or "H,W"

    Returns:
        Tuple of (height, width)
    """
    if "x" in size_str:
        parts = size_str.split("x")
    elif "," in size_str:
        parts = size_str.split(",")
    else:
        raise ValueError(f"Invalid input size format: {size_str}. Use 'HxW' or 'H,W'")

    if len(parts) != 2:
        raise ValueError(f"Invalid input size format: {size_str}. Use 'HxW' or 'H,W'")

    return (int(parts[0].strip()), int(parts[1].strip()))


def main(args=None):
    """Main entry point for ONNX export script."""
    logger = setup_logging()

    parser = argparse.ArgumentParser(
        description="Export YAX ML models to ONNX format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python export_onnx.py --checkpoint model.pth --output model.onnx
  python export_onnx.py --checkpoint model.pth --output model.onnx --input_size 66x200
  python export_onnx.py --checkpoint model.pth --output model.onnx --opset_version 13
        """,
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to PyTorch checkpoint file",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for ONNX model",
    )
    parser.add_argument(
        "--input_size",
        type=str,
        default="66x200",
        help="Input image size as HxW (default: 66x200 for PilotNet)",
    )
    parser.add_argument(
        "--opset_version",
        type=int,
        default=14,
        help="ONNX opset version (default: 14)",
    )
    parser.add_argument(
        "--skip_verify",
        action="store_true",
        help="Skip ONNX verification step",
    )
    parser.add_argument(
        "--skip_inference_test",
        action="store_true",
        help="Skip ONNX Runtime inference test",
    )

    parsed_args = parser.parse_args(args)

    # Parse input size
    try:
        input_size = parse_input_size(parsed_args.input_size)
    except ValueError as e:
        logger.error(str(e))
        return 1

    logger.info("=" * 60)
    logger.info("YAX ML ONNX Export Tool")
    logger.info("=" * 60)
    logger.info(f"Checkpoint: {parsed_args.checkpoint}")
    logger.info(f"Output: {parsed_args.output}")
    logger.info(f"Input size: {input_size[0]}x{input_size[1]} (HxW)")
    logger.info(f"Opset version: {parsed_args.opset_version}")

    try:
        # Create model instance
        model = PilotNet(num_outputs=1)

        # Initialize model with dummy forward pass
        dummy = torch.randn(1, 3, input_size[0], input_size[1])
        with torch.no_grad():
            _ = model(dummy)

        # Load checkpoint
        model = load_checkpoint(parsed_args.checkpoint, model, logger)
        model.eval()

        # Print model summary
        logger.info(get_model_summary(model, (3, input_size[0], input_size[1])))

        # Export to ONNX
        onnx_path = export_to_onnx(
            model=model,
            output_path=parsed_args.output,
            input_size=input_size,
            opset_version=parsed_args.opset_version,
            logger=logger,
        )

        # Verify ONNX model
        if not parsed_args.skip_verify:
            verify_onnx_model(onnx_path, logger)

        # Test inference
        if not parsed_args.skip_inference_test:
            test_onnx_inference(onnx_path, input_size, logger)

            # Compare PyTorch and ONNX outputs
            compare_pytorch_onnx(model, onnx_path, input_size, logger)

        logger.info("=" * 60)
        logger.info("ONNX export completed successfully!")
        logger.info(f"Output saved to: {onnx_path}")
        logger.info("=" * 60)

        return 0

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return 1
    except Exception as e:
        logger.error(f"Export failed: {e}")
        raise


if __name__ == "__main__":
    exit(main())
