"""Convert ONNX models to TensorRT format for Jetson deployment.

This script provides two conversion methods:
1. TensorRT Python API (preferred when available)
2. trtexec subprocess fallback

Supports FP32, FP16, and INT8 precision modes.
"""

import argparse
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Try to import TensorRT - may not be available on all systems
TRT_AVAILABLE = False
try:
    import tensorrt as trt

    TRT_AVAILABLE = True
except ImportError:
    trt = None


def setup_logging(verbose: bool = False) -> logging.Logger:
    """Configure logging for conversion.

    Args:
        verbose: Enable debug logging if True.

    Returns:
        Configured logger instance.
    """
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    return logging.getLogger(__name__)


def check_onnx_model(onnx_path: str, logger: logging.Logger) -> Tuple[bool, dict]:
    """Validate ONNX model and extract metadata.

    Args:
        onnx_path: Path to ONNX model file.
        logger: Logger instance.

    Returns:
        Tuple of (is_valid, metadata_dict).
    """
    if not os.path.exists(onnx_path):
        logger.error(f"ONNX model not found: {onnx_path}")
        return False, {}

    metadata = {
        "file_size_mb": os.path.getsize(onnx_path) / (1024 * 1024),
        "path": onnx_path,
    }

    # Try to load with onnx library for validation
    try:
        import onnx

        model = onnx.load(onnx_path)
        onnx.checker.check_model(model)

        # Extract input/output info
        graph = model.graph
        inputs = []
        for inp in graph.input:
            shape = [
                dim.dim_value if dim.dim_value > 0 else "dynamic"
                for dim in inp.type.tensor_type.shape.dim
            ]
            inputs.append({"name": inp.name, "shape": shape})

        outputs = []
        for out in graph.output:
            shape = [
                dim.dim_value if dim.dim_value > 0 else "dynamic"
                for dim in out.type.tensor_type.shape.dim
            ]
            outputs.append({"name": out.name, "shape": shape})

        metadata["inputs"] = inputs
        metadata["outputs"] = outputs
        metadata["opset_version"] = model.opset_import[0].version

        logger.info(f"ONNX model validated successfully")
        logger.info(f"  Opset version: {metadata['opset_version']}")
        logger.info(f"  File size: {metadata['file_size_mb']:.2f} MB")
        for inp in inputs:
            logger.info(f"  Input: {inp['name']} - shape: {inp['shape']}")
        for out in outputs:
            logger.info(f"  Output: {out['name']} - shape: {out['shape']}")

        return True, metadata

    except ImportError:
        logger.warning("onnx package not available - skipping detailed validation")
        return True, metadata
    except Exception as e:
        logger.error(f"ONNX validation failed: {e}")
        return False, metadata


class TensorRTLogger(trt.ILogger if TRT_AVAILABLE else object):
    """Custom TensorRT logger that redirects to Python logging."""

    def __init__(self, logger: logging.Logger):
        if TRT_AVAILABLE:
            super().__init__()
        self.logger = logger

    def log(self, severity, msg):
        if TRT_AVAILABLE:
            if severity == trt.Logger.ERROR:
                self.logger.error(msg)
            elif severity == trt.Logger.WARNING:
                self.logger.warning(msg)
            elif severity == trt.Logger.INFO:
                self.logger.info(msg)
            else:
                self.logger.debug(msg)


def convert_with_python_api(
    onnx_path: str,
    output_path: str,
    precision: str,
    workspace_gb: float,
    batch_size: int,
    input_shapes: Optional[dict],
    logger: logging.Logger,
) -> bool:
    """Convert ONNX to TensorRT using Python API.

    Args:
        onnx_path: Path to ONNX model.
        output_path: Output path for TensorRT engine.
        precision: Precision mode (fp32, fp16, int8).
        workspace_gb: Workspace size in GB.
        batch_size: Maximum batch size.
        input_shapes: Optional dict of input name to shape tuple.
        logger: Logger instance.

    Returns:
        True if conversion successful, False otherwise.
    """
    if not TRT_AVAILABLE:
        logger.error("TensorRT Python API not available")
        return False

    logger.info("Converting with TensorRT Python API...")
    logger.info(f"  TensorRT version: {trt.__version__}")

    # Create TRT logger
    trt_logger = TensorRTLogger(logger)

    # Create builder and network
    builder = trt.Builder(trt_logger)
    network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(network_flags)
    parser = trt.OnnxParser(network, trt_logger)

    # Parse ONNX model
    logger.info("Parsing ONNX model...")
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error(f"ONNX parse error: {parser.get_error(i)}")
            return False

    logger.info(
        f"Network has {network.num_inputs} inputs and {network.num_outputs} outputs"
    )

    # Create builder config
    config = builder.create_builder_config()

    # Set workspace size (convert GB to bytes)
    workspace_bytes = int(workspace_gb * 1024 * 1024 * 1024)
    # TensorRT 8.4+ uses set_memory_pool_limit
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_bytes)
    else:
        # Older API
        config.max_workspace_size = workspace_bytes
    logger.info(f"  Workspace size: {workspace_gb} GB ({workspace_bytes:,} bytes)")

    # Set precision flags
    if precision == "fp16":
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            logger.info("  Enabled FP16 precision (platform supports fast FP16)")
        else:
            logger.warning("Platform does not support fast FP16, using FP32")
    elif precision == "int8":
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            # INT8 also benefits from FP16 for layers that don't support INT8
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            logger.info("  Enabled INT8 precision (platform supports fast INT8)")
            logger.warning(
                "  Note: INT8 requires calibration data for optimal accuracy. "
                "Using default calibrator - accuracy may be reduced."
            )
        else:
            logger.warning(
                "Platform does not support fast INT8, falling back to FP16/FP32"
            )
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
    else:
        logger.info("  Using FP32 precision")

    # Configure optimization profiles for dynamic shapes
    profile = builder.create_optimization_profile()

    for i in range(network.num_inputs):
        inp = network.get_input(i)
        inp_name = inp.name
        inp_shape = inp.shape

        # Handle dynamic dimensions
        min_shape = list(inp_shape)
        opt_shape = list(inp_shape)
        max_shape = list(inp_shape)

        # Replace dynamic dimensions (-1 or 0)
        for j, dim in enumerate(inp_shape):
            if dim <= 0:
                if j == 0:  # Batch dimension
                    min_shape[j] = 1
                    opt_shape[j] = batch_size
                    max_shape[j] = batch_size
                else:
                    # Use provided shapes or defaults
                    if input_shapes and inp_name in input_shapes:
                        min_shape[j] = input_shapes[inp_name][j]
                        opt_shape[j] = input_shapes[inp_name][j]
                        max_shape[j] = input_shapes[inp_name][j]
                    else:
                        # Default to common image sizes
                        min_shape[j] = 224
                        opt_shape[j] = 224
                        max_shape[j] = 224

        profile.set_shape(
            inp_name, tuple(min_shape), tuple(opt_shape), tuple(max_shape)
        )
        logger.info(
            f"  Input '{inp_name}': min={min_shape}, opt={opt_shape}, max={max_shape}"
        )

    config.add_optimization_profile(profile)

    # Build engine
    logger.info("Building TensorRT engine (this may take several minutes)...")
    serialized_engine = builder.build_serialized_network(network, config)

    if serialized_engine is None:
        logger.error("Failed to build TensorRT engine")
        return False

    # Save engine
    logger.info(f"Saving engine to {output_path}...")
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "wb") as f:
        f.write(serialized_engine)

    engine_size_mb = len(serialized_engine) / (1024 * 1024)
    logger.info(f"  Engine size: {engine_size_mb:.2f} MB")

    return True


def convert_with_trtexec(
    onnx_path: str,
    output_path: str,
    precision: str,
    workspace_gb: float,
    batch_size: int,
    input_shapes: Optional[str],
    calibration_cache: Optional[str],
    logger: logging.Logger,
    verbose: bool = False,
) -> bool:
    """Convert ONNX to TensorRT using trtexec subprocess.

    Args:
        onnx_path: Path to ONNX model.
        output_path: Output path for TensorRT engine.
        precision: Precision mode (fp32, fp16, int8).
        workspace_gb: Workspace size in GB.
        batch_size: Maximum batch size.
        input_shapes: Optional input shape specification string.
        calibration_cache: Optional path to INT8 calibration cache.
        logger: Logger instance.
        verbose: Enable verbose trtexec output.

    Returns:
        True if conversion successful, False otherwise.
    """
    # Check if trtexec is available
    trtexec_path = shutil.which("trtexec")
    if trtexec_path is None:
        logger.error("trtexec not found in PATH")
        return False

    logger.info(f"Converting with trtexec: {trtexec_path}")

    # Build command
    cmd: List[str] = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={output_path}",
        f"--workspace={int(workspace_gb * 1024)}",  # trtexec uses MB
    ]

    # Add precision flags
    if precision == "fp16":
        cmd.append("--fp16")
        logger.info("  Enabled FP16 precision")
    elif precision == "int8":
        cmd.append("--int8")
        cmd.append("--fp16")  # Use FP16 for layers not supporting INT8
        if calibration_cache and os.path.exists(calibration_cache):
            cmd.append(f"--calib={calibration_cache}")
            logger.info(f"  Using calibration cache: {calibration_cache}")
        else:
            logger.warning(
                "  No calibration cache provided for INT8. "
                "Engine will use random calibration (not recommended for production)."
            )
        logger.info("  Enabled INT8 precision")
    else:
        logger.info("  Using FP32 precision")

    # Add dynamic shape profiles if batch_size > 1 or input_shapes provided
    if input_shapes:
        # Parse input shapes: "input_name:1x3x224x224"
        shapes = input_shapes.split(",")
        min_shapes = []
        opt_shapes = []
        max_shapes = []

        for shape_spec in shapes:
            name, dims = shape_spec.split(":")
            dim_list = [int(d) for d in dims.split("x")]
            # Set batch dimension variations
            min_dims = [1 if i == 0 else d for i, d in enumerate(dim_list)]
            opt_dims = [batch_size if i == 0 else d for i, d in enumerate(dim_list)]
            max_dims = [batch_size if i == 0 else d for i, d in enumerate(dim_list)]

            min_shapes.append(f"{name}:{'x'.join(map(str, min_dims))}")
            opt_shapes.append(f"{name}:{'x'.join(map(str, opt_dims))}")
            max_shapes.append(f"{name}:{'x'.join(map(str, max_dims))}")

        cmd.append(f"--minShapes={','.join(min_shapes)}")
        cmd.append(f"--optShapes={','.join(opt_shapes)}")
        cmd.append(f"--maxShapes={','.join(max_shapes)}")

        logger.info(f"  Min shapes: {','.join(min_shapes)}")
        logger.info(f"  Opt shapes: {','.join(opt_shapes)}")
        logger.info(f"  Max shapes: {','.join(max_shapes)}")

    # Additional optimization flags for Jetson
    cmd.extend(
        [
            "--buildOnly",  # Don't run inference benchmarks
            "--noTF32",  # Disable TF32 for reproducibility (can remove for speed)
        ]
    )

    if verbose:
        cmd.append("--verbose")

    logger.info(f"Running command: {' '.join(cmd)}")

    # Create output directory
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=not verbose,
            text=True,
        )
        if not verbose and result.stdout:
            logger.debug(result.stdout)
        logger.info("trtexec conversion completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"trtexec failed with return code {e.returncode}")
        if e.stdout:
            logger.error(f"stdout: {e.stdout}")
        if e.stderr:
            logger.error(f"stderr: {e.stderr}")
        return False
    except FileNotFoundError:
        logger.error("trtexec executable not found")
        return False


def print_fallback_instructions(
    onnx_path: str,
    output_path: str,
    precision: str,
    workspace_gb: float,
    batch_size: int,
    logger: logging.Logger,
):
    """Print manual conversion instructions when TensorRT is not available.

    Args:
        onnx_path: Path to ONNX model.
        output_path: Output path for TensorRT engine.
        precision: Precision mode.
        workspace_gb: Workspace size in GB.
        batch_size: Maximum batch size.
        logger: Logger instance.
    """
    logger.warning("=" * 70)
    logger.warning("TensorRT Python API and trtexec are not available on this system.")
    logger.warning("To convert the model, run the following on your Jetson device:")
    logger.warning("=" * 70)

    # Build trtexec command
    cmd_parts = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={output_path}",
        f"--workspace={int(workspace_gb * 1024)}",
    ]

    if precision == "fp16":
        cmd_parts.append("--fp16")
    elif precision == "int8":
        cmd_parts.extend(["--int8", "--fp16"])

    if batch_size > 1:
        cmd_parts.extend(
            [
                f"--minShapes=input:1x3x224x224",
                f"--optShapes=input:{batch_size}x3x224x224",
                f"--maxShapes=input:{batch_size}x3x224x224",
            ]
        )

    print("\n" + " \\\n  ".join(cmd_parts) + "\n")

    logger.warning("=" * 70)
    logger.warning("NOTES FOR JETSON DEPLOYMENT:")
    logger.warning("=" * 70)
    print("""
1. Jetson devices have TensorRT pre-installed with JetPack SDK.
   Location: /usr/src/tensorrt/bin/trtexec

2. For optimal performance on Jetson:
   - Use FP16 precision (--fp16) for best speed/accuracy tradeoff
   - INT8 requires calibration data for good accuracy
   - Workspace size depends on available GPU memory:
     * Jetson Nano: 1-2 GB
     * Jetson TX2: 4-6 GB
     * Jetson Xavier NX: 4-6 GB
     * Jetson AGX Xavier: 16-24 GB
     * Jetson Orin: 8-48 GB (depending on model)

3. For dynamic batch sizes, use shape profiles:
   --minShapes=input:1x3xHxW \\
   --optShapes=input:4x3xHxW \\
   --maxShapes=input:8x3xHxW

4. Engine files are NOT portable between different:
   - TensorRT versions
   - GPU architectures
   - CUDA versions
   Build the engine on the target Jetson device!

5. To use the engine in Python:
   import tensorrt as trt
   import pycuda.driver as cuda
   import pycuda.autoinit

   with open('model.engine', 'rb') as f:
       engine = trt.Runtime(trt.Logger()).deserialize_cuda_engine(f.read())
""")


def print_conversion_summary(
    onnx_path: str,
    output_path: str,
    precision: str,
    workspace_gb: float,
    batch_size: int,
    success: bool,
    logger: logging.Logger,
):
    """Print summary of conversion settings and results.

    Args:
        onnx_path: Path to source ONNX model.
        output_path: Path to output TensorRT engine.
        precision: Precision mode used.
        workspace_gb: Workspace size in GB.
        batch_size: Maximum batch size.
        success: Whether conversion was successful.
        logger: Logger instance.
    """
    logger.info("=" * 50)
    logger.info("CONVERSION SUMMARY")
    logger.info("=" * 50)
    logger.info(f"  Source ONNX: {onnx_path}")
    logger.info(f"  Output Engine: {output_path}")
    logger.info(f"  Precision: {precision.upper()}")
    logger.info(f"  Workspace: {workspace_gb} GB")
    logger.info(f"  Max Batch Size: {batch_size}")
    logger.info(f"  Status: {'SUCCESS' if success else 'FAILED'}")

    if success and os.path.exists(output_path):
        engine_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        logger.info(f"  Engine Size: {engine_size_mb:.2f} MB")

    logger.info("=" * 50)

    if success:
        logger.info("\nNext steps:")
        logger.info("  1. Copy the engine file to your Jetson device")
        logger.info("  2. Load with TensorRT runtime for inference")
        logger.info("  3. Note: Engine is specific to TensorRT version and GPU arch")


def main(args=None):
    """Main entry point for TensorRT conversion script."""
    parser = argparse.ArgumentParser(
        description="Convert ONNX models to TensorRT format for Jetson deployment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic FP16 conversion
  python convert_tensorrt.py --onnx model.onnx --output model.engine --precision fp16

  # INT8 with calibration cache
  python convert_tensorrt.py --onnx model.onnx --output model.engine \\
      --precision int8 --calibration calibration.cache

  # Dynamic batch with custom workspace
  python convert_tensorrt.py --onnx model.onnx --output model.engine \\
      --precision fp16 --batch-size 8 --workspace 4

  # With explicit input shapes
  python convert_tensorrt.py --onnx model.onnx --output model.engine \\
      --precision fp16 --input-shapes "input:1x3x224x224"
        """,
    )

    parser.add_argument(
        "--onnx",
        type=str,
        required=True,
        help="Path to input ONNX model file",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path for TensorRT engine file (.engine or .trt)",
    )
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp32", "fp16", "int8"],
        default="fp16",
        help="Precision mode for TensorRT engine (default: fp16)",
    )
    parser.add_argument(
        "--workspace",
        type=float,
        default=4.0,
        help="Workspace size in GB (default: 4.0)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Maximum batch size for dynamic batching (default: 1)",
    )
    parser.add_argument(
        "--input-shapes",
        type=str,
        default=None,
        help="Input shape specification: 'name:NxCxHxW' (comma-separated for multiple)",
    )
    parser.add_argument(
        "--calibration",
        type=str,
        default=None,
        help="Path to INT8 calibration cache file (required for INT8 precision)",
    )
    parser.add_argument(
        "--force-trtexec",
        action="store_true",
        help="Force use of trtexec even if TensorRT Python API is available",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable verbose output",
    )

    parsed_args = parser.parse_args(args)

    # Setup logging
    logger = setup_logging(parsed_args.verbose)

    logger.info("=" * 50)
    logger.info("ONNX to TensorRT Conversion Tool")
    logger.info("=" * 50)

    # Validate ONNX model
    valid, metadata = check_onnx_model(parsed_args.onnx, logger)
    if not valid:
        logger.error("Invalid ONNX model, aborting conversion")
        return 1

    # Print optimization details
    logger.info("\nOptimization Settings:")
    logger.info(f"  Precision: {parsed_args.precision.upper()}")
    if parsed_args.precision == "fp16":
        logger.info("    - 2x memory reduction vs FP32")
        logger.info("    - ~2x speedup on Tensor Cores")
        logger.info("    - Minimal accuracy loss for most models")
    elif parsed_args.precision == "int8":
        logger.info("    - 4x memory reduction vs FP32")
        logger.info("    - ~4x speedup on INT8 Tensor Cores")
        logger.info("    - Requires calibration for accuracy")
    else:
        logger.info("    - Maximum accuracy, baseline performance")

    logger.info(f"  Workspace: {parsed_args.workspace} GB")
    logger.info(f"  Batch Size: {parsed_args.batch_size}")

    # Attempt conversion
    success = False

    # Try TensorRT Python API first (unless forced to use trtexec)
    if TRT_AVAILABLE and not parsed_args.force_trtexec:
        logger.info("\nUsing TensorRT Python API...")
        input_shapes = None
        if parsed_args.input_shapes:
            # Parse input shapes for Python API
            input_shapes = {}
            for spec in parsed_args.input_shapes.split(","):
                name, dims = spec.split(":")
                input_shapes[name] = tuple(int(d) for d in dims.split("x"))

        success = convert_with_python_api(
            onnx_path=parsed_args.onnx,
            output_path=parsed_args.output,
            precision=parsed_args.precision,
            workspace_gb=parsed_args.workspace,
            batch_size=parsed_args.batch_size,
            input_shapes=input_shapes,
            logger=logger,
        )

    # Try trtexec fallback
    if not success:
        trtexec_available = shutil.which("trtexec") is not None
        if trtexec_available:
            logger.info("\nFalling back to trtexec...")
            success = convert_with_trtexec(
                onnx_path=parsed_args.onnx,
                output_path=parsed_args.output,
                precision=parsed_args.precision,
                workspace_gb=parsed_args.workspace,
                batch_size=parsed_args.batch_size,
                input_shapes=parsed_args.input_shapes,
                calibration_cache=parsed_args.calibration,
                logger=logger,
                verbose=parsed_args.verbose,
            )
        else:
            # Neither TensorRT API nor trtexec available
            print_fallback_instructions(
                onnx_path=parsed_args.onnx,
                output_path=parsed_args.output,
                precision=parsed_args.precision,
                workspace_gb=parsed_args.workspace,
                batch_size=parsed_args.batch_size,
                logger=logger,
            )
            return 1

    # Print summary
    print_conversion_summary(
        onnx_path=parsed_args.onnx,
        output_path=parsed_args.output,
        precision=parsed_args.precision,
        workspace_gb=parsed_args.workspace,
        batch_size=parsed_args.batch_size,
        success=success,
        logger=logger,
    )

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
