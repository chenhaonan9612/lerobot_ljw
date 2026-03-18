#!/usr/bin/env python3
"""
TensorRT Inference Script for PI05 Policy on Jetson Orin.
Loads TensorRT engine and performs real-time inference with logging.

兼容 Python 3.8+ (Jetson Orin JetPack 5.x)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np

# Add system packages for TensorRT (Jetson)
sys.path.append('/usr/lib/python3.8/dist-packages')

import tensorrt as trt
import torch

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TensorRTInference:
    """TensorRT inference wrapper for PI05 model."""

    def __init__(self, engine_path: str):
        """Initialize TensorRT engine.

        Args:
            engine_path: Path to TensorRT engine file (.trt)
        """
        self.engine_path = engine_path
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)

        logger.info(f"Loading TensorRT engine: {engine_path}")
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())

        self.context = self.engine.create_execution_context()
        logger.info("✓ TensorRT engine loaded successfully")

        # Get input/output info
        self.input_names = []
        self.output_names = []
        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            if self.engine.binding_is_input(i):
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        logger.info(f"Inputs: {self.input_names}")
        logger.info(f"Outputs: {self.output_names}")

    def infer(self, inputs: Dict[str, "torch.Tensor"]) -> Dict[str, np.ndarray]:
        """Run inference.

        Args:
            inputs: Dictionary of input tensors (name -> CUDA tensor)

        Returns:
            Dictionary of output name -> numpy array
        """
        # Collect input bindings
        bindings = []
        for name in self.input_names:
            if name not in inputs:
                raise ValueError(f"Missing input: {name}")
            bindings.append(inputs[name].data_ptr())

        # Allocate output buffers for all outputs
        outputs = {}
        for name in self.output_names:
            idx = self.engine.get_binding_index(name)
            shape = self.engine.get_binding_shape(idx)
            dtype = trt.nptype(self.engine.get_binding_dtype(idx))
            torch_dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            out_tensor = torch.empty(tuple(shape), dtype=torch_dtype, device="cuda")
            bindings.append(out_tensor.data_ptr())
            outputs[name] = out_tensor

        # Run inference
        self.context.execute_v2(bindings)
        torch.cuda.synchronize()

        return {name: tensor.cpu().numpy() for name, tensor in outputs.items()}


def preprocess_observation(obs: dict) -> Dict[str, "torch.Tensor"]:
    """Preprocess raw observation into model inputs.

    Args:
        obs: Raw observation dictionary

    Returns:
        Preprocessed inputs for TensorRT
    """
    # This is a placeholder - adapt to your actual observation format.
    # NOTE: observation.state is NOT a TensorRT input; it is consumed by the
    # preprocessor to build the text prompt (tokenized into language.tokens).
    inputs = {
        "observation.images.front": torch.randn(1, 3, 480, 640, device="cuda"),
        "observation.images.wrist": torch.randn(1, 3, 480, 640, device="cuda"),
        "observation.language.tokens": torch.randint(0, 32000, (1, 200), device="cuda"),
        "observation.language.attention_mask": torch.ones(1, 200, dtype=torch.long, device="cuda"),
    }
    return inputs


def main():
    parser = argparse.ArgumentParser(description="TensorRT inference for PI05")
    parser.add_argument(
        "--engine_path",
        type=str,
        default="/home/galbot/VLA_PROJECTS/lerobotpiper/deploy/trt_engines/pi05_model.trt",
        help="Path to TensorRT engine"
    )
    parser.add_argument("--num_steps", type=int, default=100, help="Number of inference steps")
    parser.add_argument("--log_file", type=str, default="inference.log", help="Log file path")

    args = parser.parse_args()

    # Setup file logging
    file_handler = logging.FileHandler(args.log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    # Initialize TensorRT inference
    trt_model = TensorRTInference(args.engine_path)

    logger.info(f"Starting inference for {args.num_steps} steps")

    # Inference loop
    latencies = []
    for step in range(args.num_steps):
        # Get observation (placeholder - replace with actual robot observation)
        obs = {}  # Your observation here
        inputs = preprocess_observation(obs)

        # Run inference
        start_time = time.time()
        outputs = trt_model.infer(inputs)
        latency = (time.time() - start_time) * 1000  # ms

        latencies.append(latency)

        # Get action output (first output or the one named "action")
        action = outputs.get("action", next(iter(outputs.values())))

        # Log results
        logger.info(f"Step {step:04d} | Latency: {latency:.2f}ms | Action shape: {action.shape}")
        logger.info(f"  Action: {action[0, 0, :].tolist()}")  # First action in chunk

        # Optional: Send action to robot here
        # robot.send_action(action[0, 0, :])

    # Summary statistics
    avg_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    fps = 1000.0 / avg_latency

    logger.info("=" * 60)
    logger.info("Inference Summary:")
    logger.info(f"  Total steps: {args.num_steps}")
    logger.info(f"  Avg latency: {avg_latency:.2f} ± {std_latency:.2f} ms")
    logger.info(f"  Throughput: {fps:.2f} FPS")
    logger.info(f"  Min latency: {np.min(latencies):.2f} ms")
    logger.info(f"  Max latency: {np.max(latencies):.2f} ms")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
