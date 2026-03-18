#!/usr/bin/env python3
"""Test TensorRT inference with the PI05 model."""

from __future__ import annotations

import sys
import argparse
import json
import time
import numpy as np
from pathlib import Path

# Add system packages for TensorRT
sys.path.append('/usr/lib/python3.8/dist-packages')

ctx = None

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    # Manual CUDA initialization instead of autoinit
    cuda.init()
    device = cuda.Device(0)
    ctx = device.make_context()
except ImportError as e:
    print(f"Error: {e}")
    print("Please install: pip install tensorrt pycuda")
    exit(1)


class TRTInference:
    def __init__(self, engine_path):
        """Initialize TensorRT inference engine with pre-allocated buffers."""
        self.logger = trt.Logger(trt.Logger.WARNING)

        # Load engine
        print(f"Loading TensorRT engine: {engine_path}")
        with open(engine_path, 'rb') as f:
            engine_data = f.read()

        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(engine_data)
        self.context = self.engine.create_execution_context()

        # Pre-allocate buffers for all bindings
        self.inputs = []
        self.outputs = []
        self._d_buffers = []  # device memory for all bindings (inputs + outputs)
        self._h_outputs = []  # host memory for outputs

        for i in range(self.engine.num_bindings):
            name = self.engine.get_binding_name(i)
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            shape = self.engine.get_binding_shape(i)
            size = int(np.prod(shape))

            d_mem = cuda.mem_alloc(size * np.dtype(dtype).itemsize)
            self._d_buffers.append(d_mem)

            if self.engine.binding_is_input(i):
                self.inputs.append({'name': name, 'dtype': dtype, 'shape': shape})
            else:
                h_output = cuda.pagelocked_empty(size, dtype)
                self._h_outputs.append(h_output)
                self.outputs.append({'name': name, 'dtype': dtype, 'shape': shape})

        print(f"\nEngine loaded successfully!")
        print(f"Inputs: {len(self.inputs)}")
        for inp in self.inputs:
            print(f"  {inp['name']}: {inp['shape']} ({inp['dtype']})")
        print(f"Outputs: {len(self.outputs)}")
        for out in self.outputs:
            print(f"  {out['name']}: {out['shape']} ({out['dtype']})")

    def infer(self, input_dict):
        """Run inference using pre-allocated buffers."""
        # Copy inputs to device (reusing pre-allocated device memory)
        for idx, inp in enumerate(self.inputs):
            data = np.ascontiguousarray(input_dict[inp['name']].astype(inp['dtype']))
            cuda.memcpy_htod(self._d_buffers[idx], data)

        # Run inference
        self.context.execute_v2(bindings=[int(buf) for buf in self._d_buffers])

        # Copy outputs back (reusing pre-allocated host memory)
        results = []
        for i, out in enumerate(self.outputs):
            d_idx = len(self.inputs) + i
            cuda.memcpy_dtoh(self._h_outputs[i], self._d_buffers[d_idx])
            results.append(self._h_outputs[i].reshape(out['shape']).copy())

        return results[0] if len(results) == 1 else results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, help="Path to TensorRT engine")
    parser.add_argument("--config", required=True, help="Path to model config.json")
    parser.add_argument("--num_runs", type=int, default=100, help="Number of inference runs")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = json.load(f)

    # Initialize inference
    trt_model = TRTInference(args.engine)

    # Create dummy inputs
    dummy_inputs = {}
    for key, feature in config['input_features'].items():
        shape = [1] + feature['shape']

        if feature['type'] == 'VISUAL':
            dummy_inputs[key] = np.random.randn(*shape).astype(np.float32)
        elif feature['type'] == 'STATE':
            dummy_inputs[key] = np.random.randn(*shape).astype(np.float32)
        elif feature['type'] == 'LANGUAGE':
            if 'attention_mask' in key:
                dummy_inputs[key] = np.ones(shape, dtype=np.int64)
            else:
                dummy_inputs[key] = np.random.randint(0, 32000, shape, dtype=np.int64)

    print(f"\n{'='*60}")
    print("Running inference benchmark...")
    print(f"{'='*60}")

    # Warmup
    print("Warming up...")
    for _ in range(10):
        output = trt_model.infer(dummy_inputs)

    # Benchmark
    print(f"Running {args.num_runs} iterations...")
    times = []
    for i in range(args.num_runs):
        start = time.perf_counter()
        output = trt_model.infer(dummy_inputs)
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Convert to ms

    # Results
    times = np.array(times)
    print(f"\n{'='*60}")
    print("Benchmark Results:")
    print(f"{'='*60}")
    print(f"Output shape: {output.shape}")
    print(f"Mean latency: {times.mean():.3f} ms")
    print(f"Std latency: {times.std():.3f} ms")
    print(f"Min latency: {times.min():.3f} ms")
    print(f"Max latency: {times.max():.3f} ms")
    print(f"P50 latency: {np.percentile(times, 50):.3f} ms")
    print(f"P95 latency: {np.percentile(times, 95):.3f} ms")
    print(f"P99 latency: {np.percentile(times, 99):.3f} ms")
    print(f"Throughput: {1000 / times.mean():.1f} FPS")
    print(f"{'='*60}")


if __name__ == "__main__":
    try:
        main()
    finally:
        if ctx is not None:
            try:
                ctx.pop()
            except Exception:
                pass
