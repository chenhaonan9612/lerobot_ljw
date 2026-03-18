#!/usr/bin/env python3
# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
TensorRT-accelerated Policy Server for async inference.
Drop-in replacement for policy_server.py with TensorRT backend.

Example:
```shell
python deploy/06_tensorrt_policy_server.py \
     --engine_path=deploy/trt_engines/pi05_model.trt \
     --host=127.0.0.1 \
     --port=8080 \
     --fps=30 \
     --inference_latency=0.033 \
     --obs_queue_timeout=1
```
"""

from __future__ import annotations

import argparse
import logging
import pickle  # nosec
import sys
import threading
import time
from concurrent import futures
from queue import Empty, Queue
from typing import Any

import grpc
import numpy as np
import torch

# Add system packages for TensorRT
sys.path.append('/usr/lib/python3.8/dist-packages')

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    # Manual CUDA initialization instead of autoinit (Python 3.8 compatibility)
    cuda.init()
    _cuda_device = cuda.Device(0)
    _cuda_ctx = _cuda_device.make_context()
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False
    logging.warning("TensorRT or PyCUDA not available. Please install: pip install tensorrt pycuda")

from lerobot.policies.factory import make_pre_post_processors
from lerobot.processor import (
    PolicyAction,
    PolicyProcessorPipeline,
)
from lerobot.transport import (
    services_pb2,  # type: ignore
    services_pb2_grpc,  # type: ignore
)
from lerobot.transport.utils import receive_bytes_in_chunks

from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.helpers import (
    FPSTracker,
    Observation,
    RemotePolicyConfig,
    TimedAction,
    TimedObservation,
    get_logger,
    observations_similar,
    raw_observation_to_observation,
)
from lerobot.processor.converters import create_transition
from lerobot.processor.core import TransitionKey


class TensorRTEngine:
    """TensorRT inference engine wrapper."""

    def __init__(self, engine_path: str):
        if not TRT_AVAILABLE:
            raise RuntimeError("TensorRT not available. Install with: pip install tensorrt pycuda")

        self.logger = trt.Logger(trt.Logger.WARNING)
        self._cuda_ctx = _cuda_ctx

        # Push context for this thread during initialization
        self._cuda_ctx.push()
        try:
            # Load engine
            with open(engine_path, "rb") as f:
                runtime = trt.Runtime(self.logger)
                self.engine = runtime.deserialize_cuda_engine(f.read())

            if self.engine is None:
                raise RuntimeError(f"Failed to load TensorRT engine from {engine_path}")

            self.context = self.engine.create_execution_context()

            # Allocate buffers
            self.inputs = {}
            self.outputs = {}
            self.bindings = []
            self.stream = cuda.Stream()

            for i in range(self.engine.num_bindings):
                name = self.engine.get_binding_name(i)
                dtype = trt.nptype(self.engine.get_binding_dtype(i))
                shape = self.engine.get_binding_shape(i)
                size = trt.volume(shape)

                host_mem = cuda.pagelocked_empty(size, dtype)
                device_mem = cuda.mem_alloc(host_mem.nbytes)
                self.bindings.append(int(device_mem))

                if self.engine.binding_is_input(i):
                    self.inputs[name] = {
                        'host': host_mem,
                        'device': device_mem,
                        'shape': shape,
                        'dtype': dtype
                    }
                else:
                    self.outputs[name] = {
                        'host': host_mem,
                        'device': device_mem,
                        'shape': shape,
                        'dtype': dtype
                    }
        finally:
            self._cuda_ctx.pop()

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(self.inputs.keys())

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(self.outputs.keys())

    def infer(self, input_dict: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run TensorRT inference (thread-safe via CUDA context push/pop)."""
        self._cuda_ctx.push()
        try:
            # Copy inputs to device
            for name, data in input_dict.items():
                if name not in self.inputs:
                    raise ValueError(f"Unknown input: {name}")
                np.copyto(self.inputs[name]['host'], data.ravel())
                cuda.memcpy_htod_async(
                    self.inputs[name]['device'],
                    self.inputs[name]['host'],
                    self.stream
                )

            # Execute
            self.context.execute_async_v2(
                bindings=self.bindings,
                stream_handle=self.stream.handle
            )

            # Copy outputs
            output_dict = {}
            for name, buffer in self.outputs.items():
                cuda.memcpy_dtoh_async(
                    buffer['host'],
                    buffer['device'],
                    self.stream
                )
            self.stream.synchronize()

            for name, buffer in self.outputs.items():
                output_dict[name] = buffer['host'].reshape(buffer['shape']).copy()

            return output_dict
        finally:
            self._cuda_ctx.pop()


class TensorRTPolicyServer(services_pb2_grpc.AsyncInferenceServicer):
    """TensorRT-accelerated policy server, compatible with LeRobot async_inference."""

    prefix = "trt_policy_server"
    logger = get_logger(prefix)

    def __init__(self, config: PolicyServerConfig, engine_path: str):
        self.config = config
        self.engine_path = engine_path
        self.shutdown_event = threading.Event()

        # FPS measurement
        self.fps_tracker = FPSTracker(target_fps=config.fps)
        self.observation_queue = Queue(maxsize=1)

        self._predicted_timesteps_lock = threading.Lock()
        self._predicted_timesteps = set()

        self.last_processed_obs = None

        # Attributes set by SendPolicyInstructions
        self.device = None
        self.policy_type = None
        self.lerobot_features = None
        self.actions_per_chunk = None
        self.trt_engine = None  # TensorRT engine (replaces self.policy)
        self.preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None
        self.postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None
        self.current_instruction = None
        self.policy_image_features = None

    def _prepare_trt_inputs(
        self, preprocessed_observation: dict[str, Any]
    ) -> dict[str, np.ndarray]:
        """Keep only TensorRT engine inputs from the preprocessor output."""
        if self.trt_engine is None:
            raise RuntimeError("TensorRT engine is not initialized")

        trt_inputs: dict[str, np.ndarray] = {}
        missing_inputs: list[str] = []

        for input_name in self.trt_engine.input_names:
            if input_name not in preprocessed_observation:
                missing_inputs.append(input_name)
                continue

            value = preprocessed_observation[input_name]
            if isinstance(value, torch.Tensor):
                array = value.detach().cpu().contiguous().numpy()
            else:
                array = np.ascontiguousarray(np.asarray(value))
            trt_inputs[input_name] = array

        if missing_inputs:
            raise KeyError(
                "Preprocessor output is missing TensorRT inputs: "
                f"{missing_inputs}. Available keys: {sorted(preprocessed_observation.keys())}"
            )

        extra_keys = sorted(set(preprocessed_observation.keys()) - set(trt_inputs.keys()))
        if extra_keys:
            self.logger.debug(
                "Ignoring non-TensorRT preprocessor outputs: %s",
                extra_keys,
            )

        return trt_inputs

    def _extract_action_output(self, outputs: dict[str, np.ndarray]) -> np.ndarray:
        """Resolve the action chunk output from TensorRT."""
        if "action" in outputs:
            return outputs["action"]

        if len(outputs) == 1:
            return next(iter(outputs.values()))

        action_like_outputs = [name for name in outputs if "action" in name]
        if len(action_like_outputs) == 1:
            return outputs[action_like_outputs[0]]

        raise RuntimeError(
            f"TensorRT engine did not return a unique action output. Available outputs: {list(outputs)}"
        )

    @property
    def running(self):
        return not self.shutdown_event.is_set()

    def _reset_server(self) -> None:
        """Flushes server state when new client connects."""
        self.shutdown_event.set()
        self.observation_queue = Queue(maxsize=1)

        with self._predicted_timesteps_lock:
            self._predicted_timesteps = set()

    def Ready(self, request, context):  # noqa: N802
        client_id = context.peer()
        self.logger.info(f"Client {client_id} connected and ready")
        self._reset_server()
        self.shutdown_event.clear()
        return services_pb2.Empty()

    def ResetPolicy(self, request, context):  # noqa: N802
        """Reset policy state for a new inference episode."""
        client_id = context.peer()
        self.logger.info(f"ResetPolicy requested by {client_id}")
        self._reset_server()
        self.shutdown_event.clear()
        self.last_processed_obs = None
        return services_pb2.Empty()

    def SendPolicyInstructions(self, request, context):  # noqa: N802
        """Receive policy instructions and load TensorRT engine."""
        if not self.running:
            self.logger.warning("Server is not running. Ignoring policy instructions.")
            return services_pb2.Empty()

        client_id = context.peer()
        policy_specs = pickle.loads(request.data)  # nosec

        if not isinstance(policy_specs, RemotePolicyConfig):
            raise TypeError(f"Policy specs must be a RemotePolicyConfig. Got {type(policy_specs)}")

        self.logger.info(
            f"Receiving policy instructions from {client_id} | "
            f"Policy type: {policy_specs.policy_type} | "
            f"Pretrained name or path: {policy_specs.pretrained_name_or_path} | "
            f"Actions per chunk: {policy_specs.actions_per_chunk} | "
            f"Device: {policy_specs.device}"
        )

        self.device = policy_specs.device
        self.policy_type = policy_specs.policy_type
        self.lerobot_features = policy_specs.lerobot_features
        self.actions_per_chunk = policy_specs.actions_per_chunk

        # Load TensorRT engine instead of PyTorch model
        start = time.perf_counter()
        self.logger.info(f"Loading TensorRT engine from: {self.engine_path}")
        self.trt_engine = TensorRTEngine(self.engine_path)
        end = time.perf_counter()
        self.logger.info(f"Time taken to load TensorRT engine: {end - start:.4f} seconds")

        # Load preprocessor and postprocessor
        device_override = {"device": self.device}

        # Create a minimal config for preprocessor/postprocessor
        from lerobot.configs.policies import PreTrainedConfig
        config = PreTrainedConfig.from_pretrained(policy_specs.pretrained_name_or_path)

        # Extract image_features from the loaded config (original PolicyServer uses self.policy.config.image_features)
        self.policy_image_features = getattr(config, 'image_features', {})

        self.preprocessor, self.postprocessor = make_pre_post_processors(
            config,
            pretrained_path=policy_specs.pretrained_name_or_path,
            preprocessor_overrides={
                "device_processor": device_override,
                "rename_observations_processor": {"rename_map": policy_specs.rename_map},
            },
            postprocessor_overrides={"device_processor": device_override},
        )

        return services_pb2.Empty()

    def UpdateInstruction(self, request, context):  # noqa: N802
        """Update task instruction without reloading the model."""
        if not self.running:
            self.logger.warning("Server is not running. Ignoring instruction update.")
            return services_pb2.Empty()

        self.current_instruction = pickle.loads(request.data)  # nosec
        self.logger.info(f"Updated instruction: {self.current_instruction}")
        return services_pb2.Empty()

    def SendObservations(self, request_iterator, context):  # noqa: N802
        """Receive observations from the robot client."""
        client_id = context.peer()
        self.logger.debug(f"Receiving observations from {client_id}")

        receive_time = time.time()
        start_deserialize = time.perf_counter()
        received_bytes = receive_bytes_in_chunks(
            request_iterator, None, self.shutdown_event, self.logger
        )
        timed_observation = pickle.loads(received_bytes)  # nosec
        deserialize_time = time.perf_counter() - start_deserialize

        self.logger.debug(f"Received observation #{timed_observation.get_timestep()}")

        obs_timestep = timed_observation.get_timestep()
        obs_timestamp = timed_observation.get_timestamp()

        fps_metrics = self.fps_tracker.calculate_fps_metrics(obs_timestamp)

        self.logger.debug(
            f"Received observation #{obs_timestep} | "
            f"Avg FPS: {fps_metrics['avg_fps']:.2f} | "
            f"Target: {fps_metrics['target_fps']:.2f} | "
            f"One-way latency: {(receive_time - obs_timestamp) * 1000:.2f}ms"
        )

        if not self._enqueue_observation(timed_observation):
            self.logger.debug(f"Observation #{obs_timestep} has been filtered out")

        return services_pb2.Empty()

    def GetActions(self, request, context):  # noqa: N802
        """Returns actions to the robot client."""
        client_id = context.peer()
        self.logger.debug(f"Client {client_id} connected for action streaming")

        try:
            getactions_starts = time.perf_counter()
            obs = self.observation_queue.get(timeout=self.config.obs_queue_timeout)
            self.logger.info(
                f"Running inference for observation #{obs.get_timestep()} (must_go: {obs.must_go})"
            )

            with self._predicted_timesteps_lock:
                self._predicted_timesteps.add(obs.get_timestep())

            start_time = time.perf_counter()
            action_chunk = self._predict_action_chunk(obs)
            inference_time = time.perf_counter() - start_time

            start_time = time.perf_counter()
            actions_bytes = pickle.dumps(action_chunk)  # nosec
            serialize_time = time.perf_counter() - start_time

            actions = services_pb2.Actions(data=actions_bytes)

            self.logger.info(
                f"Action chunk #{obs.get_timestep()} generated | "
                f"Total time: {(inference_time + serialize_time) * 1000:.2f}ms"
            )

            time.sleep(
                max(0, self.config.inference_latency - max(0, time.perf_counter() - getactions_starts))
            )

            return actions

        except Empty:
            return services_pb2.Empty()
        except Exception as e:
            self.logger.error(f"Error in GetActions: {e}", exc_info=True)
            return services_pb2.Empty()

    def _obs_sanity_checks(self, obs: TimedObservation, previous_obs: TimedObservation) -> bool:
        """Check if the observation is valid to be processed by the policy."""
        with self._predicted_timesteps_lock:
            predicted_timesteps = self._predicted_timesteps

        if obs.get_timestep() in predicted_timesteps:
            self.logger.debug(f"Skipping observation #{obs.get_timestep()} - Timestep predicted already!")
            return False

        elif observations_similar(obs, previous_obs, lerobot_features=self.lerobot_features):
            self.logger.debug(
                f"Skipping observation #{obs.get_timestep()} - Observation too similar to last obs predicted!"
            )
            return False

        else:
            return True

    def _enqueue_observation(self, obs: TimedObservation) -> bool:
        """Enqueue an observation if it must go through processing."""
        if (
            obs.must_go
            or self.last_processed_obs is None
            or self._obs_sanity_checks(obs, self.last_processed_obs)
        ):
            last_obs = self.last_processed_obs.get_timestep() if self.last_processed_obs else "None"
            self.logger.debug(
                f"Enqueuing observation. Must go: {obs.must_go} | Last processed obs: {last_obs}"
            )

            if self.observation_queue.full():
                _ = self.observation_queue.get_nowait()
                self.logger.debug("Observation queue was full, removed oldest observation")

            self.observation_queue.put(obs)
            return True

        return False

    def _time_action_chunk(self, t_0: float, action_chunk: list[torch.Tensor], i_0: int) -> list[TimedAction]:
        """Turn a chunk of actions into a list of TimedAction instances."""
        return [
            TimedAction(timestamp=t_0 + i * self.config.environment_dt, timestep=i_0 + i, action=action)
            for i, action in enumerate(action_chunk)
        ]

    def _get_action_chunk_trt(self, observation: dict[str, torch.Tensor]) -> torch.Tensor:
        """Get action chunk using TensorRT inference (replaces policy.predict_action_chunk)."""
        input_dict = self._prepare_trt_inputs(observation)

        # Run TensorRT inference
        outputs = self.trt_engine.infer(input_dict)

        # Convert output back to torch tensor
        action_output = self._extract_action_output(outputs)

        chunk = torch.from_numpy(action_output).to(self.device)

        if chunk.ndim != 3:
            chunk = chunk.unsqueeze(0)

        return chunk[:, : self.actions_per_chunk, :]

    def _predict_action_chunk(self, observation_t: TimedObservation) -> list[TimedAction]:
        """Predict an action chunk based on an observation (using TensorRT)."""
        # 1. Prepare observation
        start_prepare = time.perf_counter()
        obs_dict = observation_t.get_observation()
        if self.current_instruction is not None:
            obs_dict["task"] = self.current_instruction
        raw_observation: Observation = raw_observation_to_observation(
            obs_dict,
            self.lerobot_features,
            self.policy_image_features,
        )
        prepare_time = time.perf_counter() - start_prepare

        # 2. Apply preprocessor
        start_preprocess = time.perf_counter()
        preprocessed_observation = self.preprocessor(raw_observation)
        self.last_processed_obs: TimedObservation = observation_t
        preprocessing_time = time.perf_counter() - start_preprocess

        # 3. Get action chunk using TensorRT
        start_inference = time.perf_counter()
        action_tensor = self._get_action_chunk_trt(preprocessed_observation)
        inference_time = time.perf_counter() - start_inference
        self.logger.info(
            f"TensorRT inference took {inference_time:.4f}s, action shape: {action_tensor.shape}"
        )

        # 4. Apply postprocessor
        start_postprocess = time.perf_counter()
        _, chunk_size, _ = action_tensor.shape

        processed_actions = []
        for i in range(chunk_size):
            single_action = action_tensor[:, i, :]
            transition = create_transition(action=single_action, observation=raw_observation)
            processed_transition = self.postprocessor._forward(transition)
            processed_action = processed_transition[TransitionKey.ACTION]
            processed_actions.append(processed_action)

        action_tensor = torch.stack(processed_actions, dim=1).squeeze(0)
        self.logger.debug(f"Postprocessed action shape: {action_tensor.shape}")

        # 5. Convert to TimedAction list
        action_chunk = self._time_action_chunk(
            observation_t.get_timestamp(), list(action_tensor), observation_t.get_timestep()
        )
        postprocess_stops = time.perf_counter()
        postprocessing_time = postprocess_stops - start_postprocess

        self.logger.info(
            f"Observation {observation_t.get_timestep()} | "
            f"Total time: {1000 * (postprocess_stops - start_prepare):.2f}ms"
        )

        self.logger.debug(
            f"Observation {observation_t.get_timestep()} | "
            f"Prepare time: {1000 * prepare_time:.2f}ms | "
            f"Preprocessing time: {1000 * preprocessing_time:.2f}ms | "
            f"Inference time: {1000 * inference_time:.2f}ms | "
            f"Postprocessing time: {1000 * postprocessing_time:.2f}ms | "
            f"Total time: {1000 * (postprocess_stops - start_prepare):.2f}ms"
        )

        return action_chunk

    def stop(self):
        """Stop the server."""
        self._reset_server()
        self.logger.info("Server stopping...")


def serve(config: PolicyServerConfig, engine_path: str):
    """Start the TensorRT PolicyServer."""
    logging.info(f"Starting TensorRT Policy Server with config: {config}")

    policy_server = TensorRTPolicyServer(config, engine_path)

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(policy_server, server)
    server.add_insecure_port(f"{config.host}:{config.port}")

    policy_server.logger.info(f"TensorRT PolicyServer started on {config.host}:{config.port}")
    server.start()

    try:
        server.wait_for_termination()
    finally:
        policy_server.logger.info("Server terminated")
        # Clean up CUDA context
        if TRT_AVAILABLE:
            global _cuda_ctx
            _cuda_ctx.pop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TensorRT-accelerated async policy server")
    parser.add_argument("--engine_path", type=str, required=True, help="Path to TensorRT engine")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--inference_latency", type=float, default=0.033)
    parser.add_argument("--obs_queue_timeout", type=float, default=1.0)

    args = parser.parse_args()

    config = PolicyServerConfig(
        host=args.host,
        port=args.port,
        fps=args.fps,
        inference_latency=args.inference_latency,
        obs_queue_timeout=args.obs_queue_timeout,
    )

    serve(config, args.engine_path)
