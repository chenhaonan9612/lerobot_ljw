#!/usr/bin/env python
"""
RTC RPC Server — policy inference server that replicates the get_actions()
thread from eval_with_real_robot.py over gRPC.

Architecture (mirrors eval_with_real_robot.py):
    eval_with_real_robot.py          →  client / server split
    ─────────────────────────        ──────────────────────────
    get_actions thread               →  RTCRPCServer (this file)
      ├ capture obs                      ├ receive obs via gRPC
      ├ preprocess                       ├ preprocess
      ├ policy.predict_action_chunk      ├ policy.predict_action_chunk
      ├ postprocess                      ├ postprocess
      └ action_queue.merge()             └ trim by real_delay, return via gRPC

    actor_control thread             →  RTCRPCClient (rtc_rpc_client.py)

Usage:
    python examples/rtc/rtc_rpc_server.py \
        --host=0.0.0.0 --port=8080 --fps=30 \
        --rtc.enabled=true --rtc.execution_horizon=20
"""

import logging
import math
import pickle  # nosec
import threading
import time
from concurrent import futures
from dataclasses import asdict, dataclass, field
from pprint import pformat
from queue import Empty, Queue
from typing import Any

import draccus
import grpc
import torch

from lerobot.configs.types import RTCAttentionSchedule
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.processor import PolicyAction, PolicyProcessorPipeline
from lerobot.processor.converters import create_transition
from lerobot.processor.core import TransitionKey
from lerobot.transport import services_pb2, services_pb2_grpc  # type: ignore
from lerobot.transport.utils import receive_bytes_in_chunks

from lerobot.async_inference.constants import SUPPORTED_POLICIES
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
from lerobot.async_inference.rtc_server_state import RTCServerInferenceState

logging.basicConfig(level=logging.INFO)
logger = get_logger("rtc_rpc_server")


@dataclass
class RTCRPCServerConfig:
    host: str = field(default="0.0.0.0", metadata={"help": "Host address"})
    port: int = field(default=8080, metadata={"help": "Port number"})
    fps: int = field(default=30, metadata={"help": "Control frequency (Hz)"})
    inference_latency: float = field(default=0.0, metadata={"help": "Min inference latency (throttle)"})
    obs_queue_timeout: float = field(default=2.0, metadata={"help": "Observation queue timeout (s)"})
    rtc: RTCConfig = field(
        default_factory=lambda: RTCConfig(
            enabled=True, execution_horizon=20,
            max_guidance_weight=1.0,
            prefix_attention_schedule=RTCAttentionSchedule.EXP,
        )
    )

    @property
    def environment_dt(self) -> float:
        return 1.0 / self.fps


class RTCRPCServer(services_pb2_grpc.AsyncInferenceServicer):
    """gRPC server replicating the get_actions() logic from eval_with_real_robot.py."""

    def __init__(self, config: RTCRPCServerConfig):
        self.config = config
        self.shutdown_event = threading.Event()
        self.fps_tracker = FPSTracker(target_fps=config.fps)
        self.observation_queue: Queue = Queue(maxsize=1)
        self._predicted_timesteps_lock = threading.Lock()
        self._predicted_timesteps: set = set()
        self.last_processed_obs: TimedObservation | None = None

        self.device: str | None = None
        self.policy_type: str | None = None
        self.lerobot_features: dict | None = None
        self.actions_per_chunk: int | None = None
        self.policy = None
        self.preprocessor: PolicyProcessorPipeline[dict[str, Any], dict[str, Any]] | None = None
        self.postprocessor: PolicyProcessorPipeline[PolicyAction, PolicyAction] | None = None
        self.current_instruction: str | None = None
        self.rtc_inference_state = RTCServerInferenceState()

    @property
    def running(self) -> bool:
        return not self.shutdown_event.is_set()

    @property
    def policy_image_features(self):
        return self.policy.config.image_features

    def _reset_server(self):
        self.shutdown_event.set()
        self.observation_queue = Queue(maxsize=1)
        with self._predicted_timesteps_lock:
            self._predicted_timesteps = set()
        self.rtc_inference_state.reset()

    # ── gRPC methods ──────────────────────────────────────────────────

    def Ready(self, request, context):  # noqa: N802
        logger.info(f"Client {context.peer()} connected")
        self._reset_server()
        self.shutdown_event.clear()
        return services_pb2.Empty()

    def ResetPolicy(self, request, context):  # noqa: N802
        logger.info(f"ResetPolicy from {context.peer()}")
        self._reset_server()
        self.shutdown_event.clear()
        self.last_processed_obs = None
        return services_pb2.Empty()

    def SendPolicyInstructions(self, request, context):  # noqa: N802
        if not self.running:
            return services_pb2.Empty()
        policy_specs = pickle.loads(request.data)  # nosec
        if not isinstance(policy_specs, RemotePolicyConfig):
            raise TypeError(f"Expected RemotePolicyConfig, got {type(policy_specs)}")
        if policy_specs.policy_type not in SUPPORTED_POLICIES:
            raise ValueError(f"Unsupported policy: {policy_specs.policy_type}")

        logger.info(f"Loading {policy_specs.policy_type} from {policy_specs.pretrained_name_or_path}")
        self.device = policy_specs.device
        self.policy_type = policy_specs.policy_type
        self.lerobot_features = policy_specs.lerobot_features
        self.actions_per_chunk = policy_specs.actions_per_chunk

        policy_class = get_policy_class(self.policy_type)
        t0 = time.perf_counter()
        self.policy = policy_class.from_pretrained(policy_specs.pretrained_name_or_path)
        self.policy.to(self.device)

        # Enable RTC
        self.policy.config.rtc_config = self.config.rtc
        self.policy.init_rtc_processor()

        device_override = {"device": self.device}
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=policy_specs.pretrained_name_or_path,
            preprocessor_overrides={
                "device_processor": device_override,
                "rename_observations_processor": {"rename_map": policy_specs.rename_map},
            },
            postprocessor_overrides={"device_processor": device_override},
        )
        self.policy.eval()
        logger.info(f"Policy loaded on {self.device} in {time.perf_counter()-t0:.2f}s "
                     f"(RTC={self.config.rtc.enabled})")
        return services_pb2.Empty()

    def UpdateInstruction(self, request, context):  # noqa: N802
        if not self.running:
            return services_pb2.Empty()
        self.current_instruction = pickle.loads(request.data)  # nosec
        logger.info(f"Instruction updated: {self.current_instruction}")
        return services_pb2.Empty()

    def SendObservations(self, request_iterator, context):  # noqa: N802
        receive_time = time.time()
        received_bytes = receive_bytes_in_chunks(
            request_iterator, None, self.shutdown_event, logger)
        timed_obs = pickle.loads(received_bytes)  # nosec

        one_way = receive_time - timed_obs.get_timestamp()
        if one_way >= 0:
            self.rtc_inference_state.update_network_delay(one_way)

        should_enqueue = (
            timed_obs.must_go
            or self.last_processed_obs is None
            or self._obs_ok(timed_obs)
        )
        if should_enqueue:
            if self.observation_queue.full():
                self.observation_queue.get_nowait()
            self.observation_queue.put(timed_obs)
        return services_pb2.Empty()

    def GetActions(self, request, context):  # noqa: N802
        try:
            obs = self.observation_queue.get(timeout=self.config.obs_queue_timeout)
            call_start = time.perf_counter()
            with self._predicted_timesteps_lock:
                self._predicted_timesteps.add(obs.get_timestep())

            result = self._predict_action_chunk(obs)
            data = pickle.dumps(result)  # nosec
            elapsed = time.perf_counter() - call_start
            time.sleep(max(0, self.config.inference_latency - elapsed))
            return services_pb2.Actions(data=data)
        except Empty:
            return services_pb2.Actions(data=b"")
        except Exception as e:
            logger.error(f"GetActions error: {e}", exc_info=True)
            return services_pb2.Actions(data=b"")

    # ── Inference pipeline (mirrors get_actions in eval_with_real_robot.py) ──

    def _obs_ok(self, obs: TimedObservation) -> bool:
        with self._predicted_timesteps_lock:
            if obs.get_timestep() in self._predicted_timesteps:
                return False
        if self.last_processed_obs and observations_similar(
                obs, self.last_processed_obs, lerobot_features=self.lerobot_features):
            return False
        return True

    def _predict_action_chunk(self, observation_t: TimedObservation) -> dict:
        """Full pipeline: prepare → preprocess → RTC inference → postprocess → trim.

        Returns a dict with:
            'actions': list[torch.Tensor]  — postprocessed, trimmed by real_delay
            'rtc_enabled': bool
            'real_delay': int
            'obs_timestep': int
        """
        start_all = time.perf_counter()
        env_dt = self.config.environment_dt

        # 1. Prepare observation
        obs_dict = observation_t.get_observation()
        if self.current_instruction is not None:
            obs_dict["task"] = self.current_instruction
        raw_observation: Observation = raw_observation_to_observation(
            obs_dict, self.lerobot_features, self.policy_image_features)

        # 2. Preprocess
        preprocessed = self.preprocessor(raw_observation)
        self.last_processed_obs = observation_t

        # 3. RTC-aware inference
        rtc_config = getattr(self.policy.config, "rtc_config", None)
        rtc_enabled = bool(rtc_config and getattr(rtc_config, "enabled", False))

        rtc_kwargs = (
            self.rtc_inference_state.get_inference_kwargs(
                current_timestep=observation_t.get_timestep(),
                environment_dt=env_dt,
            ) if rtc_enabled else {}
        )

        start_inf = time.perf_counter()
        chunk = self.policy.predict_action_chunk(preprocessed, **rtc_kwargs)
        if chunk.ndim != 3:
            chunk = chunk.unsqueeze(0)
        chunk = chunk[:, :self.actions_per_chunk, :]
        inference_time = time.perf_counter() - start_inf

        # Update RTC state (uses pre-postprocess chunk, like eval_with_real_robot.py)
        total_server_latency = time.perf_counter() - start_all
        if rtc_enabled:
            self.rtc_inference_state.update(
                action_chunk=chunk,
                chunk_start_timestep=observation_t.get_timestep(),
                total_server_latency=total_server_latency,
            )

        # 4. Postprocess each step
        _, chunk_size, _ = chunk.shape
        processed = []
        for i in range(chunk_size):
            single = chunk[:, i, :]
            transition = create_transition(action=single, observation=raw_observation)
            out = self.postprocessor._forward(transition)
            processed.append(out[TransitionKey.ACTION])
        action_tensor = torch.stack(processed, dim=1).squeeze(0)  # (chunk_size, action_dim)

        # 5. Compute real_delay — mirrors eval_with_real_robot.py new_delay
        total_time = time.perf_counter() - start_all
        real_delay = math.ceil(total_time / env_dt) if rtc_enabled else 0

        # 6. Trim first real_delay actions (like ActionQueue._replace_actions_queue)
        if rtc_enabled and real_delay < len(action_tensor):
            action_tensor = action_tensor[real_delay:]
        elif rtc_enabled:
            logger.warning(f"real_delay={real_delay} >= chunk_len={len(action_tensor)}")
            action_tensor = action_tensor[-1:]  # keep at least 1

        logger.info(
            f"Obs #{observation_t.get_timestep()} | "
            f"Inference: {inference_time*1000:.0f}ms | Total: {total_time*1000:.0f}ms | "
            f"real_delay={real_delay} | actions_sent={len(action_tensor)} | "
            f"RTC={rtc_enabled}"
        )

        return {
            "actions": list(action_tensor),  # list of (action_dim,) tensors
            "rtc_enabled": rtc_enabled,
            "real_delay": real_delay,
            "obs_timestep": observation_t.get_timestep(),
        }

    def stop(self):
        self._reset_server()
        logger.info("Server stopping")


@draccus.wrap()
def serve(cfg: RTCRPCServerConfig):
    logging.info(pformat(asdict(cfg)))
    server_impl = RTCRPCServer(cfg)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    services_pb2_grpc.add_AsyncInferenceServicer_to_server(server_impl, server)
    server.add_insecure_port(f"{cfg.host}:{cfg.port}")
    logger.info(f"RTC RPC Server on {cfg.host}:{cfg.port} (RTC={cfg.rtc.enabled})")
    server.start()
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        server_impl.stop()
        server.stop(grace=5)
    logger.info("Server terminated")


if __name__ == "__main__":
    serve()
