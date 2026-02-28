#!/usr/bin/env python
"""
RTC RPC Client — 3 threads, pipelined obs upload.

Why 3 threads with continuous obs sending works:
    While the server runs inference on obs_A (~700ms), the client is ALREADY
    uploading obs_B (~1.5s over public internet). When inference_A finishes,
    obs_B is already in the server queue → inference_B starts IMMEDIATELY.

    Server's observation_queue(maxsize=1) discards stale obs automatically.
    This pipelining ensures ~1s between action chunks instead of ~3s.

    obs_sender:   [upload A][upload B][upload C][upload D]...  (continuous)
    server:       [infer A][infer B][infer C][infer D]...      (back-to-back)
    action_recv:       [recv A] [recv B] [recv C]...
    actor:        [exec A 0.93s][exec B 0.93s][exec C]...      (near-continuous)

Usage:
    python examples/rtc/rtc_rpc_client.py \
        --robot.type=piper_follower \
        --robot.cameras="{ front: {type: opencv, ...}}" \
        --task="Pick a bottle" \
        --server_address=192.168.1.100:8013 \
        --policy_type=pi05 \
        --pretrained_name_or_path=/path/to/model \
        --actions_per_chunk=50 --policy_device=cuda \
        --rtc_enabled=true --action_queue_size_to_get_new_actions=30 \
        --duration=120
"""

import logging
import pickle  # nosec
import sys
import threading
import time
import traceback
from dataclasses import asdict, dataclass, field
from pprint import pformat

import draccus
import grpc
import torch
from torch import Tensor

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    koch_follower,
    so100_follower,
    so101_follower,
)
from lerobot.robots.utils import make_robot_from_config
from lerobot.processor.factory import make_default_robot_action_processor
from lerobot.transport import services_pb2, services_pb2_grpc  # type: ignore
from lerobot.transport.utils import grpc_channel_options, send_bytes_in_chunks

from lerobot.async_inference.helpers import (
    RemotePolicyConfig,
    TimedObservation,
    get_logger,
    map_robot_keys_to_lerobot_features,
)

try:
    from lerobot.robots import piper_follower  # noqa: F401
except ImportError:
    pass
try:
    from lerobot.robots import bi_so100_follower, omx_follower  # noqa: F401
except ImportError:
    pass

logging.basicConfig(level=logging.INFO)
logger = get_logger("rtc_rpc_client")


# ── Thread-safe action buffer ────────────────────────────────────────

class SimpleActionBuffer:
    def __init__(self):
        self.actions: list[Tensor] = []
        self.index: int = 0
        self.lock = threading.Lock()

    def replace(self, new_actions: list[Tensor]):
        with self.lock:
            self.actions = list(new_actions)
            self.index = 0

    def append(self, new_actions: list[Tensor]):
        with self.lock:
            remaining = self.actions[self.index:]
            self.actions = remaining + list(new_actions)
            self.index = 0

    def get(self) -> Tensor | None:
        with self.lock:
            if self.index >= len(self.actions):
                return None
            action = self.actions[self.index].clone()
            self.index += 1
            return action

    def qsize(self) -> int:
        with self.lock:
            return max(0, len(self.actions) - self.index)

    def empty(self) -> bool:
        return self.qsize() <= 0


# ── Thread-safe robot wrapper ────────────────────────────────────────

class RobotWrapper:
    def __init__(self, robot: Robot):
        self.robot = robot
        self.lock = threading.Lock()

    def get_observation(self) -> dict[str, Tensor]:
        with self.lock:
            return self.robot.get_observation()

    def send_action(self, action):
        with self.lock:
            self.robot.send_action(action)

    def action_features(self) -> list[str]:
        with self.lock:
            return self.robot.action_features

    def disconnect(self):
        with self.lock:
            self.robot.disconnect()


# ── Configuration ────────────────────────────────────────────────────

@dataclass
class RTCRPCClientConfig:
    policy_type: str = field(metadata={"help": "Policy type (pi0, pi05, smolvla)"})
    pretrained_name_or_path: str = field(metadata={"help": "Model path"})
    robot: RobotConfig = field(metadata={"help": "Robot config"})
    actions_per_chunk: int = field(default=50, metadata={"help": "Actions per chunk"})
    policy_device: str = field(default="cuda", metadata={"help": "Device for inference"})
    server_address: str = field(default="localhost:8080", metadata={"help": "Server host:port"})
    fps: float = field(default=30.0, metadata={"help": "Control frequency (Hz)"})
    task: str = field(default="", metadata={"help": "Task instruction"})
    duration: float = field(default=120.0, metadata={"help": "Run duration (s)"})
    rtc_enabled: bool = field(default=True, metadata={"help": "RTC mode"})
    action_queue_size_to_get_new_actions: int = field(
        default=30, metadata={"help": "Request new chunk when queue drops to this"}
    )

    @property
    def environment_dt(self) -> float:
        return 1.0 / self.fps


# ── Thread 1: obs sender (continuous, pipelined) ─────────────────────

def obs_sender_thread_fn(
    robot: RobotWrapper,
    action_buffer: SimpleActionBuffer,
    shutdown_event: threading.Event,
    cfg: RTCRPCClientConfig,
    stub: services_pb2_grpc.AsyncInferenceStub,
    timestep_counter: list,
    must_go_event: threading.Event,
):
    """Continuously sends observations to server.

    Does NOT wait for actions — sends obs as fast as the network allows.
    Server's observation_queue(maxsize=1) auto-discards stale obs.
    This ensures the server always has a fresh obs ready when inference completes.

    must_go is emitted as a one-shot signal: once sent while the queue is empty,
    it is cleared and will be re-armed by the action receiver after new actions arrive.
    """
    try:
        logger.info("[OBS_SENDER] Thread starting")

        threshold = cfg.action_queue_size_to_get_new_actions
        if not cfg.rtc_enabled:
            threshold = 0

        while not shutdown_event.is_set():
            if action_buffer.qsize() > threshold:
                time.sleep(0.1)
                continue

            obs_raw = robot.get_observation()
            obs_raw["task"] = cfg.task

            timestep = timestep_counter[0]
            queue_empty = action_buffer.empty()
            must_go = must_go_event.is_set() and queue_empty
            timed_obs = TimedObservation(
                timestamp=time.time(),
                observation=obs_raw,
                timestep=timestep,
                must_go=must_go,
            )

            obs_bytes = pickle.dumps(timed_obs)
            obs_iter = send_bytes_in_chunks(
                obs_bytes, services_pb2.Observation,
                log_prefix="[CLIENT] Obs", silent=True,
            )
            stub.SendObservations(obs_iter)
            if must_go:
                must_go_event.clear()
            logger.debug(f"[OBS_SENDER] Sent obs #{timestep}")

    except Exception as e:
        logger.error(f"[OBS_SENDER] Fatal: {e}")
        logger.error(traceback.format_exc())
        shutdown_event.set()


# ── Thread 2: action receiver (blocks on GetActions) ─────────────────

def action_receiver_thread_fn(
    action_buffer: SimpleActionBuffer,
    shutdown_event: threading.Event,
    cfg: RTCRPCClientConfig,
    stub: services_pb2_grpc.AsyncInferenceStub,
    must_go_event: threading.Event,
):
    """Continuously polls GetActions. Updates buffer when actions arrive."""
    try:
        logger.info("[ACTION_RECV] Thread starting")

        while not shutdown_event.is_set():
            try:
                response = stub.GetActions(services_pb2.Empty())
                if len(response.data) == 0:
                    continue

                result = pickle.loads(response.data)  # nosec
                actions = result["actions"]
                rtc = result.get("rtc_enabled", cfg.rtc_enabled)

                if rtc:
                    action_buffer.replace(actions)
                else:
                    action_buffer.append(actions)
                must_go_event.set()

                logger.info(
                    f"[ACTION_RECV] Got {len(actions)} actions | "
                    f"Q={action_buffer.qsize()} | "
                    f"real_delay={result.get('real_delay', 0)}"
                )

            except grpc.RpcError as e:
                if not shutdown_event.is_set():
                    logger.error(f"[ACTION_RECV] gRPC error: {e}")
                    time.sleep(0.1)

    except Exception as e:
        logger.error(f"[ACTION_RECV] Fatal: {e}")
        logger.error(traceback.format_exc())
        shutdown_event.set()


# ── Thread 3: actor ──────────────────────────────────────────────────

def actor_thread_fn(
    robot: RobotWrapper,
    action_buffer: SimpleActionBuffer,
    shutdown_event: threading.Event,
    cfg: RTCRPCClientConfig,
    timestep_counter: list,
    robot_action_processor,
):
    try:
        logger.info("[ACTOR] Thread starting")
        action_interval = 1.0 / cfg.fps
        action_count = 0

        while not shutdown_event.is_set():
            start = time.perf_counter()

            action = action_buffer.get()
            if action is not None:
                action = action.cpu()
                action_dict = {
                    key: action[i].item()
                    for i, key in enumerate(robot.action_features())
                }
                action_processed = robot_action_processor((action_dict, None))
                robot.send_action(action_processed)
                action_count += 1
                timestep_counter[0] = action_count

            dt = time.perf_counter() - start
            time.sleep(max(0, action_interval - dt - 0.001))

        logger.info(f"[ACTOR] Shutdown. Total actions: {action_count}")
    except Exception as e:
        logger.error(f"[ACTOR] Fatal: {e}")
        logger.error(traceback.format_exc())
        shutdown_event.set()
        sys.exit(1)


# ── Main ─────────────────────────────────────────────────────────────

@draccus.wrap()
def main(cfg: RTCRPCClientConfig):
    logging.info(pformat(asdict(cfg)))

    # 1. Robot
    logger.info(f"Connecting robot: {cfg.robot.type}")
    robot_hw = make_robot_from_config(cfg.robot)
    robot_hw.connect()
    robot = RobotWrapper(robot_hw)

    # 2. Server
    logger.info(f"Connecting to server: {cfg.server_address}")
    channel = grpc.insecure_channel(
        cfg.server_address,
        grpc_channel_options(initial_backoff=f"{cfg.environment_dt:.4f}s"),
    )
    stub = services_pb2_grpc.AsyncInferenceStub(channel)
    stub.Ready(services_pb2.Empty())
    logger.info("Server handshake OK")

    lerobot_features = map_robot_keys_to_lerobot_features(robot_hw)
    policy_config = RemotePolicyConfig(
        cfg.policy_type, cfg.pretrained_name_or_path,
        lerobot_features, cfg.actions_per_chunk, cfg.policy_device,
    )
    stub.SendPolicyInstructions(
        services_pb2.PolicySetup(data=pickle.dumps(policy_config))
    )
    logger.info("Policy instructions sent")

    if cfg.task:
        stub.UpdateInstruction(
            services_pb2.InstructionUpdate(data=pickle.dumps(cfg.task))
        )
        logger.info(f"Task: {cfg.task}")

    # 3. Shared state
    action_buffer = SimpleActionBuffer()
    shutdown_event = threading.Event()
    timestep_counter = [0]
    must_go_event = threading.Event()
    must_go_event.set()
    robot_action_processor = make_default_robot_action_processor()

    # 4. Three threads (pipelined)
    t_obs = threading.Thread(
        target=obs_sender_thread_fn,
        args=(robot, action_buffer, shutdown_event, cfg, stub, timestep_counter, must_go_event),
        daemon=True, name="ObsSender",
    )
    t_recv = threading.Thread(
        target=action_receiver_thread_fn,
        args=(action_buffer, shutdown_event, cfg, stub, must_go_event),
        daemon=True, name="ActionRecv",
    )
    t_actor = threading.Thread(
        target=actor_thread_fn,
        args=(robot, action_buffer, shutdown_event, cfg,
              timestep_counter, robot_action_processor),
        daemon=True, name="Actor",
    )

    t_obs.start()
    t_recv.start()
    t_actor.start()
    logger.info("3 threads started (pipelined obs upload)")

    # 5. Monitor
    logger.info(f"Running for {cfg.duration}s...")
    t0 = time.time()
    try:
        while not shutdown_event.is_set() and (time.time() - t0) < cfg.duration:
            time.sleep(5)
            logger.info(
                f"[MAIN] t={time.time()-t0:.0f}s | "
                f"Q={action_buffer.qsize()} | "
                f"executed={timestep_counter[0]}"
            )
    except KeyboardInterrupt:
        logger.info("Interrupted")

    # 6. Cleanup
    logger.info("Shutting down...")
    shutdown_event.set()
    for t in [t_obs, t_recv, t_actor]:
        if t.is_alive():
            t.join(timeout=5)
    robot.disconnect()
    channel.close()
    logger.info("Done")


if __name__ == "__main__":
    main()
