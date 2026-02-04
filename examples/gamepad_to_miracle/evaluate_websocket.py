#!/usr/bin/env python

"""
使用 WebSocket Policy 在 MiracleRobot 上评估远程推理服务。

此脚本通过 WebSocket 连接远程策略服务器，在机器人上运行推理并记录结果。
支持 pose 和 joint 控制模式。

Usage:
    python evaluate_websocket.py --host <server_host> --port <server_port> --control-mode pose
"""

import argparse
import logging

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import combine_feature_dicts
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.processor import RobotAction, RobotObservation, RobotProcessorPipeline, make_default_robot_action_processor
from lerobot.processor.converters import (
    observation_to_transition,
    robot_action_observation_to_transition,
    transition_to_observation,
    transition_to_robot_action,
)
from lerobot.scripts.lerobot_record import record_loop
from lerobot.teleoperators.gamepad.configuration_gamepad import GamepadTeleopConfig
from lerobot.teleoperators.gamepad.teleop_gamepad import GamepadTeleop
from lerobot.processor.piper_processor import (
    DeltaBoundsAndSafety,
    JointDeltaToAbsolute,
)
from lerobot.processor.ros2_processor import EEDeltaToAbsoluteWithArmPrefix
from lerobot.robots.miracle_robot_ros2.config_miracle_robot_ros2 import MiracleRobotROS2Config
from lerobot.robots.miracle_robot_ros2.miracle_robot_ros2 import MiracleRobotROS2, get_joint_names
from lerobot.utils.control_utils import init_keyboard_listener
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say, init_logging
from lerobot.motors.miracle import MIRACLE_SPECS

# 导入 WebSocket Policy
from openpi_client import (
    WebSocketPolicy,
    WebSocketPolicyConfig,
    make_passthrough_preprocessor,
    make_passthrough_postprocessor,
)

# Default configuration
NUM_EPISODES = 5
FPS = 30
EPISODE_TIME_SEC = 60
RESET_TIME_SEC = 5
TASK_DESCRIPTION = "Evaluate policy on robot"


def main():
    parser = argparse.ArgumentParser(description="Evaluate WebSocket policy on MiracleRobot")
    parser.add_argument("--arm", type=str, default="right_arm", help="Arm namespace")
    parser.add_argument("--control-mode", type=str, default="pose", choices=["joint", "pose"],
                        help="Control mode: joint or pose")
    parser.add_argument("--num-episodes", type=int, default=NUM_EPISODES, help="Number of episodes to evaluate")
    parser.add_argument("--episode-time", type=int, default=EPISODE_TIME_SEC, help="Max episode duration in seconds")
    parser.add_argument("--fps", type=int, default=FPS, help="Control frames per second")
    parser.add_argument("--task", type=str, default=TASK_DESCRIPTION, help="Task description")

    # WebSocket 服务器配置
    parser.add_argument("--host", type=str, default="localhost", help="WebSocket server host")
    parser.add_argument("--port", type=int, default=8000, help="WebSocket server port")
    parser.add_argument("--api-key", type=str, default=None, help="API key for authentication")

    # 数据集配置
    parser.add_argument("--dataset-id", type=str, default="miracle_websocket_eval", help="Dataset repo ID")
    parser.add_argument("--dataset-root", type=str, default="./data/miracle_websocket_eval/", help="Dataset root path")

    args = parser.parse_args()

    init_logging()

    # Create robot configuration
    robot_config = MiracleRobotROS2Config(
        arm_namespace=args.arm,
        use_both_arms=False,
        control_mode=args.control_mode,
        cameras={},
    )

    # Initialize robot
    robot = MiracleRobotROS2(robot_config)

    # Create teleoperator (for intervention)
    teleop_config = GamepadTeleopConfig(
        use_gripper=True,
        control_mode=args.control_mode,
        gamepad_type="miracle",
    )
    gamepad = GamepadTeleop(teleop_config)

    # Get motor names for this arm
    motor_names = get_joint_names(args.arm)
    motor_names_with_gripper = motor_names + [f"{args.arm}_gripper"]

    # Build joint limits with arm prefix for gripper
    joint_limits = dict(MIRACLE_SPECS[f"{args.arm}_joint_limits"])
    joint_limits[f"{args.arm}_gripper"] = MIRACLE_SPECS["gripper_limits"]["gripper"]

    # Build processor pipelines based on control mode
    if args.control_mode == "joint":
        # Joint mode: delta -> absolute joint angles
        teleop_action_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation], RobotAction
        ](
            steps=[
                DeltaBoundsAndSafety(
                    max_joint_delta=0.1,
                    max_gripper_delta=0.25,
                ),
                JointDeltaToAbsolute(
                    motor_names=motor_names_with_gripper,
                    max_delta=0.05,
                    joint_limits=joint_limits,
                ),
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )
    else:
        # Pose mode: delta -> absolute EE pose
        teleop_action_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation], RobotAction
        ](
            steps=[
                DeltaBoundsAndSafety(
                    max_translation_delta=0.01,
                    max_rotation_delta=4,
                    max_gripper_delta=0.25,
                ),
                EEDeltaToAbsoluteWithArmPrefix(
                    arm_namespace=args.arm,
                    use_latched_reference=False,
                ),
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )

    robot_action_processor = make_default_robot_action_processor()

    # Observation processor: pass-through
    robot_observation_processor = RobotProcessorPipeline[RobotObservation, RobotObservation](
        steps=[],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )

    # Create dataset for recording
    dataset = LeRobotDataset.create(
        repo_id=args.dataset_id,
        fps=args.fps,
        root=args.dataset_root,
        features=combine_feature_dicts(
            aggregate_pipeline_dataset_features(
                pipeline=robot_observation_processor,
                initial_features=create_initial_features(observation=robot.observation_features),
                use_videos=False,
            ),
            aggregate_pipeline_dataset_features(
                pipeline=teleop_action_processor,
                initial_features=create_initial_features(action=gamepad.action_features),
                use_videos=False,
            ),
        ),
        robot_type=robot.name,
        use_videos=False,
    )

    # 创建 WebSocket Policy
    policy_config = WebSocketPolicyConfig(
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        image_size=224,
        image_keys={
            "observation.images.front": "observation/main_image",
            "observation.images.wrist": "observation/wrist_image",
        },
        state_key="observation.state",
        n_action_steps=50,
    )

    policy = WebSocketPolicy(policy_config)

    # 创建 pass-through preprocessor/postprocessor
    # WebSocketPolicy 内部处理了数据预处理，这些只是为了兼容 record_loop 的类型检查
    preprocessor = make_passthrough_preprocessor()
    postprocessor = make_passthrough_postprocessor()

    # 获取服务端元数据
    server_metadata = policy.get_server_metadata()
    logging.info(f"Connected to server, metadata: {server_metadata}")

    # Connect robot and teleoperator
    robot.connect()
    gamepad.connect()

    # Initialize keyboard listener
    listener, events = init_keyboard_listener()

    if not robot.is_connected:
        raise ValueError("Robot is not connected!")

    logging.info(f"Starting evaluation loop in {args.control_mode} mode...")
    episode_idx = 0

    with VideoEncodingManager(dataset):
        while episode_idx < args.num_episodes and not events.get("stop_recording", False):
            log_say(f"Running inference, recording eval episode {episode_idx + 1} of {args.num_episodes}")

            # Reset processors and policy
            teleop_action_processor.reset()
            robot_action_processor.reset()
            robot_observation_processor.reset()
            policy.reset()

            # Main record loop with WebSocket policy
            record_loop(
                robot=robot,
                events=events,
                fps=args.fps,
                policy=policy,  # type: ignore[arg-type]
                preprocessor=preprocessor,  # type: ignore[arg-type]
                postprocessor=postprocessor,  # type: ignore[arg-type]
                dataset=dataset,
                control_time_s=args.episode_time,
                single_task=args.task,
                display_data=True,
                teleop_action_processor=teleop_action_processor,
                robot_action_processor=robot_action_processor,
                robot_observation_processor=robot_observation_processor,
            )

            # Reset environment
            if not events.get("stop_recording", False) and (
                episode_idx < args.num_episodes - 1 or events.get("rerecord_episode", False)
            ):
                log_say("Reset the environment")
                robot.open_gripper()
                precise_sleep(2)
                robot.reset()
                precise_sleep(3)

                teleop_action_processor.reset()
                robot_action_processor.reset()
                robot_observation_processor.reset()
                policy.reset()

                record_loop(
                    robot=robot,
                    events=events,
                    fps=args.fps,
                    teleop=None,
                    control_time_s=RESET_TIME_SEC,
                    single_task=args.task,
                    display_data=True,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                )

            if events.get("rerecord_episode", False):
                log_say("Re-record episode")
                events["rerecord_episode"] = False
                events["exit_early"] = False
                dataset.clear_episode_buffer()
                continue

            # Save episode
            dataset.save_episode()
            episode_idx += 1

    # Cleanup
    log_say("Stop recording")
    robot.disconnect()
    gamepad.disconnect()
    if listener is not None:
        listener.stop()

    dataset.finalize()


if __name__ == "__main__":
    main()
