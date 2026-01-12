#!/usr/bin/env python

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
Evaluate a pretrained policy on the ROS2 robot.

This script runs a trained policy on the robot and records the results.

Usage:
    python evaluate.py --model_id <model_repo_id> --dataset_id <dataset_repo_id>
"""

import argparse
import logging

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import combine_feature_dicts
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors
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
from lerobot.model.piper_kinematics import PiperKinematics
from lerobot.processor.piper_processor import (
    DeltaBoundsAndSafety,
    EEDeltaToAbsolute,
    ForwardKinematicsJointsToEE,
    InverseKinematicsEEToJoints,
    JointDeltaToAbsolute,
)
from lerobot.robots.tian_robot_ros2.config_tian_robot_ros2 import TianRobotROS2Config
from lerobot.robots.tian_robot_ros2.tian_robot_ros2 import TianRobotROS2
from lerobot.utils.control_utils import init_keyboard_listener
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say, init_logging
from lerobot.utils.visualization_utils import init_rerun
from lerobot.motors.piper import MOTOR_NAMES, PIPER_SPECS

# Default configuration
NUM_EPISODES = 5
FPS = 30
EPISODE_TIME_SEC = 60
RESET_TIME_SEC = 5
TASK_DESCRIPTION = "Evaluate policy on robot"
HF_MODEL_ID = "<hf_username>/<model_repo_id>"
HF_DATASET_ID = "<hf_username>/<dataset_repo_id>"
CONTROL_MODE = "pose"


def main():
    parser = argparse.ArgumentParser(description="Evaluate policy on ROS2 robot")
    parser.add_argument("--arm", type=str, default="right_arm", choices=["right_arm", "left_arm"],
                        help="Which arm to control")
    parser.add_argument("--control_mode", type=str, default="pose", choices=["joint", "pose"],
                        help="Control mode: joint or pose")
    parser.add_argument("--num_episodes", type=int, default=NUM_EPISODES,
                        help="Number of episodes to evaluate")
    parser.add_argument("--episode_time", type=int, default=EPISODE_TIME_SEC,
                        help="Maximum episode duration in seconds")
    parser.add_argument("--fps", type=int, default=FPS,
                        help="Control frames per second")
    parser.add_argument("--model_id", type=str, default=HF_MODEL_ID,
                        help="Hugging Face model ID")
    parser.add_argument("--dataset_id", type=str, default=HF_DATASET_ID,
                        help="Hugging Face dataset ID (for stats)")
    parser.add_argument("--task", type=str, default=TASK_DESCRIPTION,
                        help="Task description")
    args = parser.parse_args()

    init_logging()

    # Create robot configuration
    robot_config = TianRobotROS2Config(
        arm_namespace=args.arm,
        use_both_arms=False,
        control_mode=args.control_mode,
        cameras={},  # No cameras needed for evaluation (policy uses images from dataset)
        max_relative_target=100.0,
    )

    # Initialize robot
    robot = TianRobotROS2(robot_config)

    # Create kinematics solver
    kinematics_solver = PiperKinematics(
        urdf_path="./asset/urdf/piper/piper.urdf",
        target_link_name="link6",
    )

    # Create teleoperator (for intervention)
    teleop_config = GamepadTeleopConfig(
        use_gripper=True,
        control_mode=args.control_mode,
        gamepad_type="piper",
    )
    gamepad = GamepadTeleop(teleop_config)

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
                    motor_names=MOTOR_NAMES,
                    max_delta=0.05,
                    joint_limits=PIPER_SPECS["joint_limits"],
                ),
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )
    else:
        # Pose mode: delta -> EE pose, ROS2 handles IK internally
        teleop_action_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation], RobotAction
        ](
            steps=[
                DeltaBoundsAndSafety(
                    max_translation_delta=0.01,
                    max_rotation_delta=4,
                    max_gripper_delta=0.25,
                ),
                EEDeltaToAbsolute(
                    kinematics=kinematics_solver,
                    motor_names=MOTOR_NAMES,
                    use_latched_reference=False,
                ),
                # Note: InverseKinematicsEEToJoints is NOT needed here
                # because ROS2 handles IK internally when we send pose commands
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )

    robot_action_processor = make_default_robot_action_processor()

    # Observation processor: joint positions -> EE pose
    robot_observation_processor = RobotProcessorPipeline[RobotObservation, RobotObservation](
        steps=[
            ForwardKinematicsJointsToEE(
                kinematics=kinematics_solver,
                motor_names=MOTOR_NAMES,
            )
        ],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )

    # Create dataset for stats
    dataset = LeRobotDataset.create(
        repo_id=args.dataset_id,
        fps=args.fps,
        root="./data/eval/",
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

    # Load policy
    policy = ACTPolicy.from_pretrained(args.model_id)

    # Build policy processors
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy,
        pretrained_path=args.model_id,
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(policy.config.device)}},
    )

    # Connect robot and teleoperator
    robot.connect()
    gamepad.connect()

    # Initialize keyboard listener and visualization
    listener, events = init_keyboard_listener()
    # init_rerun(session_name="gamepad_ros2_evaluate")

    if not robot.is_connected:
        raise ValueError("Robot is not connected!")

    logging.info("Starting evaluation loop...")
    episode_idx = 0

    with VideoEncodingManager(dataset):
        while episode_idx < args.num_episodes and not events.get("stop_recording", False):
            log_say(f"Running inference, recording eval episode {episode_idx + 1} of {args.num_episodes}")

            # Reset processors
            teleop_action_processor.reset()
            robot_action_processor.reset()
            robot_observation_processor.reset()

            # Main record loop with policy
            record_loop(
                robot=robot,
                events=events,
                fps=args.fps,
                policy=policy,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                dataset=dataset,
                control_time_s=args.episode_time,
                single_task=args.task,
                display_data=True,
                teleop_action_processor=teleop_action_processor,
                robot_action_processor=robot_action_processor,
                robot_observation_processor=robot_observation_processor,
            )

            # Reset environment
            if not events["stop_recording"] and ((episode_idx < args.num_episodes - 1) or events.get("rerecord_episode", False)):
                log_say("Reset the environment")
                robot.open_gripper()
                precise_sleep(2)
                robot.reset()
                precise_sleep(3)

                teleop_action_processor.reset()
                robot_action_processor.reset()
                robot_observation_processor.reset()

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
    listener.stop()

    dataset.finalize()

    # Optionally push to hub
    # dataset.push_to_hub()


if __name__ == "__main__":
    main()
