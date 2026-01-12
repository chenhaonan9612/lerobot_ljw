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
Replay a recorded episode on the ROS2 robot.

This script replays an episode from a dataset, sending the recorded
actions to the robot via ROS2.

Usage:
    python replay.py --repo_id <repo_id> --episode_idx 0
"""

import argparse
import logging
import time

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.processor import RobotAction, RobotObservation, RobotProcessorPipeline
from lerobot.processor.converters import (
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot.robots.tian_robot_ros2.config_tian_robot_ros2 import TianRobotROS2Config
from lerobot.robots.tian_robot_ros2.tian_robot_ros2 import TianRobotROS2
from lerobot.model.piper_kinematics import PiperKinematics
from lerobot.processor.piper_processor import InverseKinematicsEEToJoints
from lerobot.utils.constants import ACTION
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say
from lerobot.motors.piper import MOTOR_NAMES

# Default configuration
HF_REPO_ID = "<hf_username>/<dataset_repo_id>"
DATA_DIR = "./data/replay/"


def main():
    parser = argparse.ArgumentParser(description="Replay episode on ROS2 robot")
    parser.add_argument("--arm", type=str, default="right_arm", choices=["right_arm", "left_arm"],
                        help="Which arm to control")
    parser.add_argument("--repo_id", type=str, default=HF_REPO_ID,
                        help="Hugging Face dataset repository ID")
    parser.add_argument("--data_dir", type=str, default=DATA_DIR,
                        help="Local data directory")
    parser.add_argument("--episode_idx", type=int, default=0,
                        help="Episode index to replay")
    parser.add_argument("--control_mode", type=str, default="pose", choices=["joint", "pose"],
                        help="Control mode: joint or pose (default: pose)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    logging.info("Replay script starting...")

    # Create robot configuration
    robot_config = TianRobotROS2Config(
        arm_namespace=args.arm,
        use_both_arms=False,
        control_mode=args.control_mode,
        cameras={},
        max_relative_target=100.0,
    )

    # Initialize robot
    robot = TianRobotROS2(robot_config)

    # Note: In pose mode, ROS2 handles IK internally, so we don't need
    # an IK processor. EE actions are sent directly to ROS2 as pose commands.
    # The kinematics solver is only needed for joint mode with EE actions.
    kinematics_solver = None
    robot_ee_to_joints_processor = None

    if args.control_mode == "joint":
        # For joint mode with EE actions, we need IK
        kinematics_solver = PiperKinematics(
            urdf_path="./asset/urdf/piper/piper.urdf",
            target_link_name="link6",
        )
        robot_ee_to_joints_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation], RobotAction
        ](
            steps=[
                InverseKinematicsEEToJoints(
                    kinematics=kinematics_solver,
                    motor_names=MOTOR_NAMES,
                ),
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )

    # Fetch the dataset to replay
    dataset_path = f"{args.data_dir}{args.repo_id}"
    logging.info(f"Loading dataset from {dataset_path}")
    dataset = LeRobotDataset(args.repo_id, root=dataset_path, episodes=[args.episode_idx])

    # Filter dataset to only include frames from the specified episode
    episode_frames = dataset.hf_dataset.filter(lambda x: x["episode_index"] == args.episode_idx)
    actions = episode_frames.select_columns(ACTION)

    # Connect to the robot
    robot.connect()

    if not robot.is_connected:
        raise ValueError("Robot is not connected!")

    logging.info("Starting replay loop...")
    log_say(f"Replaying episode {args.episode_idx} in {args.control_mode} mode")

    if robot_ee_to_joints_processor:
        robot_ee_to_joints_processor.reset()

    for idx in range(len(episode_frames)):
        t0 = time.perf_counter()

        # Get recorded action from dataset
        action_names = dataset.features[ACTION]["names"]
        recorded_action = {
            name: float(actions[idx][ACTION][i]) for i, name in enumerate(action_names)
        }

        # Get robot observation
        robot_obs = robot.get_observation()

        # Process action based on type and control mode
        has_ee_pose = all(k in recorded_action for k in ["ee_pos.x", "ee_pos.y", "ee_pos.z",
                                                           "ee_quat.x", "ee_quat.y", "ee_quat.z", "ee_quat.w"])

        if args.control_mode == "pose" and has_ee_pose:
            # Pose mode: Send EE pose directly to ROS2 (ROS2 handles IK)
            # Convert ee. prefix to ee_pos/ee_quat format expected by robot
            pose_action = {
                "ee_pos.x": recorded_action.get("ee_pos.x", 0.0),
                "ee_pos.y": recorded_action.get("ee_pos.y", 0.0),
                "ee_pos.z": recorded_action.get("ee_pos.z", 0.0),
                "ee_quat.x": recorded_action.get("ee_quat.x", 0.0),
                "ee_quat.y": recorded_action.get("ee_quat.y", 0.0),
                "ee_quat.z": recorded_action.get("ee_quat.z", 0.0),
                "ee_quat.w": recorded_action.get("ee_quat.w", 1.0),
            }
            # Add gripper if present
            if "gripper.pos" in recorded_action:
                pose_action["gripper.pos"] = recorded_action["gripper.pos"]
            action_to_send = pose_action
        elif any(k.endswith(".pos") for k in recorded_action):
            # Direct joint action
            action_to_send = recorded_action
        else:
            # EE action in joint mode - convert to joint via IK
            ee_action = {k: v for k, v in recorded_action.items() if k.startswith("ee.")}
            action_to_send = robot_ee_to_joints_processor((ee_action, robot_obs))

        # Send action to robot
        _ = robot.send_action(action_to_send)

        # Maintain timing
        sleep_time = 1.0 / dataset.fps - (time.perf_counter() - t0)
        if sleep_time > 0:
            precise_sleep(sleep_time)

    # Cleanup
    log_say("Replay complete")
    robot.disconnect()


if __name__ == "__main__":
    main()
