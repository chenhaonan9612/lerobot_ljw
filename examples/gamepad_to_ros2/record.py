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
Record teleoperation data using gamepad and ROS2 robot.

This script records demonstration data by:
1. Using an Xbox gamepad for teleoperation control
2. Reading robot state via ROS2 topics (joint states and EE pose)
3. Sending commands via ROS2 topics
4. Recording data in LeRobot dataset format

In pose mode, all kinematics data comes from ROS2:
- EE pose is read from /right_arm/teleoperation/cur_pose
- Joint states are read from /right_arm/teleoperation/cur_joint_states
- Pose commands are sent to /right_arm/teleoperate_pose
- ROS2 handles IK internally

Recorded data structure:
- Observation: joint positions + EE pose (from ROS2)
- Action (pose mode): EE pose command + current joint positions
- Action (joint mode): joint positions command + current EE pose

Usage:
    python record.py --arm right_arm --control_mode pose --num_episodes 10
"""

import argparse
import logging

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import combine_feature_dicts
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.processor import RobotAction, RobotObservation, RobotProcessorPipeline, make_default_robot_action_processor
from lerobot.processor.converters import (
    observation_to_transition,
    robot_action_observation_to_transition,
    robot_action_observation_info_to_transition,
    transition_to_observation,
    transition_to_robot_action,
)
from lerobot.scripts.lerobot_record import record_loop
from lerobot.teleoperators.gamepad.configuration_gamepad import GamepadTeleopConfig
from lerobot.teleoperators.gamepad.teleop_gamepad import GamepadTeleop
from lerobot.processor.piper_processor import (
    DeltaBoundsAndSafety,
    JointDeltaToAbsolute,
    JointDeltaToReverseObservationProcessorStep,
    RobotInfoProcessorStep,
    PoseDeltaToReverseObservationLocalProcessorStep,
)
from lerobot.processor.ros2_processor import (
    EEDeltaToAbsoluteFromObservation,
    EEPoseToJointsForRecording,
    AddObservationEEPoseToAction,
)
from lerobot.robots.tian_robot_ros2.config_tian_robot_ros2 import TianRobotROS2Config
from lerobot.robots.tian_robot_ros2.tian_robot_ros2 import TianRobotROS2
from lerobot.utils.control_utils import init_keyboard_listener, is_headless
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say, init_logging
from lerobot.utils.visualization_utils import init_rerun
from lerobot.motors.piper import PIPER_SPECS, MOTOR_NAMES_WITH_GRIPPER, MOTOR_NAMES
from lerobot.model.piper_kinematics import PiperKinematics

# Default configuration
NUM_EPISODES = 40
FPS = 30
EPISODE_TIME_SEC = 3600
RESET_TIME_SEC = 0.1
TASK_DESCRIPTION = "pick a bottle of orange juice"
HF_REPO_ID = "your-username/tian_robot_ros2_teleop"
DATA_DIR = "./data/ros2_teleop/"
CONTROL_MODE = "pose"  # "joint" or "pose"


def main():
    parser = argparse.ArgumentParser(description="Record teleoperation data via ROS2")
    parser.add_argument("--arm", type=str, default="right_arm", choices=["right_arm", "left_arm"],
                        help="Which arm to control")
    parser.add_argument("--control_mode", type=str, default="pose", choices=["joint", "pose"],
                        help="Control mode: joint or pose")
    parser.add_argument("--num_episodes", type=int, default=NUM_EPISODES,
                        help="Number of episodes to record")
    parser.add_argument("--episode_time", type=int, default=EPISODE_TIME_SEC,
                        help="Maximum episode duration in seconds")
    parser.add_argument("--fps", type=int, default=FPS,
                        help="Recording frames per second")
    parser.add_argument("--repo_id", type=str, default=HF_REPO_ID,
                        help="Hugging Face repository ID")
    parser.add_argument("--data_dir", type=str, default=DATA_DIR,
                        help="Data directory")
    parser.add_argument("--task", type=str, default=TASK_DESCRIPTION,
                        help="Task description")
    parser.add_argument("--use_cameras", action="store_true",
                        help="Enable camera recording")
    args = parser.parse_args()

    init_logging()

    # Create camera configuration
    camera_config = {}
    if args.use_cameras:
        camera_config = {
            "front": OpenCVCameraConfig(index_or_path="/dev/video8", width=640, height=480, fps=args.fps),
            "wrist": RealSenseCameraConfig(serial_number_or_name="418222063022", width=640, height=480, fps=args.fps),
        }

    # Create robot configuration
    robot_config = TianRobotROS2Config(
        arm_namespace=args.arm,
        use_both_arms=False,
        control_mode=args.control_mode,
        cameras=camera_config,
        max_relative_target=100.0,
    )

    # Create teleoperator configuration
    teleop_config = GamepadTeleopConfig(
        use_gripper=True,
        control_mode=args.control_mode,
        gamepad_type="piper",
    )

    # Initialize robot and teleoperator
    robot = TianRobotROS2(robot_config)
    gamepad = GamepadTeleop(teleop_config)

    # Create kinematics solver for pose mode (needed for recording joint positions in action)
    kinematics_solver = None
    if args.control_mode == "pose":
        kinematics_solver = PiperKinematics(
            urdf_path="./asset/urdf/piper/piper.urdf",
            target_link_name="link6",
        )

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
                    motor_names=MOTOR_NAMES_WITH_GRIPPER,
                    max_delta=0.05,
                    joint_limits=dict(PIPER_SPECS["joint_limits"], **PIPER_SPECS["gripper_limits"]),
                ),
                AddObservationEEPoseToAction(),  # Add current EE pose to action for recording
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )

        robot_action_processor = make_default_robot_action_processor()

        robot_info_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation, dict], RobotAction
        ](
            steps=[
                RobotInfoProcessorStep(robot),
                JointDeltaToReverseObservationProcessorStep(
                    motor_names=MOTOR_NAMES_WITH_GRIPPER,
                    joint_limits=dict(PIPER_SPECS["joint_limits"], **PIPER_SPECS["gripper_limits"]),
                ),
            ],
            to_transition=robot_action_observation_info_to_transition,
            to_output=transition_to_robot_action,
        )
    else:
        # Pose mode: delta -> EE pose -> IK to get joint positions for recording
        # ROS2 handles IK internally for actual robot control
        teleop_action_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation], RobotAction
        ](
            steps=[
                DeltaBoundsAndSafety(
                    max_translation_delta=0.01,
                    max_rotation_delta=4,
                    max_gripper_delta=0.25,
                ),
                EEDeltaToAbsoluteFromObservation(
                    use_latched_reference=False,
                ),
                # EEPoseToJointsForRecording(
                #     kinematics=kinematics_solver,
                #     motor_names=MOTOR_NAMES,
                # ),
                # Note: The EE pose command is sent to ROS2 which handles IK internally
                # The IK computed here is ONLY for recording the corresponding joint positions in the action
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )

        robot_action_processor = make_default_robot_action_processor()

        robot_info_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation, dict], RobotAction
        ](
            steps=[
                RobotInfoProcessorStep(robot),
                PoseDeltaToReverseObservationLocalProcessorStep(teleop=gamepad),
            ],
            to_transition=robot_action_observation_info_to_transition,
            to_output=transition_to_robot_action,
        )

    # Observation processor:
    # - In joint mode: pass through (EE pose not needed, but added via AddObservationEEPoseToAction in action)
    # - In pose mode: pass through (EE pose comes directly from ROS2 topics)
    robot_observation_processor = RobotProcessorPipeline[RobotObservation, RobotObservation](
        steps=[],  # No processing needed, EE pose is already in observation from ROS2
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )

    # Create dataset features
    feature_dicts = [
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=gamepad.action_features),
            use_videos=args.use_cameras,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_observation_processor,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=args.use_cameras,
        ),
    ]

    dataset = None
    listener = None

    try:
        # Create dataset
        dataset = LeRobotDataset.create(
            repo_id=args.repo_id,
            fps=args.fps,
            root=args.data_dir + args.repo_id,
            features=combine_feature_dicts(*feature_dicts),
            robot_type=robot.name,
            use_videos=args.use_cameras,
            image_writer_threads=4 if args.use_cameras else 0,
        )

        # Connect robot and teleoperator
        robot.connect()
        gamepad.connect()

        # Initialize keyboard listener and visualization
        listener, events = init_keyboard_listener()
        # init_rerun(session_name="gamepad_ros2_record")

        if not robot.is_connected or not gamepad.is_connected:
            raise ValueError("Robot or teleop is not connected!")

        logging.info(f"Starting record loop in {args.control_mode} mode. Use gamepad to teleoperate...")
        episode_idx = 0

        with VideoEncodingManager(dataset):
            while episode_idx < args.num_episodes and not events.get("stop_recording", False):
                logging.info(f"\n=== Episode {episode_idx + 1}/{args.num_episodes} ===")
                logging.info("Press SPACE to start recording...")

                # Wait for space key
                events["start_recording"] = False
                while not events["start_recording"] and not events.get("stop_recording", False):
                    precise_sleep(0.1)

                if events.get("stop_recording", False):
                    break

                log_say(f"Recording episode {episode_idx + 1} of {args.num_episodes}")

                # Reset processors
                teleop_action_processor.reset()
                robot_action_processor.reset()
                robot_observation_processor.reset()
                robot_info_processor.reset()

                # Main recording loop
                record_loop(
                    robot=robot,
                    events=events,
                    fps=args.fps,
                    teleop=gamepad,
                    dataset=dataset,
                    control_time_s=args.episode_time,
                    single_task=args.task,
                    display_data=True,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    robot_info_processor=robot_info_processor,
                )

                # Reset environment if not stopping
                if not events["stop_recording"] and (episode_idx < args.num_episodes - 1 or events.get("rerecord_episode", False)):
                    log_say("Reset the environment")
                    robot.open_gripper()
                    log_say("Gripper opened")
                    precise_sleep(2)
                    robot.reset()
                    log_say("Robot reset")
                    precise_sleep(3)
                    gamepad.reset()
                    log_say("Gamepad reset")

                    # Reset processors
                    teleop_action_processor.reset()
                    robot_action_processor.reset()
                    robot_observation_processor.reset()
                    robot_info_processor.reset()

                    # Reset recording loop without teleop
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
                        robot_info_processor=robot_info_processor,
                    )

                if events.get("rerecord_episode", False):
                    log_say("Re-recording episode")
                    events["rerecord_episode"] = False
                    events["exit_early"] = False
                    dataset.clear_episode_buffer()
                    continue

                # Save episode
                dataset.save_episode()
                episode_idx += 1

    finally:
        log_say("Stop recording", blocking=True)

        # Cleanup
        if dataset:
            dataset.finalize()
        if robot.is_connected:
            robot.disconnect()
        if gamepad.is_connected:
            gamepad.disconnect()
        if not is_headless() and listener:
            listener.stop()

        # Optionally push to hub
        # dataset.push_to_hub()

        log_say("Exiting")

    return dataset


if __name__ == "__main__":
    main()
