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
Teleoperate TianRobot via ROS2 using a gamepad.

This script provides real-time teleoperation control without recording.

Usage:
    python teleoperate.py --arm right_arm --control_mode pose
"""

import argparse
import logging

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
from lerobot.model.piper_kinematics import PiperKinematics
from lerobot.processor.piper_processor import (
    DeltaBoundsAndSafety,
    EEDeltaToAbsolute,
    ForwardKinematicsJointsToEE,
    InverseKinematicsEEToJoints,
    JointDeltaToAbsolute,
    RobotInfoProcessorStep,
    PoseDeltaToReverseObservationLocalProcessorStep,
)
from lerobot.robots.tian_robot_ros2.config_tian_robot_ros2 import TianRobotROS2Config
from lerobot.robots.tian_robot_ros2.tian_robot_ros2 import TianRobotROS2
from lerobot.utils.control_utils import init_keyboard_listener
from lerobot.utils.utils import log_say, init_logging
from lerobot.utils.visualization_utils import init_rerun
from lerobot.motors.piper import MOTOR_NAMES, PIPER_SPECS, MOTOR_NAMES_WITH_GRIPPER

# Default configuration
FPS = 30
CONTROL_MODE = "pose"  # "joint" or "pose"


def main():
    parser = argparse.ArgumentParser(description="Teleoperate TianRobot via ROS2")
    parser.add_argument("--arm", type=str, default="right_arm", choices=["right_arm", "left_arm"],
                        help="Which arm to control")
    parser.add_argument("--control_mode", type=str, default="pose", choices=["joint", "pose"],
                        help="Control mode: joint or pose")
    args = parser.parse_args()

    init_logging()

    # Create robot configuration
    robot_config = TianRobotROS2Config(
        arm_namespace=args.arm,
        use_both_arms=False,
        control_mode=args.control_mode,
        cameras={},  # No cameras needed for teleoperation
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

    # Create kinematics solver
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
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )

        robot_info_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation, dict], RobotAction
        ](
            steps=[
                RobotInfoProcessorStep(robot),
            ],
            to_transition=robot_action_observation_info_to_transition,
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

    # Connect robot and teleoperator
    robot.connect()
    gamepad.connect()

    # Initialize keyboard listener and visualization
    listener, events = init_keyboard_listener()
    # init_rerun(session_name="gamepad_ros2_teleop")

    if not robot.is_connected or not gamepad.is_connected:
        raise ValueError("Robot or teleop is not connected!")

    log_say(f"Starting teleop loop in {args.control_mode} mode")
    events["exit_early"] = False

    # Main teleoperation loop (24 hours for continuous operation)
    record_loop(
        robot=robot,
        events=events,
        fps=FPS,
        teleop=gamepad,
        dataset=None,  # No recording
        control_time_s=3600 * 24,
        single_task=None,
        display_data=True,
        teleop_action_processor=teleop_action_processor,
        robot_action_processor=robot_action_processor,
        robot_observation_processor=robot_observation_processor,
        robot_info_processor=robot_info_processor,
    )

    # Cleanup
    robot.disconnect()
    gamepad.disconnect()
    listener.stop()


if __name__ == "__main__":
    main()
