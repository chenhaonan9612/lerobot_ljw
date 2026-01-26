#!/usr/bin/env python

"""
Teleoperate MiracleRobot via ROS2 Service using a gamepad.

This script provides real-time teleoperation control without recording.
Supports both pose and joint control modes.

Data flow:
1. robot.get_observation() -> ROS2 Service -> {cur_joint_states, cur_pose}
2. robot_info_processor -> handle go_home event
3. teleop_action_processor -> convert delta_action to absolute EE pose or joint positions
4. robot.send_action() -> ROS2 Service -> returns control_joint

Usage:
    python teleoperate.py --arm right_arm --control-mode pose
"""

import argparse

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
)
from lerobot.processor.ros2_processor import EEDeltaToAbsoluteWithArmPrefix, PoseDeltaToReverseObservationLocalProcessorStep
from lerobot.motors.miracle import MIRACLE_ZERO_POSE_RIGHT_4Q, MIRACLE_SPECS
from lerobot.robots.miracle_robot_ros2.config_miracle_robot_ros2 import MiracleRobotROS2Config
from lerobot.robots.miracle_robot_ros2.miracle_robot_ros2 import MiracleRobotROS2, get_joint_names
from lerobot.utils.control_utils import init_keyboard_listener
from lerobot.utils.utils import log_say, init_logging

FPS = 30


def main():
    parser = argparse.ArgumentParser(description="Teleoperate MiracleRobot via ROS2 Service")
    parser.add_argument("--arm", type=str, default="right_arm", help="Arm namespace")
    parser.add_argument("--control-mode", type=str, default="pose", choices=["joint", "pose"],
                        help="Control mode: joint or pose")
    args = parser.parse_args()

    init_logging()

    # Robot configuration
    robot_config = MiracleRobotROS2Config(
        arm_namespace=args.arm,
        use_both_arms=False,
        control_mode=args.control_mode,
        cameras={},
    )

    # Teleoperator configuration
    teleop_config = GamepadTeleopConfig(
        use_gripper=True,
        control_mode=args.control_mode,
        gamepad_type="miracle",
    )

    robot = MiracleRobotROS2(robot_config)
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

        robot_info_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation, dict], RobotAction
        ](
            steps=[
                RobotInfoProcessorStep(robot),
                JointDeltaToReverseObservationProcessorStep(
                    motor_names=motor_names_with_gripper,
                    joint_limits=joint_limits,
                ),
            ],
            to_transition=robot_action_observation_info_to_transition,
            to_output=transition_to_robot_action,
        )
    else:
        # Pose mode: delta -> absolute EE pose
        teleop_action_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation], RobotAction
        ](
            steps=[
                DeltaBoundsAndSafety(
                    max_translation_delta=0.005,
                    max_rotation_delta=0.8,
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

        robot_info_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation, dict], RobotAction
        ](
            steps=[
                RobotInfoProcessorStep(robot),
                PoseDeltaToReverseObservationLocalProcessorStep(
                    teleop=gamepad,
                    zero_pose=MIRACLE_ZERO_POSE_RIGHT_4Q.copy(),
                ),
            ],
            to_transition=robot_action_observation_info_to_transition,
            to_output=transition_to_robot_action,
        )

    robot_action_processor = make_default_robot_action_processor()

    # Observation processor: pass-through
    robot_observation_processor = RobotProcessorPipeline[RobotObservation, RobotObservation](
        steps=[],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )

    # Connect
    robot.connect()
    gamepad.connect()

    listener, events = init_keyboard_listener()

    if not robot.is_connected or not gamepad.is_connected:
        raise ValueError("Robot or teleop is not connected!")

    log_say(f"Starting MiracleRobot teleop in {args.control_mode} mode")
    events["exit_early"] = False

    # Main teleoperation loop
    record_loop(
        robot=robot,
        events=events,
        fps=FPS,
        teleop=gamepad,
        dataset=None,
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
