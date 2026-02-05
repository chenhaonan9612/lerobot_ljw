#!/usr/bin/env python

"""
Record MiracleRobot teleoperation data via ROS2 Service using a gamepad.

This script records teleoperation data to a LeRobot dataset.
Supports both pose and joint control modes.

Data flow:
1. robot.get_observation() -> ROS2 Service -> {cur_joint_states, cur_pose}
2. robot_info_processor -> handle go_home event
3. teleop_action_processor -> convert delta_action to absolute EE pose or joint positions
4. robot.send_action() -> ROS2 Service -> returns control_joint
5. Dataset records: observation (joints + EE pose) + action (EE pose + control_joint)

Usage:
    python record.py --arm right_arm --control-mode pose --repo-id user/miracle_dataset
"""

import argparse
import logging
from lerobot.cameras import Cv2Rotation
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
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
    RobotInfoProcessorStep
)
from lerobot.processor.ros2_processor import EEDeltaToAbsoluteWithArmPrefix, AddObservationEEPoseToActionWithArmPrefix, SentActionToDataset,PoseDeltaToReverseObservationLocalProcessorStep
from lerobot.robots.miracle_robot_ros2.config_miracle_robot_ros2 import MiracleRobotROS2Config
from lerobot.robots.miracle_robot_ros2.miracle_robot_ros2 import MiracleRobotROS2, get_joint_names
from lerobot.utils.control_utils import init_keyboard_listener, is_headless
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say, init_logging
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import combine_feature_dicts
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.motors.miracle import MIRACLE_SPECS, MIRACLE_ZERO_POSE, MIRACLE_ZERO_POSE_RIGHT_4Q
from lerobot.utils.visualization_utils import init_rerun

FPS = 30
RESET_TIME_SEC = 0.1


def main():
    parser = argparse.ArgumentParser(description="Record MiracleRobot teleoperation data")
    parser.add_argument("--arm", type=str, default="right_arm", help="Arm namespace")
    parser.add_argument("--control-mode", type=str, default="pose", choices=["joint", "pose"],
                        help="Control mode: joint or pose")
    parser.add_argument("--repo-id", type=str, required=True, help="Dataset repository ID")
    parser.add_argument("--data-dir", type=str, default="./data/miracle_teleop/", help="Data directory")
    parser.add_argument("--num-episodes", type=int, default=50, help="Number of episodes to record")
    parser.add_argument("--fps", type=int, default=FPS, help="Recording frames per second")
    parser.add_argument("--episode-time-s", type=float, default=3600, help="Max time per episode in seconds")
    parser.add_argument("--single-task", type=str, default=None, help="Task description for all episodes")
    parser.add_argument("--use-cameras", action="store_true", help="Enable camera recording")
    parser.add_argument("--resume", action="store_true", help="Resume recording to existing dataset")
    args = parser.parse_args()

    init_logging()

    # Create camera configuration
    camera_config = {}
    if args.use_cameras:
        camera_config = {
            "front": RealSenseCameraConfig(serial_number_or_name="235422302068", width=640, height=480, fps=args.fps),
            "wrist": RealSenseCameraConfig(serial_number_or_name="323622273001", width=640, height=480, fps=args.fps, rotation=Cv2Rotation.ROTATE_180),
            "body": RealSenseCameraConfig(serial_number_or_name="234222302181", width=640, height=480, fps=args.fps),
        }

    # Robot configuration
    robot_config = MiracleRobotROS2Config(
        arm_namespace=args.arm,
        use_both_arms=False,
        control_mode=args.control_mode,
        cameras=camera_config,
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
                AddObservationEEPoseToActionWithArmPrefix(arm_namespace=args.arm),  # Add current EE pose to action for recording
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

    # Post processor: 将 robot.send_action() 返回的 control_joint 添加到数据集
    robot_action_post_processor = RobotProcessorPipeline[
        tuple[RobotAction, RobotObservation], RobotAction
    ](
        steps=[
            SentActionToDataset(motor_names=motor_names),
        ],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )

    # Observation processor: pass-through
    robot_observation_processor = RobotProcessorPipeline[RobotObservation, RobotObservation](
        steps=[],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )

    # Build dataset features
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
        aggregate_pipeline_dataset_features(
            pipeline=robot_action_post_processor,
            initial_features=create_initial_features(action={}),
            use_videos=args.use_cameras,
        ),
    ]

    dataset = None
    listener = None

    try:
        # Create or load dataset
        dataset_path = args.data_dir + args.repo_id
        if args.resume:
            dataset = LeRobotDataset(
                repo_id=args.repo_id,
                root=dataset_path,
            )
            # Start image writer for async image saving
            if args.use_cameras:
                dataset.start_image_writer(num_processes=2, num_threads=4)
            logging.info(f"Resumed existing dataset with {dataset.num_episodes} episodes")
        else:
            dataset = LeRobotDataset.create(
                repo_id=args.repo_id,
                fps=args.fps,
                root=dataset_path,
                features=combine_feature_dicts(*feature_dicts),
                robot_type=robot.name,
                use_videos=args.use_cameras,
                image_writer_threads=4 if args.use_cameras else 0,
                video_backend="pyav"
            )

        # Connect robot and teleoperator
        robot.connect()
        gamepad.connect()

        # Initialize keyboard listener
        listener, events = init_keyboard_listener()
        init_rerun(session_name="gamepad_miracle_record")

        if not robot.is_connected or not gamepad.is_connected:
            raise ValueError("Robot or teleop is not connected!")

        log_say(f"Starting MiracleRobot recording in {args.control_mode} mode to {args.repo_id}")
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

                events["exit_early"] = False

                # Main recording loop
                record_loop(
                    robot=robot,
                    events=events,
                    fps=args.fps,
                    teleop=gamepad,
                    dataset=dataset,
                    control_time_s=args.episode_time_s,
                    single_task=args.single_task,
                    display_data=True,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_action_processor,
                    robot_observation_processor=robot_observation_processor,
                    robot_info_processor=robot_info_processor,
                    robot_action_post_processor=robot_action_post_processor,
                )

                # Reset environment if not stopping
                if not events.get("stop_recording", False) and (
                    episode_idx < args.num_episodes - 1 or events.get("rerecord_episode", False)
                ):
                    log_say("Reset the environment")
                    robot.open_gripper()
                    precise_sleep(2)
                    robot.reset()
                    precise_sleep(3)
                    gamepad.reset()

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
                        single_task=args.single_task,
                        display_data=True,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_action_processor,
                        robot_observation_processor=robot_observation_processor,
                        robot_info_processor=robot_info_processor,
                        robot_action_post_processor=robot_action_post_processor,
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

        log_say("Exiting")


if __name__ == "__main__":
    main()
