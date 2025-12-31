# !/usr/bin/env python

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

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import combine_feature_dicts
from lerobot.processor import RobotAction, RobotObservation, RobotProcessorPipeline, make_default_robot_action_processor
from lerobot.processor.converters import (
    observation_to_transition,
    robot_action_observation_to_transition,
    robot_action_observation_info_to_transition,
    transition_to_observation,
    transition_to_robot_action,
)
from lerobot.datasets.video_utils import VideoEncodingManager
from lerobot.robots.piper_follower.config_piper_follower import PiperRobotConfig
from lerobot.robots.piper_follower.piper_follower import PiperFollower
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
    JointDeltaToReverseObservationProcessorStep,
    RobotInfoProcessorStep,
    PoseDeltaToReverseObservationProcessorStep,
    PoseDeltaToReverseObservationLocalProcessorStep
)
from lerobot.utils.control_utils import (
        init_keyboard_listener,
        is_headless,
)
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say, init_logging
from lerobot.utils.visualization_utils import init_rerun
from lerobot.motors.piper import MOTOR_NAMES, PIPER_SPECS, MOTOR_NAMES_WITH_GRIPPER

NUM_EPISODES = 40
FPS = 30
EPISODE_TIME_SEC = 3600
RESET_TIME_SEC = 0.1
TASK_DESCRIPTION = "pick a bottle of orange juice"
HF_REPO_ID = "tianqirobotics/Pick_Water"
DATA_DIR = "/home/ljw/projects/lerobotpiper/asset/data/"
# 控制模式: "joint" 或 "pose"
CONTROL_MODE = "pose"  # 可以改为 "pose" 以使用位姿控制


def main():
    init_logging()
    # Create the robot and teleoperator configurations
    camera_config = {
        "front": OpenCVCameraConfig(index_or_path="/dev/video8", width=640, height=480, fps=FPS),
        "wrist": RealSenseCameraConfig(serial_number_or_name="418222063022", width=640, height=480, fps=FPS)}
    robot_config = PiperRobotConfig(
        port="can0",
        cameras=camera_config,
        max_relative_target=100.0,  # 限制最大相对运动，暂时设置为100，不限制，DeltaBoundsAndSafety做了限制
    )
    teleop_config = GamepadTeleopConfig(
        use_gripper=True,
        control_mode=CONTROL_MODE,
        gamepad_type="piper",
    )

    # Initialize the robot and teleoperator
    robot = PiperFollower(robot_config)
    gamepad = GamepadTeleop(teleop_config)

    # 运动学求解器
    kinematics_solver = PiperKinematics(
        urdf_path="./asset/urdf/piper/piper.urdf",
        target_link_name="link6",  # Piper 末端执行器连杆名称
    )

    # Build pipeline to convert Teleop action to robot action
    # 根据控制模式选择不同的处理器
    if CONTROL_MODE == "joint":
        # 关节模式：增量 -> 绝对关节角度
        gamepad_to_robot_joints_processor = RobotProcessorPipeline[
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
                    joint_limits=dict(PIPER_SPECS["joint_limits"],**PIPER_SPECS["gripper_limits"])
                ),
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )
        
        # 关节模式下不需要额外的 EE to joints 转换
        robot_ee_to_joints_processor =  make_default_robot_action_processor()

        #构建info处理的pipeline
        robot_info_processor_joint = RobotProcessorPipeline[tuple[RobotAction, RobotObservation, dict], RobotAction](
                steps=[
                    RobotInfoProcessorStep(robot),
                    JointDeltaToReverseObservationProcessorStep(
                        motor_names=MOTOR_NAMES_WITH_GRIPPER,
                        joint_limits=dict(PIPER_SPECS["joint_limits"],**PIPER_SPECS["gripper_limits"])),
                ],
            to_transition=robot_action_observation_info_to_transition,
            to_output=transition_to_robot_action,
            )
        
    else:  # pose 模式
        # Build pipeline to convert gamepad action to EE action
        gamepad_to_robot_ee_pose_processor = RobotProcessorPipeline[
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
                InverseKinematicsEEToJoints( 
                    kinematics=kinematics_solver,
                    motor_names=MOTOR_NAMES,
                    joint_limits=PIPER_SPECS["joint_limits"]
                ),
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )
        
        # Build pipeline to convert EE action to joints action
        # robot_ee_to_joints_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        #     steps=[
        #         InverseKinematicsEEToJoints(
        #             kinematics=kinematics_solver,
        #             motor_names=MOTOR_NAMES,
        #             joint_limits=PIPER_SPECS["joint_limits"]
        #         ),
        #     ],
        #     to_transition=robot_action_observation_to_transition,
        #     to_output=transition_to_robot_action,
        # )
        robot_ee_to_joints_processor = make_default_robot_action_processor()
        #构建info处理的pipeline
        robot_info_processor_pose = RobotProcessorPipeline[tuple[RobotAction, RobotObservation, dict], RobotAction](
                steps=[
                    RobotInfoProcessorStep(robot),
                    PoseDeltaToReverseObservationLocalProcessorStep(teleop=gamepad)
                ],
            to_transition=robot_action_observation_info_to_transition,
            to_output=transition_to_robot_action,
            )

    # Build pipeline to convert joint observation to EE observation
    robot_joints_to_ee_pose = RobotProcessorPipeline[RobotObservation, RobotObservation](
        steps=[
            ForwardKinematicsJointsToEE(
                kinematics=kinematics_solver,
                motor_names=MOTOR_NAMES,
            )
        ],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )

    # Create the dataset
    # 构建特征字典
    if CONTROL_MODE == "joint":
        teleop_action_processor = gamepad_to_robot_joints_processor
        robot_info_processor = robot_info_processor_joint
    else:
        teleop_action_processor = gamepad_to_robot_ee_pose_processor
        robot_info_processor = robot_info_processor_pose
    
    feature_dicts = [
        aggregate_pipeline_dataset_features(
            pipeline=teleop_action_processor,
            initial_features=create_initial_features(action=gamepad.action_features),
            use_videos=True,
        ),
        aggregate_pipeline_dataset_features(
            pipeline=robot_joints_to_ee_pose,
            initial_features=create_initial_features(observation=robot.observation_features),
            use_videos=True,
        )
    ]
    dataset = None
    listener = None

    try:
        dataset = LeRobotDataset(
                repo_id=HF_REPO_ID,
                root=DATA_DIR+HF_REPO_ID,
                batch_encoding_size=1,
            )
        
        # dataset = LeRobotDataset.create(
        #     repo_id=HF_REPO_ID,
        #     fps=FPS,
        #     root=DATA_DIR+HF_REPO_ID,
        #     features=combine_feature_dicts(*feature_dicts),
        #     robot_type=robot.name,
        #     use_videos=True,
        #     image_writer_threads=4,
        # )

        # Connect the robot and teleoperator
        robot.connect()
        gamepad.connect()

        # Initialize the keyboard listener and rerun visualization 
        listener, events = init_keyboard_listener()
        # init_rerun(session_name="gamepad_piper_record")

        if not robot.is_connected or not gamepad.is_connected:
            raise ValueError("Robot or teleop is not connected!")

        print(f"Starting record loop in {CONTROL_MODE} mode. Use gamepad to teleoperate the robot...")
        episode_idx = 0 
        with VideoEncodingManager(dataset):
            while episode_idx < NUM_EPISODES and not events.get("stop_recording", False):
                print(f"\n=== Episode {episode_idx + 1}/{NUM_EPISODES} ===")
                print("Press SPACE to start recording...")
                
                # 等待空格键按下
                events["start_recording"] = False
                while not events["start_recording"] and not events.get("stop_recording", False):
                    precise_sleep(0.1)
                
                if events.get("stop_recording", False):
                    break
                    
                log_say(f"Recording episode {episode_idx + 1} of {NUM_EPISODES}")

                teleop_action_processor.reset()
                robot_ee_to_joints_processor.reset()
                robot_joints_to_ee_pose.reset()
                robot_info_processor.reset()

                # Main record loop
                record_loop(
                    robot=robot,
                    events=events,
                    fps=FPS,
                    teleop=gamepad,
                    dataset=dataset,
                    control_time_s=EPISODE_TIME_SEC,
                    single_task=TASK_DESCRIPTION,
                    display_data=True,
                    teleop_action_processor=teleop_action_processor,
                    robot_action_processor=robot_ee_to_joints_processor,
                    robot_observation_processor=robot_joints_to_ee_pose,
                    robot_info_processor=robot_info_processor
                )

                # Reset the environment if not stopping or re-recording
                if not events["stop_recording"] and (episode_idx < NUM_EPISODES - 1 or events["rerecord_episode"]):
                    log_say("Reset the environment")
                    #每个新的episode重置robot的状态
                    robot.open_gripper()
                    log_say("夹爪打开")
                    precise_sleep(2)
                    log_say("precise_sleep 2s")
                    robot.reset()
                    log_say("机器人重置")
                    precise_sleep(3)
                    gamepad.reset()
                    log_say("游戏手柄重置")

                    teleop_action_processor.reset()
                    robot_ee_to_joints_processor.reset()
                    robot_joints_to_ee_pose.reset()
                    robot_info_processor.reset()

                    #因为已经重置了机器人和手柄，所以这里不需要再使用手柄操作重置过程
                    record_loop(
                        robot=robot,
                        events=events,
                        fps=FPS,
                        teleop=None,
                        control_time_s=RESET_TIME_SEC,
                        single_task=TASK_DESCRIPTION,
                        display_data=True,
                        teleop_action_processor=teleop_action_processor,
                        robot_action_processor=robot_ee_to_joints_processor,
                        robot_observation_processor=robot_joints_to_ee_pose,
                        robot_info_processor=robot_info_processor
                    )

                if events["rerecord_episode"]:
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
        # Clean up
        if dataset:
            # dataset.clear_episode_buffer()
            dataset.finalize()
        if robot.is_connected:
            robot.disconnect()
        if gamepad and gamepad.is_connected:
            gamepad.disconnect()
        if not is_headless() and listener:
            listener.stop()
        # if push_to_hub:
        #     dataset.push_to_hub(tags=cfg.dataset.tags, private=cfg.dataset.private)
        log_say("Exiting")
    return dataset



if __name__ == "__main__":
    main()
