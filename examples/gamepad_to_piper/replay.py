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

import time

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.processor import RobotAction, RobotObservation, RobotProcessorPipeline
from lerobot.processor.converters import (
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot.robots.piper_follower.config_piper_follower import PiperRobotConfig
from lerobot.robots.piper_follower.piper_follower import PiperFollower
from lerobot.model.piper_kinematics import PiperKinematics
from lerobot.processor.piper_processor import InverseKinematicsEEToJoints
from lerobot.utils.constants import ACTION
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import log_say

HF_REPO_ID = "tianqirobotics/Pick_Orange_Juice_Dataset_EEF"
DATA_DIR = "/home/ljw/projects/lerobotpiper/asset/data/"

def main(EPISODE_IDX,USE_EEF):
    # Initialize the robot config
    robot_config = PiperRobotConfig(port="can0")

    # Initialize the robot
    robot = PiperFollower(robot_config)

    kinematics_solver = PiperKinematics(
        urdf_path="./asset/urdf/piper/piper.urdf",
        target_link_name="link6",
    )

    # Build pipeline to convert EE action to joints action
    robot_ee_to_joints_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        steps=[
            InverseKinematicsEEToJoints(
                kinematics=kinematics_solver,
                motor_names=["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"],
            ),
        ],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )

    # Fetch the dataset to replay
    dataset = LeRobotDataset(HF_REPO_ID, root=DATA_DIR+HF_REPO_ID, episodes=[EPISODE_IDX])
    # Filter dataset to only include frames from the specified episode since episodes are chunked in dataset V3.0
    episode_frames = dataset.hf_dataset.filter(lambda x: x["episode_index"] == EPISODE_IDX)
    actions = episode_frames.select_columns(ACTION)

    # Connect to the robot
    robot.connect()

    if not robot.is_connected:
        raise ValueError("Robot is not connected!")

    print("Starting replay loop...")
    log_say(f"Replaying episode {EPISODE_IDX}")
    robot_ee_to_joints_processor.reset()
    for idx in range(len(episode_frames)):
        t0 = time.perf_counter()

        # Get recorded action from dataset
        recorded_action = {
            name: float(actions[idx][ACTION][i]) for i, name in enumerate(dataset.features[ACTION]["names"])
        }

        # Get robot observation
        robot_obs = robot.get_observation()

        if any(k.endswith(".pos") for k in recorded_action) and not USE_EEF:
            joint_action = recorded_action
        else:
            ee_action = {k: v for k, v in recorded_action.items() if k.startswith("ee.")}
            joint_action = robot_ee_to_joints_processor((ee_action, robot_obs))

        # Send action to robot
        _ = robot.send_action(joint_action)

        precise_sleep(1.0 / dataset.fps - (time.perf_counter() - t0))

    # Clean up
    robot.disconnect()


if __name__ == "__main__":
    EPISODE_IDX=1
    USE_EEF = [True, False]
    for use_eef in USE_EEF:
        main(EPISODE_IDX,use_eef)
