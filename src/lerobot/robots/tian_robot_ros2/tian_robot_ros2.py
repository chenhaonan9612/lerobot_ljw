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
TianRobot controlled via ROS2 subprocess.

Uses subprocess to communicate with ROS2 (Python 3.12) from LeRobot (Python 3.10).
"""

import logging
import time
from functools import cached_property
from typing import Any

import numpy as np

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from .config_tian_robot_ros2 import TianRobotROS2Config
from .ros2_subprocess_manager import ROS2SubprocessManager

logger = logging.getLogger(__name__)


def get_joint_names(arm_namespace: str) -> list[str]:
    """Generate joint names based on arm namespace."""
    return [f"{arm_namespace}_joint{i}" for i in range(1, 8)]


class TianRobotROS2(Robot):
    """
    TianRobot controlled via ROS2 subprocess.

    Uses subprocess mode to communicate with ROS2 (Python 3.12) from
    LeRobot (Python 3.10) via stdin/stdout JSON protocol.
    """

    config_class = TianRobotROS2Config
    name = "tian_robot_ros2"

    def __init__(self, config: TianRobotROS2Config):
        super().__init__(config)
        self.config = config

        # ROS2 subprocess managers (one per arm)
        self.ros2_managers: dict[str, ROS2SubprocessManager] = {}

        # Determine which arms to control
        if self.config.use_both_arms:
            self.arms = ["right_arm", "left_arm"]
        else:
            self.arms = [self.config.arm_namespace]

        # Control mode
        self.control_mode = config.control_mode

        # Generate joint names based on arm namespace
        self.joint_names = get_joint_names(self.arms[0]) if len(self.arms) == 1 else None

        # Create cameras if configured
        self.cameras = make_cameras_from_configs(config.cameras)

    @property
    def _motors_ft(self) -> dict[str, type]:
        """Motor features for observation and action."""
        if len(self.arms) == 1:
            return {f"{name}.pos": float for name in get_joint_names(self.arms[0])}
        else:
            result = {}
            for arm in self.arms:
                for name in get_joint_names(arm):
                    result[f"{name}.pos"] = float
            return result

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        """Camera features for observation."""
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        """Combined observation features."""
        if self.control_mode == "pose":
            ee_ft = {
                "ee_pos.x": float, "ee_pos.y": float, "ee_pos.z": float,
                "ee_quat.x": float, "ee_quat.y": float, "ee_quat.z": float, "ee_quat.w": float,
            }
            return {**self._motors_ft, **ee_ft, **self._cameras_ft}
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        """Action features (motor positions)."""
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        """Check if robot is connected."""
        return all(mgr.is_alive() for mgr in self.ros2_managers.values()) if self.ros2_managers else False

    def connect(self, calibrate: bool = True) -> None:
        """Connect to TianRobot via ROS2 subprocess."""
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        # Start ROS2 subprocess for each arm
        for arm in self.arms:
            self.ros2_managers[arm] = ROS2SubprocessManager(
                arm_namespace=arm,
                ros2_setup_path=self.config.ros2_setup_path,
                python_cmd=self.config.ros2_python_cmd,
            )
            self.ros2_managers[arm].start()

        # Connect cameras
        for cam in self.cameras.values():
            cam.connect()

        logger.info(f"{self} connected via ROS2 subprocess.")

    def disconnect(self) -> None:
        """Disconnect from robot."""
        # Stop cameras
        for cam in self.cameras.values():
            try:
                cam.disconnect()
            except Exception:
                pass

        # Stop ROS2 subprocesses
        for mgr in self.ros2_managers.values():
            mgr.stop()
        self.ros2_managers.clear()

        logger.info(f"{self} disconnected.")

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        logger.info(f"{self} calibration handled by ROS2 bridge")

    def configure(self) -> None:
        logger.info(f"{self} configured")

    def reset(self) -> None:
        pass

    def get_observation(self) -> dict[str, Any]:
        """Get current observation from robot via ROS2."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        obs_dict = {}

        if len(self.arms) == 1:
            arm = self.arms[0]
            state = self.ros2_managers[arm].get_state()
            positions = state["cur_joint_positions"]
            joint_names = get_joint_names(arm)

            for i, name in enumerate(joint_names):
                obs_dict[f"{name}.pos"] = float(positions[i])

            if self.control_mode == "pose":
                ee = state["cur_ee_pose"]
                obs_dict["ee_pos.x"] = float(ee[0])
                obs_dict["ee_pos.y"] = float(ee[1])
                obs_dict["ee_pos.z"] = float(ee[2])
                obs_dict["ee_quat.x"] = float(ee[3])
                obs_dict["ee_quat.y"] = float(ee[4])
                obs_dict["ee_quat.z"] = float(ee[5])
                obs_dict["ee_quat.w"] = float(ee[6])
        else:
            # Dual arm
            for arm in self.arms:
                state = self.ros2_managers[arm].get_state()
                positions = state["cur_joint_positions"]
                joint_names = get_joint_names(arm)

                for i, name in enumerate(joint_names):
                    obs_dict[f"{name}.pos"] = float(positions[i])

                if self.control_mode == "pose":
                    ee = state["cur_ee_pose"]
                    obs_dict[f"{arm}_ee_pos.x"] = float(ee[0])
                    obs_dict[f"{arm}_ee_pos.y"] = float(ee[1])
                    obs_dict[f"{arm}_ee_pos.z"] = float(ee[2])
                    obs_dict[f"{arm}_ee_quat.x"] = float(ee[3])
                    obs_dict[f"{arm}_ee_quat.y"] = float(ee[4])
                    obs_dict[f"{arm}_ee_quat.z"] = float(ee[5])
                    obs_dict[f"{arm}_ee_quat.w"] = float(ee[6])

        # Capture camera images
        for cam_key, cam in self.cameras.items():
            obs_dict[cam_key] = cam.get_latest_frame(timeout_ms=100)

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """Send action command to robot via ROS2."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        if self.control_mode == "pose":
            has_ee = all(k in action for k in [
                "ee_pos.x", "ee_pos.y", "ee_pos.z",
                "ee_quat.x", "ee_quat.y", "ee_quat.z", "ee_quat.w"
            ])

            if has_ee and len(self.arms) == 1:
                ee_pose = np.array([
                    action["ee_pos.x"], action["ee_pos.y"], action["ee_pos.z"],
                    action["ee_quat.x"], action["ee_quat.y"], action["ee_quat.z"], action["ee_quat.w"],
                ], dtype=np.float32)

                self.ros2_managers[self.arms[0]].send_pose_command(ee_pose)

                return {
                    "ee_pos.x": float(ee_pose[0]), "ee_pos.y": float(ee_pose[1]), "ee_pos.z": float(ee_pose[2]),
                    "ee_quat.x": float(ee_pose[3]), "ee_quat.y": float(ee_pose[4]),
                    "ee_quat.z": float(ee_pose[5]), "ee_quat.w": float(ee_pose[6]),
                }

        # Joint mode
        result = {}
        if len(self.arms) == 1:
            arm = self.arms[0]
            joint_names = get_joint_names(arm)
            positions = np.zeros(7, dtype=np.float32)

            for i, name in enumerate(joint_names):
                if f"{name}.pos" in action:
                    positions[i] = action[f"{name}.pos"]

            self.ros2_managers[arm].send_joint_command(positions)
            result = {f"{name}.pos": float(positions[i]) for i, name in enumerate(joint_names)}
        else:
            for arm in self.arms:
                joint_names = get_joint_names(arm)
                positions = np.zeros(7, dtype=np.float32)

                for i, name in enumerate(joint_names):
                    if f"{name}.pos" in action:
                        positions[i] = action[f"{name}.pos"]

                self.ros2_managers[arm].send_joint_command(positions)

                for i, name in enumerate(joint_names):
                    result[f"{name}.pos"] = float(positions[i])

        return result

    def open_gripper(self) -> None:
        """Open the gripper (joint7 = 1.0)."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        for arm in self.arms:
            state = self.ros2_managers[arm].get_state()
            positions = state["cur_joint_positions"].copy()
            positions[6] = 1.0  # Open gripper
            self.ros2_managers[arm].send_joint_command(positions)

        time.sleep(0.5)
