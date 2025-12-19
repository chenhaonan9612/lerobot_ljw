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

import logging
import time
from functools import cached_property
from typing import Any

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.piper import PiperMotorsBus
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from ..utils import ensure_safe_goal_position
from .config_piper_follower import PiperRobotConfig

logger = logging.getLogger(__name__)


class PiperFollower(Robot):
    """
    Agilex Piper robotic arm follower.
    
    This robot uses CAN bus communication to control a 6-DOF arm with a gripper.
    """

    config_class = PiperRobotConfig
    name = "piper_follower"

    def __init__(self, config: PiperRobotConfig):
        super().__init__(config)
        self.config = config
        
        # Create motor bus for Piper arm
        self.bus = PiperMotorsBus(
            port=self.config.port,
            motors={
                "joint_1": Motor(1, "agilex_piper", MotorNormMode.RADIANS),
                "joint_2": Motor(2, "agilex_piper", MotorNormMode.RADIANS),
                "joint_3": Motor(3, "agilex_piper", MotorNormMode.RADIANS),
                "joint_4": Motor(4, "agilex_piper", MotorNormMode.RADIANS),
                "joint_5": Motor(5, "agilex_piper", MotorNormMode.RADIANS),
                "joint_6": Motor(6, "agilex_piper", MotorNormMode.RADIANS),
                "gripper": Motor(7, "agilex_piper", MotorNormMode.RANGE_0_100),
            },
            calibration=self.calibration,
        )

        self.movement_speed = 90
        
        self.go_home_triggered = False
        
        # Create cameras
        self.cameras = make_cameras_from_configs(config.cameras)

    @property
    def _motors_ft(self) -> dict[str, type]:
        """Motor features for observation and action."""
        return {f"{motor}.pos": float for motor in self.bus.motors}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        """Camera features for observation."""
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) 
            for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        """Combined observation features from motors and cameras."""
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        """Action features (motor positions)."""
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        """Check if robot is connected."""
        return self.bus.is_connected and all(cam.is_connected for cam in self.cameras.values())

    def reset(self) -> None:
        self.bus.go_home(self.movement_speed)
        self.go_home_triggered=False
        self.movement_speed=90
    
    def open_gripper(self) -> None:
        self.bus.sync_write("Goal_Position", {"gripper": 1}, 100)

    def connect(self, calibrate: bool = True) -> None:
        """
        Connect to the Piper arm and cameras.
        
        Args:
            calibrate: If True, move to calibration position after connecting
        """
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        # Connect motor bus
        self.bus.connect()
        
        # Connect cameras
        for cam in self.cameras.values():
            cam.connect()

        # Configure motors
        self.configure()

        #set robot go zero position
                    # go zero position
        self.bus.go_home(self.movement_speed)

        logger.info(f"{self} connected.")

    @property
    def is_calibrated(self) -> bool:
        """
        Check if robot is calibrated.
        
        For Piper, calibration is handled by the SDK, so always return True.
        """
        return True

    def calibrate(self) -> None:
        """
        Calibrate the robot.
        
        For Piper, calibration is handled by the SDK through initial positioning.
        This is a no-op for compatibility with the Robot interface.
        """
        logger.info(f"{self} calibration handled by Piper SDK")

    def configure(self) -> None:
        """
        Configure the robot.
        
        For Piper, most configuration is handled by the SDK.
        This method is kept for compatibility with the Robot interface.
        """
        logger.info(f"{self} configured")

    def get_observation(self) -> dict[str, Any]:
        """
        Get current observation from robot.
        
        Returns:
            Dictionary containing motor positions and camera images
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Read arm position
        start = time.perf_counter()
        obs_dict = self.bus.read()
        obs_dict = {f"{motor}.pos": val for motor, val in obs_dict.items()}
        
        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")

        # Capture images from cameras
        # 使用统一的 get_latest_frame 接口，自动管理后台线程
        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = cam.get_latest_frame(timeout_ms=100)
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {cam_key}: {dt_ms:.1f}ms")

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """
        Send action command to robot.
        
        Args:
            action: Dictionary mapping motor names to target positions
        
        Returns:
            The action actually sent (potentially clipped for safety)
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        goal_pos = {key.removesuffix(".pos"): val for key, val in action.items() if key.endswith(".pos")}

        # Cap goal position when too far away from present position
        if self.config.max_relative_target is not None:
            present_pos = self.bus.sync_read("Present_Position")
            goal_present_pos = {key: (g_pos, present_pos[key]) for key, g_pos in goal_pos.items()}
            goal_pos = ensure_safe_goal_position(goal_present_pos, self.config.max_relative_target)

        # Send goal position to the arm
        self.bus.sync_write("Goal_Position", goal_pos, self.movement_speed)
        # self.bus.joint_write(list(goal_pos.values())[:-1],list(goal_pos.values())[-1],self.movement_speed)
        return {f"{motor}.pos": val for motor, val in goal_pos.items()}

    def disconnect(self):
        """Disconnect from robot and cleanup."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Disconnect motor bus
        self.bus.disconnect(self.config.disable_torque_on_disconnect)
        
        # Disconnect cameras
        for cam in self.cameras.values():
            cam.disconnect()

        logger.info(f"{self} disconnected.")
    
    def process_info_before_action(self, info: dict[str, Any] | None) -> None:
        """处理 pipeline 传递的 info，配置机器人参数"""
        if info is None:
            return
        
        if "movement_speed" in info:
            self.movement_speed = info["movement_speed"]
        
        #go home的逻辑交给ProcessorStep处理。
        # if "go_home_triggered" in info:
        #     if self.go_home_triggered == False:
        #         self.go_home_triggered = info["go_home_triggered"]
        #         if self.go_home_triggered:
        #             self.bus.go_home(self.movement_speed)
        #     else:
        #         self.bus.go_home(self.movement_speed)
        


