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
Motor bus implementation for Miracle robotic arm via ROS2 Service.

This class provides a wrapper around ROS2 Service communication for controlling
the Miracle robotic arm through a subprocess bridge.
"""

import logging
from typing import Any

import numpy as np

from lerobot.motors import Motor
from lerobot.motors.motors_bus import MotorsBusBase as MotorsBus

# from .ros2_topic_manager import ROS2TopicManager
from .ros2_direct_manager import ROS2DirectManager
from .tables import MIRACLE_SPECS, ROS2_SERVICE_TIMEOUT

logger = logging.getLogger(__name__)


class MiracleMotorsBus(MotorsBus):
    """
    Motor bus implementation for Miracle robotic arm via ROS2 Service.

    Uses subprocess bridge mode to communicate with ROS2 environment,
    solving Python version compatibility issues.
    """

    # Class attributes required by MotorsBus
    apply_drive_mode = False
    available_baudrates = []
    default_baudrate = 0
    default_timeout = 1000
    model_baudrate_table = {}
    model_ctrl_table = {"miracle": {"Present_Position": (0, 4), "Goal_Position": (0, 4)}}
    model_encoding_table = {}
    model_number_table = {"miracle": 1}
    model_resolution_table = {"miracle": 4096}
    normalized_data = ["Present_Position", "Goal_Position"]

    def __init__(
        self,
        port: str,  # Not used, kept for interface compatibility
        motors: dict[str, Motor],
        arm_namespace: str = "right_arm",
        ros2_setup_path: str = "/opt/ros/jazzy/setup.bash",
        **kwargs,
    ):
        """
        Initialize the Miracle motor bus.

        Args:
            port: Not used, kept for interface compatibility
            motors: Dictionary mapping motor names to Motor objects
            arm_namespace: ROS2 namespace for the arm
            ros2_setup_path: Path to ROS2 setup script
        """
        super().__init__(port=port, motors=motors, **kwargs)

        self.arm_namespace = arm_namespace
        # self.ros2_manager = ROS2TopicManager(
        #     arm_namespace=arm_namespace,
        #     ros2_setup_path=ros2_setup_path,
        # )
        self.ros2_manager = ROS2DirectManager(
            arm_namespace=arm_namespace,
        )

        self._is_connected = False

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    def connect(self, handshake: bool = True) -> None:
        """Connect to ROS2 Service bridge."""
        if self._is_connected:
            logger.warning("Miracle motor bus is already connected")
            return

        self.ros2_manager.start(timeout=10.0)
        self._is_connected = True
        logger.info(f"Miracle motor bus connected (arm: {self.arm_namespace})")

    def disconnect(self, disable_torque: bool = True) -> None:
        """Disconnect from ROS2 Service bridge."""
        if not self._is_connected:
            return

        self.ros2_manager.stop()
        self._is_connected = False
        logger.info("Miracle motor bus disconnected")

    def sync_read(self, data_name: str, motor_names: list[str] | None = None) -> dict[str, Any]:
        """
        Read data from motors via ROS2 Service.

        Returns joint positions and EE pose from ROS2.
        """
        if not self._is_connected:
            raise RuntimeError("Miracle motor bus is not connected")

        if motor_names is None:
            motor_names = list(self.motors.keys())

        if data_name == "Present_Position":
            state = self.ros2_manager.get_state()
            joint_positions = state["cur_joint_positions"]

            result = {}
            for i, name in enumerate(motor_names):
                if i < len(joint_positions):
                    result[name] = float(joint_positions[i])
            return result

        raise NotImplementedError(f"Reading '{data_name}' is not implemented")

    def sync_write(self, data_name: str, values: dict[str, Any], **kwargs) -> None:
        """
        Write data to motors via ROS2 Service.

        Only pose control is supported.
        """
        if not self._is_connected:
            raise RuntimeError("Miracle motor bus is not connected")

        if data_name == "Goal_Position":
            # For pose mode, values should contain EE pose
            # This is handled by the robot class, not directly here
            logger.warning("Direct Goal_Position write not supported, use pose_write instead")
        else:
            raise NotImplementedError(f"Writing '{data_name}' is not implemented")

    def pose_write(self, ee_pose: np.ndarray) -> dict[str, np.ndarray]:
        """
        Send pose command via ROS2 Service.

        Args:
            ee_pose: End-effector pose [x, y, z, qx, qy, qz, qw]

        Returns:
            dict with 'control_joint' from ROS2
        """
        if not self._is_connected:
            raise RuntimeError("Miracle motor bus is not connected")

        return self.ros2_manager.send_pose_command(ee_pose)

    def joint_write(self, joint_positions: np.ndarray) -> bool:
        """
        Send joint command via ROS2 Topic.

        Args:
            joint_positions: 7 joint angles in radians

        Returns:
            True if command was successful
        """
        if not self._is_connected:
            raise RuntimeError("Miracle motor bus is not connected")

        return self.ros2_manager.send_joint_command(joint_positions)

    def get_state(self) -> dict[str, np.ndarray]:
        """
        Get current robot state via ROS2 Service.

        Returns:
            dict with 'cur_joint_positions', 'cur_ee_pose', 'cur_hand_joint', and 'cur_grasp_type'
        """
        if not self._is_connected:
            raise RuntimeError("Miracle motor bus is not connected")

        return self.ros2_manager.get_state()

    def send_hand_command(self, grasp_type: int) -> bool:
        """
        Send hand grasp command via ROS2 Service.

        Args:
            grasp_type: Grasp type (1-6), see HandGraspType enum

        Returns:
            True if command was successful
        """
        if not self._is_connected:
            raise RuntimeError("Miracle motor bus is not connected")

        return self.ros2_manager.send_hand_command(grasp_type)

    def send_hand_state(self, joint_angles: list, speed: list | None = None, torque_limit: list | None = None) -> bool:
        """
        Send hand joint angles directly via ROS2 Service.

        Args:
            joint_angles: 7 joint angles for the hand
            speed: Speed values for each joint (default: [200, 255, 200, 200, 200, 200, 200])
            torque_limit: Torque limit for each joint (default: [80, 80, 80, 80, 80, 80, 80])

        Returns:
            True if command was successful
        """
        if not self._is_connected:
            raise RuntimeError("Miracle motor bus is not connected")

        return self.ros2_manager.send_hand_state(joint_angles, speed, torque_limit)

    def read(self, data_name: str, motor: str) -> Any:
        """Read a value from a single motor."""
        result = self.sync_read(data_name, [motor])
        return result[motor]

    def read_all(self) -> dict[str, float]:
        """Read current joint positions."""
        return self.sync_read("Present_Position")

    def write(self, data_name: str, motor: str, value: Any) -> None:
        """Write a value to a single motor."""
        self.sync_write(data_name, {motor: value})

    # Abstract methods - simplified implementations for ROS2 mode
    def _assert_protocol_is_compatible(self, instruction_name: str) -> None:
        pass

    def _handshake(self) -> None:
        pass

    def _find_single_motor(self, motor: str, initial_baudrate: int | None = None) -> tuple[int, int]:
        raise NotImplementedError("Miracle motors are pre-configured via ROS2")

    def configure_motors(self) -> None:
        logger.info("Miracle motors are configured via ROS2")

    def disable_torque(self, motors: int | str | list[str] | None = None, num_retry: int = 0) -> None:
        pass  # Handled by ROS2

    def _disable_torque(self, motor: int, model: str, num_retry: int = 0) -> None:
        pass

    def enable_torque(self, motors: str | list[str] | None = None, num_retry: int = 0) -> None:
        pass  # Handled by ROS2

    @property
    def is_calibrated(self) -> bool:
        return True

    def read_calibration(self) -> dict[str, Any]:
        return self.calibration if self.calibration else {}

    def write_calibration(self, calibration_dict: dict[str, Any], cache: bool = True) -> None:
        if cache:
            self.calibration = calibration_dict

    def _get_half_turn_homings(self, positions: dict[int | str, Any]) -> dict[int | str, Any]:
        raise NotImplementedError("Half-turn homing not supported for Miracle")

    def _encode_sign(self, data_name: str, ids_values: dict[int, int]) -> dict[int, int]:
        return ids_values

    def _decode_sign(self, data_name: str, ids_values: dict[int, int]) -> dict[int, int]:
        return ids_values

    def _split_into_byte_chunks(self, value: int, length: int) -> list[int]:
        return [(value >> (8 * i)) & 0xFF for i in range(length)]

    def broadcast_ping(self, num_retry: int = 0, raise_on_error: bool = False) -> dict[int, int] | None:
        if not self._is_connected:
            return None
        return {m.id: 1 for m in self.motors.values()}
