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
from typing import Any, Dict

import numpy as np
from piper_sdk import C_PiperInterface_V2

from lerobot.motors import Motor
from lerobot.motors.motors_bus import MotorsBusBase

from .tables import (
    DEFAULT_MOVE_SPEED,
    DEFAULT_POSITIONS,
    ENABLE_TIMEOUT,
    GRIPPER_M_TO_SDK,
    GRIPPER_SDK_TO_M,
    JOINT_RADIAN_TO_SDK,
    JOINT_SDK_TO_RADIAN,
    PIPER_SPECS,
    POSE_ORIENTATION_DEG_TO_SDK,
    POSE_POSITION_M_TO_SDK,
)

logger = logging.getLogger(__name__)


class PiperMotorsBus(MotorsBusBase):
    """
    Motor bus implementation for Agilex Piper robotic arm.
    
    This class provides a wrapper around the Piper SDK for controlling the Piper robotic arm
    through CAN bus communication.
    """
    
    # Class attributes required by MotorsBus
    apply_drive_mode = False
    available_baudrates = []
    default_baudrate = 0
    default_timeout = 1000
    model_baudrate_table = {}
    # Piper uses SDK, not register-based control, so we create a minimal control table
    model_ctrl_table = {
        "agilex_piper": {
            "Present_Position": (0, 4),  # Dummy address and size
            "Goal_Position": (0, 4),
        }
    }
    model_encoding_table = {}
    model_number_table = {"agilex_piper": 1}
    model_resolution_table = {"agilex_piper": 4096}
    normalized_data = ["Present_Position", "Goal_Position"]

    def __init__(
        self,
        port: str,
        motors: dict[str, Motor],
        **kwargs,
    ):
        """
        Initialize the Piper motor bus.
        
        Args:
            port: CAN interface name (e.g., "can0")
            motors: Dictionary mapping motor names to Motor objects
        """
        super().__init__(port=port, motors=motors, **kwargs)
        
        self.piper = C_PiperInterface_V2(port)
        self.piper.ConnectPort()
        
        # Load default positions from tables
        self.init_joint_position = DEFAULT_POSITIONS["init"]
        self.safe_disable_position = DEFAULT_POSITIONS["safe_disable"]
        
        # Load specs from tables
        self.gripper_max_width = PIPER_SPECS["gripper_max_width"]
        
        self._is_connected = False
        self._is_enabled = False

    @property
    def is_connected(self) -> bool:
        """Check if the motor bus is connected."""
        return self._is_connected

    def connect(self, handshake: bool = True) -> None:
        """Connect and enable the Piper arm."""
        if self._is_connected:
            logger.warning("Piper motor bus is already connected")
            return
        
        # Enable the arm
        enable_flag = False
        timeout = ENABLE_TIMEOUT
        start_time = time.time()
        
        while not enable_flag:
            elapsed_time = time.time() - start_time
            
            # Check enable status of all motors
            enable_list = []
            low_spd_info = self.piper.GetArmLowSpdInfoMsgs()
            enable_list.append(low_spd_info.motor_1.foc_status.driver_enable_status)
            enable_list.append(low_spd_info.motor_2.foc_status.driver_enable_status)
            enable_list.append(low_spd_info.motor_3.foc_status.driver_enable_status)
            enable_list.append(low_spd_info.motor_4.foc_status.driver_enable_status)
            enable_list.append(low_spd_info.motor_5.foc_status.driver_enable_status)
            enable_list.append(low_spd_info.motor_6.foc_status.driver_enable_status)
            
            # Enable arm and gripper
            self.piper.EnableArm(7)
            self.piper.GripperCtrl(0, 1000, 0x01, 0)
            enable_flag = all(enable_list)
            
            if enable_flag:
                break
            
            # Check timeout
            if elapsed_time > timeout:
                logger.error("Timeout while enabling Piper arm")
                raise TimeoutError("Failed to enable Piper arm within timeout period")
            
            time.sleep(0.5)
        
        self._is_connected = True
        self._is_enabled = True
        logger.info("Piper motor bus connected and enabled")
        
        # Move to initial position
        self._apply_calibration()

    def disconnect(self, disable_torque: bool = True) -> None:
        """Disconnect the Piper arm and optionally disable torque."""
        if not self._is_connected:
            logger.warning("Piper motor bus is not connected")
            return
        
        if disable_torque:
            # Move to safe position before disabling
            self.sync_write("Goal_Position", {
                name: pos for name, pos in zip(self.motors.keys(), self.safe_disable_position)
            })
            time.sleep(2)
            
            # Disable arm
            timeout = 5
            start_time = time.time()
            
            while True:
                elapsed_time = time.time() - start_time
                
                # Check enable status
                enable_list = []
                low_spd_info = self.piper.GetArmLowSpdInfoMsgs()
                enable_list.append(low_spd_info.motor_1.foc_status.driver_enable_status)
                enable_list.append(low_spd_info.motor_2.foc_status.driver_enable_status)
                enable_list.append(low_spd_info.motor_3.foc_status.driver_enable_status)
                enable_list.append(low_spd_info.motor_4.foc_status.driver_enable_status)
                enable_list.append(low_spd_info.motor_5.foc_status.driver_enable_status)
                enable_list.append(low_spd_info.motor_6.foc_status.driver_enable_status)
                
                # Disable arm and gripper
                self.piper.DisableArm(7)
                self.piper.GripperCtrl(0, 1000, 0x02, 0)
                
                if not any(enable_list):
                    break
                
                if elapsed_time > timeout:
                    logger.warning("Timeout while disabling Piper arm")
                    break
                
                time.sleep(0.5)
        
        self._is_connected = False
        self._is_enabled = False
        logger.info("Piper motor bus disconnected")

    def _apply_calibration(self) -> None:
        """Move to initial calibration position."""
        goal_pos = {name: pos for name, pos in zip(self.motors.keys(), self.init_joint_position)}
        self.sync_write("Goal_Position", goal_pos)
        time.sleep(2)

    def sync_read(self, data_name: str, motor_names: list[str] | None = None) -> dict[str, Any]:
        """
        Read data from motors synchronously.
        
        Args:
            data_name: Name of the data to read (e.g., "Present_Position")
            motor_names: List of motor names to read from. If None, reads from all motors.
        
        Returns:
            Dictionary mapping motor names to their values
        """
        if not self._is_connected:
            raise RuntimeError("Piper motor bus is not connected")
        
        if motor_names is None:
            motor_names = list(self.motors.keys())
        
        if data_name == "Present_Position":
            # Read joint positions
            joint_msg = self.piper.GetArmJointMsgs()
            joint_state = joint_msg.joint_state
            
            # Read gripper position
            gripper_msg = self.piper.GetArmGripperMsgs()
            gripper_state = gripper_msg.gripper_state
            
            # Convert SDK units to radians and normalized gripper value
            result = {}
            joint_positions = [
                joint_state.joint_1 * JOINT_SDK_TO_RADIAN,
                joint_state.joint_2 * JOINT_SDK_TO_RADIAN,
                joint_state.joint_3 * JOINT_SDK_TO_RADIAN,
                joint_state.joint_4 * JOINT_SDK_TO_RADIAN,
                joint_state.joint_5 * JOINT_SDK_TO_RADIAN,
                joint_state.joint_6 * JOINT_SDK_TO_RADIAN,
                gripper_state.grippers_angle * GRIPPER_SDK_TO_M / self.gripper_max_width,
            ]
            
            for i, name in enumerate(motor_names):
                if i < len(joint_positions):
                    result[name] = joint_positions[i]
            
            return result
        else:
            raise NotImplementedError(f"Reading '{data_name}' is not implemented for Piper motors")
    
    def read_with_kinematics(self, kinematics_solver=None) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
        """
        Read joint positions and compute end-effector pose using kinematics.
        
        Args:
            kinematics_solver: Optional PiperKinematics instance. If None, only joint positions are returned.
        
        Returns:
            Tuple of (joint_dict, xyz_rpy, xyz_wxyz):
                - joint_dict: Dictionary of joint positions
                - xyz_rpy: End-effector pose as [x, y, z, roll, pitch, yaw] (None if no kinematics)
                - xyz_wxyz: End-effector pose as [x, y, z, w, x, y, z] quaternion (None if no kinematics)
        """
        # Read joint positions
        joint_dict = self.sync_read("Present_Position")
        
        # If no kinematics solver provided, return only joint positions
        if kinematics_solver is None:
            return joint_dict, None, None
        
        # Extract joint angles (excluding gripper)
        joint_angles = np.array([joint_dict[f"joint_{i}"] for i in range(1, 7)])
        
        # Compute forward kinematics
        xyz, wxyz = kinematics_solver.get_ee_pose_from_joints(joint_angles)
        
        # Convert quaternion to RPY for xyz_rpy
        from scipy.spatial.transform import Rotation as R
        quat_xyzw = np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])  # wxyz -> xyzw
        rpy = R.from_quat(quat_xyzw).as_euler('xyz', degrees=False)
        
        xyz_rpy = np.concatenate([xyz, rpy])
        xyz_wxyz = np.concatenate([xyz, wxyz])
        
        return joint_dict, xyz_rpy, xyz_wxyz

    def sync_write(self, data_name: str, values: dict[str, Any], move_speed: int = DEFAULT_MOVE_SPEED) -> None:
        """
        Write data to motors synchronously.
        
        Args:
            data_name: Name of the data to write (e.g., "Goal_Position")
            values: Dictionary mapping motor names to their target values
        """
        if not self._is_connected:
            raise RuntimeError("Piper motor bus is not connected")
        
        if data_name == "Goal_Position":
            # Extract joint positions and gripper
            motor_names = list(self.motors.keys())
            joints = []
            gripper = 0.0
            
            for name in motor_names:
                if name in values:
                    if name == "gripper":
                        gripper = values[name]
                    else:
                        joints.append(values[name])
            if len(joints) == 6:
                # Convert to SDK units using constants from tables
                joints_ctl = np.round(np.array(joints[:6]) * JOINT_RADIAN_TO_SDK).astype(int).tolist()
                # Send control commands
                self.piper.ModeCtrl(0x01, 0x01, move_speed, 0x00)
                self.piper.JointCtrl(*joints_ctl)
            # Convert to SDK units using constants from tables
            gripper_value = int(self.gripper_max_width * gripper * GRIPPER_M_TO_SDK)
            # Send control commands
            self.piper.GripperCtrl(gripper_value, 3000, 0x01, 0)
        else:
            raise NotImplementedError(f"Writing '{data_name}' is not implemented for Piper motors")

    def joint_write(self, joints: list[float], gripper_state: float, move_speed: int = DEFAULT_MOVE_SPEED) -> None:
        """
        Low-level joint control method.
        
        Args:
            joints: List of 6 joint angles in radians
            gripper_state: Gripper state (0-1)
            move_speed: Movement speed
        """
        joints_ctl = np.round(np.array(joints[:6]) * JOINT_RADIAN_TO_SDK).astype(int).tolist()
        print(joints_ctl)
        self.piper.ModeCtrl(0x01, 0x01, move_speed, 0x00)
        self.piper.JointCtrl(*joints_ctl)
        
        gripper_value = int(self.gripper_max_width * gripper_state * GRIPPER_M_TO_SDK)
        self.piper.GripperCtrl(gripper_value, 3000, 0x01, 0)

    def pose_write(self, xyz_rpy: np.ndarray, gripper_state: float, move_speed: int) -> None:
        """
        Low-level pose control method.
        
        Args:
            xyz_rpy: End-effector pose [x, y, z, roll, pitch, yaw]
            gripper_state: Gripper state (0-1)
            move_speed: Movement speed
            cmd_mode: Command mode
        """
        xyz_rpy = xyz_rpy.copy()
        xyz_rpy[:3] = np.round(xyz_rpy[:3] * POSE_POSITION_M_TO_SDK)
        xyz_rpy[3:] = np.round(xyz_rpy[3:] * POSE_ORIENTATION_DEG_TO_SDK)
        xyz_rpy = xyz_rpy.astype(int).tolist()
        
        self.piper.ModeCtrl(0x01, 0x00, move_speed, 0x00)
        self.piper.EndPoseCtrl(*xyz_rpy)
        
        gripper_value = int(self.gripper_max_width * gripper_state * GRIPPER_M_TO_SDK)
        self.piper.GripperCtrl(gripper_value, 3000, 0x01, 0)
    
    def go_home(self,move_speed: int):
        self.piper.ModeCtrl(0x01, 0x01, move_speed, 0x00)
        self.joint_write(self.init_joint_position, 0, move_speed)
    
    def read(self, data_name: str, motor: str) -> Any:
        """
        读取单个电机的数据。

        Args:
            data_name: 数据名称 (e.g., "Present_Position")
            motor: 电机名称

        Returns:
            电机当前值
        """
        result = self.sync_read(data_name, [motor])
        return result[motor]

    def read_all(self) -> Dict:
        """
        读取机械臂当前状态（全部关节+夹爪）。

        Returns:
            Dict: 包含所有关节和夹爪位置的字典
                - 关节位置单位：弧度
                - 夹爪位置单位：归一化到 [0, 1]
        """
        joint_msg = self.piper.GetArmJointMsgs()
        joint_state = joint_msg.joint_state

        gripper_msg = self.piper.GetArmGripperMsgs()
        gripper_state = gripper_msg.gripper_state
        
        motor_names = list(self.motors.keys())
        result = {}
        
        joint_positions = [
            joint_state.joint_1 * JOINT_SDK_TO_RADIAN,
            joint_state.joint_2 * JOINT_SDK_TO_RADIAN,
            joint_state.joint_3 * JOINT_SDK_TO_RADIAN,
            joint_state.joint_4 * JOINT_SDK_TO_RADIAN,
            joint_state.joint_5 * JOINT_SDK_TO_RADIAN,
            joint_state.joint_6 * JOINT_SDK_TO_RADIAN,
            gripper_state.grippers_angle * GRIPPER_SDK_TO_M / self.gripper_max_width,
        ]
        
        for i, name in enumerate(motor_names):
            if i < len(joint_positions):
                result[name] = joint_positions[i]

        return result

    def write(self, data_name: str, motor: str, value: Any) -> None:
        """
        写入单个电机的数据。

        Args:
            data_name: 数据名称 (e.g., "Goal_Position")
            motor: 电机名称
            value: 目标值
        """
        self.sync_write(data_name, {motor: value})

    # Abstract methods implementation
    def _assert_protocol_is_compatible(self, instruction_name: str) -> None:
        """Piper SDK handles protocol internally, no compatibility check needed."""
        pass
    
    def _handshake(self) -> None:
        """Handshake is handled in connect() method."""
        pass
    
    def _find_single_motor(self, motor: str, initial_baudrate: int | None = None) -> tuple[int, int]:
        """Not applicable for Piper - motors are pre-configured."""
        raise NotImplementedError("Piper motors are pre-configured and cannot be individually found")
    
    def configure_motors(self) -> None:
        """Motors are configured by the Piper SDK."""
        logger.info("Piper motors are configured by SDK")
    
    def disable_torque(self, motors: int | str | list[str] | None = None, num_retry: int = 0) -> None:
        """Disable torque on selected motors."""
        if not self._is_connected:
            logger.warning("Cannot disable torque: not connected")
            return
        
        # Disable arm and gripper
        self.piper.DisableArm(7)
        self.piper.GripperCtrl(0, 1000, 0x02, 0)
        self._is_enabled = False
    
    def _disable_torque(self, motor: int, model: str, num_retry: int = 0) -> None:
        """Disable torque for a single motor."""
        self.disable_torque()
    
    def enable_torque(self, motors: str | list[str] | None = None, num_retry: int = 0) -> None:
        """Enable torque on selected motors."""
        if not self._is_connected:
            logger.warning("Cannot enable torque: not connected")
            return
        
        # Enable arm and gripper
        self.piper.EnableArm(7)
        self.piper.GripperCtrl(0, 1000, 0x01, 0)
        self._is_enabled = True
    
    @property
    def is_calibrated(self) -> bool:
        """Piper is always calibrated through SDK."""
        return True
    
    def read_calibration(self) -> dict[str, Any]:
        """Read calibration - not applicable for Piper."""
        return self.calibration if self.calibration else {}
    
    def write_calibration(self, calibration_dict: dict[str, Any], cache: bool = True) -> None:
        """Write calibration - not applicable for Piper."""
        if cache:
            self.calibration = calibration_dict
    
    def _get_half_turn_homings(self, positions: dict[int | str, Any]) -> dict[int | str, Any]:
        """Not applicable for Piper."""
        raise NotImplementedError("Half-turn homing not supported for Piper")
    
    def _encode_sign(self, data_name: str, ids_values: dict[int, int]) -> dict[int, int]:
        """Piper doesn't need sign encoding."""
        return ids_values
    
    def _decode_sign(self, data_name: str, ids_values: dict[int, int]) -> dict[int, int]:
        """Piper doesn't need sign decoding."""
        return ids_values
    
    def _split_into_byte_chunks(self, value: int, length: int) -> list[int]:
        """Split integer into byte chunks (little-endian)."""
        return [(value >> (8 * i)) & 0xFF for i in range(length)]
    
    def broadcast_ping(self, num_retry: int = 0, raise_on_error: bool = False) -> dict[int, int] | None:
        """Ping all motors - returns pre-configured motor IDs."""
        if not self._is_connected:
            return None
        return {m.id: 1 for m in self.motors.values()}
