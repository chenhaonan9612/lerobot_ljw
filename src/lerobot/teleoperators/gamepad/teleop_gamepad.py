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

import sys
from enum import IntEnum
from typing import Any

import numpy as np

from lerobot.processor import RobotAction
from lerobot.utils.decorators import check_if_not_connected

from ..teleoperator import Teleoperator
from ..utils import TeleopEvents
from .configuration_gamepad import GamepadTeleopConfig

from .gamepad_utils import PiperGamepadController
from .miracle_gamepad_controller import MiracleGamepadController

class GripperAction(IntEnum):
    CLOSE = 0
    STAY = 1
    OPEN = 2


gripper_action_map = {
    "close": GripperAction.CLOSE.value,
    "open": GripperAction.OPEN.value,
    "stay": GripperAction.STAY.value,
}


class GamepadTeleop(Teleoperator):
    """
    Teleop class to use gamepad inputs for control.
    """

    config_class = GamepadTeleopConfig
    name = "gamepad"

    def __init__(self, config: GamepadTeleopConfig):
        super().__init__(config)
        self.config = config
        self.robot_type = config.type
        self.control_mode = config.control_mode
        self.gamepad_type = config.gamepad_type
        self.gamepad = None

    @property
    def action_features(self) -> dict:
        if self.gamepad_type == "miracle":
            # MiracleGamepadController 使用 x_delta, y_delta 等键名
            # 使用 hand_state 替代 gripper_delta
            return {
                "x_delta": float, "y_delta": float, "z_delta": float,
                "roll_delta": float, "pitch_delta": float, "yaw_delta": float,
                "hand_state": int,
            }
        if self.gamepad_type != "piper":
            if self.config.use_gripper:
                return {
                    "delta_x": float,
                    "delta_y": float,
                    "delta_z": float,
                    "gripper": float
                }
            else:
                return {
                    "delta_x": float, "delta_y": float, "delta_z": float,
                }
        if self.control_mode == "joint":
            # 关节模式
            if self.config.use_gripper:
                return {
                        "joint_1_delta": float, "joint_2_delta": float, "joint_3_delta": float,
                        "joint_4_delta": float, "joint_5_delta": float, "joint_6_delta": float,
                        "gripper_delta": float,
                }
            else:
                return {
                    "joint_1_delta": float, "joint_2_delta": float, "joint_3_delta": float,
                    "joint_4_delta": float, "joint_5_delta": float, "joint_6_delta": float,
                }
        else:  # pose 模式
            if self.config.use_gripper:
                return {
                    "x_delta": float, "y_delta": float, "z_delta": float,
                    "roll_delta": float, "pitch_delta": float, "yaw_delta": float,
                    "gripper_delta": float,
                }
            else:
                return {
                    "x_delta": float, "y_delta": float, "z_delta": float,
                    "roll_delta": float, "pitch_delta": float, "yaw_delta": float,
                }

    @property
    def feedback_features(self) -> dict:
        return {}

    def connect(self) -> None:
        # 根据 control_mode 选择控制器
        if self.config.gamepad_type == "miracle":
            # 使用 MiracleGamepadController (仅支持 pose 模式)
            self.gamepad = MiracleGamepadController()
        elif self.config.gamepad_type == "piper":
            # 使用 PiperGamepadController 支持关节和位姿模式
            self.gamepad = PiperGamepadController(control_mode=self.control_mode)
        else:
            # 使用传统的 GamepadController
            if sys.platform == "darwin":
                # NOTE: On macOS, pygame doesn't reliably detect input from some controllers so we fall back to hidapi
                from .gamepad_utils import GamepadControllerHID as Gamepad
            else:
                from .gamepad_utils import GamepadController as Gamepad
            self.gamepad = Gamepad()
        
        self.gamepad.start()

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        # Update the controller to get fresh inputs
        self.gamepad.update()

        # 检查是否使用 PiperGamepadController 或 MiracleGamepadController
        if isinstance(self.gamepad, MiracleGamepadController):
            # MiracleGamepadController: 返回增量字典 + hand_state
            deltas = self.gamepad.get_deltas()
            deltas["hand_state"] = self.gamepad.get_gripper_delta()#self.gamepad.get_hand_state()
            return deltas
        elif isinstance(self.gamepad, PiperGamepadController):
            # PiperGamepadController: 返回增量字典
            deltas = self.gamepad.get_deltas()

            # 获取夹爪增量
            if self.config.use_gripper:
                gripper_delta = self.gamepad.get_gripper_delta()
                deltas["gripper_delta"] = gripper_delta

            return deltas
        else:
            # 传统 GamepadController: 返回 (delta_x, delta_y, delta_z)
            delta_x, delta_y, delta_z = self.gamepad.get_deltas()

            # Create action from gamepad input
            gamepad_action = np.array([delta_x, delta_y, delta_z], dtype=np.float32)

            action_dict = {
                "delta_x": gamepad_action[0],
                "delta_y": gamepad_action[1],
                "delta_z": gamepad_action[2],
            }

            # Default gripper action is to stay
            gripper_action = GripperAction.STAY.value
            if self.config.use_gripper:
                gripper_command = self.gamepad.gripper_command()
                gripper_action = gripper_action_map[gripper_command]
                action_dict["gripper"] = gripper_action

            return action_dict

    def get_teleop_events(self) -> dict[str, Any]:
        """
        Get extra control events from the gamepad such as intervention status,
        episode termination, success indicators, etc.

        Returns:
            Dictionary containing:
                - is_intervention: bool - Whether human is currently intervening
                - terminate_episode: bool - Whether to terminate the current episode
                - success: bool - Whether the episode was successful
                - rerecord_episode: bool - Whether to rerecord the episode
        """
        if self.gamepad is None:
            return {
                TeleopEvents.IS_INTERVENTION: False,
                TeleopEvents.TERMINATE_EPISODE: False,
                TeleopEvents.SUCCESS: False,
                TeleopEvents.RERECORD_EPISODE: False,
            }

        # Update gamepad state to get fresh inputs
        self.gamepad.update()

        # Check if intervention is active
        is_intervention = self.gamepad.should_intervene()

        # Get episode end status
        episode_end_status = self.gamepad.get_episode_end_status()
        terminate_episode = episode_end_status in [
            TeleopEvents.RERECORD_EPISODE,
            TeleopEvents.FAILURE,
        ]
        success = episode_end_status == TeleopEvents.SUCCESS
        rerecord_episode = episode_end_status == TeleopEvents.RERECORD_EPISODE

        return {
            TeleopEvents.IS_INTERVENTION: is_intervention,
            TeleopEvents.TERMINATE_EPISODE: terminate_episode,
            TeleopEvents.SUCCESS: success,
            TeleopEvents.RERECORD_EPISODE: rerecord_episode,
        }

    def disconnect(self) -> None:
        """Disconnect from the gamepad."""
        if self.gamepad is not None:
            self.gamepad.stop()
            self.gamepad = None

    @property
    def is_connected(self) -> bool:
        """Check if gamepad is connected."""
        return self.gamepad is not None

    def calibrate(self) -> None:
        """Calibrate the gamepad."""
        # No calibration needed for gamepad
        pass

    def is_calibrated(self) -> bool:
        """Check if gamepad is calibrated."""
        # Gamepad doesn't require calibration
        return True

    def configure(self) -> None:
        """Configure the gamepad."""
        # No additional configuration needed
        pass

    def send_feedback(self, feedback: dict) -> None:
        """Send feedback to the gamepad."""
        # Gamepad doesn't support feedback
        pass

    def get_info(self) -> dict:
        """
        Retrieve the current info from the telelop device.

        Returns:
            dict[str, Any]: A flat dictionary representing the telelop device's current info. 
        """
        return self.gamepad.get_info()
    
    def reset(self) -> None:
        self.gamepad.go_home_triggered=False
        self.gamepad.movement_speed_index=9
        
