import sys
from enum import IntEnum
from typing import Any

import numpy as np

from lerobot.processor.core import RobotAction
from lerobot.utils.decorators import check_if_not_connected

from lerobot.teleoperators.teleoperator import Teleoperator
from lerobot.teleoperators.utils import TeleopEvents
from .config_piper_gamepad import PiperGamepadTeleopConfig
from .gamepad_utils import PiperGamepadController


class PiperGamepadTeleop(Teleoperator):
    """
    Piper 专用手柄遥操作类，支持关节模式和位姿模式。
    """

    config_class = PiperGamepadTeleopConfig
    name = "piper_gamepad"

    def __init__(self, config: PiperGamepadTeleopConfig):
        super().__init__(config)
        self.config = config
        self.robot_type = config.type
        self.control_mode = config.control_mode
        self.gamepad = None

    @property
    def action_features(self) -> dict:
        if self.control_mode == "joint":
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
        self.gamepad = PiperGamepadController(control_mode=self.control_mode)
        self.gamepad.start()

    @check_if_not_connected
    def get_action(self) -> RobotAction:
        self.gamepad.update()

        deltas = self.gamepad.get_deltas()

        if self.config.use_gripper:
            gripper_delta = self.gamepad.get_gripper_delta()
            deltas["gripper_delta"] = gripper_delta

        return deltas

    def get_teleop_events(self) -> dict[str, Any]:
        if self.gamepad is None:
            return {
                TeleopEvents.IS_INTERVENTION: False,
                TeleopEvents.TERMINATE_EPISODE: False,
                TeleopEvents.SUCCESS: False,
                TeleopEvents.RERECORD_EPISODE: False,
            }

        self.gamepad.update()

        is_intervention = self.gamepad.should_intervene()

        episode_end_status = getattr(self.gamepad, 'episode_end_status', None)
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
        if self.gamepad is not None:
            self.gamepad.stop()
            self.gamepad = None

    @property
    def is_connected(self) -> bool:
        return self.gamepad is not None

    def calibrate(self) -> None:
        pass

    def is_calibrated(self) -> bool:
        return True

    def configure(self) -> None:
        pass

    def send_feedback(self, feedback: dict) -> None:
        pass

    def get_info(self) -> dict:
        return self.gamepad.get_info()

    def reset(self) -> None:
        self.gamepad.go_home_triggered = False
        self.gamepad.movement_speed_index = 9
