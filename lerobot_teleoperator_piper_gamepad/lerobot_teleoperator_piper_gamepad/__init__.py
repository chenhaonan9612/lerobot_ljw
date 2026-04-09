"""
LeRobot teleoperator plugin for Piper gamepad.

This package is auto-discovered by LeRobot's `register_third_party_plugins()`
because its package name starts with `lerobot_teleoperator_`.

Importing this module triggers:
- `@TeleoperatorConfig.register_subclass("piper_gamepad")` for the Piper gamepad

Usage:
    lerobot-teleoperate --teleop.type=piper_gamepad ...
"""

from .config_piper_gamepad import PiperGamepadTeleopConfig
from .piper_gamepad import PiperGamepadTeleop
from .gamepad_utils import PiperGamepadController

__all__ = [
    "PiperGamepadTeleopConfig",
    "PiperGamepadTeleop",
    "PiperGamepadController",
]
