"""
LeRobot plugin for Agilex Piper robotic arm.

This package is auto-discovered by LeRobot's `register_third_party_plugins()`
because its package name starts with `lerobot_robot_`.

Importing this module triggers:
- `@RobotConfig.register_subclass("piper_follower")` for the Piper robot

Usage:
    lerobot-record --robot.type=piper_follower ...
"""

# Import config to trigger @register_subclass decorators
from .config_piper_follower import PiperFollowerConfig
from .piper_follower import PiperFollower

__all__ = [
    "PiperFollowerConfig",
    "PiperFollower",
]
