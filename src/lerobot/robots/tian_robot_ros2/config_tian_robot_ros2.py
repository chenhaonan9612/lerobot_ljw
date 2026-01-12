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
Configuration for TianRobot controlled via ROS2.
"""

from dataclasses import dataclass, field
from typing import Any

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig
from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("tian_robot_ros2")
@dataclass
class TianRobotROS2Config(RobotConfig):
    """
    Configuration for TianRobot controlled via ROS2.

    This configuration connects to a TianRobot that is already running
    a ROS2 interface, subscribing to state topics and publishing to
    command topics.

    Uses subprocess mode to communicate with ROS2 (Python 3.12) from
    LeRobot (Python 3.10) via stdin/stdout JSON protocol.
    """

    # ROS2 namespace for the arm (e.g., "right_arm", "left_arm")
    arm_namespace: str = "right_arm"

    # Whether to use both arms (if True, arm_namespace is ignored)
    use_both_arms: bool = False

    # Control mode: "joint" for joint commands, "pose" for EE pose commands
    # In pose mode, ROS2 handles IK internally
    control_mode: str = "pose"

    # Camera configurations (optional, for recording with images)
    cameras: dict[str, Any] = field(default_factory=dict)

    # Maximum relative target for safety (in motor units)
    max_relative_target: float = 100.0

    # ROS2 subprocess configuration
    ros2_setup_path: str = "/opt/ros/jazzy/setup.bash"
    ros2_python_cmd: str = "python3"
