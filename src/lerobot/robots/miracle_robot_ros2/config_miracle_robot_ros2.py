#!/usr/bin/env python

from dataclasses import dataclass, field
from typing import Any

from ..config import RobotConfig


@RobotConfig.register_subclass("miracle_robot_ros2")
@dataclass
class MiracleRobotROS2Config(RobotConfig):
    """
    Configuration for MiracleRobot controlled via ROS2 Service.

    Uses ROS2 JSONService for synchronous request-response communication.
    """

    # ROS2 namespace for the arm
    arm_namespace: str = "right_arm"

    # Use both arms (dual arm mode)
    use_both_arms: bool = False

    # Control mode: "pose" (EE pose control) or "joint" (joint angle control)
    control_mode: str = "pose"

    # Camera configurations
    cameras: dict[str, Any] = field(default_factory=dict)

    # ROS2 JSONService URL
    json_service: str = "/internal/json_command_service"

    # ROS2 subprocess configuration
    ros2_setup_path: str = "/opt/ros/jazzy/setup.bash"
    ros2_python_cmd: str = "/usr/bin/python3.12"
