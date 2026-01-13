#!/usr/bin/env python

from dataclasses import dataclass, field
from typing import Any

from ..config import RobotConfig


@RobotConfig.register_subclass("miracle_robot_ros2")
@dataclass
class MiracleRobotROS2Config(RobotConfig):
    """
    Configuration for MiracleRobot controlled via ROS2 Service.

    Uses ROS2 Service mode for synchronous request-response communication.
    """

    # ROS2 namespace for the arm
    arm_namespace: str = "right_arm"

    # Use both arms (dual arm mode)
    use_both_arms: bool = False

    # Control mode: only "pose" is supported for now
    control_mode: str = "pose"

    # Camera configurations
    cameras: dict[str, Any] = field(default_factory=dict)

    # ROS2 Service URLs
    # TODO: Replace with actual service names when ROS2 service types are defined
    get_state_service: str = "/{arm}/get_robot_state"
    send_pose_service: str = "/{arm}/send_pose_command"

    # ROS2 subprocess configuration
    ros2_setup_path: str = "/opt/ros/jazzy/setup.bash"
    ros2_python_cmd: str = "python3"
