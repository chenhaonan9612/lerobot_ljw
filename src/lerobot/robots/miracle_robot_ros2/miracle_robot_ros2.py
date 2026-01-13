#!/usr/bin/env python

"""
MiracleRobot controlled via ROS2 Service.

Uses ROS2 Service for synchronous request-response communication.
Only Pose control mode is supported.
"""

import logging
import time
from functools import cached_property
from typing import Any

import numpy as np

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.miracle import MiracleMotorsBus, MIRACLE_SPECS, get_joint_names
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from .config_miracle_robot_ros2 import MiracleRobotROS2Config

logger = logging.getLogger(__name__)


class MiracleRobotROS2(Robot):
    """
    MiracleRobot controlled via ROS2 Service.

    Uses ROS2 Service mode for synchronous request-response communication.
    Only Pose control mode is supported.
    """

    config_class = MiracleRobotROS2Config
    name = "miracle_robot_ros2"

    def __init__(self, config: MiracleRobotROS2Config):
        super().__init__(config)
        self.config = config

        # Determine which arms to control
        if self.config.use_both_arms:
            self.arms = ["right_arm", "left_arm"]
        else:
            self.arms = [self.config.arm_namespace]

        # Control mode (only pose supported)
        self.control_mode = "pose"

        # Generate joint names
        self.joint_names = get_joint_names(self.arms[0]) if len(self.arms) == 1 else None

        # Create motor buses (one per arm)
        self.buses: dict[str, MiracleMotorsBus] = {}
        for arm in self.arms:
            motors = {
                f"joint_{i}": Motor(id=i, model="miracle", norm_mode=MotorNormMode.RADIANS)
                for i in range(1, 8)
            }
            self.buses[arm] = MiracleMotorsBus(
                port="",  # Not used for ROS2
                motors=motors,
                arm_namespace=arm,
                ros2_setup_path=config.ros2_setup_path,
                get_state_service=config.get_state_service.format(arm=arm),
                send_pose_service=config.send_pose_service.format(arm=arm),
            )

        # Create cameras if configured
        self.cameras = make_cameras_from_configs(config.cameras)

        # Store last control_joint from ROS2 for dataset recording
        self._last_control_joint: np.ndarray | None = None

    @property
    def _motors_ft(self) -> dict[str, type]:
        """Motor features for observation."""
        if len(self.arms) == 1:
            return {f"{name}.pos": float for name in get_joint_names(self.arms[0])}
        else:
            result = {}
            for arm in self.arms:
                for name in get_joint_names(arm):
                    result[f"{name}.pos"] = float
            return result

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        """Camera features for observation."""
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            for cam in self.cameras
        }

    def _ee_ft(self, arm: str) -> dict[str, type]:
        """EE pose features with arm namespace prefix."""
        return {
            f"{arm}_ee_pos.x": float, f"{arm}_ee_pos.y": float, f"{arm}_ee_pos.z": float,
            f"{arm}_ee_quat.x": float, f"{arm}_ee_quat.y": float, f"{arm}_ee_quat.z": float, f"{arm}_ee_quat.w": float,
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        """Combined observation features."""
        ee_ft = {}
        for arm in self.arms:
            ee_ft.update(self._ee_ft(arm))
        return {**self._motors_ft, **ee_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        """Action features: EE pose + control_joint from ROS2."""
        ee_ft = {}
        for arm in self.arms:
            ee_ft.update(self._ee_ft(arm))
        # control_joint uses same keys as _motors_ft
        return {**ee_ft, **self._motors_ft}

    @property
    def is_connected(self) -> bool:
        """Check if robot is connected."""
        return all(bus.is_connected for bus in self.buses.values()) if self.buses else False

    def connect(self, calibrate: bool = True) -> None:
        """Connect to MiracleRobot via ROS2 Service."""
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        # Connect motor buses
        for arm, bus in self.buses.items():
            bus.connect()

        # Connect cameras
        for cam in self.cameras.values():
            cam.connect()

        logger.info(f"{self} connected via ROS2 Service.")

    def disconnect(self) -> None:
        """Disconnect from robot."""
        for cam in self.cameras.values():
            try:
                cam.disconnect()
            except Exception:
                pass

        for bus in self.buses.values():
            bus.disconnect()

        logger.info(f"{self} disconnected.")

    @property
    def is_calibrated(self) -> bool:
        return True

    def calibrate(self) -> None:
        logger.info(f"{self} calibration handled by ROS2")

    def configure(self) -> None:
        logger.info(f"{self} configured")

    def reset(self) -> None:
        self._last_control_joint = None

    def get_observation(self) -> dict[str, Any]:
        """Get current observation from robot via ROS2 Service."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        obs_dict = {}

        for arm in self.arms:
            state = self.buses[arm].get_state()
            positions = state["cur_joint_positions"]
            joint_names = get_joint_names(arm)

            for i, name in enumerate(joint_names):
                obs_dict[f"{name}.pos"] = float(positions[i])

            ee = state["cur_ee_pose"]
            obs_dict[f"{arm}_ee_pos.x"] = float(ee[0])
            obs_dict[f"{arm}_ee_pos.y"] = float(ee[1])
            obs_dict[f"{arm}_ee_pos.z"] = float(ee[2])
            obs_dict[f"{arm}_ee_quat.x"] = float(ee[3])
            obs_dict[f"{arm}_ee_quat.y"] = float(ee[4])
            obs_dict[f"{arm}_ee_quat.z"] = float(ee[5])
            obs_dict[f"{arm}_ee_quat.w"] = float(ee[6])

        # Capture camera images
        for cam_key, cam in self.cameras.items():
            obs_dict[cam_key] = cam.get_latest_frame(timeout_ms=100)

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """
        Send pose action to robot via ROS2 Service.

        Args:
            action: Dict containing EE pose ({arm}_ee_pos.x/y/z, {arm}_ee_quat.x/y/z/w)

        Returns:
            Dict containing sent pose AND control_joint from ROS2
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        result = {}

        for arm in self.arms:
            # Check for EE pose in action with arm prefix
            ee_keys = [
                f"{arm}_ee_pos.x", f"{arm}_ee_pos.y", f"{arm}_ee_pos.z",
                f"{arm}_ee_quat.x", f"{arm}_ee_quat.y", f"{arm}_ee_quat.z", f"{arm}_ee_quat.w"
            ]
            has_ee = all(k in action for k in ee_keys)

            if has_ee:
                ee_pose = np.array([
                    action[f"{arm}_ee_pos.x"], action[f"{arm}_ee_pos.y"], action[f"{arm}_ee_pos.z"],
                    action[f"{arm}_ee_quat.x"], action[f"{arm}_ee_quat.y"], action[f"{arm}_ee_quat.z"], action[f"{arm}_ee_quat.w"],
                ], dtype=np.float32)

                # Send pose and get control_joint back
                response = self.buses[arm].pose_write(ee_pose)
                control_joint = response["control_joint"]
                self._last_control_joint = control_joint

                # Build result with pose (using arm prefix)
                result[f"{arm}_ee_pos.x"] = float(ee_pose[0])
                result[f"{arm}_ee_pos.y"] = float(ee_pose[1])
                result[f"{arm}_ee_pos.z"] = float(ee_pose[2])
                result[f"{arm}_ee_quat.x"] = float(ee_pose[3])
                result[f"{arm}_ee_quat.y"] = float(ee_pose[4])
                result[f"{arm}_ee_quat.z"] = float(ee_pose[5])
                result[f"{arm}_ee_quat.w"] = float(ee_pose[6])

                # Add control_joint to result for dataset recording
                joint_names = get_joint_names(arm)
                for i, name in enumerate(joint_names):
                    result[f"{name}.pos"] = float(control_joint[i])

        return result

    def open_gripper(self) -> None:
        """Open the gripper."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        # TODO: Implement gripper control via ROS2 Service
        time.sleep(0.5)

    def get_last_control_joint(self) -> np.ndarray | None:
        """Get the last control_joint returned by ROS2."""
        return self._last_control_joint
