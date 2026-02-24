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
from lerobot.motors.miracle import MiracleMotorsBus, MIRACLE_SPECS, get_joint_names, get_hand_joint_names, MIRACLE_ZERO_POSE_RIGHT_4Q,MIRACLE_ZERO_POSE_LEFT_4Q,MIRACLE_SUCCESS_POSE_RIGHT_4Q,MIRACLE_SUCCESS_POSE_LEFT_4Q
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

        # Control mode (pose or joint)
        self.control_mode = config.control_mode if hasattr(config, 'control_mode') else "pose"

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
            )

        # Create cameras if configured
        self.cameras = make_cameras_from_configs(config.cameras)

        # Store last control_joint from ROS2 for dataset recording
        self._last_control_joint: np.ndarray | None = None

        # Store last sent action for change detection (skip sending if unchanged)
        self._last_sent_action: dict[str, np.ndarray] = {}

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

    def _hand_ft(self, arm: str) -> dict[str, type]:
        """Hand joint features with arm namespace prefix."""
        return {name: float for name in get_hand_joint_names(arm)}

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        """Combined observation features.

        When evaluation_mode is True, returns: motors + hand + cameras
        When evaluation_mode is False, returns: motors + ee + hand + grasp + cameras
        """
        hand_ft = {}
        for arm in self.arms:
            hand_ft.update(self._hand_ft(arm))

        if self.evaluation_mode:
            # Evaluation mode: only motors, hand, and cameras
            return {**self._motors_ft, **hand_ft, **self._cameras_ft}
        else:
            # Normal mode: full observation features
            ee_ft = {}
            grasp_ft = {}
            for arm in self.arms:
                ee_ft.update(self._ee_ft(arm))
                grasp_ft[f"{arm}_cur_grasp_type"] = float
            return {**self._motors_ft, **ee_ft, **hand_ft, **grasp_ft, **self._cameras_ft}

    @property
    def action_features(self) -> dict[str, type]:
        """Action features.

        When evaluation_mode is True, returns: motors + hand
        When evaluation_mode is False, returns: ee + motors + hand_state
        """
        hand_ft = {}
        for arm in self.arms:
            hand_ft.update(self._hand_ft(arm))

        if self.evaluation_mode:
            # Evaluation mode: only motors and hand joints
            return {**self._motors_ft, **hand_ft}
        else:
            # Normal mode: EE pose + control_joint + hand_state
            ee_ft = {}
            for arm in self.arms:
                ee_ft.update(self._ee_ft(arm))
            return {**ee_ft, **self._motors_ft, f"{self.arms[0]}_hand_state": float}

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

        # Go to zero
        logger.info(f"{self} calling go_to_zero()...")
        self.go_to_zero()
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
        self.go_to_zero()
        self._last_control_joint = None
        self._last_sent_action.clear()

    def _action_changed(self, arm: str, ee_pose: np.ndarray, threshold: float = 1e-6) -> bool:
        """Check if action (ee_pose) has changed from last sent action."""
        if arm not in self._last_sent_action:
            return True
        return bool(np.any(np.abs(ee_pose - self._last_sent_action[arm]) > threshold))

    def get_observation(self) -> dict[str, Any]:
        """Get current observation from robot via ROS2 Service.

        When evaluation_mode is True, returns evaluation features (joint + hand + images).
        When evaluation_mode is False (default), returns full observation features.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        obs_dict = {}

        for arm in self.arms:
            state = self.buses[arm].get_state()
            positions = state["cur_joint_positions"]
            joint_names = get_joint_names(arm)

            for i, name in enumerate(joint_names):
                obs_dict[f"{name}.pos"] = float(positions[i])

            # Hand joint positions
            hand_joint = state.get("cur_hand_joint", np.zeros(7))
            hand_joint_names = get_hand_joint_names(arm)
            for i, name in enumerate(hand_joint_names):
                obs_dict[name] = float(hand_joint[i])

            # Only include EE pose and grasp type when NOT in evaluation mode
            if not self.evaluation_mode:
                ee = state["cur_ee_pose"]
                obs_dict[f"{arm}_ee_pos.x"] = float(ee[0])
                obs_dict[f"{arm}_ee_pos.y"] = float(ee[1])
                obs_dict[f"{arm}_ee_pos.z"] = float(ee[2])
                obs_dict[f"{arm}_ee_quat.x"] = float(ee[3])
                obs_dict[f"{arm}_ee_quat.y"] = float(ee[4])
                obs_dict[f"{arm}_ee_quat.z"] = float(ee[5])
                obs_dict[f"{arm}_ee_quat.w"] = float(ee[6])

                # Current grasp type
                obs_dict[f"{arm}_cur_grasp_type"] = int(state.get("cur_grasp_type", 0))

        # Capture camera images
        for cam_key, cam in self.cameras.items():
            obs_dict[cam_key] = cam.get_latest_frame(timeout_ms=100)

        return obs_dict

    def get_evaluation_observation(self) -> dict[str, Any]:
        """Get current observation for evaluation (convenience method).

        Temporarily enables evaluation_mode, gets observation, then restores original mode.
        """
        original_mode = self.evaluation_mode
        self.evaluation_mode = True
        try:
            return self.get_observation()
        finally:
            self.evaluation_mode = original_mode

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """
        Send pose or joint action to robot via ROS2 Topic.

        Args:
            action: Dict containing either:
                - EE pose ({arm}_ee_pos.x/y/z, {arm}_ee_quat.x/y/z/w) for pose mode
                - Joint positions ({arm}_joint{1-7}.pos) for joint mode
                - Optionally {arm}_hand_state (1-6)

        Returns:
            Dict containing sent action values
        """
        import time
        t_start = time.perf_counter()

        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        result = {}

        for arm in self.arms:
            t0 = time.perf_counter()
            joint_names = get_joint_names(arm)

            # Check for joint positions in action
            joint_keys = [f"{name}.pos" for name in joint_names]
            has_joint = all(k in action for k in joint_keys)

            # Check for EE pose in action with arm prefix
            ee_keys = [
                f"{arm}_ee_pos.x", f"{arm}_ee_pos.y", f"{arm}_ee_pos.z",
                f"{arm}_ee_quat.x", f"{arm}_ee_quat.y", f"{arm}_ee_quat.z", f"{arm}_ee_quat.w"
            ]
            has_ee = all(k in action for k in ee_keys)
            t_check = time.perf_counter() - t0

            # Joint mode: send joint positions directly
            t0 = time.perf_counter()
            if has_joint and self.control_mode == "joint":
                joint_positions = np.array([action[k] for k in joint_keys], dtype=np.float32)

                # Only send if action has changed
                if self._action_changed(arm, joint_positions):
                    self.buses[arm].joint_write(joint_positions)
                    self._last_sent_action[arm] = joint_positions.copy()

                # Add joint positions to result
                for i, name in enumerate(joint_names):
                    result[f"{name}.pos"] = float(joint_positions[i])
            t_joint = time.perf_counter() - t0

            # Pose mode: send EE pose
            t0 = time.perf_counter()
            t_pose_write = 0.0
            t_get_state = 0.0
            if has_ee and self.control_mode != "joint":
                ee_pose = np.array([
                    action[f"{arm}_ee_pos.x"], action[f"{arm}_ee_pos.y"], action[f"{arm}_ee_pos.z"],
                    action[f"{arm}_ee_quat.x"], action[f"{arm}_ee_quat.y"], action[f"{arm}_ee_quat.z"], action[f"{arm}_ee_quat.w"],
                ], dtype=np.float32)

                # Only send pose if action has changed from last sent
                if self._action_changed(arm, ee_pose):
                    t_pw = time.perf_counter()
                    response = self.buses[arm].pose_write(ee_pose)
                    t_pose_write = time.perf_counter() - t_pw
                    control_joint = response["control_joint"]
                    self._last_sent_action[arm] = ee_pose.copy()
                else:
                    # Action unchanged, use last control_joint or get from state
                    if self._last_control_joint is not None:
                        control_joint = self._last_control_joint
                    else:
                        t_gs = time.perf_counter()
                        state = self.buses[arm].get_state()
                        t_get_state = time.perf_counter() - t_gs
                        control_joint = state["control_joint"]

                self._last_control_joint = control_joint

                # Add control_joint to result for dataset recording
                for i, name in enumerate(joint_names):
                    result[f"{name}.pos"] = float(control_joint[i])

                # Build result with pose (using arm prefix)
                result[f"{arm}_ee_pos.x"] = float(ee_pose[0])
                result[f"{arm}_ee_pos.y"] = float(ee_pose[1])
                result[f"{arm}_ee_pos.z"] = float(ee_pose[2])
                result[f"{arm}_ee_quat.x"] = float(ee_pose[3])
                result[f"{arm}_ee_quat.y"] = float(ee_pose[4])
                result[f"{arm}_ee_quat.z"] = float(ee_pose[5])
                result[f"{arm}_ee_quat.w"] = float(ee_pose[6])
            t_pose = time.perf_counter() - t0

            # Handle hand_state command
            t0 = time.perf_counter()
            hand_joint_names = get_hand_joint_names(arm)
            if all(name in action for name in hand_joint_names):
                joint_angles = [float(action[name]) for name in hand_joint_names]
                try:
                    self.buses[arm].send_hand_state(joint_angles)
                except Exception as e:
                    logging.error(f"[send_action] send_hand_state failed: {e}", exc_info=True)
            else:
                hand_state_key = f"{arm}_hand_state"
                if hand_state_key in action:
                    hand_state = int(action[hand_state_key])
                    if 1 <= hand_state <= 6:
                        try:
                            self.buses[arm].send_hand_command(hand_state)
                        except Exception as e:
                            logging.error(f"[send_action] send_hand_command failed: {e}", exc_info=True)
                    result[hand_state_key] = hand_state
            t_hand = time.perf_counter() - t0

            t_total = time.perf_counter() - t_start
            # print(f"[send_action] check:{t_check*1000:.1f}ms | joint:{t_joint*1000:.1f}ms | "
            #              f"pose:{t_pose*1000:.1f}ms (write:{t_pose_write*1000:.1f}ms, get_state:{t_get_state*1000:.1f}ms) | "
            #              f"hand:{t_hand*1000:.1f}ms | total:{t_total*1000:.1f}ms")

        return result

    def open_gripper(self) -> None:
        """Open the gripper."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        for arm in self.arms:
            self.buses[arm].send_hand_command(6)

    def get_last_control_joint(self) -> np.ndarray | None:
        """Get the last control_joint returned by ROS2."""
        return self._last_control_joint

    def go_to_zero(self) -> None:
        """Move robot to zero position."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # MIRACLE_ZERO_POSE: [x, y, z, qx, qy, qz, qw]

        for arm in self.arms:
            temp = MIRACLE_ZERO_POSE_RIGHT_4Q if arm == "right_arm" else MIRACLE_ZERO_POSE_LEFT_4Q
            zero_pose = np.array(temp[:7], dtype=np.float32)
            logger.info(f"{self} go_to_zero: arm={arm}, zero_pose={zero_pose}")
            self.buses[arm].pose_write(zero_pose)
            self.buses[arm].send_hand_command(6)

        logger.info(f"{self} moved to zero position.")

    def go_to_success(self) -> None:
        """Move robot to success position."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # MIRACLE_SUCCESS_POSE: [x, y, z, qx, qy, qz, qw]

        for arm in self.arms:
            temp = MIRACLE_SUCCESS_POSE_RIGHT_4Q if arm == "right_arm" else MIRACLE_SUCCESS_POSE_LEFT_4Q
            success_pose = np.array(temp[:7], dtype=np.float32)
            logger.info(f"{self} go_to_success: arm={arm}, success_pose={success_pose}")
            self.buses[arm].pose_write(success_pose)

        logger.info(f"{self} moved to success position.")

    def process_info_before_action(self, info: dict[str, Any] | None) -> None:
        """处理 pipeline 传递的 info，配置机器人参数"""
        if info is None:
            return

        # 按B键直接执行go_to_zero
        if info.get("go_home_triggered", False):
            logger.info("go_home_triggered detected, calling go_to_success()")
            self.go_to_success()
            info["go_home_triggered"] = False