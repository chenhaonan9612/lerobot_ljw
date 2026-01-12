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
TianRobot controlled via ROS2.

This module provides a Robot implementation that communicates with a TianRobot
through ROS2 topics instead of direct CAN bus communication.
"""

import logging
import threading
import time
from functools import cached_property
from typing import Any

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from ..robot import Robot
from .config_tian_robot_ros2 import TianRobotROS2Config

logger = logging.getLogger(__name__)

# Joint names for TianRobot arm
TIAN_ROBOT_JOINT_NAMES = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "gripper",
]

# ROS2 topic templates
JOINT_STATE_TOPIC_TEMPLATE = "/{arm_namespace}/teleoperation/cur_joint_states"
POSE_STATE_TOPIC_TEMPLATE = "/{arm_namespace}/teleoperation/cur_pose"
JOINT_CMD_TOPIC_TEMPLATE = "/{arm_namespace}/teleoperate_joint_states"
POSE_CMD_TOPIC_TEMPLATE = "/{arm_namespace}/teleoperate_pose"


class _ROS2StateNode(Node):
    """Internal ROS2 node for subscribing to robot state."""

    def __init__(self, arm_namespace: str, num_joints: int = 7):
        super().__init__("tian_robot_ros2_state_subscriber")
        self.arm_namespace = arm_namespace
        self.num_joints = num_joints

        # State storage
        self.joint_positions = np.zeros(num_joints, dtype=np.float32)
        self.ee_pose = np.zeros(7, dtype=np.float32)  # x, y, z, qx, qy, qz, qw
        self.state_received = False

        # QoS profile for sensor data
        qos_profile = rclpy.qos.QoSProfile(
            depth=10,
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
        )

        # Create subscribers
        self.joint_state_sub = self.create_subscription(
            JointState,
            JOINT_STATE_TOPIC_TEMPLATE.format(arm_namespace=arm_namespace),
            self._joint_state_callback,
            qos_profile,
        )
        self.pose_state_sub = self.create_subscription(
            PoseStamped,
            POSE_STATE_TOPIC_TEMPLATE.format(arm_namespace=arm_namespace),
            self._pose_state_callback,
            qos_profile,
        )

    def _joint_state_callback(self, msg: JointState):
        """Handle joint state updates."""
        if len(msg.position) >= self.num_joints:
            self.joint_positions = np.array(msg.position[:self.num_joints], dtype=np.float32)
            self.state_received = True

    def _pose_state_callback(self, msg: PoseStamped):
        """Handle end-effector pose updates."""
        p = msg.pose.position
        q = msg.pose.orientation
        self.ee_pose = np.array([p.x, p.y, p.z, q.x, q.y, q.z, q.w], dtype=np.float32)
        self.state_received = True


class _ROS2ControlNode(Node):
    """Internal ROS2 node for publishing robot commands."""

    def __init__(self, arm_namespace: str, joint_names: list[str]):
        super().__init__("tian_robot_ros2_command_publisher")
        self.arm_namespace = arm_namespace
        self.joint_names = joint_names

        # Create publishers
        self.joint_cmd_pub = self.create_publisher(
            JointState,
            JOINT_CMD_TOPIC_TEMPLATE.format(arm_namespace=arm_namespace),
            10,
        )
        self.pose_cmd_pub = self.create_publisher(
            PoseStamped,
            POSE_CMD_TOPIC_TEMPLATE.format(arm_namespace=arm_namespace),
            10,
        )

    def publish_joint_command(self, positions: np.ndarray):
        """Publish joint position command."""
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joint_names
        msg.position = positions.tolist()
        self.joint_cmd_pub.publish(msg)

    def publish_pose_command(self, ee_pose: np.ndarray):
        """Publish end-effector pose command."""
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "base_link"
        msg.pose.position.x = ee_pose[0]
        msg.pose.position.y = ee_pose[1]
        msg.pose.position.z = ee_pose[2]
        msg.pose.orientation.x = ee_pose[3]
        msg.pose.orientation.y = ee_pose[4]
        msg.pose.orientation.z = ee_pose[5]
        msg.pose.orientation.w = ee_pose[6]
        self.pose_cmd_pub.publish(msg)


class TianRobotROS2(Robot):
    """
    TianRobot robotic arm controlled via ROS2.

    This robot interfaces with a TianRobot that is already running
    a ROS2 bridge, allowing teleoperation and data recording through
    ROS2 topics instead of direct CAN bus communication.

    In pose mode, ROS2 handles inverse kinematics internally, so
    commands are sent as end-effector poses rather than joint angles.
    """

    config_class = TianRobotROS2Config
    name = "tian_robot_ros2"

    def __init__(self, config: TianRobotROS2Config):
        super().__init__(config)
        self.config = config

        # Determine which arms to control
        if self.config.use_both_arms:
            self.arms = ["right_arm", "left_arm"]
        else:
            self.arms = [self.config.arm_namespace]

        # ROS2 state and control nodes
        self.state_nodes = {}
        self.control_nodes = {}
        self.control_node = None
        self.executor = None
        self.ros2_thread = None
        self.ros2_initialized = False

        # Control mode: "joint" or "pose"
        self.control_mode = config.control_mode

        # Movement speed for go_home
        self.movement_speed = 90
        self.go_home_triggered = False

        # For pose mode, store current EE pose
        self.current_ee_pose = None

        # Create cameras if configured
        self.cameras = make_cameras_from_configs(config.cameras)

    @property
    def _motors_ft(self) -> dict[str, type]:
        """Motor features for observation and action."""
        return {f"{motor}.pos": float for motor in TIAN_ROBOT_JOINT_NAMES}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        """Camera features for observation."""
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        """Combined observation features from motors and cameras."""
        if self.control_mode == "pose":
            # In pose mode, include EE pose in observations
            ee_ft = {
                "ee_pos.x": float,
                "ee_pos.y": float,
                "ee_pos.z": float,
                "ee_quat.x": float,
                "ee_quat.y": float,
                "ee_quat.z": float,
                "ee_quat.w": float,
            }
            return {**self._motors_ft, **ee_ft, **self._cameras_ft}
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        """Action features (motor positions)."""
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        """Check if robot is connected."""
        if not self.ros2_initialized:
            return False
        if self.control_node is None:
            return False
        return all(
            node.state_received for node in self.state_nodes.values()
        ) if self.state_nodes else False

    def reset(self) -> None:
        """Reset the robot to home position."""
        self.go_home_triggered = False
        self.movement_speed = 90

    def open_gripper(self) -> None:
        """Open the gripper."""
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Publish open gripper command
        for arm in self.arms:
            current_pos = self.state_nodes[arm].joint_positions
            current_pos[-1] = 1.0  # Open gripper
            self.control_nodes[arm].publish_joint_command(current_pos)

        time.sleep(0.5)

    def connect(self, calibrate: bool = True) -> None:
        """
        Connect to the TianRobot via ROS2.

        Args:
            calibrate: If True, move to calibration position after connecting
        """
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        # Initialize ROS2
        if not rclpy.ok():
            rclpy.init()
            self.ros2_initialized = True
        else:
            self.ros2_initialized = False

        # Create state and control nodes for each arm
        self.state_nodes = {}
        self.control_nodes = {}

        for arm in self.arms:
            self.state_nodes[arm] = _ROS2StateNode(arm, num_joints=len(TIAN_ROBOT_JOINT_NAMES))
            self.control_nodes[arm] = _ROS2ControlNode(arm, TIAN_ROBOT_JOINT_NAMES)

        # For single arm, use the control node as the main control node reference
        if len(self.arms) == 1:
            self.control_node = self.control_nodes[self.arms[0]]

        # Connect cameras
        for cam in self.cameras.values():
            cam.connect()

        # Configure
        self.configure()

        # Start ROS2 spinning in a separate thread
        self.executor = MultiThreadedExecutor(num_threads=len(self.arms) + 1)
        for node in list(self.state_nodes.values()) + list(self.control_nodes.values()):
            self.executor.add_node(node)

        self.ros2_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.ros2_thread.start()

        # Wait for state to be received
        timeout = 5.0
        start = time.time()
        while not all(node.state_received for node in self.state_nodes.values()):
            if time.time() - start > timeout:
                raise TimeoutError(f"Timeout waiting for ROS2 state from {self.arms}")
            time.sleep(0.1)

        logger.info(f"{self} connected via ROS2.")

    def disconnect(self) -> None:
        """Disconnect from the robot."""
        # Stop cameras
        for cam in self.cameras.values():
            try:
                cam.disconnect()
            except Exception:
                pass

        # Shutdown ROS2
        if self.executor is not None:
            self.executor.shutdown()
            self.executor = None

        # Only shutdown rclpy if we initialized it
        if self.ros2_initialized:
            rclpy.shutdown()
            self.ros2_initialized = False

        self.state_nodes.clear()
        self.control_nodes.clear()
        self.control_node = None

        logger.info(f"{self} disconnected.")

    @property
    def is_calibrated(self) -> bool:
        """ROS2 bridge handles calibration, always return True."""
        return True

    def calibrate(self) -> None:
        """ROS2 bridge handles calibration, this is a no-op."""
        logger.info(f"{self} calibration handled by ROS2 bridge")

    def configure(self) -> None:
        """Configure the robot."""
        logger.info(f"{self} configured")

    def get_observation(self) -> dict[str, Any]:
        """
        Get current observation from robot via ROS2.

        Returns:
            Dictionary containing motor positions, EE pose (if in pose mode), and camera images
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        start = time.perf_counter()
        obs_dict = {}

        # Get joint positions from ROS2 state nodes
        if len(self.arms) == 1:
            # Single arm - use direct joint names
            positions = self.state_nodes[self.arms[0]].joint_positions
            for i, name in enumerate(TIAN_ROBOT_JOINT_NAMES):
                obs_dict[f"{name}.pos"] = float(positions[i])

            # In pose mode, also include EE pose
            if self.control_mode == "pose":
                ee_pose = self.state_nodes[self.arms[0]].ee_pose
                self.current_ee_pose = ee_pose  # Store for reference
                obs_dict["ee_pos.x"] = float(ee_pose[0])
                obs_dict["ee_pos.y"] = float(ee_pose[1])
                obs_dict["ee_pos.z"] = float(ee_pose[2])
                obs_dict["ee_quat.x"] = float(ee_pose[3])
                obs_dict["ee_quat.y"] = float(ee_pose[4])
                obs_dict["ee_quat.z"] = float(ee_pose[5])
                obs_dict["ee_quat.w"] = float(ee_pose[6])
        else:
            # Dual arm - prefix with arm name
            for arm in self.arms:
                positions = self.state_nodes[arm].joint_positions
                arm_short = arm.replace("_arm", "")  # right_arm -> right
                for i, name in enumerate(TIAN_ROBOT_JOINT_NAMES):
                    obs_dict[f"{arm_short}_{name}.pos"] = float(positions[i])

                # In pose mode, also include EE pose
                if self.control_mode == "pose":
                    ee_pose = self.state_nodes[arm].ee_pose
                    obs_dict[f"{arm_short}_ee_pos.x"] = float(ee_pose[0])
                    obs_dict[f"{arm_short}_ee_pos.y"] = float(ee_pose[1])
                    obs_dict[f"{arm_short}_ee_pos.z"] = float(ee_pose[2])
                    obs_dict[f"{arm_short}_ee_quat.x"] = float(ee_pose[3])
                    obs_dict[f"{arm_short}_ee_quat.y"] = float(ee_pose[4])
                    obs_dict[f"{arm_short}_ee_quat.z"] = float(ee_pose[5])
                    obs_dict[f"{arm_short}_ee_quat.w"] = float(ee_pose[6])

        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} read state: {dt_ms:.1f}ms")

        # Capture images from cameras
        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = cam.get_latest_frame(timeout_ms=100)
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {cam_key}: {dt_ms:.1f}ms")

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        """
        Send action command to robot via ROS2.

        In pose mode, if the action contains end-effector pose data (ee_pos.* and ee_quat.*),
        it sends pose commands to ROS2 which handles IK internally.
        Otherwise, sends joint position commands.

        Args:
            action: Dictionary mapping motor names/pose to target values

        Returns:
            The action actually sent
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        start = time.perf_counter()

        if self.control_mode == "pose":
            # Check if action contains EE pose data
            has_ee_pose = all(k in action for k in ["ee_pos.x", "ee_pos.y", "ee_pos.z",
                                                      "ee_quat.x", "ee_quat.y", "ee_quat.z", "ee_quat.w"])

            if has_ee_pose and len(self.arms) == 1:
                # Extract EE pose and send to ROS2 (ROS2 handles IK)
                ee_pose = np.array([
                    action["ee_pos.x"],
                    action["ee_pos.y"],
                    action["ee_pos.z"],
                    action["ee_quat.x"],
                    action["ee_quat.y"],
                    action["ee_quat.z"],
                    action["ee_quat.w"],
                ], dtype=np.float32)

                # Send gripper command separately if present
                if "gripper.pos" in action:
                    gripper_pos = action["gripper.pos"]
                    positions = self.state_nodes[self.arms[0]].joint_positions.copy()
                    positions[-1] = gripper_pos
                    self.control_nodes[self.arms[0]].publish_joint_command(positions)

                # Publish pose command to ROS2
                self.control_nodes[self.arms[0]].publish_pose_command(ee_pose)

                dt_ms = (time.perf_counter() - start) * 1e3
                logger.debug(f"{self} send pose action: {dt_ms:.1f}ms")

                # Return the EE pose that was sent
                return {
                    "ee_pos.x": float(ee_pose[0]),
                    "ee_pos.y": float(ee_pose[1]),
                    "ee_pos.z": float(ee_pose[2]),
                    "ee_quat.x": float(ee_pose[3]),
                    "ee_quat.y": float(ee_pose[4]),
                    "ee_quat.z": float(ee_pose[5]),
                    "ee_quat.w": float(ee_pose[6]),
                }

        # Joint mode or fallback
        # Extract joint positions from action
        if len(self.arms) == 1:
            # Single arm
            positions = np.zeros(len(TIAN_ROBOT_JOINT_NAMES), dtype=np.float32)
            for i, name in enumerate(TIAN_ROBOT_JOINT_NAMES):
                if f"{name}.pos" in action:
                    positions[i] = action[f"{name}.pos"]

            # Apply safety limits
            # positions = self._clip_action(positions)

            # Publish to ROS2
            self.control_nodes[self.arms[0]].publish_joint_command(positions)
        else:
            # Dual arm
            for arm in self.arms:
                arm_short = arm.replace("_arm", "")
                positions = np.zeros(len(TIAN_ROBOT_JOINT_NAMES), dtype=np.float32)
                for i, name in enumerate(TIAN_ROBOT_JOINT_NAMES):
                    key = f"{arm_short}_{name}.pos"
                    if key in action:
                        positions[i] = action[key]

                # Apply safety limits
                # positions = self._clip_action(positions)

                # Publish to ROS2
                self.control_nodes[arm].publish_joint_command(positions)

            # Return first arm's action for compatibility
            positions = self._clip_action(positions)

        dt_ms = (time.perf_counter() - start) * 1e3
        logger.debug(f"{self} send action: {dt_ms:.1f}ms")

        # Return the action that was sent
        return {f"{name}.pos": float(positions[i]) for i, name in enumerate(TIAN_ROBOT_JOINT_NAMES)}

    def _clip_action(self, positions: np.ndarray) -> np.ndarray:
        """Clip action positions to safe limits."""
        # Joint limits (in radians and 0-100 for gripper)
        joint_limits = {
            "joint_1": (-3.14, 3.14),
            "joint_2": (-1.57, 1.57),
            "joint_3": (-3.14, 3.14),
            "joint_4": (-1.57, 1.57),
            "joint_5": (-3.14, 3.14),
            "joint_6": (-3.14, 3.14),
            "gripper": (0.0, 100.0),
        }

        for i, name in enumerate(TIAN_ROBOT_JOINT_NAMES):
            if name in joint_limits:
                positions[i] = np.clip(positions[i], joint_limits[name][0], joint_limits[name][1])

        # Apply max relative target for safety
        if hasattr(self, 'last_positions') and self.last_positions is not None:
            delta = np.abs(positions - self.last_positions)
            max_delta = self.config.max_relative_target
            for i in range(len(positions) - 1):  # Exclude gripper
                if delta[i] > max_delta * np.pi / 180:  # Convert to radians
                    sign = np.sign(positions[i] - self.last_positions[i])
                    positions[i] = self.last_positions[i] + sign * max_delta * np.pi / 180

        self.last_positions = positions.copy()
        return positions

    def process_info_before_action(self, info: dict[str, Any] | None) -> None:
        """
        Process info from pipeline before sending action.

        This handles special commands like go_home.
        """
        if info is None:
            return

        if "go_home_triggered" in info and info["go_home_triggered"]:
            self.go_home_triggered = True
            self.reset()
            logger.info("Go home triggered")

        if "movement_speed" in info:
            self.movement_speed = info["movement_speed"]
