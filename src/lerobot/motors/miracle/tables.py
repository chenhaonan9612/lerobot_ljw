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
Control tables and configuration constants for Miracle robotic arm.

This file defines the specifications and constants for the Miracle robot,
which communicates via ROS2 Service.
"""

# Miracle robot specifications
MIRACLE_SPECS = {
    "num_joints": 7,  # 7 arm joints
    "num_motors": 8,  # 7 joints + 1 gripper
    "right_arm_joint_limits": {
        # Joint limits in radians (from URDF)
        "joint_1": (-2.9, 2.9),
        "joint_2": (-1.98, 1.9),
        "joint_3": (-3.14, 3.14),
        "joint_4": (-2.313, 1.879),  
        "joint_5": (-2.9, 2.9),
        "joint_6": (-0.543, 0.543),
        "joint_7": (-1.52, 1.52),
    },
    "left_arm_joint_limits": {
        # Joint limits in radians (from URDF)
        "joint_1": (-2.9, 2.9),
        "joint_2": (-1.98, 1.9),
        "joint_3": (-3.14, 3.14),
        "joint_4": (-1.879, 2.313), 
        "joint_5": (-2.9, 2.9),
        "joint_6": (-0.543, 0.543),
        "joint_7": (-1.52, 1.52),
    },
    "gripper_limits": {"gripper": (0.0, 10.0)},  # 灵巧手，不同的姿势
}

# Motor names
MOTOR_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "joint_7"]

# Motor IDs (for compatibility with MotorsBus interface)
MOTOR_IDS = {
    "joint_1": 1,
    "joint_2": 2,
    "joint_3": 3,
    "joint_4": 4,
    "joint_5": 5,
    "joint_6": 6,
    "joint_7": 7,
    "gripper": 8
}

# Hand motor IDs
HAND_MOTOR_IDS = {
    "hand_joint_0": 1,
    "hand_joint_1": 2,
    "hand_joint_2": 3,
    "hand_joint_3": 4,
    "hand_joint_4": 5,
    "hand_joint_5": 6,
    "hand_joint_6": 7,
}

# Default positions
DEFAULT_POSITIONS = {
    "init": [0.273367, -0.244208, 0.892534, 1.583985, -0.039335, 1.567921, 0.0],  # Home position
    "safe_disable": [0.273367, -0.244208, 0.892534, 1.583985, -0.039335, 1.567921, 0.0]
}

# ROS2 Service timeout
ROS2_SERVICE_TIMEOUT = 2.0  # seconds


def get_joint_names(arm_namespace: str) -> list[str]:
    """Generate joint names with arm namespace prefix."""
    return [f"{arm_namespace}_joint{i}" for i in range(1, 8)]


def get_hand_joint_names(arm_namespace: str) -> list[str]:
    """Generate hand joint names with arm namespace prefix."""
    return [f"{arm_namespace}_hand_joint_{i}" for i in range(7)]


# MiracleRobot 的默认零点位姿 [x, y, z, roll, pitch, yaw, gripper]
MIRACLE_ZERO_POSE = [0.273367, -0.244208, 0.892534, 1.583985, -0.039335, 1.567921, 0.0]
MIRACLE_ZERO_POSE_RIGHT_4Q = [0.273367, -0.244208, 0.892534, 0.513666, 0.492683, 0.505794, 0.487426]
MIRACLE_ZERO_POSE_LEFT_4Q = [0, -1.56, 0.0, 1.56, 1.52, 0.0, 0.0]
# MiracleRobot 的成功位姿 [x, y, z, qx, qy, qz, qw]
MIRACLE_SUCCESS_POSE_RIGHT_4Q = [0.273367, -0.244208, 0.892534, 0.721611, 0.004215, 0.692272, 0.004384]
MIRACLE_SUCCESS_POSE_LEFT_4Q = [0, -1.56, 0.0, 1.56, 1.52, 0.0, 0.0]

