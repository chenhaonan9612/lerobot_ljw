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
Control tables and configuration constants for Agilex Piper robotic arm.

This file defines the control table structure, conversion factors, and model-specific
parameters for the Piper robot. The Piper uses CAN bus communication with the Piper SDK,
so the control table here is simplified compared to serial-based motors like Feetech.

The main purpose is to provide:
1. Unit conversion factors between SDK units and standard units (radians, meters)
2. Model-specific parameters (resolution, limits, etc.)
3. Data name mappings for consistent interface with other motor buses
"""

# =============================================================================
# Unit Conversion Factors
# =============================================================================

# Joint angle conversion
# Piper SDK uses 0.001 degree units
# 1 radian = 180/π degrees = 57.29577951 degrees
# 1 radian = 57295.77951 * 0.001 degrees (SDK units)
JOINT_DEGREE_TO_SDK = 1000  # degrees -> 0.001 degrees
JOINT_RADIAN_TO_DEGREE = 180.0 / 3.141592653589793  # ~57.29577951
JOINT_RADIAN_TO_SDK = JOINT_RADIAN_TO_DEGREE * JOINT_DEGREE_TO_SDK  # ~57295.77951

# Reverse conversions (SDK -> standard units)
JOINT_SDK_TO_DEGREE = 1.0 / JOINT_DEGREE_TO_SDK  # 0.001 degrees -> degrees
JOINT_SDK_TO_RADIAN = JOINT_SDK_TO_DEGREE / JOINT_RADIAN_TO_DEGREE  # 0.001 degrees -> radians

# Gripper conversion
# Piper SDK uses 0.001 mm units (micrometers)
GRIPPER_MM_TO_SDK = 1000  # mm -> 0.001 mm
GRIPPER_M_TO_MM = 1000  # m -> mm
GRIPPER_M_TO_SDK = GRIPPER_M_TO_MM * GRIPPER_MM_TO_SDK  # m -> 0.001 mm (1e6)

# Reverse conversions (SDK -> standard units)
GRIPPER_SDK_TO_M = 1.0 / GRIPPER_M_TO_SDK  # 0.001 mm -> meters (1e-6)

# End-effector pose conversion
# Position: SDK uses 0.001 mm units
POSE_POSITION_M_TO_SDK = 1_000_000  # m -> 0.001 mm (1e6)
# Orientation: SDK uses 0.001 degree units
POSE_ORIENTATION_DEG_TO_SDK = 1000  # degrees -> 0.001 degrees

# =============================================================================
# Piper Control Table
# =============================================================================
# Unlike serial motors (Dynamixel, Feetech), Piper uses CAN bus with SDK functions.
# This table maps logical data names to SDK function calls and conversion factors.
# Format: "data_name": (conversion_factor, unit_description)

PIPER_CONTROL_TABLE = {
    # Joint positions (read/write)
    "Present_Position": (JOINT_RADIAN_TO_SDK, "radians -> 0.001 degrees"),
    "Goal_Position": (JOINT_RADIAN_TO_SDK, "radians -> 0.001 degrees"),
    
    # Gripper (read/write)
    "Gripper_Position": (GRIPPER_M_TO_SDK, "meters -> 0.001 mm"),
    "Gripper_State": (1, "normalized 0-1"),
    
    # End-effector pose (write only)
    "End_Effector_Position": (POSE_POSITION_M_TO_SDK, "meters -> 0.001 mm"),
    "End_Effector_Orientation": (POSE_ORIENTATION_DEG_TO_SDK, "degrees -> 0.001 degrees"),
    
    # Control parameters
    "Move_Speed": (1, "0-100 percentage"),
    "Command_Mode": (1, "0x00: absolute, 0x01: relative"),
}

# =============================================================================
# Model-Specific Parameters
# =============================================================================

# Piper robot specifications
PIPER_SPECS = {
    "num_joints": 6,
    "num_motors": 7,  # 6 joints + 1 gripper
    "gripper_max_width": 0.07,  # meters (70 mm)
    "joint_limits": {
        # Joint limits in radians (approximate, adjust based on actual robot)
        "joint_1": (-2.6179, 2.6179),  # -150.0, 150.0
        "joint_2": (0, 3.14),  # 0, 180.0
        "joint_3": (-2.967, 0),  # -170, 0
        "joint_4": (-1.745, 1.745),  # -100.0, 100.0
        "joint_5": (-1.22, 1.22),  # -70.0, 70.0
        "joint_6": (-2.09439, 2.09439),  # -120.0, 120.0
    },
    "gripper_limits": {"gripper": (0.0, 1.0)},  # Normalized 0-1
}

# Default positions
DEFAULT_POSITIONS = {
    "init": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # All zeros (home position)
    "safe_disable": [0.0, 0.0, 0.0, 0.0, 0.52, 0.0, 0.0],  # Safe position before disable
}

# =============================================================================
# CAN Bus Configuration
# =============================================================================

# CAN interface names (common on Linux)
CAN_INTERFACES = [
    "can0",
    "can1",
    "can2",
    "can3",
]

# Motor IDs on CAN bus
MOTOR_IDS = {
    "joint_1": 1,
    "joint_2": 2,
    "joint_3": 3,
    "joint_4": 4,
    "joint_5": 5,
    "joint_6": 6,
    "gripper": 7,
}

# =============================================================================
# Control Modes
# =============================================================================

# Mode control byte 1 (control mode)
CONTROL_MODE = {
    "joint": 0x01,  # Joint space control
    "pose": 0x00,   # Cartesian space control
}

# Mode control byte 2 (coordinate system)
COORDINATE_SYSTEM = {
    "absolute": 0x00,  # Absolute positioning
    "relative": 0x01,  # Relative positioning
}

# Command mode combinations
COMMAND_MODE = {
    "absolute": 0x00,
    "relative": 0x01,
}

# =============================================================================
# Model Configuration
# =============================================================================

MODEL_CONTROL_TABLE = {
    "agilex_piper": PIPER_CONTROL_TABLE,
}

MODEL_SPECS = {
    "agilex_piper": PIPER_SPECS,
}

MODEL_DEFAULT_POSITIONS = {
    "agilex_piper": DEFAULT_POSITIONS,
}

# =============================================================================
# SDK Function Mappings
# =============================================================================
# This maps data names to SDK function calls
# Used internally by PiperMotorsBus to know which SDK function to call

SDK_READ_FUNCTIONS = {
    "Present_Position": "GetArmJointMsgs",  # Returns joint positions
    "Gripper_Position": "GetArmGripperMsgs",  # Returns gripper state
}

SDK_WRITE_FUNCTIONS = {
    "Goal_Position": "JointCtrl",  # Joint control
    "End_Effector_Pose": "EndPoseCtrl",  # Cartesian control
    "Gripper_Position": "GripperCtrl",  # Gripper control
    "Mode": "ModeCtrl",  # Mode control
    "Enable": "EnableArm",  # Enable motors
    "Disable": "DisableArm",  # Disable motors
}

# =============================================================================
# Helper Constants
# =============================================================================

# Timeout for enable/disable operations (seconds)
ENABLE_TIMEOUT = 5.0
DISABLE_TIMEOUT = 5.0

# Default movement parameters
DEFAULT_MOVE_SPEED = 90  # 0-100
DEFAULT_GRIPPER_SPEED = 3000  # SDK units
DEFAULT_GRIPPER_FORCE = 0  # 0: auto

# Motor enable/disable masks
ENABLE_ALL_MOTORS = 7  # Binary: 0b111 (all 6 joints + gripper)
ENABLE_JOINTS_ONLY = 6  # Binary: 0b110 (6 joints only)
ENABLE_GRIPPER_ONLY = 1  # Binary: 0b001 (gripper only)

#Processor constrains
MOTOR_NAMES = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
MOTOR_NAMES_WITH_GRIPPER = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"]

# Piper 机械臂的默认零点位姿 [x, y, z, roll, pitch, yaw, gripper]
PIPER_ZERO_POSE = [0.056, 0.0, 0.213, 0.0, 1.483, 0.0, 0.0]