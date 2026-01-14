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
ROS2 专用数据处理器

提供与 ROS2 机器人通信相关的数据转换处理器。
当机器人通过 ROS2 进行控制时，末端执行器位姿可以直接从 ROS2 订阅获得，
无需使用运动学求解器进行正向运动学计算。
"""

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from lerobot.processor.pipeline import (
    ProcessorStep,
    RobotActionProcessorStep,
    ObservationProcessorStep,
    ProcessorStepRegistry,
)
from lerobot.processor.core import EnvTransition, TransitionKey

if TYPE_CHECKING:
    from lerobot.model.piper_kinematics import PiperKinematics


@dataclass
@ProcessorStepRegistry.register("ee_delta_to_absolute_with_arm_prefix")
class EEDeltaToAbsoluteWithArmPrefix(ProcessorStep):
    """
    从观测中获取末端执行器位姿（带 arm 前缀），将相对增量转换为绝对位姿。

    与 `EEDeltaToAbsoluteFromObservation` 类似，但使用带 arm_namespace 前缀的键名。
    例如：right_arm_ee_pos.x, right_arm_ee_quat.w 等。

    输入 action 特征:
        - x_delta, y_delta, z_delta: 位置增量（米）
        - roll_delta, pitch_delta, yaw_delta: 姿态增量（度）
        - hand_state: 手部抓取类型 (1-6)，0 表示无变化

    输出 action 特征:
        - {arm}_ee_pos.x/y/z: 绝对位置（米）
        - {arm}_ee_quat.x/y/z/w: 绝对姿态（四元数）
        - {arm}_hand_state: 手部抓取类型（透传）

    Attributes:
        arm_namespace: 手臂命名空间，如 "right_arm"
        use_latched_reference: 是否锁定参考位姿
    """

    arm_namespace: str = "right_arm"
    use_latched_reference: bool = False
    reference_ee_pose: tuple[np.ndarray, np.ndarray] | None = field(default=None, init=False, repr=False)
    _initialized: bool = field(default=False, init=False, repr=False)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)

        if action is None or observation is None:
            return new_transition

        arm = self.arm_namespace

        # 从 ROS2 观测中获取当前末端执行器位姿（带 arm 前缀）
        current_xyz = np.array([
            observation.get(f"{arm}_ee_pos.x", 0.0),
            observation.get(f"{arm}_ee_pos.y", 0.0),
            observation.get(f"{arm}_ee_pos.z", 0.0),
        ])
        current_wxyz = np.array([
            observation.get(f"{arm}_ee_quat.w", 1.0),
            observation.get(f"{arm}_ee_quat.x", 0.0),
            observation.get(f"{arm}_ee_quat.y", 0.0),
            observation.get(f"{arm}_ee_quat.z", 0.0),
        ])

        # 确定参考位姿
        if self.use_latched_reference:
            if not self._initialized or self.reference_ee_pose is None:
                self.reference_ee_pose = (current_xyz.copy(), current_wxyz.copy())
                self._initialized = True
            ref_xyz, ref_wxyz = self.reference_ee_pose
        else:
            ref_xyz, ref_wxyz = current_xyz, current_wxyz

        # 从动作中获取增量
        delta_x = action.get("x_delta", 0.0)
        delta_y = action.get("y_delta", 0.0)
        delta_z = action.get("z_delta", 0.0)
        delta_roll = action.get("roll_delta", 0.0)
        delta_pitch = action.get("pitch_delta", 0.0)
        delta_yaw = action.get("yaw_delta", 0.0)

        # 应用平移增量
        new_xyz = ref_xyz + np.array([delta_x, delta_y, delta_z])

        # 应用旋转增量
        current_xyzw = np.array([current_wxyz[1], current_wxyz[2], current_wxyz[3], current_wxyz[0]])
        current_rot = Rotation.from_quat(current_xyzw)
        delta_rot_euler = np.radians([delta_roll, delta_pitch, delta_yaw])
        delta_rot = Rotation.from_euler('xyz', delta_rot_euler)
        new_rot = current_rot * delta_rot
        new_wxyz = new_rot.as_quat()
        new_wxyz = np.array([new_wxyz[3], new_wxyz[0], new_wxyz[1], new_wxyz[2]])

        # 用绝对末端执行器位姿更新动作（带 arm 前缀）
        action[f"{arm}_ee_pos.x"] = float(new_xyz[0])
        action[f"{arm}_ee_pos.y"] = float(new_xyz[1])
        action[f"{arm}_ee_pos.z"] = float(new_xyz[2])
        action[f"{arm}_ee_quat.w"] = float(new_wxyz[0])
        action[f"{arm}_ee_quat.x"] = float(new_wxyz[1])
        action[f"{arm}_ee_quat.y"] = float(new_wxyz[2])
        action[f"{arm}_ee_quat.z"] = float(new_wxyz[3])

        # 透传 hand_state 并删除 delta 键
        if "hand_state" in action:
            action[f"{arm}_hand_state"] = action.pop("hand_state")
        for key in ["x_delta", "y_delta", "z_delta", "roll_delta", "pitch_delta", "yaw_delta"]:
            action.pop(key, None)

        new_transition[TransitionKey.ACTION] = action
        return new_transition

    def transform_features(
        self, features: dict
    ) -> dict:
        """
        转换特征定义：从增量键转换为带 arm 前缀的绝对末端执行器位姿键
        """
        from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature

        action_features = features.get(PipelineFeatureType.ACTION, {})
        arm = self.arm_namespace

        # 移除增量键
        for key in ["x_delta", "y_delta", "z_delta", "roll_delta", "pitch_delta", "yaw_delta", "hand_state"]:
            action_features.pop(key, None)

        # 添加带 arm 前缀的绝对末端执行器位姿键
        for key in [f"{arm}_ee_pos.x", f"{arm}_ee_pos.y", f"{arm}_ee_pos.z",
                    f"{arm}_ee_quat.x", f"{arm}_ee_quat.y", f"{arm}_ee_quat.z", f"{arm}_ee_quat.w"]:
            action_features[key] = PolicyFeature(type=FeatureType.ACTION, shape=(1,))

        # 添加 hand_state 特征
        action_features[f"{arm}_hand_state"] = PolicyFeature(type=FeatureType.ACTION, shape=(1,))

        features[PipelineFeatureType.ACTION] = action_features
        return features

    def reset(self) -> None:
        """重置内部状态"""
        self.reference_ee_pose = None
        self._initialized = False




@dataclass
@ProcessorStepRegistry.register("add_observation_ee_pose_to_action_with_arm_prefix")
class AddObservationEEPoseToActionWithArmPrefix(ProcessorStep):
    """
    将观测中的末端执行器位姿复制到动作中（带 arm 前缀版本）。

    用于 MiracleRobotROS2 的关节控制模式，记录发送命令时的实际 EE 位姿状态。

    观测中应包含以下字段（带 arm 前缀）：
        - {arm}_ee_pos.x/y/z: 末端执行器位置
        - {arm}_ee_quat.x/y/z/w: 末端执行器姿态

    动作中将添加相同的字段。

    Attributes:
        arm_namespace: 手臂命名空间，如 "right_arm"
    """

    arm_namespace: str = "right_arm"

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)

        if action is None or observation is None:
            return new_transition

        arm = self.arm_namespace
        ee_pose_keys = [
            f"{arm}_ee_pos.x", f"{arm}_ee_pos.y", f"{arm}_ee_pos.z",
            f"{arm}_ee_quat.x", f"{arm}_ee_quat.y", f"{arm}_ee_quat.z", f"{arm}_ee_quat.w"
        ]
        for key in ee_pose_keys:
            if key in observation:
                action[key] = observation[key]

        new_transition[TransitionKey.ACTION] = action
        return new_transition

    def transform_features(self, features: dict) -> dict:
        """添加带 arm 前缀的 EE 位姿特征到 action"""
        from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature

        action_features = features.get(PipelineFeatureType.ACTION, {})
        arm = self.arm_namespace

        for key in [f"{arm}_ee_pos.x", f"{arm}_ee_pos.y", f"{arm}_ee_pos.z",
                    f"{arm}_ee_quat.x", f"{arm}_ee_quat.y", f"{arm}_ee_quat.z", f"{arm}_ee_quat.w"]:
            action_features[key] = PolicyFeature(type=FeatureType.ACTION, shape=(1,))

        features[PipelineFeatureType.ACTION] = action_features
        return features


@dataclass
@ProcessorStepRegistry.register("sent_action_to_dataset")
class SentActionToDataset(RobotActionProcessorStep):
    """
    将 robot.send_action() 返回的 action 直接添加到数据集记录中。

    用于 robot_action_post_processor，在 send_action 之后调用。
    直接将返回的 action 字典中的所有键值对添加到 action_values 中。

    Attributes:
        motor_names: 关节名称列表（用于 transform_features）
    """

    motor_names: list[str] = field(
        default_factory=lambda: [f"right_arm_joint{i}" for i in range(1, 8)]
    )

    def action(self, action: dict) -> dict:
        """直接返回 action，不做修改"""
        return action if isinstance(action, dict) else {}

    def transform_features(self, features: dict) -> dict:
        """添加 control_joint 特征到 action"""
        from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature

        action_features = features.get(PipelineFeatureType.ACTION, {})
        for name in self.motor_names:
            action_features[f"{name}.pos"] = PolicyFeature(type=FeatureType.ACTION, shape=(1,))

        features[PipelineFeatureType.ACTION] = action_features
        return features


# 导出列表
__all__ = [
    "EEDeltaToAbsoluteWithArmPrefix",
    "AddObservationEEPoseToActionWithArmPrefix",
    "SentActionToDataset",
]
