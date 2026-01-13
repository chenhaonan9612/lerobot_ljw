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
class EEDeltaToAbsoluteWithArmPrefix(RobotActionProcessorStep):
    """
    从观测中获取末端执行器位姿（带 arm 前缀），将相对增量转换为绝对位姿。

    与 `EEDeltaToAbsoluteFromObservation` 类似，但使用带 arm_namespace 前缀的键名。
    例如：right_arm_ee_pos.x, right_arm_ee_quat.w 等。

    输入 action 特征:
        - x_delta, y_delta, z_delta: 位置增量（米）
        - roll_delta, pitch_delta, yaw_delta: 姿态增量（度）
        - gripper_delta: 夹爪增量

    输出 action 特征:
        - {arm}_ee_pos.x/y/z: 绝对位置（米）
        - {arm}_ee_quat.x/y/z/w: 绝对姿态（四元数）
        - gripper_delta: 夹爪增量（保留）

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
        delta_x = action.get("delta.pos.x", 0.0)
        delta_y = action.get("delta.pos.y", 0.0)
        delta_z = action.get("delta.pos.z", 0.0)
        delta_roll = action.get("delta.angle.roll", 0.0)
        delta_pitch = action.get("delta.angle.pitch", 0.0)
        delta_yaw = action.get("delta.angle.yaw", 0.0)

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

        new_transition.set(TransitionKey.ACTION, action)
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
        for key in ["x_delta", "y_delta", "z_delta", "roll_delta", "pitch_delta", "yaw_delta"]:
            action_features.pop(key, None)

        # 添加带 arm 前缀的绝对末端执行器位姿键
        for key in [f"{arm}_ee_pos.x", f"{arm}_ee_pos.y", f"{arm}_ee_pos.z",
                    f"{arm}_ee_quat.x", f"{arm}_ee_quat.y", f"{arm}_ee_quat.z", f"{arm}_ee_quat.w"]:
            action_features[key] = PolicyFeature(type=FeatureType.ACTION, shape=(1,))

        features[PipelineFeatureType.ACTION] = action_features
        return features

    def reset(self) -> None:
        """重置内部状态"""
        self.reference_ee_pose = None
        self._initialized = False


@dataclass
@ProcessorStepRegistry.register("ee_delta_to_absolute_from_observation")
class EEDeltaToAbsoluteFromObservation(RobotActionProcessorStep):
    """
    从观测中获取末端执行器位姿，将相对增量转换为绝对位姿。

    与 `EEDeltaToAbsolute` 不同，此处理器不需要运动学求解器。
    它直接从观测中读取末端执行器的当前位置和姿态（由 ROS2 提供）。

    这适用于通过 ROS2 控制的机器人，其中 EE 位姿通过话题（如 /right_arm/teleoperation/cur_pose）发布。

    支持两种模式：
    1. use_latched_reference=True: 参考位姿在首次启用时锁定，后续命令相对于该固定参考
    2. use_latched_reference=False: 参考位姿每步更新为当前机器人位姿

    观测中应包含以下字段：
        - ee_pos.x, ee_pos.y, ee_pos.z: 末端执行器位置（米）
        - ee_quat.w, ee_quat.x, ee_quat.y, ee_quat.z: 末端执行器姿态（四元数）

    动作中应包含以下字段（输入）：
        - delta.pos.x, delta.pos.y, delta.pos.z: 位置增量（米）
        - delta.angle.roll, delta.angle.pitch, delta.angle.yaw: 姿态增量（度）

    动作中将被设置为以下字段（输出）：
        - ee_pos.x, ee_pos.y, ee_pos.z: 绝对位置（米）
        - ee_quat.w, ee_quat.x, ee_quat.y, ee_quat.z: 绝对姿态（四元数）

    Attributes:
        use_latched_reference: 是否锁定参考位姿
        reference_ee_pose: 锁定的参考位姿 (xyz, wxyz)
        _initialized: 是否已初始化
    """

    use_latched_reference: bool = False
    reference_ee_pose: tuple[np.ndarray, np.ndarray] | None = field(default=None, init=False, repr=False)
    _initialized: bool = field(default=False, init=False, repr=False)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        处理 transition，将相对增量转换为绝对末端执行器位姿。

        Args:
            transition: 包含 action 和 observation 的 EnvTransition

        Returns:
            更新后的 transition，action 中包含绝对 EE 位姿
        """
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)

        if action is None or observation is None:
            return new_transition

        # 从 ROS2 观测中获取当前末端执行器位姿
        current_xyz = np.array([
            observation.get("ee_pos.x", 0.0),
            observation.get("ee_pos.y", 0.0),
            observation.get("ee_pos.z", 0.0),
        ])
        current_wxyz = np.array([
            observation.get("ee_quat.w", 1.0),
            observation.get("ee_quat.x", 0.0),
            observation.get("ee_quat.y", 0.0),
            observation.get("ee_quat.z", 0.0),
        ])

        # 确定参考位姿
        if self.use_latched_reference:
            if not self._initialized or self.reference_ee_pose is None:
                # 首次初始化，锁定当前位姿作为参考
                self.reference_ee_pose = (current_xyz.copy(), current_wxyz.copy())
                self._initialized = True
            ref_xyz, ref_wxyz = self.reference_ee_pose
        else:
            ref_xyz, ref_wxyz = current_xyz, current_wxyz

        # 从动作中获取增量（旋转以度为单位）
        delta_x = action.get("delta.pos.x", 0.0)
        delta_y = action.get("delta.pos.y", 0.0)
        delta_z = action.get("delta.pos.z", 0.0)
        delta_roll = action.get("delta.angle.roll", 0.0)  # 度
        delta_pitch = action.get("delta.angle.pitch", 0.0)  # 度
        delta_yaw = action.get("delta.angle.yaw", 0.0)  # 度

        # 应用平移增量
        new_xyz = ref_xyz + np.array([delta_x, delta_y, delta_z])

        # 应用旋转增量（将度转换为弧度）
        # current_wxyz 是 [w, x, y, z] 格式，需要转换为 [x, y, z, w] 格式供 scipy 使用
        current_xyzw = np.array([current_wxyz[1], current_wxyz[2], current_wxyz[3], current_wxyz[0]])
        current_rot = Rotation.from_quat(current_xyzw)
        delta_rot_euler = np.radians([delta_roll, delta_pitch, delta_yaw])
        delta_rot = Rotation.from_euler('xyz', delta_rot_euler)

        # 组合旋转：当前旋转 * 增量旋转
        new_rot = current_rot * delta_rot
        new_wxyz = new_rot.as_quat()  # 返回 [x, y, z, w]
        # 转换为 [w, x, y, z] 格式
        new_wxyz = np.array([new_wxyz[3], new_wxyz[0], new_wxyz[1], new_wxyz[2]])

        # 用绝对末端执行器位姿更新动作
        action["ee_pos.x"] = float(new_xyz[0])
        action["ee_pos.y"] = float(new_xyz[1])
        action["ee_pos.z"] = float(new_xyz[2])
        action["ee_quat.w"] = float(new_wxyz[0])
        action["ee_quat.x"] = float(new_wxyz[1])
        action["ee_quat.y"] = float(new_wxyz[2])
        action["ee_quat.z"] = float(new_wxyz[3])

        new_transition.set(TransitionKey.ACTION, action)
        return new_transition


@dataclass
@ProcessorStepRegistry.register("ee_pose_to_joints_for_recording")
class EEPoseToJointsForRecording(RobotActionProcessorStep):
    """
    将 EE 位姿命令转换为对应的关节位置，用于数据录制。

    在位姿控制模式下录制数据时：
    - Action 包含 EE 位姿命令（要发送给 ROS2）
    - 但为了完整记录数据，Action 还应包含该 EE 命令对应的关节位置

    此处理器使用 IK 求解器计算 EE 位姿命令对应的关节位置，
    将结果添加到 action 中。这样记录的 action 包含：
    - EE 位姿命令（用于推理时发送）
    - 对应的关节位置（用于训练或分析）

    动作中应包含以下字段（输入）：
        - ee_pos.x, ee_pos.y, ee_pos.z: 目标末端执行器位置
        - ee_quat.w, ee_quat.x, ee_quat.y, ee_quat.z: 目标末端执行器姿态
        - observation 中包含当前关节位置（作为 IK 初始值）

    动作中将添加以下字段（输出）：
        - joint_1.pos, joint_2.pos, ..., joint_6.pos: 对应的关节位置

    Attributes:
        kinematics: 运动学求解器（用于 IK）
        motor_names: 关节名称列表
        _last_successful_joints: 上次成功的 IK 解（内部状态）
    """

    kinematics: "PiperKinematics | None" = None
    motor_names: list[str] = field(
        default_factory=lambda: ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]
    )
    _last_successful_joints: np.ndarray | None = field(default=None, init=False, repr=False)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        处理 transition，使用 IK 计算 EE 位姿对应的关节位置。

        Args:
            transition: 包含 action 和 observation 的 EnvTransition

        Returns:
            更新后的 transition，action 中包含关节位置
        """
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)

        if action is None or observation is None:
            return new_transition

        if self.kinematics is None:
            # 如果没有 kinematics 求解器，跳过 IK 计算
            # 这种情况下 action 将只包含 EE 命令，不包含关节位置
            return new_transition

        # 从 action 中获取目标 EE 位姿
        target_xyz = np.array([
            action.get("ee_pos.x", 0.0),
            action.get("ee_pos.y", 0.0),
            action.get("ee_pos.z", 0.0),
        ])
        target_wxyz = np.array([
            action.get("ee_quat.w", 1.0),
            action.get("ee_quat.x", 0.0),
            action.get("ee_quat.y", 0.0),
            action.get("ee_quat.z", 0.0),
        ])

        # 从 observation 中获取当前关节位置（作为 IK 初始值）
        current_joints = np.array([
            observation.get(f"{name}.pos", 0.0) for name in self.motor_names
        ])

        # 选择初始猜测：优先使用上次成功的解
        if self._last_successful_joints is not None:
            initial_guess_6 = self._last_successful_joints
        else:
            initial_guess_6 = current_joints

        # 扩展到完整关节数组
        num_joints = self.kinematics.robot.joints.num_actuated_joints
        initial_guess = np.zeros(num_joints)
        initial_guess[:6] = initial_guess_6

        # 使用 IK 求解器计算目标关节位置
        try:
            new_joints_full = self.kinematics.get_joints_from_ee_pose(
                target_xyz,
                target_wxyz,
                initial_guess=initial_guess,
            )
            # 只取前 6 个关节（机械臂）
            new_joints = new_joints_full[:6]

            # 保存成功的解
            self._last_successful_joints = new_joints.copy()

            # 将计算出的关节位置添加到 action 中
            for i, name in enumerate(self.motor_names):
                action[f"{name}.pos"] = float(new_joints[i])

        except Exception as e:
            # IK 失败时，使用上次成功的解或当前关节位置
            import logging
            logging.warning(f"IK computation failed: {e}")
            if self._last_successful_joints is not None:
                new_joints = self._last_successful_joints
            else:
                new_joints = current_joints

            for i, name in enumerate(self.motor_names):
                action[f"{name}.pos"] = float(new_joints[i])

        # 保留 gripper 的值（如果 observation 中有）
        gripper_key = "gripper.pos"
        if gripper_key in observation:
            action[gripper_key] = observation[gripper_key]

        new_transition.set(TransitionKey.ACTION, action)
        return new_transition


@dataclass
@ProcessorStepRegistry.register("add_observation_ee_pose_to_action")
class AddObservationEEPoseToAction(ObservationProcessorStep):
    """
    将观测中的末端执行器位姿复制到动作中（仅用于记录状态）。

    注意：此处理器将当前观测中的 EE 位姿添加到动作中。
    这主要用于在关节控制模式下，记录发送命令时的实际 EE 位姿状态。

    观测中应包含以下字段：
        - ee_pos.x, ee_pos.y, ee_pos.z: 末端执行器位置
        - ee_quat.w, ee_quat.x, ee_quat.y, ee_quat.z: 末端执行器姿态

    动作中将添加以下字段：
        - ee_pos.x, ee_pos.y, ee_pos.z: 末端执行器位置
        - ee_quat.w, ee_quat.x, ee_quat.y, ee_quat.z: 末端执行器姿态
    """

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        处理 transition，将观测中的末端执行器位姿复制到动作中。

        Args:
            transition: 包含 action 和 observation 的 EnvTransition

        Returns:
            更新后的 transition，action 中包含 EE 位姿
        """
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)

        if action is None or observation is None:
            return new_transition

        # 将观测中的 EE 位姿复制到动作中
        ee_pose_keys = ["ee_pos.x", "ee_pos.y", "ee_pos.z",
                        "ee_quat.w", "ee_quat.x", "ee_quat.y", "ee_quat.z"]
        for key in ee_pose_keys:
            if key in observation:
                action[key] = observation[key]

        new_transition.set(TransitionKey.ACTION, action)
        return new_transition


@dataclass
@ProcessorStepRegistry.register("add_observation_ee_pose_to_action_with_arm_prefix")
class AddObservationEEPoseToActionWithArmPrefix(ObservationProcessorStep):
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

        new_transition.set(TransitionKey.ACTION, action)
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
    "EEDeltaToAbsoluteFromObservation",
    "EEPoseToJointsForRecording",
    "AddObservationEEPoseToAction",
    "AddObservationEEPoseToActionWithArmPrefix",
    "SentActionToDataset",
]
