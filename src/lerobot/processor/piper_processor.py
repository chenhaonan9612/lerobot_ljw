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
Piper 机械臂专用数据处理器

提供增量控制数据的转换 pipeline。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation as R

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor.core import RobotAction, RobotObservation
from lerobot.processor.pipeline import (
    ObservationProcessorStep,
    ProcessorStep,
    ProcessorStepRegistry,
    RobotActionProcessorStep,
    InfoProcessorStep
)
from lerobot.processor.core import EnvTransition, TransitionKey
from lerobot_robot_piper.motors import MOTOR_NAMES
from lerobot_robot_piper.motors.tables import PIPER_ZERO_POSE
from lerobot.motors.miracle.tables import MIRACLE_ZERO_POSE

# Lazy import for PiperKinematics (requires jax)
if TYPE_CHECKING:
    from lerobot.model.piper_kinematics import PiperKinematics


@dataclass
@ProcessorStepRegistry.register("delta_bounds_and_safety")
class DeltaBoundsAndSafety(RobotActionProcessorStep):
    """
    限制增量动作的最大步长，防止突然大幅度变化
    
    类似于 EEBoundsAndSafety，该步骤检查增量动作的大小，
    如果超过最大允许步长，则进行裁剪，确保机器人运动的平滑性和安全性。
    
    适用于关节空间增量和位姿空间增量。
    
    Attributes:
        max_joint_delta: 最大关节增量（弧度）
        max_translation_delta: 最大平移增量（米）
        max_rotation_delta: 最大旋转增量（度）
        max_gripper_delta: 最大夹爪增量（比例）
        _last_deltas: 存储上一次的增量值（用于检测突变）
    """
    
    max_joint_delta: float = 0.1  # 约 5.7 度
    max_translation_delta: float = 0.01  # 10mm
    max_rotation_delta: float = 1  #度
    max_gripper_delta: float = 0.1  # 10%
    _last_deltas: dict[str, float] = field(default_factory=dict, init=False, repr=False)
    
    def action(self, action: RobotAction) -> RobotAction:
        """
        对增量动作进行最大步长限制
        
        Args:
            action: 输入增量动作字典
            
        Returns:
            裁剪后的动作字典
        """
        if not isinstance(action, dict):
            return action
        
        clipped_action = dict(action)
        
        # 处理关节增量
        for i in range(1, 7):
            key = f"joint_{i}_delta"
            if key in clipped_action:
                value = float(clipped_action[key])
                clipped_value = np.clip(value, -self.max_joint_delta, self.max_joint_delta)
                
                # 检查与上次的差异
                if key in self._last_deltas:
                    delta_change = abs(clipped_value - self._last_deltas[key])
                    if delta_change > self.max_joint_delta:
                        # 如果变化过大，进行平滑过渡
                        direction = np.sign(clipped_value - self._last_deltas[key])
                        clipped_value = self._last_deltas[key] + direction * self.max_joint_delta
                
                clipped_action[key] = float(clipped_value)
                self._last_deltas[key] = clipped_value
        
        # 处理位姿平移增量
        for axis in ["x", "y", "z"]:
            key = f"{axis}_delta"
            if key in clipped_action:
                value = float(clipped_action[key])
                clipped_value = np.clip(value, -self.max_translation_delta, self.max_translation_delta)
                
                if key in self._last_deltas:
                    delta_change = abs(clipped_value - self._last_deltas[key])
                    if delta_change > self.max_translation_delta:
                        direction = np.sign(clipped_value - self._last_deltas[key])
                        clipped_value = self._last_deltas[key] + direction * self.max_translation_delta
                
                clipped_action[key] = float(clipped_value)
                self._last_deltas[key] = clipped_value
        
        # 处理位姿旋转增量
        for axis in ["roll", "pitch", "yaw"]:
            key = f"{axis}_delta"
            if key in clipped_action:
                value = float(clipped_action[key])
                clipped_value = np.clip(value, -self.max_rotation_delta, self.max_rotation_delta)
                
                if key in self._last_deltas:
                    delta_change = abs(clipped_value - self._last_deltas[key])
                    if delta_change > self.max_rotation_delta:
                        direction = np.sign(clipped_value - self._last_deltas[key])
                        clipped_value = self._last_deltas[key] + direction * self.max_rotation_delta
                
                clipped_action[key] = float(clipped_value)
                self._last_deltas[key] = clipped_value
        
        # 处理夹爪增量
        if "gripper_delta" in clipped_action:
            value = float(clipped_action["gripper_delta"])
            clipped_value = np.clip(value, -self.max_gripper_delta, self.max_gripper_delta)
            
            if "gripper_delta" in self._last_deltas:
                delta_change = abs(clipped_value - self._last_deltas["gripper_delta"])
                if delta_change > self.max_gripper_delta:
                    direction = np.sign(clipped_value - self._last_deltas["gripper_delta"])
                    clipped_value = self._last_deltas["gripper_delta"] + direction * self.max_gripper_delta
            
            clipped_action["gripper_delta"] = float(clipped_value)
            self._last_deltas["gripper_delta"] = clipped_value
        
        return clipped_action
    
    def reset(self) -> None:
        """重置内部状态"""
        self._last_deltas = {}
    
    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """特征转换（步长限制不改变特征定义）"""
        return features
    
    def get_config(self) -> dict[str, Any]:
        """返回配置"""
        return {
            "max_joint_delta": self.max_joint_delta,
            "max_translation_delta": self.max_translation_delta,
            "max_rotation_delta": self.max_rotation_delta,
            "max_gripper_delta": self.max_gripper_delta,
        }


@dataclass
@ProcessorStepRegistry.register("ee_delta_to_absolute")
class EEDeltaToAbsolute(ProcessorStep):
    """
    将相对的末端执行器增量转换为绝对的末端执行器位姿,旋转姿态也由度转换为弧度
    
    该处理器接收相对增量（x_delta, y_delta, z_delta, roll_delta, pitch_delta, yaw_delta）,
    并将其转换为绝对的末端执行器位姿（ee.x, ee.y, ee.z, ee.roll, ee.pitch, ee.yaw）。
    
    支持两种模式：
    1. use_latched_reference=True: 参考位姿在首次启用时锁定，后续命令相对于该固定参考
    2. use_latched_reference=False: 参考位姿每步更新为当前机器人位姿
    
    Attributes:
        kinematics: 运动学求解器
        motor_names: 关节名称列表
        use_latched_reference: 是否锁定参考位姿
        reference_ee_pose: 锁定的参考位姿 [xyz, wxyz]
        _initialized: 是否已初始化
    """
    
    kinematics: PiperKinematics | None = None
    motor_names: list[str] = field(default_factory=lambda: MOTOR_NAMES)
    use_latched_reference: bool = False
    reference_ee_pose: tuple[np.ndarray, np.ndarray] | None = field(default=None, init=False, repr=False)
    _initialized: bool = field(default=False, init=False, repr=False)
    
    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        处理 transition，将相对增量转换为绝对末端执行器位姿
        
        Args:
            transition: 包含 action 和 observation 的 EnvTransition
            
        Returns:
            更新后的 transition
        """
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)
        
        if action is None or observation is None:
            return new_transition
        
        if self.kinematics is None:
            raise ValueError("需要提供运动学求解器")
        
        # 提取当前关节角度
        current_joints = np.zeros(self.kinematics.robot.joints.num_actuated_joints)
        current_joints[:6] = np.array([
            observation.get(f"{name}.pos", 0.0) for name in self.motor_names
        ])
        
        # 计算当前末端执行器位姿（FK）
        current_xyz, current_wxyz = self.kinematics.get_ee_pose_from_joints(current_joints)
        
        # 确定参考位姿
        if self.use_latched_reference:
            if not self._initialized or self.reference_ee_pose is None:
                # 首次初始化，锁定当前位姿作为参考
                self.reference_ee_pose = (current_xyz.copy(), current_wxyz.copy())
                self._initialized = True
            current_position, ref_wxyz = self.reference_ee_pose
        else:
            # 每步使用当前位姿作为参考
            current_position, ref_wxyz = current_xyz, current_wxyz
        
        # 提取增量
        delta_xyz_local = np.array([
            action.get("x_delta", 0.0),
            action.get("y_delta", 0.0),
            action.get("z_delta", 0.0),
        ])
        delta_rpy_local = np.array([
            action.get("roll_delta", 0.0),
            action.get("pitch_delta", 0.0),
            action.get("yaw_delta", 0.0),
        ])
        
        # 调试日志
        import logging
        logger = logging.getLogger(__name__)
        if np.any(delta_xyz_local) or np.any(delta_rpy_local):
            logger.debug(f"[EEDeltaToAbsolute] 输入增量: xyz={delta_xyz_local}, rpy={delta_rpy_local}")
            logger.debug(f"[EEDeltaToAbsolute] 当前位姿: xyz={current_xyz}, wxyz={current_wxyz}")
        
        # If there is any input, update inverse kinematics
        if np.any(delta_xyz_local) or np.any(delta_rpy_local):
            # 将参考姿态转换为旋转矩阵
            ref_quat_xyzw = np.array([ref_wxyz[1], ref_wxyz[2], ref_wxyz[3], ref_wxyz[0]])
            current_orientation = R.from_quat(ref_quat_xyzw)
            
            # Calculate new pose (based on end coordinate system)
            R_local = R.from_euler('xyz', delta_rpy_local, degrees=True)
            new_orientation = current_orientation * R_local

            # 将局部平移增量转换到世界坐标系
            delta_xyz_world = current_orientation.apply(delta_xyz_local)
            
            # 计算新位置
            new_position = current_position + delta_xyz_world
            
            new_rpy = new_orientation.as_euler('xyz', degrees=False)
            logger.debug(f"[EEDeltaToAbsolute] 新位姿: xyz={new_position}, rpy_deg={np.degrees(new_rpy)}")
        else:
            # 没有输入，保持当前位姿
            new_position = current_position
            ref_quat_xyzw = np.array([ref_wxyz[1], ref_wxyz[2], ref_wxyz[3], ref_wxyz[0]])
            new_rpy = R.from_quat(ref_quat_xyzw).as_euler('xyz', degrees=False)
        # # 计算新姿态（局部旋转增量）
        # delta_rotation_local = R.from_euler('xyz', delta_rpy_local, degrees=False)
        # new_rotation = ref_rotation * delta_rotation_local
        
        # # 转换为欧拉角
        # new_rpy = new_rotation.as_euler('xyz', degrees=False)

        # 更新动作字典
        updated_action = dict(action)
        updated_action["ee.x"] = float(new_position[0])
        updated_action["ee.y"] = float(new_position[1])
        updated_action["ee.z"] = float(new_position[2])
        updated_action["ee.roll"] = float(new_rpy[0])
        updated_action["ee.pitch"] = float(new_rpy[1])
        updated_action["ee.yaw"] = float(new_rpy[2])

        # 处理夹爪
        current_gripper = observation.get("gripper.pos", 0.0)
        gripper_delta = action.get("gripper_delta", 0.0)
        new_gripper = np.clip(current_gripper + gripper_delta, 0.0, 1.0)
        updated_action["ee.gripper"] = float(new_gripper)
        
        # 移除原始增量键
        for key in ["x_delta", "y_delta", "z_delta", "roll_delta", "pitch_delta", "yaw_delta", "gripper_delta"]:
            updated_action.pop(key, None)
        
        # 返回更新后的 transition
        return EnvTransition(
            observation=new_transition.get(TransitionKey.OBSERVATION),
            action=updated_action,
            reward=new_transition.get(TransitionKey.REWARD),
            done=new_transition.get(TransitionKey.DONE),
            truncated=new_transition.get(TransitionKey.TRUNCATED),
            info=new_transition.get(TransitionKey.INFO),
            complementary_data=new_transition.get(TransitionKey.COMPLEMENTARY_DATA),
        )

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        转换特征定义：从增量键转换为绝对末端执行器位姿键
        """
        action_features = features.get(PipelineFeatureType.ACTION, {})
        
        # 移除增量键
        for key in ["x_delta", "y_delta", "z_delta", "roll_delta", "pitch_delta", "yaw_delta", "gripper_delta"]:
            action_features.pop(key, None)
        
        # 添加绝对末端执行器位姿键
        for key in ["ee.x", "ee.y", "ee.z", "ee.roll", "ee.pitch", "ee.yaw", "ee.gripper"]:
            action_features[key] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )
        
        features[PipelineFeatureType.ACTION] = action_features
        return features
    
    def get_config(self) -> dict[str, Any]:
        """返回配置"""
        return {
            "motor_names": self.motor_names,
            "use_latched_reference": self.use_latched_reference,
        }

    def reset(self) -> None:
        self.reference_ee_pose = None
        self._initialized = False


@dataclass
@ProcessorStepRegistry.register("joint_delta_to_absolute")
class JointDeltaToAbsolute(ProcessorStep):
    """
    将关节空间增量转换为绝对关节角度

    输入: {joint_1_delta, ..., joint_6_delta, gripper_delta} + robot_observation
    输出: {joint_1.pos, ..., joint_6.pos, gripper.pos}

    Attributes:
        motor_names: 电机名称列表
        max_delta: 最大增量限制（弧度，安全保护）
        joint_limits: 关节限位字典
        gripper_input_key: gripper 增量的输入键名（默认为 "gripper_delta"）
    """

    motor_names: list[str] = field(default_factory=lambda: [
        "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"
    ])
    max_delta: float = 0.1
    joint_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    gripper_input_key: str = "gripper_delta"
    
    def __call__(self, transition: "EnvTransition") -> "EnvTransition":
        """
        处理 transition，从观测中获取当前关节位置，并将增量转换为绝对值
        
        Args:
            transition: 包含 action 和 observation 的 EnvTransition
            
        Returns:
            更新后的 transition
        """

        self._current_transition = transition.copy()
        new_transition = self._current_transition
        # 从 transition 中获取 action 和 observation
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)
        
        if action is None or observation is None:
            return new_transition
        
        # 调用原有的 action 方法，但传入 observation
        updated_action = self._process_action(action, observation)
        
        # 返回更新后的 transition
        return EnvTransition(
            observation=new_transition.get(TransitionKey.OBSERVATION),
            action=updated_action,
            reward=new_transition.get(TransitionKey.REWARD),
            done=new_transition.get(TransitionKey.DONE),
            truncated=new_transition.get(TransitionKey.TRUNCATED),
            info=new_transition.get(TransitionKey.INFO),
            complementary_data=new_transition.get(TransitionKey.COMPLEMENTARY_DATA),
        )

    def _process_action(self, action: RobotAction, observation: RobotObservation) -> RobotAction:
        """
        将增量转换为绝对值

        Args:
            action: 增量动作字典
            observation: 当前机器人观测

        Returns:
            绝对动作字典
        """
        if not isinstance(action, dict):
            return action

        absolute_action = {}

        for motor_name in self.motor_names:
            # 获取当前值
            current_pos = observation.get(f"{motor_name}.pos", 0.0)

            # 获取增量：gripper 使用 gripper_input_key，其他使用 {motor_name}_delta
            if "gripper" in motor_name:
                delta = action.get(self.gripper_input_key, 0.0)
            else:
                delta = action.get(f"{motor_name}_delta", 0.0)
            
            # 限制增量大小
            # delta = np.clip(delta, -self.max_delta, self.max_delta)
            
            # 计算目标位置
            target_pos = current_pos + delta
            
            # 应用关节限位
            if motor_name in self.joint_limits:
                min_limit, max_limit = self.joint_limits[motor_name]
                target_pos = np.clip(target_pos, min_limit, max_limit)
            
            absolute_action[f"{motor_name}.pos"] = float(target_pos)
        
        return absolute_action
    
    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        转换特征定义：从增量键转换为位置键
        """
        action_features = features.get(PipelineFeatureType.ACTION, {})

        # 移除增量键：gripper 使用 gripper_input_key，其他使用 {motor_name}_delta
        for motor_name in self.motor_names:
            if "gripper" in motor_name:
                action_features.pop(self.gripper_input_key, None)
            else:
                action_features.pop(f"{motor_name}_delta", None)

        # 添加位置键
        for motor_name in self.motor_names:
            action_features[f"{motor_name}.pos"] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )

        features[PipelineFeatureType.ACTION] = action_features
        return features
    
    def get_config(self) -> dict[str, Any]:
        """返回配置"""
        return {
            "motor_names": self.motor_names,
            "max_delta": self.max_delta,
            "joint_limits": self.joint_limits,
        }


@dataclass
@ProcessorStepRegistry.register("pose_delta_to_joints")
class PoseDeltaToJoints(RobotActionProcessorStep):
    """
    TODO:这个方法没有经过验证，暂时不要使用
    将位姿空间增量转换为绝对关节角度（通过 IK）
    
    输入: {delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw, gripper_delta} + robot_observation
    输出: {joint_1.pos, ..., joint_6.pos, gripper.pos}
    
    位姿增量在局部坐标系（末端执行器坐标系）中定义。
    
    Attributes:
        kinematics: 运动学求解器
        motor_names: 关节名称列表（不包括夹爪）
        max_translation_delta: 最大平移增量（米）
        max_rotation_delta: 最大旋转增量（弧度）
        joint_limits: 关节限位字典
        robot_observation: 当前机器人观测
    """
    
    kinematics: PiperKinematics | None = None
    motor_names: list[str] = field(default_factory=lambda: MOTOR_NAMES)
    max_translation_delta: float = 0.01  # 10mm
    max_rotation_delta: float = 0.1  # 约 5.7 度
    joint_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    
    def __call__(self, transition: "EnvTransition") -> "EnvTransition":
        """
        处理 transition，从观测中获取当前关节位置，并将位姿增量转换为绝对关节角度
        
        Args:
            transition: 包含 action 和 observation 的 EnvTransition
            
        Returns:
            更新后的 transition
        """
        from lerobot.processor.core import EnvTransition
        
        # 从 transition 中获取 action 和 observation
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)
        
        if action is None or observation is None:
            return new_transition
        
        # 调用原有的 action 方法，但传入 observation
        updated_action = self._process_action(action, observation)
        
        # 返回更新后的 transition
        return EnvTransition(
            observation=new_transition.get(TransitionKey.OBSERVATION),
            action=updated_action,
            reward=new_transition.get(TransitionKey.REWARD),
            done=new_transition.get(TransitionKey.DONE),
            truncated=new_transition.get(TransitionKey.TRUNCATED),
            info=new_transition.get(TransitionKey.INFO),
            complementary_data=new_transition.get(TransitionKey.COMPLEMENTARY_DATA),
        )
    
    def _process_action(self, action: RobotAction, observation: RobotObservation) -> RobotAction:
        """
        将位姿增量转换为绝对关节角度
        
        Args:
            action: 位姿增量动作字典
            observation: 当前机器人观测
            
        Returns:
            绝对动作字典
        """
        if not isinstance(action, dict):
            return action
        
        if self.kinematics is None:
            raise ValueError("位姿模式需要提供运动学求解器")
        
        # 提取当前关节角度
        current_joints = np.zeros(self.kinematic.robot.joints.num_actuated_joints)
        current_joints[:6] = np.array([
            observation.get(f"{name}.pos", 0.0) for name in self.motor_names
        ])
        
        # 计算当前末端执行器位姿（FK）
        current_xyz, current_wxyz = self.kinematics.get_ee_pose_from_joints(current_joints)
        current_quat_xyzw = np.array([current_wxyz[1], current_wxyz[2], current_wxyz[3], current_wxyz[0]])
        current_rotation = R.from_quat(current_quat_xyzw)
        
        # 提取位姿增量（局部坐标系）
        delta_xyz_local = np.array([
            action.get("delta_x", 0.0),
            action.get("delta_y", 0.0),
            action.get("delta_z", 0.0),
        ])
        delta_rpy_local = np.array([
            action.get("delta_roll", 0.0),
            action.get("delta_pitch", 0.0),
            action.get("delta_yaw", 0.0),
        ])
        
        # 限制增量大小
        delta_xyz_local = np.clip(delta_xyz_local, -self.max_translation_delta, self.max_translation_delta)
        delta_rpy_local = np.clip(delta_rpy_local, -self.max_rotation_delta, self.max_rotation_delta)
        
        # 将局部平移增量转换到世界坐标系
        delta_xyz_world = current_rotation.apply(delta_xyz_local)
        
        # 计算新位置
        new_xyz = current_xyz + delta_xyz_world
        
        # 计算新姿态（局部旋转增量）
        delta_rotation_local = R.from_euler('xyz', delta_rpy_local, degrees=False)
        new_rotation = current_rotation * delta_rotation_local
        
        # 转换为四元数 wxyz
        new_quat_xyzw = new_rotation.as_quat()
        new_wxyz = np.array([new_quat_xyzw[3], new_quat_xyzw[0], new_quat_xyzw[1], new_quat_xyzw[2]])
        
        # 求解 IK
        try:
            new_joints = self.kinematics.get_joints_from_ee_pose(
                new_xyz,
                new_wxyz,
                initial_guess=current_joints,
            )
            
            # 应用关节限位
            for i, motor_name in enumerate(self.motor_names):
                if motor_name in self.joint_limits:
                    min_limit, max_limit = self.joint_limits[motor_name]
                    new_joints[i] = np.clip(new_joints[i], min_limit, max_limit)
            
        except Exception as e:
            # IK 失败，保持当前关节角度
            print(f"IK 求解失败: {e}，保持当前关节角度")
            new_joints = current_joints
        
        # 构建动作字典
        absolute_action = {f"{name}.pos": float(new_joints[i]) for i, name in enumerate(self.motor_names)}
        
        # 处理夹爪
        current_gripper = observation.get("gripper.pos", 0.0)
        gripper_delta = action.get("gripper_delta", 0.0)
        new_gripper = np.clip(current_gripper + gripper_delta, 0.0, 1.0)
        absolute_action["gripper.pos"] = float(new_gripper)
        
        return absolute_action
    
    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        转换特征定义：从位姿增量键转换为位置键
        """
        action_features = features.get(PipelineFeatureType.ACTION, {})
        
        # 移除增量键
        for key in ["delta_x", "delta_y", "delta_z", "delta_roll", "delta_pitch", "delta_yaw", "gripper_delta"]:
            action_features.pop(key, None)
        
        # 添加位置键
        for motor_name in self.motor_names:
            action_features[f"{motor_name}.pos"] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )
        action_features["gripper.pos"] = PolicyFeature(
            type=FeatureType.ACTION, shape=(1,)
        )
        
        features[PipelineFeatureType.ACTION] = action_features
        return features
    
    def get_config(self) -> dict[str, Any]:
        """返回配置"""
        return {
            "motor_names": self.motor_names,
            "max_translation_delta": self.max_translation_delta,
            "max_rotation_delta": self.max_rotation_delta,
            "joint_limits": self.joint_limits,
        }


@dataclass
@ProcessorStepRegistry.register("ik_ee_to_joints")
class InverseKinematicsEEToJoints(ProcessorStep):
    """
    将绝对的末端执行器位姿转换为关节角度（通过 IK）
    
    输入: {ee.x, ee.y, ee.z, ee.roll, ee.pitch, ee.yaw, ee.gripper} + robot_observation
    输出: {joint_1.pos, ..., joint_6.pos, gripper.pos}
    
    Attributes:
        kinematics: 运动学求解器
        motor_names: 关节名称列表（不包括夹爪）
        joint_limits: 关节限位字典
        _last_successful_joints: 上次成功的 IK 解（内部状态）
    """
    
    kinematics: PiperKinematics | None = None
    motor_names: list[str] = field(default_factory=lambda: MOTOR_NAMES)
    joint_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    _last_successful_joints: np.ndarray | None = field(default=None, init=False, repr=False)
    
    def __call__(self, transition: EnvTransition) -> EnvTransition:
        """
        处理 transition，将绝对末端执行器位姿转换为关节角度
        
        Args:
            transition: 包含 action 和 observation 的 EnvTransition
            
        Returns:
            更新后的 transition
        """
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)
        
        if action is None or observation is None:
            return new_transition
        
        if self.kinematics is None:
            raise ValueError("需要提供运动学求解器")
        
        # 提取目标末端执行器位姿
        target_xyz = np.array([
            action.get("ee.x", 0.0),
            action.get("ee.y", 0.0),
            action.get("ee.z", 0.0),
        ])
        target_rpy = np.array([
            action.get("ee.roll", 0.0),
            action.get("ee.pitch", 0.0),
            action.get("ee.yaw", 0.0),
        ])
        
        # 转换为四元数 wxyz
        target_rotation = R.from_euler('xyz', target_rpy, degrees=False)
        target_quat_xyzw = target_rotation.as_quat()
        target_wxyz = np.array([target_quat_xyzw[3], target_quat_xyzw[0], target_quat_xyzw[1], target_quat_xyzw[2]])
        
        # 提取当前关节角度
        current_joints = np.array([
            observation.get(f"{name}.pos", 0.0) for name in self.motor_names
        ])
        
        # 选择初始猜测：优先使用上次成功的解（类似旧代码的 self.joint_angles）
        if self._last_successful_joints is not None:
            initial_guess_6 = self._last_successful_joints
        else:
            initial_guess_6 = current_joints
        
        # 扩展到完整关节数组（Piper 有 8 个执行器关节：6 个臂 + 2 个夹爪）
        num_joints = self.kinematics.robot.joints.num_actuated_joints
        initial_guess = np.zeros(num_joints)
        initial_guess[:6] = initial_guess_6
        
        # 求解 IK
        import logging
        logger = logging.getLogger(__name__)
        logger.debug(f"[IK] 目标位姿: xyz={target_xyz}, wxyz={target_wxyz}")
        logger.debug(f"[IK] 目标欧拉角 (度): {np.degrees(target_rpy)}")
        logger.debug(f"[IK] 初始猜测 6DOF (度): {np.degrees(initial_guess_6)}")
        logger.debug(f"[IK] 初始猜测 {num_joints}DOF (度): {np.degrees(initial_guess)}")
        logger.debug(f"[IK] 当前观测 (度): {np.degrees(current_joints)}")
        
        try:
            logger.debug(f"[IK] 开始求解...")
            new_joints_full = self.kinematics.get_joints_from_ee_pose(
                target_xyz,
                target_wxyz,
                initial_guess=initial_guess,
            )
            
            # 只取前 6 个关节（机械臂）
            new_joints = new_joints_full[:6]
            
            # logger.info(f"[IK] ✓ 求解成功: 关节角度 (度) = {np.degrees(new_joints)}")
            
            # 验证 FK（使用完整关节数组）
            verify_xyz, verify_wxyz = self.kinematics.get_ee_pose_from_joints(new_joints_full)
            pos_error = np.linalg.norm(verify_xyz - target_xyz)
            logger.debug(f"[IK] FK 验证: 位置误差 = {pos_error*1000:.2f}mm")
            
            # 应用关节限位
            for i, motor_name in enumerate(self.motor_names):
                if motor_name in self.joint_limits:
                    min_limit, max_limit = self.joint_limits[motor_name]
                    new_joints[i] = np.clip(new_joints[i], min_limit, max_limit)
            
            # ⭐ 关键：保存成功的解（模拟旧代码的 self.joint_angles 更新）
            self._last_successful_joints = new_joints.copy()
            
        except Exception as e:
            # IK 失败，使用上次成功的解或当前观测
            import traceback
            logger.error(f"[IK] ✗ 求解失败: {type(e).__name__}: {str(e)}")
            logger.debug(f"[IK] 异常详情:\n{traceback.format_exc()}")
            
            if self._last_successful_joints is not None:
                logger.warning(f"[IK] 使用上次成功的解: {np.degrees(self._last_successful_joints)}")
                new_joints = self._last_successful_joints
            else:
                logger.warning(f"[IK] 使用当前观测: {np.degrees(current_joints)}")
                new_joints = current_joints
        
        # 构建动作字典
        updated_action = {f"{name}.pos": float(new_joints[i]) for i, name in enumerate(self.motor_names)}
        
        # 处理夹爪
        updated_action["gripper.pos"] = action.get("ee.gripper", 0.0)
        
        #把之前的末端的action也保留
        updated_action.update(action)

        # 返回更新后的 transition
        return EnvTransition(
            observation=new_transition.get(TransitionKey.OBSERVATION),
            action=updated_action,
            reward=new_transition.get(TransitionKey.REWARD),
            done=new_transition.get(TransitionKey.DONE),
            truncated=new_transition.get(TransitionKey.TRUNCATED),
            info=new_transition.get(TransitionKey.INFO),
            complementary_data=new_transition.get(TransitionKey.COMPLEMENTARY_DATA),
        )
    
    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        转换特征定义：从末端执行器位姿键转换为关节位置键
        """
        action_features = features.get(PipelineFeatureType.ACTION, {})
        
        # # 移除末端执行器位姿键
        # for key in ["ee.x", "ee.y", "ee.z", "ee.roll", "ee.pitch", "ee.yaw", "ee.gripper"]:
        #     action_features.pop(key, None)
        
        # 添加关节位置键
        for motor_name in self.motor_names:
            action_features[f"{motor_name}.pos"] = PolicyFeature(
                type=FeatureType.ACTION, shape=(1,)
            )
        action_features["gripper.pos"] = PolicyFeature(
            type=FeatureType.ACTION, shape=(1,)
        )
        
        features[PipelineFeatureType.ACTION] = action_features
        return features
    
    def reset(self) -> None:
        """重置内部状态"""
        self._last_successful_joints = None
    
    def get_config(self) -> dict[str, Any]:
        """返回配置"""
        return {
            "motor_names": self.motor_names,
            "joint_limits": self.joint_limits,
        }


@dataclass
@ProcessorStepRegistry.register("forward_kinematics_joints_to_ee")
class ForwardKinematicsJointsToEE(ObservationProcessorStep):
    """
    添加末端执行器位姿到观测
    
    从关节角度计算末端执行器的 xyz_rpy 和 xyz_wxyz 位姿。
    
    Attributes:
        kinematics: 运动学求解器
        motor_names: 关节名称列表（不包括夹爪）
    """
    
    kinematics: PiperKinematics | None = None
    motor_names: list[str] = field(default_factory=lambda: MOTOR_NAMES)
    
    def observation(self, observation: RobotObservation) -> RobotObservation:
        """
        添加末端执行器位姿到观测
        
        Args:
            observation: 输入观测字典
            
        Returns:
            包含位姿信息的观测字典
        """
        if not isinstance(observation, dict):
            return observation
        
        if self.kinematics is None:
            raise ValueError("需要提供运动学求解器")

        joint_angles = np.zeros(self.kinematics.robot.joints.num_actuated_joints)
        # 提取关节角度
        
        joint_angles[:6] = np.array([observation.get(f"{name}.pos", 0.0) for name in self.motor_names])
        
        # 计算正运动学
        xyz, wxyz = self.kinematics.get_ee_pose_from_joints(joint_angles)
        
        # 转换四元数到 RPY
        quat_xyzw = np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])  # wxyz -> xyzw
        rpy = R.from_quat(quat_xyzw).as_euler('xyz', degrees=False)
        
        # 获取夹爪值
        gripper = observation.get("gripper.pos", 0.0)
        
        # 添加位姿信息到观测（展开为单独的标量）
        observation_with_pose = dict(observation)
        
        # xyz_rpy: x, y, z, roll, pitch, yaw, gripper
        observation_with_pose["ee.pos_x"] = float(xyz[0])
        observation_with_pose["ee.pos_y"] = float(xyz[1])
        observation_with_pose["ee.pos_z"] = float(xyz[2])
        observation_with_pose["ee.rot_roll"] = float(rpy[0])
        observation_with_pose["ee.rot_pitch"] = float(rpy[1])
        observation_with_pose["ee.rot_yaw"] = float(rpy[2])
        observation_with_pose["ee.gripper"] = float(gripper)
        
        # xyz_wxyz: x, y, z, qw, qx, qy, qz, gripper
        observation_with_pose["ee.quat_pos_x"] = float(xyz[0])
        observation_with_pose["ee.quat_pos_y"] = float(xyz[1])
        observation_with_pose["ee.quat_pos_z"] = float(xyz[2])
        observation_with_pose["ee.quat_w"] = float(wxyz[0])
        observation_with_pose["ee.quat_x"] = float(wxyz[1])
        observation_with_pose["ee.quat_y"] = float(wxyz[2])
        observation_with_pose["ee.quat_z"] = float(wxyz[3])
        observation_with_pose["ee.quat_gripper"] = float(gripper)
        
        return observation_with_pose
    
    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        """
        添加位姿特征到观测
        """
        obs_features = features.get(PipelineFeatureType.OBSERVATION, {})
        
        # 添加 xyz_rpy 特征（展开为单独的标量）
        obs_features["ee.pos_x"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.pos_y"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.pos_z"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.rot_roll"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.rot_pitch"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.rot_yaw"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.gripper"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        
        # 添加 xyz_wxyz 特征（展开为单独的标量）
        obs_features["ee.quat_pos_x"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.quat_pos_y"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.quat_pos_z"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.quat_w"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.quat_x"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.quat_y"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.quat_z"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        obs_features["ee.quat_gripper"] = PolicyFeature(type=FeatureType.STATE, shape=(1,))
        
        features[PipelineFeatureType.OBSERVATION] = obs_features
        return features
    
    def get_config(self) -> dict[str, Any]:
        """返回配置"""
        return {
            "motor_names": self.motor_names,
        }

@ProcessorStepRegistry.register("robot_info_processor_step")
@dataclass
class RobotInfoProcessorStep(InfoProcessorStep):
    """
    Processor step that extracts info from pipeline and calls robot's hook method.
    
    This step should be placed in the robot_action_processor pipeline (before robot.send_action).
    It extracts the 'info' field from the transition and calls robot.process_info_before_action(info).
    
    Attributes:
        robot: The robot instance whose process_info_before_action method will be called.
    
    Example:
        ```python
        from lerobot.processor import RobotProcessorPipeline, RobotInfoProcessorStep
        from lerobot.robots import make_robot_from_config
        
        robot = make_robot_from_config(robot_config)
        
        robot_action_processor = RobotProcessorPipeline[
            tuple[RobotAction, RobotObservation], RobotAction
        ](
            steps=[
                RobotInfoProcessorStep(robot=robot),  # 处理 info
                # ... 其他处理步骤
            ],
            to_transition=robot_action_observation_to_transition,
            to_output=transition_to_robot_action,
        )
        ```
    
    Note:
        - This step does not modify the transition, it only triggers a side effect on the robot.
        - The robot's process_info_before_action method should be non-blocking and fast.
        - If no info is present in the transition, None will be passed to the hook method.
    """
    
    robot: Any = field(default=None, repr=False)
    
    def __post_init__(self):
        """Validate that robot is provided."""
        if self.robot is None:
            raise ValueError(
                "RobotInfoProcessorStep requires a robot instance. "
                "Please provide robot=your_robot_instance when creating this step."
            )
    
    def info(self, info: dict) -> dict[str, Any]:
        """
        Extract info and call robot's hook method.
        
        Args:
            info: The environment info data.
        
        Returns:
            The same transition unchanged (this step only triggers side effects).
        """

        # 调用 robot 的钩子方法
        if hasattr(self.robot, 'process_info_before_action'):
            self.robot.process_info_before_action(info)
        
        # 返回未修改的 transition
        return info
    
    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features


@dataclass
@ProcessorStepRegistry.register("pose_delta_to_reverse_observation_local")
class PoseDeltaToReverseObservationLocalProcessorStep(ProcessorStep):
    pose_names: list[str] = field(default_factory=lambda: [
        "pos_x", "pos_y", "pos_z", "rot_roll", "rot_pitch", "rot_yaw", "gripper"
    ])
    max_translation_delta: float = 0.01
    max_rotation_delta: float = 5.0
    max_gripper_delta: float = 0.25
    position_tolerance: float = 0.002
    rotation_tolerance_deg: float = 0.5
    gripper_tolerance: float = 0.02
    settle_steps: int = 5
    teleop: Any = field(default=None, repr=False)
    zero_pose: list[float] = field(default_factory=lambda: PIPER_ZERO_POSE.copy())

    _go_home_active: bool = field(default=False, init=False, repr=False)
    _within_tol_steps: int = field(default=0, init=False, repr=False)

    def __call__(self, transition: "EnvTransition") -> "EnvTransition":
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        info = dict(new_transition.get(TransitionKey.INFO) or {})
        action = new_transition.get(TransitionKey.ACTION)
        observation = new_transition.get(TransitionKey.OBSERVATION)

        if info.get("go_home_triggered", False):
            self._go_home_active = True

        updated_action = action

        if self._go_home_active:
            if action is None or observation is None:
                return new_transition

            if self._is_at_goal(observation):
                self._go_home_active = False
                self._within_tol_steps = 0
                self._clear_go_home_flag(info)
                updated_action = self._zero_deltas(action)
            else:
                updated_action = self._process_action(action, observation)

        return EnvTransition(
            observation=new_transition.get(TransitionKey.OBSERVATION),
            action=updated_action,
            reward=new_transition.get(TransitionKey.REWARD),
            done=new_transition.get(TransitionKey.DONE),
            truncated=new_transition.get(TransitionKey.TRUNCATED),
            info=info,
            complementary_data=new_transition.get(TransitionKey.COMPLEMENTARY_DATA),
        )

    def reset(self) -> None:
        self._go_home_active = False
        self._within_tol_steps = 0

    def _zero_deltas(self, action: RobotAction) -> RobotAction:
        if not isinstance(action, dict):
            return action

        updated_action = dict(action)
        for key in [
            "x_delta",
            "y_delta",
            "z_delta",
            "roll_delta",
            "pitch_delta",
            "yaw_delta",
            "gripper_delta",
        ]:
            updated_action[key] = 0.0
        return updated_action

    def _clear_go_home_flag(self, info: dict[str, Any]) -> None:
        info["go_home_triggered"] = False

        target = self.teleop
        if target is None:
            return

        try:
            if hasattr(target, "go_home_triggered"):
                setattr(target, "go_home_triggered", False)
                return

            if hasattr(target, "gamepad") and getattr(target, "gamepad") is not None:
                gamepad = getattr(target, "gamepad")
                if hasattr(gamepad, "go_home_triggered"):
                    setattr(gamepad, "go_home_triggered", False)
        except Exception:
            return

    def _is_at_goal(self, observation: RobotObservation) -> bool:
        if not isinstance(observation, dict):
            self._within_tol_steps = 0
            return False

        required_keys = [
            "ee.pos_x",
            "ee.pos_y",
            "ee.pos_z",
            "ee.quat_w",
            "ee.quat_x",
            "ee.quat_y",
            "ee.quat_z",
            "ee.gripper",
        ]
        if any(k not in observation for k in required_keys):
            self._within_tol_steps = 0
            return False

        current_xyz = np.array(
            [
                float(observation["ee.pos_x"]),
                float(observation["ee.pos_y"]),
                float(observation["ee.pos_z"]),
            ]
        )
        current_gripper = float(observation["ee.gripper"])

        current_quat_xyzw = np.array(
            [
                float(observation["ee.quat_x"]),
                float(observation["ee.quat_y"]),
                float(observation["ee.quat_z"]),
                float(observation["ee.quat_w"]),
            ]
        )
        current_rot = R.from_quat(current_quat_xyzw)

        target_xyz = np.array([float(self.zero_pose[0]), float(self.zero_pose[1]), float(self.zero_pose[2])])
        target_rpy = np.array([float(self.zero_pose[3]), float(self.zero_pose[4]), float(self.zero_pose[5])])
        target_rot = R.from_euler("xyz", target_rpy, degrees=False)
        target_gripper = float(self.zero_pose[6])

        pos_err = float(np.linalg.norm(target_xyz - current_xyz))
        rot_err_local = current_rot.inv() * target_rot
        rot_err_deg = float(np.degrees(np.linalg.norm(rot_err_local.as_rotvec())))
        gripper_err = float(abs(target_gripper - current_gripper))

        within = (
            pos_err <= self.position_tolerance
            and rot_err_deg <= self.rotation_tolerance_deg
            and gripper_err <= self.gripper_tolerance
        )

        if within:
            self._within_tol_steps += 1
        else:
            self._within_tol_steps = 0

        return self._within_tol_steps >= int(self.settle_steps)

    def _process_action(self, action: RobotAction, observation: RobotObservation) -> RobotAction:
        if not isinstance(action, dict) or not isinstance(observation, dict):
            return action

        required_keys = [
            "ee.pos_x",
            "ee.pos_y",
            "ee.pos_z",
            "ee.quat_w",
            "ee.quat_x",
            "ee.quat_y",
            "ee.quat_z",
            "ee.gripper",
        ]
        if any(k not in observation for k in required_keys):
            return action

        current_xyz = np.array(
            [
                float(observation["ee.pos_x"]),
                float(observation["ee.pos_y"]),
                float(observation["ee.pos_z"]),
            ]
        )
        current_gripper = float(observation["ee.gripper"])

        current_quat_xyzw = np.array(
            [
                float(observation["ee.quat_x"]),
                float(observation["ee.quat_y"]),
                float(observation["ee.quat_z"]),
                float(observation["ee.quat_w"]),
            ]
        )
        current_rot = R.from_quat(current_quat_xyzw)

        target_xyz = np.array([float(self.zero_pose[0]), float(self.zero_pose[1]), float(self.zero_pose[2])])
        target_rpy = np.array([float(self.zero_pose[3]), float(self.zero_pose[4]), float(self.zero_pose[5])])
        target_rot = R.from_euler("xyz", target_rpy, degrees=False)
        target_gripper = float(self.zero_pose[6])

        delta_xyz_world = target_xyz - current_xyz
        delta_xyz_local = current_rot.inv().apply(delta_xyz_world)
        delta_xyz_local = np.clip(delta_xyz_local, -self.max_translation_delta, self.max_translation_delta)

        rot_err_local = current_rot.inv() * target_rot
        try:
            delta_rpy_deg = rot_err_local.as_euler("xyz", degrees=True)
        except Exception:
            rotvec = rot_err_local.as_rotvec()
            max_rotvec = np.deg2rad(self.max_rotation_delta)
            rotvec_norm = float(np.linalg.norm(rotvec))
            if rotvec_norm > max_rotvec and rotvec_norm > 0.0:
                rotvec = rotvec * (max_rotvec / rotvec_norm)
            delta_rpy_deg = R.from_rotvec(rotvec).as_euler("xyz", degrees=True)
        delta_rpy_deg = np.clip(delta_rpy_deg, -self.max_rotation_delta, self.max_rotation_delta)

        delta_gripper = float(
            np.clip(target_gripper - current_gripper, -self.max_gripper_delta, self.max_gripper_delta)
        )

        updated_action = dict(action)
        updated_action.update(
            {
                "x_delta": float(delta_xyz_local[0]),
                "y_delta": float(delta_xyz_local[1]),
                "z_delta": float(delta_xyz_local[2]),
                "roll_delta": float(delta_rpy_deg[0]),
                "pitch_delta": float(delta_rpy_deg[1]),
                "yaw_delta": float(delta_rpy_deg[2]),
                "gripper_delta": delta_gripper,
            }
        )
        return updated_action

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features

@dataclass
@ProcessorStepRegistry.register("joint_delta_to_reverse_observation")
class JointDeltaToReverseObservationProcessorStep(ProcessorStep):
    """
    将"关节空间增量的值"赋值为"应用关节限位后的观察值的相反值"，实现慢慢的往零点移动

    输入: {joint_1_delta, ..., joint_6_delta, gripper_delta} + robot_observation + info
    输出: {joint_1_delta, ..., joint_6_delta, gripper_delta}

    Attributes:
        motor_names: 电机名称列表
        max_delta: 最大增量限制（弧度，安全保护）
        joint_limits: 关节限位字典
        gripper_output_key: gripper 增量的输出键名（默认为 "gripper_delta"）
    """

    motor_names: list[str] = field(default_factory=lambda: [
        "joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"
    ])
    max_delta: float = 0.1
    joint_limits: dict[str, tuple[float, float]] = field(default_factory=dict)
    gripper_output_key: str = "gripper_delta"
    
    def __call__(self, transition: "EnvTransition") -> "EnvTransition":
        """
        处理 transition，从观测中获取当前关节位置，并将增量转换为绝对值
        
        Args:
            transition: 包含 action 和 observation 的 EnvTransition
            
        Returns:
            更新后的 transition
        """
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        info = new_transition.get(TransitionKey.INFO)
        updated_action = new_transition.get(TransitionKey.ACTION)
        if info.get("go_home_triggered",False):
            # 从 transition 中获取 action 和 observation
            action = new_transition.get(TransitionKey.ACTION)
            observation = new_transition.get(TransitionKey.OBSERVATION)
            
            if action is None or observation is None:
                return new_transition
            
            # 调用原有的 action 方法，但传入 observation
            updated_action = self._process_action(action, observation)
        
        # 返回更新后的 transition
        return EnvTransition(
            observation=new_transition.get(TransitionKey.OBSERVATION),
            action=updated_action,
            reward=new_transition.get(TransitionKey.REWARD),
            done=new_transition.get(TransitionKey.DONE),
            truncated=new_transition.get(TransitionKey.TRUNCATED),
            info=new_transition.get(TransitionKey.INFO),
            complementary_data=new_transition.get(TransitionKey.COMPLEMENTARY_DATA),
        )
    
    def _process_action(self, action: RobotAction, observation: RobotObservation) -> RobotAction:
        """
        将增量转换为绝对值

        Args:
            action: 增量动作字典
            observation: 当前机器人观测

        Returns:
            绝对动作字典
        """
        if not isinstance(action, dict):
            return action

        absolute_action = {}

        for motor_name in self.motor_names:
            # 获取当前值
            current_pos = observation.get(f"{motor_name}.pos", 0.0)

            # 获取增量
            delta = -current_pos

            # 限制增量大小
            delta = np.clip(delta, -self.max_delta, self.max_delta)

            # 计算目标位置
            target_pos = current_pos + delta

            # 应用关节限位
            if motor_name in self.joint_limits:
                min_limit, max_limit = self.joint_limits[motor_name]
                target_pos_clamped = np.clip(target_pos, min_limit, max_limit)
                # 计算应用限位后的实际 delta
                delta_clamped = target_pos_clamped - current_pos
                target_pos = target_pos_clamped
            else:
                delta_clamped = delta

            # 输出键名：gripper 使用 gripper_output_key，其他使用 {motor_name}_delta
            if "gripper" in motor_name:
                absolute_action[self.gripper_output_key] = float(delta_clamped)
            else:
                absolute_action[f"{motor_name}_delta"] = float(delta_clamped)

        return absolute_action
        
    
    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features
    
@dataclass
@ProcessorStepRegistry.register("pose_delta_to_reverse_observation")
class PoseDeltaToReverseObservationProcessorStep(ProcessorStep):
    """
    BUG:用末端位姿来反推轨迹，在实际操作中，反推的轨迹有问题，暂时没找到问题
    将“末端位姿增量的值”赋值为“末端位姿限位后的观察值的相反值”，实现慢慢的往零点移动
    
    输入: {x_delta, y_delta, z_delta, roll_delta, pitch_delta, yaw_delta, gripper_delta} + robot_observation + info
    输出: {x_delta, y_delta, z_delta, roll_delta, pitch_delta, yaw_delta, gripper_delta}
    
    Attributes:
        pose_names: 末端位姿名称列表
        max_translation_delta: 最大平移增量（米）
        max_rotation_delta: 最大旋转增量（度）
        max_gripper_delta: 最大夹爪增量
        zero_pose: 零点对应的 x,y,z,roll,pitch,yaw,gripper（位置单位：米，旋转单位：弧度）
    """
    pose_names: list[str] = field(default_factory=lambda: [
        "pos_x", "pos_y", "pos_z", "rot_roll", "rot_pitch", "rot_yaw", "gripper"
    ])
    max_translation_delta: float = 0.01  # 10mm
    max_rotation_delta: float = 5.0  # 5度
    max_gripper_delta: float = 0.25  # 25%
    zero_pose: list[float] = field(default_factory=lambda: [
        0.056,          # pos_x = 5.6cm (前方安全距离)
        0.0,           # pos_y = 0 (中心)
        0.213,          # pos_z = 21.3cm (较低的安全高度)
        0.0,           # rot_roll = 0° (水平)
        1.483,           # rot_pitch = 0° (水平，不是垂直！)
        0.0,           # rot_yaw = 0° (正前方)
        0.0            # gripper = 闭合
    ])
    
    def __call__(self, transition: "EnvTransition") -> "EnvTransition":
        """
        处理 transition，从观测中获取当前关节位置，并将增量转换为绝对值
        
        Args:
            transition: 包含 action 和 observation 的 EnvTransition
            
        Returns:
            更新后的 transition
        """
        self._current_transition = transition.copy()
        new_transition = self._current_transition
        info = new_transition.get(TransitionKey.INFO)
        updated_action = new_transition.get(TransitionKey.ACTION)
        if info.get("go_home_triggered",False):
            # 从 transition 中获取 action 和 observation
            action = new_transition.get(TransitionKey.ACTION)
            observation = new_transition.get(TransitionKey.OBSERVATION)
            
            if action is None or observation is None:
                return new_transition
            
            # 调用原有的 action 方法，但传入 observation
            updated_action = self._process_action(action, observation)
        
        # 返回更新后的 transition
        return EnvTransition(
            observation=new_transition.get(TransitionKey.OBSERVATION),
            action=updated_action,
            reward=new_transition.get(TransitionKey.REWARD),
            done=new_transition.get(TransitionKey.DONE),
            truncated=new_transition.get(TransitionKey.TRUNCATED),
            info=new_transition.get(TransitionKey.INFO),
            complementary_data=new_transition.get(TransitionKey.COMPLEMENTARY_DATA),
        )
    
    def _process_action(self, action: RobotAction, observation: RobotObservation) -> RobotAction:
        """
        将增量转换为绝对值
        
        Args:
            action: 增量动作字典
            observation: 当前机器人观测
            
        Returns:
            绝对动作字典
        """
        if not isinstance(action, dict):
            return action
        
        absolute_action = {}
        
        import logging
        logger = logging.getLogger(__name__)
        logger.debug("[PoseDeltaToReverse] 开始计算回零增量")
        
        for index, pose_name in enumerate(self.pose_names):
            # 获取当前值
            current_pos = observation.get(f"ee.{pose_name}", 0.0)
            
            # 计算到零点的增量
            delta = self.zero_pose[index] - current_pos
            
            logger.debug(f"[PoseDeltaToReverse] {pose_name}: 当前={current_pos:.6f}, 目标={self.zero_pose[index]:.6f}, 原始增量={delta:.6f}")
            
            # 根据类型选择合适的限制
            if pose_name.startswith("pos_"):
                # 位置增量（米）
                max_delta = self.max_translation_delta
            elif pose_name.startswith("rot_"):
                # 旋转增量：观测值是弧度，但输出需要度
                delta = np.degrees(delta)  # 转换为度
                max_delta = self.max_rotation_delta
            elif pose_name == "gripper":
                # 夹爪增量
                max_delta = self.max_gripper_delta
            else:
                max_delta = 0.1  # 默认值
            
            # 限制增量大小
            delta_clipped = np.clip(delta, -max_delta, max_delta)
            
            # 提取输出键名
            if pose_name == "gripper":
                name = "gripper"
            else:
                name = pose_name.split("_")[1]  # pos_x -> x, rot_roll -> roll
            
            absolute_action[f"{name}_delta"] = float(delta_clipped)
            
            logger.debug(f"[PoseDeltaToReverse] {pose_name} -> {name}_delta: {delta:.6f} -> {delta_clipped:.6f} (限制±{max_delta})")
        
        logger.info(f"[PoseDeltaToReverse] 输出增量: {absolute_action}")
        
        return absolute_action
        
    
    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features