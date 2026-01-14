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

    import numpy as np
    from scipy.spatial.transform import Rotation

    def quat_mul_wxyz(self,q1, q2):
        """
        Hamilton product: q = q1 ⊗ q2
        q1,q2 are [w, x, y, z]
        """
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        return np.array([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ], dtype=float)

    def quat_normalize(self,q):
        n = np.linalg.norm(q)
        return q if n == 0 else (q / n)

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
                self.referencequat_mul_wxyz_ee_pose = (current_xyz.copy(), current_wxyz.copy())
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
        print("-------------delta xyzrpy---------------")
        print(delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw)
        # 应用平移增量
        new_xyz = ref_xyz + np.array([delta_x, delta_y, delta_z])
        print("-------------new xyz---------------")
        print(new_xyz)


        # # 应用四元数转换
        # # 当前姿态 (wxyz)
        # q_current_wxyz = np.array(current_wxyz, dtype=float)
        # q_current_wxyz = self.quat_normalize(q_current_wxyz)
        # print("-------------q_current_wxyz---------------")
        # print(q_current_wxyz)
        # # delta rpy -> delta quat (wxyz)
        # delta_rot_euler = np.radians([delta_roll, delta_pitch, delta_yaw])
        # q_delta_xyzw = Rotation.from_euler('xyz', delta_rot_euler).as_quat()
        # q_delta_wxyz = np.array([q_delta_xyzw[3], q_delta_xyzw[0], q_delta_xyzw[1], q_delta_xyzw[2]])
        # q_delta_wxyz = self.quat_normalize(q_delta_wxyz)

        # # 组合（局部/body）
        # new_wxyz = self.quat_mul_wxyz(q_current_wxyz, q_delta_wxyz)
        # new_wxyz = self.quat_normalize(new_wxyz)

        # print("-------------new wxyz---------------")
        # print(new_wxyz)

        # 应用旋转增量
        current_xyzw = np.array([current_wxyz[1], current_wxyz[2], current_wxyz[3], current_wxyz[0]])
        current_rot = Rotation.from_quat(current_xyzw)
        print("-------------current rot---------------")
        print(current_rot)
        delta_rot_euler = np.radians([delta_roll, delta_pitch, delta_yaw])
        delta_rot = Rotation.from_euler('xyz', delta_rot_euler)
        new_rot = current_rot * delta_rot
        new_wxyz = new_rot.as_quat()
        new_wxyz = np.array([new_wxyz[3], new_wxyz[0], new_wxyz[1], new_wxyz[2]])
        print("-------------new rot---------------")
        print(new_rot)
        print("-------------new wxyz---------------")
        print(new_wxyz)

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


@dataclass
@ProcessorStepRegistry.register("pose_delta_to_reverse_observation_local_ros2")
class PoseDeltaToReverseObservationLocalProcessorStep(ProcessorStep):
    """
    在末端位姿空间（Local 坐标系）计算回零增量，适用于 Miracle Robot ROS2。

    当 info 中 go_home_triggered=True 时激活回零模式，计算从当前位姿到零点的增量。
    到达零点后自动退出回零模式。

    与 piper_processor.py 中的同名类类似，但：
    - 使用 {arm}_ee_pos.x 格式的 observation 键名
    - 使用 hand_state 替代 gripper_delta
    - zero_pose 为 6 维（不含 hand）

    Attributes:
        arm_namespace: 手臂命名空间，如 "right_arm"
        max_translation_delta: 最大平移增量（米）
        max_rotation_delta: 最大旋转增量（度）
        position_tolerance: 位置容差（米）
        rotation_tolerance_deg: 旋转容差（度）
        settle_steps: 稳定检测步数
        zero_pose: 零点位姿 [pos_x, pos_y, pos_z, roll, pitch, yaw]
        zero_hand_state: 回零时的手部状态（1-6），默认 6=open
    """

    arm_namespace: str = "right_arm"
    max_translation_delta: float = 0.01
    max_rotation_delta: float = 5.0
    position_tolerance: float = 0.002
    rotation_tolerance_deg: float = 0.5
    settle_steps: int = 5
    teleop: Any = field(default=None, repr=False)
    zero_pose: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    zero_hand_state: int = 6

    _go_home_active: bool = field(default=False, init=False, repr=False)
    _within_tol_steps: int = field(default=0, init=False, repr=False)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        from lerobot.processor.core import EnvTransition as ET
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

    def _zero_deltas(self, action: dict) -> dict:
        if not isinstance(action, dict):
            return action
        updated_action = dict(action)
        for key in ["x_delta", "y_delta", "z_delta", "roll_delta", "pitch_delta", "yaw_delta"]:
            updated_action[key] = 0.0
        updated_action["hand_state"] = 0
        return updated_action

    def _clear_go_home_flag(self, info: dict) -> None:
        info["go_home_triggered"] = False
        target = self.teleop
        if target is None:
            return
        try:
            if hasattr(target, "go_home_triggered"):
                setattr(target, "go_home_triggered", False)
            elif hasattr(target, "gamepad") and getattr(target, "gamepad") is not None:
                gamepad = getattr(target, "gamepad")
                if hasattr(gamepad, "go_home_triggered"):
                    setattr(gamepad, "go_home_triggered", False)
        except Exception:
            pass

    def _is_at_goal(self, observation: dict) -> bool:
        if not isinstance(observation, dict):
            self._within_tol_steps = 0
            return False

        arm = self.arm_namespace
        required_keys = [
            f"{arm}_ee_pos.x", f"{arm}_ee_pos.y", f"{arm}_ee_pos.z",
            f"{arm}_ee_quat.w", f"{arm}_ee_quat.x", f"{arm}_ee_quat.y", f"{arm}_ee_quat.z",
        ]
        if any(k not in observation for k in required_keys):
            self._within_tol_steps = 0
            return False

        current_xyz = np.array([
            float(observation[f"{arm}_ee_pos.x"]),
            float(observation[f"{arm}_ee_pos.y"]),
            float(observation[f"{arm}_ee_pos.z"]),
        ])
        current_quat_xyzw = np.array([
            float(observation[f"{arm}_ee_quat.x"]),
            float(observation[f"{arm}_ee_quat.y"]),
            float(observation[f"{arm}_ee_quat.z"]),
            float(observation[f"{arm}_ee_quat.w"]),
        ])
        current_rot = Rotation.from_quat(current_quat_xyzw)

        target_xyz = np.array(self.zero_pose[:3])
        target_rpy = np.array(self.zero_pose[3:6])
        target_rot = Rotation.from_euler("xyz", target_rpy, degrees=False)

        pos_err = float(np.linalg.norm(target_xyz - current_xyz))
        rot_err_local = current_rot.inv() * target_rot
        rot_err_deg = float(np.degrees(np.linalg.norm(rot_err_local.as_rotvec())))

        within = pos_err <= self.position_tolerance and rot_err_deg <= self.rotation_tolerance_deg

        if within:
            self._within_tol_steps += 1
        else:
            self._within_tol_steps = 0

        return self._within_tol_steps >= self.settle_steps

    def _process_action(self, action: dict, observation: dict) -> dict:
        if not isinstance(action, dict) or not isinstance(observation, dict):
            return action

        arm = self.arm_namespace
        required_keys = [
            f"{arm}_ee_pos.x", f"{arm}_ee_pos.y", f"{arm}_ee_pos.z",
            f"{arm}_ee_quat.w", f"{arm}_ee_quat.x", f"{arm}_ee_quat.y", f"{arm}_ee_quat.z",
        ]
        if any(k not in observation for k in required_keys):
            return action

        current_xyz = np.array([
            float(observation[f"{arm}_ee_pos.x"]),
            float(observation[f"{arm}_ee_pos.y"]),
            float(observation[f"{arm}_ee_pos.z"]),
        ])
        current_quat_xyzw = np.array([
            float(observation[f"{arm}_ee_quat.x"]),
            float(observation[f"{arm}_ee_quat.y"]),
            float(observation[f"{arm}_ee_quat.z"]),
            float(observation[f"{arm}_ee_quat.w"]),
        ])
        current_rot = Rotation.from_quat(current_quat_xyzw)

        target_xyz = np.array(self.zero_pose[:3])
        target_rpy = np.array(self.zero_pose[3:6])
        target_rot = Rotation.from_euler("xyz", target_rpy, degrees=False)

        # 计算位置增量（Local 坐标系）
        delta_xyz_world = target_xyz - current_xyz
        delta_xyz_local = current_rot.inv().apply(delta_xyz_world)
        delta_xyz_local = np.clip(delta_xyz_local, -self.max_translation_delta, self.max_translation_delta)

        # 计算旋转增量
        rot_err_local = current_rot.inv() * target_rot
        try:
            delta_rpy_deg = rot_err_local.as_euler("xyz", degrees=True)
        except Exception:
            rotvec = rot_err_local.as_rotvec()
            max_rotvec = np.deg2rad(self.max_rotation_delta)
            rotvec_norm = float(np.linalg.norm(rotvec))
            if rotvec_norm > max_rotvec and rotvec_norm > 0.0:
                rotvec = rotvec * (max_rotvec / rotvec_norm)
            delta_rpy_deg = Rotation.from_rotvec(rotvec).as_euler("xyz", degrees=True)
        delta_rpy_deg = np.clip(delta_rpy_deg, -self.max_rotation_delta, self.max_rotation_delta)

        updated_action = dict(action)
        updated_action.update({
            "x_delta": float(delta_xyz_local[0]),
            "y_delta": float(delta_xyz_local[1]),
            "z_delta": float(delta_xyz_local[2]),
            "roll_delta": float(delta_rpy_deg[0]),
            "pitch_delta": float(delta_rpy_deg[1]),
            "yaw_delta": float(delta_rpy_deg[2]),
            "hand_state": self.zero_hand_state,
        })
        return updated_action

    def transform_features(self, features: dict) -> dict:
        return features


# 导出列表
__all__ = [
    "EEDeltaToAbsoluteWithArmPrefix",
    "AddObservationEEPoseToActionWithArmPrefix",
    "SentActionToDataset",
    "PoseDeltaToReverseObservationLocalProcessorStep",
]
