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
    _is_moving: bool = field(default=False, init=False, repr=False)
    index: int = field(default=0, init=False, repr=False)
    # 记录运动前的最后一次静止位姿，用于 delta=0 时复用
    _last_stationary_pose: tuple[np.ndarray, np.ndarray] | None = field(default=None, init=False, repr=False)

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
        # print(f"**current_wxyz**:{current_wxyz}")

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

        # 检查是否有任何非零 delta
        has_nonzero_delta = any([
            abs(delta_x) > 1e-6, abs(delta_y) > 1e-6, abs(delta_z) > 1e-6,
            abs(delta_roll) > 1e-6, abs(delta_pitch) > 1e-6, abs(delta_yaw) > 1e-6
        ])
        if self.index ==0:
            print("**************************")
            print(current_wxyz)
            print("**************************")
            self.new_wxyz1 = current_wxyz.copy()
            self.new_xyz11 = current_xyz.copy()
            print(f"self.new_wxyz1{self.new_wxyz1}")
        self.index += 1
        # 状态机：管理参考位姿的锁定和释放
        if has_nonzero_delta:
            # 有非零 delta：进入运动状态
            if not self._is_moving:
                # 从静止到运动：锁定当前位姿作为参考，清除静止缓存
                self._is_moving = True
                self._last_stationary_pose = None
                self.reference_ee_pose = (current_xyz.copy(), current_wxyz.copy())
                ref_xyz, ref_wxyz = self.reference_ee_pose
            else:
                # 持续运动：使用已锁定的参考位姿
                if self.reference_ee_pose is not None:
                    ref_xyz, ref_wxyz = self.reference_ee_pose
                else:
                    ref_xyz, ref_wxyz = current_xyz, current_wxyz
        else:
            # 所有 delta 为零
            if self._is_moving:
                # 刚从运动变为静止：使用上一帧的 reference_ee_pose 作为静止位姿
                # 这样可以避免因为机械臂延迟导致的"回退"
                if self.reference_ee_pose is not None:
                    self._last_stationary_pose = (self.reference_ee_pose[0].copy(), self.reference_ee_pose[1].copy())
                else:
                    self._last_stationary_pose = (current_xyz.copy(), current_wxyz.copy())
                self._is_moving = False

            # 使用缓存的静止位姿
            if self._last_stationary_pose is not None:
                ref_xyz, ref_wxyz = self._last_stationary_pose
            else:
                # 首次或重置后，使用当前位姿
                ref_xyz, ref_wxyz = current_xyz, current_wxyz
                self._last_stationary_pose = (current_xyz.copy(), current_wxyz.copy())

        # 应用增量变换
        new_xyz, new_wxyz = self._apply_delta_with_rotation(
            ref_xyz, ref_wxyz, delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw
        )

        # 测试
        new_xyz = ref_xyz + np.array([delta_x, delta_y, delta_z])# self.new_xyz11#
        # new_wxyz = ref_wxyz  #self.new_wxyz1

        #应用齐次变换矩阵
        # 方法2: 使用齐次变换矩阵(当前使用)
        # new_xyz, new_wxyz = self._apply_delta_with_homogeneous_transform(
        #     ref_xyz, ref_wxyz, delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw
        # )

        # 运动期间更新参考位姿，使增量累积
        if self._is_moving:
            self.reference_ee_pose = (new_xyz.copy(), new_wxyz.copy())
        # print("-----------------------")
        # print(f"delta_roll:{delta_roll}, delta_pitch:{delta_pitch}, delta_yaw:{delta_yaw}")
        # print(f"new_xyz: {new_xyz}")
        # print(f"ref_xyz: {ref_xyz}")
        # print(f"initial_wxyz:{self.new_wxyz1}")
        # print(f"action wxyz:{new_wxyz}")
        # print("-----------------------")
        # 写入调试日志文件
        with open("./new_xyz_debug.log", "a") as f:
            # import datetime
            # timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            f.write(",".join(map(str, new_xyz)) + "\n")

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
        self._is_moving = False
        self._last_stationary_pose = None

    def _apply_delta_with_rotation(
        self,
        ref_xyz: np.ndarray,
        ref_wxyz: np.ndarray,
        delta_x: float,
        delta_y: float,
        delta_z: float,
        delta_roll: float,
        delta_pitch: float,
        delta_yaw: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """使用旋转矩阵应用增量(默认方法)"""
        ref_xyzw = np.array([ref_wxyz[1], ref_wxyz[2], ref_wxyz[3], ref_wxyz[0]])
        # 检查四元数是否为零向量，如果是则使用单位四元数
        quat_norm = np.linalg.norm(ref_xyzw)
        if quat_norm < 1e-10:
            # 使用单位四元数 [x, y, z, w] = [0, 0, 0, 1]
            ref_xyzw = np.array([0.0, 0.0, 0.0, 1.0])
        ref_rot = Rotation.from_quat(ref_xyzw)
        delta_rot_euler = np.radians([delta_roll, delta_pitch, delta_yaw])
        delta_rot = Rotation.from_euler('xyz', delta_rot_euler)
        new_rot = ref_rot * delta_rot
        new_wxyz = new_rot.as_quat()
        new_wxyz = np.array([new_wxyz[3], new_wxyz[0], new_wxyz[1], new_wxyz[2]])
        delta_xyz_local = np.array([delta_x, delta_y, delta_z])
        delta_xyz_world = ref_rot.apply(delta_xyz_local)
        new_xyz = ref_xyz + delta_xyz_world
        return new_xyz, new_wxyz 

    def _apply_delta_with_homogeneous_transform(
        self,
        ref_xyz: np.ndarray,
        ref_wxyz: np.ndarray,
        delta_x: float,
        delta_y: float,
        delta_z: float,
        delta_roll: float,
        delta_pitch: float,
        delta_yaw: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """使用齐次变换矩阵应用增量(可选替换方法)

        Args:
            ref_xyz: 参考位置 [x, y, z]
            ref_wxyz: 参考四元数 [w, x, y, z]
            delta_x/y/z: 局部坐标系平移增量
            delta_roll/pitch/yaw: 局部坐标系旋转增量(度)

        Returns:
            (new_xyz, new_wxyz): 新位置和四元数
        """
        # 构建参考位姿的齐次变换矩阵 T_ref (4x4)
        ref_xyzw = np.array([ref_wxyz[1], ref_wxyz[2], ref_wxyz[3], ref_wxyz[0]])
        ref_rot = Rotation.from_quat(ref_xyzw)
        T_ref = np.eye(4)
        T_ref[:3, :3] = ref_rot.as_matrix()
        T_ref[:3, 3] = ref_xyz

        # 构建增量变换矩阵 T_delta (4x4)
        delta_rot = Rotation.from_euler('xyz', np.radians([delta_roll, delta_pitch, delta_yaw]))
        T_delta = np.eye(4)
        T_delta[:3, :3] = delta_rot.as_matrix()
        T_delta[:3, 3] = [delta_x, delta_y, delta_z]

        # 应用变换: T_new = T_ref @ T_delta
        T_new = T_ref @ T_delta

        # 提取新位姿
        new_xyz = T_new[:3, 3]
        new_rot = Rotation.from_matrix(T_new[:3, :3])
        new_quat_xyzw = new_rot.as_quat()
        new_wxyz = np.array([new_quat_xyzw[3], new_quat_xyzw[0], new_quat_xyzw[1], new_quat_xyzw[2]])

        return new_xyz, new_wxyz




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
    - zero_pose 支持两种格式：
      - 6 维欧拉角格式：[pos_x, pos_y, pos_z, roll, pitch, yaw]
      - 7 维四元数格式：[pos_x, pos_y, pos_z, qw, qx, qy, qz]

    Attributes:
        arm_namespace: 手臂命名空间，如 "right_arm"
        max_translation_delta: 最大平移增量（米）
        max_rotation_delta: 最大旋转增量（度）
        position_tolerance: 位置容差（米）
        rotation_tolerance_deg: 旋转容差（度）
        settle_steps: 稳定检测步数
        zero_pose: 零点位姿，支持 6 维欧拉角或 7 维四元数格式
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
    _send_zero_delta_next: bool = field(default=False, init=False, repr=False)

    def _get_target_rotation(self) -> Rotation:
        """根据 zero_pose 格式返回目标旋转。"""
        if len(self.zero_pose) == 7:
            # 四元数格式：[x, y, z, qw, qx, qy, qz]
            qw, qx, qy, qz = self.zero_pose[3:7]
            return Rotation.from_quat([qx, qy, qz, qw])  # scipy 使用 xyzw 格式
        else:
            # 欧拉角格式：[x, y, z, roll, pitch, yaw]
            target_rpy = np.array(self.zero_pose[3:6])
            return Rotation.from_euler("xyz", target_rpy, degrees=False)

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
        self._send_zero_delta_next = False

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
        target_rot = self._get_target_rotation()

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
        """计算回零时的增量动作。

        输出 Local 坐标系的增量，与 EEDeltaToAbsoluteWithArmPrefix 配合使用。

        为了让 EEDeltaToAbsoluteWithArmPrefix 每帧都使用当前位姿作为参考，
        我们交替发送：
        1. 一帧 delta=0（让 EEDeltaToAbsoluteWithArmPrefix 退出运动状态）
        2. 一帧实际增量（触发"从静止到运动"，锁定当前位姿作为参考）

        这样每次发送实际增量时，ref_rot 都是当前位姿的旋转。
        """
        if not isinstance(action, dict) or not isinstance(observation, dict):
            return action

        arm = self.arm_namespace
        required_keys = [
            f"{arm}_ee_pos.x", f"{arm}_ee_pos.y", f"{arm}_ee_pos.z",
            f"{arm}_ee_quat.w", f"{arm}_ee_quat.x", f"{arm}_ee_quat.y", f"{arm}_ee_quat.z",
        ]
        if any(k not in observation for k in required_keys):
            return action

        # 交替发送：先发送 zero delta，再发送实际增量
        if self._send_zero_delta_next:
            self._send_zero_delta_next = False
            updated_action = dict(action)
            updated_action.update({
                "x_delta": 0.0,
                "y_delta": 0.0,
                "z_delta": 0.0,
                "roll_delta": 0.0,
                "pitch_delta": 0.0,
                "yaw_delta": 0.0,
                "hand_state": self.zero_hand_state,
            })
            return updated_action

        # 下一帧发送 zero delta
        self._send_zero_delta_next = True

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
        target_rot = self._get_target_rotation()

        # 计算从当前位置到目标位置的向量（World 坐标系）
        delta_xyz_world = target_xyz - current_xyz
        delta_norm = np.linalg.norm(delta_xyz_world)

        # 限制每步移动距离
        if delta_norm > self.max_translation_delta:
            delta_xyz_world = delta_xyz_world * (self.max_translation_delta / delta_norm)

        # 转换到 Local 坐标系（相对于当前位姿）
        delta_xyz_local = current_rot.inv().apply(delta_xyz_world)

        # 计算旋转增量（Local 坐标系，从 current 到 target）
        rot_err = current_rot.inv() * target_rot
        rotvec = rot_err.as_rotvec()
        rotvec_norm = float(np.linalg.norm(rotvec))
        max_rotvec = np.deg2rad(self.max_rotation_delta)
        if rotvec_norm > max_rotvec and rotvec_norm > 0.0:
            rotvec = rotvec * (max_rotvec / rotvec_norm)
        delta_rot = Rotation.from_rotvec(rotvec)
        delta_rpy_deg = delta_rot.as_euler("xyz", degrees=True)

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
