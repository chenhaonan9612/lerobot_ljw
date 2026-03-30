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

from lerobot.types import RobotAction, RobotObservation

from .converters import (
    observation_to_transition,
    robot_action_observation_to_transition,
    transition_to_observation,
    transition_to_robot_action,
)
from .pipeline import IdentityProcessorStep, RobotProcessorPipeline

# Lazy imports for Piper-specific modules (require jax)
# These are only imported when make_piper_processors() is called

def make_default_teleop_action_processor() -> RobotProcessorPipeline[
    tuple[RobotAction, RobotObservation], RobotAction
]:
    teleop_action_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        steps=[IdentityProcessorStep()],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )
    return teleop_action_processor


def make_default_robot_action_processor() -> RobotProcessorPipeline[
    tuple[RobotAction, RobotObservation], RobotAction
]:
    robot_action_processor = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
        steps=[IdentityProcessorStep()],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )
    return robot_action_processor


def make_default_robot_observation_processor() -> RobotProcessorPipeline[RobotObservation, RobotObservation]:
    robot_observation_processor = RobotProcessorPipeline[RobotObservation, RobotObservation](
        steps=[IdentityProcessorStep()],
        to_transition=observation_to_transition,
        to_output=transition_to_observation,
    )
    return robot_observation_processor


def make_default_processors():
    teleop_action_processor = make_default_teleop_action_processor()
    robot_action_processor = make_default_robot_action_processor()
    robot_observation_processor = make_default_robot_observation_processor()
    return (teleop_action_processor, robot_action_processor, robot_observation_processor)

def make_piper_processors(
    control_mode: str,
    robot=None,
    kinematics=None,
    motor_names: list[str] | None = None,
    joint_limits: dict[str, tuple[float, float]] | None = None,
    add_ee_pose: bool = True,
    apply_deadzone: bool = True,
    deadzone: float = 0.001,
):
    """
    创建 Piper 专用的处理器 pipeline

    Args:
        control_mode: 控制模式 ("joint" 或 "pose")
        robot: PiperFollower 机器人实例（用于获取观测）
        kinematics: 运动学求解器（pose 模式必需）
        motor_names: 电机名称列表
        joint_limits: 关节限位 {motor_name: (min, max)}
        add_ee_pose: 是否添加末端执行器位姿到观测
        apply_deadzone: 是否应用死区过滤
        deadzone: 死区阈值

    Returns:
        (action_processor, observation_processor) 元组
    """
    # Lazy import Piper-specific modules (require jax)
    from .piper_processor import (
        DeltaBoundsAndSafety,
        ForwardKinematicsJointsToEE,
        JointDeltaToAbsolute,
        PoseDeltaToJoints,
    )
    from lerobot.model.piper_kinematics import PiperKinematics

    if motor_names is None:
        motor_names = [f"joint_{i}" for i in range(1, 7)] + ["gripper"]

    if joint_limits is None:
        joint_limits = {}
    
    # 构建动作处理步骤
    action_steps = []
    
    # 1. 最大步长限制（可选）
    if apply_deadzone:  # 保持参数名不变以兼容旧代码
        action_steps.append(DeltaBoundsAndSafety(
            max_joint_delta=deadzone if deadzone > 0.01 else 0.1,
            max_translation_delta=deadzone if deadzone < 0.01 else 0.01,
            max_rotation_delta=deadzone if deadzone > 0.01 else 0.1,
        ))
    
    # 2. 增量转绝对值
    if control_mode == "joint":
        action_steps.append(JointDeltaToAbsolute(
            motor_names=motor_names,
            joint_limits=joint_limits,
        ))
    elif control_mode == "pose":
        if kinematics is None:
            kinematics = PiperKinematics(
                urdf_path="./asset/urdf/piper/piper.urdf",
                target_frame_name="link6",
                joint_names=list(robot.bus.motors.keys()),
            )  
        
        action_steps.append(PoseDeltaToJoints(
            kinematics=kinematics,
            motor_names=motor_names[:-1] if motor_names else None,  # 排除夹爪
            joint_limits=joint_limits,
        ))
    else:
        raise ValueError(f"未知的控制模式: {control_mode}，应为 'joint' 或 'pose'")
    
    # 创建动作处理器
    action_processor = RobotProcessorPipeline(
        steps=action_steps,
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )
    
    # 构建观测处理步骤
    obs_steps = []
    
    # 添加末端执行器位姿（可选）
    if add_ee_pose and kinematics is not None:
        obs_steps.append(ForwardKinematicsJointsToEE(
            kinematics=kinematics,
            motor_names=motor_names[:-1] if motor_names else None,  # 排除夹爪
        ))
    
    # 创建观测处理器
    if obs_steps:
        obs_processor = RobotProcessorPipeline(
            steps=obs_steps,
            to_transition=identity_transition,
            to_output=identity_transition,
        )
    else:
        obs_processor = RobotProcessorPipeline(
            steps=[IdentityProcessorStep()],
            to_transition=observation_to_transition,
            to_output=transition_to_observation,
        )
    
    return action_processor, obs_processor