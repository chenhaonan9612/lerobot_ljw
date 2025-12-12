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
运动学基类

提供统一的正运动学和逆运动学接口。
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseKinematics(ABC):
    """
    机器人运动学基类
    
    定义了正运动学和逆运动学的统一接口，所有具体的运动学实现都应该继承此类。
    """

    @abstractmethod
    def forward_kinematics(self, joint_angles: np.ndarray, **kwargs) -> np.ndarray:
        """
        计算正运动学
        
        Args:
            joint_angles: 关节角度数组
            **kwargs: 额外参数（如 target_link_name）
            
        Returns:
            末端执行器位姿（格式由子类定义）
        """
        pass

    @abstractmethod
    def inverse_kinematics(self, *args, **kwargs) -> np.ndarray:
        """
        求解逆运动学
        
        子类应该实现自己的逆运动学方法，参数可以根据具体实现而定。
        
        常见的签名包括：
        - (current_joint_pos, desired_ee_pose, ...) - RobotKinematics 风格
        - (target_position, target_orientation, initial_guess, ...) - PiperKinematics 风格
        
        Returns:
            满足目标位姿的关节角度
        """
        pass

    def get_ee_pose_from_joints(self, joint_angles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        从关节角度获取末端执行器位姿
        
        这是一个便捷方法，调用 forward_kinematics 并返回位置和姿态的元组。
        
        Args:
            joint_angles: 关节角度（弧度）
            
        Returns:
            (xyz, orientation): 位置和姿态（四元数或其他表示）
        """
        pose = self.forward_kinematics(joint_angles)
        # 假设返回格式为 [x, y, z, orientation...]
        return pose[:3], pose[3:]

    def get_joints_from_ee_pose(
        self, 
        xyz: np.ndarray, 
        orientation: np.ndarray,
        initial_guess: np.ndarray = None
    ) -> np.ndarray:
        """
        从末端执行器位姿获取关节角度
        
        这是一个便捷方法，调用 inverse_kinematics。
        
        Args:
            xyz: 位置 [x, y, z]
            orientation: 姿态（四元数或其他表示）
            initial_guess: 初始猜测（如果为 None，使用实现类的默认值）
            
        Returns:
            关节角度（弧度）
        """
        return self.inverse_kinematics(xyz, orientation, initial_guess=initial_guess)
