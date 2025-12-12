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
Piper 机械臂运动学求解器

基于 PyRoKi 的高性能运动学计算，支持正运动学和逆运动学。
"""

import jax
import jaxls
import jaxlie
import numpy as np
import pyroki as pk
import jax.numpy as jnp
import jax_dataclasses as jdc
from pathlib import Path
from .base_kinematics import BaseKinematics

try:
    import yourdfpy
except ImportError:
    yourdfpy = None


class PiperKinematics(BaseKinematics):
    """
    Piper 机械臂正运动学和逆运动学求解器
    
    使用 JAX 和 PyRoKi 实现高性能计算。
    """

    def __init__(
        self, 
        urdf_path: str | Path = None, 
        robot: pk.Robot = None, 
        target_link_name: str = None, 
        ik_max_iters: int = 100
    ):
        """
        初始化运动学求解器
        
        Args:
            urdf_path: URDF 文件路径
            robot: 预构建的 PyRoKi Robot 对象
            target_link_name: FK/IK 计算的目标连杆名称
            ik_max_iters: IK 求解器最大迭代次数
        """
        if robot is not None and isinstance(robot, pk.Robot):
            self.robot = robot
        elif urdf_path is not None and yourdfpy is not None:
            if isinstance(urdf_path, str):
                urdf_path = Path(urdf_path)
            self.robot = pk.Robot.from_urdf(yourdfpy.URDF.load(str(urdf_path)))
        else:
            raise ValueError("必须提供 urdf_path 或 robot 参数")

        if target_link_name is not None and target_link_name not in self.robot.links.names:
            raise ValueError(f"连杆 '{target_link_name}' 在机器人模型中不存在")

        self.target_link_name = target_link_name
        self.ik_max_iters = ik_max_iters

        # 获取关节数量
        self.num_joints = self.robot.joints.num_actuated_joints

        # 初始化关节零位和上一次解
        self.joints_zero = np.zeros(self.num_joints)
        self.previous_solution = self.joints_zero.copy()

        # 存储关节限位
        self.joint_limits = list(
            zip(
                self.robot.joints.lower_limits.tolist(), 
                self.robot.joints.upper_limits.tolist()
            )
        )

        # 计算零位姿态
        self.xyz_wxyz_zero = self.forward_kinematics(self.joints_zero)
        self.inverse_kinematics(self.xyz_wxyz_zero[:3], self.xyz_wxyz_zero[3:])

    def forward_kinematics(self, joint_angles: np.ndarray, target_link_name: str = None) -> np.ndarray:
        """
        计算前向运动学
        
        Args:
            joint_angles: 关节角度数组（弧度）
            target_link_name: 目标连杆名称
            
        Returns:
            位置和姿态数组 [x, y, z, qw, qx, qy, qz]
        """
        assert joint_angles.shape == (self.robot.joints.num_actuated_joints,)

        if target_link_name is None:
            target_link_name = self.target_link_name
            if target_link_name is None:
                raise ValueError("必须指定 target_link_name")
        target_link_index = self.robot.links.names.index(target_link_name)

        wxyz_xyz = self.robot.forward_kinematics(jnp.array(joint_angles))[target_link_index]
        # 转换格式：从 wxyz_xyz 到 xyz_wxyz
        return np.concatenate((wxyz_xyz[4:7], wxyz_xyz[0:4]))

    def inverse_kinematics(
        self,
        target_position: np.ndarray,
        target_wxyz: np.ndarray,
        target_link_name: str = None,
        initial_guess: np.ndarray = None,
        pos_weight: float = 50.0,
        ori_weight: float = 10.0,
        limit_weight: float = 100.0,
        smoothness_weight: float = 0.2
    ) -> np.ndarray:
        """
        求解逆运动学
        
        Args:
            target_position: 目标位置 [x, y, z] (米)
            target_wxyz: 目标姿态四元数 wxyz 格式
            target_link_name: 目标连杆名称
            initial_guess: 关节角度初始猜测值（弧度）
            pos_weight: 位置误差权重
            ori_weight: 姿态误差权重
            limit_weight: 关节限位约束权重
            smoothness_weight: 平滑性约束权重
            
        Returns:
            满足目标位姿的关节角度（弧度）
        """
        assert target_position.shape == (3,) and target_wxyz.shape == (4,)

        if target_link_name is None:
            target_link_name = self.target_link_name
            if target_link_name is None:
                raise ValueError("必须指定 target_link_name")
        target_link_index = self.robot.links.names.index(target_link_name)

        cfg = self._solve_ik_jax(
            self.robot,
            jnp.array(target_position),
            jnp.array(target_wxyz),
            jnp.array(target_link_index),
            initial_guess,
            pos_weight,
            ori_weight,
            limit_weight,
            smoothness_weight,
            termination=jaxls.TerminationConfig(max_iterations=self.ik_max_iters)
        )
        assert cfg.shape == (self.robot.joints.num_actuated_joints,)
        
        # 更新上一次解
        self.previous_solution = np.array(cfg)
        return self.previous_solution

    @staticmethod
    @jdc.jit
    def _solve_ik_jax(
        robot: pk.Robot,
        target_position: jax.Array,
        target_wxyz: jax.Array,
        target_link_index: jax.Array,
        initial_guess: np.ndarray,
        pos_weight: float,
        ori_weight: float,
        limit_weight: float,
        smoothness_weight: float,
        termination: jaxls.TerminationConfig = jaxls.TerminationConfig()
    ) -> jax.Array:
        """JAX 加速的内部逆运动学优化方法"""
        joint_var = robot.joint_var_cls(0)
        target_rotation = jaxlie.SO3(target_wxyz)
        target_transform = jaxlie.SE3.from_rotation_and_translation(target_rotation, target_position)

        factors = [
            pk.costs.pose_cost_analytic_jac(
                robot, joint_var, target_transform, target_link_index,
                pos_weight=pos_weight, ori_weight=ori_weight
            ),
            pk.costs.limit_cost(robot, joint_var, weight=limit_weight),
            pk.costs.smoothness_cost(
                robot.joint_var_cls(0), robot.joint_var_cls(1),
                jnp.array([smoothness_weight])[None]
            ),
        ]

        if initial_guess is not None:
            initial_guess = jaxls.VarValues.make([joint_var.with_value(jnp.array(initial_guess))])

        sol = (
            jaxls.LeastSquaresProblem(factors, [joint_var])
            .analyze()
            .solve(
                initial_vals=initial_guess,
                verbose=False,
                linear_solver="dense_cholesky",
                trust_region=jaxls.TrustRegionConfig(lambda_initial=1.0),
                termination=termination
            )
        )

        return sol[joint_var]

    def get_joints_from_ee_pose(
        self, 
        xyz: np.ndarray, 
        wxyz: np.ndarray,
        initial_guess: np.ndarray = None
    ) -> np.ndarray:
        """
        从末端执行器位姿获取关节角度
        
        重写基类方法以使用 previous_solution 作为默认初始猜测。
        
        Args:
            xyz: 位置 [x, y, z]
            wxyz: 四元数 [w, x, y, z]
            initial_guess: 初始猜测（如果为 None，使用上一次解）
            
        Returns:
            关节角度（弧度）
        """
        if initial_guess is None:
            initial_guess = self.previous_solution
        
        return self.inverse_kinematics(xyz, wxyz, initial_guess=initial_guess)

