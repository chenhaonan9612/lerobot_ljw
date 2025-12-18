#!/usr/bin/env python
"""计算 Piper 机械臂在关节角为 0 时的末端位姿"""

import sys
import numpy as np
from scipy.spatial.transform import Rotation as R

# 添加 src 路径
sys.path.insert(0, '/home/ljw/lerobot_piper/src')

from lerobot.model.piper_kinematics import PiperKinematics


def calc_zero_pose():
    """计算零关节角度对应的末端位姿"""
    
    print("=" * 80)
    print("计算 Piper 机械臂零关节角度的末端位姿")
    print("=" * 80)
    
    # 创建运动学求解器
    kinematics = PiperKinematics(
        urdf_path="./asset/urdf/piper/piper.urdf",
        target_link_name="link6",  # Piper 末端执行器连杆名称
    )
    
    # 定义零关节角度（所有关节为 0 度）
    zero_joints_deg = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    zero_joints_rad = np.radians(zero_joints_deg)
    
    # Piper 有 8 个执行器关节：6 个臂 + 2 个夹爪
    # FK 需要 8 维输入
    num_joints = kinematics.robot.joints.num_actuated_joints
    zero_joints_full = np.zeros(num_joints)
    zero_joints_full[:6] = zero_joints_rad
    
    print(f"\n输入关节角度 (度): {zero_joints_deg}")
    print(f"输入关节角度 (弧度): {zero_joints_rad}")
    print(f"完整关节数组 ({num_joints}DOF): {zero_joints_full}")
    
    # 正向运动学求解
    print("\n执行正向运动学求解...")
    ee_xyz, ee_wxyz = kinematics.get_ee_pose_from_joints(zero_joints_full)
    
    # 转换四元数为欧拉角
    quat_xyzw = np.array([ee_wxyz[1], ee_wxyz[2], ee_wxyz[3], ee_wxyz[0]])
    ee_rpy_rad = R.from_quat(quat_xyzw).as_euler('xyz', degrees=False)
    ee_rpy_deg = np.degrees(ee_rpy_rad)
    
    # 输出结果
    print("\n" + "=" * 80)
    print("末端执行器位姿 (关节角 = 0°)")
    print("=" * 80)
    print(f"\n位置 XYZ (米):")
    print(f"  X = {ee_xyz[0]:.9f} m")
    print(f"  Y = {ee_xyz[1]:.9f} m")
    print(f"  Z = {ee_xyz[2]:.9f} m")
    
    print(f"\n姿态四元数 WXYZ:")
    print(f"  W = {ee_wxyz[0]:.9f}")
    print(f"  X = {ee_wxyz[1]:.9f}")
    print(f"  Y = {ee_wxyz[2]:.9f}")
    print(f"  Z = {ee_wxyz[3]:.9f}")
    
    print(f"\n姿态欧拉角 RPY (弧度):")
    print(f"  Roll  = {ee_rpy_rad[0]:.9f} rad")
    print(f"  Pitch = {ee_rpy_rad[1]:.9f} rad")
    print(f"  Yaw   = {ee_rpy_rad[2]:.9f} rad")
    
    print(f"\n姿态欧拉角 RPY (度):")
    print(f"  Roll  = {ee_rpy_deg[0]:.6f}°")
    print(f"  Pitch = {ee_rpy_deg[1]:.6f}°")
    print(f"  Yaw   = {ee_rpy_deg[2]:.6f}°")
    
    # 用于配置文件的格式
    print("\n" + "=" * 80)
    print("用于 PoseDeltaToReverseObservationProcessorStep 的配置:")
    print("=" * 80)
    print(f"""
zero_pose: list[float] = field(default_factory=lambda: [
    {ee_xyz[0]:.9f},   # pos_x (米)
    {ee_xyz[1]:.9f},   # pos_y (米)
    {ee_xyz[2]:.9f},   # pos_z (米)
    {ee_rpy_rad[0]:.9f},   # rot_roll (弧度)
    {ee_rpy_rad[1]:.9f},   # rot_pitch (弧度)
    {ee_rpy_rad[2]:.9f},   # rot_yaw (弧度)
    0.0            # gripper
])
""")
    
    print("=" * 80)
    
    # 验证：反向求解
    print("\n验证：使用该位姿进行 IK 反向求解...")
    try:
        verify_joints_full = kinematics.get_joints_from_ee_pose(
            ee_xyz,
            ee_wxyz,
            initial_guess=zero_joints_full
        )
        verify_joints = verify_joints_full[:6]
        verify_joints_deg = np.degrees(verify_joints)
        
        print(f"反向求解关节角度 (度): {verify_joints_deg}")
        print(f"反向求解关节角度 (弧度): {verify_joints}")
        
        # 计算误差
        joint_error = np.linalg.norm(verify_joints - zero_joints_rad)
        print(f"关节角度误差: {joint_error:.6f} rad")
        
        # 再次 FK 验证
        verify_xyz, verify_wxyz = kinematics.get_ee_pose_from_joints(verify_joints_full)
        pos_error = np.linalg.norm(verify_xyz - ee_xyz)
        print(f"位置误差: {pos_error * 1000:.6f} mm")
        
        if pos_error < 0.001 and joint_error < 0.01:
            print("✓ 验证成功！IK/FK 一致")
        else:
            print("⚠ 验证警告：存在较大误差")
            
    except Exception as e:
        print(f"✗ IK 验证失败: {e}")
    
    print("\n" + "=" * 80)


if __name__ == "__main__":
    calc_zero_pose()
