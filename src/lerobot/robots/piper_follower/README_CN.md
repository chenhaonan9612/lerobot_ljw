# Piper 机械臂集成说明

本目录包含了 Agilex Piper 机械臂在 LeRobot 新架构中的完整实现，整合了老架构中的遥操、运动学和数据录制功能。

## 功能特性

### 1. 运动学求解器 (`kinematics.py`)

从老架构的 `kinematic_no_limit.py` 移植而来，提供：
- **正运动学 (FK)**：从关节角度计算末端执行器位姿
- **逆运动学 (IK)**：从目标位姿计算关节角度
- 使用 JAX 和 PyRoKi 实现高性能计算
- 支持关节限位和平滑性约束

```python
from lerobot.robots.piper_follower import PiperKinematics

# 初始化运动学求解器
kinematics = PiperKinematics(
    urdf_path="path/to/piper.urdf",
    target_link_name="link6"
)

# 正运动学
joint_angles = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
xyz, wxyz = kinematics.get_ee_pose_from_joints(joint_angles)

# 逆运动学
target_xyz = np.array([0.3, 0.0, 0.2])
target_wxyz = np.array([1.0, 0.0, 0.0, 0.0])
joint_angles = kinematics.get_joints_from_ee_pose(target_xyz, target_wxyz)
```

### 2. 机器人类 (`piper_follower.py`)

扩展了 LeRobot 的 `Robot` 基类，提供：
- 标准的 `connect()`、`disconnect()`、`get_observation()`、`send_action()` 接口
- 支持位姿观测（`xyz_rpy` 和 `xyz_wxyz`）
- 集成运动学求解器，自动计算末端执行器位姿
- 支持相机图像采集

```python
from lerobot.robots.piper_follower import PiperFollower, PiperRobotConfig

# 创建机器人配置
config = PiperRobotConfig(
    port="can0",
    urdf_path="path/to/piper.urdf",  # 可选，用于运动学
    cameras={
        "top": CameraConfig(type="opencv", index_or_path=0, ...)
    }
)

# 创建并连接机器人
robot = PiperFollower(config)
robot.connect()

# 获取观测（包括关节位置、相机图像和末端执行器位姿）
obs = robot.get_observation()
# obs 包含：
# - joint_1.pos, joint_2.pos, ..., joint_6.pos, gripper.pos
# - top (相机图像)
# - xyz_rpy (位姿: [x, y, z, roll, pitch, yaw, gripper])
# - xyz_wxyz (位姿: [x, y, z, w, x, y, z, gripper])

# 发送动作
action = {
    "joint_1.pos": 0.0,
    "joint_2.pos": 0.0,
    # ...
    "gripper.pos": 0.5
}
robot.send_action(action)

# 断开连接
robot.disconnect()
```

### 3. Piper 专用手柄遥操器 (`piper_gamepad/`)

从老架构的 `gamepad_no_limit.py` 和 `gamepad_base.py` 移植而来，提供：
- **关节模式**：直接控制关节角度
- **位姿模式**：在笛卡尔空间控制末端执行器
- 集成运动学求解器，实时计算 IK
- 支持速度调节、模式切换等功能

```python
from lerobot.teleoperators.piper_gamepad import PiperGamepadTeleop, PiperGamepadTeleopConfig

# 创建遥操器配置
teleop_config = PiperGamepadTeleopConfig(
    use_gripper=True,
    control_mode="joint",  # 或 "pose"
    urdf_path="path/to/piper.urdf",  # 位姿模式需要
)

# 创建并连接遥操器
teleop = PiperGamepadTeleop(teleop_config)
teleop.connect()

# 获取动作
action = teleop.get_action()
# action 包含: joint_1, joint_2, ..., joint_6, gripper

# 获取遥操事件
events = teleop.get_teleop_events()
# events 包含: is_intervention, terminate_episode, success, rerecord_episode

# 断开连接
teleop.disconnect()
```

## 手柄控制说明

### 基本控制

#### 关节模式：
- **左摇杆**：控制关节 1 (J1) 和关节 2 (J2)
- **右摇杆**：控制关节 3 (J3) 和关节 6 (J6)
- **方向键**：控制关节 4 (J4) 和关节 5 (J5)
- **左扳机 (LT)**：关闭夹爪
- **右扳机 (RT)**：打开夹爪

#### 位姿模式：
- **左摇杆**：末端执行器 X-Y 平移
- **右摇杆**：
  - 纵向：Z 轴平移
  - 横向：绕 Z 轴旋转
- **方向键**：绕 X 和 Y 轴旋转
- **左扳机 (LT)**：关闭夹爪
- **右扳机 (RT)**：打开夹爪

### 功能按键：
- **Start 键**：切换关节/位姿模式
- **Home 键**：连接/断开机械臂
- **Y 键**：标记 episode 成功
- **A 键**：标记 episode 失败
- **X 键**：重新录制当前 episode
- **B 键**：恢复上一个保存的位置
- **LB 键**：调整速度因子
- **RB 键**：干预标志（用于数据录制）

## 电机总线扩展 (`motors/piper/`)

扩展了 `PiperMotorsBus`，提供：
- `read_with_kinematics()`: 读取关节位置并计算末端执行器位姿
- `joint_write()`: 低级关节控制
- `pose_write()`: 低级位姿控制

```python
from lerobot.motors.piper import PiperMotorsBus
from lerobot.motors import Motor, MotorNormMode

# 创建电机总线
bus = PiperMotorsBus(
    port="can0",
    motors={
        "joint_1": Motor(1, "agilex_piper", MotorNormMode.RADIANS),
        # ...
    }
)

# 连接
bus.connect()

# 读取位置并计算位姿
joint_dict, xyz_rpy, xyz_wxyz = bus.read_with_kinematics(kinematics_solver)

# 关节控制
bus.joint_write(
    joints=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    gripper_state=0.5,
    move_speed=50,
    cmd_mode=0x00
)

# 位姿控制
bus.pose_write(
    xyz_rpy=np.array([0.3, 0.0, 0.2, 0.0, 90.0, 0.0]),
    gripper_state=0.5,
    move_speed=50,
    cmd_mode=0x00
)

# 断开连接
bus.disconnect()
```

## 依赖安装

### 必需依赖：
```bash
pip install pygame  # 手柄支持
pip install piper_sdk  # Piper SDK
```

### 运动学依赖（可选，用于位姿模式）：
```bash
conda create -n lerobot_piper python=3.10
conda activate lerobot_piper
pip install yourdfpy
pip install "numpy<=1.26.0"
pip install jax jaxlib
pip install jaxls jaxlie
pip install pyroki@git+https://github.com/chungmin99/pyroki.git@f234516
```

## 使用示例

### 1. 仅遥操（不录制数据）

```bash
python examples/piper_teleoperation_example.py \
    --mode teleop \
    --port can0 \
    --control-mode joint
```

### 2. 遥操并录制数据

```bash
python examples/piper_teleoperation_example.py \
    --mode record \
    --port can0 \
    --dataset-path data/piper_demo \
    --num-episodes 10
```

### 3. 使用位姿模式控制

```bash
python examples/piper_teleoperation_example.py \
    --mode teleop \
    --port can0 \
    --control-mode pose \
    --urdf-path path/to/piper.urdf
```

## 与老架构的对应关系

| 老架构文件 | 新架构文件 | 说明 |
|----------|----------|------|
| `kinematic_no_limit.py` | `kinematics.py` | 运动学求解器 |
| `gamepad_no_limit.py` | `teleop_piper_gamepad.py` | Piper 专用手柄遥操器 |
| `gamepad_base.py` | `teleop_piper_gamepad.py` | 手柄基类功能（已集成） |
| `piper.py` (robots) | `piper_follower.py` | Piper 机器人类 |
| `piper.py` (motors) | `motors/piper/piper.py` | Piper 电机总线 |
| `control_robot.py` | `examples/piper_teleoperation_example.py` | 控制和录制脚本 |

## 数据格式

录制的数据包含以下内容：

### 观测 (Observation)：
- `joint_1.pos` 到 `joint_6.pos`: 关节位置（弧度）
- `gripper.pos`: 夹爪位置（0-1）
- `xyz_rpy`: 末端执行器位姿 [x, y, z, roll, pitch, yaw, gripper]
- `xyz_wxyz`: 末端执行器位姿 [x, y, z, w, x, y, z, gripper] (四元数)
- 相机图像（如果配置了相机）

### 动作 (Action)：
- `joint_1.pos` 到 `joint_6.pos`: 目标关节位置（弧度）
- `gripper.pos`: 目标夹爪位置（0-1）

## 注意事项

1. **CAN 总线配置**：确保 CAN 总线已正确配置并启动
   ```bash
   sudo ip link set can0 type can bitrate 1000000
   sudo ip link set can0 up
   ```

2. **权限**：可能需要 sudo 权限访问 CAN 设备

3. **URDF 路径**：位姿模式需要提供正确的 URDF 文件路径

4. **运动学性能**：首次调用 IK 求解器时可能较慢（JIT 编译），后续调用会很快

5. **安全**：使用前请确保机械臂周围安全，建议先在关节模式下熟悉控制

## 故障排除

### 手柄未检测到
- 确保手柄已连接并被系统识别
- 在 Linux 上，检查 `/dev/input/` 目录

### CAN 通信失败
- 检查 CAN 总线配置和波特率
- 确认机械臂电源已开启

### 运动学求解失败
- 检查 URDF 文件路径是否正确
- 确认目标位姿在工作空间内
- 检查是否安装了所有运动学依赖

## 未来改进

- [ ] 支持更多手柄类型
- [ ] 添加碰撞检测
- [ ] 优化 IK 求解速度
- [ ] 支持轨迹规划
- [ ] 添加力控制模式

