# Piper 增量控制重构总结

## 核心变化

✅ **遥操器现在只输出增量数据**
- 关节模式：`{joint_1_delta, ..., joint_6_delta, gripper_delta}`
- 位姿模式：`{delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw, gripper_delta}`

✅ **所有数据转换统一到 Pipeline**
- `PiperJointDeltaProcessor`：关节空间增量 → 绝对关节角度
- `PiperPoseDeltaProcessor`：位姿空间增量 → 绝对关节角度（通过 IK）
- `PiperEEPoseProcessor`：添加末端执行器位姿到观测

✅ **与 gamepad 模块保持一致的架构**
- 遥操器职责单一：只读取输入并生成增量
- Pipeline 负责复杂转换和状态管理
- 易于测试和扩展

## 修改的文件

### 遥操器 (`src/lerobot/teleoperators/piper_gamepad/`)
- ✏️ **`piper_gamepad_utils.py`**：重写为纯增量输出
- ✏️ **`teleop_piper_gamepad.py`**：适配增量输出
- ✏️ **`config_piper_gamepad.py`**：更新配置参数
- ✏️ **`__init__.py`**：更新导出

### 处理器 (`src/lerobot/processor/`)
- ✏️ **`piper_processor.py`**：重写为增量转换 pipeline
  - 新增 `PiperJointDeltaProcessor`
  - 新增 `PiperPoseDeltaProcessor`
  - 保留 `PiperEEPoseProcessor`
  - 更新 `make_piper_processors()`
- ✏️ **`__init__.py`**：更新导出

### 示例 (`src/lerobot/examples/`)
- ➕ **`piper_delta_control_example.py`**：增量控制使用示例

### 文档
- ➕ **`PIPER_DELTA_CONTROL_REFACTORING.md`**：详细重构文档

## 控制模式对比

### 关节空间增量控制
```python
# 遥操器输出
delta_action = {
    "joint_1_delta": 0.001,    # 关节1增量（弧度）
    "joint_2_delta": -0.002,   # 关节2增量（弧度）
    "joint_3_delta": 0.0,      # ...
    "joint_4_delta": 0.0,
    "joint_5_delta": 0.0,
    "joint_6_delta": 0.0,
    "gripper_delta": 0.01,     # 夹爪增量（比例）
}

# Pipeline 转换：增量 + 当前值 = 绝对值
absolute_action = {
    "joint_1.pos": 1.234,      # 绝对关节角度
    "joint_2.pos": -0.567,
    ...
    "gripper.pos": 0.5,
}
```

### 位姿空间增量控制
```python
# 遥操器输出（局部坐标系）
delta_action = {
    "delta_x": 0.001,          # 前后平移（米）
    "delta_y": -0.0005,        # 左右平移（米）
    "delta_z": 0.002,          # 上下平移（米）
    "delta_roll": 0.01,        # 滚转旋转（弧度）
    "delta_pitch": -0.005,     # 俯仰旋转（弧度）
    "delta_yaw": 0.0,          # 偏航旋转（弧度）
    "gripper_delta": 0.01,
}

# Pipeline 转换：FK → 应用增量 → IK → 绝对关节角度
absolute_action = {
    "joint_1.pos": 1.234,
    ...
    "gripper.pos": 0.5,
}
```

## 使用方法

### 基本流程
```python
# 1. 初始化机器人和遥操器
robot = PiperFollower(robot_config)
teleop = PiperGamepadTeleop(teleop_config)

# 2. 创建处理器 pipeline
action_processor, obs_processor = make_piper_processors(
    control_mode="joint",  # 或 "pose"
    robot=robot,
    kinematics=kinematics,  # 位姿模式需要
)

# 3. 控制循环
while True:
    # 获取机器人观测
    robot_obs = robot.get_observation()
    
    # 获取增量动作
    delta_action = teleop.get_action()
    
    # Pipeline 转换为绝对值
    absolute_action = action_processor((delta_action, robot_obs))
    
    # 发送到机器人
    robot.send_action(absolute_action)
```

### 配置示例

#### 关节模式
```python
teleop_config = PiperGamepadTeleopConfig(
    control_mode="joint",
    joint_delta_step=0.00872665,  # 约 0.5 度/帧
    gripper_delta_step=0.01,      # 1%/帧
    deadzone=0.1,
)
```

#### 位姿模式
```python
teleop_config = PiperGamepadTeleopConfig(
    control_mode="pose",
    translation_delta_step=0.001,      # 1mm/帧
    rotation_delta_step=0.00872665,    # 约 0.5 度/帧
    gripper_delta_step=0.01,
    deadzone=0.1,
)
```

## 手柄控制

| 输入 | 关节模式 | 位姿模式 |
|------|---------|---------|
| 左摇杆 X/Y | 关节1/2 | 左右/前后平移 |
| 右摇杆 X/Y | 关节6/3 | Yaw旋转/上下平移 |
| 方向键 左右/上下 | 关节4/5 | Roll/Pitch旋转 |
| LT/RT | 夹爪闭合/打开 | 夹爪闭合/打开 |
| Start | 切换模式 | 切换模式 |
| LB/RB | 降低/提高速度 | 降低/提高速度 |

## 优势

1. ✅ **职责分离**：遥操器只负责输入处理，不涉及状态管理
2. ✅ **灵活可配置**：可轻松切换控制模式或添加新处理步骤
3. ✅ **架构统一**：与 lerobot 框架其他模块保持一致
4. ✅ **易于测试**：每个组件可独立测试
5. ✅ **安全保护**：增量限制、关节限位、IK 失败保护

## 与旧版本的区别

| 特性 | 旧版本 | 新版本 |
|------|--------|--------|
| 输出类型 | 绝对关节角度 | 增量数据 |
| 状态维护 | 遥操器内部 | Pipeline 中 |
| IK 计算 | 遥操器内部 | Pipeline 中 |
| 灵活性 | 低 | 高 |
| 可测试性 | 低 | 高 |
| 与 gamepad 一致性 | 否 | 是 |

## 运行示例

```bash
cd /home/ljw/lerobot_piper
python src/lerobot/examples/piper_delta_control_example.py
```

## 参考文档

- 详细文档：`PIPER_DELTA_CONTROL_REFACTORING.md`
- 示例代码：`src/lerobot/examples/piper_delta_control_example.py`
- 遥操器：`src/lerobot/teleoperators/piper_gamepad/`
- 处理器：`src/lerobot/processor/piper_processor.py`

---

**重构日期**：2025-01-12  
**状态**：✅ 完成

