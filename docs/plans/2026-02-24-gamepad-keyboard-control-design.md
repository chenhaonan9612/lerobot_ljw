# 设计文档：为 RobotClient 添加手柄控制和键盘控制

## 需求

在 `async_inference/robot_client.py` 中添加：
1. **键盘 ← 键**：全部重置（清空 action queue、重置计数器、通知 policy server 重置 hidden state、机械臂回到固定初始位姿），开始全新推理
2. **键盘 ↑ 键**：进入手柄接管模式（暂停推理，用 PiperGamepad 手动遥操作机械臂）
3. **键盘 ↓ 键**：退出手柄接管，清空 action/obs 状态，基于当前位姿继续推理

## 方案：在 RobotClient 中集成事件驱动的模式切换

### 架构

```
键盘事件 (pynput)
    ├── ← : reset_inference event
    ├── ↑ : enter_teleop event
    └── ↓ : exit_teleop event

控制循环状态机:
    INFERENCE (默认) ──↑键──> TELEOP
         │                      │
         ←── ↓键 ───────────────┘
         │
    ←键: reset → go_home → 重新进入 INFERENCE
```

### 需要改动的文件

#### 1. `services.proto` — 新增 ResetPolicy RPC

```protobuf
service AsyncInference {
  ...
  rpc ResetPolicy(Empty) returns (Empty);  // 新增
}
```

重新生成 `services_pb2.py` 和 `services_pb2_grpc.py`。

#### 2. `policy_server.py` — 实现 ResetPolicy

在 `PolicyServer` 中新增：

```python
def ResetPolicy(self, request, context):
    """Reset policy state for new inference episode."""
    self._reset_server()
    self.shutdown_event.clear()
    self.last_processed_obs = None
    return services_pb2.Empty()
```

#### 3. `configs.py` — RobotClientConfig 新增字段

```python
@dataclass
class RobotClientConfig:
    ...
    # 手柄遥操作配置（可选）
    teleop: GamepadTeleopConfig | None = None

    # 机械臂归位位姿（关节角度列表，None 时使用 PiperMotorsBus 默认 init 位姿）
    home_position: list[float] | None = None
```

#### 4. `robot_client.py` — 主要改动

**新增状态和初始化：**
- `self.mode`: 枚举 `INFERENCE` / `TELEOP`
- `self.events`: 键盘事件字典，包含 `reset_inference`、`enter_teleop`、`exit_teleop`
- `self.keyboard_listener`: pynput 监听器
- `self.teleop`: 可选的 `GamepadTeleop` 实例
- `self.teleop_action_processor`: 可选的遥操作 action 处理管线

**新增 `reset()` 方法：**
1. 清空 `action_queue`
2. 重置 `latest_action = -1`
3. 重置 `action_chunk_size = -1`
4. 清空 `_last_sent_action = None`
5. 重置 `must_go` event
6. 调用 `self.stub.ResetPolicy(Empty())` 通知 server
7. 调用 `self.robot.bus.sync_write("Goal_Position", home_positions)` 归位

**修改 `control_loop()`：**
在每次循环迭代中检查事件标志：

```python
# 检查 ← 重置
if self.events.get("reset_inference"):
    self.events["reset_inference"] = False
    self.reset()
    continue

# 检查 ↑ 进入遥操作
if self.events.get("enter_teleop"):
    self.events["enter_teleop"] = False
    self.mode = Mode.TELEOP
    self.logger.info("Entering teleop mode")

# 检查 ↓ 退出遥操作
if self.events.get("exit_teleop"):
    self.events["exit_teleop"] = False
    self._clear_state_for_resume()  # 清空 queue 和 obs 状态
    self.mode = Mode.INFERENCE
    self.logger.info("Exiting teleop, resuming inference")

if self.mode == Mode.TELEOP:
    # 从手柄读取 action 并执行
    self._teleop_step()
elif self.mode == Mode.INFERENCE:
    # 原有逻辑：从 queue 取 action + 发送 observation
    ...
```

**新增 `_teleop_step()` 方法：**
- 调用 `self.teleop.get_action()` 获取手柄增量
- 通过 `teleop_action_processor` 处理（delta → absolute）
- 调用 `self.robot.send_action()` 执行

**新增 `_clear_state_for_resume()` 方法：**
- 清空 action queue
- 重置 `latest_action = -1`
- 重置 `_last_sent_action = None`
- 设置 `must_go`，让下一个 observation 立即触发推理

**新增键盘监听初始化：**
复用 pynput 模式，在 `__init__` 中启动 listener，映射：
- `Key.left` → `events["reset_inference"] = True`
- `Key.up` → `events["enter_teleop"] = True`
- `Key.down` → `events["exit_teleop"] = True`

#### 5. `async_client` / `async_client_with_dynamic_instruction` 入口函数

调用方负责配置 `GamepadTeleop` 和 `teleop_action_processor`（复用 teleoperate.py 中的 pipeline 模式），传入 `RobotClient`。

### 不改动的部分

- `GamepadTeleop` / `PiperGamepadController` — 直接复用
- `helpers.py` — 无需改动
- `control_utils.py` — 不修改原有 `init_keyboard_listener`，在 RobotClient 中独立实现键盘监听

### 调用示例

```python
# 配置手柄
teleop_config = GamepadTeleopConfig(use_gripper=True, control_mode="pose", gamepad_type="piper")
teleop = GamepadTeleop(teleop_config)
teleop.connect()

# 配置 action processor pipeline（复用 teleoperate.py 的模式）
teleop_action_processor = RobotProcessorPipeline(steps=[...])

# 创建 client
client = RobotClient(cfg)
client.set_teleop(teleop, teleop_action_processor)
client.start()
```
