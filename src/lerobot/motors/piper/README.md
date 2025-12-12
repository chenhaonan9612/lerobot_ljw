# Piper Motor Bus Implementation

## 文件说明

### `tables.py` - 控制表和配置常量

#### **作用：**
`tables.py` 文件定义了 Piper 机械臂的所有控制参数、单位转换因子和模型配置。它是电机总线与硬件 SDK 之间的"翻译字典"。

#### **主要内容：**

1. **单位转换因子 (Unit Conversion Factors)**
   ```python
   JOINT_RADIAN_TO_SDK = 57295.77951  # 弧度 -> SDK单位(0.001度)
   GRIPPER_M_TO_SDK = 1_000_000       # 米 -> SDK单位(0.001mm)
   ```
   - **为什么需要？** Piper SDK 使用特殊单位（0.001度、0.001mm），而 LeRobot 使用标准单位（弧度、米）
   - **如何使用？** 在读写电机数据时自动转换单位

2. **控制表 (Control Table)**
   ```python
   PIPER_CONTROL_TABLE = {
       "Present_Position": (JOINT_RADIAN_TO_SDK, "radians -> 0.001 degrees"),
       "Goal_Position": (JOINT_RADIAN_TO_SDK, "radians -> 0.001 degrees"),
       ...
   }
   ```
   - **作用：** 定义每个数据项的名称、转换因子和描述
   - **类比：** 类似于 Feetech 的控制表，但 Piper 不使用寄存器地址，而是 SDK 函数

3. **模型规格 (Model Specifications)**
   ```python
   PIPER_SPECS = {
       "num_joints": 6,
       "gripper_max_width": 0.07,  # 70mm
       "joint_limits": {...},
   }
   ```
   - **作用：** 定义机械臂的物理参数和限制
   - **用途：** 用于安全检查和参数验证

4. **默认位置 (Default Positions)**
   ```python
   DEFAULT_POSITIONS = {
       "init": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
       "safe_disable": [0.0, 0.0, 0.0, 0.0, 0.52, 0.0, 0.0],
   }
   ```
   - **作用：** 预定义的安全位置
   - **用途：** 初始化和安全断开时使用

5. **SDK 函数映射 (SDK Function Mappings)**
   ```python
   SDK_READ_FUNCTIONS = {
       "Present_Position": "GetArmJointMsgs",
   }
   SDK_WRITE_FUNCTIONS = {
       "Goal_Position": "JointCtrl",
   }
   ```
   - **作用：** 将数据名称映射到 Piper SDK 函数
   - **用途：** `PiperMotorsBus` 根据数据名称调用正确的 SDK 函数

## 与 Feetech tables.py 的对比

| 特性 | Feetech | Piper |
|------|---------|-------|
| **通信方式** | 串口 (Serial) | CAN 总线 |
| **控制方式** | 寄存器地址 | SDK 函数调用 |
| **控制表格式** | `"Name": (address, bytes)` | `"Name": (factor, description)` |
| **单位转换** | 基于分辨率 | 基于 SDK 单位 |
| **波特率表** | 有 | 无（CAN 总线固定） |
| **编码表** | 有（符号-幅度编码） | 无（SDK 处理） |

## 使用示例

### 在 PiperMotorsBus 中使用

```python
from lerobot.motors.piper.tables import (
    JOINT_RADIAN_TO_SDK,
    GRIPPER_M_TO_SDK,
    PIPER_SPECS,
)

class PiperMotorsBus:
    def __init__(self, ...):
        self.gripper_max_width = PIPER_SPECS["gripper_max_width"]
    
    def _convert_to_sdk_units(self, radians):
        """将弧度转换为 SDK 单位"""
        return radians * JOINT_RADIAN_TO_SDK
    
    def _convert_from_sdk_units(self, sdk_value):
        """将 SDK 单位转换为弧度"""
        return sdk_value / JOINT_RADIAN_TO_SDK
```

### 获取模型配置

```python
from lerobot.motors.piper.tables import MODEL_SPECS

specs = MODEL_SPECS["agilex_piper"]
print(f"关节数量: {specs['num_joints']}")
print(f"夹爪最大宽度: {specs['gripper_max_width']} m")
```

## 为什么需要 tables.py？

1. **统一接口**：让 Piper 电机总线与其他电机总线（Dynamixel、Feetech）保持一致的接口
2. **单位转换**：自动处理 SDK 特殊单位与标准单位之间的转换
3. **可维护性**：所有常量集中管理，修改参数时只需改一处
4. **可扩展性**：添加新的 Piper 型号时，只需添加新的配置项
5. **文档作用**：清晰记录所有参数的含义和单位

## 关键常量说明

### 单位转换

| 常量 | 值 | 说明 |
|------|-----|------|
| `JOINT_RADIAN_TO_SDK` | 57295.77951 | 1弧度 = 57295.77951 * 0.001度 |
| `GRIPPER_M_TO_SDK` | 1,000,000 | 1米 = 1,000,000 * 0.001mm |
| `POSE_POSITION_M_TO_SDK` | 1,000,000 | 位置：米 -> 0.001mm |
| `POSE_ORIENTATION_DEG_TO_SDK` | 1,000 | 姿态：度 -> 0.001度 |

### 示例计算

```python
# 关节角度：0.5 弧度 -> SDK 单位
sdk_value = 0.5 * JOINT_RADIAN_TO_SDK  # = 28647.88976

# 夹爪位置：0.035 米 -> SDK 单位
gripper_sdk = 0.035 * GRIPPER_M_TO_SDK  # = 35000

# SDK 单位 -> 弧度
radians = 28647.88976 / JOINT_RADIAN_TO_SDK  # = 0.5
```

## 总结

`tables.py` 是 Piper 电机总线的"配置中心"，它：
- ✅ 定义所有单位转换因子
- ✅ 提供模型规格和限制
- ✅ 映射数据名称到 SDK 函数
- ✅ 存储默认位置和安全参数
- ✅ 使代码更清晰、更易维护
