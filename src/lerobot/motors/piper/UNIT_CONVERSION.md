# Piper 单位转换说明

## 概述

Piper SDK 使用特殊的单位系统，所有数值转换都通过 `tables.py` 中定义的常量进行。

## 单位转换常量

### 关节角度转换

#### SDK -> 标准单位（读取时）
```python
# SDK 单位：0.001 度
# 标准单位：弧度

JOINT_SDK_TO_DEGREE = 0.001  # 0.001度 -> 度
JOINT_SDK_TO_RADIAN = 1.745329e-05  # 0.001度 -> 弧度

# 使用示例
sdk_value = 57296  # SDK返回值（0.001度单位）
radians = sdk_value * JOINT_SDK_TO_RADIAN  # = 1.0 弧度
```

#### 标准单位 -> SDK（写入时）
```python
# 标准单位：弧度
# SDK 单位：0.001 度

JOINT_RADIAN_TO_SDK = 57295.77951  # 弧度 -> 0.001度

# 使用示例
radians = 1.0
sdk_value = radians * JOINT_RADIAN_TO_SDK  # = 57296（0.001度单位）
```

### 夹爪位置转换

#### SDK -> 标准单位（读取时）
```python
# SDK 单位：0.001 mm（微米）
# 标准单位：米

GRIPPER_SDK_TO_M = 1e-6  # 0.001mm -> 米

# 使用示例
sdk_value = 35000  # SDK返回值（0.001mm单位）
meters = sdk_value * GRIPPER_SDK_TO_M  # = 0.035 米 = 35mm
```

#### 标准单位 -> SDK（写入时）
```python
# 标准单位：米
# SDK 单位：0.001 mm

GRIPPER_M_TO_SDK = 1_000_000  # 米 -> 0.001mm

# 使用示例
meters = 0.035  # 35mm
sdk_value = meters * GRIPPER_M_TO_SDK  # = 35000（0.001mm单位）
```

## 代码中的应用

### 读取关节位置（sync_read）

**修改前（硬编码）：**
```python
joint_positions = [
    np.radians(joint_state.joint_1 / 1000),  # ❌ 硬编码
    np.radians(joint_state.joint_2 / 1000),
    ...
    gripper_state.grippers_angle / 1000000 / self.gripper_max_width,  # ❌ 魔法数字
]
```

**修改后（使用常量）：**
```python
joint_positions = [
    joint_state.joint_1 * JOINT_SDK_TO_RADIAN,  # ✅ 清晰明确
    joint_state.joint_2 * JOINT_SDK_TO_RADIAN,
    ...
    gripper_state.grippers_angle * GRIPPER_SDK_TO_M / self.gripper_max_width,  # ✅ 易于理解
]
```

### 写入关节位置（sync_write）

**修改前：**
```python
joints_ctl = np.round(np.degrees(joints[:6]) * 1000).astype(int).tolist()  # ❌
gripper_value = int(self.gripper_max_width * gripper * 1e6)  # ❌
```

**修改后：**
```python
joints_ctl = np.round(np.array(joints[:6]) * JOINT_RADIAN_TO_SDK).astype(int).tolist()  # ✅
gripper_value = int(self.gripper_max_width * gripper * GRIPPER_M_TO_SDK)  # ✅
```

## 转换公式详解

### 关节角度：SDK -> 弧度

```
SDK值(0.001度) -> 度 -> 弧度

步骤1: SDK -> 度
  度 = SDK值 × 0.001

步骤2: 度 -> 弧度
  弧度 = 度 × (π/180)

合并:
  弧度 = SDK值 × 0.001 × (π/180)
       = SDK值 × 1.745329e-05
       = SDK值 × JOINT_SDK_TO_RADIAN
```

### 关节角度：弧度 -> SDK

```
弧度 -> 度 -> SDK值(0.001度)

步骤1: 弧度 -> 度
  度 = 弧度 × (180/π)
     = 弧度 × 57.29577951

步骤2: 度 -> SDK
  SDK值 = 度 × 1000

合并:
  SDK值 = 弧度 × 57.29577951 × 1000
        = 弧度 × 57295.77951
        = 弧度 × JOINT_RADIAN_TO_SDK
```

### 夹爪位置：SDK -> 米

```
SDK值(0.001mm) -> mm -> 米

步骤1: SDK -> mm
  mm = SDK值 × 0.001

步骤2: mm -> 米
  米 = mm × 0.001

合并:
  米 = SDK值 × 0.001 × 0.001
     = SDK值 × 1e-6
     = SDK值 × GRIPPER_SDK_TO_M
```

### 夹爪位置：米 -> SDK

```
米 -> mm -> SDK值(0.001mm)

步骤1: 米 -> mm
  mm = 米 × 1000

步骤2: mm -> SDK
  SDK值 = mm × 1000

合并:
  SDK值 = 米 × 1000 × 1000
        = 米 × 1,000,000
        = 米 × GRIPPER_M_TO_SDK
```

## 验证示例

### 关节角度验证

```python
# 测试：1弧度 = 57.296度 = 57296 SDK单位

# 弧度 -> SDK
radians = 1.0
sdk = radians * JOINT_RADIAN_TO_SDK
print(f"{radians} rad = {sdk} SDK units")  # 1.0 rad = 57295.77951 SDK units

# SDK -> 弧度
sdk = 57296
radians = sdk * JOINT_SDK_TO_RADIAN
print(f"{sdk} SDK units = {radians} rad")  # 57296 SDK units ≈ 1.0 rad
```

### 夹爪位置验证

```python
# 测试：35mm = 0.035米 = 35000 SDK单位

# 米 -> SDK
meters = 0.035
sdk = meters * GRIPPER_M_TO_SDK
print(f"{meters} m = {sdk} SDK units")  # 0.035 m = 35000 SDK units

# SDK -> 米
sdk = 35000
meters = sdk * GRIPPER_SDK_TO_M
print(f"{sdk} SDK units = {meters} m")  # 35000 SDK units = 0.035 m
```

## 常见错误

### ❌ 错误1：使用 np.radians() 和除法混合
```python
# 错误
radians = np.radians(sdk_value / 1000)  # 先除1000再转弧度，顺序错误！
```

### ✅ 正确：直接使用转换常量
```python
# 正确
radians = sdk_value * JOINT_SDK_TO_RADIAN  # 一步到位
```

### ❌ 错误2：硬编码魔法数字
```python
# 错误
gripper_m = gripper_sdk / 1000000  # 什么是1000000？
```

### ✅ 正确：使用有意义的常量
```python
# 正确
gripper_m = gripper_sdk * GRIPPER_SDK_TO_M  # 清晰表达意图
```

## 总结

| 转换方向 | 常量 | 值 | 说明 |
|---------|------|-----|------|
| SDK -> 弧度 | `JOINT_SDK_TO_RADIAN` | 1.745329e-05 | 读取关节角度 |
| 弧度 -> SDK | `JOINT_RADIAN_TO_SDK` | 57295.77951 | 写入关节角度 |
| SDK -> 米 | `GRIPPER_SDK_TO_M` | 1e-6 | 读取夹爪位置 |
| 米 -> SDK | `GRIPPER_M_TO_SDK` | 1,000,000 | 写入夹爪位置 |

**核心原则：**
- ✅ 始终使用 `tables.py` 中的常量
- ✅ 避免硬编码数字
- ✅ 保持代码清晰易读
- ✅ 方便维护和调试
