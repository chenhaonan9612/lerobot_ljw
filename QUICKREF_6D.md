# 6D 旋转处理器 - 快速参考

## 📍 文件位置

```
src/lerobot/processor/rotate6d_processor.py  ← 主要实现
```

## 🚀 快速开始

### 导入

```python
from lerobot.processor.rotate6d_processor import (
    QuatToRotate6DProcessorStep,
    EulerToRotate6DProcessorStep
)
```

### 四元数 → 6D

```python
# State: [x,y,z, qx,qy,qz,qw, grip] (8维) → [x,y,z, r6d×6, grip] (10维)
QuatToRotate6DProcessorStep(
    quat_key="state",
    quat_indices=(3,4,5,6),
    replace_in_place=True,
    scalar_first=False,      # (x,y,z,w)格式
    data_type="observation"
)
```

### 欧拉角 → 6D

```python
# Action: [x,y,z, rx,ry,rz, grip] (7维) → [x,y,z, r6d×6, grip] (10维)
EulerToRotate6DProcessorStep(
    euler_key="action",
    euler_indices=(3,4,5),
    replace_in_place=True,
    pattern="xyz",
    data_type="action"
)
```

## ⚠️ 关键点

### 1️⃣ 处理顺序

```python
steps = [
    QuatToRotate6DProcessorStep(...),    # ← 第1步：转换
    NormalizerProcessorStep(...),         # ← 第2步：归一化（用新维度）
    # ...
]
```

### 2️⃣ 更新统计

```python
# 转换后维度改变，必须更新！
dataset_stats = {
    "state": {
        "mean": torch.zeros(10),  # 不是8!
        "std": torch.ones(10),
    }
}
```

### 3️⃣ 四元数格式

- `scalar_first=False` → (x, y, z, w) ← PyTorch 默认
- `scalar_first=True` → (w, x, y, z)

## 🔧 参数速查

### QuatToRotate6DProcessorStep

| 参数               | 类型          | 说明                    |
| ------------------ | ------------- | ----------------------- |
| `quat_key`         | str           | 数据的 key              |
| `quat_indices`     | tuple \| None | 四元数索引位置          |
| `scalar_first`     | bool          | False=(x,y,z,w)         |
| `replace_in_place` | bool          | True=替换原数据         |
| `data_type`        | str           | "observation"或"action" |

### EulerToRotate6DProcessorStep

| 参数               | 类型          | 说明                    |
| ------------------ | ------------- | ----------------------- |
| `euler_key`        | str           | 数据的 key              |
| `euler_indices`    | tuple \| None | 欧拉角索引位置          |
| `pattern`          | str           | "xyz"等                 |
| `replace_in_place` | bool          | True=替换原数据         |
| `data_type`        | str           | "observation"或"action" |

## 📊 维度变化

- 四元数(4) → 6D(6) = **+2 维**
- 欧拉角(3) → 6D(6) = **+3 维**

## 🧪 测试

```bash
python test_6d_processors_fixed.py
```

## 📚 详细文档

- 中文: `docs/6d_rotation_使用指南.md`
- 英文: `docs/6d_rotation_processors.md`
- 总结: `README_6D旋转处理器.md`
