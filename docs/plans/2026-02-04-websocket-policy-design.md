# WebSocketPolicy 设计文档

## 概述

在 `packages/openpi-client` 中创建一个新的 `WebSocketPolicy` 类，使其能够适配 LeRobot 的 `record_loop()` 和 `evaluate.py`，通过 WebSocket 连接远程推理服务器进行策略推理。

## 目标

1. 继承/兼容 LeRobot 的 `PreTrainedPolicy` 接口
2. 内部使用现有的 `WebsocketClientPolicy` 进行 WebSocket 通信
3. 可直接替代 `ACTPolicy` 在 `evaluate.py` 中使用

## 数据流

```
[Robot Observation]
    → [image resize + pad to 224x224]
    → [convert to uint8]
    → [pack as msgpack]
    → [WebSocket]
    → [Server returns action chunk]
    → [Client caches chunk, returns single action]
    → [Robot executes]
```

## 组件设计

### 1. WebSocketPolicyConfig

简化配置类，包含以下参数：

- **连接配置**: host, port, api_key
- **图像处理配置**: image_size (默认 224)
- **Action chunking 配置**: action_horizon, n_action_steps
- **观测键映射**: image_keys (robot key → server key), state_key

### 2. WebSocketPolicy

主类实现：

- `reset()`: 清空 action 缓存
- `select_action(batch)`: 从缓存取 action，必要时请求新 chunk
- `_prepare_observation(batch)`: 图像预处理和格式转换

兼容但不实现的方法：
- `forward()`: 抛出 NotImplementedError
- `predict_action_chunk()`: 抛出 NotImplementedError
- `get_optim_params()`: 返回空 dict

## 文件结构

```
packages/openpi-client/src/openpi_client/
├── __init__.py              # 添加导出
├── config.py                # 新增：WebSocketPolicyConfig
├── lerobot_policy.py        # 新增：WebSocketPolicy 主类
├── websocket_client_policy.py  # 现有：复用
├── image_tools.py           # 现有：复用
└── msgpack_numpy.py         # 现有：复用
```

## 集成示例

```python
from openpi_client.lerobot_policy import WebSocketPolicy
from openpi_client.config import WebSocketPolicyConfig

policy_config = WebSocketPolicyConfig(
    host="your-server.com",
    port=8000,
    image_size=224,
    image_keys={
        "observation.images.front": "observation/main_image",
        "observation.images.wrist": "observation/wrist_image",
    },
    state_key="observation.state",
)

policy = WebSocketPolicy(policy_config)
```

## 服务端接口

- **协议**: WebSocket + msgpack 序列化（OpenPI 兼容格式）
- **请求格式**:
  ```python
  {
      "observation/main_image": np.ndarray,  # uint8, [H, W, C]
      "observation/wrist_image": np.ndarray,  # uint8, [H, W, C]
      "observation/state": np.ndarray,        # float, [state_dim]
      "prompt": str,                          # 可选
  }
  ```
- **响应格式**:
  ```python
  {
      "actions": np.ndarray,  # [horizon, action_dim]
  }
  ```
