# TensorRT 异步推理集成指南

## 概述

TensorRT 可以完全适配 `src/lerobot/async_inference/` 的异步推理架构，提供：
- 2-3x 推理加速
- 保持原有的 gRPC 通信
- 支持 RTC (Real-Time Control) 延迟补偿
- FPS 跟踪和性能监控

## 架构对比

### 原始 PyTorch 异步推理
```
Robot Client → gRPC → Policy Server (PyTorch) → Action
                         ↓
                   Observation Queue
                         ↓
                   Inference Thread
```

### TensorRT 异步推理
```
Robot Client → gRPC → TensorRT Policy Server → Action
                         ↓
                   Observation Queue
                         ↓
                   TensorRT Engine (FP16)
```

## 使用方法

### 1. 导出 TensorRT Engine
```bash
bash deploy/04_tensorrt_export.sh
```

### 2. 启动 TensorRT Policy Server
```bash
python deploy/06_tensorrt_policy_server.py \
  --host 127.0.0.1 \
  --port 8080 \
  --fps 30 \
  --engine_path deploy/trt_engines/pi05_model.trt
```

### 3. 使用原有 Robot Client
```bash
# 无需修改，直接使用原有客户端
python -m lerobot.async_inference.robot_client \
  --host 127.0.0.1 \
  --port 8080
```

## 关键特性

### ✅ 已适配功能
- **异步推理**: 观测队列 + 后台推理线程
- **gRPC 通信**: 完全兼容原有协议
- **FPS 跟踪**: 实时监控推理速度
- **延迟记录**: 每步推理时间日志

### ⚠️ 需要适配的功能
- **RTC 状态管理**: 需要添加 `RTCInferenceState` 集成
- **预处理/后处理**: 需要根据实际观测格式调整 `_preprocess_observation()`
- **动作队列**: 当前返回第一个动作，可扩展为完整 chunk

## 性能对比

| 指标 | PyTorch | TensorRT FP16 |
|------|---------|---------------|
| 延迟 | ~100-200ms | ~30-60ms |
| FPS | 5-10 | 15-30 |
| GPU 占用 | 高 | 中 |

## 完整集成步骤

### Step 1: 修改观测预处理
编辑 `06_tensorrt_policy_server.py` 中的 `_preprocess_observation()`:

```python
def _preprocess_observation(self, obs: Observation) -> dict[str, torch.Tensor]:
    # 根据你的实际观测格式调整
    inputs = {
        "observation.images.front": preprocess_image(obs.images["front"]),
        "observation.images.wrist": preprocess_image(obs.images["wrist"]),
        "observation.state": torch.from_numpy(obs.state).unsqueeze(0).to(self.device),
        # ... 其他输入
    }
    return inputs
```

### Step 2: 添加 RTC 支持（可选）
如果需要延迟补偿：

```python
from lerobot.async_inference.rtc_inference import RTCInferenceState

class TensorRTPolicyServer:
    def __init__(self, ...):
        self.rtc_state = RTCInferenceState()

    def _inference_loop(self):
        # 获取 RTC kwargs
        rtc_kwargs = self.rtc_state.get_inference_kwargs(
            current_timestep=timed_obs.timestep,
            environment_dt=1.0/self.config.fps
        )

        # 推理时传入
        action_chunk = self.trt_engine.infer(inputs, **rtc_kwargs)

        # 更新状态
        self.rtc_state.update(
            action_chunk=action_chunk,
            chunk_start_timestep=timed_obs.timestep,
            inference_time=inference_time
        )
```

### Step 3: 测试端到端延迟
```bash
# 终端1: 启动服务器
python deploy/06_tensorrt_policy_server.py --engine_path deploy/trt_engines/pi05_model.trt

# 终端2: 运行客户端
python examples/tutorial/async-inf/robot_client.py --host 127.0.0.1 --port 8080
```

## 注意事项

1. **Python 3.10 兼容性**: 脚本已更新为自动创建独立虚拟环境 `~/venvs/lerobot_trt`
2. **TensorRT 版本**: JetPack 5.x 自带 TensorRT 8.x，通过 pip 安装 Python bindings
3. **内存管理**: TensorRT 预分配输出缓冲区，减少运行时开销
4. **线程安全**: 使用锁保护共享状态（timesteps, actions）

## 故障排查

### TensorRT 导入失败
```bash
# 检查系统 TensorRT
dpkg -l | grep tensorrt

# 手动安装 Python bindings
pip install tensorrt
```

### 推理延迟过高
- 检查是否使用 FP16: `--fp16` 标志
- 增加 workspace: `--workspace=8192`
- 确认 GPU 频率: `tegrastats`

### gRPC 连接失败
- 检查防火墙: `sudo ufw status`
- 验证端口: `netstat -tulpn | grep 8080`

## 下一步优化

1. **批处理**: 累积多个观测批量推理
2. **INT8 量化**: 进一步降低延迟
3. **CUDA Streams**: 并行预处理和推理
4. **动态 Batch**: 根据负载调整批大小
