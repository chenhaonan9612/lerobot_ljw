# PI05 TensorRT 部署指南

## 两阶段部署架构

由于 Jetson Orin 运行 Python 3.8 + TensorRT 8.5.2，而模型训练/导出需要 Python 3.12，
因此采用**两阶段分离部署**:

```
┌─────────────────────────────────────────────────────────────┐
│  阶段 1: 训练主机 (Python 3.12 + PyTorch + CUDA)            │
│                                                             │
│  PyTorch checkpoint                                         │
│       ↓                                                     │
│  export_pi05_simple.py (opset 16)                           │
│       ↓                                                     │
│  pi05_model.onnx                                            │
│       ↓                                                     │
│  onnxsim 简化 (~15% 节点精简)                                │
│       ↓                                                     │
│  convert_layernorm.py (LayerNorm 拆解 + CumSum 修复)         │
│       ↓                                                     │
│  pi05_model_trt85.onnx + .data                              │
│       ↓                                                     │
│  scp 传输到 Jetson Orin                                      │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│  阶段 2: Jetson Orin (Python 3.8 + TensorRT 8.5.2)          │
│                                                             │
│  pi05_model_trt85.onnx                                      │
│       ↓                                                     │
│  trtexec --onnx=... --saveEngine=... --fp16                  │
│       ↓                                                     │
│  pi05_model.trt (FP16 引擎)                                  │
│       ↓                                                     │
│  test_trt_inference.py (验证)                                │
│       ↓                                                     │
│  06_tensorrt_policy_server.py (部署)                          │
└─────────────────────────────────────────────────────────────┘
```

## 环境要求

### 阶段 1: 训练主机
- Python 3.10+ (推荐 3.12)
- PyTorch 2.x + CUDA
- `pip install onnx onnx-simplifier`
- LeRobot 依赖: `pip install -e ".[pi]"`

### 阶段 2: Jetson Orin
- JetPack 5.x (自带 TensorRT 8.5.x, CUDA, cuDNN)
- Python 3.8
- `pip install pycuda numpy`
- TensorRT Python bindings (JetPack 自带)

## 快速开始

### 阶段 1: 导出 ONNX (训练主机)

```bash
# 一键导出 (ONNX + onnxsim + TRT 8.5 兼容处理)
bash deploy/tensorrt/04_tensorrt_export.sh \
    outputs/pi05_piper_xxx/checkpoints/030000/pretrained_model \
    deploy/trt_engines

# 或分步执行:
python deploy/tensorrt/export_pi05_simple.py \
    --model_path <MODEL_PATH> \
    --output_dir deploy/trt_engines \
    --opset 16
```

### 传输到 Orin

```bash
scp deploy/trt_engines/pi05_model_trt85.onnx orin:~/deploy/
scp deploy/trt_engines/pi05_model_trt85.onnx.data orin:~/deploy/
```

### 阶段 2: 构建 TRT 引擎 (Jetson Orin)

```bash
# 使用封装脚本
bash deploy/tensorrt/build_trt_engine_orin.sh \
    ~/deploy/pi05_model_trt85.onnx \
    ~/deploy/trt_engines_out

# 或直接使用 trtexec
/usr/src/tensorrt/bin/trtexec \
    --onnx=~/deploy/pi05_model_trt85.onnx \
    --saveEngine=~/deploy/pi05_model.trt \
    --fp16 \
    --workspace=4096 \
    --verbose

# 快速构建 (减少 tactic profiling)
bash deploy/tensorrt/build_trt_engine_orin.sh \
    ~/deploy/pi05_model_trt85.onnx \
    ~/deploy/trt_engines_out \
    --fast
```

### 测试推理

```bash
python3 deploy/tensorrt/test_trt_inference.py \
    --engine ~/deploy/trt_engines_out/pi05_model.trt \
    --config <MODEL_PATH>/config.json \
    --num_runs 100
```

### 启动 Policy Server

```bash
ENGINE_PATH=~/deploy/trt_engines_out/pi05_model.trt \
    bash deploy/tensorrt/start_trt_server.sh

# 或直接运行
python3 deploy/tensorrt/06_tensorrt_policy_server.py \
    --engine_path ~/deploy/trt_engines_out/pi05_model.trt \
    --host 127.0.0.1 \
    --port 8080 \
    --fps 30
```

## TRT 8.5 兼容性处理详解

TensorRT 8.5.2 对 ONNX opset 17 的支持不完整，`convert_layernorm.py` 解决了两个问题:

### 问题 1: LayerNormalization 算子不支持

TRT 8.5 不支持 ONNX opset 17 的 `LayerNormalization` 算子。

**解决**: 将每个 LayerNormalization 拆解为 9 个基础算子:
```
mean = ReduceMean(input)
diff = Sub(input, mean)
diff_sq = Mul(diff, diff)
var = ReduceMean(diff_sq)
var_eps = Add(var, epsilon)
std = Sqrt(var_eps)
norm = Div(diff, std)
output = Add(Mul(norm, weight), bias)
```

### 问题 2: CumSum 输入类型不兼容

TRT 8.5 的 CumSum 要求输入为 float 或 int32，但模型中 attention_mask 以 bool 流入。

**解决**: 在 CumSum 节点前插入 `Cast(bool → int32)`。

### 为什么不能在导出阶段修复?

- PyTorch `torch.where(condition, ...)` 要求 condition 是 bool
- TensorRT CumSum 要求输入是 float/int32
- 两者矛盾，只能在 ONNX 后处理阶段插入 Cast 节点

### 关于 opset 降级

`onnx.version_converter.convert_version(model, 14)` 理论上可以自动拆解 opset 17 算子，
但对大模型（外部数据 ~49GB）会导致 OOM。因此采用手动拆解方案。

## 文件结构

```
deploy/tensorrt/
├── 04_tensorrt_export.sh          # 阶段 1: 一键 ONNX 导出 (训练主机)
├── build_trt_engine_orin.sh       # 阶段 2: TRT 引擎构建 (Jetson Orin)
├── export_pi05_simple.py          # ONNX 导出 + onnxsim + TRT85兼容
├── convert_layernorm.py           # ONNX 兼容性后处理 (拆解 LayerNorm + CumSum)
├── convert_layernorm_simple.py    # 简化版 opset 降级 (备用)
├── 05_tensorrt_inference.py       # TensorRT 推理脚本 (Py3.8 兼容)
├── 06_tensorrt_policy_server.py   # TensorRT gRPC Policy Server (Py3.8 兼容)
├── test_trt_inference.py          # TRT 引擎功能验证与 benchmark
├── start_trt_server.sh            # 快速启动 Policy Server
├── README_TensorRT.md             # 部署使用说明
├── README_TensorRT_Async.md       # 异步推理集成说明
├── TENSORRT_DEPLOYMENT.md         # 部署指南 (本文件)
└── TENSORRT_GUIDE.md              # TensorRT 原理总结
```

## 性能参考

参考 [CSDN 博客](https://blog.csdn.net/weixin_32252929/article/details/157854827)
在 Jetson Orin AGX 上的实测数据:

| 推理模式 | 平均延迟 | 显存占用 | 动作预测准确率 |
|----------|----------|----------|---------------|
| PyTorch FP32 | ~782 ms | ~10.2 GB | 99.4% |
| TensorRT FP16 | ~415 ms | ~6.8 GB | 99.3% |
| TensorRT INT8 | ~310 ms | ~5.1 GB | 99.2% |

**INT8 量化说明**: PI05 的输出是连续动作向量（关节角度、力矩），对微小数值变化不敏感，
FP32 与 INT8 输出的 L2 距离均值 0.017（相对误差 0.08%），精度损失可忽略。

## 进阶优化

### INT8 量化

```bash
# 需要校准缓存 (基于真实机器人场景图)
bash deploy/tensorrt/build_trt_engine_orin.sh \
    ~/deploy/pi05_model_trt85.onnx \
    ~/deploy/trt_engines_out \
    --int8 --calib calibration.cache
```

### 快速构建模式

首次构建可能耗时 15-30 分钟 (TRT 搜索最优内核)。使用 `--fast` 减少搜索时间:

```bash
bash deploy/tensorrt/build_trt_engine_orin.sh \
    ~/deploy/pi05_model_trt85.onnx \
    ~/deploy/trt_engines_out \
    --fast

# 参数说明:
# --buildOnly:    只构建，不跑性能测试
# --minTiming=1:  减少 tactic profiling
# --avgTiming=1:  减少平均次数
# --heuristic:    启发式搜索 (更快但可能不是最优)
# --timingCacheFile: 后续重建可复用 cache
```

## 已知问题

### Python 3.8 兼容性
LeRobot 源码使用 Python 3.9+ 类型注解（如 `tuple[int, ...]`）。
deploy/tensorrt/ 下的脚本已适配 Python 3.8 (`from __future__ import annotations` + typing 模块)。

### 大模型 OOM
PI05 模型权重约 49GB，ONNX 导出需要足够内存。`convert_layernorm.py` 使用
`load_external_data=False` 避免将权重加载到内存。

### TRT 引擎不可跨设备复用
TRT engine 与 GPU 架构、TRT 版本、CUDA 版本绑定。必须在目标 Jetson Orin 上本地构建。
