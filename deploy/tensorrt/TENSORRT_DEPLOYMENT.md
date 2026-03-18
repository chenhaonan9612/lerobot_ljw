# PI05 TensorRT 部署总结

## 完成的工作

### 1. 环境设置
- 创建了专用虚拟环境：`~/venvs/lerobot_trt`
- 安装了必要的依赖：
  - PyTorch 2.1.0 (Jetson)
  - transformers, pillow, safetensors, accelerate
  - onnx, pycuda
  - numpy 1.23.5 (兼容 TensorRT 8.5)

### 2. ONNX 导出
- 导出脚本：`deploy/tensorrt/export_pi05_simple.py`
- 导出命令：
```bash
python deploy/tensorrt/export_pi05_simple.py \
    --model_path outputs/pi05_piper_filtered_static_no_interpolation_lora_vision/checkpoints/030000/pretrained_model \
    --output_dir deploy/trt_engines
```
- 注意：`attention_mask` 必须使用 `torch.bool` 导出，模型内部 `torch.where` 要求 bool 类型

### 3. ONNX 兼容性处理（TRT 8.5）

TensorRT 8.5 对 ONNX opset 17 的支持不完整，需要使用 `deploy/tensorrt/convert_layernorm.py` 做后处理：

```bash
python deploy/tensorrt/convert_layernorm.py \
    -i deploy/trt_engines/pi05_model.onnx \
    -o deploy/trt_engines/pi05_model_trt85.onnx
```

该脚本解决了两个兼容性问题：

#### 问题 1：LayerNormalization 算子不支持
- TRT 8.5 不支持 ONNX opset 17 的 `LayerNormalization` 算子
- 解决：将每个 LayerNormalization 拆解为 9 个基础算子（ReduceMean、Sub、Mul、Sqrt、Div、Add）
- 共拆解 110 个节点

#### 问题 2：CumSum 输入类型不兼容
- TRT 8.5 的 CumSum 内部使用 ElementWise PROD，要求输入为 float 或 int32
- 模型中 attention_mask 以 bool 类型流入 CumSum，导致报错
- 解决：在 CumSum 节点前插入 Cast(bool → int32)
- 共修复 22 个节点

#### 为什么不能在导出阶段修复类型问题？
- PyTorch 模型内部 `torch.where(condition, ...)` 要求 condition 是 bool
- TensorRT CumSum 要求输入是 float/int32
- 两者矛盾，只能在 ONNX 后处理阶段插入 Cast 节点解决

#### 关于 opset 降级方案
- `onnx.version_converter.convert_version(model, 14)` 理论上可以自动拆解 opset 17 算子
- 实际测试中，该方案对大模型（外部数据文件 49GB）会导致进程被 OOM kill
- 因此采用手动拆解方案，使用 `load_external_data=False` 避免加载权重到内存

### 4. TensorRT 引擎构建
```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=deploy/trt_engines/pi05_model_trt85.onnx \
    --saveEngine=deploy/trt_engines_out/pi05_model.trt \
    --fp16 \
    --workspace=4096


/usr/src/tensorrt/bin/trtexec \
    --onnx=deploy/trt_engines_16/pi05_model_trt85.onnx \
    --saveEngine=deploy/trt_engines_out/pi05_model.trt \
    --fp16 \
    --workspace=2048 \
    --buildOnly \
    --minTiming=1 \
    --avgTiming=1 \
    --heuristic \
    --timingCacheFile=deploy/trt_engines_out/pi05_model.cache

```

  这几个参数的作用是：

  - --buildOnly：只 build，不跑后面的性能测试
  - --minTiming=1 --avgTiming=1：大幅减少 tactic profiling 次数
  - --heuristic：少做暴力搜索
  - --timingCacheFile=...：后续重建能复用 cache
  - --workspace=2048：先缩小搜索空间，优先把 engine 出来

### 5. 推理测试
- 测试脚本：`deploy/tensorrt/test_trt_inference.py`
- 输出形状：(1, 50, 7)

## 文件结构

```
deploy/
├── tensorrt/
│   ├── 04_tensorrt_export.sh          # 一键导出脚本
│   ├── export_pi05_simple.py          # ONNX 导出脚本
│   ├── convert_layernorm.py           # ONNX 兼容性后处理脚本
│   ├── 05_tensorrt_inference.py       # TensorRT 推理脚本
│   ├── 06_tensorrt_policy_server.py   # TensorRT Policy Server
│   ├── start_trt_server.sh            # 快速启动服务
│   └── test_trt_inference.py          # TRT 引擎功能验证
├── trt_engines/
│   ├── pi05_model.onnx                # 原始 ONNX 模型
│   ├── pi05_model.onnx.data           # 外部权重数据
│   ├── pi05_model_trt85.onnx          # TRT 8.5 兼容 ONNX
│   └── pi05_model_trt85.onnx.data     # 兼容版外部权重数据
└── trt_engines_out/
    └── pi05_model.trt                 # TRT 引擎
```

## 完整部署流程

### 步骤 1：导出 ONNX（在 Python 3.10+ 环境）
```bash
python deploy/tensorrt/export_pi05_simple.py \
    --model_path outputs/pi05_piper_filtered_static_no_interpolation_lora_vision/checkpoints/030000/pretrained_model \
    --output_dir deploy/trt_engines
```

### 步骤 2：ONNX 兼容性处理（在 Jetson 或任意环境）
```bash
python deploy/tensorrt/convert_layernorm.py \
    -i deploy/trt_engines/pi05_model.onnx \
    -o deploy/trt_engines/pi05_model_trt85.onnx
```

### 步骤 3：构建 TensorRT 引擎（在 Jetson）
```bash
/usr/src/tensorrt/bin/trtexec \
    --onnx=deploy/trt_engines_16/pi05_model_trt85.onnx \
    --saveEngine=deploy/trt_engines_out/pi05_model.trt \
    --fp16 --workspace=4096 --verbose
```

### 步骤 4：测试推理
```bash
source ~/venvs/lerobot_trt/bin/activate
python deploy/tensorrt/test_trt_inference.py \
    --engine deploy/trt_engines_out/pi05_model.trt \
    --config outputs/pi05_piper_filtered_static_no_interpolation_lora_vision/checkpoints/030000/pretrained_model/config.json \
    --num_runs 100
```

### 步骤 5：启动 TensorRT Policy Server
```bash
source ~/venvs/lerobot_trt/bin/activate
python deploy/tensorrt/06_tensorrt_policy_server.py \
    --engine_path deploy/trt_engines_out/pi05_model.trt \
    --host 127.0.0.1 \
    --port 8080 \
    --fps 30
```

## 已知问题

### Python 3.8 兼容性
LeRobot 源码使用 Python 3.9+ 类型注解（如 `tuple[int, ...]`），在 Jetson 的 Python 3.8 上无法直接导入。建议在 Python 3.10+ 环境导出 ONNX，再传输到 Jetson 构建 TRT 引擎。
