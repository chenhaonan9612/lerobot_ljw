# Deploy 目录说明

本目录用于整理 Jetson Orin / JetPack 环境下的部署、导出、推理与文档说明文件。

## 目录结构

```
deploy/
├── venv/           # 虚拟环境方式部署
├── wheel/          # Wheel 打包分发
├── docker/         # Docker 容器化部署
├── tensorrt/       # TensorRT 导出、推理与服务
├── trt_engines/    # ONNX 与 TRT 引擎产物（不要手动修改）
├── trt_engines_*/  # 其他引擎产物目录
└── trt_engines.tar.gz
```

---

## 1. venv/ — 虚拟环境部署

| 文件 | 说明 |
|------|------|
| `01_venv_install.sh` | 基于源码 + 虚拟环境安装项目依赖 |
| `INSTALL_ENV_PROCESS.md` | 实际环境安装过程记录与踩坑日志 |

```bash
bash deploy/venv/01_venv_install.sh
```

---

## 2. wheel/ — Wheel 打包分发

| 文件 | 说明 |
|------|------|
| `02_build_wheel.sh` | 将当前仓库打包为 wheel 分发包 |

```bash
bash deploy/wheel/02_build_wheel.sh
```

---

## 3. docker/ — Docker 容器化部署

| 文件 | 说明 |
|------|------|
| `03_docker_build_run.sh` | 构建 JetPack 5 Docker 镜像并启动容器 |

```bash
bash deploy/docker/03_docker_build_run.sh
```

---

## 4. tensorrt/ — TensorRT 部署 (两阶段)

采用两阶段分离部署，适配 Jetson Orin (Python 3.8 + TRT 8.5.2):

| 文件 | 阶段 | 说明 |
|------|------|------|
| `04_tensorrt_export.sh` | 阶段 1 (主机) | 一键 ONNX 导出 + onnxsim + TRT 8.5 兼容处理 |
| `export_pi05_simple.py` | 阶段 1 (主机) | PI05 ONNX 导出 + 简化 + 兼容处理 |
| `convert_layernorm.py` | 阶段 1 (主机) | ONNX 兼容性后处理 (拆解 LayerNorm + CumSum 修复) |
| `convert_layernorm_simple.py` | - | 简化版 opset 降级脚本 (备用) |
| `build_trt_engine_orin.sh` | 阶段 2 (Orin) | TRT 引擎构建 (支持 FP16/INT8) |
| `05_tensorrt_inference.py` | 阶段 2 (Orin) | TensorRT 推理脚本 (Py3.8 兼容) |
| `06_tensorrt_policy_server.py` | 阶段 2 (Orin) | TensorRT gRPC Policy Server (Py3.8 兼容) |
| `start_trt_server.sh` | 阶段 2 (Orin) | 快速启动 Policy Server |
| `test_trt_inference.py` | 阶段 2 (Orin) | TRT 引擎功能验证与 benchmark |
| `README_TensorRT.md` | - | TensorRT 部署使用说明 |
| `README_TensorRT_Async.md` | - | TensorRT 异步推理集成说明 |
| `TENSORRT_DEPLOYMENT.md` | - | 完整部署指南 (含问题解决) |
| `TENSORRT_GUIDE.md` | - | TensorRT 原理与面试问答总结 |

### 完整两阶段部署流程

```bash
# ===== 阶段 1: 训练主机 (Python 3.12 + PyTorch) =====

# 一键导出 ONNX + onnxsim 简化 + TRT 8.5 兼容处理
bash deploy/tensorrt/04_tensorrt_export.sh <MODEL_PATH> deploy/trt_engines

# 传输到 Orin
scp deploy/trt_engines/pi05_model_trt85.onnx orin:~/deploy/
scp deploy/trt_engines/pi05_model_trt85.onnx.data orin:~/deploy/

# ===== 阶段 2: Jetson Orin (Python 3.8 + TRT 8.5.2) =====

# 构建 TRT 引擎
bash deploy/tensorrt/build_trt_engine_orin.sh ~/deploy/pi05_model_trt85.onnx

# 测试推理
python3 deploy/tensorrt/test_trt_inference.py \
    --engine ~/deploy/trt_engines_out/pi05_model.trt \
    --config <MODEL_PATH>/config.json

# 启动 Policy Server
ENGINE_PATH=~/deploy/trt_engines_out/pi05_model.trt \
    bash deploy/tensorrt/start_trt_server.sh
```

---

## 5. 产物目录（不要手动修改）

| 目录 | 说明 |
|------|------|
| `trt_engines/` | 正式导出的 ONNX 与 TRT 引擎 |
| `trt_engines_16/` | opset 16 导出产物 |
| `trt_engines_new/` | 新版导出产物 |
| `trt_engines_out/` | TRT 引擎输出目录 |
| `trt_engines_test/` | 测试用中间产物 |
