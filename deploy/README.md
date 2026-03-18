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

## 4. tensorrt/ — TensorRT 部署

| 文件 | 说明 |
|------|------|
| `04_tensorrt_export.sh` | 一键导出 ONNX + 兼容性处理 + 构建 TRT 引擎 |
| `export_pi05_simple.py` | PI05 模型 ONNX 导出脚本 |
| `convert_layernorm.py` | ONNX 兼容性后处理（拆解 LayerNorm、修复 CumSum 类型） |
| `convert_layernorm_simple.py` | 简化版 opset 降级脚本（备用） |
| `05_tensorrt_inference.py` | TensorRT 推理脚本 |
| `06_tensorrt_policy_server.py` | TensorRT 异步推理 Policy Server |
| `start_trt_server.sh` | 快速启动 Policy Server |
| `test_trt_inference.py` | TRT 引擎功能验证与 benchmark |
| `README_TensorRT.md` | TensorRT 部署使用说明 |
| `README_TensorRT_Async.md` | TensorRT 异步推理集成说明 |
| `TENSORRT_DEPLOYMENT.md` | 部署实际结果、问题与解决方案 |
| `TENSORRT_GUIDE.md` | TensorRT 原理与面试问答总结 |

### 完整 TensorRT 部署流程

```bash
# 步骤 1: 一键导出（包含 ONNX 导出 + 兼容性处理 + TRT 构建）
bash deploy/tensorrt/04_tensorrt_export.sh

# 或分步执行：
# 1a. 导出 ONNX
python deploy/tensorrt/export_pi05_simple.py \
    --model_path <MODEL_PATH> --output_dir deploy/trt_engines

# 1b. ONNX 兼容性处理（TRT 8.5 必需）
python deploy/tensorrt/convert_layernorm.py \
    -i deploy/trt_engines/pi05_model.onnx \
    -o deploy/trt_engines/pi05_model_trt85.onnx

# 1c. 构建 TRT 引擎
/usr/src/tensorrt/bin/trtexec \
    --onnx=deploy/trt_engines/pi05_model_trt85.onnx \
    --saveEngine=deploy/trt_engines_out/pi05_model.trt \
    --fp16 --workspace=4096 --verbose

# 步骤 2: 测试推理
python deploy/tensorrt/test_trt_inference.py \
    --engine deploy/trt_engines_out/pi05_model.trt

# 步骤 3: 启动 Policy Server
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
