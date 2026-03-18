#!/bin/bash
# ==================================================================
# 阶段 2: TRT 引擎构建 (在 Jetson Orin 上运行, TRT 8.5.2 + Python 3.8)
# ==================================================================
#
# 此脚本在 Jetson Orin (JetPack 5.x, TensorRT 8.5.2, Python 3.8) 上运行，
# 将阶段 1 导出的 ONNX 模型转换为 TensorRT 引擎。
#
# 前置条件:
#   - 已在训练主机完成阶段 1 (04_tensorrt_export.sh)
#   - 已将 pi05_model_trt85.onnx 和 pi05_model_trt85.onnx.data 传输到 Orin
#   - JetPack 5.x 已安装 (自带 TensorRT 8.5.x)
#
# 用法:
#   bash build_trt_engine_orin.sh <ONNX_PATH> [OUTPUT_DIR] [OPTIONS]
#
# 参数:
#   ONNX_PATH   TRT 8.5 兼容的 ONNX 文件路径 (pi05_model_trt85.onnx)
#   OUTPUT_DIR   TRT 引擎输出目录 (默认: ./trt_engines_out)
#
# 选项:
#   --int8        启用 INT8 量化 (需要校准缓存)
#   --calib FILE  INT8 校准缓存文件路径
#   --workspace N workspace 大小 (MB), 默认 4096
#   --fast        快速构建模式 (减少 tactic profiling)
#
# 两阶段部署流程:
#   阶段 1 (主机):  PyTorch → ONNX → onnxsim → TRT85兼容处理
#   阶段 2 (本脚本): ONNX → trtexec → .trt 引擎
# ==================================================================

set -e

# Parse arguments
ONNX_PATH="${1:?用法: $0 <ONNX_PATH> [OUTPUT_DIR]}"
OUTPUT_DIR="${2:-./trt_engines_out}"

# Defaults
WORKSPACE=4096
USE_INT8=false
CALIB_FILE=""
FAST_MODE=false

# Parse optional flags
shift 2 2>/dev/null || shift $# 2>/dev/null
while [[ $# -gt 0 ]]; do
    case $1 in
        --int8)      USE_INT8=true; shift ;;
        --calib)     CALIB_FILE="$2"; shift 2 ;;
        --workspace) WORKSPACE="$2"; shift 2 ;;
        --fast)      FAST_MODE=true; shift ;;
        *)           echo "未知参数: $1"; exit 1 ;;
    esac
done

echo "============================================================"
echo "  PI05 TRT 引擎构建 (阶段 2 - Jetson Orin)"
echo "============================================================"
echo "  ONNX 路径:   $ONNX_PATH"
echo "  输出目录:    $OUTPUT_DIR"
echo "  Workspace:   ${WORKSPACE}MB"
echo "  INT8:        $USE_INT8"
echo "  快速模式:    $FAST_MODE"
echo "============================================================"

# 检查 ONNX 文件
if [ ! -f "$ONNX_PATH" ]; then
    echo "错误: ONNX 文件不存在: $ONNX_PATH"
    echo "请先在训练主机运行: bash deploy/tensorrt/04_tensorrt_export.sh"
    exit 1
fi

# 检查外部数据文件
ONNX_DATA="${ONNX_PATH}.data"
if [ ! -f "$ONNX_DATA" ]; then
    echo "警告: 外部数据文件不存在: $ONNX_DATA"
    echo "如果 ONNX 模型很大, 可能需要此文件"
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 检查 TensorRT
echo ""
echo "检查 TensorRT 环境..."
if command -v trtexec &>/dev/null; then
    TRTEXEC="trtexec"
elif [ -x /usr/src/tensorrt/bin/trtexec ]; then
    TRTEXEC="/usr/src/tensorrt/bin/trtexec"
else
    echo "错误: 找不到 trtexec"
    echo "请确认 JetPack 已正确安装 TensorRT"
    exit 1
fi

echo "  trtexec: $($TRTEXEC --help 2>&1 | head -1 || echo 'found')"
dpkg -l 2>/dev/null | grep -i tensorrt | head -3 || true

# 构建 trtexec 命令
ENGINE_PATH="$OUTPUT_DIR/pi05_model.trt"
TIMING_CACHE="$OUTPUT_DIR/pi05_timing.cache"

CMD="$TRTEXEC"
CMD="$CMD --onnx=$ONNX_PATH"
CMD="$CMD --saveEngine=$ENGINE_PATH"
CMD="$CMD --fp16"
CMD="$CMD --workspace=$WORKSPACE"
CMD="$CMD --timingCacheFile=$TIMING_CACHE"

if [ "$USE_INT8" = true ]; then
    CMD="$CMD --int8"
    if [ -n "$CALIB_FILE" ]; then
        CMD="$CMD --calib=$CALIB_FILE"
    fi
    echo "  INT8 量化已启用"
fi

if [ "$FAST_MODE" = true ]; then
    CMD="$CMD --buildOnly"
    CMD="$CMD --minTiming=1"
    CMD="$CMD --avgTiming=1"
    CMD="$CMD --heuristic"
    echo "  快速构建模式已启用 (减少 tactic profiling)"
else
    CMD="$CMD --verbose"
fi

# 执行构建
echo ""
echo "============================================================"
echo "  开始构建 TRT 引擎 (可能需要 5-30 分钟)..."
echo "============================================================"
echo "  命令: $CMD"
echo ""

eval $CMD

# 检查结果
if [ ! -f "$ENGINE_PATH" ]; then
    echo ""
    echo "错误: TRT 引擎构建失败"
    echo "排查建议:"
    echo "  1. 增大 workspace: --workspace 8192"
    echo "  2. 使用快速模式: --fast"
    echo "  3. 检查 GPU 显存: tegrastats"
    echo "  4. 尝试不使用 FP16 (手动移除 --fp16)"
    exit 1
fi

echo ""
echo "============================================================"
echo "  ✓ TRT 引擎构建完成!"
echo "============================================================"
echo ""
echo "  引擎文件: $ENGINE_PATH"
ls -lh "$ENGINE_PATH"
echo ""
echo "  下一步:"
echo "  1. 测试推理:"
echo "     python3 deploy/tensorrt/test_trt_inference.py \\"
echo "       --engine $ENGINE_PATH \\"
echo "       --config <MODEL_PATH>/config.json"
echo ""
echo "  2. 启动 Policy Server:"
echo "     python3 deploy/tensorrt/06_tensorrt_policy_server.py \\"
echo "       --engine_path $ENGINE_PATH"
echo ""
echo "  3. Benchmark:"
echo "     $TRTEXEC --loadEngine=$ENGINE_PATH"
echo "============================================================"
