#!/bin/bash
# ==================================================================
# 阶段 1: ONNX 导出 (在训练主机上运行, Python 3.10+)
# ==================================================================
#
# 此脚本在训练主机 (Python 3.12, PyTorch, CUDA) 上运行，完成:
#   1. 加载 PI05 PyTorch checkpoint
#   2. 导出 ONNX (opset 16, 兼容 TRT 8.5.2)
#   3. (可选) onnxsim 简化 (~15% 节点精简)
#   4. LayerNorm 拆解 + CumSum 类型修复 (TRT 8.5 兼容)
#
# 产物: pi05_model_trt85.onnx + pi05_model_trt85.onnx.data
# 将这两个文件传输到 Jetson Orin, 使用 build_trt_engine_orin.sh 构建 TRT 引擎
#
# 用法:
#   bash deploy/tensorrt/04_tensorrt_export.sh [MODEL_PATH] [OUTPUT_DIR]
#
# 两阶段部署流程:
#   阶段 1 (本脚本, 主机):  PyTorch → ONNX → onnxsim → TRT85兼容处理
#   阶段 2 (Orin):          build_trt_engine_orin.sh → .trt 引擎
# ==================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

MODEL_PATH="${1:?用法: $0 <MODEL_PATH> [OUTPUT_DIR]}"
OUTPUT_DIR="${2:-$PROJECT_ROOT/deploy/trt_engines}"

echo "============================================================"
echo "  PI05 ONNX 导出 (阶段 1 - 训练主机)"
echo "============================================================"
echo "  模型路径:  $MODEL_PATH"
echo "  输出目录:  $OUTPUT_DIR"
echo "  Python:    $(python3 --version 2>&1)"
echo "============================================================"

# 检查模型路径
if [ ! -d "$MODEL_PATH" ]; then
    echo "错误: 模型路径不存在: $MODEL_PATH"
    exit 1
fi

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 验证 Python 环境
echo ""
echo "验证 Python 环境..."
python3 -c "import torch; print(f'  PyTorch: {torch.__version__}')"
python3 -c "import torch; print(f'  CUDA available: {torch.cuda.is_available()}')"
python3 -c "import onnx; print(f'  ONNX: {onnx.__version__}')" 2>/dev/null || {
    echo "  ONNX 未安装, 正在安装..."
    pip install onnx
}

# 检查 onnxsim (可选)
SIMPLIFY_FLAG=""
python3 -c "import onnxsim" 2>/dev/null && {
    echo "  onnxsim: OK"
    SIMPLIFY_FLAG=""
} || {
    echo "  onnxsim: 未安装 (跳过简化, 可选安装: pip install onnx-simplifier)"
    SIMPLIFY_FLAG="--no-simplify"
}

# 导出 ONNX (包含 onnxsim 简化 + TRT 8.5 兼容性处理)
echo ""
echo "============================================================"
echo "  开始 ONNX 导出 + TRT 8.5 兼容性处理"
echo "============================================================"

python3 "$SCRIPT_DIR/export_pi05_simple.py" \
    --model_path "$MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --opset 16 \
    $SIMPLIFY_FLAG

# 检查产物
ONNX_PATH="$OUTPUT_DIR/pi05_model.onnx"
TRT85_PATH="$OUTPUT_DIR/pi05_model_trt85.onnx"

if [ -f "$TRT85_PATH" ]; then
    echo ""
    echo "============================================================"
    echo "  ✓ 阶段 1 完成!"
    echo "============================================================"
    echo ""
    echo "  产物文件:"
    ls -lh "$TRT85_PATH" "$TRT85_PATH.data" 2>/dev/null
    echo ""
    echo "  下一步:"
    echo "  1. 将以下文件传输到 Jetson Orin:"
    echo "     scp $TRT85_PATH orin:~/deploy/"
    echo "     scp $TRT85_PATH.data orin:~/deploy/"
    echo ""
    echo "  2. 在 Orin 上构建 TRT 引擎:"
    echo "     bash deploy/tensorrt/build_trt_engine_orin.sh ~/deploy/pi05_model_trt85.onnx"
    echo ""
elif [ -f "$ONNX_PATH" ]; then
    echo ""
    echo "  ⚠ TRT 8.5 兼容处理未完成, 但原始 ONNX 已导出: $ONNX_PATH"
    echo "  请手动运行 convert_layernorm.py:"
    echo "    python3 deploy/tensorrt/convert_layernorm.py -i $ONNX_PATH -o $TRT85_PATH"
else
    echo "错误: ONNX 导出失败"
    exit 1
fi
