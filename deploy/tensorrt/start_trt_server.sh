#!/bin/bash
# Start TensorRT Policy Server on Jetson Orin
# 兼容 Python 3.8 + TensorRT 8.5.2

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate virtual environment (if exists)
if [ -f ~/venvs/lerobot_trt/bin/activate ]; then
    source ~/venvs/lerobot_trt/bin/activate
fi

# Default values
ENGINE_PATH="${ENGINE_PATH:-${SCRIPT_DIR}/../trt_engines_out/pi05_model.trt}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
FPS="${FPS:-30}"

# Check engine file
if [ ! -f "$ENGINE_PATH" ]; then
    echo "错误: TRT 引擎文件不存在: $ENGINE_PATH"
    echo ""
    echo "请先构建 TRT 引擎:"
    echo "  bash deploy/tensorrt/build_trt_engine_orin.sh <ONNX_PATH>"
    echo ""
    echo "或设置 ENGINE_PATH 环境变量:"
    echo "  ENGINE_PATH=/path/to/pi05_model.trt bash deploy/tensorrt/start_trt_server.sh"
    exit 1
fi

echo "Starting TensorRT Policy Server..."
echo "  Engine: $ENGINE_PATH"
echo "  Host: $HOST"
echo "  Port: $PORT"
echo "  FPS: $FPS"
echo ""

python3 "$SCRIPT_DIR/06_tensorrt_policy_server.py" \
    --engine_path "$ENGINE_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --fps "$FPS" \
    --inference_latency 0.033 \
    --obs_queue_timeout 1.0
