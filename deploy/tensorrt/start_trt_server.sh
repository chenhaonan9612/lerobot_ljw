#!/bin/bash
# Start TensorRT Policy Server

set -e

# Activate virtual environment
source ~/venvs/lerobot_trt/bin/activate

# Default values
ENGINE_PATH="${ENGINE_PATH:-deploy/trt_engines/pi05_model.trt}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
FPS="${FPS:-30}"

echo "Starting TensorRT Policy Server..."
echo "  Engine: $ENGINE_PATH"
echo "  Host: $HOST"
echo "  Port: $PORT"
echo "  FPS: $FPS"
echo ""

python deploy/tensorrt/06_tensorrt_policy_server.py \
    --engine_path "$ENGINE_PATH" \
    --host "$HOST" \
    --port "$PORT" \
    --fps "$FPS" \
    --inference_latency 0.033 \
    --obs_queue_timeout 1.0
