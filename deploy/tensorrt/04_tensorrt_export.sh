#!/bin/bash
# Simplified TensorRT export script - assumes system dependencies are installed
# Run this after: sudo apt-get install -y python3.8-venv python3.8-dev libjpeg-dev zlib1g-dev libpng-dev
# TensorRT Export Script for PI05 Model on Jetson Orin
# This script exports PyTorch model to ONNX and builds TensorRT engine

set -e
MODEL_PATH="${1:-/home/galbot/VLA_PROJECTS/lerobotpiper/outputs/pi05_piper_filtered_static_no_interpolation_lora_vision/checkpoints/030000/pretrained_model}"
OUTPUT_DIR="${2:-/home/galbot/VLA_PROJECTS/lerobotpiper/deploy/trt_engines}"

echo "=== TensorRT Export for PI05 ==="
echo "Model path: $MODEL_PATH"
echo "Output dir: $OUTPUT_DIR"

# Check if model exists
if [ ! -d "$MODEL_PATH" ]; then
    echo "Error: Model path does not exist: $MODEL_PATH"
    exit 1
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Check TensorRT installation
if ! dpkg -l | grep -q tensorrt; then
    echo "Warning: TensorRT not found via dpkg. Checking Python..."
fi

# Install system dependencies if needed
echo "Checking system dependencies..."
NEED_INSTALL=false

if ! dpkg -l | grep -q python3.8-venv; then
    echo "  - python3.8-venv: NOT FOUND"
    NEED_INSTALL=true
else
    echo "  - python3.8-venv: OK"
fi

if ! dpkg -l | grep -q python3.8-dev; then
    echo "  - python3.8-dev: NOT FOUND"
    NEED_INSTALL=true
else
    echo "  - python3.8-dev: OK"
fi

if [ "$NEED_INSTALL" = true ]; then
    echo ""
    echo "Installing missing system packages..."
    echo "This requires sudo privileges. You may be prompted for password."
    sudo apt-get update
    sudo apt-get install -y python3.8-venv python3.8-dev
    echo "✓ System dependencies installed"
fi

# Create and activate venv if not exists (using system Python 3.8)
VENV_PATH=~/venvs/lerobot_trt
if [ ! -d "$VENV_PATH" ]; then
    echo ""
    echo "Creating new virtual environment with Python 3.8: $VENV_PATH"
    python3.8 -m venv "$VENV_PATH"
    source "$VENV_PATH/bin/activate"

    echo ""
    echo "Installing Python dependencies..."
    pip install --upgrade pip

    # Install PyTorch from NVIDIA JetPack 5.1.2 repository
    echo ""
    echo "Step 1/6: Installing PyTorch for JetPack 5.1.2..."
    pip install --extra-index-url https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/ torch
    echo "✓ PyTorch installed"

    # Install torchvision build dependencies
    echo ""
    echo "Step 2/6: Installing torchvision build dependencies..."
    sudo apt-get install -y libjpeg-dev zlib1g-dev libpng-dev
    echo "✓ Build dependencies installed"

    # Install torchvision from source (not available in JetPack repo)
    echo ""
    echo "Step 3/6: Building torchvision from source (this may take 10-20 minutes)..."
    cd /tmp
    if [ -d "torchvision" ]; then
        rm -rf torchvision
    fi
    git clone --branch v0.16.0 --depth 1 https://github.com/pytorch/vision torchvision
    cd torchvision
    export BUILD_VERSION=0.16.0
    python setup.py install --quiet
    cd /home/galbot/VLA_PROJECTS/lerobotpiper
    rm -rf /tmp/torchvision
    echo "✓ torchvision built and installed"

    # Install TensorRT / ONNX tooling
    echo ""
    echo "Step 4/6: Installing ONNX and TensorRT tooling..."
    pip install onnx
    pip install tensorrt || echo "Warning: tensorrt pip install failed, will use system TensorRT"

    # Install PyCUDA for TensorRT
    echo ""
    echo "Step 5/6: Installing PyCUDA..."
    pip install pycuda
    echo "✓ PyCUDA installed"

    # Install lerobot dependencies
    echo ""
    echo "Step 6/6: Installing LeRobot dependencies..."
    cd /home/galbot/VLA_PROJECTS/lerobotpiper
    pip install -e . --quiet
    pip install "lerobot[pi]" --quiet
    echo "✓ LeRobot dependencies installed"

    echo ""
    echo "✓ Virtual environment setup complete!"
else
    source "$VENV_PATH/bin/activate"
    echo "✓ Activated existing venv: $VENV_PATH"
fi

# Ensure ONNX / TensorRT tooling exists in the active environment
python -c "import onnx" 2>/dev/null || pip install onnx
python -c "import tensorrt" 2>/dev/null || pip install tensorrt || echo "Warning: tensorrt import unavailable in venv, scripts may rely on system TensorRT"

# Verify Python environment
echo ""
echo "Verifying Python environment..."
python --version
echo "PyTorch version: $(python -c 'import torch; print(torch.__version__)')"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"

# Export to ONNX
echo ""
echo "=== Exporting to ONNX ==="
python3 deploy/tensorrt/export_pi05_simple.py \
    --model_path "$MODEL_PATH" \
    --output_dir "$OUTPUT_DIR"

ONNX_PATH="$OUTPUT_DIR/pi05_model.onnx"
TRT_ONNX_PATH="$OUTPUT_DIR/pi05_model_trt85.onnx"

if [ ! -f "$ONNX_PATH" ]; then
    echo "Error: ONNX export failed"
    exit 1
fi

echo "✓ ONNX export successful: $ONNX_PATH"

# TensorRT 8.5 on JetPack 5.x cannot import several ops emitted by the PI05 export
# directly (LayerNormalization opset17, CumSum with bool input).
# convert_layernorm.py handles:
#   1. Decompose LayerNormalization into basic ops (ReduceMean, Sub, Mul, Sqrt, Div, Add)
#   2. Insert Cast(bool -> int32) before CumSum nodes
#   3. Downgrade opset 17 -> 16
echo ""
echo "=== Rewriting ONNX for TensorRT 8.5 compatibility ==="
python3 deploy/tensorrt/convert_layernorm.py \
    --input "$ONNX_PATH" \
    --output "$TRT_ONNX_PATH"

if [ ! -f "$TRT_ONNX_PATH" ]; then
    echo "Error: ONNX compatibility rewrite failed"
    exit 1
fi

echo "✓ TensorRT-compatible ONNX written to: $TRT_ONNX_PATH"

# Build TensorRT engine
echo ""
echo "=== Building TensorRT engine ==="
echo "This may take 5-15 minutes depending on model size..."

trtexec \
    --onnx="$TRT_ONNX_PATH" \
    --saveEngine="$OUTPUT_DIR/pi05_model.trt" \
    --fp16 \
    --workspace=4096 \
    --verbose

if [ ! -f "$OUTPUT_DIR/pi05_model.trt" ]; then
    echo "Error: TensorRT engine build failed"
    exit 1
fi

echo ""
echo "=== Export Complete ==="
echo "TensorRT engine: $OUTPUT_DIR/pi05_model.trt"
echo ""
echo "Next steps:"
echo "  1. Test inference: python deploy/tensorrt/05_tensorrt_inference.py"
echo "  2. Start async server: python deploy/tensorrt/06_tensorrt_policy_server.py --engine_path $OUTPUT_DIR/pi05_model.trt"
echo "  3. Benchmark: trtexec --loadEngine=$OUTPUT_DIR/pi05_model.trt"
