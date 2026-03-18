# TensorRT Deployment Guide for PI05 on Jetson Orin

## Overview

This guide covers deploying the PI05 policy model using TensorRT for optimized inference on Jetson Orin.

## Prerequisites

- Jetson Orin with JetPack 5.x (R35.6.0)
- Python 3.10 virtual environment (see `01_venv_install.sh`)
- TensorRT (included with JetPack)
- Trained PI05 model checkpoint

## Model Information

Your model configuration:
- **Type**: PI05 (Vision-Language-Action)
- **Inputs**:
  - Front camera: (3, 480, 640)
  - Wrist camera: (3, 480, 640)
  - Robot state: (7,)
  - Language tokens: (200,)
  - Attention mask: (200,)
- **Output**: Action chunk (50, 7)
- **Features**: LoRA enabled, chunk_size=50, n_action_steps=50

## Deployment Steps

### Step 1: Export to ONNX and Build TensorRT Engine

```bash
cd /home/galbot/VLA_PROJECTS/lerobotpiper

# Run export script (takes 5-15 minutes)
bash deploy/04_tensorrt_export.sh \
  /home/galbot/VLA_PROJECTS/lerobotpiper/outputs/pi05_piper_filtered_static_no_interpolation_lora_vision/checkpoints/030000/pretrained_model \
  deploy/trt_engines
```

This will:
1. Load PyTorch model
2. Export to ONNX format
3. Build TensorRT engine with FP16 precision
4. Save engine to `deploy/trt_engines/pi05_model.trt`

### Step 2: Run Inference

```bash
# Test inference with dummy data
python deploy/05_tensorrt_inference.py \
  --engine_path deploy/trt_engines/pi05_model.trt \
  --num_steps 100 \
  --log_file inference.log
```

Output includes:
- Per-step latency and action predictions
- Summary statistics (avg/min/max latency, FPS)
- Log file with all inference details

### Step 3: Integrate with Robot

Modify `05_tensorrt_inference.py` to:
1. Replace `preprocess_observation()` with actual camera/state reading
2. Add robot action sending in the inference loop
3. Handle action chunking (model outputs 50 actions per inference)

## Performance Expectations

On Jetson Orin (JetPack 5.x):
- **PyTorch inference**: ~100-200ms per step
- **TensorRT FP16**: ~30-60ms per step (2-3x speedup)
- **Throughput**: 15-30 FPS

## Troubleshooting

### ONNX Export Fails
- Check PyTorch version matches JetPack
- Ensure model loads correctly: `python -c "from lerobot.policies.pi05.modeling_pi05 import PI05Policy; PI05Policy.from_pretrained('your_model_path')"`

### TensorRT Build Fails
- Increase workspace: `--workspace=8192` in `04_tensorrt_export.sh`
- Check TensorRT version: `dpkg -l | grep tensorrt`
- Try without FP16: remove `--fp16` flag

### Inference Errors
- Verify input shapes match model config
- Check CUDA memory: `tegrastats`
- Ensure engine was built for correct batch size

## Advanced Optimization

### INT8 Quantization
For further speedup, use INT8 precision:
1. Collect calibration data
2. Rebuild engine with `--int8` and calibration cache
3. Expected 2-4x additional speedup

### Dynamic Shapes
If you need variable batch sizes, modify ONNX export to use dynamic axes.

## Files

- `04_tensorrt_export.sh` - Export and build script
- `export_pi05_to_onnx.py` - ONNX export implementation
- `05_tensorrt_inference.py` - TensorRT inference script
- `trt_engines/` - Generated TensorRT engines (created after export)

## Next Steps

1. Benchmark your specific hardware: `trtexec --loadEngine=deploy/trt_engines/pi05_model.trt`
2. Profile inference: Add CUDA events for detailed timing
3. Optimize preprocessing: Move image resizing to GPU
4. Consider model distillation for smaller/faster models
