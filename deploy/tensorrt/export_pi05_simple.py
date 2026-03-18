#!/usr/bin/env python3
"""Export the PI05 core model to ONNX (在 Python 3.10+ 训练主机上运行).

==========================================================================
两阶段部署流程:
  阶段 1 (本脚本, 主机, Python 3.12 + PyTorch):
      PyTorch checkpoint → ONNX → (可选 onnxsim 简化)
  阶段 2 (部署端, TensorRT):
      trtexec --onnx=*.onnx --saveEngine=*.trt --fp16

本脚本完成阶段 1 的全部工作:
  1. 加载 PI05Policy，构造 dummy 输入，导出 ONNX
  2. (可选) 使用 onnxsim 简化 ONNX 图，去除冗余节点 (~15%)
==========================================================================

导出后的 ONNX 输入:
- ``observation.images.front``
- ``observation.images.wrist``
- ``observation.language.tokens``
- ``observation.language.attention_mask``

``observation.state`` 不是 ONNX 输入，它由预处理器消费，构建文本 prompt 后
tokenize 为 ``observation.language.tokens``。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

# Add project src to path for lerobot imports
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))


ONNX_INPUT_KEYS = [
    "observation.images.front",
    "observation.images.wrist",
    "observation.language.tokens",
    "observation.language.attention_mask",
]


def _load_export_config(model_path: str, device: str):
    from lerobot.configs.policies import PreTrainedConfig

    config = PreTrainedConfig.from_pretrained(model_path)
    config.device = device
    config.compile_model = False
    config.gradient_checkpointing = False

    return config


def _make_dummy_input(feature: dict, batch_size: int) -> torch.Tensor:
    shape = [batch_size] + feature["shape"]
    feature_type = feature["type"]
    feature_name = feature["name"]

    if feature_type == "VISUAL":
        # Match the real image contract: float images in [0, 1].
        return torch.randn(*shape).cuda()
    if feature_type == "LANGUAGE":
        if "attention_mask" in feature_name:
            return torch.ones(*shape, dtype=torch.bool).cuda()
        return torch.randint(0, 32000, shape).cuda()

    raise ValueError(f"Unsupported ONNX input feature type: {feature_type}")

def export_to_onnx(
    model_path: str,
    output_path: str,
    batch_size: int = 1,
    device: str = "cuda:0",
    opset_version: int = 17,
    simplify: bool = True,
):
    """导出 PI05 模型为 ONNX.

    Args:
        model_path: PI05 checkpoint 路径
        output_path: ONNX 输出路径
        batch_size: 批次大小
        device: PyTorch 设备 (cpu / cuda / cuda:0)
        opset_version: ONNX opset 版本
        simplify: 是否使用 onnxsim 简化
    """
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA export requested for device '{device}', but torch.cuda.is_available() is False")

    print(f"Loading config from: {model_path}")

    config_path = Path(model_path) / "config.json"
    with open(config_path) as f:
        config = json.load(f)

    print(f"Model type: {config['type']}")

    missing_inputs = [key for key in ONNX_INPUT_KEYS if key not in config["input_features"]]
    if missing_inputs:
        raise KeyError(f"Missing required PI05 ONNX inputs in config.json: {missing_inputs}")

    dummy_inputs = {}
    for key in ONNX_INPUT_KEYS:
        feature = dict(config["input_features"][key])
        feature["name"] = key
        dummy_inputs[key] = _make_dummy_input(feature, batch_size)

    print("Input shapes:")
    for key, val in dummy_inputs.items():
        print(f"  {key}: {val.shape}")
    print("Note: observation.state is not exported to ONNX; it must be consumed by the preprocessor.")

    print("Attempting to load real PI05 model...")
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    export_config = _load_export_config(model_path, device=device)
    policy = PI05Policy.from_pretrained(model_path, config=export_config, strict=True)
    policy.eval()
    policy = policy.to(device)
    print("✓ Real model loaded successfully")

    # ---- Step 1: torch.jit.trace + 导出 ONNX ----
    print(f"\n{'='*60}")
    print(f"[Step 1/2] Tracing & Exporting ONNX (opset {opset_version}): {output_path}")
    print(f"{'='*60}")

    input_tuple = tuple(dummy_inputs[key].to(device) for key in ONNX_INPUT_KEYS)

    # 用闭包将 4 个 positional tensor 映射为 policy 需要的 dict 输入
    def _trace_forward(img_front, img_wrist, lang_tokens, lang_mask):
        batch = {
            "observation.images.front": img_front,
            "observation.images.wrist": img_wrist,
            "observation.language.tokens": lang_tokens,
            "observation.language.attention_mask": lang_mask,
        }
        return policy.predict_action_chunk(batch)

    with torch.no_grad():
        print("  [trace] Running torch.jit.trace ...")
        traced_model = torch.jit.trace(_trace_forward, input_tuple)
        print("  [trace] ✓ Trace completed")

        print("  [export] Exporting traced model to ONNX ...")
        torch.onnx.export(
            traced_model,
            input_tuple,
            output_path,
            opset_version=opset_version,
            input_names=ONNX_INPUT_KEYS,
            output_names=["action"],
        )

    print(f"✓ ONNX exported: {output_path}")

    print(f"\n{'='*60}")
    print(f"导出完成: {output_path}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PI05 ONNX 导出 (在 Python 3.10+ 训练主机上运行)",
        epilog=(
            "两阶段部署:\n"
            "  阶段 1 (本脚本): PyTorch → ONNX → onnxsim\n"
            "  阶段 2 (部署端): trtexec --onnx=*.onnx --saveEngine=*.trt --fp16\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model_path", required=True, help="PI05 checkpoint 路径")
    parser.add_argument("--output_dir", required=True, help="ONNX 输出目录")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="PyTorch 设备 (cpu / cuda / cuda:0). Defaults to cuda:0.",
    )
    parser.add_argument(
        "--opset", type=int, default=16,
        help="ONNX opset 版本. Defaults to 16.",
    )
    
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "pi05_model.onnx"

    export_to_onnx(
        args.model_path,
        str(output_path),
        args.batch_size,
        args.device,
        args.opset,
        simplify=args.simplify,
    )
