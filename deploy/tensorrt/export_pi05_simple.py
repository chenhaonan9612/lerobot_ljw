#!/usr/bin/env python3
"""Export the PI05 core model to ONNX.

The exported ONNX graph mirrors ``PI05Policy.predict_action_chunk`` and therefore
expects the subset of tensors that remain after the policy preprocessor runs:

- ``observation.images.front``
- ``observation.images.wrist``
- ``observation.language.tokens``
- ``observation.language.attention_mask``

``observation.state`` is intentionally not an ONNX input. In PI05 it is consumed
by the preprocessor to build the text prompt, which is then tokenized into
``observation.language.tokens``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# Add src to path for lerobot import
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class PI05ONNXWrapper(torch.nn.Module):
    def __init__(self, policy: torch.nn.Module):
        super().__init__()
        self.policy = policy

    def forward(self, img_front, img_wrist, lang_tokens, lang_mask):
        batch = {
            "observation.images.front": img_front,
            "observation.images.wrist": img_wrist,
            "observation.language.tokens": lang_tokens,
            "observation.language.attention_mask": lang_mask,
        }
        return self.policy.predict_action_chunk(batch)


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

    # CPU export is much more reliable in float32 than bfloat16.
    if device == "cpu" and getattr(config, "dtype", None) == "bfloat16":
        config.dtype = "float32"

    return config


def _make_dummy_input(feature: dict, batch_size: int) -> torch.Tensor:
    shape = [batch_size] + feature["shape"]
    feature_type = feature["type"]
    feature_name = feature["name"]

    if feature_type == "VISUAL":
        # Match the real image contract: float images in [0, 1].
        return torch.rand(*shape, dtype=torch.float32)
    if feature_type == "LANGUAGE":
        if "attention_mask" in feature_name:
            return torch.ones(*shape, dtype=torch.bool)
        return torch.randint(0, 32000, shape, dtype=torch.long)

    raise ValueError(f"Unsupported ONNX input feature type: {feature_type}")


def export_to_onnx(
    model_path: str,
    output_path: str,
    batch_size: int = 1,
    device: str = "cuda:0",
    opset_version: int = 17,
):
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

    model = PI05ONNXWrapper(policy)
    model.eval()
    print("✓ Real model loaded successfully")

    print(f"\nExporting to: {output_path}")

    input_tuple = tuple(dummy_inputs[key].to(device) for key in ONNX_INPUT_KEYS)

    with torch.no_grad():
        torch.onnx.export(
            model,
            input_tuple,
            output_path,
            export_params=True,
            opset_version=opset_version,
            input_names=ONNX_INPUT_KEYS,
            output_names=["action"],
        )

    print(f"✓ ONNX exported: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Torch device used for model loading and ONNX tracing, e.g. cpu, cuda, cuda:0. Defaults to cuda:0.",
    )
    parser.add_argument("--opset", type=int, default=16, help="ONNX opset version. Defaults to 16.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "pi05_model.onnx"

    export_to_onnx(args.model_path, str(output_path), args.batch_size, args.device, args.opset)
