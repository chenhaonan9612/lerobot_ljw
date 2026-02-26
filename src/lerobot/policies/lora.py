"""PyTorch LoRA implementation for PI0/PI05 training.

Adapted from https://github.com/Physical-Intelligence/openpi/pull/854
"""

import logging
import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

# Valid values for LoRATrainingConfig.apply_to
_VALID_APPLY_TO = {"all", "paligemma_only", "expert_only", "paligemma_attn", "expert_attn"}


@dataclass
class LoRAConfig:
    """Configuration for LoRA adapters."""

    # LoRA rank - lower rank = fewer parameters but less capacity
    rank: int
    # LoRA scaling factor: output = base_output + lora_output * (alpha / rank)
    alpha: float = 1.0
    # Enable rank-stabilized LoRA (rsLoRA): uses alpha / sqrt(rank) instead
    # Reference: https://arxiv.org/pdf/2312.03732
    rslora: bool = False
    # Dropout rate for LoRA layers (applied to input before LoRA projection)
    dropout: float = 0.0
    # Initialization standard deviation for LoRA A matrix
    init_std: float = 0.01

    @property
    def scaling_value(self) -> float:
        """Get the scaling value based on whether rsLoRA is enabled."""
        return self.alpha / math.sqrt(self.rank) if self.rslora else self.alpha / self.rank


@dataclass
class LoRATrainingConfig:
    """Training-specific LoRA configuration for PyTorch training."""

    # Whether to enable LoRA training
    enabled: bool = False

    # LoRA rank for attention modules (q_proj, k_proj, v_proj, o_proj)
    attn_rank: int = 16
    # LoRA rank for FFN modules (gate_proj, up_proj, down_proj)
    ffn_rank: int = 16

    # LoRA alpha for attention modules
    attn_alpha: float = 16.0
    # LoRA alpha for FFN modules
    ffn_alpha: float = 16.0

    # Use rank-stabilized LoRA
    use_rslora: bool = False
    # Dropout rate for LoRA layers
    dropout: float = 0.0

    # Which modules to apply LoRA to
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",  # Attention
            "gate_proj",
            "up_proj",
            "down_proj",  # FFN
        ]
    )

    # Which parts of the model to apply LoRA to
    # Valid values: "all", "paligemma_only", "expert_only", "paligemma_attn", "expert_attn"
    apply_to: str = "all"

    def __post_init__(self):
        if self.apply_to not in _VALID_APPLY_TO:
            raise ValueError(
                f"Invalid apply_to value: '{self.apply_to}'. "
                f"Must be one of {sorted(_VALID_APPLY_TO)}"
            )

    # Whether to train the vision encoder (SigLIP)
    train_vision_encoder: bool = True

    # Whether to also train non-LoRA layers (e.g., action projections, time MLPs)
    train_non_lora_layers: bool = True
    # Specific non-LoRA module names to train (if train_non_lora_layers is True)
    trainable_modules: list[str] = field(
        default_factory=lambda: [
            "action_in_proj",
            "action_out_proj",  # Action projections
            "time_mlp_in",
            "time_mlp_out",  # Time embeddings (pi05)
            "state_proj",
            "action_time_mlp_in",
            "action_time_mlp_out",  # pi0
        ]
    )

    def get_attn_config(self) -> LoRAConfig:
        """Get LoRA config for attention modules."""
        return LoRAConfig(
            rank=self.attn_rank,
            alpha=self.attn_alpha,
            rslora=self.use_rslora,
            dropout=self.dropout,
        )

    def get_ffn_config(self) -> LoRAConfig:
        """Get LoRA config for FFN modules."""
        return LoRAConfig(
            rank=self.ffn_rank,
            alpha=self.ffn_alpha,
            rslora=self.use_rslora,
            dropout=self.dropout,
        )

    def get_lora_configs(self) -> dict[str, LoRAConfig]:
        """Get a dictionary of LoRA configs for apply_lora_to_model."""
        return {
            "attn": self.get_attn_config(),
            "ffn": self.get_ffn_config(),
        }


class LoRALinear(nn.Module):
    """Linear layer with LoRA support."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        lora_config: LoRAConfig | None = None,
        bias: bool = True,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.lora_config = lora_config

        # Original linear layer
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(out_features, device=device, dtype=dtype)
            )
        else:
            self.register_parameter("bias", None)

        # Initialize original weights
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

        # LoRA parameters
        if lora_config is not None:
            self.lora_a = nn.Parameter(
                torch.empty(lora_config.rank, in_features, device=device, dtype=dtype)
            )
            self.lora_b = nn.Parameter(
                torch.zeros(
                    out_features, lora_config.rank, device=device, dtype=dtype
                )
            )
            # Initialize LoRA A with normal distribution
            nn.init.normal_(self.lora_a, std=lora_config.init_std)
            # LoRA B is initialized to zeros (so initial LoRA contribution is 0)

            if lora_config.dropout > 0:
                self.lora_dropout = nn.Dropout(p=lora_config.dropout)
            else:
                self.lora_dropout = nn.Identity()
        else:
            self.register_parameter("lora_a", None)
            self.register_parameter("lora_b", None)
            self.lora_dropout = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Original linear transformation
        result = F.linear(x, self.weight, self.bias)

        # Add LoRA contribution if enabled
        if (
            self.lora_config is not None
            and self.lora_a is not None
            and self.lora_b is not None
        ):
            lora_input = self.lora_dropout(x)
            # LoRA: x @ A.T @ B.T = x @ (B @ A).T
            lora_out = F.linear(F.linear(lora_input, self.lora_a), self.lora_b)
            result = result + lora_out * self.lora_config.scaling_value

        return result

    def merge_lora_weights(self):
        """Merge LoRA weights into the original weights (for inference)."""
        if (
            self.lora_config is not None
            and self.lora_a is not None
            and self.lora_b is not None
        ):
            with torch.no_grad():
                # W' = W + B @ A * scaling
                self.weight.data += (
                    self.lora_b @ self.lora_a
                ) * self.lora_config.scaling_value
            # Clear LoRA parameters
            self.lora_a = None
            self.lora_b = None
            self.lora_config = None

    def extra_repr(self) -> str:
        lora_info = ""
        if self.lora_config is not None:
            lora_info = f", lora_rank={self.lora_config.rank}, lora_alpha={self.lora_config.alpha}"
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}{lora_info}"


def apply_lora_to_linear(
    linear: nn.Linear,
    lora_config: LoRAConfig,
) -> LoRALinear:
    """Convert an existing nn.Linear layer to LoRALinear.

    This preserves the original weights and adds LoRA parameters.
    """
    lora_linear = LoRALinear(
        in_features=linear.in_features,
        out_features=linear.out_features,
        lora_config=lora_config,
        bias=linear.bias is not None,
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    # Copy original weights
    lora_linear.weight.data = linear.weight.data.clone()
    if linear.bias is not None:
        lora_linear.bias.data = linear.bias.data.clone()

    return lora_linear


def apply_lora_to_pi0_model(
    model: nn.Module,
    lora_config: LoRATrainingConfig,
) -> tuple[int, int]:
    """Apply LoRA to PI0/PI05 model based on training config.

    This function:
    1. Identifies which linear layers to replace with LoRA layers
    2. Replaces them with LoRALinear instances
    3. Freezes all non-LoRA/non-trainable parameters

    Args:
        model: The PI0Pytorch or PI05Pytorch model instance
        lora_config: LoRA training configuration

    Returns:
        Tuple of (frozen_params_count, trainable_params_count)
    """
    if not lora_config.enabled:
        logging.info("LoRA is disabled, skipping LoRA application")
        return 0, sum(p.numel() for p in model.parameters())

    lora_configs = lora_config.get_lora_configs()
    target_modules = lora_config.target_modules

    # Determine which sub-models to apply LoRA to
    apply_to_paligemma = lora_config.apply_to in [
        "all",
        "paligemma_only",
        "paligemma_attn",
    ]
    apply_to_expert = lora_config.apply_to in [
        "all",
        "expert_only",
        "expert_attn",
    ]

    # Adjust target modules based on apply_to setting
    if lora_config.apply_to in ["paligemma_attn", "expert_attn"]:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

    attn_modules = {"q_proj", "k_proj", "v_proj", "o_proj"}
    ffn_modules = {"gate_proj", "up_proj", "down_proj"}

    lora_applied_count = 0

    def should_apply_lora(full_name: str, module_name: str) -> bool:
        """Check if a module should have LoRA applied."""
        if module_name not in target_modules:
            return False

        # Vision tower is handled separately (not via LoRA)
        if "vision_tower" in full_name or "vision_model" in full_name:
            return False

        # Check if this is in paligemma language model or expert based on path
        is_paligemma = "paligemma" in full_name and "language_model" in full_name
        is_expert = "gemma_expert" in full_name

        if is_paligemma and apply_to_paligemma:
            return True
        if is_expert and apply_to_expert:
            return True
        return False

    # Apply LoRA to matching linear layers
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            module_name = name.split(".")[-1]

            if not should_apply_lora(name, module_name):
                continue

            # Determine which LoRA config to use
            if module_name in attn_modules and "attn" in lora_configs:
                lora_cfg = lora_configs["attn"]
            elif module_name in ffn_modules and "ffn" in lora_configs:
                lora_cfg = lora_configs["ffn"]
            else:
                continue

            # Get parent module and attribute name
            parts = name.rsplit(".", 1)
            if len(parts) == 2:
                parent_name, attr_name = parts
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name

            # Replace with LoRA linear
            lora_linear = apply_lora_to_linear(module, lora_cfg)
            setattr(parent, attr_name, lora_linear)
            lora_applied_count += 1

    logging.info(f"Applied LoRA to {lora_applied_count} linear layers")

    # Freeze parameters according to config
    frozen_count, trainable_count = freeze_for_lora_training(model, lora_config)

    return frozen_count, trainable_count


def freeze_for_lora_training(
    model: nn.Module,
    lora_config: LoRATrainingConfig,
) -> tuple[int, int]:
    """Freeze parameters for LoRA training.

    Args:
        model: The model to freeze parameters for
        lora_config: LoRA training configuration

    Returns:
        Tuple of (frozen_params_count, trainable_params_count)
    """
    frozen_count = 0
    trainable_count = 0
    vision_trainable = 0

    trainable_modules = (
        set(lora_config.trainable_modules)
        if lora_config.train_non_lora_layers
        else set()
    )

    for name, param in model.named_parameters():
        # Check if this is a LoRA parameter
        is_lora_param = "lora_" in name

        # Check if this is a vision encoder parameter
        is_vision_param = "vision_tower" in name or "vision_model" in name

        # Check if this is a trainable non-LoRA module
        is_trainable_module = False
        if lora_config.train_non_lora_layers:
            for trainable_name in trainable_modules:
                if trainable_name in name:
                    is_trainable_module = True
                    break

        # Determine if parameter should be trainable
        should_train = False
        if is_lora_param:
            should_train = True
        elif is_vision_param:
            # Vision encoder: train if train_vision_encoder is True
            should_train = lora_config.train_vision_encoder
            if should_train:
                vision_trainable += param.numel()
        elif is_trainable_module:
            should_train = True

        if should_train:
            param.requires_grad = True
            trainable_count += param.numel()
        else:
            param.requires_grad = False
            frozen_count += param.numel()

    logging.info(
        f"LoRA training: {trainable_count:,} trainable params, {frozen_count:,} frozen params"
    )
    logging.info(
        f"Trainable ratio: {trainable_count / (trainable_count + frozen_count) * 100:.4f}%"
    )
    if lora_config.train_vision_encoder:
        logging.info(
            f"Vision encoder (SigLIP) is TRAINABLE: {vision_trainable:,} params"
        )
    else:
        logging.info("Vision encoder (SigLIP) is FROZEN (memory-efficient mode)")

    return frozen_count, trainable_count


def get_lora_param_count(model: nn.Module) -> dict[str, int]:
    """Get a summary of LoRA vs non-LoRA parameters.

    Returns a dict with:
    - total_params: Total number of parameters
    - trainable_params: Number of trainable parameters
    - frozen_params: Number of frozen parameters
    - lora_params: Number of LoRA parameters
    - non_lora_trainable_params: Number of non-LoRA trainable parameters
    """
    total = 0
    trainable = 0
    lora = 0

    for name, param in model.named_parameters():
        total += param.numel()
        if param.requires_grad:
            trainable += param.numel()
            if "lora_" in name:
                lora += param.numel()

    return {
        "total_params": total,
        "trainable_params": trainable,
        "frozen_params": total - trainable,
        "lora_params": lora,
        "non_lora_trainable_params": trainable - lora,
    }


def save_lora_only(model: nn.Module, save_path: str) -> None:
    """Save only LoRA adapter weights (much smaller than full model).

    Args:
        model: The model with LoRA layers applied
        save_path: Path to save the LoRA weights (.safetensors)
    """
    from safetensors.torch import save_file

    lora_state_dict = {}
    for name, param in model.named_parameters():
        if "lora_" in name:
            lora_state_dict[name] = param.data

    if not lora_state_dict:
        logging.warning("No LoRA parameters found in model, nothing to save")
        return

    save_file(lora_state_dict, save_path)
    logging.info(f"Saved {len(lora_state_dict)} LoRA parameter tensors to {save_path}")


def load_lora_only(model: nn.Module, load_path: str) -> None:
    """Load LoRA adapter weights into a model that already has LoRA layers applied.

    Args:
        model: The model with LoRA layers already applied (via apply_lora_to_pi0_model)
        load_path: Path to the saved LoRA weights (.safetensors)
    """
    from safetensors.torch import load_file

    lora_state_dict = load_file(load_path)
    missing, unexpected = [], []

    model_state = dict(model.named_parameters())
    for name, tensor in lora_state_dict.items():
        if name in model_state:
            model_state[name].data.copy_(tensor)
        else:
            unexpected.append(name)

    for name in model_state:
        if "lora_" in name and name not in lora_state_dict:
            missing.append(name)

    if missing:
        logging.warning(f"Missing LoRA keys when loading: {missing}")
    if unexpected:
        logging.warning(f"Unexpected LoRA keys when loading: {unexpected}")

    logging.info(f"Loaded {len(lora_state_dict)} LoRA parameter tensors from {load_path}")
