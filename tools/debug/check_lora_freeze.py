#!/usr/bin/env python
"""Script to verify LoRA layers and parameter freezing in PI05 model."""

import torch
from collections import defaultdict

from lerobot.policies.pi05.configuration_pi05 import PI05Config
from lerobot.policies.pi05.modeling_pi05 import PI05Pytorch, PaliGemmaWithExpertModel, PEFT_AVAILABLE


def count_params(model, name="Model"):
    """Count trainable and total parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    frozen = total - trainable
    print(f"\n{name}:")
    print(f"  Total params:     {total:,}")
    print(f"  Trainable params: {trainable:,}")
    print(f"  Frozen params:    {frozen:,}")
    print(f"  Trainable %:      {100 * trainable / total:.4f}%")
    return trainable, total


def analyze_param_groups(model):
    """Analyze which parameter groups are trainable."""
    groups = defaultdict(lambda: {"trainable": 0, "frozen": 0, "total": 0})

    for name, param in model.named_parameters():
        # Categorize by component
        if "paligemma_with_expert.paligemma.vision_tower" in name:
            group = "Vision Tower (SigLIP)"
        elif "paligemma_with_expert.paligemma.language_model" in name:
            if "lora" in name.lower():
                group = "PaliGemma LoRA"
            else:
                group = "PaliGemma Language Model (base)"
        elif "paligemma_with_expert.gemma_expert" in name:
            if "lora" in name.lower():
                group = "Gemma Expert LoRA"
            else:
                group = "Gemma Expert (base)"
        elif "action_in_proj" in name or "action_out_proj" in name:
            group = "Action Projections"
        elif "time_mlp" in name:
            group = "Time MLP"
        else:
            group = "Other"

        numel = param.numel()
        groups[group]["total"] += numel
        if param.requires_grad:
            groups[group]["trainable"] += numel
        else:
            groups[group]["frozen"] += numel

    print("\n" + "=" * 80)
    print("Parameter Groups Analysis:")
    print("=" * 80)
    for group, stats in sorted(groups.items()):
        status = "TRAINABLE" if stats["trainable"] > 0 else "FROZEN"
        pct = 100 * stats["trainable"] / stats["total"] if stats["total"] > 0 else 0
        print(f"\n{group}:")
        print(f"  Status: {status}")
        print(f"  Total: {stats['total']:,}, Trainable: {stats['trainable']:,} ({pct:.2f}%)")


def check_lora_modules(model):
    """Check if LoRA modules are properly applied."""
    print("\n" + "=" * 80)
    print("LoRA Module Check:")
    print("=" * 80)

    lora_params = []
    for name, param in model.named_parameters():
        if "lora" in name.lower():
            lora_params.append((name, param.requires_grad, param.numel()))

    if not lora_params:
        print("No LoRA parameters found!")
        return False

    print(f"\nFound {len(lora_params)} LoRA parameters:")
    for name, trainable, numel in lora_params[:10]:  # Show first 10
        status = "TRAINABLE" if trainable else "FROZEN"
        print(f"  [{status}] {name}: {numel:,} params")
    if len(lora_params) > 10:
        print(f"  ... and {len(lora_params) - 10} more")

    all_trainable = all(t for _, t, _ in lora_params)
    print(f"\nAll LoRA params trainable: {all_trainable}")
    return all_trainable


def main():
    print("=" * 80)
    print("PI05 LoRA and Parameter Freezing Verification")
    print("=" * 80)

    print(f"\nPEFT library available: {PEFT_AVAILABLE}")

    if not PEFT_AVAILABLE:
        print("ERROR: PEFT library not available. Cannot test LoRA functionality.")
        return

    # Test configuration
    print("\n" + "-" * 40)
    print("Test 1: LoRA enabled, train_expert_only=False")
    print("-" * 40)

    config = PI05Config(
        use_lora=True,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.05,
        lora_target_modules=["q_proj", "v_proj"],
        train_expert_only=False,
        freeze_vision_encoder=True,  # Vision encoder should always be frozen with LoRA
        dtype="float32",  # Use float32 for CPU testing
    )

    print(f"\nConfig:")
    print(f"  use_lora: {config.use_lora}")
    print(f"  lora_rank: {config.lora_rank}")
    print(f"  lora_alpha: {config.lora_alpha}")
    print(f"  lora_target_modules: {config.lora_target_modules}")
    print(f"  train_expert_only: {config.train_expert_only}")
    print(f"  freeze_vision_encoder: {config.freeze_vision_encoder}")

    print("\nInitializing model (this may take a moment)...")
    try:
        model = PI05Pytorch(config)

        count_params(model, "PI05Pytorch (LoRA enabled)")
        analyze_param_groups(model)
        lora_ok = check_lora_modules(model)

        # Verify specific expectations
        print("\n" + "=" * 80)
        print("Verification Summary:")
        print("=" * 80)

        checks = []

        # Check 1: Vision tower should be frozen
        vision_trainable = sum(
            p.numel() for name, p in model.named_parameters()
            if "vision_tower" in name and p.requires_grad
        )
        checks.append(("Vision tower frozen", vision_trainable == 0))

        # Check 2: Base model params should be frozen (non-LoRA)
        base_trainable = sum(
            p.numel() for name, p in model.named_parameters()
            if ("paligemma" in name or "gemma_expert" in name)
            and "lora" not in name.lower()
            and p.requires_grad
        )
        checks.append(("Base model params frozen", base_trainable == 0))

        # Check 3: LoRA params should be trainable
        checks.append(("LoRA params trainable", lora_ok))

        # Check 4: Projection layers should be trainable
        proj_trainable = sum(
            p.numel() for name, p in model.named_parameters()
            if ("action_in_proj" in name or "action_out_proj" in name or "time_mlp" in name)
            and p.requires_grad
        )
        proj_total = sum(
            p.numel() for name, p in model.named_parameters()
            if ("action_in_proj" in name or "action_out_proj" in name or "time_mlp" in name)
        )
        checks.append(("Projection layers trainable", proj_trainable == proj_total and proj_total > 0))

        print("\nChecks:")
        all_passed = True
        for check_name, passed in checks:
            status = "PASS" if passed else "FAIL"
            print(f"  [{status}] {check_name}")
            if not passed:
                all_passed = False

        print("\n" + "=" * 80)
        if all_passed:
            print("ALL CHECKS PASSED - LoRA and freezing are configured correctly!")
        else:
            print("SOME CHECKS FAILED - Please review the configuration!")
        print("=" * 80)

    except Exception as e:
        print(f"\nError initializing model: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
