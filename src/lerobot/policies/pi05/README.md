# π₀.₅ (pi05)

This repository contains the Hugging Face port of **π₀.₅**, adapted from [OpenPI](https://github.com/Physical-Intelligence/openpi) by the Physical Intelligence.
It is designed as a **Vision-Language-Action model with open-world generalization**.

---

## Model Overview

| Feature              | π₀                                                     | π₀.₅                                      |
| -------------------- | ------------------------------------------------------ | ----------------------------------------- |
| Time Conditioning    | Concatenates time with actions via `action_time_mlp_*` | Uses `time_mlp_*` for AdaRMS conditioning |
| AdaRMS               | Not used                                               | Used in action expert                     |
| Tokenizer Length     | 48 tokens                                              | 200 tokens                                |
| Discrete State Input | False (Uses `state_proj` layer)                        | True                                      |
| Parameter Count      | Higher (includes state embedding)                      | Lower (no state embedding)                |

---

## Citation

If you use this work, please cite both **OpenPI** and the π₀.₅ paper:

```bibtex
@misc{openpi2024,
  author       = {Physical Intelligence Lab},
  title        = {OpenPI: PyTorch Implementation of π0 and π0.5 Policies},
  year         = {2024},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/Physical-Intelligence/openpi}},
  license      = {Apache-2.0}
}

@misc{intelligence2025pi05visionlanguageactionmodelopenworld,
  title        = {π₀.₅: a Vision-Language-Action Model with Open-World Generalization},
  author       = {Physical Intelligence and Kevin Black and Noah Brown and James Darpinian and Karan Dhabalia and Danny Driess and Adnan Esmail and Michael Equi and Chelsea Finn and Niccolo Fusai and Manuel Y. Galliker and Dibya Ghosh and Lachy Groom and Karol Hausman and Brian Ichter and Szymon Jakubczak and Tim Jones and Liyiming Ke and Devin LeBlanc and Sergey Levine and Adrian Li-Bell and Mohith Mothukuri and Suraj Nair and Karl Pertsch and Allen Z. Ren and Lucy Xiaoyang Shi and Laura Smith and Jost Tobias Springenberg and Kyle Stachowicz and James Tanner and Quan Vuong and Homer Walke and Anna Walling and Haohuan Wang and Lili Yu and Ury Zhilinsky},
  year         = {2025},
  eprint       = {2504.16054},
  archivePrefix= {arXiv},
  primaryClass = {cs.LG},
  url          = {https://arxiv.org/abs/2504.16054},
}
```

---

## Distributed Training: Why PI0/PI0.5 Only Supports DDP (Not FSDP)

### Background

PI0/PI0.5 models use a **loosely coupled architecture** with two separate models:
- **PaliGemma**: Vision-Language Model (VLM)
- **Gemma Expert**: Action Expert

To enable cross-modal attention between vision-language tokens and action tokens, PI0 implements a custom `compute_layer_complete` function that directly accesses sub-module weights.

### The Problem

```
┌─────────────────────────────────────────────────────────────────┐
│                          DDP                                     │
├─────────────────────────────────────────────────────────────────┤
│  GPU 0: [Full Model Params]   GPU 1: [Full Model Params]        │
│         W_q [4096, 4096]            W_q [4096, 4096]             │
│         W_k [4096, 4096]            W_k [4096, 4096]             │
│                                                                  │
│  Each GPU holds complete model, only gradients are synchronized  │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                          FSDP                                    │
├─────────────────────────────────────────────────────────────────┤
│  GPU 0: [Sharded Params]      GPU 1: [Sharded Params]           │
│         W_q [1024, 4096]            W_q [1024, 4096]  ← 1/4 only │
│         W_k [1024, 4096]            W_k [1024, 4096]             │
│                                                                  │
│  Parameters are sharded, all-gather during forward pass          │
└─────────────────────────────────────────────────────────────────┘
```

### Root Cause

PI0's `compute_layer_complete` function directly accesses weight matrices:

```python
def compute_layer_complete(self, hidden_states, paligemma_layer, gemma_expert_layer):
    """Cross-model joint attention computation"""

    # ❌ Direct weight access
    q_weight = paligemma_layer.self_attn.q_proj.weight  # Expected [4096, 4096]
    k_weight = gemma_expert_layer.self_attn.k_proj.weight  # Expected [4096, 4096]

    # Manual matrix operations
    q = F.linear(hidden_states, q_weight)  # Requires full weights
    k = F.linear(hidden_states, k_weight)

    # Joint attention computation...
    attn_output = scaled_dot_product_attention(q, k, v)

    return attn_output
```

**Under FSDP:**
```python
# Normal case (DDP or no distribution)
q_weight.shape = [4096, 4096]  ✓ Full weights

# After FSDP sharding
q_weight.shape = [1024, 4096]  ✗ Only 1/4 of weights!

# When executing F.linear(hidden_states, q_weight)
# hidden_states: [batch, seq, 4096]
# q_weight: [1024, 4096]  ← Dimension mismatch, error!
```

### Correct FSDP Usage vs PI0's Approach

```python
# ✓ Correct: Call through forward method
# FSDP auto all-gathers before forward, releases after
output = layer.self_attn(hidden_states)

# ✗ Incorrect: Direct .weight attribute access
# Gets sharded weights
weight = layer.self_attn.q_proj.weight
output = F.linear(hidden_states, weight)
```

### Why PI0 Needs This Design

PI0's architecture requires cross-model attention:

```
┌─────────────────────────────────────────────────────────────────┐
│                     PI0 Architecture                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   PaliGemma (VLM)              Gemma Expert (Action)            │
│   ┌─────────────┐              ┌─────────────┐                  │
│   │  Layer 0    │──────────────│  Layer 0    │                  │
│   │  Q, K, V    │ Joint Attn   │  Q, K, V    │                  │
│   └─────────────┘              └─────────────┘                  │
│         │                            │                          │
│   ┌─────────────┐              ┌─────────────┐                  │
│   │  Layer 1    │──────────────│  Layer 1    │                  │
│   └─────────────┘              └─────────────┘                  │
│                                                                  │
│   Cross-model weight access required for joint attention         │
└─────────────────────────────────────────────────────────────────┘
```

To enable **vision-language tokens** and **action tokens** to attend to each other:
1. Get Q from PaliGemma
2. Get K, V from Gemma Expert
3. Manually compute cross-model attention

This design **requires direct weight access**, cannot be achieved through standard `forward()` calls.

### Comparison with Wall-X

| Feature | PI0/PI0.5 | Wall-X |
|---------|-----------|--------|
| Architecture | Loosely coupled (two separate models) | Tightly coupled (single MoE model) |
| Cross-modal Attention | Manual weight access | Standard self-attention |
| FSDP Compatible | ❌ Not supported | ✓ Supported |
| DDP Compatible | ✓ Supported | ✓ Supported |
| Memory Efficiency | Requires full model replica | Can shard to save memory |

### Conclusion

**PI0/PI0.5 does not support FSDP** due to its loosely coupled architecture that requires direct sub-module weight access for cross-model attention. This is an inherent architectural limitation, not a bug.

**Recommended distributed training strategy:**
- Use **DDP (DistributedDataParallel)** for PI0/PI0.5
- Use **gradient checkpointing** to reduce memory usage
- Consider **model parallelism** for very large batch sizes

---

## License

This port follows the **Apache 2.0 License**, consistent with the original [OpenPI repository](https://github.com/Physical-Intelligence/openpi).
