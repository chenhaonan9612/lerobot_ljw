#!/bin/bash
# 优化版本 - 移除了不必要的预处理步骤
# 
# 主要优化：
# 1. 移除 Tokenizer（非常慢，只在模型推理时需要）
# 2. 移除 State Preparation（只在模型推理时需要）
# 3. 移除 Batch Dimension Addition（DataLoader 已经处理）
# 4. 移除 Normalizer（我们正在计算归一化统计信息！）
# 
# 预计速度提升：从 6.30秒/批次 -> 约 0.5-1秒/批次 (6-12倍提速)

python src/lerobot/scripts/compute_norm_stats_v2.py \
    --policy.type=pi05 \
    --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled \
    --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \
    --policy.repo_id=lerobot/pi05_base \
    --policy.pretrained_path=lerobot/pi05_base \
    --policy.gradient_checkpointing=true \
    --policy.dtype=bfloat16 \
    --policy.device=cuda \
    --batch_size=128 \
    --num_workers=16


# 预计总时间：约 15-30 分钟（完整数据集）
