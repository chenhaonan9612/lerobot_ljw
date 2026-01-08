#!/bin/bash
# 基于 PI05 Processor Pipeline 计算 Norm Stats
#

# 运行命令:
#   bash run_compute_stats_optimized.sh

python src/lerobot/scripts/compute_norm_stats_without_image.py \
    --policy.type=pi05 \
    --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled \
    --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled \
    --policy.repo_id=lerobot/pi05_base \
    --policy.pretrained_path=lerobot/pi05_base \
    --policy.gradient_checkpointing=true \
    --policy.dtype=bfloat16 \
    --policy.device=cuda \
    --output_dir=./norm_states
