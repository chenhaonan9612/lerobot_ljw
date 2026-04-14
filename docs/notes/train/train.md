# 总结

目前可以训练vision_encoder的方案：
deepspeed ZERO-2+lora(可以训练vision_encoder)

目前不能训练vision_encoder的方案：
ddp(不能训练vision_encoder)
ddp+lora(会OOM)
deepspeed ZERO-2+nolora(会OOM)

不支持的方案:
fsdp不支持pi0，pi05

# DDP训练

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
accelerate launch \
 $(which lerobot-train) \
 --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --policy.type=pi05 \
 --output_dir=./outputs/pi05_piper_filtered_static_no_interpolation_lora_vision \
 --job_name=pi05_piper_pick_water_filtered_static_no_interpolation_lora_vision \
 --resume=false \
 --policy.repo_id=lerobot/pi05_base \
 --policy.train_expert_only=false \
 --policy.freeze_vision_encoder=false \
 --policy.pretrained_path=lerobot/pi05_base \
 --policy.compile_model=false \
 --policy.lora_config.enabled=true \
 --policy.lora_config.attn_rank=16 \
 --policy.lora_config.ffn_rank=16 \
 --policy.lora_config.train_vision_encoder=true \
 --policy.gradient_checkpointing=true \
 --wandb.enable=true \
 --wandb.project=lerobot \
 --steps=30000 \
 --policy.device=cuda \
 --batch_size=1 \
 --gradient_accumulation_steps=8 \
 --save_freq=4000 \
 --use_pretrained_processor=false

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
accelerate launch \
 $(which lerobot-train) \
 --dataset.repo_id=tianqirobotic/Pick_Water_v3.0_10tasks \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_v3.0_10tasks \
 --policy.type=pi05 \
 --output_dir=./outputs/pi05_piper_v3.0_10tasks_lora_vision \
 --job_name=pi05_piper_v3.0_10tasks_lora_vision \
 --resume=false \
 --policy.repo_id=lerobot/pi05_base \
 --policy.dtype=bfloat16 \
 --policy.train_expert_only=false \
 --policy.freeze_vision_encoder=false \
 --policy.pretrained_path=lerobot/pi05_base \
 --policy.compile_model=false \
 --policy.gradient_checkpointing=true \
 --policy.use_relative_actions=true \
 --policy.relative_exclude_joints='["gripper"]' \
 --peft.method=LORA \
 --peft.r=16 \
 --peft.target_modules='["q_proj","v_proj","k_proj","o_proj","gate_proj","up_proj","down_proj"]' \
 --peft.full_training_modules='["action_in_proj","action_out_proj","time_mlp_in","time_mlp_out","vision_tower"]' \
 --wandb.enable=true \
 --wandb.project=lerobot \
 --wandb.disable_artifact=true \
 --steps=30000 \
 --policy.device=cuda \
 --batch_size=4 \
 --gradient_accumulation_steps=4 \
 --save_freq=5000 \
 --use_pretrained_processor=false  2>&1 | tee train_Pick_Water_v3.0_10tasks.log

python tools/dataset/compute_norm_stats.pyPipelineFeatureType \
 --cfg.repo-id tianqirobotic/Pick_Water_v3.0_10tasks \
 --cfg.root /home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_v3.0_10tasks \
 --cfg.action-horizon 50 \
 --cfg.state-end-dim 7 \
 --cfg.use-relative-action \
 --cfg.output-dir /home/lijiawei/VLA_PROJECTS/lerobotpiper/norm_states/pi05/tianqirobotic/Pick_Water_v3.0_10tasks

accelerate_ddp_config.yaml

# deepspeed ZERO-2训练

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 \
accelerate launch \
 $(which lerobot-train) \
 --dataset.repo_id=tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --dataset.root=/home/lijiawei/VLA_DATA/tianqirobotic/Pick_Water_V1_Labled_filtered_static \
 --policy.type=pi05 \
 --output_dir=./outputs/pi05_piper_filtered_static_no_interpolation \
 --job_name=pi05_piper_pick_water_filtered_static_no_interpolation \
 --resume=false \
 --policy.repo_id=lerobot/pi05_base \
 --policy.train_expert_only=false \
 --policy.freeze_vision_encoder=false \
 --policy.pretrained_path=lerobot/pi05_base \
 --policy.compile_model=false \
 --policy.gradient_checkpointing=true \
 --policy.lora_config.enabled=true \
 --policy.lora_config.attn_rank=16 \
 --policy.lora_config.ffn_rank=16 \
 --policy.lora_config.train_vision_encoder=true \
 --wandb.enable=true \
 --wandb.project=lerobot \
 --steps=30000 \
 --policy.device=cuda \
 --batch_size=8 \
 --gradient_accumulation_steps=1 \
 --save_freq=1 \
 --use_pretrained_processor=false

# 梯度累积 (Gradient Accumulation)

使用 `--gradient_accumulation_steps=N` 可以在不增加显存的情况下模拟更大的batch size。
lerobot/pi05_base
**计算公式：**

```
effective_batch_size = batch_size × num_gpus × gradient_accumulation_steps
```

**示例：**

- `--batch_size=2 --gradient_accumulation_steps=4`，7卡DDP
  - effective_batch = 2 × 7 × 4 = **56**
- `--batch_size=8 --gradient_accumulation_steps=1`，7卡DDP
  - effective_batch = 8 × 7 × 1 = **56**

前者显存占用更小，但训练速度稍慢（需要4次前向/反向才更新一次参数）。

**工作原理：**

- Accelerate的 `accumulate()` 上下文管理器自动处理：
  - 在中间步骤跳过 `optimizer.step()` 和 `zero_grad()`
  - 在中间步骤禁用DDP梯度同步（减少通信开销）
  - 自动对loss进行缩放（除以accumulation_steps）

# LoRA参数说明

LoRA通过 `--policy.lora_config.*` 配置，主要参数：

| 参数                    | 默认值 | 说明                                                                            |
| ----------------------- | ------ | ------------------------------------------------------------------------------- |
| `enabled`               | false  | 是否启用LoRA                                                                    |
| `attn_rank`             | 16     | 注意力模块LoRA秩 (q/k/v/o_proj)                                                 |
| `ffn_rank`              | 16     | FFN模块LoRA秩 (gate/up/down_proj)                                               |
| `attn_alpha`            | 16.0   | 注意力模块LoRA缩放因子                                                          |
| `ffn_alpha`             | 16.0   | FFN模块LoRA缩放因子                                                             |
| `dropout`               | 0.0    | LoRA dropout                                                                    |
| `apply_to`              | "all"  | LoRA应用范围: all / paligemma_only / expert_only / paligemma_attn / expert_attn |
| `train_vision_encoder`  | true   | 是否训练视觉编码器(SigLIP)                                                      |
| `train_non_lora_layers` | true   | 是否训练非LoRA层(action projections等)                                          |

# Python中调用lora

```python
from lerobot.policies.pi0.configuration_pi0 import PI0Config
from lerobot.policies.lora import LoRATrainingConfig

cfg = PI0Config(
    lora_config=LoRATrainingConfig(
        enabled=True,
        attn_rank=16,
        ffn_rank=16,
        apply_to="all",
        train_vision_encoder=False,
    )
)
```

# Libero 训练

## Libero 任务套件

| 套件名称         | 说明         | 任务数 | 最大步长 |
| ---------------- | ------------ | ------ | -------- |
| `libero_spatial` | 空间关系推理 | 10     | 280      |
| `libero_object`  | 物体操作     | 10     | 280      |
| `libero_goal`    | 目标条件任务 | 10     | 300      |
| `libero_10`      | 长时序任务   | 10     | 520      |
| `libero_90`      | 短时序任务   | 90     | 400      |

## DDP + LoRA 训练 Libero 所有任务 (PI0.5)

```bash
# 设置渲染后端 (无头服务器必须)
export MUJOCO_GL=egl

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
accelerate launch \
  $(which lerobot-train) \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.repo_id=${HF_USER}/pi05_libero_all_tasks \
  --policy.n_action_steps=10 \
  --policy.chunk_size=10 \
  --output_dir=./outputs/pi05_libero_all_tasks_lr \
  --job_name=pi05_libero_all_tasks_lr \
  --env.type=libero \
  --env.task=libero_spatial,libero_object,libero_goal,libero_10,libero_90 \
  --resume=false \
  --eval_freq=0 \
  --log_freq=1000 \
  --policy.dtype=bfloat16 \
  --policy.train_expert_only=false \
  --policy.freeze_vision_encoder=false \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.lora_config.enabled=true \
  --policy.lora_config.attn_rank=16 \
  --policy.lora_config.ffn_rank=16 \
  --policy.lora_config.train_vision_encoder=true \
  --policy.optimizer_lr=1e-4 \
  --policy.scheduler_warmup_steps=1000 \
  --policy.scheduler_decay_steps=30000 \
  --policy.scheduler_decay_lr=1e-5 \
  --policy.optimizer_grad_clip_norm=1.0 \
  --wandb.enable=true \
  --wandb.project=lerobot \
  --wandb.disable_artifact=true \
  --steps=30000 \
  --batch_size=16 \
  --save_freq=4000 \
  --use_pretrained_processor=false 2>&1 | tee train_libero.log
```

**说明：**

- effective_batch_size = 4 × 8 GPUs × 8 accumulation = **256**
- 使用 `--env.task` 逗号分隔可同时训练多个任务套件
- `--policy.freeze_vision_encoder=true` 冻结视觉编码器以节省显存

## 单个任务套件训练 (libero_10)

```bash
export MUJOCO_GL=egl

CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
accelerate launch \
  $(which lerobot-train) \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --policy.type=pi05 \
  --policy.pretrained_path=lerobot/pi05_base \
  --policy.repo_id=${HF_USER}/pi05_libero_10 \
  --output_dir=./outputs/pi05_libero_10 \
  --job_name=pi05_libero_10 \
  --env.type=libero \
  --env.task=libero_10 \
  --resume=false \
  --eval_freq=0 \
  --policy.train_expert_only=false \
  --policy.freeze_vision_encoder=true \
  --policy.compile_model=false \
  --policy.gradient_checkpointing=true \
  --policy.lora_config.enabled=true \
  --policy.lora_config.attn_rank=16 \
  --policy.lora_config.ffn_rank=16 \
  --policy.lora_config.train_vision_encoder=false \
  --wandb.enable=true \
  --wandb.project=lerobot \
  --steps=6000 \
  --batch_size=4 \
  --gradient_accumulation_steps=8 \
  # --eval_freq=1000 \
  # --eval.batch_size=1 \
  # --eval.n_episodes=10 \
  --save_freq=1000 \
  --use_pretrained_processor=false
```

## Libero 评估

```bash
export MUJOCO_GL=egl

CUDA_VISIBLE_DEVICES=0 lerobot-eval \
  --policy.path=./outputs/pi05_libero_all_tasks/checkpoints/020000/pretrained_model \
  --env.type=libero \
  --env.task=libero_spatial \
  --eval.batch_size=1 \
  --eval.n_episodes=10 \
  --policy.n_action_steps=10 \
  --output_dir=./eval_logs_020000/

CUDA_VISIBLE_DEVICES=1 lerobot-eval \
  --policy.path=./outputs/pi05_libero_all_tasks/checkpoints/020000/pretrained_model \
  --env.type=libero \
  --env.task=libero_object \
  --eval.batch_size=1 \
  --eval.n_episodes=10 \
  --policy.n_action_steps=10 \
  --output_dir=./eval_logs_020000/

CUDA_VISIBLE_DEVICES=2 lerobot-eval \
  --policy.path=./outputs/pi05_libero_all_tasks/checkpoints/020000/pretrained_model \
  --env.type=libero \
  --env.task=libero_goal \
  --eval.batch_size=1 \
  --eval.n_episodes=10 \
  --policy.n_action_steps=10 \
  --output_dir=./eval_logs_020000/

CUDA_VISIBLE_DEVICES=4 lerobot-eval \
  --policy.path=./outputs/pi05_libero_all_tasks/checkpoints/020000/pretrained_model \
  --env.type=libero \
  --env.task=libero_10 \
  --eval.batch_size=1 \
  --eval.n_episodes=10 \
  --policy.n_action_steps=10 \
  --output_dir=./eval_logs_020000/
```

,libero_object,libero_goal,libero_10
